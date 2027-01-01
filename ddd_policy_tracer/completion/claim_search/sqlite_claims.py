"""Read indexed claims from the Hansard SQLite database."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import sqlite_vec  # type: ignore[import-untyped]
from sqlite_vec import serialize_float32

from ddd_policy_tracer.enrichment.claims.models import ClaimKind, ClaimVoice

from .models import (
    ClaimFilters,
    ClaimMatch,
    ClaimSearchOptions,
    ClaimsUnavailableError,
    FilterChoice,
    FoundClaim,
)
from .parties import party_choices, party_codes
from .service_layer import ClaimIndex

_REQUIRED_TABLES = ("claims", "claim_embeddings", "claims_fts")
_SPEAKER_SQL = """
    COALESCE(NULLIF(TRIM(talkers.first_name || ' ' || talkers.last_name), ''), talkers.name)
"""


class SQLiteClaimIndex(ClaimIndex):
    """Filter claims in SQL, then match them by meaning and by keyword."""

    def __init__(self, database_path: Path) -> None:
        """Bind the index to a database, which may not hold any claims yet."""
        self._database_uri = f"{database_path.resolve().as_uri()}?mode=ro"

    def find(
        self,
        filters: ClaimFilters,
        *,
        words: Sequence[str] = (),
        embedding: Sequence[float] | None = None,
        min_similarity: float = 0.0,
    ) -> list[ClaimMatch]:
        """Return current claims within the filters, in the order they were spoken."""
        by_topic = embedding is not None or bool(words)
        with self._connect() as connection:
            rows = connection.execute(
                """
                WITH keyword_matches AS (
                    SELECT claim_id, ROW_NUMBER() OVER (ORDER BY rank) AS keyword_rank
                    FROM claims_fts
                    WHERE :words IS NOT NULL AND claims_fts MATCH COALESCE(:words, '""')
                ),
                scored AS (
                    SELECT claims.claim_id, claims.speech_id, claims.date, claims.party,
                           claims.part_id, claims.start_char, keyword_matches.keyword_rank,
                           CASE WHEN :embedding IS NOT NULL THEN
                               1 - vec_distance_cosine(vectors.embedding, :embedding)
                           END AS similarity
                    FROM claims
                    JOIN claim_embeddings AS vectors USING (claim_id)
                    LEFT JOIN keyword_matches USING (claim_id)
                    WHERE claims.is_current = 1
                      AND (:any_talker OR claims.talker_id IN (
                          SELECT value FROM json_each(:talkers)
                      ))
                      AND (:any_party OR claims.party IN (SELECT value FROM json_each(:parties)))
                      AND (:kind IS NULL OR claims.kind = :kind)
                      AND (:reported OR claims.voice = 'own')
                      AND (:date_from IS NULL OR substr(claims.date, 1, 10) >= :date_from)
                      AND (:date_to IS NULL OR substr(claims.date, 1, 10) <= :date_to)
                )
                SELECT * FROM scored
                WHERE NOT :by_topic OR keyword_rank IS NOT NULL OR similarity >= :min_similarity
                ORDER BY date, speech_id, part_id, start_char
                """,
                {
                    "words": " ".join(f'"{word}"' for word in words) or None,
                    "embedding": None if embedding is None else serialize_float32(list(embedding)),
                    "any_talker": not filters.talker_ids,
                    "talkers": json.dumps(filters.talker_ids),
                    "any_party": not filters.parties,
                    "parties": json.dumps(party_codes(filters.parties)),
                    "kind": filters.kind,
                    "reported": filters.include_reported,
                    "date_from": filters.date_from and filters.date_from.isoformat(),
                    "date_to": filters.date_to and filters.date_to.isoformat(),
                    "by_topic": by_topic,
                    "min_similarity": min_similarity,
                },
            ).fetchall()
        return [
            ClaimMatch(
                claim_id=row["claim_id"],
                speech_id=row["speech_id"],
                date=date.fromisoformat(row["date"][:10]),
                party=row["party"],
                similarity=row["similarity"],
                keyword_rank=row["keyword_rank"],
            )
            for row in rows
        ]

    def load(self, claim_ids: Sequence[str]) -> list[FoundClaim]:
        """Return the given claims, in the order asked for."""
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT claims.*, {_SPEAKER_SQL} AS speaker_name,
                       NULLIF(parts.subdebate_1_title, '') AS debate_title
                FROM json_each(?) AS wanted
                JOIN claims ON claims.claim_id = wanted.value
                LEFT JOIN hansard_talkers AS talkers ON talkers.id = claims.talker_id
                LEFT JOIN hansard_speech_parts AS parts ON parts.id = claims.part_id
                ORDER BY wanted.key
                """,  # noqa: S608 - only fixed SQL is interpolated
                (json.dumps(list(claim_ids)),),
            ).fetchall()
        return [
            FoundClaim(
                claim_id=row["claim_id"],
                speech_id=row["speech_id"],
                part_id=row["part_id"],
                start_char=row["start_char"],
                end_char=row["end_char"],
                quote=row["quote"],
                restated=row["restated"],
                kind=ClaimKind(row["kind"]),
                voice=ClaimVoice(row["voice"]),
                reported_holder=row["reported_holder"],
                date=date.fromisoformat(row["date"][:10]),
                talker_id=row["talker_id"],
                speaker_name=row["speaker_name"],
                party=row["party"],
                house=row["house"],
                chamber=row["chamber"],
                debate_title=row["debate_title"],
            )
            for row in rows
        ]

    def options(self) -> ClaimSearchOptions:
        """Return the filter values in use and how much has been read."""
        with self._connect() as connection:
            speakers = connection.execute(
                f"""
                SELECT claims.talker_id, {_SPEAKER_SQL} AS speaker_name
                FROM (
                    SELECT DISTINCT talker_id FROM claims WHERE is_current = 1
                ) AS claims
                JOIN hansard_talkers AS talkers ON talkers.id = claims.talker_id
                ORDER BY talkers.last_name COLLATE NOCASE, talkers.first_name COLLATE NOCASE
                """,  # noqa: S608 - only fixed SQL is interpolated
            ).fetchall()
            parties = connection.execute(
                "SELECT DISTINCT party FROM claims WHERE is_current = 1 AND party IS NOT NULL",
            ).fetchall()
            totals = connection.execute(
                """
                SELECT COUNT(*) AS claim_count, MIN(date) AS first_date, MAX(date) AS latest_date,
                       (SELECT COUNT(DISTINCT speech_id) FROM claim_extraction_runs
                        WHERE status = 'completed') AS speeches_read,
                       (SELECT COUNT(DISTINCT speech_id) FROM hansard_speech_parts
                        WHERE type = 'speech') AS speeches_saved
                FROM claims
                WHERE is_current = 1
                """,
            ).fetchone()
        return ClaimSearchOptions(
            speakers=tuple(
                FilterChoice(value=row["talker_id"], label=row["speaker_name"]) for row in speakers
            ),
            parties=tuple(
                FilterChoice(value=value, label=label)
                for value, label in party_choices(row["party"] for row in parties)
            ),
            claim_count=totals["claim_count"],
            speeches_read=totals["speeches_read"],
            speeches_saved=totals["speeches_saved"],
            first_date=_day(totals["first_date"]),
            latest_date=_day(totals["latest_date"]),
        )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a read-only connection and check that claims have been indexed."""
        try:
            connection = sqlite3.connect(self._database_uri, uri=True)
        except sqlite3.OperationalError as exc:
            raise ClaimsUnavailableError("The Hansard database could not be opened.") from exc
        try:
            connection.row_factory = sqlite3.Row
            tables = {
                row[0]
                for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
            }
            if not tables.issuperset(_REQUIRED_TABLES):
                raise ClaimsUnavailableError(
                    "No claims are ready to search yet. Run `ddd-policy-tracer claims extract`, "
                    "then `ddd-policy-tracer claims index`.",
                )
            connection.enable_load_extension(True)
            sqlite_vec.load(connection)
            connection.enable_load_extension(False)
            yield connection
        finally:
            connection.close()


def _day(value: str | None) -> date | None:
    """Read a stored date, ignoring any time after it."""
    return date.fromisoformat(value[:10]) if value else None
