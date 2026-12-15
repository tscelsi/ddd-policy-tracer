"""Read-side queries for browsing persisted document chunks."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ChunkFilters:
    """Constrain chunk browsing to matching source and parliamentary metadata."""

    source_id: str | None = None
    party: str | None = None
    electorate: str | None = None
    house: str | None = None
    category: str | None = None
    speaker_id: str | None = None
    bill_id: str | None = None
    date_from: str | None = None
    date_to: str | None = None
    query: str | None = None


@dataclass(frozen=True)
class ChunkRecord:
    """Represent one stored text passage with its source and parliamentary provenance."""

    chunk_id: str
    source_id: str
    source_document_id: str
    chunk_index: int
    chunk_text: str
    published_at: str | None
    speaker_name: str | None
    talker_id: str | None
    party: str | None
    electorate: str | None
    house: str | None
    chamber: str | None
    bill_ids: list[str]
    debate_category: str | None
    debate_titles: list[str]
    speech_part_type: str | None
    speech_id: str | None


@dataclass(frozen=True)
class ChunkPage:
    """Represent one page of chunk results and its matching result count."""

    items: list[ChunkRecord]
    page: int
    page_size: int
    total: int


@dataclass(frozen=True)
class SpeakerRecord:
    """Represent a speaker and current-corpus counts for their stored chunks."""

    talker_id: str
    speaker_name: str
    party: str | None
    electorate: str | None
    house: str | None
    chunk_count: int
    speech_count: int


@dataclass(frozen=True)
class SpeakerPage:
    """Represent one page of speakers and its matching result count."""

    items: list[SpeakerRecord]
    page: int
    page_size: int
    total: int


@dataclass(frozen=True)
class BillRecord:
    """Represent a bill reference and the chunks that are tagged with it."""

    bill_id: str
    associated_debate_title: str | None
    chunk_count: int
    source_document_count: int
    speaker_count: int
    latest_date: str | None


@dataclass(frozen=True)
class BillPage:
    """Represent one page of bill references and its matching result count."""

    items: list[BillRecord]
    page: int
    page_size: int
    total: int


@dataclass(frozen=True)
class PartyCount:
    """Represent a party's share of the current chunk corpus."""

    party: str
    chunk_count: int


@dataclass(frozen=True)
class CorpusOverview:
    """Summarize current chunks and their available source metadata."""

    chunk_count: int
    speaker_count: int
    source_document_count: int
    bill_count: int
    first_date: str | None
    latest_date: str | None
    party_counts: list[PartyCount]


class SQLiteChunkExplorer:
    """Query current chunks; generated predicates use fixed columns and bound values."""

    def __init__(self, database_path: Path) -> None:
        """Bind the read-side adapter to an existing SQLite chunk database."""
        resolved_path = database_path.resolve(strict=True)
        if not resolved_path.is_file():
            raise FileNotFoundError(f"Chunk database is not a file: {resolved_path}")
        self._database_uri = f"{resolved_path.as_uri()}?mode=ro"

    def list_filter_options(self) -> dict[str, list[str]]:
        """Return distinct current metadata values that can filter browse results."""
        with closing(self._connect()) as connection:
            return {
                "sources": self._distinct_values(connection, "source_id"),
                "parties": self._distinct_values(connection, "party"),
                "electorates": self._distinct_values(connection, "electorate"),
                "houses": self._distinct_values(connection, "house"),
                "categories": self._distinct_values(connection, "debate_category"),
            }

    def overview(self) -> CorpusOverview:
        """Summarize current chunks, speakers, source records, bills, and parties."""
        with closing(self._connect()) as connection:
            totals = connection.execute(
                """
                SELECT COUNT(*) AS chunk_count,
                       COUNT(DISTINCT talker_id) AS speaker_count,
                       COUNT(DISTINCT source_document_id) AS source_document_count,
                       MIN(published_at) AS first_date,
                       MAX(published_at) AS latest_date
                FROM document_chunks
                WHERE is_current = 1
                """,
            ).fetchone()
            bill_count = connection.execute(
                """
                SELECT COUNT(DISTINCT bills.value)
                FROM document_chunks AS chunks
                JOIN json_each(COALESCE(chunks.bill_ids, '[]')) AS bills
                WHERE chunks.is_current = 1
                """,
            ).fetchone()[0]
            party_rows = connection.execute(
                """
                SELECT party, COUNT(*) AS chunk_count
                FROM document_chunks
                WHERE is_current = 1
                  AND party IS NOT NULL AND party != ''
                GROUP BY party
                ORDER BY chunk_count DESC, party
                """,
            ).fetchall()
        return CorpusOverview(
            chunk_count=int(totals["chunk_count"]),
            speaker_count=int(totals["speaker_count"]),
            source_document_count=int(totals["source_document_count"]),
            bill_count=int(bill_count),
            first_date=_optional_text(totals["first_date"]),
            latest_date=_optional_text(totals["latest_date"]),
            party_counts=[
                PartyCount(party=str(row["party"]), chunk_count=int(row["chunk_count"]))
                for row in party_rows
            ],
        )

    def list_chunks(
        self,
        filters: ChunkFilters,
        *,
        page: int,
        page_size: int,
    ) -> ChunkPage:
        """Return a filtered page of current chunks, newest source dates first."""
        where_sql, values = _where_clause(filters)
        offset = (page - 1) * page_size
        with closing(self._connect()) as connection:
            total = int(
                connection.execute(
                    f"SELECT COUNT(*) FROM document_chunks AS dc WHERE {where_sql}",  # noqa: S608
                    values,
                ).fetchone()[0],
            )
            rows = connection.execute(
                f"""
                SELECT dc.chunk_id, dc.source_id, dc.source_document_id,
                       dc.chunk_index, dc.chunk_text, dc.published_at,
                       dc.speaker_name, dc.talker_id, dc.party, dc.electorate,
                       dc.house, dc.chamber, dc.bill_ids, dc.debate_category,
                       dc.debate_titles, dc.speech_part_type, dc.speech_id
                FROM document_chunks AS dc
                WHERE {where_sql}
                ORDER BY dc.published_at DESC, dc.chunk_id
                LIMIT ? OFFSET ?
                """,  # noqa: S608
                (*values, page_size, offset),
            ).fetchall()
        return ChunkPage(
            items=[_chunk_record(row) for row in rows],
            page=page,
            page_size=page_size,
            total=total,
        )

    def get_chunk(self, chunk_id: str) -> ChunkRecord | None:
        """Return one current chunk by its stable identifier when it exists."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT chunk_id, source_id, source_document_id, chunk_index,
                       chunk_text, published_at, speaker_name, talker_id,
                       party, electorate, house, chamber, bill_ids,
                       debate_category, debate_titles, speech_part_type, speech_id
                FROM document_chunks
                WHERE chunk_id = ? AND is_current = 1
                """,
                (chunk_id,),
            ).fetchone()
        return _chunk_record(row) if row is not None else None

    def list_speakers(
        self,
        *,
        query: str | None,
        party: str | None,
        electorate: str | None,
        house: str | None,
        date_from: str | None,
        date_to: str | None,
        page: int,
        page_size: int,
    ) -> SpeakerPage:
        """Return speakers ranked by matching chunk count with latest metadata."""
        filters = ChunkFilters(
            party=party,
            electorate=electorate,
            house=house,
            date_from=date_from,
            date_to=date_to,
        )
        where_sql, values = _where_clause(filters)
        if query:
            where_sql += (
                " AND (dc.speaker_name LIKE ? ESCAPE '\\' OR dc.talker_id LIKE ? ESCAPE '\\')"
            )
            pattern = f"%{_escape_like(query)}%"
            values = (*values, pattern, pattern)
        offset = (page - 1) * page_size
        with closing(self._connect()) as connection:
            total = int(
                connection.execute(
                    f"""
                    SELECT COUNT(DISTINCT dc.talker_id)
                    FROM document_chunks AS dc
                    WHERE {where_sql} AND dc.talker_id IS NOT NULL
                    """,  # noqa: S608
                    values,
                ).fetchone()[0],
            )
            rows = connection.execute(
                f"""
                WITH filtered AS (
                    SELECT dc.*
                    FROM document_chunks AS dc
                    WHERE {where_sql} AND dc.talker_id IS NOT NULL
                ),
                stats AS (
                    SELECT talker_id, COUNT(*) AS chunk_count,
                           COUNT(DISTINCT speech_id) AS speech_count
                    FROM filtered
                    GROUP BY talker_id
                ),
                ranked AS (
                    SELECT filtered.*,
                           ROW_NUMBER() OVER (
                               PARTITION BY talker_id
                               ORDER BY published_at DESC, chunk_id DESC
                           ) AS row_number
                    FROM filtered
                )
                SELECT ranked.talker_id, ranked.speaker_name, ranked.party,
                       ranked.electorate, ranked.house, stats.chunk_count,
                       stats.speech_count
                FROM ranked
                JOIN stats ON stats.talker_id = ranked.talker_id
                WHERE ranked.row_number = 1
                ORDER BY ranked.speaker_name COLLATE NOCASE, ranked.talker_id
                LIMIT ? OFFSET ?
                """,  # noqa: S608
                (*values, page_size, offset),
            ).fetchall()
        return SpeakerPage(
            items=[
                SpeakerRecord(
                    talker_id=str(row["talker_id"]),
                    speaker_name=str(row["speaker_name"] or "Unknown speaker"),
                    party=_optional_text(row["party"]),
                    electorate=_optional_text(row["electorate"]),
                    house=_optional_text(row["house"]),
                    chunk_count=int(row["chunk_count"]),
                    speech_count=int(row["speech_count"]),
                )
                for row in rows
            ],
            page=page,
            page_size=page_size,
            total=total,
        )

    def get_speaker(self, talker_id: str) -> SpeakerRecord | None:
        """Return the latest stored identity and corpus counts for one speaker."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                WITH filtered AS (
                    SELECT *
                    FROM document_chunks
                    WHERE is_current = 1 AND talker_id = ?
                ),
                stats AS (
                    SELECT COUNT(*) AS chunk_count,
                           COUNT(DISTINCT speech_id) AS speech_count
                    FROM filtered
                )
                SELECT filtered.talker_id, filtered.speaker_name, filtered.party,
                       filtered.electorate, filtered.house, stats.chunk_count,
                       stats.speech_count
                FROM filtered, stats
                ORDER BY filtered.published_at DESC, filtered.chunk_id DESC
                LIMIT 1
                """,
                (talker_id,),
            ).fetchone()
        if row is None:
            return None
        return SpeakerRecord(
            talker_id=str(row["talker_id"]),
            speaker_name=str(row["speaker_name"] or "Unknown speaker"),
            party=_optional_text(row["party"]),
            electorate=_optional_text(row["electorate"]),
            house=_optional_text(row["house"]),
            chunk_count=int(row["chunk_count"]),
            speech_count=int(row["speech_count"]),
        )

    def list_bills(
        self,
        filters: ChunkFilters,
        *,
        page: int,
        page_size: int,
    ) -> BillPage:
        """Return bill references aggregated from the current chunks' bill IDs."""
        where_sql, values = _where_clause(filters, include_query=False)
        if filters.query:
            where_sql += (
                " AND (bills.value LIKE ? ESCAPE '\\' "
                "OR dc.chunk_text LIKE ? ESCAPE '\\' "
                "OR dc.speaker_name LIKE ? ESCAPE '\\' "
                "OR dc.debate_titles LIKE ? ESCAPE '\\')"
            )
            pattern = f"%{_escape_like(filters.query)}%"
            values = (*values, pattern, pattern, pattern, pattern)
        offset = (page - 1) * page_size
        with closing(self._connect()) as connection:
            join_sql = """
                FROM document_chunks AS dc
                JOIN json_each(COALESCE(dc.bill_ids, '[]')) AS bills
            """
            total = int(
                connection.execute(
                    f"""
                    SELECT COUNT(DISTINCT bills.value)
                    {join_sql}
                    WHERE {where_sql}
                    """,
                    values,
                ).fetchone()[0],
            )
            rows = connection.execute(
                f"""
                SELECT bills.value AS bill_id,
                       MAX(json_extract(dc.debate_titles, '$[0]'))
                           AS associated_debate_title,
                       COUNT(*) AS chunk_count,
                       COUNT(DISTINCT dc.source_document_id) AS source_document_count,
                       COUNT(DISTINCT dc.talker_id) AS speaker_count,
                       MAX(dc.published_at) AS latest_date
                {join_sql}
                WHERE {where_sql}
                GROUP BY bills.value
                ORDER BY chunk_count DESC, latest_date DESC, bills.value
                LIMIT ? OFFSET ?
                """,
                (*values, page_size, offset),
            ).fetchall()
        return BillPage(
            items=[
                BillRecord(
                    bill_id=str(row["bill_id"]),
                    associated_debate_title=_optional_text(
                        row["associated_debate_title"],
                    ),
                    chunk_count=int(row["chunk_count"]),
                    source_document_count=int(row["source_document_count"]),
                    speaker_count=int(row["speaker_count"]),
                    latest_date=_optional_text(row["latest_date"]),
                )
                for row in rows
            ],
            page=page,
            page_size=page_size,
            total=total,
        )

    def get_bill(self, bill_id: str) -> BillRecord | None:
        """Summarize chunks tagged with one bill reference."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT bills.value AS bill_id,
                       MAX(json_extract(dc.debate_titles, '$[0]'))
                           AS associated_debate_title,
                       COUNT(*) AS chunk_count,
                       COUNT(DISTINCT dc.source_document_id) AS source_document_count,
                       COUNT(DISTINCT dc.talker_id) AS speaker_count,
                       MAX(dc.published_at) AS latest_date
                FROM document_chunks AS dc
                JOIN json_each(COALESCE(dc.bill_ids, '[]')) AS bills
                WHERE dc.is_current = 1 AND bills.value = ?
                GROUP BY bills.value
                """,
                (bill_id,),
            ).fetchone()
        if row is None:
            return None
        return BillRecord(
            bill_id=str(row["bill_id"]),
            associated_debate_title=_optional_text(row["associated_debate_title"]),
            chunk_count=int(row["chunk_count"]),
            source_document_count=int(row["source_document_count"]),
            speaker_count=int(row["speaker_count"]),
            latest_date=_optional_text(row["latest_date"]),
        )

    def _connect(self) -> sqlite3.Connection:
        """Open an independent read-only connection to the chunk database."""
        connection = sqlite3.connect(self._database_uri, uri=True)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        return connection

    @staticmethod
    def _distinct_values(connection: sqlite3.Connection, column: str) -> list[str]:
        """Return ordered non-empty current values from one known metadata column."""
        queries = {
            "source_id": """
                SELECT DISTINCT source_id
                FROM document_chunks
                WHERE is_current = 1 AND source_id IS NOT NULL AND source_id != ''
                ORDER BY source_id COLLATE NOCASE
            """,
            "party": """
                SELECT DISTINCT party
                FROM document_chunks
                WHERE is_current = 1 AND party IS NOT NULL AND party != ''
                ORDER BY party COLLATE NOCASE
            """,
            "electorate": """
                SELECT DISTINCT electorate
                FROM document_chunks
                WHERE is_current = 1 AND electorate IS NOT NULL AND electorate != ''
                ORDER BY electorate COLLATE NOCASE
            """,
            "house": """
                SELECT DISTINCT house
                FROM document_chunks
                WHERE is_current = 1 AND house IS NOT NULL AND house != ''
                ORDER BY house COLLATE NOCASE
            """,
            "debate_category": """
                SELECT DISTINCT debate_category
                FROM document_chunks
                WHERE is_current = 1
                  AND debate_category IS NOT NULL AND debate_category != ''
                ORDER BY debate_category COLLATE NOCASE
            """,
        }
        query = queries.get(column)
        if query is None:
            raise ValueError(f"Unsupported chunk metadata column: {column}")
        rows = connection.execute(query).fetchall()
        return [str(row[0]) for row in rows]


def _where_clause(
    filters: ChunkFilters,
    *,
    include_query: bool = True,
) -> tuple[str, tuple[str, ...]]:
    """Build a parameterized current-chunk predicate from browse filters."""
    clauses = ["dc.is_current = 1"]
    values: list[str] = []
    for column, value in (
        ("source_id", filters.source_id),
        ("party", filters.party),
        ("electorate", filters.electorate),
        ("house", filters.house),
        ("debate_category", filters.category),
        ("talker_id", filters.speaker_id),
    ):
        if value:
            clauses.append(f"dc.{column} = ?")
            values.append(value)
    if filters.bill_id:
        clauses.append(
            "EXISTS (SELECT 1 FROM json_each(COALESCE(dc.bill_ids, '[]')) "
            "WHERE json_each.value = ?)",
        )
        values.append(filters.bill_id)
    if filters.date_from:
        clauses.append("dc.published_at >= ?")
        values.append(filters.date_from)
    if filters.date_to:
        clauses.append("dc.published_at < date(?, '+1 day')")
        values.append(filters.date_to)
    if filters.query and include_query:
        clauses.append(
            "(dc.chunk_text LIKE ? ESCAPE '\\' "
            "OR dc.speaker_name LIKE ? ESCAPE '\\' "
            "OR dc.debate_titles LIKE ? ESCAPE '\\')",
        )
        pattern = f"%{_escape_like(filters.query)}%"
        values.extend((pattern, pattern, pattern))
    return " AND ".join(clauses), tuple(values)


def _chunk_record(row: sqlite3.Row) -> ChunkRecord:
    """Convert one database row into a chunk record with decoded JSON metadata."""
    return ChunkRecord(
        chunk_id=str(row["chunk_id"]),
        source_id=str(row["source_id"]),
        source_document_id=str(row["source_document_id"]),
        chunk_index=int(row["chunk_index"]),
        chunk_text=str(row["chunk_text"]),
        published_at=_optional_text(row["published_at"]),
        speaker_name=_optional_text(row["speaker_name"]),
        talker_id=_optional_text(row["talker_id"]),
        party=_optional_text(row["party"]),
        electorate=_optional_text(row["electorate"]),
        house=_optional_text(row["house"]),
        chamber=_optional_text(row["chamber"]),
        bill_ids=_json_string_list(row["bill_ids"], "bill_ids"),
        debate_category=_optional_text(row["debate_category"]),
        debate_titles=_json_string_list(row["debate_titles"], "debate_titles"),
        speech_part_type=_optional_text(row["speech_part_type"]),
        speech_id=_optional_text(row["speech_id"]),
    )


def _json_string_list(value: object, column: str) -> list[str]:
    """Decode a stored JSON string array and report malformed chunk metadata."""
    if value is None:
        return []
    if not isinstance(value, str):
        raise TypeError(f"Chunk metadata {column} must be stored as JSON text.")
    decoded = json.loads(value)
    if not isinstance(decoded, list) or not all(isinstance(item, str) for item in decoded):
        raise ValueError(f"Chunk metadata {column} must contain a JSON string array.")
    return decoded


def _optional_text(value: object) -> str | None:
    """Represent a nullable SQLite text value as an optional string."""
    return str(value) if value is not None else None


def _escape_like(value: str) -> str:
    """Escape SQL LIKE wildcards so searches treat user text literally."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
