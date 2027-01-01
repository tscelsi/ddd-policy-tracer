"""Choose and load the saved speeches that claims are extracted from."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import aiosqlite

from ddd_policy_tracer.ingestion.hansard.part_repository import SQLitePartRepository
from ddd_policy_tracer.ingestion.hansard.party_history import party_on
from ddd_policy_tracer.utils.db_manager import DbManager

from .models import SpeechToRead

# Debate categories that record procedure and never argue about policy.
EXCLUDED_CATEGORIES = ("NOTICES", "DISTINGUISHED VISITORS")


@dataclass(frozen=True)
class SpeechSelection:
    """Which speeches to extract; with no phrases or IDs, every eligible speech."""

    phrases: tuple[str, ...] = ()
    speech_ids: tuple[str, ...] = ()
    limit: int | None = None


class AbstractSpeechSource(Protocol):
    """Port for reading saved speeches."""

    async def list_speech_ids(self, selection: SpeechSelection) -> list[str]:
        """List the eligible speeches a selection covers, oldest first, ignoring its limit."""
        ...

    async def get_speech(self, speech_id: str) -> SpeechToRead:
        """Load one speech with its speaker's name and party on the day."""
        ...


class SQLiteSpeechSource(AbstractSpeechSource):
    """Read speeches from the Hansard tables in SQLite."""

    def __init__(self, database: DbManager) -> None:
        """Bind the source to a database."""
        self._database = database
        self._parts = SQLitePartRepository(database)

    async def list_speech_ids(self, selection: SpeechSelection) -> list[str]:
        """List the eligible speeches a selection covers, oldest first, ignoring its limit."""
        connection = await self._database.get_db()
        phrase_filter = " OR ".join(
            "instr(lower(speech_content), ?) > 0" for _ in selection.phrases
        )
        # Only fixed SQL and placeholders are interpolated; every value is a parameter.
        cursor = await connection.execute(
            f"""
            SELECT speech_id
            FROM hansard_speech_parts
            WHERE type = 'speech'
              AND speech_part_type != 'interjection'
              AND trim(talker_id) != ''
              AND upper(debate_category) NOT IN (?, ?)
              AND ({phrase_filter or "1 = 1"})
            GROUP BY speech_id
            ORDER BY min(date), speech_id
            """,  # noqa: S608
            (*EXCLUDED_CATEGORIES, *(phrase.lower() for phrase in selection.phrases)),
        )
        found = [str(row[0]) for row in await cursor.fetchall()]
        if not selection.speech_ids:
            return found
        wanted = set(selection.speech_ids)
        return [speech_id for speech_id in found if speech_id in wanted]

    async def get_speech(self, speech_id: str) -> SpeechToRead:
        """Load one speech with its speaker's name and party on the day."""
        parts = tuple(await self._parts.list_parts_of_speech(speech_id))
        if not parts:
            raise LookupError(f"speech {speech_id} has no saved parts")
        opening = parts[0]
        connection = await self._database.get_db()
        cursor = await connection.execute(
            "SELECT name, party FROM hansard_talkers WHERE id = ?",
            (opening.talker_id,),
        )
        talker = await cursor.fetchone()
        name, latest_party = (talker[0], talker[1]) if talker is not None else (None, None)
        return SpeechToRead(
            speech_id=speech_id,
            parts=parts,
            speaker=name or "Unknown speaker",
            party=party_on(
                opening.talker_id,
                opening.date,
                await _party_near(connection, opening.talker_id, opening.date.isoformat())
                or latest_party,
            ),
        )


async def _party_near(
    connection: aiosqlite.Connection,
    talker_id: str,
    day: str,
) -> str | None:
    """Find the party recorded for a member closest to a day.

    The talker table holds only the latest party, while each chunk keeps the one its
    proceedings record gave.
    """
    cursor = await connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'document_chunks'",
    )
    if await cursor.fetchone() is None:
        return None
    cursor = await connection.execute(
        """
        SELECT party
        FROM document_chunks
        WHERE talker_id = ? AND party IS NOT NULL AND party != '' AND published_at IS NOT NULL
        GROUP BY substr(published_at, 1, 10), party
        ORDER BY abs(julianday(substr(published_at, 1, 10)) - julianday(?)),
                 max(is_current) DESC, count(*) DESC, party
        LIMIT 1
        """,
        (talker_id, day),
    )
    row = await cursor.fetchone()
    return str(row[0]) if row is not None else None
