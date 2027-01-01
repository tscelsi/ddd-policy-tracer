"""Find, and on request correct, saved passages and claims with the wrong party."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Protocol

from ddd_policy_tracer.utils.db_manager import DbManager

from .party_history import PARTY_HISTORIES, party_on

# Saved tables that hold a member's party beside a date, and the columns with that date and
# the row's ID.
_LABELLED_TABLES = {"document_chunks": ("published_at", "chunk_id"), "claims": ("date", "claim_id")}


@dataclass(frozen=True)
class PartyCorrection:
    """Rows in one table that give a member the wrong party on one day."""

    table: str
    talker_id: str
    day: date
    recorded: str | None
    correct: str | None
    row_ids: tuple[str, ...]


class AbstractPartyLabelRepository(Protocol):
    """Port for the party labels saved with passages and claims."""

    async def find_wrong(self) -> list[PartyCorrection]:
        """Return every saved label that differs from the member's checked history."""
        ...

    async def correct(self, corrections: list[PartyCorrection]) -> None:
        """Save the right party for every row, all or none."""
        ...


class SQLitePartyLabelRepository(AbstractPartyLabelRepository):
    """Read and correct party labels in the Hansard database."""

    def __init__(self, database: DbManager) -> None:
        """Bind the repository to a database."""
        self._database = database

    async def find_wrong(self) -> list[PartyCorrection]:
        """Return every saved label that differs from the member's checked history."""
        connection = await self._database.get_db()
        wrong: dict[tuple[str, str, date, str | None], list[str]] = {}
        for table, (day_column, id_column) in _LABELLED_TABLES.items():
            cursor = await connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (table,),
            )
            if await cursor.fetchone() is None:
                continue
            cursor = await connection.execute(
                f"""
                SELECT lower(talker_id), substr({day_column}, 1, 10), party, {id_column}
                FROM {table}
                WHERE lower(talker_id) IN ({", ".join("?" * len(PARTY_HISTORIES))})
                  AND {day_column} IS NOT NULL
                ORDER BY 1, 2
                """,  # noqa: S608 - only fixed names are interpolated
                tuple(PARTY_HISTORIES),
            )
            for talker_id, day_text, party, row_id in await cursor.fetchall():
                day = date.fromisoformat(day_text)
                if party_on(talker_id, day, party) != party:
                    wrong.setdefault((table, talker_id, day, party), []).append(row_id)
        return [
            PartyCorrection(
                table=table,
                talker_id=talker_id,
                day=day,
                recorded=party,
                correct=party_on(talker_id, day, party),
                row_ids=tuple(row_ids),
            )
            for (table, talker_id, day, party), row_ids in wrong.items()
        ]

    async def correct(self, corrections: list[PartyCorrection]) -> None:
        """Save the right party for every row, all or none."""
        async with self._database.with_transaction() as connection:
            for correction in corrections:
                id_column = _LABELLED_TABLES[correction.table][1]
                await connection.executemany(
                    f"UPDATE {correction.table} SET party = ? WHERE {id_column} = ?",  # noqa: S608
                    [(correction.correct, row_id) for row_id in correction.row_ids],
                )
                if correction.table == "document_chunks":
                    # Passages also keep the whole member record they were made from.
                    await connection.executemany(
                        """
                        UPDATE document_chunks
                        SET metadata = json_set(metadata, '$.doc_metadata.talker.party', ?)
                        WHERE chunk_id = ?
                          AND json_valid(metadata)
                          AND json_type(metadata, '$.doc_metadata.talker') = 'object'
                        """,
                        [(correction.correct, row_id) for row_id in correction.row_ids],
                    )


async def correct_party_labels(
    labels: AbstractPartyLabelRepository,
    *,
    apply: bool,
) -> list[PartyCorrection]:
    """Return the wrong labels, correcting them only when asked to."""
    corrections = await labels.find_wrong()
    if apply and corrections:
        await labels.correct(corrections)
    return corrections
