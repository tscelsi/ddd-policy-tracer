"""Repository for speech parts in the Hansard dataset."""

import json
from datetime import date as date_type
from pathlib import Path
from typing import Protocol

import aiosqlite
from pymongo import AsyncMongoClient

from ddd_policy_tracer.utils.db_manager import DbManager

from .models import (
    ChamberType,
    HouseType,
    PartType,
    SpeechPart,
    SpeechPartType,
)

__all__ = [
    "AbstractPartRepository",
    "ChamberType",
    "HouseType",
    "MongoPartRepository",
    "PartType",
    "SQLPartRepository",
    "SQLitePartRepository",
    "SpeechPart",
    "SpeechPartType",
]


class AbstractPartRepository(Protocol):
    """Protocol for a repository of speech parts from the Hansard dataset."""

    async def save_speech_parts(self, parts: list[SpeechPart]) -> None:
        """Upsert speech parts by stable Hansard part ID."""
        ...

    async def replace_sitting_day_parts(self, parts: list[SpeechPart]) -> None:
        """Replace every stored part for the sitting days (date and house) the parts cover.

        Re-parsing a proceedings record can drop or renumber parts, so the sitting
        day's previous parts are removed before the new ones are saved.
        """
        ...

    async def list_all_speech_parts(self) -> list[SpeechPart]:
        """List all speech parts in the repository."""
        ...


class MongoPartRepository(AbstractPartRepository):
    """Repository implementation for speech parts using MongoDB as the backend."""

    def __init__(
        self,
        mongo_client: AsyncMongoClient,
        db_name: str = "hansard",
    ) -> None:
        """Initialize the repository with a MongoDB client and database name."""
        self.db = mongo_client[db_name]
        self.collection = self.db["parts"]

    async def save_speech_parts(self, parts: list[SpeechPart]) -> None:
        """Upsert speech parts by stable Hansard part ID."""
        from pymongo.operations import ReplaceOne

        operations = [
            ReplaceOne({"id": part.part_id}, part.model_dump(mode="json"), upsert=True)
            for part in parts
        ]
        if operations:
            await self.collection.bulk_write(operations)

    async def replace_sitting_day_parts(self, parts: list[SpeechPart]) -> None:
        """Remove the covered sitting days' parts, then save the new parts."""
        for sitting_date, house in _sitting_days(parts):
            await self.collection.delete_many(
                {"date": sitting_date.isoformat(), "house": house.value},
            )
        await self.save_speech_parts(parts)

    async def list_all_speech_parts(self) -> list[SpeechPart]:
        """List all speech parts in the repository."""
        parts: list[SpeechPart] = []
        curs = self.collection.find({"type": "speech"})
        async for doc in curs:
            doc.pop("_id", None)
            parts.append(SpeechPart.model_validate(doc))
        return parts


class SQLitePartRepository(AbstractPartRepository):
    """Persist and retrieve Hansard speech parts in SQLite."""

    def __init__(
        self,
        database: DbManager | str | Path | aiosqlite.Connection,
    ) -> None:
        """Bind the repository to a database manager, path, or connection."""
        self._database = database

    async def _connection(self) -> aiosqlite.Connection:
        """Return the configured SQLite connection and ensure the table exists."""
        if isinstance(self._database, aiosqlite.Connection):
            connection = self._database
        elif isinstance(self._database, DbManager):
            connection = await self._database.get_db()
        else:
            connection = await aiosqlite.connect(str(self._database))
        await connection.execute(
            """
            CREATE TABLE IF NOT EXISTS hansard_speech_parts (
                id TEXT PRIMARY KEY,
                date TEXT NOT NULL,
                bill_ids TEXT,
                house TEXT NOT NULL,
                chamber TEXT NOT NULL,
                type TEXT NOT NULL,
                debate_category TEXT NOT NULL,
                debate_seq INTEGER NOT NULL,
                subdebate_1_title TEXT NOT NULL,
                subdebate_1_info TEXT,
                subdebate_1_seq INTEGER,
                subdebate_2_title TEXT,
                subdebate_2_info TEXT,
                subdebate_2_seq INTEGER,
                speech_id TEXT NOT NULL,
                speech_seq INTEGER NOT NULL,
                part_seq INTEGER NOT NULL,
                talker_id TEXT NOT NULL,
                speech_content TEXT NOT NULL,
                speech_part_type TEXT NOT NULL
            )
            """,
        )
        await connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_hansard_speech_parts_speech
            ON hansard_speech_parts (speech_id, part_seq)
            """,
        )
        await connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_hansard_speech_parts_sitting_day
            ON hansard_speech_parts (date, house)
            """,
        )
        await connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_hansard_speech_parts_talker
            ON hansard_speech_parts (talker_id)
            """,
        )
        return connection

    async def save_speech_parts(self, parts: list[SpeechPart]) -> None:
        """Upsert speech parts by stable Hansard part ID."""
        connection = await self._connection()
        try:
            await self._upsert(connection, parts)
            await connection.commit()
        except BaseException:
            await connection.rollback()
            raise
        finally:
            if not isinstance(self._database, (DbManager, aiosqlite.Connection)):
                await connection.close()

    async def replace_sitting_day_parts(self, parts: list[SpeechPart]) -> None:
        """Atomically swap the covered sitting days' stored parts for the new parts."""
        connection = await self._connection()
        try:
            for sitting_date, house in _sitting_days(parts):
                await connection.execute(
                    "DELETE FROM hansard_speech_parts WHERE date = ? AND house = ?",
                    (sitting_date.isoformat(), house.value),
                )
            await self._upsert(connection, parts)
            await connection.commit()
        except BaseException:
            await connection.rollback()
            raise
        finally:
            if not isinstance(self._database, (DbManager, aiosqlite.Connection)):
                await connection.close()

    async def _upsert(
        self,
        connection: aiosqlite.Connection,
        parts: list[SpeechPart],
    ) -> None:
        """Insert or update parts on an open connection without committing."""
        await connection.executemany(
            """
            INSERT INTO hansard_speech_parts (
                id, date, bill_ids, house, chamber, type,
                debate_category, debate_seq, subdebate_1_title,
                subdebate_1_info, subdebate_1_seq, subdebate_2_title,
                subdebate_2_info, subdebate_2_seq, speech_id, speech_seq,
                part_seq, talker_id, speech_content, speech_part_type
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                date = excluded.date,
                bill_ids = excluded.bill_ids,
                house = excluded.house,
                chamber = excluded.chamber,
                type = excluded.type,
                debate_category = excluded.debate_category,
                debate_seq = excluded.debate_seq,
                subdebate_1_title = excluded.subdebate_1_title,
                subdebate_1_info = excluded.subdebate_1_info,
                subdebate_1_seq = excluded.subdebate_1_seq,
                subdebate_2_title = excluded.subdebate_2_title,
                subdebate_2_info = excluded.subdebate_2_info,
                subdebate_2_seq = excluded.subdebate_2_seq,
                speech_id = excluded.speech_id,
                speech_seq = excluded.speech_seq,
                part_seq = excluded.part_seq,
                talker_id = excluded.talker_id,
                speech_content = excluded.speech_content,
                speech_part_type = excluded.speech_part_type
            """,
            [self._part_parameters(part) for part in parts],
        )

    async def list_all_speech_parts(self) -> list[SpeechPart]:
        """List persisted speech parts ordered by date and sequence."""
        connection = await self._connection()
        try:
            connection.row_factory = aiosqlite.Row
            cursor = await connection.execute(
                """
                SELECT id, date, bill_ids, house, chamber, type,
                       debate_category, debate_seq, subdebate_1_title,
                       subdebate_1_info, subdebate_1_seq, subdebate_2_title,
                       subdebate_2_info, subdebate_2_seq, speech_id, speech_seq,
                       part_seq, talker_id, speech_content, speech_part_type
                FROM hansard_speech_parts
                WHERE type = 'speech'
                ORDER BY date, debate_seq, subdebate_1_seq,
                         subdebate_2_seq, speech_seq, part_seq
                """,
            )
            rows = await cursor.fetchall()
            return [self._part_from_row(row) for row in rows]
        finally:
            if not isinstance(self._database, (DbManager, aiosqlite.Connection)):
                await connection.close()

    @staticmethod
    def _part_parameters(part: SpeechPart) -> tuple[object, ...]:
        """Serialize one speech part for SQLite storage."""
        return (
            part.part_id,
            part.date.isoformat(),
            json.dumps(part.bill_ids) if part.bill_ids is not None else None,
            part.house.value,
            part.chamber.value,
            part.type.value,
            part.debate_category,
            part.debate_seq,
            part.subdebate_1_title,
            part.subdebate_1_info,
            part.subdebate_1_seq,
            part.subdebate_2_title,
            part.subdebate_2_info,
            part.subdebate_2_seq,
            part.speech_id,
            part.speech_seq,
            part.part_seq,
            part.talker_id,
            part.speech_content,
            part.speech_part_type.value,
        )

    @staticmethod
    def _part_from_row(row: aiosqlite.Row) -> SpeechPart:
        """Deserialize one SQLite row into a domain speech part."""
        bill_ids = json.loads(row["bill_ids"]) if row["bill_ids"] is not None else None
        date_value = row["date"]
        if isinstance(date_value, str):
            date_value = date_type.fromisoformat(date_value)
        return SpeechPart(
            date=date_value,
            bill_ids=bill_ids,
            house=HouseType(row["house"]),
            chamber=ChamberType(row["chamber"]),
            type=PartType(row["type"]),
            debate_category=row["debate_category"],
            debate_seq=row["debate_seq"],
            subdebate_1_title=row["subdebate_1_title"],
            subdebate_1_info=row["subdebate_1_info"],
            subdebate_1_seq=row["subdebate_1_seq"],
            subdebate_2_title=row["subdebate_2_title"],
            subdebate_2_info=row["subdebate_2_info"],
            subdebate_2_seq=row["subdebate_2_seq"],
            speech_seq=row["speech_seq"],
            part_seq=row["part_seq"],
            talker_id=row["talker_id"],
            speech_content=row["speech_content"],
            speech_part_type=SpeechPartType(row["speech_part_type"]),
        )


def _sitting_days(parts: list[SpeechPart]) -> list[tuple[date_type, HouseType]]:
    """Return the distinct sitting days (date and house) covered by the parts."""
    return sorted({(part.date, part.house) for part in parts})


SQLPartRepository = SQLitePartRepository
