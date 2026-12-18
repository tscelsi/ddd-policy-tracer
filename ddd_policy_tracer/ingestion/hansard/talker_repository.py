"""Repository for talkers in the Hansard dataset."""

from pathlib import Path
from typing import Protocol

import aiosqlite

from ddd_policy_tracer.utils.db_manager import DbManager

from .models import Talker


class AbstractTalkerRepository(Protocol):
    """Protocol for a repository of talkers in the Hansard dataset."""

    async def save_talkers(self, talkers: list[Talker]) -> None:
        """Upsert talkers by stable Hansard ID."""
        ...

    async def list_talkers(self) -> list[Talker]:
        """List all talkers in the repository."""
        ...


class InMemoryTalkerRepository(AbstractTalkerRepository):
    """In-memory repository for talkers, useful for testing."""

    def __init__(self, talkers: list[Talker] | None = None) -> None:
        """Initialize the repository with a list of talkers."""
        self.talkers = talkers or []

    async def save_talkers(self, talkers: list[Talker]) -> None:
        """Replace the in-memory catalog."""
        self.talkers = talkers

    async def list_talkers(self) -> list[Talker]:
        """List all talkers in the repository."""
        return self.talkers

    async def find_by_name(self, name: str) -> Talker | None:
        """Find a talker by exact name."""
        for talker in self.talkers:
            if talker.name == name:
                return talker
        return None


class SQLiteTalkerRepository(AbstractTalkerRepository):
    """Persist and retrieve Hansard talkers in SQLite."""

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
            CREATE TABLE IF NOT EXISTS hansard_talkers (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                first_name TEXT NOT NULL,
                last_name TEXT NOT NULL,
                electorate TEXT,
                party TEXT
            )
            """,
        )
        return connection

    async def save_talkers(self, talkers: list[Talker]) -> None:
        """Upsert talkers by stable Hansard ID."""
        connection = await self._connection()
        try:
            await connection.executemany(
                """
                INSERT INTO hansard_talkers
                    (id, name, first_name, last_name, electorate, party)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    first_name = excluded.first_name,
                    last_name = excluded.last_name,
                    electorate = excluded.electorate,
                    party = excluded.party
                """,
                [
                    (
                        talker.id,
                        talker.name,
                        talker.first_name,
                        talker.last_name,
                        talker.electorate,
                        talker.party,
                    )
                    for talker in talkers
                    if talker.id is not None
                ],
            )
            await connection.commit()
        finally:
            if not isinstance(self._database, (DbManager, aiosqlite.Connection)):
                await connection.close()

    async def list_talkers(self) -> list[Talker]:
        """List all persisted talkers ordered by name."""
        connection = await self._connection()
        try:
            connection.row_factory = aiosqlite.Row
            cursor = await connection.execute(
                """
                SELECT id, name, first_name, last_name, electorate, party
                FROM hansard_talkers
                ORDER BY name
                """,
            )
            rows = await cursor.fetchall()
            return [Talker(**dict(row)) for row in rows]
        finally:
            if not isinstance(self._database, (DbManager, aiosqlite.Connection)):
                await connection.close()

    async def find_by_name(self, name: str) -> Talker | None:
        """Find a talker by exact canonical name."""
        connection = await self._connection()
        try:
            connection.row_factory = aiosqlite.Row
            cursor = await connection.execute(
                """
                SELECT id, name, first_name, last_name, electorate, party
                FROM hansard_talkers
                WHERE name = ?
                """,
                (name,),
            )
            row = await cursor.fetchone()
            return Talker(**dict(row)) if row is not None else None
        finally:
            if not isinstance(self._database, (DbManager, aiosqlite.Connection)):
                await connection.close()


SQLTalkerRepository = SQLiteTalkerRepository
