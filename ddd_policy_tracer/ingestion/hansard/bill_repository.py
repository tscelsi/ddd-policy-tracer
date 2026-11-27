"""Module for managing the repository of bills in the Hansard dataset."""

from pathlib import Path
from typing import Protocol

import aiosqlite
from pymongo import AsyncMongoClient
from pymongo.operations import UpdateOne

from ddd_policy_tracer.ingestion.hansard.models import Bill
from ddd_policy_tracer.utils.db_manager import DbManager


class AbstractBillRepository(Protocol):
    """Port for a repository of bills in the Hansard dataset."""

    async def save_bills(self, bills: list[Bill]) -> None:
        """Save a list of bills to the repository."""
        ...

    async def list_bills(self) -> list[Bill]:
        """List all bills in the repository."""
        ...

    async def get_bill_by_id(self, id: str) -> Bill | None:
        """Get a bill by its ID from the repository."""
        ...


class MongoBillRepository(AbstractBillRepository):
    """Repository implementation for bills using MongoDB as the backend."""

    def __init__(self, client: AsyncMongoClient, db_name: str = "hansard") -> None:
        """Initialize the Mongo bill repository."""
        self.client = client
        self.db = client[db_name]
        self.collection = self.db["bills"]

    async def save_bills(self, bills: list[Bill]) -> None:
        """Save a list of bills to the repository."""
        operations: list[UpdateOne] = []
        for bill in bills:
            operations.append(
                UpdateOne(
                    {"id": bill.id},
                    {"$set": bill.model_dump()},
                    upsert=True,
                ),
            )
        if operations:
            await self.collection.bulk_write(operations)

    async def list_bills(self) -> list[Bill]:
        """List all bills in the repository."""
        bills: list[Bill] = []
        async for doc in self.collection.find():
            bill = Bill.model_validate(doc)
            bills.append(bill)
        return bills

    async def get_bill_by_id(self, id: str) -> Bill | None:
        """Get a bill by its ID from the repository."""
        doc = await self.collection.find_one({"id": id})
        if doc:
            return Bill.model_validate(doc)
        return None


class SQLiteBillRepository(AbstractBillRepository):
    """Persist and retrieve Hansard bills in SQLite."""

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
            CREATE TABLE IF NOT EXISTS hansard_bills (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL
            )
            """,
        )
        return connection

    async def save_bills(self, bills: list[Bill]) -> None:
        """Upsert a list of bills without duplicating bill IDs."""
        connection = await self._connection()
        try:
            await connection.executemany(
                """
                INSERT INTO hansard_bills (id, name)
                VALUES (?, ?)
                ON CONFLICT(id) DO UPDATE SET name = excluded.name
                """,
                [(bill.id, bill.name) for bill in bills],
            )
            await connection.commit()
        finally:
            if not isinstance(self._database, (DbManager, aiosqlite.Connection)):
                await connection.close()

    async def list_bills(self) -> list[Bill]:
        """List all persisted bills ordered by ID."""
        connection = await self._connection()
        try:
            connection.row_factory = aiosqlite.Row
            cursor = await connection.execute(
                "SELECT id, name FROM hansard_bills ORDER BY id",
            )
            rows = await cursor.fetchall()
            return [Bill(id=row["id"], name=row["name"]) for row in rows]
        finally:
            if not isinstance(self._database, (DbManager, aiosqlite.Connection)):
                await connection.close()

    async def get_bill_by_id(self, id: str) -> Bill | None:
        """Get one bill by its stable Hansard bill ID."""
        connection = await self._connection()
        try:
            connection.row_factory = aiosqlite.Row
            cursor = await connection.execute(
                "SELECT id, name FROM hansard_bills WHERE id = ?",
                (id,),
            )
            row = await cursor.fetchone()
            if row is None:
                return None
            return Bill(id=row["id"], name=row["name"])
        finally:
            if not isinstance(self._database, (DbManager, aiosqlite.Connection)):
                await connection.close()


SQLBillRepository = SQLiteBillRepository
