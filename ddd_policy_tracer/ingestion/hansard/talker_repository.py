"""Repository for talkers in the Hansard dataset."""

from typing import Protocol

from pymongo import AsyncMongoClient

from .models import Talker


class AbstractTalkerRepository(Protocol):
    """Protocol for a repository of talkers in the Hansard dataset."""

    async def list_talkers(self) -> list[Talker]:  # type:ignore[return]
        """List all talkers in the repository."""


class InMemoryTalkerRepository(AbstractTalkerRepository):
    """In-memory repository for talkers, useful for testing."""

    def __init__(self, talkers: list[Talker] | None = None) -> None:
        """Initialize the repository with a list of talkers."""
        self.talkers = talkers or []

    async def list_talkers(self) -> list[Talker]:
        """List all talkers in the repository."""
        return self.talkers


class MongoTalkerRepository(AbstractTalkerRepository):
    """Repository implementation for talkers using MongoDB as the backend."""

    def __init__(
        self,
        mongo_client: AsyncMongoClient,
        db_name: str = "hansard",
    ) -> None:
        """Initialize the repository with a MongoDB client and database name."""
        self.db = mongo_client[db_name]
        self.collection = self.db["talkers"]

    async def list_talkers(self) -> list[Talker]:
        """List all talkers in the repository."""
        talkers: list[Talker] = []
        async for doc in self.collection.find():
            doc.pop("_id", None)  # drop _id field
            doc.pop("bill_divisiveness", None)
            doc.pop("divisiveness", None)
            talker = Talker(**doc)
            talkers.append(talker)
        return talkers
