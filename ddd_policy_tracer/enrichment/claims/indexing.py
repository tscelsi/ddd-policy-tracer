"""Use case that makes extracted claims searchable by meaning and by keyword."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from sqlite_vec import serialize_float32  # type: ignore[import-untyped]
from torch import Tensor

from ddd_policy_tracer.utils.db_manager import DbManager

BATCH_SIZE = 256

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ClaimText:
    """The words of one claim that searches match against."""

    claim_id: str
    quote: str
    restated: str


class ClaimEmbedder(Protocol):
    """Port for turning restatements into vectors."""

    def embed_many(
        self,
        texts: list[str],
        prompt_name: Literal["query", "document"] = "document",
        return_tensor: bool = False,
    ) -> list[list[float]] | Tensor:
        """Return one vector per text."""
        ...


class AbstractClaimIndexWriter(Protocol):
    """Port for the stored search index of claims."""

    async def prepare(self) -> int:
        """Get storage ready and count the current claims that are not indexed."""
        ...

    async def next_unindexed(self, limit: int) -> list[ClaimText]:
        """Return some current claims that are not indexed."""
        ...

    async def save(
        self,
        claims: Sequence[ClaimText],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Index claims, all or none."""
        ...


class SQLiteClaimIndexWriter(AbstractClaimIndexWriter):
    """Keep claim vectors and a keyword index beside the claims."""

    def __init__(self, database: DbManager) -> None:
        """Bind the index to a database that already holds claims."""
        self._database = database

    async def prepare(self) -> int:
        """Get storage ready and count the current claims that are not indexed."""
        async with self._database.with_transaction() as connection:
            await connection.execute(
                """
                CREATE TABLE IF NOT EXISTS claim_embeddings (
                    claim_id TEXT PRIMARY KEY REFERENCES claims (claim_id),
                    embedding BLOB NOT NULL
                )
                """,
            )
            await connection.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS claims_fts USING fts5(
                    claim_id UNINDEXED, quote, restated, tokenize = 'porter unicode61'
                )
                """,
            )
            cursor = await connection.execute(
                """
                SELECT COUNT(*) FROM claims
                WHERE is_current = 1 AND claim_id NOT IN (SELECT claim_id FROM claim_embeddings)
                """,
            )
            row = await cursor.fetchone()
        return int(row[0]) if row is not None else 0

    async def next_unindexed(self, limit: int) -> list[ClaimText]:
        """Return some current claims that are not indexed."""
        connection = await self._database.get_db()
        cursor = await connection.execute(
            """
            SELECT claim_id, quote, restated FROM claims
            WHERE is_current = 1 AND claim_id NOT IN (SELECT claim_id FROM claim_embeddings)
            LIMIT ?
            """,
            (limit,),
        )
        return [ClaimText(*row) for row in await cursor.fetchall()]

    async def save(
        self,
        claims: Sequence[ClaimText],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Index claims, all or none."""
        async with self._database.with_transaction() as connection:
            await connection.executemany(
                "INSERT INTO claim_embeddings (claim_id, embedding) VALUES (?, ?)",
                [
                    (claim.claim_id, serialize_float32(list(embedding)))
                    for claim, embedding in zip(claims, embeddings, strict=True)
                ],
            )
            await connection.executemany(
                "INSERT INTO claims_fts (claim_id, quote, restated) VALUES (?, ?, ?)",
                [(claim.claim_id, claim.quote, claim.restated) for claim in claims],
            )


async def index_claims(
    *,
    index: AbstractClaimIndexWriter,
    embedder: ClaimEmbedder,
    batch_size: int = BATCH_SIZE,
) -> int:
    """Index every current claim that is not indexed yet, and return how many.

    Each batch is saved as it finishes, so a stopped run can be started again.
    """
    waiting = await index.prepare()
    done = 0
    while claims := await index.next_unindexed(batch_size):
        embeddings = await asyncio.to_thread(
            embedder.embed_many,
            [claim.restated for claim in claims],
        )
        if isinstance(embeddings, Tensor):
            embeddings = embeddings.tolist()
        await index.save(claims, embeddings)
        done += len(claims)
        logger.info("claims_indexed done=%d waiting=%d", done, waiting)
    return done
