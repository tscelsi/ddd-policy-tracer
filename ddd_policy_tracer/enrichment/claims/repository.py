"""Persist claims, their subjects, and the record of which speeches were read."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Protocol

import aiosqlite

from ddd_policy_tracer.utils.db_manager import DbManager
from ddd_policy_tracer.utils.hashing import short_hash

from .models import Claim, SpeechToRead

_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS claims (
        claim_id TEXT PRIMARY KEY,
        speech_id TEXT NOT NULL,
        speech_checksum TEXT NOT NULL,
        part_id TEXT NOT NULL,
        part_checksum TEXT NOT NULL,
        start_char INTEGER NOT NULL,
        end_char INTEGER NOT NULL,
        quote TEXT NOT NULL,
        restated TEXT NOT NULL,
        kind TEXT NOT NULL,
        voice TEXT NOT NULL,
        reported_holder TEXT,
        date TEXT NOT NULL,
        talker_id TEXT NOT NULL,
        party TEXT,
        house TEXT NOT NULL,
        chamber TEXT NOT NULL,
        bill_ids TEXT,
        extractor_version TEXT NOT NULL,
        is_current INTEGER NOT NULL DEFAULT 1
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_claims_speech ON claims (speech_id, is_current)",
    "CREATE INDEX IF NOT EXISTS idx_claims_talker ON claims (talker_id, date)",
    "CREATE INDEX IF NOT EXISTS idx_claims_date ON claims (date)",
    """
    CREATE TABLE IF NOT EXISTS claim_subjects (
        subject_id TEXT PRIMARY KEY,
        name TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS claim_subject_links (
        claim_id TEXT NOT NULL REFERENCES claims (claim_id),
        subject_id TEXT NOT NULL REFERENCES claim_subjects (subject_id),
        PRIMARY KEY (claim_id, subject_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_claim_subject_links_subject "
    "ON claim_subject_links (subject_id)",
    """
    CREATE TABLE IF NOT EXISTS claim_extraction_runs (
        speech_id TEXT NOT NULL,
        speech_checksum TEXT NOT NULL,
        extractor_version TEXT NOT NULL,
        status TEXT NOT NULL,
        claim_count INTEGER NOT NULL,
        rejected_count INTEGER NOT NULL,
        error TEXT,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (speech_id, speech_checksum, extractor_version)
    )
    """,
)


class AbstractClaimRepository(Protocol):
    """Port for storing claims and the extraction record of each speech."""

    async def prepare(self) -> None:
        """Get storage ready and retire claims whose speech has left the record."""
        ...

    async def reuse_completed(self, speech: SpeechToRead, extractor_version: str) -> bool:
        """Make this version's earlier claims for the same text current, if it finished them."""
        ...

    async def save_completed(
        self,
        speech: SpeechToRead,
        extractor_version: str,
        claims: Sequence[Claim],
        rejected: int,
    ) -> None:
        """Replace a speech's current claims and record that it was read, all or nothing."""
        ...

    async def save_failed(self, speech: SpeechToRead, extractor_version: str, error: str) -> None:
        """Record a failure and leave the speech's current claims alone."""
        ...


class SQLiteClaimRepository(AbstractClaimRepository):
    """Store claims in the Hansard SQLite database."""

    def __init__(self, database: DbManager) -> None:
        """Bind the repository to a database."""
        self._database = database
        # Speeches finish concurrently on one connection, so only one may hold a transaction.
        self._writing = asyncio.Lock()

    async def prepare(self) -> None:
        """Get storage ready and retire claims whose speech has left the record."""
        async with self._writing, self._database.with_transaction() as connection:
            for statement in _SCHEMA:
                await connection.execute(statement)
            await connection.execute(
                """
                UPDATE claims SET is_current = 0
                WHERE is_current = 1
                  AND speech_id NOT IN (SELECT speech_id FROM hansard_speech_parts)
                """,
            )

    async def reuse_completed(self, speech: SpeechToRead, extractor_version: str) -> bool:
        """Make this version's earlier claims for the same text current, if it finished them."""
        async with self._writing, self._database.with_transaction() as connection:
            cursor = await connection.execute(
                """
                SELECT 1 FROM claim_extraction_runs
                WHERE speech_id = ? AND speech_checksum = ? AND extractor_version = ?
                  AND status = 'completed'
                """,
                (speech.speech_id, speech.checksum, extractor_version),
            )
            if await cursor.fetchone() is None:
                return False
            await connection.execute(
                """
                UPDATE claims
                SET is_current = (speech_checksum = ? AND extractor_version = ?)
                WHERE speech_id = ?
                """,
                (speech.checksum, extractor_version, speech.speech_id),
            )
            return True

    async def save_completed(
        self,
        speech: SpeechToRead,
        extractor_version: str,
        claims: Sequence[Claim],
        rejected: int,
    ) -> None:
        """Replace a speech's current claims and record that it was read, all or nothing."""
        async with self._writing, self._database.with_transaction() as connection:
            await connection.execute(
                "UPDATE claims SET is_current = 0 WHERE speech_id = ?",
                (speech.speech_id,),
            )
            await connection.executemany(
                """
                INSERT INTO claims (
                    claim_id, speech_id, speech_checksum, part_id, part_checksum,
                    start_char, end_char, quote, restated, kind, voice, reported_holder,
                    date, talker_id, party, house, chamber, bill_ids, extractor_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [_claim_parameters(claim, speech) for claim in claims],
            )
            subjects = [
                (claim.claim_id, short_hash(name.casefold()), name)
                for claim in claims
                for name in claim.subjects
            ]
            await connection.executemany(
                "INSERT INTO claim_subjects (subject_id, name) VALUES (?, ?) "
                "ON CONFLICT (subject_id) DO NOTHING",
                [(subject_id, name) for _, subject_id, name in subjects],
            )
            await connection.executemany(
                "INSERT INTO claim_subject_links (claim_id, subject_id) VALUES (?, ?) "
                "ON CONFLICT DO NOTHING",
                [(claim_id, subject_id) for claim_id, subject_id, _ in subjects],
            )
            await _record_run(
                connection,
                speech,
                extractor_version,
                status="completed",
                claim_count=len(claims),
                rejected=rejected,
            )

    async def save_failed(self, speech: SpeechToRead, extractor_version: str, error: str) -> None:
        """Record a failure and leave the speech's current claims alone."""
        async with self._writing, self._database.with_transaction() as connection:
            await _record_run(connection, speech, extractor_version, status="failed", error=error)


def _claim_parameters(claim: Claim, speech: SpeechToRead) -> tuple[object, ...]:
    """Serialize one claim, copying in the details that searches filter by."""
    part = claim.part
    return (
        claim.claim_id,
        speech.speech_id,
        speech.checksum,
        part.part_id,
        claim.part_checksum,
        claim.start_char,
        claim.end_char,
        claim.quote,
        claim.restated,
        claim.kind.value,
        claim.voice.value,
        claim.reported_holder,
        part.date.isoformat(),
        part.talker_id,
        claim.party,
        part.house.value,
        part.chamber.value,
        json.dumps(part.bill_ids) if part.bill_ids else None,
        claim.extractor_version,
    )


async def _record_run(
    connection: aiosqlite.Connection,
    speech: SpeechToRead,
    extractor_version: str,
    *,
    status: str,
    claim_count: int = 0,
    rejected: int = 0,
    error: str | None = None,
) -> None:
    """Save the latest outcome of reading one speech with one extractor version."""
    await connection.execute(
        """
        INSERT INTO claim_extraction_runs (
            speech_id, speech_checksum, extractor_version, status,
            claim_count, rejected_count, error, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (speech_id, speech_checksum, extractor_version) DO UPDATE SET
            status = excluded.status,
            claim_count = excluded.claim_count,
            rejected_count = excluded.rejected_count,
            error = excluded.error,
            updated_at = excluded.updated_at
        """,
        (
            speech.speech_id,
            speech.checksum,
            extractor_version,
            status,
            claim_count,
            rejected,
            error,
            datetime.now(UTC).isoformat(),
        ),
    )
