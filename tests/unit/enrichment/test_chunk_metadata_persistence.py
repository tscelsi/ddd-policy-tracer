"""Verify typed chunk metadata persistence and legacy schema migration."""

import sqlite3
from pathlib import Path

import pytest

from ddd_policy_tracer.enrichment.chunking.adapters import SQLiteDocumentChunkRepository
from ddd_policy_tracer.enrichment.chunking.models import DocumentChunk
from ddd_policy_tracer.utils.db_manager import DbManager


async def test_chunk_metadata_migrates_and_round_trips(tmp_path: Path) -> None:
    """Add typed fields to an existing chunk schema and preserve their values."""
    manager = DbManager(str(tmp_path / "chunks.db"))
    async with manager.with_transaction() as db:
        await db.execute(
            """
            CREATE TABLE document_chunks (
                chunk_id TEXT PRIMARY KEY NOT NULL,
                source_id TEXT NOT NULL,
                source_document_id TEXT NOT NULL,
                document_checksum TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                start_char INTEGER NOT NULL,
                end_char INTEGER NOT NULL,
                chunk_text TEXT NOT NULL,
                topics TEXT,
                metadata TEXT
            )
            """,
        )
        await db.execute(
            """
            INSERT INTO document_chunks (
                chunk_id, source_id, source_document_id, document_checksum,
                chunk_index, start_char, end_char, chunk_text
            ) VALUES ('legacy', 'hansard', 'old-speech', 'checksum', 0, 0, 5, 'legacy')
            """,
        )

    repository = SQLiteDocumentChunkRepository(manager)
    await repository.init()
    legacy_chunk = await repository.get_chunk(chunk_id="legacy")
    assert legacy_chunk is not None
    assert legacy_chunk.published_at is None

    chunk = DocumentChunk(
        chunk_id="new",
        source_id="hansard",
        source_document_id="speech-1",
        document_checksum="checksum",
        chunk_index=0,
        start_char=0,
        end_char=5,
        chunk_text="speech",
        published_at="2024-06-01",
        speaker_name="Member A",
        talker_id="talker-1",
        party="Example Party",
        electorate="Example Electorate",
        house="senate",
        chamber="main",
        bill_ids=["bill-1"],
        debate_category="Bills",
        debate_titles=["Second reading"],
        speech_part_type="speech",
        speech_id="speech-1",
    )
    await repository.save(chunk)

    saved = await repository.get_chunk(chunk_id="new")
    listed = await repository.list_chunks(source_id="hansard")
    without_embedding = await repository.list_chunks_without_embedding(source_id="hansard")

    assert saved == chunk
    assert chunk in listed
    assert chunk in without_embedding
    assert saved.speech_id == "speech-1"
    connection = await manager.get_db()
    await connection.close()


async def test_hansard_chunk_versions_keep_last_successful_batch_current(tmp_path: Path) -> None:
    """Keep old chunks historical only after a new Hansard batch is persisted."""
    manager = DbManager(str(tmp_path / "hansard-versions.db"))
    repository = SQLiteDocumentChunkRepository(manager)
    await repository.init()

    original = DocumentChunk(
        chunk_id="original",
        source_id="hansard",
        source_document_id="proceeding-1",
        document_checksum="checksum-1",
        chunk_index=0,
        start_char=0,
        end_char=5,
        chunk_text="first",
        speech_id="speech-1",
    )
    corrected = DocumentChunk(
        chunk_id="corrected",
        source_id="hansard",
        source_document_id="proceeding-1",
        document_checksum="checksum-2",
        chunk_index=0,
        start_char=0,
        end_char=6,
        chunk_text="second",
        speech_id="speech-1",
    )

    await repository.save_bulk(chunks=[original])
    assert await repository.list_chunks(source_id="hansard") == [original]

    await repository.save_bulk(chunks=[corrected])

    assert await repository.list_chunks(source_id="hansard") == [corrected]
    historical = await repository.list_chunks(source_id="hansard", include_historical=True)
    assert {chunk.chunk_id for chunk in historical} == {"original", "corrected"}
    connection = await manager.get_db()
    await connection.close()


async def test_failed_chunk_batch_rolls_back_and_keeps_previous_version_current(
    tmp_path: Path,
) -> None:
    """Keep earlier chunks current when a later batch fails partway through."""
    manager = DbManager(str(tmp_path / "failed-hansard-batch.db"))
    repository = SQLiteDocumentChunkRepository(manager)
    await repository.init()

    original = DocumentChunk(
        chunk_id="original",
        source_id="hansard",
        source_document_id="proceeding-1",
        document_checksum="checksum-1",
        chunk_index=0,
        start_char=0,
        end_char=5,
        chunk_text="first",
        speech_id="speech-1",
    )
    corrected = DocumentChunk(
        chunk_id="corrected",
        source_id="hansard",
        source_document_id="proceeding-1",
        document_checksum="checksum-2",
        chunk_index=0,
        start_char=0,
        end_char=6,
        chunk_text="second",
        speech_id="speech-1",
    )
    rejected = DocumentChunk(
        chunk_id="rejected",
        source_id="hansard",
        source_document_id="proceeding-1",
        document_checksum="checksum-2",
        chunk_index=1,
        start_char=6,
        end_char=10,
        chunk_text="third",
        speech_id="speech-1",
    )
    await repository.save_bulk(chunks=[original])

    async with manager.with_transaction() as db:
        await db.execute(
            """
            CREATE TRIGGER reject_test_chunk
            BEFORE INSERT ON document_chunks
            WHEN NEW.chunk_id = 'rejected'
            BEGIN
                SELECT RAISE(ABORT, 'rejected by test');
            END
            """,
        )

    with pytest.raises(sqlite3.IntegrityError, match="rejected by test"):
        await repository.save_bulk(chunks=[corrected, rejected])

    assert await repository.list_chunks(source_id="hansard") == [original]
    historical = await repository.list_chunks(source_id="hansard", include_historical=True)
    assert historical == [original]
    connection = await manager.get_db()
    await connection.close()
