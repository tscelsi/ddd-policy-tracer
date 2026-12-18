"""Tests for removing chunks left by the old per-speech Hansard ingestion."""

from __future__ import annotations

import sqlite3

import sqlite_vec  # type: ignore[import-untyped]
from sqlite_vec import serialize_float32  # type: ignore[import-untyped]

from scripts.drop_legacy_hansard_chunks import (
    CURRENT_SOURCE_DOCUMENT_PREFIX as CURRENT,
)
from scripts.drop_legacy_hansard_chunks import drop_legacy_chunks, legacy_chunk_ids


def _database() -> sqlite3.Connection:
    """Build a database with a current chunk, its legacy copy, a legacy-only chunk, and a report."""
    connection = sqlite3.connect(":memory:")
    connection.enable_load_extension(True)
    sqlite_vec.load(connection)
    connection.execute(
        "CREATE TABLE document_chunks (chunk_id TEXT, source_id TEXT, "
        "source_document_id TEXT, published_at TEXT, chunk_text TEXT)",
    )
    embedding_columns = "chunk_id TEXT PRIMARY KEY, embedding float[2]"
    connection.execute(f"CREATE VIRTUAL TABLE chunk_embeddings USING vec0({embedding_columns})")
    speech = (
        "I rise to speak about the housing crisis in my electorate today. "
        "We are building more homes and supporting renters across the country."
    )
    rows = [
        ("current", "hansard", f"{CURRENT}x", "2025-11-03T00:00:00+00:00", f"Ms WITTY: {speech}"),
        ("legacy-copy", "hansard", "316660_2025-11-03_hor_main_5_0", "2025-11-03T00:00:00", speech),
        (
            "legacy-only",
            "hansard",
            "192970_2025-07-28_senate_main_1_0",
            "2025-07-28T00:00:00",
            "Naturally, I rise to oppose this motion about net zero by 2050 in the Senate.",
        ),
        ("report", "lowy_institute", "report-1", "2025-11-03T00:00:00", speech),
    ]
    connection.executemany("INSERT INTO document_chunks VALUES (?, ?, ?, ?, ?)", rows)
    for chunk_id, *_ in rows:
        connection.execute(
            "INSERT INTO chunk_embeddings (chunk_id, embedding) VALUES (?, ?)",
            (chunk_id, serialize_float32([1.0, 0.0])),
        )
    return connection


def test_only_legacy_chunks_the_current_ingestion_holds_are_dropped() -> None:
    """Keep current chunks, other sources, and legacy speeches with no current copy."""
    assert legacy_chunk_ids(_database()) == ["legacy-copy"]


def test_dropping_legacy_chunks_removes_their_embeddings_too() -> None:
    """Delete each legacy chunk together with its embedding."""
    connection = _database()

    assert drop_legacy_chunks(connection, ["legacy-copy"]) == (1, 1)

    remaining = {row[0] for row in connection.execute("SELECT chunk_id FROM document_chunks")}
    embedded = {row[0] for row in connection.execute("SELECT chunk_id FROM chunk_embeddings")}
    assert remaining == embedded == {"current", "legacy-only", "report"}
