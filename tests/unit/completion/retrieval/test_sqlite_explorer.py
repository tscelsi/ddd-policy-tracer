"""Tests for the SQLite chunk browse adapter and its HTTP boundary."""

import json
import sqlite3
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from ddd_policy_tracer.api.explore import get_chunk_explorer, router
from ddd_policy_tracer.completion.retrieval.sqlite_explorer import (
    ChunkFilters,
    SQLiteChunkExplorer,
)


def _create_database(path: Path) -> None:
    """Create a small chunk corpus with current and historical speech records."""
    connection = sqlite3.connect(path)
    connection.execute(
        """
        CREATE TABLE document_chunks (
            chunk_id TEXT PRIMARY KEY,
            source_id TEXT NOT NULL,
            source_document_id TEXT NOT NULL,
            document_checksum TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            start_char INTEGER NOT NULL,
            end_char INTEGER NOT NULL,
            chunk_text TEXT NOT NULL,
            topics TEXT,
            metadata TEXT,
            published_at TEXT,
            speaker_name TEXT,
            talker_id TEXT,
            party TEXT,
            electorate TEXT,
            house TEXT,
            chamber TEXT,
            bill_ids TEXT,
            debate_category TEXT,
            debate_titles TEXT,
            speech_part_type TEXT,
            speech_id TEXT,
            is_current INTEGER NOT NULL DEFAULT 1
        )
        """,
    )
    records = [
        (
            "chunk-a-1",
            "hansard",
            "source-a",
            "v1",
            0,
            "Housing should be affordable.",
            "2025-02-01T00:00:00",
            "Alex Example",
            "talker-a",
            "Red",
            "Seat A",
            "hor",
            "main",
            ["bill-1"],
            "BILLS",
            ["Housing Bill"],
            "speech",
            "speech-a",
            1,
        ),
        (
            "chunk-a-2",
            "hansard",
            "source-a",
            "v1",
            1,
            "The housing bill supports families.",
            "2025-02-02T00:00:00",
            "Alex Example",
            "talker-a",
            "Blue",
            "Seat B",
            "senate",
            "main",
            ["bill-1", "bill-2"],
            "BILLS",
            ["Housing Bill"],
            "continuation",
            "speech-a",
            1,
        ),
        (
            "chunk-b-1",
            "hansard",
            "source-b",
            "v1",
            0,
            "A different discussion.",
            "2025-01-30T00:00:00",
            "Bea Example",
            "talker-b",
            "Green",
            "Seat C",
            "hor",
            "federation",
            [],
            "COMMITTEES",
            ["Committee meeting"],
            "speech",
            "speech-b",
            1,
        ),
        (
            "chunk-old",
            "hansard",
            "source-a",
            "old",
            0,
            "An old version of housing.",
            "2024-12-01T00:00:00",
            "Alex Example",
            "talker-a",
            "Red",
            "Seat A",
            "hor",
            "main",
            ["bill-1"],
            "BILLS",
            ["Housing Bill"],
            "speech",
            "speech-old",
            0,
        ),
    ]
    connection.executemany(
        """
        INSERT INTO document_chunks (
            chunk_id, source_id, source_document_id, document_checksum, chunk_index,
            start_char, end_char, chunk_text, published_at, speaker_name, talker_id,
            party, electorate, house, chamber, bill_ids, debate_category, debate_titles,
            speech_part_type, speech_id, is_current
        ) VALUES (?, ?, ?, ?, ?, 0, length(?), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                chunk_id,
                source_id,
                source_document_id,
                checksum,
                chunk_index,
                text,
                text,
                published_at,
                speaker_name,
                talker_id,
                party,
                electorate,
                house,
                chamber,
                json.dumps(bill_ids),
                category,
                json.dumps(debate_titles),
                part_type,
                speech_id,
                is_current,
            )
            for (
                chunk_id,
                source_id,
                source_document_id,
                checksum,
                chunk_index,
                text,
                published_at,
                speaker_name,
                talker_id,
                party,
                electorate,
                house,
                chamber,
                bill_ids,
                category,
                debate_titles,
                part_type,
                speech_id,
                is_current,
            ) in records
        ],
    )
    connection.commit()
    connection.close()


def test_list_chunks_applies_filters_and_excludes_historical_versions(tmp_path: Path) -> None:
    """Find only current chunks matching the requested date, party, and text."""
    database_path = tmp_path / "chunks.db"
    _create_database(database_path)
    explorer = SQLiteChunkExplorer(database_path)

    results = explorer.list_chunks(
        ChunkFilters(party="Red", query="affordable", date_to="2025-02-01"),
        page=1,
        page_size=10,
    )
    electorate_results = explorer.list_chunks(
        ChunkFilters(electorate="Seat B"),
        page=1,
        page_size=10,
    )

    assert results.total == 1
    assert [chunk.chunk_id for chunk in results.items] == ["chunk-a-1"]
    assert results.items[0].bill_ids == ["bill-1"]
    assert [chunk.chunk_id for chunk in electorate_results.items] == ["chunk-a-2"]


def test_speakers_and_bills_use_chunk_metadata_and_distinct_speech_counts(
    tmp_path: Path,
) -> None:
    """Aggregate current chunks without treating each chunk as a separate speech."""
    database_path = tmp_path / "chunks.db"
    _create_database(database_path)
    explorer = SQLiteChunkExplorer(database_path)

    speakers = explorer.list_speakers(
        query="Alex",
        party=None,
        electorate=None,
        house=None,
        date_from=None,
        date_to=None,
        page=1,
        page_size=10,
    )
    bills = explorer.list_bills(ChunkFilters(), page=1, page_size=10)
    bill_search = explorer.list_bills(
        ChunkFilters(query="bill-2"),
        page=1,
        page_size=10,
    )

    assert speakers.total == 1
    assert speakers.items[0].chunk_count == 2
    assert speakers.items[0].speech_count == 1
    assert speakers.items[0].party == "Blue"
    assert {bill.bill_id: bill.chunk_count for bill in bills.items} == {
        "bill-1": 2,
        "bill-2": 1,
    }
    assert [bill.bill_id for bill in bill_search.items] == ["bill-2"]


def test_explore_http_routes_expose_chunk_excerpt_metadata(tmp_path: Path) -> None:
    """Return a chunk excerpt through the API without exposing historical records."""
    database_path = tmp_path / "chunks.db"
    _create_database(database_path)
    explorer = SQLiteChunkExplorer(database_path)
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.dependency_overrides[get_chunk_explorer] = lambda: explorer

    with TestClient(app) as client:
        response = client.get("/api/explore/chunks/chunk-a-1")
        missing = client.get("/api/explore/chunks/chunk-old")
        page = client.get("/api/explore/chunks?page_size=1")
        speaker = client.get("/api/explore/speakers/talker-a")
        bill = client.get("/api/explore/bills/bill-1")
        overview = client.get("/api/explore/overview")
        filters = client.get("/api/explore/filters")
        speakers = client.get("/api/explore/speakers?electorate=Seat%20B")
        bill_search = client.get("/api/explore/bills?query=bill-2")

    assert response.status_code == 200
    assert response.json()["chunk_text"] == "Housing should be affordable."
    assert response.json()["bill_ids"] == ["bill-1"]
    assert missing.status_code == 404
    assert page.status_code == 200
    assert page.json()["total"] == 3
    assert speaker.json()["chunk_count"] == 2
    assert bill.json()["chunk_count"] == 2
    assert overview.json()["chunk_count"] == 3
    assert "Seat A" in filters.json()["electorates"]
    assert [speaker["talker_id"] for speaker in speakers.json()["items"]] == [
        "talker-a",
    ]
    assert [item["bill_id"] for item in bill_search.json()["items"]] == ["bill-2"]
