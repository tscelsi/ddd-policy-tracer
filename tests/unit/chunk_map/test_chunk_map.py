"""Tests for laying out, storing, and exploring embedded chunks."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest
import sqlite_vec  # type: ignore[import-untyped]
from fastapi.testclient import TestClient
from sqlite_vec import serialize_float32

from ddd_policy_tracer.chunk_map.layout import build_chunk_map, cluster, describe_clusters
from ddd_policy_tracer.chunk_map.models import UNCLUSTERED
from ddd_policy_tracer.chunk_map.service_layer import ChunkMapExplorer
from ddd_policy_tracer.chunk_map.sqlite_corpus import SQLiteChunkCorpus
from ddd_policy_tracer.chunk_map.sqlite_map import SQLiteChunkMapStore
from ddd_policy_tracer.chunk_map.web import create_app
from ddd_policy_tracer.enrichment.chunking.adapters import SQLiteDocumentChunkRepository
from ddd_policy_tracer.enrichment.chunking.models import DocumentChunk
from ddd_policy_tracer.utils.db_manager import DbManager


def _chunk(
    chunk_id: str,
    index: int,
    text: str,
    direction: tuple[float, float, float] | None,
    *,
    speech_id: str = "speech-1",
    is_current: bool = True,
    bill_ids: list[str] | None = None,
) -> DocumentChunk:
    """Build one Hansard chunk whose embedding points along three axes."""
    return DocumentChunk(
        chunk_id=chunk_id,
        source_id="hansard",
        source_document_id="sitting-1",
        document_checksum="current" if is_current else "replaced",
        chunk_index=index,
        start_char=0,
        end_char=len(text),
        chunk_text=text,
        embedding=[*direction, *([0.0] * 1021)] if direction else None,
        published_at="2026-03-02T00:00:00+00:00",
        speaker_name="Haines, Helen",
        party="IND",
        house="hor",
        debate_titles=["Energy"],
        speech_id=speech_id,
        bill_ids=bill_ids,
        is_current=is_current,
    )


@pytest.fixture
async def database(tmp_path: Path) -> Path:
    """Save a small corpus with the pipeline's own repository."""
    path = tmp_path / "chunks.db"
    manager = DbManager(str(path))
    repository = SQLiteDocumentChunkRepository(manager)
    chunks = [
        _chunk("solar", 0, "Solar panels cut power bills", (1.0, 0.1, 0.0), bill_ids=["r2", "r1"]),
        _chunk("wind", 1, "Wind farms cut power prices", (1.0, 0.2, 0.0), bill_ids=["r2"]),
        _chunk("care", 2, "Aged care nurses deserve more", (0.0, 1.0, 0.0), speech_id="speech-2"),
        _chunk("waiting", 3, "Not embedded yet", None, speech_id="speech-2"),
    ]
    await repository.init()
    await repository.save_bulk(
        chunks=[_chunk("old", 0, "Solar, since corrected", (1.0, 0.1, 0.0), is_current=False)],
    )
    await repository.save_bulk(chunks=chunks)
    await repository.save_embeddings(
        chunks=[_chunk("old", 0, "", (1.0, 0.1, 0.0), is_current=False), *chunks[:3]],
    )
    await (await manager.get_db()).close()
    return path


def _store(database: Path) -> SQLiteChunkMapStore:
    """Build and save a map of the test corpus."""
    store = SQLiteChunkMapStore(database.with_name("chunk_map.db"), database)
    corpus = SQLiteChunkCorpus(database).load_embedded()
    store.save(build_chunk_map(corpus), corpus.texts)
    return store


@pytest.fixture
def client(database: Path) -> TestClient:
    """Serve the test corpus, embedding every query as a point near the energy chunks."""
    explorer = ChunkMapExplorer(
        _store(database),
        SQLiteChunkCorpus(database),
        lambda query: [1.0] + [0.0] * 1023,
    )
    return TestClient(create_app(explorer, speech_url="http://front/speeches/"))


def _read(client: TestClient, points: list[int]) -> list[dict[str, object]]:
    """Fetch the text behind some points."""
    result: list[dict[str, object]] = client.post("/api/chunks", json={"points": points}).json()
    return result


def _names(client: TestClient, path: str) -> list[object]:
    """Return the chunk ids behind a ranked response."""
    return [chunk["chunk_id"] for chunk in _read(client, client.get(path).json()["points"])]


def test_corpus_holds_only_current_embedded_chunks_at_unit_length(database: Path) -> None:
    """Replaced versions and chunks still waiting for an embedding stay off the map."""
    corpus = SQLiteChunkCorpus(database).load_embedded()

    assert sorted(corpus.chunk_ids) == ["care", "solar", "wind"]
    assert np.allclose(np.linalg.norm(corpus.vectors, axis=1), 1)
    assert dict(zip(corpus.chunk_ids, corpus.texts, strict=True))["care"].startswith("Aged care")


def test_building_a_map_leaves_the_chunk_database_unchanged(database: Path) -> None:
    """The map is derived data kept in its own file."""
    before = database.read_bytes()

    _store(database)

    assert database.read_bytes() == before


def test_building_without_embeddings_is_refused(tmp_path: Path) -> None:
    """An empty corpus is reported instead of saved as an empty map."""
    path = tmp_path / "empty.db"
    connection = sqlite3.connect(path)
    connection.enable_load_extension(True)
    sqlite_vec.load(connection)
    connection.execute(
        "CREATE TABLE document_chunks (chunk_id TEXT, chunk_text TEXT, source_id TEXT, is_current)",
    )
    connection.execute(
        "CREATE VIRTUAL TABLE chunk_embeddings USING vec0(chunk_id TEXT PRIMARY KEY, "
        "embedding float[3])",
    )
    connection.close()

    with pytest.raises(ValueError, match="no embedded chunks"):
        build_chunk_map(SQLiteChunkCorpus(path).load_embedded())


def test_a_damaged_map_file_counts_as_missing(database: Path) -> None:
    """An interrupted copy is rebuilt instead of breaking the explorer."""
    map_path = database.with_name("chunk_map.db")
    store = SQLiteChunkMapStore(map_path, database)
    assert not store.exists()

    map_path.write_bytes(b"not a database" * 100)
    assert not store.exists()

    assert _store(database).exists()


def test_dense_regions_become_clusters_numbered_by_size() -> None:
    """Cluster 0 is always the largest."""
    rng = np.random.default_rng(0)
    positions = np.concatenate(
        [
            rng.normal((-0.8, 0), 0.02, (40, 2)),
            rng.normal((0.8, 0), 0.02, (80, 2)),
        ],
    ).astype(np.float32)

    labels = cluster(positions, min_cluster_size=30)

    assert np.bincount(labels[:40] + 1).argmax() == 2
    assert np.bincount(labels[40:120] + 1).argmax() == 1


def test_a_corpus_smaller_than_one_cluster_stays_unclustered() -> None:
    """Too few chunks to form a cluster are still placed, without a cluster."""
    labels = cluster(np.zeros((4, 2), dtype=np.float32), min_cluster_size=5)

    assert labels.tolist() == [UNCLUSTERED] * 4


def test_clusters_are_named_by_what_sets_them_apart() -> None:
    """Words shared by the whole corpus never name a cluster."""
    texts = ["families need solar"] * 5 + ["families need nurses"] * 5

    clusters = describe_clusters(
        texts,
        np.zeros((10, 2), dtype=np.float32),
        np.array([0] * 5 + [1] * 5, dtype=np.int32),
    )

    assert "solar" in clusters[0].terms[0]
    assert "nurses" in clusters[1].terms[0]
    assert all("families" != term for item in clusters for term in item.terms)


def test_points_unpack_to_one_row_per_mapped_chunk(client: TestClient) -> None:
    """The packed columns hold 18 bytes a point, matching the page's reader."""
    summary = client.get("/api/map").json()

    assert summary["count"] == 3
    assert summary["unmapped_count"] == 0
    assert summary["months"] == ["2026-03"]
    assert len(client.get("/api/points").content) == 3 * 18


def test_each_point_leads_to_every_bill_it_was_debated_under(
    client: TestClient,
    database: Path,
) -> None:
    """A chunk from a joint debate belongs to all of its bills, with titles where known."""
    summary = client.get("/api/map").json()
    codes = np.frombuffer(client.get("/api/points").content, dtype="<u2", offset=3 * 14, count=3)

    bills = {
        chunk["chunk_id"]: {
            summary["bills"][bill]["id"] for bill in summary["bill_sets"][codes[point]]
        }
        for point, chunk in enumerate(_read(client, [0, 1, 2]))
    }

    assert bills == {"solar": {"r1", "r2"}, "wind": {"r2"}, "care": set()}
    assert summary["bills"][0] == {"id": "r1", "title": ""}

    connection = sqlite3.connect(database)
    connection.execute("CREATE TABLE hansard_bills (id TEXT PRIMARY KEY, name TEXT NOT NULL)")
    connection.execute("INSERT INTO hansard_bills VALUES ('r1', 'Solar Bill 2026')")
    connection.commit()
    connection.close()
    assert _store(database).load().bill_titles == {"r1": "Solar Bill 2026"}


def test_similar_chunks_are_nearest_first_without_the_chunk_itself(client: TestClient) -> None:
    """Similarity comes from the stored embeddings, not from map distance."""
    point = client.get("/api/find/solar").json()["point"]

    assert _names(client, f"/api/similar/{point}") == ["wind", "care"]
    assert client.get("/api/similar/99").status_code == 404
    assert client.get("/api/find/old").status_code == 404


def test_word_search_needs_every_word_and_honours_phrases(client: TestClient) -> None:
    """Punctuation is never read as search syntax."""
    assert sorted(map(str, _names(client, "/api/search?q=cut power"))) == ["solar", "wind"]
    assert _names(client, "/api/search?q=power solar") == ["solar"]
    assert _names(client, '/api/search?q="care nurses"') == ["care"]
    assert _names(client, '/api/search?q="nurses care"') == []
    assert _names(client, "/api/search?q=nurse* AND (") == []
    assert _names(client, "/api/search?q=***") == []


def test_meaning_search_ranks_by_the_query_embedding(client: TestClient) -> None:
    """A query embedding is compared with every current chunk."""
    assert _names(client, "/api/search?q=renewables&mode=meaning") == ["solar", "wind", "care"]


def test_chunks_link_only_to_neighbours_in_the_same_speech(client: TestClient) -> None:
    """The next chunk of a sitting can belong to another speech."""
    solar, wind = (client.get(f"/api/find/{name}").json()["point"] for name in ("solar", "wind"))

    first, second = _read(client, [solar, wind])

    assert (first["previous_point"], first["next_point"]) == (None, wind)
    assert (second["previous_point"], second["next_point"]) == (solar, None)


def test_chunks_added_after_the_build_are_counted(database: Path) -> None:
    """The page can say that the map is out of date."""
    store = _store(database)
    connection = sqlite3.connect(database)
    connection.enable_load_extension(True)
    sqlite_vec.load(connection)
    connection.execute(
        "INSERT INTO chunk_embeddings VALUES ('waiting', ?)",
        (serialize_float32([0.0] * 1023 + [1.0]),),
    )
    connection.commit()
    connection.close()

    assert store.load().unmapped_count == 1
