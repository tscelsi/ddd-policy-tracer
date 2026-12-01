"""Verify the Hansard acquisition and speech-chunking application flow."""

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock

import pytest

from ddd_policy_tracer.enrichment.chunking.models import DocumentChunk
from ddd_policy_tracer.ingestion.hansard import hansard_source_strategy
from ddd_policy_tracer.ingestion.hansard.service_layer import acquire_and_chunk_hansard_documents
from ddd_policy_tracer.ingestion.service_layer import get_source_document_versions

HANSARD_XML = (
    Path(__file__).parent.parent
    / "unit"
    / "ingestion"
    / "hansard"
    / "_files"
    / "test_hansard.xml"
)


class _ChunkRepository:
    """Keep persisted chunks in memory for one application-flow test."""

    def __init__(self) -> None:
        """Prepare storage for one pipeline execution."""
        self.chunks: list[DocumentChunk] = []

    async def init(self) -> None:
        """Prepare the fake chunk repository."""

    async def _ensure_schema(self) -> None:
        """Keep the in-memory repository ready without a database schema."""

    async def list_chunks(
        self,
        *,
        chunk_ids: list[str] | None = None,
        source_id: str | None = None,
        include_historical: bool = False,
    ) -> list[DocumentChunk]:
        """Return chunks matching the requested source and history scope."""
        _ = chunk_ids, include_historical
        return [chunk for chunk in self.chunks if source_id is None or chunk.source_id == source_id]

    async def save_bulk(self, *, chunks: list[DocumentChunk]) -> None:
        """Persist the complete generated chunk batch."""
        self.chunks.extend(chunks)

    async def save(self, chunk: DocumentChunk) -> None:
        """Persist one chunk through the repository contract."""
        self.chunks.append(chunk)

    async def save_embeddings(self, *, chunks: list[DocumentChunk]) -> None:
        """Accept embedding updates for compatibility with the repository port."""
        _ = chunks

    async def get_chunk(self, *, chunk_id: str) -> DocumentChunk | None:
        """Find one stored chunk by its identity."""
        return next((chunk for chunk in self.chunks if chunk.chunk_id == chunk_id), None)

    async def list_chunks_without_embedding(
        self,
        *,
        source_id: str | None = None,
        include_historical: bool = False,
    ) -> list[DocumentChunk]:
        """Return stored chunks without embeddings."""
        _ = include_historical
        return [
            chunk
            for chunk in self.chunks
            if chunk.embedding is None and (source_id is None or chunk.source_id == source_id)
        ]


async def test_acquire_and_chunk_hansard_persists_source_and_speech_chunks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Save a proceedings XML version and parse its speeches into chunks."""
    record_url = (
        "https://www.aph.gov.au/Parliamentary_Business/Hansard/Hansard_Display"
        "?bid=chamber%2Fhansardr%2F29171%2F&sid=0000"
    )
    xml_content = HANSARD_XML.read_bytes()
    listing = (
        "<html><table><tr>"
        f'<td><a href="{record_url}">Thursday, 4 September 2025</a></td>'
        "</tr></table></html>"
    )
    landing = (
        listing
        + '<a href="/Parliamentary_Business/Hansard/Hansreps_2011">House archive</a>'
        + '<a href="/Parliamentary_Business/Hansard/Hanssen261110">Senate archive</a>'
    )
    driver = Mock()
    driver.window_handles = ["proceedings"]
    driver.page_source = ""
    xml_control = Mock()
    xml_control.is_displayed.return_value = True
    xml_control.is_enabled.return_value = True

    def open_xml_tab() -> None:
        driver.window_handles.append("xml")
        driver.page_source = xml_content.decode("utf-8")

    xml_control.click.side_effect = open_xml_tab
    driver.find_element.return_value = xml_control

    def create_driver(*, headless: bool) -> Mock:
        assert headless
        return driver

    monkeypatch.setattr(hansard_source_strategy, "create_driver", create_driver)
    chunk_repository = _ChunkRepository()

    report = await acquire_and_chunk_hansard_documents(
        fetch=lambda _url, _agent: (
            landing if _url.endswith("/Hansard") else listing
        ),
        artifact_dir=tmp_path / "artifacts",
        state_path=tmp_path / "source_versions.jsonl",
        chunk_repository=chunk_repository,
        published_since=datetime(2025, 9, 4, tzinfo=UTC),
    )

    versions = get_source_document_versions(
        state_path=tmp_path / "source_versions.jsonl",
        source_id="hansard",
    )
    assert report.acquisition.ingested_documents == 1
    assert report.discovery_pages_scanned == 3
    assert report.chunked_documents == 1
    assert report.chunk_failures == ()
    driver.get.assert_called_once_with(record_url)
    driver.quit.assert_called_once()
    assert len(versions) == 1
    assert versions[0].raw_content_ref is not None
    assert Path(versions[0].raw_content_ref).suffix == ".xml"
    assert versions[0].metadata == {"house": "hor", "sitting_date": "2025-09-04"}
    assert chunk_repository.chunks
    assert all(
        chunk.source_document_id == versions[0].source_document_id
        for chunk in chunk_repository.chunks
    )
    assert all(chunk.speech_id for chunk in chunk_repository.chunks)
