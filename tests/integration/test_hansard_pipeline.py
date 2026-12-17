"""Verify the Hansard acquisition, speech-part, and speech-chunking application flow."""

import asyncio
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from unittest.mock import Mock

import pytest

from ddd_policy_tracer.cli import run_cli
from ddd_policy_tracer.enrichment.chunking.adapters import SQLiteDocumentChunkRepository
from ddd_policy_tracer.enrichment.chunking.models import DocumentChunk
from ddd_policy_tracer.ingestion.domain import SourceDocument
from ddd_policy_tracer.ingestion.hansard import hansard_source_strategy
from ddd_policy_tracer.ingestion.hansard import service_layer as hansard_service_layer
from ddd_policy_tracer.ingestion.hansard.bill_repository import SQLiteBillRepository
from ddd_policy_tracer.ingestion.hansard.models import SpeechPart, SpeechPartType, Talker
from ddd_policy_tracer.ingestion.hansard.part_repository import SQLitePartRepository
from ddd_policy_tracer.ingestion.hansard.service_layer import (
    acquire_and_chunk_hansard_documents,
    recover_unchunked_hansard_documents,
)
from ddd_policy_tracer.ingestion.hansard.talker_repository import SQLiteTalkerRepository
from ddd_policy_tracer.ingestion.service_layer import get_source_document_versions
from ddd_policy_tracer.utils.db_manager import DbManager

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
    save_chunks = chunk_repository.save_bulk

    async def fail_chunk_save(*, chunks: list[DocumentChunk]) -> None:
        _ = chunks
        raise OSError("temporary SQLite write failure")

    monkeypatch.setattr(chunk_repository, "save_bulk", fail_chunk_save)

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
    assert report.chunked_documents == 0
    assert len(report.chunk_failures) == 1
    driver.get.assert_called_once_with(record_url)
    driver.quit.assert_called_once()
    assert len(versions) == 1
    assert versions[0].raw_content_ref is not None
    assert Path(versions[0].raw_content_ref).suffix == ".xml"
    assert versions[0].metadata == {"house": "hor", "sitting_date": "2025-09-04"}

    monkeypatch.setattr(chunk_repository, "save_bulk", save_chunks)
    recovery_report = await recover_unchunked_hansard_documents(
        state_path=tmp_path / "source_versions.jsonl",
        chunk_repository=chunk_repository,
    )
    assert recovery_report.chunked_documents == 1
    assert recovery_report.chunk_failures == ()
    assert chunk_repository.chunks
    assert all(
        chunk.source_document_id == versions[0].source_document_id
        for chunk in chunk_repository.chunks
    )
    assert all(chunk.speech_id for chunk in chunk_repository.chunks)


def test_hansard_cli_saves_parsed_speeches_in_sqlite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run the operator command through Parser and verify parts and chunks in SQLite."""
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
        """Make the fixture XML available in the second browser tab."""
        driver.window_handles.append("xml")
        driver.page_source = xml_content.decode("utf-8")

    xml_control.click.side_effect = open_xml_tab
    driver.find_element.return_value = xml_control

    def create_driver(*, headless: bool) -> Mock:
        """Return the simulated headless browser for the CLI run."""
        assert headless
        return driver

    monkeypatch.setattr(hansard_source_strategy, "create_driver", create_driver)

    state_path = tmp_path / "hansard" / "source_versions.jsonl"
    artifact_dir = tmp_path / "hansard" / "artifacts"
    database_path = tmp_path / "chunks.db"
    output = StringIO()
    exit_code = run_cli(
        [
            "hansard",
            "run",
            "--state-path",
            str(state_path),
            "--artifact-dir",
            str(artifact_dir),
            "--chunk-db",
            str(database_path),
            "--published-since",
            "2025-09-04T00:00:00Z",
        ],
        stdout=output,
        fetch=lambda url, _user_agent: landing if url.endswith("/Hansard") else listing,
    )

    assert exit_code == 0
    assert "chunked_documents=1" in output.getvalue()
    db_manager = DbManager(str(database_path))
    repository = SQLiteDocumentChunkRepository(db_manager)

    async def read_chunks() -> list[DocumentChunk]:
        """Load the chunks persisted by the operator command."""
        await repository.init()
        chunks = await repository.list_chunks(source_id="hansard")
        await (await db_manager.get_db()).close()
        return chunks

    chunks = asyncio.run(read_chunks())
    assert chunks
    assert all(chunk.source_id == "hansard" for chunk in chunks)
    assert all(chunk.speech_id for chunk in chunks)

    async def read_parts_and_talkers() -> tuple[list[SpeechPart], list[Talker]]:
        """Load the speech parts and talkers persisted by the operator command."""
        parts = await SQLitePartRepository(database_path).list_all_speech_parts()
        talkers = await SQLiteTalkerRepository(database_path).list_talkers()
        return parts, talkers

    parts, talkers = asyncio.run(read_parts_and_talkers())
    assert {part.speech_id for part in parts} >= {chunk.speech_id for chunk in chunks}
    assert any(part.speech_part_type == SpeechPartType.INTERJECTION for part in parts)
    talker_ids = {talker.id for talker in talkers}
    assert {part.talker_id for part in parts if part.talker_id} <= talker_ids
    bills = asyncio.run(SQLiteBillRepository(database_path).list_bills())
    debated_bill_ids = {bill_id for part in parts for bill_id in part.bill_ids or ()}
    assert debated_bill_ids
    assert debated_bill_ids <= {bill.id for bill in bills}
    assert all(bill.name for bill in bills)

    backfill_output = StringIO()
    backfill_exit_code = run_cli(
        [
            "hansard",
            "save-parts",
            "--state-path",
            str(state_path),
            "--chunk-db",
            str(database_path),
        ],
        stdout=backfill_output,
        fetch=lambda _url, _user_agent: "",
    )
    reparsed_parts, _ = asyncio.run(read_parts_and_talkers())
    assert backfill_exit_code == 0
    assert "action=save-parts parsed_documents=1" in backfill_output.getvalue()
    assert f"saved_parts={len(parts)}" in backfill_output.getvalue()
    assert sorted(part.part_id for part in reparsed_parts) == sorted(
        part.part_id for part in parts
    )


@pytest.mark.parametrize("failure_stage", ["acquisition", "chunking"])
def test_hansard_cli_returns_nonzero_when_a_stage_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
) -> None:
    """Signal acquisition and chunk failures to an external scheduler."""
    record_url = (
        "https://www.aph.gov.au/Parliamentary_Business/Hansard/Hansard_Display"
        "?bid=chamber%2Fhansardr%2F29171%2F&sid=0000"
    )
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
    if failure_stage == "acquisition":

        def fail_driver(*, headless: bool) -> Mock:
            """Represent a browser startup failure during acquisition."""
            assert headless
            raise RuntimeError("Firefox could not start")

        monkeypatch.setattr(hansard_source_strategy, "create_driver", fail_driver)
    else:
        driver = Mock()
        driver.window_handles = ["proceedings"]
        driver.page_source = ""
        xml_control = Mock()
        xml_control.is_displayed.return_value = True
        xml_control.is_enabled.return_value = True

        def open_xml_tab() -> None:
            """Make the fixture XML available to the parser."""
            driver.window_handles.append("xml")
            driver.page_source = HANSARD_XML.read_text(encoding="utf-8")

        xml_control.click.side_effect = open_xml_tab
        driver.find_element.return_value = xml_control
        monkeypatch.setattr(
            hansard_source_strategy,
            "create_driver",
            lambda *, headless: driver,
        )

        async def fail_parse(_document: SourceDocument, **_kwargs: object) -> None:
            """Represent a parser failure after source acquisition."""
            raise ValueError("invalid test XML")

        monkeypatch.setattr(
            hansard_service_layer,
            "parse_proceedings",
            fail_parse,
        )

    output = StringIO()
    exit_code = run_cli(
        [
            "hansard",
            "run",
            "--state-path",
            str(tmp_path / "source_versions.jsonl"),
            "--artifact-dir",
            str(tmp_path / "artifacts"),
            "--chunk-db",
            str(tmp_path / "chunks.db"),
            "--published-since",
            "2025-09-04T00:00:00Z",
        ],
        stdout=output,
        fetch=lambda url, _user_agent: landing if url.endswith("/Hansard") else listing,
    )

    assert exit_code == 1
    assert "run_status=" in output.getvalue()
