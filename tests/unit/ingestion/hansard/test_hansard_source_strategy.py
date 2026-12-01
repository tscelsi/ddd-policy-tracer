"""Tests for APH Hansard discovery and XML extraction."""

from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from bs4 import BeautifulSoup

from ddd_policy_tracer.ingestion.hansard.hansard_source_strategy import (
    HANSARD_LISTING_URL,
    HansardSourceStrategy,
)
from ddd_policy_tracer.ingestion.hansard.models import HouseType
from ddd_policy_tracer.ingestion.source_strategies import SkipSourceDocumentError

_FIXTURE_DIR = Path(__file__).parent / "_files"
_HOUSE_ARCHIVE_URL = (
    "https://www.aph.gov.au/Parliamentary_Business/Hansard/Hansreps_2011"
)
_SENATE_ARCHIVE_URL = (
    "https://www.aph.gov.au/Parliamentary_Business/Hansard/Hanssen261110"
)


def _fixture(name: str) -> str:
    """Load one saved APH page snapshot."""
    return (_FIXTURE_DIR / name).read_text(encoding="utf-8")


def _saved_live_pages() -> dict[str, str]:
    """Map real APH page snapshots to their official URLs."""
    return {
        HANSARD_LISTING_URL: _fixture("aph_hansard_landing.html"),
        _HOUSE_ARCHIVE_URL: _fixture("aph_hansard_house_archive.html"),
        _SENATE_ARCHIVE_URL: _fixture("aph_hansard_senate_archive.html"),
    }


def test_discovery_reads_live_page_fixtures_for_both_houses() -> None:
    """Discover recent House and Senate records from captured APH page structures."""
    pages = _saved_live_pages()
    fetched: list[str] = []

    def fetch(url: str, _user_agent: str) -> str:
        fetched.append(url)
        return pages[url]

    documents, pages_scanned = HansardSourceStrategy().discover_documents(
        fetch=fetch,
        published_since=datetime(2026, 11, 23, tzinfo=UTC),
        limit=None,
    )

    assert pages_scanned == 3
    assert set(fetched) == set(pages)
    assert len(documents) == 8
    metadata = [document.metadata for document in documents]
    assert all(value is not None for value in metadata)
    assert {value["house"] for value in metadata if value is not None} == {
        HouseType.HOR.value,
        HouseType.SENATE.value,
    }
    assert {value["sitting_date"] for value in metadata if value is not None} == {
        f"2026-11-{day}" for day in ("23", "24", "25", "26")
    }
    assert all(document.source_url.startswith("https://www.aph.gov.au/") for document in documents)


def test_discovery_uses_archive_calendar_context_for_older_dates() -> None:
    """Infer dates for archive links that only show a day within month/year tables."""
    pages = _saved_live_pages()
    documents, pages_scanned = HansardSourceStrategy().discover_documents(
        fetch=lambda url, _user_agent: pages[url],
        published_since=datetime(2017, 1, 1, tzinfo=UTC),
        limit=None,
    )

    assert pages_scanned == 3
    assert any(
        document.metadata is not None
        and document.metadata["sitting_date"] == "2017-02-07"
        for document in documents
    )
    assert all(
        document.source_url.startswith("https://www.aph.gov.au/")
        for document in documents
        if document.metadata is not None
        and document.metadata["sitting_date"].startswith("2017-")
    )


def test_discovery_rejects_listing_without_hansard_records() -> None:
    """Fail explicitly when the APH listing no longer has recognized record links."""
    html = (
        '<a href="/Parliamentary_Business/Hansard/Hansreps_2011">House archive</a>'
        '<a href="/Parliamentary_Business/Hansard/Hanssen261110">Senate archive</a>'
    )
    with pytest.raises(ValueError, match="No Hansard display links"):
        HansardSourceStrategy().discover_documents(
            fetch=lambda _url, _agent: html,
            published_since=datetime(2025, 11, 1, tzinfo=UTC),
            limit=None,
        )


def test_extract_document_downloads_api_xml_and_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """Persistable extraction returns the raw XML and transcript text from the API route."""
    xml = (
        "<hansard><session.header><date>2025-11-27</date></session.header>"
        "<chamber.xscript><p>Parliamentary debate text.</p></chamber.xscript></hansard>"
    )
    xml_control = BeautifulSoup(
        _fixture("aph_hansard_proceedings.html"),
        "html.parser",
    )
    view_xml_link = xml_control.find("a", title="View/Save XML")
    assert view_xml_link is not None
    assert view_xml_link.get("href") is None

    requested: list[str] = []

    def get(url: str, **_kwargs: object) -> httpx.Response:
        requested.append(url)
        return httpx.Response(
            200,
            content=xml.encode(),
            headers={"Content-Type": "application/xml"},
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(
        "ddd_policy_tracer.ingestion.hansard.hansard_source_strategy.httpx.get",
        get,
    )
    source_url = "https://www.aph.gov.au/Hansard_Display?bid=chamber%2Fhansardr%2F29171%2F"

    extracted = HansardSourceStrategy().extract_document(source_url=source_url)

    assert requested == [
        "https://www.aph.gov.au/api/hansard/link/"
        "?id=chamber%2Fhansardr%2F29171%2Ftoc&linktype=xml&fulltranscript=True",
    ]
    assert extracted.artifact_content == xml.encode()
    assert extracted.artifact_content_type == "application/xml"
    assert "Parliamentary debate text." in extracted.extracted_text
    assert extracted.published_at == "2025-11-27T00:00:00+00:00"
    assert extracted.metadata == {
        "house": HouseType.HOR.value,
        "sitting_date": "2025-11-27",
    }


def test_extract_document_reports_xml_endpoint_access_denial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not treat the live endpoint's WAF response as an acquired document."""
    monkeypatch.setattr(
        "ddd_policy_tracer.ingestion.hansard.hansard_source_strategy.httpx.get",
        lambda *_args, **_kwargs: httpx.Response(
            403,
            text="<html><title>Azure WAF</title></html>",
            request=httpx.Request("GET", "https://parlinfo.aph.gov.au/download.xml"),
        ),
    )

    with pytest.raises(SkipSourceDocumentError, match="status 403"):
        HansardSourceStrategy().extract_document(
            source_url="https://www.aph.gov.au/Hansard_Display?bid=chamber%2Fhansards%2F8297%2F",
        )
