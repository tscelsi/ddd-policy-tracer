"""Tests for APH Hansard discovery and XML extraction."""

from datetime import UTC, datetime

import httpx
import pytest

from ddd_policy_tracer.ingestion.hansard.hansard_source_strategy import (
    HANSARD_LISTING_URL,
    HansardSourceStrategy,
)
from ddd_policy_tracer.ingestion.hansard.models import HouseType
from ddd_policy_tracer.ingestion.source_strategies import SkipSourceDocumentError

_HOUSE_URL = (
    "/Parliamentary_Business/Hansard/Hansard_Display?bid=chamber%2Fhansardr%2F29171%2F&sid=0000"
)
_SENATE_URL = (
    "/Parliamentary_Business/Hansard/Hansard_Display?bid=chamber%2Fhansards%2F8297%2F&sid=0000"
)


def _listing_page(url: str, *, label: str, next_page: str | None = None) -> str:
    """Build a representative APH proceedings listing page."""
    next_link = f'<a href="{next_page}">Next</a>' if next_page else ""
    return (
        "<html><body><table><tr>"
        f'<td><a href="{url}">{label}</a></td>'
        f"</tr></table>{next_link}</body></html>"
    )


def test_discovery_follows_next_page_and_filters_by_sitting_date() -> None:
    """Discover House and Senate records within an explicit backfill range."""
    pages = {
        HANSARD_LISTING_URL: _listing_page(
            _HOUSE_URL,
            label="Thursday, 27 November 2025",
            next_page="/Parliamentary_Business/Hansard?page=2",
        ),
        "https://www.aph.gov.au/Parliamentary_Business/Hansard?page=2": _listing_page(
            _SENATE_URL,
            label="Wednesday, 26 November 2025",
        ),
    }
    fetched: list[str] = []

    def fetch(url: str, _user_agent: str) -> str:
        fetched.append(url)
        return pages[url]

    documents, pages_scanned = HansardSourceStrategy().discover_documents(
        fetch=fetch,
        published_since=datetime(2025, 11, 27, tzinfo=UTC),
        limit=None,
    )

    assert pages_scanned == 2
    assert fetched == list(pages)
    assert len(documents) == 1
    assert documents[0].source_url == ("https://www.aph.gov.au" + _HOUSE_URL)
    assert documents[0].metadata == {
        "house": HouseType.HOR.value,
        "sitting_date": "2025-11-27",
    }


def test_discovery_rejects_listing_without_hansard_records() -> None:
    """Fail explicitly when the APH listing no longer has recognized record links."""
    with pytest.raises(ValueError, match="No Hansard display links"):
        HansardSourceStrategy().discover_documents(
            fetch=lambda _url, _agent: "<html><body>Changed listing</body></html>",
            published_since=datetime(2025, 11, 1, tzinfo=UTC),
            limit=None,
        )


def test_extract_document_downloads_view_xml_and_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """Persistable extraction returns the raw XML and visible transcript text."""
    xml = (
        "<hansard><session.header><date>2025-11-27</date></session.header>"
        "<chamber.xscript><p>Parliamentary debate text.</p></chamber.xscript></hansard>"
    )
    responses = iter(
        [
            httpx.Response(
                200,
                text='<a href="/download.xml"><span>View XML</span></a>',
                request=httpx.Request("GET", "https://www.aph.gov.au/display"),
            ),
            httpx.Response(
                200,
                content=xml.encode(),
                headers={"Content-Type": "application/xml"},
                request=httpx.Request("GET", "https://www.aph.gov.au/download.xml"),
            ),
        ],
    )
    requested: list[str] = []

    def get(url: str, **_kwargs: object) -> httpx.Response:
        requested.append(url)
        return next(responses)

    monkeypatch.setattr(
        "ddd_policy_tracer.ingestion.hansard.hansard_source_strategy.httpx.get",
        get,
    )
    source_url = "https://www.aph.gov.au/Hansard_Display?bid=chamber%2Fhansardr%2F29171%2F"

    extracted = HansardSourceStrategy().extract_document(source_url=source_url)

    assert requested == [
        source_url,
        "https://www.aph.gov.au/download.xml",
    ]
    assert extracted.artifact_content == xml.encode()
    assert extracted.artifact_content_type == "application/xml"
    assert "Parliamentary debate text." in extracted.extracted_text
    assert extracted.published_at == "2025-11-27T00:00:00+00:00"
    assert extracted.metadata == {
        "house": HouseType.HOR.value,
        "sitting_date": "2025-11-27",
    }


def test_extract_document_rejects_a_page_without_view_xml(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report a source page that does not expose a usable XML link."""
    monkeypatch.setattr(
        "ddd_policy_tracer.ingestion.hansard.hansard_source_strategy.httpx.get",
        lambda *_args, **_kwargs: httpx.Response(
            200,
            text="<html>not Hansard</html>",
            request=httpx.Request("GET", "https://www.aph.gov.au/display"),
        ),
    )

    with pytest.raises(SkipSourceDocumentError, match="no View XML link"):
        HansardSourceStrategy().extract_document(
            source_url="https://www.aph.gov.au/Hansard_Display?bid=chamber%2Fhansards%2F8297%2F",
        )
