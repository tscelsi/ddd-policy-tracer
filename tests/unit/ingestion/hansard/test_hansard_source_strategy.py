"""Tests for APH Hansard discovery and XML extraction."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from bs4 import BeautifulSoup
from selenium.common.exceptions import NoSuchElementException
from selenium.webdriver.common.by import By

from ddd_policy_tracer.ingestion.hansard import hansard_source_strategy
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


class _FakeElement:
    """Provide one clickable XML control in the simulated proceedings page."""

    def __init__(self, driver: _FakeDriver) -> None:
        """Bind the XML control to the browser state it changes."""
        self._driver = driver

    def is_displayed(self) -> bool:
        """Expose the visible control to Selenium's clickability condition."""
        return True

    def is_enabled(self) -> bool:
        """Expose the enabled control to Selenium's clickability condition."""
        return True

    def click(self) -> None:
        """Open the XML response in a second browser tab."""
        self._driver.open_xml_tab()


class _FakeSwitchTo:
    """Record the browser tab selected by the extraction flow."""

    def __init__(self, driver: _FakeDriver) -> None:
        """Bind tab selection to one simulated browser."""
        self._driver = driver

    def window(self, handle: str) -> None:
        """Select a known browser window."""
        self._driver.selected_window = handle


class _FakeDriver:
    """Model the Selenium interactions needed to download one XML record."""

    def __init__(self, xml_page: str) -> None:
        """Prepare a proceedings tab and an XML page to open."""
        self._xml_page = xml_page
        self.page_source = ""
        self.window_handles = ["proceedings"]
        self.switch_to = _FakeSwitchTo(self)
        self.requested_url: str | None = None
        self.selected_window: str | None = None
        self.click_count = 0
        self.quit_called = False
        self._current_url = "about:blank"
        self._element = _FakeElement(self)

    @property
    def current_url(self) -> str:
        """Report the selected browser tab URL."""
        return self._current_url

    def get(self, url: str) -> None:
        """Navigate to the proceedings record."""
        self.requested_url = url

    def open_xml_tab(self) -> None:
        """Open a loaded XML response in a second browser tab."""
        self.window_handles.append("xml")
        self.page_source = self._xml_page
        self._current_url = "https://parlinfo.aph.gov.au/hansard.xml"
        self.click_count += 1

    def find_element(self, by: str, _value: str) -> _FakeElement:
        """Return the XML control or a visible loaded Hansard root."""
        assert by in {By.XPATH, By.TAG_NAME}
        return self._element

    def quit(self) -> None:
        """Close the simulated browser session."""
        self.quit_called = True


class _DelayedNavigationDriver(_FakeDriver):
    """Keep a newly opened tab blank until its URL is checked."""

    def __init__(self, xml_page: str) -> None:
        """Prepare a blank XML tab that navigates when polled."""
        super().__init__(xml_page)
        self._current_url = "about:blank"

    @property
    def current_url(self) -> str:
        """Complete the simulated navigation when the strategy waits for it."""
        self._current_url = "https://parlinfo.aph.gov.au/hansard.xml"
        return self._current_url

    def open_xml_tab(self) -> None:
        """Open the XML tab but leave it blank until navigation is polled."""
        self.window_handles.append("xml")
        self.page_source = self._xml_page
        self._current_url = "about:blank"
        self.click_count += 1

    def find_element(self, by: str, value: str) -> _FakeElement:
        """Expose the Hansard root only after the new tab has navigated."""
        if by == By.TAG_NAME and self._current_url == "about:blank":
            raise NoSuchElementException("XML tab is still blank")
        return super().find_element(by, value)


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


def test_extract_document_uses_selenium_to_download_xml_and_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Open the dynamic View XML control and return its transcript content."""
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
    driver = _FakeDriver(xml)
    monkeypatch.setattr(
        hansard_source_strategy,
        "create_driver",
        lambda *, headless: driver,
        raising=False,
    )
    monkeypatch.setattr(
        httpx,
        "get",
        lambda *_args, **_kwargs: pytest.fail("extract_document must use Selenium, not httpx"),
    )
    source_url = "https://www.aph.gov.au/Hansard_Display?bid=chamber%2Fhansardr%2F29171%2F"

    extracted = HansardSourceStrategy().extract_document(source_url=source_url)

    assert driver.requested_url == source_url
    assert driver.click_count == 1
    assert driver.selected_window == "xml"
    assert driver.quit_called
    assert extracted.artifact_content == xml.encode()
    assert extracted.artifact_content_type == "application/xml"
    assert "Parliamentary debate text." in extracted.extracted_text
    assert extracted.published_at == "2025-11-27T00:00:00+00:00"
    assert extracted.metadata == {
        "house": HouseType.HOR.value,
        "sitting_date": "2025-11-27",
    }


def test_extract_document_waits_for_new_tab_navigation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wait for a blank XML tab to navigate before looking for the Hansard root."""
    xml = (
        "<hansard><session.header><date>2025-11-27</date></session.header>"
        "<chamber.xscript><p>Parliamentary debate text.</p></chamber.xscript></hansard>"
    )
    driver = _DelayedNavigationDriver(xml)
    monkeypatch.setattr(
        hansard_source_strategy,
        "create_driver",
        lambda *, headless: driver,
        raising=False,
    )

    extracted = HansardSourceStrategy().extract_document(
        source_url="https://www.aph.gov.au/Hansard_Display?bid=chamber%2Fhansardr%2F29171%2F",
    )

    assert driver.current_url != "about:blank"
    assert driver.quit_called
    assert extracted.artifact_content == xml.encode()


def test_extract_document_rejects_non_hansard_browser_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not treat a browser challenge page as an acquired Hansard document."""
    driver = _FakeDriver("<html><title>Azure WAF</title></html>")
    monkeypatch.setattr(
        hansard_source_strategy,
        "create_driver",
        lambda *, headless: driver,
        raising=False,
    )

    with pytest.raises(SkipSourceDocumentError, match="hansard root"):
        HansardSourceStrategy().extract_document(
            source_url="https://www.aph.gov.au/Hansard_Display?bid=chamber%2Fhansards%2F8297%2F",
        )
    assert driver.quit_called
