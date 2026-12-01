"""Discovery and extraction for Australian Parliament Hansard proceedings."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from urllib.parse import parse_qs, urlencode, urljoin, urlparse, urlsplit, urlunsplit

import httpx
from bs4 import BeautifulSoup
from bs4.element import Tag

from ddd_policy_tracer.ingestion.adapters import DiscoveredDocument
from ddd_policy_tracer.ingestion.hansard.models import HouseType
from ddd_policy_tracer.ingestion.source_strategies import (
    AbstractSourceStrategy,
    ExtractedSourceDocument,
    SkipSourceDocumentError,
)

HANSARD_LISTING_URL = "https://www.aph.gov.au/Parliamentary_Business/Hansard"
CORRECTION_LOOKBACK = timedelta(days=30)
HANSARD_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:143.0) "
    "Gecko/20100101 Firefox/143.0"
)
_DATE_PATTERN = re.compile(
    r"\b(?:(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),?\s+)?"
    r"(?P<day>\d{1,2})\s+(?P<month>[A-Za-z]+)\s+(?P<year>\d{4})\b",
    flags=re.IGNORECASE,
)
_ARCHIVE_DATE_PATTERN = re.compile(
    r"\b(?P<day>\d{1,2})-(?P<month>[A-Za-z]+)-(?P<year>\d{4})\b",
    flags=re.IGNORECASE,
)
_ISO_DATE_PATTERN = re.compile(r"\b(?P<date>\d{4}-\d{2}-\d{2})\b")


class HansardSourceStrategy(AbstractSourceStrategy):
    """Discover proceedings records and extract their source XML and text."""

    def discover_documents(
        self,
        *,
        fetch: Callable[[str, str], str],
        published_since: datetime | None,
        limit: int | None,
    ) -> tuple[list[DiscoveredDocument], int]:
        """Return listed Hansard proceedings inside the requested date window."""
        if limit is not None and limit <= 0:
            return [], 0

        cutoff = _normalize_cutoff(published_since)
        pending_urls = [HANSARD_LISTING_URL]
        visited: set[str] = set()
        entries_by_url: dict[str, DiscoveredDocument] = {}
        pages_scanned = 0

        while pending_urls:
            page_url = pending_urls.pop(0)
            if page_url in visited:
                continue
            visited.add(page_url)
            page_html = fetch(page_url, HANSARD_USER_AGENT)
            page_entries, next_url = _parse_listing_page(page_html, page_url)
            pages_scanned += 1

            if page_url == HANSARD_LISTING_URL:
                pending_urls.extend(_archive_listing_urls(page_html, page_url))
            if next_url is not None:
                pending_urls.append(next_url)

            for entry in page_entries:
                if _is_on_or_after(entry.published_at, cutoff):
                    entries_by_url.setdefault(entry.source_url, entry)
                    if limit is not None and len(entries_by_url) >= limit:
                        return list(entries_by_url.values()), pages_scanned

        if not entries_by_url and pages_scanned == 0:
            raise ValueError("Hansard listing was not scanned")
        return list(entries_by_url.values()), pages_scanned

    def extract_document(self, *, source_url: str) -> ExtractedSourceDocument:
        """Fetch the APH XML API artifact and derive plain text from its transcript."""
        house = _house_from_url(source_url)
        xml_url = _xml_api_url(source_url)
        response = httpx.get(
            xml_url,
            headers={"User-Agent": HANSARD_USER_AGENT},
            timeout=30,
            follow_redirects=True,
        )
        if response.status_code != 200:
            raise SkipSourceDocumentError(
                f"Hansard XML fetch failed with status {response.status_code}",
            )

        xml_content = response.content
        if not _is_hansard_xml(xml_content):
            raise SkipSourceDocumentError("Hansard XML response did not contain a hansard root")

        xml_soup = BeautifulSoup(xml_content, "xml")
        session_header = xml_soup.find("session.header")
        date_tag = session_header.find("date") if session_header else None
        if date_tag is None or not date_tag.get_text(strip=True):
            raise SkipSourceDocumentError("Hansard XML has no session date")
        sitting_date = _parse_date(date_tag.get_text(strip=True))
        if sitting_date is None:
            raise SkipSourceDocumentError("Hansard XML has an unparseable session date")

        extracted_text = xml_soup.get_text(" ", strip=True)
        if not extracted_text:
            raise SkipSourceDocumentError("Hansard XML contains no extractable text")

        return ExtractedSourceDocument(
            file_name=f"hansard-{house.value}-{sitting_date.isoformat()}.xml",
            artifact_content_type="application/xml",
            artifact_content=xml_content,
            extracted_text=extracted_text,
            published_at=_published_at(sitting_date),
            metadata={
                "house": house.value,
                "sitting_date": sitting_date.isoformat(),
            },
        )


def _parse_listing_page(
    page_html: str,
    page_url: str,
) -> tuple[list[DiscoveredDocument], str | None]:
    """Extract proceedings candidates and a conventional next-page link."""
    soup = BeautifulSoup(page_html, "html.parser")
    entries: list[DiscoveredDocument] = []
    hansard_links = [
        anchor
        for anchor in soup.find_all("a", href=True)
        if "hansard_display" in str(anchor.get("href", "")).casefold()
    ]

    for anchor in hansard_links:
        source_url = _canonical_record_url(urljoin(page_url, str(anchor["href"])))
        house = _house_from_url(source_url, fallback_text=_listing_context(anchor))
        sitting_date = _listing_date(anchor)
        if sitting_date is None:
            raise ValueError(f"Could not read the sitting date for Hansard record {source_url}")
        entries.append(
            DiscoveredDocument(
                source_url=source_url,
                published_at=_published_at(sitting_date),
                metadata={
                    "house": house.value,
                    "sitting_date": sitting_date.isoformat(),
                },
            ),
        )

    if not hansard_links:
        raise ValueError(f"No Hansard display links found on listing page {page_url}")
    return entries, _next_page_url(soup, page_url)


def _archive_listing_urls(page_html: str, page_url: str) -> list[str]:
    """Find official House and Senate archive pages linked from the Hansard landing page."""
    soup = BeautifulSoup(page_html, "html.parser")
    archive_urls: dict[str, None] = {}
    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"])
        path = urlparse(href).path.casefold()
        if path.endswith("/hansreps_2011") or path.endswith("/hanssen261110"):
            archive_urls.setdefault(urljoin(page_url, href), None)
    if len(archive_urls) != 2:
        raise ValueError(
            "APH Hansard landing page did not expose both House and Senate archive links",
        )
    return list(archive_urls)


def _listing_context(anchor: Tag) -> str:
    """Read nearby listing text used to identify a chamber and sitting date."""
    container = anchor.find_parent(["tr", "li", "article"])
    if container is not None:
        return container.get_text(" ", strip=True)
    parent = anchor.parent
    if isinstance(parent, Tag):
        return parent.get_text(" ", strip=True)
    return anchor.get_text(" ", strip=True)


def _listing_date(anchor: Tag) -> date | None:
    """Find a sitting date in the link text or its listing container."""
    context = _listing_context(anchor)
    aria_label = anchor.get("aria-label", "")
    date_from_label = _parse_date(
        f"{aria_label} {anchor.get_text(' ', strip=True)} {context}",
    )
    if date_from_label is not None:
        return date_from_label

    table = anchor.find_parent("table")
    row = anchor.find_parent("tr")
    if table is None or row is None:
        return None
    year_heading = table.find_previous_sibling(["h2", "h3", "h4"])
    month_cell = row.find("td")
    day_text = anchor.get_text(" ", strip=True)
    if year_heading is None or month_cell is None or not day_text.isdigit():
        return None
    try:
        return datetime.strptime(
            f"{day_text} {month_cell.get_text(' ', strip=True)} "
            f"{year_heading.get_text(strip=True)}",
            "%d %B %Y",
        ).date()
    except ValueError:
        return None


def _parse_date(value: str) -> date | None:
    """Parse common APH date labels into a calendar date."""
    iso_match = _ISO_DATE_PATTERN.search(value)
    if iso_match:
        try:
            return date.fromisoformat(iso_match.group("date"))
        except ValueError:
            return None

    match = _DATE_PATTERN.search(value)
    date_format_values = ("%d %B %Y", "%d %b %Y")
    if match is not None:
        date_text = f"{match.group('day')} {match.group('month')} {match.group('year')}"
    else:
        match = _ARCHIVE_DATE_PATTERN.search(value)
        if match is None:
            return None
        date_text = f"{match.group('day')}-{match.group('month')}-{match.group('year')}"
        date_format_values = ("%d-%B-%Y", "%d-%b-%Y")
    for date_format in date_format_values:
        try:
            return datetime.strptime(date_text, date_format).date()
        except ValueError:
            continue
    return None


def _house_from_url(source_url: str, *, fallback_text: str = "") -> HouseType:
    """Resolve the House or Senate from the APH proceedings identifier."""
    query = parse_qs(urlparse(source_url).query)
    bid = " ".join(query.get("bid", [])).casefold()
    context = f"{bid} {fallback_text}".casefold()
    if "hansardr" in context or "house of representatives" in context or "federation" in context:
        return HouseType.HOR
    if "hansards" in context or "senate" in context:
        return HouseType.SENATE
    raise ValueError(f"Could not identify House or Senate for Hansard URL {source_url}")


def _canonical_record_url(source_url: str) -> str:
    """Keep record identity stable when historical links use HTTP or omit www."""
    parts = urlsplit(source_url)
    return urlunsplit(("https", "www.aph.gov.au", parts.path, parts.query, ""))


def _next_page_url(soup: BeautifulSoup, page_url: str) -> str | None:
    """Resolve a rel=next or plainly labelled next-page link."""
    for anchor in soup.find_all("a", href=True):
        rel = anchor.get("rel")
        if isinstance(rel, str):
            rel_values = rel.split()
        elif rel is not None:
            rel_values = [str(value) for value in rel]
        else:
            rel_values = []
        label = " ".join(
            (
                anchor.get_text(" ", strip=True),
                str(anchor.get("aria-label", "")),
                " ".join(rel_values),
            ),
        ).casefold()
        if "next" in label or label.strip() == ">":
            return urljoin(page_url, str(anchor["href"]))
    return None


def _xml_api_url(source_url: str) -> str:
    """Build the official APH full-transcript XML endpoint from a record URL."""
    query = parse_qs(urlparse(source_url).query)
    bid = query.get("bid", [None])[0]
    if bid is None or not bid.startswith("chamber/"):
        raise SkipSourceDocumentError("Hansard record URL has no recognized bid")
    api_query = urlencode(
        {
            "id": f"{bid.rstrip('/')}/toc",
            "linktype": "xml",
            "fulltranscript": "True",
        },
    )
    parts = urlsplit(source_url)
    return urlunsplit(
        (parts.scheme, parts.netloc, "/api/hansard/link/", api_query, ""),
    )


def _is_hansard_xml(content: bytes) -> bool:
    """Check that the XML payload contains a Hansard root element."""
    soup = BeautifulSoup(content, "xml")
    return soup.find("hansard") is not None


def _normalize_cutoff(published_since: datetime | None) -> datetime:
    """Use the explicit backfill cutoff or the routine 30-day correction window."""
    cutoff = published_since or (datetime.now(UTC) - CORRECTION_LOOKBACK)
    if cutoff.tzinfo is None:
        return cutoff.replace(tzinfo=UTC)
    return cutoff.astimezone(UTC)


def _is_on_or_after(published_at: str | None, cutoff: datetime) -> bool:
    """Compare a candidate's publication date with a UTC discovery cutoff."""
    if published_at is None:
        return False
    parsed = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC).date() >= cutoff.date()


def _published_at(sitting_date: date) -> str:
    """Represent a sitting date as midnight UTC for generic date filtering."""
    return datetime.combine(sitting_date, time.min, tzinfo=UTC).isoformat()
