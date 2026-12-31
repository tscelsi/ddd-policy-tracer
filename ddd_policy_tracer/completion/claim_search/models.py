"""Domain contracts for searching claims."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import date

from ddd_policy_tracer.enrichment.claims.models import ClaimKind, ClaimVoice


class ClaimsUnavailableError(RuntimeError):
    """Signal a database whose claims have not been extracted and indexed yet."""


class ClaimSort(enum.StrEnum):
    """The order claims are listed in."""

    RELEVANCE = "relevance"
    OLDEST = "oldest"
    NEWEST = "newest"


@dataclass(frozen=True)
class ClaimFilters:
    """Limit a search; parties are party-group keys or Hansard codes, as held on the day."""

    talker_ids: tuple[str, ...] = ()
    parties: tuple[str, ...] = ()
    kind: ClaimKind | None = None
    date_from: date | None = None
    date_to: date | None = None
    include_reported: bool = False

    def __post_init__(self) -> None:
        """Reject a period that ends before it starts."""
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("date_from must not be later than date_to")


@dataclass(frozen=True)
class QuestionReading:
    """How a question was understood: its topic, filters, order, and what was unclear."""

    topic: str
    filters: ClaimFilters = field(default_factory=ClaimFilters)
    sort: ClaimSort | None = None
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ClaimMatch:
    """A claim that fits a search, with what is needed to rank and count it."""

    claim_id: str
    speech_id: str
    date: date
    party: str | None
    similarity: float | None = None
    keyword_rank: int | None = None


@dataclass(frozen=True)
class FoundClaim:
    """A claim as a reader sees it, with where to find its words in the speech."""

    claim_id: str
    speech_id: str
    part_id: str
    start_char: int
    end_char: int
    quote: str
    restated: str
    kind: ClaimKind
    voice: ClaimVoice
    reported_holder: str | None
    date: date
    talker_id: str
    speaker_name: str | None
    party: str | None
    house: str
    chamber: str
    debate_title: str | None


@dataclass(frozen=True)
class TimelineCount:
    """How many matching claims one party made in one quarter, such as "2025-Q3"."""

    quarter: str
    party: str | None
    claim_count: int


@dataclass(frozen=True)
class FilterChoice:
    """A value a reader can filter by, and its label."""

    value: str
    label: str


@dataclass(frozen=True)
class ClaimSearchOptions:
    """What can be filtered by, and how much of the record has been read for claims."""

    speakers: tuple[FilterChoice, ...]
    parties: tuple[FilterChoice, ...]
    claim_count: int
    speeches_read: int
    speeches_saved: int
    first_date: date | None
    latest_date: date | None


@dataclass(frozen=True)
class ClaimSearch:
    """One page of matching claims, with the reading and counts behind the whole result."""

    question: str
    reading: QuestionReading
    sort: ClaimSort
    items: tuple[FoundClaim, ...]
    page: int
    page_size: int
    total: int
    speech_count: int
    timeline: tuple[TimelineCount, ...]
