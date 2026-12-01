"""Domain contracts for extracting and applying parliamentary metadata filters."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

from pydantic import BaseModel, model_validator


class MetadataFilterExtractionError(RuntimeError):
    """Signal unusable structured output from a metadata-filter provider."""


@dataclass(frozen=True)
class MetadataFilter:
    """Constrain retrieval to matching Hansard speakers, dates, and bills."""

    talker_ids: tuple[str, ...] = ()
    date_from: date | None = None
    date_to: date | None = None
    bill_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Reject contradictory date ranges and unusable speaker identifiers."""
        if self.date_from is not None and self.date_to is not None:
            if self.date_from > self.date_to:
                raise ValueError("date_from must not be later than date_to")
        if any(not talker_id.strip() for talker_id in self.talker_ids):
            raise ValueError("talker_ids must not contain empty values")
        if any(not bill_id.strip() for bill_id in self.bill_ids):
            raise ValueError("bill_ids must not contain empty values")
        object.__setattr__(self, "talker_ids", tuple(dict.fromkeys(self.talker_ids)))
        object.__setattr__(self, "bill_ids", tuple(dict.fromkeys(self.bill_ids)))

    @property
    def is_empty(self) -> bool:
        """Report whether retrieval should remain unfiltered."""
        return (
            not self.talker_ids
            and self.date_from is None
            and self.date_to is None
            and not self.bill_ids
        )


@dataclass(frozen=True)
class AppliedFilterValue:
    """Pair a resolved metadata identity with its human-readable canonical name."""

    id: str
    name: str

    def __post_init__(self) -> None:
        """Reject unusable identities or display names."""
        if not self.id.strip():
            raise ValueError("id must not be empty")
        if not self.name.strip():
            raise ValueError("name must not be empty")


@dataclass(frozen=True)
class AppliedMetadataFilters:
    """Describe the exact resolved constraints used for a retrieval."""

    date_from: date | None = None
    date_to: date | None = None
    speakers: tuple[AppliedFilterValue, ...] = ()
    bills: tuple[AppliedFilterValue, ...] = ()

    def __post_init__(self) -> None:
        """Reject contradictory date ranges and duplicate resolved identities."""
        if self.date_from is not None and self.date_to is not None:
            if self.date_from > self.date_to:
                raise ValueError("date_from must not be later than date_to")
        object.__setattr__(
            self,
            "speakers",
            tuple({speaker.id: speaker for speaker in self.speakers}.values()),
        )
        object.__setattr__(
            self,
            "bills",
            tuple({bill.id: bill for bill in self.bills}.values()),
        )

    @property
    def is_empty(self) -> bool:
        """Report whether the completed retrieval used no metadata constraints."""
        return (
            self.date_from is None
            and self.date_to is None
            and not self.speakers
            and not self.bills
        )

    def to_retrieval_filter(self) -> MetadataFilter:
        """Build the stable-ID filter contract consumed by retrieval adapters."""
        return MetadataFilter(
            talker_ids=tuple(speaker.id for speaker in self.speakers),
            date_from=self.date_from,
            date_to=self.date_to,
            bill_ids=tuple(bill.id for bill in self.bills),
        )


@dataclass(frozen=True)
class ClarificationExchange:
    """Record one assistant clarification and the user's answer to it."""

    question: str
    answer: str


@dataclass(frozen=True)
class MetadataFilterContext:
    """Carry only the active search state needed to interpret a follow-up."""

    applied_filters: AppliedMetadataFilters | None = None
    correction: str | None = None
    clarification_history: tuple[ClarificationExchange, ...] = ()

    def __post_init__(self) -> None:
        """Require meaningful continuation content and valid clarification turns."""
        if self.correction is not None and not self.correction.strip():
            raise ValueError("correction must not be blank")
        if not self.correction and not self.clarification_history:
            raise ValueError("continuation context must include a correction or clarification")
        if any(
            not exchange.question.strip() or not exchange.answer.strip()
            for exchange in self.clarification_history
        ):
            raise ValueError("clarification exchanges must not contain blank text")


class MetadataFilterExtraction(BaseModel):
    """Represent supported and unsupported constraints found in a user question."""

    model_config = {"frozen": True}

    date_from: date | None = None
    date_to: date | None = None
    speaker_names: tuple[str, ...] = ()
    bill_names: tuple[str, ...] = ()
    unsupported_filters: tuple[str, ...] = ()
    clarification_question: str | None = None

    @model_validator(mode="after")
    def validate_contract(self) -> MetadataFilterExtraction:
        """Reject an invalid extracted date range or blank requested values."""
        if self.date_from is not None and self.date_to is not None:
            if self.date_from > self.date_to:
                raise ValueError("date_from must not be later than date_to")
        if any(not name.strip() for name in self.speaker_names):
            raise ValueError("speaker_names must not contain empty values")
        if any(not bill_name.strip() for bill_name in self.bill_names):
            raise ValueError("bill_names must not contain empty values")
        if any(not value.strip() for value in self.unsupported_filters):
            raise ValueError("unsupported_filters must not contain empty values")
        if self.clarification_question is not None:
            if not self.clarification_question.strip():
                raise ValueError("clarification_question must not be blank")
        return self


METADATA_FILTER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "date_from": {"type": ["string", "null"]},
        "date_to": {"type": ["string", "null"]},
        "speaker_names": {"type": "array", "items": {"type": "string"}},
        "bill_names": {"type": "array", "items": {"type": "string"}},
        "unsupported_filters": {"type": "array", "items": {"type": "string"}},
        "clarification_question": {"type": ["string", "null"]},
    },
    "required": [
        "date_from",
        "date_to",
        "speaker_names",
        "bill_names",
        "unsupported_filters",
        "clarification_question",
    ],
    "additionalProperties": False,
}
