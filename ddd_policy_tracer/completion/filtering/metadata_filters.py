"""Domain contracts for extracting and applying parliamentary metadata filters."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator


class MetadataFilterExtractionError(RuntimeError):
    """Signal unusable structured output from a metadata-filter provider."""


@dataclass(frozen=True)
class MetadataFilter:
    """Constrain retrieval to matching speakers, dates, bills, and indexed sources."""

    talker_ids: tuple[str, ...] = ()
    source_ids: tuple[str, ...] = ()
    date_from: date | None = None
    date_to: date | None = None
    bill_ids: tuple[str, ...] = ()
    source_document_ids: tuple[str, ...] = ()
    speech_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Reject contradictory dates and unusable exact-match identities."""
        if self.date_from is not None and self.date_to is not None:
            if self.date_from > self.date_to:
                raise ValueError("date_from must not be later than date_to")
        for field_name in (
            "talker_ids",
            "source_ids",
            "bill_ids",
            "source_document_ids",
            "speech_ids",
        ):
            values = getattr(self, field_name)
            if any(not value.strip() for value in values):
                raise ValueError(f"{field_name} must not contain empty values")
            object.__setattr__(self, field_name, tuple(dict.fromkeys(values)))

    @property
    def is_empty(self) -> bool:
        """Report whether retrieval should remain unfiltered."""
        return (
            not self.talker_ids
            and not self.source_ids
            and self.date_from is None
            and self.date_to is None
            and not self.bill_ids
            and not self.source_document_ids
            and not self.speech_ids
        )


@dataclass(frozen=True)
class AppliedFilterValue:
    """Keep a resolved metadata identity paired with its canonical label."""

    id: str
    name: str

    def __post_init__(self) -> None:
        """Reject unresolved or unnamed filter identities."""
        if not self.id.strip() or not self.name.strip():
            raise ValueError("applied filter identities and names must not be empty")


@dataclass(frozen=True)
class AppliedMetadataFilters:
    """Represent the exact speaker, bill, and date scope used for retrieval."""

    date_from: date | None = None
    date_to: date | None = None
    speakers: tuple[AppliedFilterValue, ...] = ()
    bills: tuple[AppliedFilterValue, ...] = ()

    def __post_init__(self) -> None:
        """Reject contradictory date bounds and repeated resolved identities."""
        if self.date_from is not None and self.date_to is not None:
            if self.date_from > self.date_to:
                raise ValueError("date_from must not be later than date_to")
        for field_name in ("speakers", "bills"):
            values = getattr(self, field_name)
            ids = tuple(value.id for value in values)
            if len(set(ids)) != len(ids):
                raise ValueError(f"{field_name} must not contain duplicate identities")

    @property
    def is_empty(self) -> bool:
        """Report whether no metadata constraints were applied."""
        return (
            self.date_from is None and self.date_to is None and not self.speakers and not self.bills
        )

    def to_retrieval_filter(self) -> MetadataFilter:
        """Convert resolved identities to the retrieval adapter's filter contract."""
        return MetadataFilter(
            talker_ids=tuple(speaker.id for speaker in self.speakers),
            date_from=self.date_from,
            date_to=self.date_to,
            bill_ids=tuple(bill.id for bill in self.bills),
        )


@dataclass(frozen=True)
class ClarificationExchange:
    """Record one question and answer used to resolve retrieval intent."""

    question: str
    answer: str

    def __post_init__(self) -> None:
        """Reject empty clarification turns."""
        if not self.question.strip() or not self.answer.strip():
            raise ValueError("clarification questions and answers must not be empty")


@dataclass(frozen=True)
class MetadataFilterContext:
    """Carry prior resolved filters and user clarification into a follow-up."""

    applied_filters: AppliedMetadataFilters | None = None
    correction: str | None = None
    clarification_history: tuple[ClarificationExchange, ...] = ()

    def __post_init__(self) -> None:
        """Require follow-up context to contain a correction or clarification."""
        if self.correction is not None and not self.correction.strip():
            raise ValueError("correction must not be empty")
        if self.correction is None and not self.clarification_history:
            raise ValueError("context must include a correction or clarification history")


class EvidenceLaneExtraction(BaseModel):
    """Describe one independently scoped subject or chronology period."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    speaker_names: tuple[str, ...] = ()
    date_from: date | None = None
    date_to: date | None = None

    @model_validator(mode="after")
    def validate_contract(self) -> EvidenceLaneExtraction:
        """Require a distinct, usable scope for each evidence lane."""
        if not self.name.strip():
            raise ValueError("evidence lane name must not be blank")
        if any(not name.strip() for name in self.speaker_names):
            raise ValueError("evidence lane speaker names must not contain empty values")
        if self.date_from is not None and self.date_to is not None:
            if self.date_from > self.date_to:
                raise ValueError("evidence lane date_from must not be later than date_to")
        if not self.speaker_names and self.date_from is None and self.date_to is None:
            raise ValueError("evidence lane must identify a speaker or date period")
        return self


class MetadataFilterExtraction(BaseModel):
    """Represent supported and unsupported constraints found in a user question."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    date_from: date | None = None
    date_to: date | None = None
    speaker_names: tuple[str, ...] = ()
    bill_names: tuple[str, ...] = ()
    source_document_references: tuple[str, ...] = ()
    seed_document_references: tuple[str, ...] = ()
    evidence_lanes: tuple[EvidenceLaneExtraction, ...] = ()
    unsupported_filters: tuple[str, ...] = ()
    clarification_question: str | None = None
    page_context_role: Literal["scope", "seed", "unused"] | None = None
    passage_role: Literal["subject", "seed"] | None = None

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
        for field_name in ("source_document_references", "seed_document_references"):
            if any(not value.strip() for value in getattr(self, field_name)):
                raise ValueError(f"{field_name} must not contain empty values")
        lane_names = tuple(lane.name.strip().casefold() for lane in self.evidence_lanes)
        if len(set(lane_names)) != len(lane_names):
            raise ValueError("evidence lane names must be unique")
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
        "source_document_references": {"type": "array", "items": {"type": "string"}},
        "seed_document_references": {"type": "array", "items": {"type": "string"}},
        "evidence_lanes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "speaker_names": {"type": "array", "items": {"type": "string"}},
                    "date_from": {"type": ["string", "null"]},
                    "date_to": {"type": ["string", "null"]},
                },
                "required": ["name", "speaker_names", "date_from", "date_to"],
                "additionalProperties": False,
            },
        },
        "unsupported_filters": {"type": "array", "items": {"type": "string"}},
        "clarification_question": {"type": ["string", "null"]},
        "page_context_role": {
            "type": ["string", "null"],
            "enum": ["scope", "seed", "unused", None],
        },
        "passage_role": {"type": ["string", "null"], "enum": ["subject", "seed", None]},
    },
    "required": [
        "date_from",
        "date_to",
        "speaker_names",
        "bill_names",
        "source_document_references",
        "seed_document_references",
        "evidence_lanes",
        "unsupported_filters",
        "clarification_question",
        "page_context_role",
        "passage_role",
    ],
    "additionalProperties": False,
}
