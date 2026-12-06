"""Domain contracts for extracting and applying parliamentary metadata filters."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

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

    def __post_init__(self) -> None:
        """Reject contradictory dates and unusable exact-match identities."""
        if self.date_from is not None and self.date_to is not None:
            if self.date_from > self.date_to:
                raise ValueError("date_from must not be later than date_to")
        for field_name in ("talker_ids", "source_ids", "bill_ids", "source_document_ids"):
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
        )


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
    organization_names: tuple[str, ...] = ()
    bill_names: tuple[str, ...] = ()
    source_document_references: tuple[str, ...] = ()
    seed_document_references: tuple[str, ...] = ()
    evidence_lanes: tuple[EvidenceLaneExtraction, ...] = ()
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
        if any(not name.strip() for name in self.organization_names):
            raise ValueError("organization_names must not contain empty values")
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
        "organization_names": {"type": "array", "items": {"type": "string"}},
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
    },
    "required": [
        "date_from",
        "date_to",
        "speaker_names",
        "organization_names",
        "bill_names",
        "source_document_references",
        "seed_document_references",
        "evidence_lanes",
        "unsupported_filters",
        "clarification_question",
    ],
    "additionalProperties": False,
}
