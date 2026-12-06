"""Validated retrieval plans for exact scope and seed-based discovery."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ddd_policy_tracer.completion.filtering.metadata_filters import MetadataFilter

_SEED_CONTEXT_CHARACTER_LIMIT = 4_000


@dataclass(frozen=True)
class SeedDocumentContext:
    """Keep a resolved seed identity paired with its source speech text."""

    source_document_id: str
    text: str

    def __post_init__(self) -> None:
        """Reject unresolved or empty seed evidence."""
        if not self.source_document_id.strip():
            raise ValueError("source_document_id must not be empty")
        if not self.text.strip():
            raise ValueError("seed document text must not be empty")


@dataclass(frozen=True)
class EvidenceLane:
    """Keep one comparison subject or chronology period paired with its filters."""

    name: str
    filters: MetadataFilter | None
    date_from: date | None = None
    date_to: date | None = None

    def __post_init__(self) -> None:
        """Reject unnamed or contradictory evidence lanes."""
        if not self.name.strip():
            raise ValueError("evidence lane name must not be empty")
        if self.date_from is not None and self.date_to is not None:
            if self.date_from > self.date_to:
                raise ValueError("evidence lane date_from must not be later than date_to")


@dataclass(frozen=True)
class RetrievalPlan:
    """Separate exact candidate constraints from source material used as seed context."""

    question: str
    exact_match: MetadataFilter
    seed_contexts: tuple[SeedDocumentContext, ...] = ()
    evidence_lanes: tuple[EvidenceLane, ...] = ()

    def __post_init__(self) -> None:
        """Reject incomplete questions and repeated seed identities."""
        if not self.question.strip():
            raise ValueError("question must not be empty")
        source_document_ids = tuple(
            context.source_document_id for context in self.seed_contexts
        )
        if len(set(source_document_ids)) != len(source_document_ids):
            raise ValueError("seed contexts must not repeat source documents")
        lane_names = tuple(lane.name.strip().casefold() for lane in self.evidence_lanes)
        if len(set(lane_names)) != len(lane_names):
            raise ValueError("evidence lanes must not repeat names")

    @property
    def retrieval_query(self) -> str:
        """Add seed evidence to the search target without turning it into a filter."""
        if not self.seed_contexts:
            return self.question
        contexts = "\n\n".join(
            context.text[:_SEED_CONTEXT_CHARACTER_LIMIT] for context in self.seed_contexts
        )
        return f"{self.question}\n\nSeed speech context:\n{contexts}"
