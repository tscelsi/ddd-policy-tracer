"""Find searched speakers and bills with GLiNER2 spans, mapped onto the Hansard catalogs.

GLiNER2 labels spans with a role described in plain words, so it can tell "the
person whose speeches are asked about" from "a person only mentioned" without
hand-written grammar. Each span is then matched against the catalog, so only
real members and bills come out. One model call per question serves both
fields.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date
from typing import Any, Protocol

from ddd_policy_tracer.completion.filtering.catalog_names import (
    LANE_CUE,
    CatalogBillStrategy,
    CatalogSpeakerStrategy,
)
from ddd_policy_tracer.completion.filtering.metadata_filters import MetadataFilterContext
from ddd_policy_tracer.completion.page_context import PageContextPrompt

SPEAKER_LABEL = "speaker"
MENTIONED_LABEL = "mentioned person"
BILL_LABEL = "bill"
ENTITY_SCHEMA = {
    SPEAKER_LABEL: "a politician whose own speeches or statements the question asks about",
    MENTIONED_LABEL: "a person the question is about, criticises, or only mentions",
    BILL_LABEL: "the name or short name of a parliamentary bill",
}


_CACHE_SIZE = 64


class EntityExtractor(Protocol):
    """Port for a GLiNER2-style model that labels spans with described entity types."""

    def extract_entities(
        self,
        text: str,
        entity_types: dict[str, str],
        threshold: float = 0.5,
    ) -> dict[str, Any]:
        """Return {"entities": {label: [span text, ...]}}."""
        ...


class Gliner2NameModel:
    """Run GLiNER2 once per question and share the spans between field strategies."""

    def __init__(self, extractor: EntityExtractor, *, threshold: float = 0.5) -> None:
        """Accept a loaded GLiNER2 model, or any extractor with the same method."""
        self._extractor = extractor
        self._threshold = threshold
        # Keyed by question so both field strategies share one call, even with cases
        # running on several threads.
        self._recent: dict[str, dict[str, list[str]]] = {}

    @classmethod
    def load(cls, model_name: str, *, threshold: float = 0.5) -> Gliner2NameModel:
        """Load a GLiNER2 checkpoint, such as fastino/gliner2-base-v1."""
        from gliner2 import GLiNER2

        return cls(GLiNER2.from_pretrained(model_name), threshold=threshold)

    def spans(self, question: str) -> dict[str, list[str]]:
        """Return the labelled spans for a question, reusing the last call's result."""
        cached = self._recent.get(question)
        if cached is not None:
            return cached
        result = self._extractor.extract_entities(
            question,
            ENTITY_SCHEMA,
            threshold=self._threshold,
        )
        entities = result.get("entities", result)
        spans = {label: [str(span) for span in entities.get(label, [])] for label in ENTITY_SCHEMA}
        if len(self._recent) >= _CACHE_SIZE:
            self._recent.pop(next(iter(self._recent)), None)
        self._recent[question] = spans
        return spans


class Gliner2SpeakerStrategy:
    """Return GLiNER2's speaker spans that name a catalog member."""

    name = "gliner2_speakers"
    fields = frozenset({"speaker_names"})

    def __init__(self, model: Gliner2NameModel, catalog: CatalogSpeakerStrategy) -> None:
        """Share a GLiNER2 model and match its spans against the talker catalog."""
        self._model = model
        self._catalog = catalog

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> Mapping[str, Any] | None:
        """Return searched speakers, or None for follow-ups and comparisons."""
        if context is not None:
            return None
        spans = self._model.spans(question)
        mentioned = {_fold(span) for span in spans[MENTIONED_LABEL]}
        speakers = []
        for span in spans[SPEAKER_LABEL]:
            if _fold(span) in mentioned:
                continue
            canonical = self._catalog.canonical_name(span)
            if canonical is not None:
                speakers.append(canonical)
        speakers = list(dict.fromkeys(speakers))
        if len(speakers) > 1 and LANE_CUE.search(question):
            return None
        return {"speaker_names": tuple(speakers)}


class Gliner2BillStrategy:
    """Return GLiNER2's bill spans that name a catalog bill."""

    name = "gliner2_bills"
    fields = frozenset({"bill_names"})

    def __init__(self, model: Gliner2NameModel, catalog: CatalogBillStrategy) -> None:
        """Share a GLiNER2 model and match its spans against the bill catalog."""
        self._model = model
        self._catalog = catalog

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> Mapping[str, Any] | None:
        """Return bill names, or None when a span matches no single catalog bill."""
        if context is not None:
            return None
        names = []
        for span in self._model.spans(question)[BILL_LABEL]:
            if re.fullmatch(r"(?:this|that|the|it)(?:\s+bill)?", span.strip(), re.IGNORECASE):
                continue
            canonical = self._catalog.canonical_name(span)
            if canonical is None:
                return None
            names.append(canonical)
        return {"bill_names": tuple(dict.fromkeys(names))}


def _fold(text: str) -> str:
    """Case-fold a span for comparison."""
    return " ".join(text.casefold().split())
