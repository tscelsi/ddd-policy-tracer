"""Compose metadata-filter extraction from one strategy per filter dimension."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any, Protocol

from pydantic import ValidationError

from ddd_policy_tracer.completion.filtering.metadata_filter_extractor import (
    AbstractMetadataFilterExtractor,
)
from ddd_policy_tracer.completion.filtering.metadata_filters import (
    MetadataFilterContext,
    MetadataFilterExtraction,
    MetadataFilterExtractionError,
)
from ddd_policy_tracer.completion.page_context import PageContextPrompt

EXTRACTION_FIELDS = frozenset(MetadataFilterExtraction.model_fields)


class FieldExtractionStrategy(Protocol):
    """Port for one strategy that extracts a subset of the metadata-filter fields."""

    name: str
    fields: frozenset[str]

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> Mapping[str, Any] | None:
        """Return values for the fields this strategy owns, or None to defer to the fallback."""
        ...


class CompositeMetadataFilterExtractor(AbstractMetadataFilterExtractor):
    """Assemble one extraction from per-field strategies and an optional fallback extractor.

    Each field is owned by at most one strategy. A field no strategy owns, or one
    whose strategy defers, takes the fallback's value; without a fallback it keeps
    the contract's empty default. The fallback runs at most once per question and
    only when some field needs it.
    """

    def __init__(
        self,
        strategies: Sequence[FieldExtractionStrategy],
        *,
        fallback: AbstractMetadataFilterExtractor | None = None,
    ) -> None:
        """Reject strategies that claim unknown fields or a field another strategy owns."""
        owned: set[str] = set()
        for strategy in strategies:
            unknown = strategy.fields - EXTRACTION_FIELDS
            if unknown:
                raise ValueError(f"{strategy.name} claims unknown fields: {sorted(unknown)}")
            overlap = strategy.fields & owned
            if overlap:
                raise ValueError(f"{strategy.name} claims fields already owned: {sorted(overlap)}")
            owned |= strategy.fields
        self._strategies = tuple(strategies)
        self._fallback = fallback
        self._owned_fields = frozenset(owned)

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> MetadataFilterExtraction:
        """Return the merged extraction, consulting the fallback only for fields it must fill."""
        values: dict[str, Any] = {}
        needs_fallback = set(EXTRACTION_FIELDS - self._owned_fields)
        for strategy in self._strategies:
            result = strategy.extract(
                question,
                reference_date=reference_date,
                context=context,
                page_context=page_context,
            )
            if result is None:
                needs_fallback |= strategy.fields
                continue
            stray = set(result) - strategy.fields
            if stray:
                raise MetadataFilterExtractionError(
                    f"{strategy.name} returned fields it does not own: {sorted(stray)}",
                )
            values.update(result)
        if self._fallback is not None and needs_fallback:
            fallback = self._fallback.extract(
                question,
                reference_date=reference_date,
                context=context,
                page_context=page_context,
            )
            for field_name in needs_fallback:
                values[field_name] = getattr(fallback, field_name)
        try:
            return MetadataFilterExtraction.model_validate(values)
        except ValidationError as exc:
            raise MetadataFilterExtractionError(
                "Field strategies produced an invalid combined extraction.",
            ) from exc
