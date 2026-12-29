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
        """Return values for the fields this strategy owns; None, or a missing field, defers."""
        ...


class CompositeMetadataFilterExtractor(AbstractMetadataFilterExtractor):
    """Assemble one extraction from per-field strategies and an optional fallback extractor.

    Each field is owned by at most one strategy. A field no strategy owns, or one
    whose strategy defers (by returning None, or by leaving that field out of its
    answer), takes the fallback's value; without a fallback it keeps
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
            needs_fallback |= strategy.fields - set(result)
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


class FirstAnswerStrategy:
    """Try field strategies in order and keep the first that answers.

    Lets a cheap strategy hand only the questions it defers on to a costlier one,
    such as rule-based dates falling back to a small local model.
    """

    def __init__(self, strategies: Sequence[FieldExtractionStrategy]) -> None:
        """Require at least one strategy, all owning the same fields."""
        if not strategies:
            raise ValueError("at least one strategy is required")
        fields = strategies[0].fields
        if any(strategy.fields != fields for strategy in strategies):
            raise ValueError("chained strategies must own the same fields")
        self._strategies = tuple(strategies)
        self.fields = fields
        self.name = " > ".join(strategy.name for strategy in strategies)

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> Mapping[str, Any] | None:
        """Return the first answer in order, or None when every strategy defers."""
        for strategy in self._strategies:
            result = strategy.extract(
                question,
                reference_date=reference_date,
                context=context,
                page_context=page_context,
            )
            if result is not None:
                return result
        return None
