"""Tests for composing metadata-filter extraction from per-field strategies."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import Any

import pytest

from ddd_policy_tracer.completion.filtering.composite_extractor import (
    CompositeMetadataFilterExtractor,
    FirstAnswerStrategy,
)
from ddd_policy_tracer.completion.filtering.metadata_filters import (
    MetadataFilterContext,
    MetadataFilterExtraction,
)
from ddd_policy_tracer.completion.page_context import PageContextPrompt

REFERENCE = date(2026, 11, 26)


class _Strategy:
    def __init__(self, fields: set[str], result: Mapping[str, Any] | None) -> None:
        self.name = "fake"
        self.fields = frozenset(fields)
        self._result = result

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> Mapping[str, Any] | None:
        return self._result


class _Fallback:
    def __init__(self, extraction: MetadataFilterExtraction) -> None:
        self.extraction = extraction
        self.calls = 0

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> MetadataFilterExtraction:
        self.calls += 1
        return self.extraction


_FALLBACK = MetadataFilterExtraction(
    date_from=date(2024, 1, 1),
    speaker_names=("Helen Haines",),
)


def test_strategy_fields_override_the_fallback_and_the_rest_come_from_it() -> None:
    """Take owned fields from the strategy and every other field from the fallback."""
    fallback = _Fallback(_FALLBACK)
    extractor = CompositeMetadataFilterExtractor(
        [_Strategy({"date_from", "date_to"}, {"date_from": None, "date_to": None})],
        fallback=fallback,
    )

    extraction = extractor.extract("question", reference_date=REFERENCE)

    assert extraction.date_from is None
    assert extraction.speaker_names == ("Helen Haines",)
    assert fallback.calls == 1


def test_a_deferring_strategy_takes_the_fallback_value() -> None:
    """Use the fallback for a field whose strategy declined to answer."""
    extractor = CompositeMetadataFilterExtractor(
        [_Strategy({"date_from", "date_to"}, None)],
        fallback=_Fallback(_FALLBACK),
    )

    assert extractor.extract("q", reference_date=REFERENCE).date_from == date(2024, 1, 1)


def test_the_fallback_is_not_called_when_strategies_cover_every_field() -> None:
    """Avoid a language-model call when deterministic strategies answer everything."""
    fallback = _Fallback(_FALLBACK)
    fields = set(MetadataFilterExtraction.model_fields)
    answer = MetadataFilterExtraction().model_dump()
    extractor = CompositeMetadataFilterExtractor([_Strategy(fields, answer)], fallback=fallback)

    extractor.extract("q", reference_date=REFERENCE)

    assert fallback.calls == 0


def test_a_field_left_out_of_an_answer_goes_to_the_fallback() -> None:
    """A strategy can answer some of its fields and defer the rest by leaving them out."""
    fallback = _Fallback(_FALLBACK)
    strategy = _Strategy({"speaker_names", "bill_names"}, {"speaker_names": ("Helen Haines",)})
    extractor = CompositeMetadataFilterExtractor([strategy], fallback=fallback)

    extraction = extractor.extract("q", reference_date=REFERENCE)

    assert extraction.speaker_names == ("Helen Haines",)
    assert extraction.bill_names == _FALLBACK.bill_names
    assert fallback.calls == 1


def test_without_a_fallback_uncovered_fields_stay_empty() -> None:
    """Leave dimensions no strategy owns at the contract's empty defaults."""
    extractor = CompositeMetadataFilterExtractor([_Strategy({"date_from", "date_to"}, None)])

    assert extractor.extract("q", reference_date=REFERENCE) == MetadataFilterExtraction()


def test_two_strategies_cannot_own_the_same_field() -> None:
    """Reject compositions where it is unclear which strategy answers a field."""
    with pytest.raises(ValueError, match="already owned"):
        CompositeMetadataFilterExtractor(
            [_Strategy({"date_from"}, {}), _Strategy({"date_from"}, {})],
        )


def test_a_chain_keeps_the_first_answer_and_skips_later_strategies() -> None:
    """Ask the costlier strategy only when the cheaper one defers."""
    later = _Strategy({"date_from", "date_to"}, {"date_from": date(2020, 1, 1), "date_to": None})
    chain = FirstAnswerStrategy([_Strategy({"date_from", "date_to"}, None), later])

    result = chain.extract("q", reference_date=REFERENCE)

    assert result == {"date_from": date(2020, 1, 1), "date_to": None}


def test_a_chain_defers_when_every_strategy_defers() -> None:
    """Leave the field to the composite's fallback when no strategy answers."""
    chain = FirstAnswerStrategy([_Strategy({"date_from", "date_to"}, None)])

    assert chain.extract("q", reference_date=REFERENCE) is None
