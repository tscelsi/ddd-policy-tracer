"""Tests for deterministic date-range extraction from questions."""

from __future__ import annotations

from datetime import date

import pytest

from ddd_policy_tracer.completion.filtering.metadata_filters import (
    AppliedMetadataFilters,
    MetadataFilterContext,
)
from ddd_policy_tracer.completion.filtering.rule_based_dates import RuleBasedDateStrategy

REFERENCE = date(2026, 11, 26)


def _dates(question: str) -> tuple[date | None, date | None] | None:
    result = RuleBasedDateStrategy().extract(question, reference_date=REFERENCE)
    if result is None:
        return None
    return result["date_from"], result["date_to"]


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What has Tony Pasin said recently?", (date(2026, 8, 28), REFERENCE)),
        ("What was said last month?", (date(2026, 10, 1), date(2026, 10, 31))),
        ("What was said last year?", (date(2025, 1, 1), date(2025, 12, 31))),
        ("What was said in the past year?", (date(2025, 11, 26), REFERENCE)),
        ("Debate over the past six months", (date(2026, 5, 26), REFERENCE)),
        ("What was said last week?", (date(2026, 11, 16), date(2026, 11, 22))),
        ("What was said this year?", (date(2026, 1, 1), REFERENCE)),
    ],
)
def test_relative_phrases_resolve_against_the_reference_date(
    question: str,
    expected: tuple[date, date],
) -> None:
    """Read calendar and rolling periods the way the extraction prompt defines them."""
    assert _dates(question) == expected


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What was said in March 2025?", (date(2025, 3, 1), date(2025, 3, 31))),
        ("What was said on 12 February 2025?", (date(2025, 2, 12), date(2025, 2, 12))),
        ("From 2025-02-01 to 2025-06-30", (date(2025, 2, 1), date(2025, 6, 30))),
        ("From 1/3/2025 to 31/5/2025", (date(2025, 3, 1), date(2025, 5, 31))),
        ("Between March and June", (date(2026, 3, 1), date(2026, 6, 30))),
        ("Since July 2025", (date(2025, 7, 1), None)),
        ("Before 2025", (None, date(2024, 12, 31))),
        ("In late October 2025", (date(2025, 10, 21), date(2025, 10, 31))),
        ("The budget in 2025-26", (date(2025, 7, 1), date(2026, 6, 30))),
    ],
)
def test_explicit_dates_become_inclusive_ranges(
    question: str,
    expected: tuple[date | None, date | None],
) -> None:
    """Turn months, days, ranges, and open-ended cues into inclusive bounds."""
    assert _dates(question) == expected


@pytest.mark.parametrize(
    "question",
    [
        "Why does Helen Haines oppose the Repeal Net Zero Bill 2025?",
        "Statements from Kevin Hogan on net zero by 2050",
        "What was Kate Chaney's most recent speech about?",
        "May the Commonwealth override state planning laws?",
    ],
)
def test_years_and_words_that_are_not_periods_produce_no_range(question: str) -> None:
    """Ignore bill-title years, future targets, ordering words, and the verb 'may'."""
    assert _dates(question) == (None, None)


@pytest.mark.parametrize(
    "question",
    [
        "How has his approach changed between 2024 and 2026?",
        "What did she say on 25 and 27 November 2025?",
        "What did he raise in July and later in October 2025?",
    ],
)
def test_several_separate_periods_defer_to_a_lane_aware_extractor(question: str) -> None:
    """Leave chronology and comparison periods to whoever builds evidence lanes."""
    assert _dates(question) is None


def test_follow_up_corrections_defer_to_the_fallback() -> None:
    """Leave corrections to the fallback, which sees the already applied filters."""
    context = MetadataFilterContext(
        applied_filters=AppliedMetadataFilters(),
        correction="Make that 2025 instead.",
    )

    result = RuleBasedDateStrategy().extract(
        "What has she said lately?",
        reference_date=REFERENCE,
        context=context,
    )

    assert result is None
