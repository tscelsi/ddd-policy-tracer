"""Tests for scoring metadata-filter extraction strategies."""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path

import pytest

from ddd_policy_tracer.completion._evaluation.filter_extraction import (
    ReplayedDateExtractor,
    evaluate_extractor,
    format_comparison,
    load_cases,
    score_extraction,
)
from ddd_policy_tracer.completion.filtering.metadata_filters import (
    EvidenceLaneExtraction,
    MetadataFilterContext,
    MetadataFilterExtraction,
)
from ddd_policy_tracer.completion.page_context import PageContextPrompt

FIXTURE = Path(__file__).resolve().parents[4] / "scripts" / "metadata_filter_cases.json"


def _case(expected: dict[str, object], **extra: object) -> dict[str, object]:
    return {
        "reference_date": "2026-11-26",
        "cases": [
            {"case_id": "c", "family": "f", "question": "q", "expected": expected, **extra},
        ],
    }


def test_shortened_and_honorific_names_match_the_expected_speaker() -> None:
    """Count 'Haines' and 'Senator Helen Haines' as the expected speaker."""
    (case,) = load_cases(_case({"speakers": ["Helen Haines"]}))

    for name in ("Haines", "Senator Helen Haines", "helen haines"):
        score = score_extraction(case, MetadataFilterExtraction(speaker_names=(name,)))["speakers"]
        assert score.exact, name


def test_an_extra_speaker_is_a_false_positive() -> None:
    """Penalise a person who was only mentioned in the question."""
    (case,) = load_cases(_case({"speakers": ["Helen Haines"]}))

    score = score_extraction(
        case,
        MetadataFilterExtraction(speaker_names=("Helen Haines", "Peter Dutton")),
    )["speakers"]

    assert (score.true_positives, score.false_positives, score.false_negatives) == (1, 1, 0)


def test_an_end_date_on_or_after_the_reference_date_counts_as_open() -> None:
    """Treat 'since July' with and without an explicit end of today as the same range."""
    (case,) = load_cases(_case({"date_from": "2025-07-01"}))

    score = score_extraction(
        case,
        MetadataFilterExtraction(date_from=date(2025, 7, 1), date_to=date(2026, 11, 26)),
    )["dates"]

    assert score.exact


def test_lanes_match_on_speakers_and_dates_not_their_names() -> None:
    """Ignore the free-text lane name the extractor chose."""
    (case,) = load_cases(
        _case({"evidence_lanes": [{"speakers": ["Helen Haines"]}, {"speakers": ["Rick Wilson"]}]}),
    )

    score = score_extraction(
        case,
        MetadataFilterExtraction(
            evidence_lanes=(
                EvidenceLaneExtraction(name="Wilson's view", speaker_names=("Wilson",)),
                EvidenceLaneExtraction(name="Haines's view", speaker_names=("Haines",)),
            ),
        ),
    )["evidence_lanes"]

    assert score.exact


def test_a_failing_strategy_misses_every_expected_value_and_is_reported() -> None:
    """Score an extractor error as a failed case rather than stopping the run."""

    class _Failing:
        def extract(
            self,
            question: str,
            *,
            reference_date: date,
            context: MetadataFilterContext | None = None,
            page_context: PageContextPrompt | None = None,
        ) -> MetadataFilterExtraction:
            raise RuntimeError("provider down")

    cases = load_cases(_case({"bills": ["Repeal Net Zero Bill 2025"]}))

    evaluation = evaluate_extractor("failing", _Failing(), cases)

    assert evaluation.errors == 1
    assert evaluation.summary("bills").recall == 0.0
    assert evaluation.pass_rate == 0.0


def test_logs_progress_for_each_case(caplog: pytest.LogCaptureFixture) -> None:
    """Each case logs its position, outcome and time, then the run logs a summary."""

    class _Failing:
        def extract(
            self,
            question: str,
            *,
            reference_date: date,
            context: MetadataFilterContext | None = None,
            page_context: PageContextPrompt | None = None,
        ) -> MetadataFilterExtraction:
            raise RuntimeError("provider down")

    cases = load_cases(_case({"bills": ["Repeal Net Zero Bill 2025"]}))

    with caplog.at_level(logging.INFO):
        evaluate_extractor("failing", _Failing(), cases)

    messages = [record.getMessage() for record in caplog.records]
    assert any("[failing] 1/1" in message and "provider down" in message for message in messages)
    assert any("[failing] done: 1 cases" in message for message in messages)


def test_page_and_followup_context_reach_the_extractor() -> None:
    """Pass a case's page context and follow-up correction to the strategy under test."""
    seen: dict[str, object] = {}

    class _Recording:
        def extract(
            self,
            question: str,
            *,
            reference_date: date,
            context: MetadataFilterContext | None = None,
            page_context: PageContextPrompt | None = None,
        ) -> MetadataFilterExtraction:
            seen.update(context=context, page_context=page_context)
            return MetadataFilterExtraction(page_context_role="scope")

    cases = load_cases(
        _case(
            {"page_context_role": "scope"},
            page_context={"kind": "member", "label": "Helen Haines"},
            followup={"correction": "Only 2025."},
        ),
    )

    evaluation = evaluate_extractor("recording", _Recording(), cases)

    assert evaluation.summary("page_context_role").accuracy == 1.0
    assert seen["page_context"] == PageContextPrompt(kind="member", label="Helen Haines")
    assert isinstance(seen["context"], MetadataFilterContext)


def test_the_committed_case_set_loads() -> None:
    """Keep the reviewed fixture readable by the evaluator."""
    with FIXTURE.open(encoding="utf-8") as fixture_file:
        cases = load_cases(json.load(fixture_file))

    assert len(cases) >= 80


def test_the_summary_reports_edge_cases_and_families_separately() -> None:
    """Show edge_* families in their own table so their scores are not pooled away."""
    payload = {
        "reference_date": "2026-11-26",
        "cases": [
            {"case_id": "core", "family": "date_relative", "question": "q", "expected": {}},
            {"case_id": "edge", "family": "edge_dates", "question": "q", "expected": {}},
        ],
    }

    class _Empty:
        def extract(
            self,
            question: str,
            *,
            reference_date: date,
            context: MetadataFilterContext | None = None,
            page_context: PageContextPrompt | None = None,
        ) -> MetadataFilterExtraction:
            return MetadataFilterExtraction()

    evaluation = evaluate_extractor("empty", _Empty(), load_cases(payload))

    summary = format_comparison([evaluation])

    assert "== Core cases: 1 cases ==" in summary
    assert "== Edge cases (edge_* families): 1 cases ==" in summary
    assert "edge_dates" in summary


def test_replay_reproduces_a_report_without_calling_the_strategy() -> None:
    """Replay exact cases from the expectation and mismatches from what was produced."""
    payload = {
        "reference_date": "2026-11-26",
        "cases": [
            {
                "case_id": "a",
                "family": "f",
                "question": "qa",
                "expected": {"date_from": "2025-01-01"},
            },
            {"case_id": "b", "family": "f", "question": "qb", "expected": {}},
        ],
    }
    cases = load_cases(payload)
    record = {
        "cases": [
            {"case_id": "a", "error": None, "mismatches": {}},
            {
                "case_id": "b",
                "error": None,
                "mismatches": {"dates": {"expected": [], "predicted": ["from 2024-01-01"]}},
            },
        ],
    }

    replay = ReplayedDateExtractor(record, cases)

    assert replay.extract("qa", reference_date=date(2026, 11, 26)).date_from == date(2025, 1, 1)
    assert replay.extract("qb", reference_date=date(2026, 11, 26)).date_from == date(2024, 1, 1)


def test_parallel_workers_keep_case_order_and_scores() -> None:
    """Running cases on several threads gives the same results, in case order."""

    class _Echo:
        def extract(
            self,
            question: str,
            *,
            reference_date: date,
            context: MetadataFilterContext | None = None,
            page_context: PageContextPrompt | None = None,
        ) -> MetadataFilterExtraction:
            return MetadataFilterExtraction()

    cases = load_cases(
        {
            "reference_date": "2026-11-26",
            "cases": [
                {"case_id": f"case-{index}", "family": "f", "question": "q", "expected": {}}
                for index in range(12)
            ],
        },
    )

    serial = evaluate_extractor("echo", _Echo(), cases)
    parallel = evaluate_extractor("echo", _Echo(), cases, workers=4)

    assert [result.case_id for result in parallel.results] == [
        result.case_id for result in serial.results
    ]
    assert parallel.pass_rate == serial.pass_rate
