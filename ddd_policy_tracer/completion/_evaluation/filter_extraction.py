"""Score metadata-filter extraction strategies against reviewed question cases.

Each case states the filters a question should produce, before any name is
resolved against the talker or bill catalogs. Scoring is per filter dimension,
so a strategy that only handles dates can be compared with the language-model
extractor on dates alone.
"""

from __future__ import annotations

import logging
import re
import statistics
import threading
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from time import perf_counter
from typing import Any, Literal, cast

from ddd_policy_tracer.completion.filtering.metadata_filter_extractor import (
    AbstractMetadataFilterExtractor,
)
from ddd_policy_tracer.completion.filtering.metadata_filters import (
    AppliedFilterValue,
    AppliedMetadataFilters,
    ClarificationExchange,
    MetadataFilterContext,
    MetadataFilterExtraction,
)
from ddd_policy_tracer.completion.page_context import PageContextPrompt

logger = logging.getLogger(__name__)

FilterDimension = Literal[
    "dates",
    "speakers",
    "bills",
    "source_documents",
    "seed_documents",
    "evidence_lanes",
    "unsupported",
    "clarification",
    "page_context_role",
    "passage_role",
]
FILTER_DIMENSIONS: tuple[FilterDimension, ...] = (
    "dates",
    "speakers",
    "bills",
    "source_documents",
    "seed_documents",
    "evidence_lanes",
    "unsupported",
    "clarification",
    "page_context_role",
    "passage_role",
)

EDGE_FAMILY_PREFIX = "edge_"
"""Families with this prefix hold cases that need language understanding or world knowledge."""

_WORD = re.compile(r"[^\W_]+", flags=re.UNICODE)
_NAME_NOISE = {
    "mr",
    "mrs",
    "ms",
    "dr",
    "senator",
    "minister",
    "member",
    "mp",
    "hon",
    "the",
    "s",
}
_TITLE_NOISE = {
    "a",
    "an",
    "and",
    "bill",
    "by",
    "for",
    "in",
    "of",
    "on",
    "s",
    "speech",
    "the",
    "to",
}


@dataclass(frozen=True)
class ExpectedLane:
    """One evidence lane a comparison or chronology question should be split into."""

    speakers: tuple[str, ...] = ()
    date_from: date | None = None
    date_to: date | None = None


@dataclass(frozen=True)
class ExpectedFilters:
    """The filters a question should produce, as names written before catalog resolution."""

    date_from: date | None = None
    date_to: date | None = None
    speakers: tuple[str, ...] = ()
    bills: tuple[str, ...] = ()
    source_documents: tuple[str, ...] = ()
    seed_documents: tuple[str, ...] = ()
    evidence_lanes: tuple[ExpectedLane, ...] = ()
    unsupported: tuple[str, ...] = ()
    clarification: bool = False
    page_context_role: str | None = None
    passage_role: str | None = None


@dataclass(frozen=True)
class FilterExtractionCase:
    """One question, the page or follow-up context it is asked in, and its expected filters."""

    case_id: str
    family: str
    question: str
    reference_date: date
    expected: ExpectedFilters
    page_context: PageContextPrompt | None = None
    followup: MetadataFilterContext | None = None
    review_status: str = "draft"
    note: str | None = None


@dataclass(frozen=True)
class DimensionScore:
    """Matched, missed, and spurious filter values for one dimension of one case."""

    expected: tuple[str, ...]
    predicted: tuple[str, ...]
    true_positives: int
    false_positives: int
    false_negatives: int

    @property
    def exact(self) -> bool:
        """Report whether the strategy produced exactly the expected values."""
        return self.false_positives == 0 and self.false_negatives == 0


@dataclass(frozen=True)
class CaseResult:
    """One case's per-dimension scores, latency, and any extraction error."""

    case_id: str
    family: str
    question: str
    seconds: float
    scores: Mapping[FilterDimension, DimensionScore]
    error: str | None = None

    @property
    def passed(self) -> bool:
        """Report whether every dimension matched exactly."""
        return self.error is None and all(score.exact for score in self.scores.values())


@dataclass(frozen=True)
class DimensionSummary:
    """Aggregate accuracy, precision, and recall of one dimension across cases."""

    dimension: FilterDimension
    cases: int
    exact: int
    true_positives: int
    false_positives: int
    false_negatives: int
    cases_with_values: int

    @property
    def accuracy(self) -> float:
        """Share of cases where the dimension matched exactly, including empty ones."""
        return self.exact / self.cases if self.cases else 0.0

    @property
    def precision(self) -> float | None:
        """Share of produced values that were expected, or None when nothing was produced."""
        produced = self.true_positives + self.false_positives
        return self.true_positives / produced if produced else None

    @property
    def recall(self) -> float | None:
        """Share of expected values that were produced, or None when nothing was expected."""
        wanted = self.true_positives + self.false_negatives
        return self.true_positives / wanted if wanted else None


@dataclass(frozen=True)
class ExtractionEvaluation:
    """All case results for one strategy, with per-dimension and latency summaries."""

    strategy: str
    results: tuple[CaseResult, ...]
    dimensions: tuple[FilterDimension, ...] = FILTER_DIMENSIONS

    def summary(self, dimension: FilterDimension) -> DimensionSummary:
        """Aggregate one dimension over every case."""
        scores = [result.scores[dimension] for result in self.results]
        return DimensionSummary(
            dimension=dimension,
            cases=len(scores),
            exact=sum(score.exact for score in scores),
            true_positives=sum(score.true_positives for score in scores),
            false_positives=sum(score.false_positives for score in scores),
            false_negatives=sum(score.false_negatives for score in scores),
            cases_with_values=sum(bool(score.expected) for score in scores),
        )

    def subset(self, include: Callable[[CaseResult], bool]) -> ExtractionEvaluation:
        """Return the same strategy's evaluation restricted to some of its cases."""
        return ExtractionEvaluation(
            strategy=self.strategy,
            results=tuple(result for result in self.results if include(result)),
            dimensions=self.dimensions,
        )

    @property
    def failures(self) -> tuple[CaseResult, ...]:
        """Return cases where a scored dimension mismatched or the strategy raised."""
        return tuple(
            result
            for result in self.results
            if result.error is not None or any(not result.scores[d].exact for d in self.dimensions)
        )

    @property
    def pass_rate(self) -> float:
        """Share of cases where every scored dimension matched exactly."""
        if not self.results:
            return 0.0
        passed = sum(
            result.error is None and all(result.scores[d].exact for d in self.dimensions)
            for result in self.results
        )
        return passed / len(self.results)

    @property
    def errors(self) -> int:
        """Count cases where the strategy raised instead of returning an extraction."""
        return sum(result.error is not None for result in self.results)

    @property
    def latency_seconds(self) -> tuple[float, float, float]:
        """Return mean, median, and 95th-percentile seconds per question."""
        seconds = sorted(result.seconds for result in self.results)
        if not seconds:
            return 0.0, 0.0, 0.0
        p95 = seconds[min(len(seconds) - 1, round(0.95 * (len(seconds) - 1)))]
        return statistics.fmean(seconds), statistics.median(seconds), p95


def load_cases(payload: Mapping[str, Any]) -> tuple[FilterExtractionCase, ...]:
    """Read the case fixture, applying its default reference date to cases without one."""
    default_reference = payload.get("reference_date")
    cases = []
    for raw in cast("Sequence[Mapping[str, Any]]", payload["cases"]):
        reference_text = raw.get("reference_date", default_reference)
        if reference_text is None:
            raise ValueError(f"case {raw['case_id']} has no reference_date")
        cases.append(
            FilterExtractionCase(
                case_id=raw["case_id"],
                family=raw["family"],
                question=raw["question"],
                reference_date=date.fromisoformat(reference_text),
                expected=_expected(raw.get("expected", {})),
                page_context=_page_context(raw.get("page_context")),
                followup=_followup(raw.get("followup")),
                review_status=raw.get("review_status", "draft"),
                note=raw.get("note"),
            ),
        )
    case_ids = [case.case_id for case in cases]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("case_id values must be unique")
    return tuple(cases)


def evaluate_extractor(
    strategy: str,
    extractor: AbstractMetadataFilterExtractor,
    cases: Iterable[FilterExtractionCase],
    *,
    dimensions: Sequence[FilterDimension] = FILTER_DIMENSIONS,
    clock: Callable[[], float] = perf_counter,
    workers: int = 1,
) -> ExtractionEvaluation:
    """Run one extraction strategy over every case and score each filter dimension.

    With workers above 1, cases run on that many threads, for strategies that wait
    on a model server able to answer requests in parallel. Results keep case order.
    """
    if workers < 1:
        raise ValueError("workers must be at least 1")
    cases = tuple(cases)
    total = len(cases)
    width = len(str(total))
    run_started = clock()
    finished = 0
    lock = threading.Lock()

    def run(case: FilterExtractionCase) -> CaseResult:
        nonlocal finished
        result = _run_case(extractor, case, clock)
        with lock:
            finished += 1
            _log_case_progress(
                strategy, finished, total, width, result, clock() - run_started, dimensions,
            )
        return result

    if workers == 1:
        results = [run(case) for case in cases]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run, cases))
    logger.info(
        "[%s] done: %d cases in %.1fs, %d exact, %d errors",
        strategy,
        total,
        clock() - run_started,
        sum(1 for result in results if result.error is None and _is_exact(result, dimensions)),
        sum(1 for result in results if result.error is not None),
    )
    return ExtractionEvaluation(
        strategy=strategy,
        results=tuple(results),
        dimensions=tuple(dimensions),
    )


def _run_case(
    extractor: AbstractMetadataFilterExtractor,
    case: FilterExtractionCase,
    clock: Callable[[], float],
) -> CaseResult:
    """Extract filters for one case, timing it and recording any error."""
    started = clock()
    error: str | None = None
    extraction: MetadataFilterExtraction | None = None
    try:
        extraction = extractor.extract(
            case.question,
            reference_date=case.reference_date,
            context=case.followup,
            page_context=case.page_context,
        )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    return CaseResult(
        case_id=case.case_id,
        family=case.family,
        question=case.question,
        seconds=clock() - started,
        scores=score_extraction(case, extraction),
        error=error,
    )


def _is_exact(result: CaseResult, dimensions: Sequence[FilterDimension]) -> bool:
    """Report whether every scored dimension of a case came out right."""
    return all(score.exact for dimension, score in result.scores.items() if dimension in dimensions)


def _log_case_progress(
    strategy: str,
    number: int,
    total: int,
    width: int,
    result: CaseResult,
    elapsed: float,
    dimensions: Sequence[FilterDimension],
) -> None:
    """Log one finished case with its outcome, timing and an estimate of time left."""
    remaining = elapsed / number * (total - number)
    progress = f"[{strategy}] {number:>{width}}/{total}"
    timing = f"{result.seconds:.2f}s, ~{remaining:.0f}s left"
    if result.error is not None:
        logger.warning("%s %s ERROR (%s): %s", progress, result.case_id, timing, result.error)
        return
    wrong = sorted(
        dimension
        for dimension, score in result.scores.items()
        if dimension in dimensions and not score.exact
    )
    outcome = "ok" if not wrong else "miss " + ",".join(wrong)
    logger.info("%s %s %s (%s)", progress, result.case_id, outcome, timing)


def score_extraction(
    case: FilterExtractionCase,
    extraction: MetadataFilterExtraction | None,
) -> dict[FilterDimension, DimensionScore]:
    """Compare one extraction with a case's expected filters, dimension by dimension.

    A missing extraction (the strategy failed) produces nothing, so every expected
    value counts as missed.
    """
    expected = case.expected
    got = extraction or MetadataFilterExtraction()
    reference = case.reference_date
    lane_names = (
        tuple(name for lane in expected.evidence_lanes for name in lane.speakers)
        + expected.speakers
    )
    return {
        "dates": _score(
            _date_items(expected.date_from, expected.date_to, reference),
            _date_items(got.date_from, got.date_to, reference),
        ),
        "speakers": _score_names(expected.speakers, got.speaker_names, _name_tokens),
        "bills": _score_names(expected.bills, got.bill_names, _title_tokens),
        "source_documents": _score_names(
            expected.source_documents,
            got.source_document_references,
            _title_tokens,
            loose=True,
        ),
        "seed_documents": _score_names(
            expected.seed_documents,
            got.seed_document_references,
            _title_tokens,
            loose=True,
        ),
        "evidence_lanes": _score(
            [
                _lane_key(lane.speakers, lane.date_from, lane.date_to, reference, lane_names)
                for lane in expected.evidence_lanes
            ],
            [
                _lane_key(lane.speaker_names, lane.date_from, lane.date_to, reference, lane_names)
                for lane in got.evidence_lanes
            ],
        ),
        "unsupported": _score(
            ["unsupported"] if expected.unsupported else [],
            ["unsupported"] if got.unsupported_filters else [],
        ),
        "clarification": _score(
            ["clarify"] if expected.clarification else [],
            ["clarify"] if got.clarification_question else [],
        ),
        "page_context_role": _score(
            [expected.page_context_role] if expected.page_context_role else [],
            [got.page_context_role] if got.page_context_role else [],
        ),
        "passage_role": _score(
            [expected.passage_role] if expected.passage_role else [],
            [got.passage_role] if got.passage_role else [],
        ),
    }


def _score(expected: Sequence[str], predicted: Sequence[str]) -> DimensionScore:
    """Count matches between two multisets of normalized filter values."""
    remaining = list(predicted)
    matched = 0
    for value in expected:
        if value in remaining:
            remaining.remove(value)
            matched += 1
    return DimensionScore(
        expected=tuple(expected),
        predicted=tuple(predicted),
        true_positives=matched,
        false_positives=len(predicted) - matched,
        false_negatives=len(expected) - matched,
    )


def _score_names(
    expected: Sequence[str],
    predicted: Sequence[str],
    tokens: Callable[[str], frozenset[str]],
    *,
    loose: bool = False,
) -> DimensionScore:
    """Match names leniently: "Haines" or "Senator Helen Haines" both match "Helen Haines"."""
    canonical = [_canonical(name, expected, tokens, loose=loose) for name in predicted]
    return _score(list(expected), canonical)


def _canonical(
    name: str,
    expected: Sequence[str],
    tokens: Callable[[str], frozenset[str]],
    *,
    loose: bool,
) -> str:
    """Map a produced name to the one expected name it refers to, or keep it as written."""
    produced = tokens(name)
    if not produced:
        return name
    matches = [
        candidate
        for candidate in expected
        if _names_match(produced, tokens(candidate), loose=loose)
    ]
    return matches[0] if len(matches) == 1 else name


def _names_match(produced: frozenset[str], wanted: frozenset[str], *, loose: bool) -> bool:
    """Accept a shortened or lengthened form of the same name."""
    if not wanted:
        return False
    if produced <= wanted or wanted <= produced:
        return True
    return loose and len(produced & wanted) / len(produced | wanted) >= 0.5


def _name_tokens(name: str) -> frozenset[str]:
    """Reduce a person's name to its informative words, dropping honorifics."""
    return frozenset(_words(name) - _NAME_NOISE)


def _title_tokens(title: str) -> frozenset[str]:
    """Reduce a bill or speech reference to its informative words."""
    return frozenset(_words(title) - _TITLE_NOISE)


def _words(text: str) -> set[str]:
    """Split text into accent-folded, case-folded words."""
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return {word.casefold() for word in _WORD.findall(folded.replace("'", " "))}


def _date_items(date_from: date | None, date_to: date | None, reference: date) -> list[str]:
    """Express a date range as comparable bounds; an end on or after the reference is open."""
    items = []
    if date_from is not None:
        items.append(f"from {date_from.isoformat()}")
    if date_to is not None and date_to < reference:
        items.append(f"to {date_to.isoformat()}")
    return items


def _lane_key(
    speakers: Sequence[str],
    date_from: date | None,
    date_to: date | None,
    reference: date,
    known_names: Sequence[str],
) -> str:
    """Describe a lane by its speakers and dates, ignoring the free-text lane name."""
    names = sorted(_canonical(name, known_names, _name_tokens, loose=False) for name in speakers)
    bounds = _date_items(date_from, date_to, reference)
    return " | ".join([", ".join(names) or "-", " ".join(bounds) or "-"])


def _expected(raw: Mapping[str, Any]) -> ExpectedFilters:
    """Read a case's expected filters, treating omitted dimensions as empty."""
    return ExpectedFilters(
        date_from=_optional_date(raw.get("date_from")),
        date_to=_optional_date(raw.get("date_to")),
        speakers=tuple(raw.get("speakers", ())),
        bills=tuple(raw.get("bills", ())),
        source_documents=tuple(raw.get("source_documents", ())),
        seed_documents=tuple(raw.get("seed_documents", ())),
        evidence_lanes=tuple(
            ExpectedLane(
                speakers=tuple(lane.get("speakers", ())),
                date_from=_optional_date(lane.get("date_from")),
                date_to=_optional_date(lane.get("date_to")),
            )
            for lane in raw.get("evidence_lanes", ())
        ),
        unsupported=tuple(raw.get("unsupported", ())),
        clarification=bool(raw.get("clarification", False)),
        page_context_role=raw.get("page_context_role"),
        passage_role=raw.get("passage_role"),
    )


def _page_context(raw: Mapping[str, Any] | None) -> PageContextPrompt | None:
    """Read the page a question is asked from, as the extractor is told about it."""
    if raw is None:
        return None
    return PageContextPrompt(
        kind=raw["kind"],
        label=raw["label"],
        selected_passage=raw.get("selected_passage"),
        stated_role=raw.get("stated_role"),
    )


def _followup(raw: Mapping[str, Any] | None) -> MetadataFilterContext | None:
    """Read the filters already applied and the user's correction or clarification answers."""
    if raw is None:
        return None
    applied = raw.get("applied_filters")
    return MetadataFilterContext(
        applied_filters=(
            AppliedMetadataFilters(
                date_from=_optional_date(applied.get("date_from")),
                date_to=_optional_date(applied.get("date_to")),
                speakers=tuple(
                    AppliedFilterValue(id=value["id"], name=value["name"])
                    for value in applied.get("speakers", ())
                ),
                bills=tuple(
                    AppliedFilterValue(id=value["id"], name=value["name"])
                    for value in applied.get("bills", ())
                ),
            )
            if applied is not None
            else None
        ),
        correction=raw.get("correction"),
        clarification_history=tuple(
            ClarificationExchange(question=turn["question"], answer=turn["answer"])
            for turn in raw.get("clarification_history", ())
        ),
    )


def _optional_date(value: str | None) -> date | None:
    """Parse an ISO date, keeping a missing bound as None."""
    return date.fromisoformat(value) if value is not None else None


def format_comparison(evaluations: Sequence[ExtractionEvaluation]) -> str:
    """Render strategies side by side: all cases, core and edge cases, and each family."""
    if not evaluations:
        return "No strategies evaluated."
    width = max(18, *(len(evaluation.strategy) for evaluation in evaluations))
    sections = [_dimension_table("All cases", evaluations, width)]
    for title, predicate in (
        ("Core cases", lambda result: not is_edge_family(result.family)),
        ("Edge cases (edge_* families)", lambda result: is_edge_family(result.family)),
    ):
        subsets = [evaluation.subset(predicate) for evaluation in evaluations]
        if subsets[0].results:
            sections.append(_dimension_table(title, subsets, width, skip_empty=True))
    sections.append(_family_table(evaluations, width))
    return "\n\n".join(sections)


def is_edge_family(family: str) -> bool:
    """Report whether a case family holds edge cases that need language understanding."""
    return family.startswith(EDGE_FAMILY_PREFIX)


def _dimension_table(
    title: str,
    evaluations: Sequence[ExtractionEvaluation],
    width: int,
    *,
    skip_empty: bool = False,
) -> str:
    """Render accuracy, precision, and recall per dimension, then pass rate and latency."""
    case_count = len(evaluations[0].results)
    lines = [
        f"== {title}: {case_count} cases ==",
        f"{'dimension':<18} {'n':>3} "
        + " ".join(f"{evaluation.strategy:>{width}}" for evaluation in evaluations),
        f"{'':<18} {'':>3} " + " ".join(f"{'acc   P    R':>{width}}" for _ in evaluations),
    ]
    for dimension in evaluations[0].dimensions:
        summaries = [evaluation.summary(dimension) for evaluation in evaluations]
        if skip_empty and summaries[0].cases_with_values == 0:
            continue
        cells = " ".join(
            f"{_cell(summary.accuracy)} {_cell(summary.precision)} {_cell(summary.recall)}".rjust(
                width,
            )
            for summary in summaries
        )
        lines.append(f"{dimension:<18} {summaries[0].cases_with_values:>3} {cells}")
    lines.append("")
    lines.append(
        f"{'all scored exact':<22} "
        + " ".join(f"{_cell(evaluation.pass_rate):>{width}}" for evaluation in evaluations),
    )
    lines.append(
        f"{'errors':<22} "
        + " ".join(f"{evaluation.errors:>{width}}" for evaluation in evaluations),
    )
    lines.append(
        f"{'latency mean/p95 s':<22} "
        + " ".join(
            f"{evaluation.latency_seconds[0]:.3f}/{evaluation.latency_seconds[2]:.3f}".rjust(width)
            for evaluation in evaluations
        ),
    )
    return "\n".join(lines)


def _in_family(family: str) -> Callable[[CaseResult], bool]:
    """Select the results of one case family."""
    return lambda result: result.family == family


def _family_table(evaluations: Sequence[ExtractionEvaluation], width: int) -> str:
    """Render the all-scored-exact pass rate of each case family, edge families last."""
    families = sorted(
        {result.family for result in evaluations[0].results},
        key=lambda family: (is_edge_family(family), family),
    )
    lines = [
        "== Pass rate by family (all scored dimensions exact) ==",
        f"{'family':<22} {'n':>3} "
        + " ".join(f"{evaluation.strategy:>{width}}" for evaluation in evaluations),
    ]
    for family in families:
        subsets = [evaluation.subset(_in_family(family)) for evaluation in evaluations]
        lines.append(
            f"{family:<22} {len(subsets[0].results):>3} "
            + " ".join(f"{_cell(subset.pass_rate):>{width}}" for subset in subsets),
        )
    return "\n".join(lines)


def evaluation_record(evaluation: ExtractionEvaluation) -> dict[str, Any]:
    """Serialise one strategy's summaries and per-case scores for a JSON report."""
    return {
        "strategy": evaluation.strategy,
        "pass_rate": evaluation.pass_rate,
        "errors": evaluation.errors,
        "latency_seconds": dict(
            zip(("mean", "median", "p95"), evaluation.latency_seconds, strict=True),
        ),
        "pass_rate_by_family": {
            family: evaluation.subset(_in_family(family)).pass_rate
            for family in sorted({result.family for result in evaluation.results})
        },
        "pass_rate_core": evaluation.subset(lambda r: not is_edge_family(r.family)).pass_rate,
        "pass_rate_edge": evaluation.subset(lambda r: is_edge_family(r.family)).pass_rate,
        "dimensions": {
            dimension: {
                "accuracy": summary.accuracy,
                "precision": summary.precision,
                "recall": summary.recall,
                "cases_with_values": summary.cases_with_values,
            }
            for dimension in evaluation.dimensions
            for summary in (evaluation.summary(dimension),)
        },
        "cases": [
            {
                "case_id": result.case_id,
                "family": result.family,
                "question": result.question,
                "seconds": result.seconds,
                "error": result.error,
                "output": {
                    dimension: list(score.predicted) for dimension, score in result.scores.items()
                },
                "mismatches": {
                    dimension: {
                        "expected": list(score.expected),
                        "predicted": list(score.predicted),
                    }
                    for dimension, score in result.scores.items()
                    if dimension in evaluation.dimensions and not score.exact
                },
            }
            for result in evaluation.results
        ],
    }


def _cell(value: float | None) -> str:
    """Show a ratio as a short decimal, or a dash when it is undefined."""
    return " -- " if value is None else f"{value:.2f}"


class ReplayedDateExtractor:
    """Replay the dates a strategy produced in an earlier report, without calling it again.

    Lets a hybrid that falls back to an expensive extractor be scored offline: a case
    the report scored exact replays the expected dates, a mismatch replays what was
    produced, and a case that errored replays the error.
    """

    def __init__(
        self,
        record: Mapping[str, Any],
        cases: Iterable[FilterExtractionCase],
    ) -> None:
        """Index the report's per-case date output by question."""
        expected = {case.case_id: case for case in cases}
        self._by_question: dict[str, tuple[date | None, date | None] | str] = {}
        for case_record in record["cases"]:
            case = expected.get(case_record["case_id"])
            if case is None:
                continue
            if case_record.get("error"):
                self._by_question[case.question] = case_record["error"]
                continue
            output = case_record.get("output", {}).get("dates")
            mismatch = case_record.get("mismatches", {}).get("dates")
            if output is not None:
                items = output
            elif mismatch is None:
                items = _date_items(
                    case.expected.date_from,
                    case.expected.date_to,
                    case.reference_date,
                )
            else:
                items = mismatch["predicted"]
            self._by_question[case.question] = _dates_from_items(items)

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> MetadataFilterExtraction:
        """Return the replayed dates for a question the report covers."""
        replayed = self._by_question.get(question)
        if replayed is None:
            raise KeyError(f"no replayed result for question: {question}")
        if isinstance(replayed, str):
            raise RuntimeError(f"replayed error: {replayed}")
        return MetadataFilterExtraction(date_from=replayed[0], date_to=replayed[1])


def _dates_from_items(items: Sequence[str]) -> tuple[date | None, date | None]:
    """Turn scored date bounds back into a range."""
    date_from = date_to = None
    for item in items:
        bound, value = item.split(" ", 1)
        if bound == "from":
            date_from = date.fromisoformat(value)
        else:
            date_to = date.fromisoformat(value)
    return date_from, date_to
