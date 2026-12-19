r"""Compare metadata-filter extraction strategies on the reviewed question cases.

Examples:
    uv run python scripts/evaluate_metadata_filters.py --strategy rules
    uv run python scripts/evaluate_metadata_filters.py --strategy llm --strategy llm+rule-dates
    uv run python scripts/evaluate_metadata_filters.py --strategy rules --dimension dates \\
        --show-failures
"""

# ruff: noqa: E402, T201

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from ddd_policy_tracer.completion._evaluation.filter_extraction import (
    FILTER_DIMENSIONS,
    ExtractionEvaluation,
    FilterDimension,
    evaluate_extractor,
    evaluation_record,
    format_comparison,
    load_cases,
)
from ddd_policy_tracer.completion.filtering.composite_extractor import (
    CompositeMetadataFilterExtractor,
)
from ddd_policy_tracer.completion.filtering.metadata_filter_extractor import (
    AbstractMetadataFilterExtractor,
)
from ddd_policy_tracer.completion.filtering.rule_based_dates import RuleBasedDateStrategy

DEFAULT_FIXTURE_PATH = REPOSITORY_ROOT / "scripts" / "metadata_filter_cases.json"
DEFAULT_REPORT_DIR = REPOSITORY_ROOT / "logs" / "metadata_filter_eval"


def _llm() -> AbstractMetadataFilterExtractor:
    """Build the production language-model extractor from the app's environment."""
    from ddd_policy_tracer.app import (
        create_metadata_filter_extractor,
        load_app_environment,
    )

    load_app_environment()
    return create_metadata_filter_extractor()


STRATEGIES: dict[str, Callable[[], AbstractMetadataFilterExtractor]] = {
    # Nothing extracted: the floor every strategy should beat.
    "empty": lambda: CompositeMetadataFilterExtractor([]),
    # The configured Ollama or OpenAI extractor used in production.
    "llm": _llm,
    # Deterministic strategies only; dimensions without one stay empty.
    "rules": lambda: CompositeMetadataFilterExtractor([RuleBasedDateStrategy()]),
    # Rule-based dates, with the language model for everything else and deferred dates.
    "llm+rule-dates": lambda: CompositeMetadataFilterExtractor(
        [RuleBasedDateStrategy()],
        fallback=_llm(),
    ),
}


def main() -> int:
    """Run the chosen strategies, print a comparison, and save a JSON report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--strategy",
        action="append",
        choices=sorted(STRATEGIES),
        help="Strategy to evaluate; repeat to compare. Defaults to empty and rules.",
    )
    parser.add_argument(
        "--dimension",
        action="append",
        choices=FILTER_DIMENSIONS,
        help="Score only these dimensions in the pass rate and failures; repeat for several.",
    )
    parser.add_argument("--family", action="append", help="Only cases in these families.")
    parser.add_argument("--case", action="append", help="Only these case IDs.")
    parser.add_argument(
        "--approved-only",
        action="store_true",
        help="Skip cases still awaiting review.",
    )
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE_PATH)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument(
        "--show-failures",
        action="store_true",
        help="List each failing case with its expected and produced values.",
    )
    args = parser.parse_args()

    with args.fixture.open(encoding="utf-8") as fixture_file:
        cases = load_cases(json.load(fixture_file))
    if args.approved_only:
        cases = tuple(case for case in cases if case.review_status == "approved")
    if args.family:
        cases = tuple(case for case in cases if case.family in args.family)
    if args.case:
        cases = tuple(case for case in cases if case.case_id in args.case)
    if not cases:
        print("No cases match the given filters.")
        return 1

    dimensions = cast(
        "tuple[FilterDimension, ...]",
        tuple(args.dimension or FILTER_DIMENSIONS),
    )
    evaluations: list[ExtractionEvaluation] = []
    for name in args.strategy or ["empty", "rules"]:
        print(f"Evaluating {name} on {len(cases)} cases...", file=sys.stderr)
        evaluations.append(
            evaluate_extractor(name, STRATEGIES[name](), cases, dimensions=dimensions),
        )

    print(format_comparison(evaluations))
    if args.show_failures:
        for evaluation in evaluations:
            print(f"\n== {evaluation.strategy}: {len(evaluation.failures)} failing cases ==")
            for result in evaluation.failures:
                print(f"- {result.case_id} [{result.family}] {result.question}")
                if result.error is not None:
                    print(f"    error: {result.error}")
                for dimension in dimensions:
                    score = result.scores[dimension]
                    if not score.exact:
                        print(
                            f"    {dimension}: expected {list(score.expected)}"
                            f" got {list(score.predicted)}",
                        )

    args.report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    report_path = args.report_dir / f"{stamp}.json"
    report_path.write_text(
        json.dumps(
            {
                "generated_at": stamp,
                "fixture": str(args.fixture),
                "case_count": len(cases),
                "dimensions": list(dimensions),
                "strategies": [evaluation_record(evaluation) for evaluation in evaluations],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nReport saved to {report_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
