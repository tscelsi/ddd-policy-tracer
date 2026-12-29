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
import asyncio
import json
import logging
import os
import sys
import threading
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, cast

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from ddd_policy_tracer.completion._evaluation.filter_extraction import (
    FILTER_DIMENSIONS,
    ExtractionEvaluation,
    FilterDimension,
    ReplayedDateExtractor,
    evaluate_extractor,
    evaluation_record,
    format_comparison,
    load_cases,
)
from ddd_policy_tracer.completion.filtering.catalog_names import (
    CatalogBillStrategy,
    CatalogSpeakerStrategy,
)
from ddd_policy_tracer.completion.filtering.clarification import ClarificationStrategy
from ddd_policy_tracer.completion.filtering.composite_extractor import (
    CompositeMetadataFilterExtractor,
    FieldExtractionStrategy,
    FirstAnswerStrategy,
)
from ddd_policy_tracer.completion.filtering.followups import FollowUpExtractor
from ddd_policy_tracer.completion.filtering.gliner_names import (
    Gliner2BillStrategy,
    Gliner2NameModel,
    Gliner2SpeakerStrategy,
)
from ddd_policy_tracer.completion.filtering.lanes import EvidenceLaneStrategy
from ddd_policy_tracer.completion.filtering.metadata_filter_extractor import (
    AbstractMetadataFilterExtractor,
)
from ddd_policy_tracer.completion.filtering.metadata_filters import MetadataFilterContext
from ddd_policy_tracer.completion.filtering.rule_based_dates import RuleBasedDateStrategy
from ddd_policy_tracer.completion.filtering.rule_based_roles import (
    DocumentReferenceStrategy,
    PageRoleStrategy,
    UnsupportedFilterStrategy,
)
from ddd_policy_tracer.completion.filtering.small_model_dates import OllamaDateStrategy
from ddd_policy_tracer.completion.page_context import PageContextPrompt
from ddd_policy_tracer.ingestion.hansard.bill_repository import SQLiteBillRepository
from ddd_policy_tracer.ingestion.hansard.models import Bill, Talker
from ddd_policy_tracer.ingestion.hansard.talker_repository import SQLiteTalkerRepository

DEFAULT_FIXTURE_PATH = REPOSITORY_ROOT / "scripts" / "metadata_filter_cases.json"
logger = logging.getLogger("evaluate_metadata_filters")
DEFAULT_REPORT_DIR = REPOSITORY_ROOT / "logs" / "metadata_filter_eval"
CORPUS_START = date(2024, 2, 6)
"""First sitting day in the evaluation corpus (data/new4.db)."""


def _rule_dates() -> RuleBasedDateStrategy:
    """Build the rule-based date strategy with the evaluation corpus's coverage."""
    return RuleBasedDateStrategy(corpus_start=CORPUS_START)


def _llm() -> AbstractMetadataFilterExtractor:
    """Build the production language-model extractor from the app's environment."""
    from ddd_policy_tracer.app import (
        create_llm_metadata_filter_extractor,
        load_app_environment,
    )

    load_app_environment()
    return create_llm_metadata_filter_extractor()


_CATALOG: dict[str, Any] = {}


def _catalog() -> tuple[list[Talker], list[Bill]]:
    """Load the talker and bill catalogs from --database or --catalog, once."""
    if "talkers" not in _CATALOG:
        logger.info("Loading talker and bill catalogs from %s", _CATALOG.get("source"))
        source = _CATALOG.get("source")
        if source is None:
            raise SystemExit("catalog strategies need --database or --catalog")
        if source.suffix == ".json":
            raw = json.loads(source.read_text(encoding="utf-8"))
            _CATALOG["talkers"] = [Talker.model_validate(row) for row in raw["talkers"]]
            _CATALOG["bills"] = [Bill.model_validate(row) for row in raw["bills"]]
        else:
            _CATALOG["talkers"] = asyncio.run(SQLiteTalkerRepository(source).list_talkers())
            _CATALOG["bills"] = asyncio.run(SQLiteBillRepository(source).list_bills())
    return _CATALOG["talkers"], _CATALOG["bills"]


def _catalog_names() -> list[FieldExtractionStrategy]:
    """Build the gazetteer strategies for speakers and bills."""
    talkers, bills = _catalog()
    return [CatalogSpeakerStrategy(talkers), CatalogBillStrategy(bills)]


def _gliner_names() -> list[FieldExtractionStrategy]:
    """Build GLiNER2 strategies for speakers and bills that share one model."""
    talkers, bills = _catalog()
    model_name = os.environ.get("GLINER2_MODEL", "fastino/gliner2-base-v1")
    logger.info("Loading GLiNER2 model %s (downloads on first use)", model_name)
    model = Gliner2NameModel.load(model_name)
    return [
        Gliner2SpeakerStrategy(model, CatalogSpeakerStrategy(talkers)),
        Gliner2BillStrategy(model, CatalogBillStrategy(bills)),
    ]


def _no_llm(fallback: AbstractMetadataFilterExtractor | None = None) -> FollowUpExtractor:
    """Build the full rule pipeline, with an optional fallback for what it defers."""
    talkers, bills = _catalog()
    return FollowUpExtractor(
        CompositeMetadataFilterExtractor(_no_llm_strategies(), fallback=fallback),
        CatalogSpeakerStrategy(talkers),
        CatalogBillStrategy(bills),
        dates=_rule_dates(),
        fallback=fallback,
    )


def _no_llm_strategies() -> list[FieldExtractionStrategy]:
    """Build every strategy that replaces part of the LLM, without a model."""
    talkers, bill_catalog = _catalog()
    speakers = CatalogSpeakerStrategy(talkers)
    bills = CatalogBillStrategy(bill_catalog)
    return [
        EvidenceLaneStrategy(speakers, _rule_dates()),
        bills,
        ClarificationStrategy(speakers, bills),
        UnsupportedFilterStrategy(),
        DocumentReferenceStrategy(),
        PageRoleStrategy(),
    ]


def _small_dates() -> OllamaDateStrategy:
    """Build the dates-only small model; OLLAMA_DATES_MODEL picks it (default qwen2.5:3b)."""
    return OllamaDateStrategy(
        os.environ.get("OLLAMA_DATES_MODEL", "qwen2.5:3b"),
        host=os.environ.get("OLLAMA_HOST"),
    )


STRATEGIES: dict[str, Callable[[], AbstractMetadataFilterExtractor]] = {
    # Nothing extracted: the floor every strategy should beat.
    "empty": lambda: CompositeMetadataFilterExtractor([]),
    # The configured Ollama or OpenAI extractor used in production.
    "llm": _llm,
    # Deterministic strategies only; dimensions without one stay empty.
    "rules": lambda: CompositeMetadataFilterExtractor([_rule_dates()]),
    # Rule-based dates, with the language model for everything else and deferred dates.
    "llm+rule-dates": lambda: CompositeMetadataFilterExtractor(
        [_rule_dates()],
        fallback=_llm(),
    ),
    # Speakers and bills from catalog matching, dates from rules; nothing else.
    "catalog": lambda: CompositeMetadataFilterExtractor([*_catalog_names(), _rule_dates()]),
    # Speakers and bills from GLiNER2 spans mapped onto the catalogs, dates from rules.
    "gliner": lambda: CompositeMetadataFilterExtractor([*_gliner_names(), _rule_dates()]),
    # Catalog matching first, GLiNER2 for the questions it defers on.
    "catalog+gliner": lambda: CompositeMetadataFilterExtractor(
        [
            FirstAnswerStrategy([cat, gli])
            for cat, gli in zip(_catalog_names(), _gliner_names(), strict=True)
        ]
        + [_rule_dates()],
    ),
    # Catalog speakers and bills plus rule dates, with the LLM for everything else.
    "llm+catalog": lambda: CompositeMetadataFilterExtractor(
        [*_catalog_names(), _rule_dates()],
        fallback=_llm(),
    ),
    # Every rule strategy (names, dates, lanes, roles, clarifications, follow-ups); no LLM.
    "no-llm": lambda: _no_llm(),
    # The same strategies with the LLM for whatever they leave or defer.
    "llm+no-llm": lambda: _no_llm(_llm()),
    # A small local model for dates only, through Ollama.
    "small-dates": lambda: CompositeMetadataFilterExtractor([_small_dates()]),
    # Rule-based dates, handing only the questions they defer on to the small model.
    "rules+small-dates": lambda: CompositeMetadataFilterExtractor(
        [FirstAnswerStrategy([_rule_dates(), _small_dates()])],
    ),
}


class _CountingStrategy:
    """Count how often a field strategy defers, to show how often a fallback is needed."""

    def __init__(self, strategy: FieldExtractionStrategy) -> None:
        """Wrap a field strategy."""
        self._strategy = strategy
        self.name = strategy.name
        self.fields = strategy.fields
        self.calls = 0
        self.deferrals = 0
        self._lock = threading.Lock()

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> Mapping[str, Any] | None:
        """Delegate and count deferrals."""
        with self._lock:
            self.calls += 1
        result = self._strategy.extract(
            question,
            reference_date=reference_date,
            context=context,
            page_context=page_context,
        )
        if result is None:
            with self._lock:
                self.deferrals += 1
        return result


def main() -> int:
    """Run the chosen strategies, print a comparison, and save a JSON report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--strategy",
        action="append",
        help=(
            f"Strategy to evaluate; repeat to compare. One of {', '.join(sorted(STRATEGIES))}"
            " (and replay, rules+replay with --replay). Defaults to empty and rules."
        ),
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
        "--workers",
        type=int,
        default=1,
        help=(
            "Cases to run at once. Above 1 helps model-backed strategies when the server"
            " answers in parallel (for Ollama, start it with OLLAMA_NUM_PARALLEL=4)."
        ),
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Progress logging on stderr: INFO logs each case, WARNING only errors.",
    )
    parser.add_argument(
        "--database",
        type=Path,
        help="SQLite database holding the talker and bill catalogs (e.g. data/new4.db).",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        help="JSON export of the catalogs: {'talkers': [...], 'bills': [...]}.",
    )
    parser.add_argument(
        "--replay",
        type=Path,
        help=(
            "A saved report: adds 'replay' (its first strategy's dates, replayed) and "
            "'rules+replay' (rule-based dates falling back to the replay) without model calls."
        ),
    )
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

    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )
    for noisy in ("httpx", "httpcore", "urllib3", "huggingface_hub", "filelock"):
        logging.getLogger(noisy).setLevel(max(logging.WARNING, logging.getLogger().level))
    _CATALOG["source"] = args.database or args.catalog
    strategies = dict(STRATEGIES)
    counters: dict[str, _CountingStrategy] = {}
    if args.replay is not None:
        record = json.loads(args.replay.read_text(encoding="utf-8"))["strategies"][0]
        all_cases = load_cases(json.loads(args.fixture.read_text(encoding="utf-8")))
        replay = ReplayedDateExtractor(record, all_cases)
        counters["rules+replay"] = _CountingStrategy(_rule_dates())
        strategies["no-llm+replay"] = lambda: _no_llm(replay)
        strategies["catalog+replay"] = lambda: CompositeMetadataFilterExtractor(
            [*_catalog_names(), _rule_dates()],
            fallback=replay,
        )
        strategies["replay"] = lambda: CompositeMetadataFilterExtractor([], fallback=replay)
        strategies["rules+replay"] = lambda: CompositeMetadataFilterExtractor(
            [counters["rules+replay"]],
            fallback=replay,
        )
    counters["rules"] = _CountingStrategy(_rule_dates())
    strategies["rules"] = lambda: CompositeMetadataFilterExtractor([counters["rules"]])

    dimensions = cast(
        "tuple[FilterDimension, ...]",
        tuple(args.dimension or FILTER_DIMENSIONS),
    )
    evaluations: list[ExtractionEvaluation] = []
    for name in args.strategy or ["empty", "rules"]:
        if name not in strategies:
            parser.error(f"unknown strategy {name!r}; --replay adds replay strategies")
        logger.info("Evaluating %s on %d cases...", name, len(cases))
        evaluations.append(
            evaluate_extractor(
                name,
                strategies[name](),
                cases,
                dimensions=dimensions,
                workers=args.workers,
            ),
        )

    print(format_comparison(evaluations))
    for name, counter in counters.items():
        if counter.calls:
            print(
                f"{name}: rule-based dates deferred on {counter.deferrals} of"
                f" {counter.calls} questions",
            )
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
