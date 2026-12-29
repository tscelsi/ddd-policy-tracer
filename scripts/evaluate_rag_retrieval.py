"""Evaluate approved RAG query-to-evidence cases with the configured completion service."""

# ruff: noqa: E402, T201

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from ddd_policy_tracer.app import (
    create_answer_generator,
    create_metadata_filter_extractor,
    load_app_environment,
    load_corpus_start,
    load_name_catalogs,
)
from ddd_policy_tracer.completion._evaluation.main import (
    EvaluationReport,
    append_evaluation_log,
    evaluate_cases,
)
from ddd_policy_tracer.completion.filtering.resolvers import (
    BillNameResolver,
    TalkerNameResolver,
)
from ddd_policy_tracer.completion.filtering.resolvers.resolver_manager import ResolverManager
from ddd_policy_tracer.completion.retrieval.sqlite_retrieval import SQLiteHybridRetriever
from ddd_policy_tracer.completion.service_layer import RagCompletionService
from ddd_policy_tracer.completion.synthesis.answer_synthesizer import AnswerSynthesizer
from ddd_policy_tracer.enrichment.embedding import EmbeddingService
from ddd_policy_tracer.ingestion.hansard.bill_repository import SQLiteBillRepository
from ddd_policy_tracer.ingestion.hansard.talker_repository import SQLiteTalkerRepository

DEFAULT_FIXTURE_PATH = REPOSITORY_ROOT / "scripts" / "rag_retrieval_cases.json"
DEFAULT_DATABASE_PATH = REPOSITORY_ROOT / "data" / "new4.db"
DEFAULT_LOG_PATH = REPOSITORY_ROOT / "logs" / "rag_retrieval_eval.log"


async def _run(
    *,
    database_path: Path,
    fixture_path: Path,
    log_path: Path,
    include_drafts: bool,
) -> int:
    """Run all approved cases, persist results, and return a failure exit status."""
    with fixture_path.open(encoding="utf-8") as fixture_file:
        cases: list[dict[str, Any]] = json.load(fixture_file)["cases"]

    talker_repository = SQLiteTalkerRepository(database_path)
    bill_repository = SQLiteBillRepository(database_path)
    talkers, bills = await load_name_catalogs(talker_repository, bill_repository)
    corpus_start = load_corpus_start(database_path)
    with SQLiteHybridRetriever(database_path) as retriever:
        completion_service = RagCompletionService(
            retriever=retriever,
            embedding_service=EmbeddingService.get_instance(),
            synthesizer=AnswerSynthesizer(create_answer_generator()),
            metadata_filter_extractor=create_metadata_filter_extractor(
                talkers,
                bills,
                corpus_start=corpus_start,
            ),
            resolver_manager=ResolverManager(
                resolvers=[
                    TalkerNameResolver(talker_repository),
                    BillNameResolver(bill_repository),
                ],
            ),
        )
        report: EvaluationReport = await evaluate_cases(
            cases,
            completion_service=completion_service,
            chunk_index=retriever,
            include_drafts=include_drafts,
        )

    append_evaluation_log(report, log_path)
    print(f"Core cases: {report.core_passed}/{report.core_total} passed.")
    print(f"Capability gap cases: {report.gap_passed}/{report.gap_total} passed.")
    print(
        f"Unanswerable cases (reported separately): {len(report.unanswerable_case_ids)}",
    )
    footprint = report.footprint
    if footprint.runs:
        print(
            f"Footprint ({', '.join(footprint.method_versions)}): "
            f"{footprint.total_energy_wh.central:.2f} Wh "
            f"(range {footprint.total_energy_wh.low:.2f}-{footprint.total_energy_wh.high:.2f}) "
            f"and {footprint.total_water_ml.central:.1f} mL water over {footprint.runs} cases; "
            f"median {footprint.median_energy_wh:.3f} Wh and "
            f"{footprint.median_water_ml:.2f} mL per case.",
        )
        for stage, energy in footprint.energy_wh_by_stage.items():
            print(
                f"  {stage}: {energy:.2f} Wh, {footprint.water_ml_by_stage[stage]:.1f} mL",
            )
    for section, section_cases in (("CORE", report.core_cases), ("GAP", report.gap_cases)):
        for case in section_cases:
            status = "PASS" if case.passed else "FAIL"
            message = (
                f"[{section}] {case.case_id} ({case.family}, {case.review_status}): {status}; "
                f"target ranks={case.target_ranks}"
            )
            if case.lane_target_ranks:
                message += f"; lane ranks={case.lane_target_ranks}"
            if case.plan_mismatches:
                message += f"; plan mismatches={list(case.plan_mismatches)}"
            if case.stale_chunk_ids:
                message += f"; stale IDs={list(case.stale_chunk_ids)}"
            if case.error is not None:
                message += f"; retrieval error={case.error}"
            print(message)
    print(f"Detailed per-case results appended to {log_path}")
    print("Review them in a browser with: uv run python scripts/render_rag_eval_report.py")
    return int(report.core_failed > 0)


def main() -> int:
    """Parse evaluation paths, warn about LLM usage, and run the evaluation."""
    load_app_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database",
        type=Path,
        default=Path(os.environ.get("RAG_DATABASE_PATH", DEFAULT_DATABASE_PATH)),
        help="SQLite chunk database (defaults to RAG_DATABASE_PATH or data/new4.db)",
    )
    parser.add_argument(
        "--fixture",
        type=Path,
        default=DEFAULT_FIXTURE_PATH,
        help="Reviewed query/evidence fixture file",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=Path(os.environ.get("RAG_VALIDATION_LOG_PATH", DEFAULT_LOG_PATH)),
        help="Append per-case results to this JSON-lines log file",
    )
    parser.add_argument(
        "--include-drafts",
        action="store_true",
        help="Also evaluate draft cases, to see how they score before review",
    )
    args = parser.parse_args()

    if not args.database.is_file():
        parser.error(f"Evaluation database is not available: {args.database}")
    if not args.fixture.is_file():
        parser.error(f"Evaluation fixture is not available: {args.fixture}")

    print(
        "WARNING: each case calls the configured LLM for metadata filtering; "
        "hosted providers may incur usage fees.",
        file=sys.stderr,
    )
    return asyncio.run(
        _run(
            database_path=args.database,
            fixture_path=args.fixture,
            log_path=args.log_file,
            include_drafts=args.include_drafts,
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
