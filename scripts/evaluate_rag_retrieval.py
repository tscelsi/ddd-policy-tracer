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

from pymongo import AsyncMongoClient

from ddd_policy_tracer.app import (
    create_answer_generator,
    create_metadata_filter_extractor,
    load_app_environment,
)
from ddd_policy_tracer.completion._evaluation.main import (
    EvaluationReport,
    append_evaluation_log,
    evaluate_cases,
)
from ddd_policy_tracer.completion.filtering.resolvers import (
    MongoBillNameResolver,
    MongoTalkerNameResolver,
)
from ddd_policy_tracer.completion.filtering.resolvers.resolver_manager import ResolverManager
from ddd_policy_tracer.completion.retrieval.sqlite_retrieval import SQLiteHybridRetriever
from ddd_policy_tracer.completion.service_layer import RagCompletionService
from ddd_policy_tracer.completion.synthesis.answer_synthesizer import AnswerSynthesizer
from ddd_policy_tracer.enrichment.embedding import EmbeddingService
from ddd_policy_tracer.ingestion.hansard.bill_repository import SQLiteBillRepository
from ddd_policy_tracer.ingestion.hansard.talker_repository import MongoTalkerRepository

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

    mongo_client: AsyncMongoClient[dict[str, Any]] = AsyncMongoClient(
        os.environ.get("MONGODB_URI", "mongodb://localhost:27017"),
    )
    try:
        with SQLiteHybridRetriever(database_path) as retriever:
            completion_service = RagCompletionService(
                retriever=retriever,
                embedding_service=EmbeddingService.get_instance(),
                synthesizer=AnswerSynthesizer(create_answer_generator()),
                metadata_filter_extractor=create_metadata_filter_extractor(),
                resolver_manager=ResolverManager(
                    resolvers=[
                        MongoTalkerNameResolver(
                            MongoTalkerRepository(
                                mongo_client,
                                os.environ.get("HANSARD_MONGO_DATABASE", "tmp"),
                            ),
                        ),
                        MongoBillNameResolver(SQLiteBillRepository(database_path)),
                    ],
                ),
            )
            report: EvaluationReport = await evaluate_cases(
                cases,
                completion_service=completion_service,
                chunk_index=retriever,
                include_drafts=include_drafts,
            )
    finally:
        await mongo_client.close()

    append_evaluation_log(report, log_path)
    print(f"Core cases: {report.core_passed}/{report.core_total} passed.")
    print(f"Capability gap cases: {report.gap_passed}/{report.gap_total} passed.")
    print(
        f"Unanswerable cases (reported separately): {len(report.unanswerable_case_ids)}",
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
