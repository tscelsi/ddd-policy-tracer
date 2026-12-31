"""Operator command for extracting claims from saved Hansard speeches."""

from __future__ import annotations

import argparse
import asyncio
import os
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO, get_args

from dotenv import load_dotenv

from ddd_policy_tracer.footprint.ledger import collect_model_calls
from ddd_policy_tracer.utils.db_manager import DB_PATH, DbManager
from ddd_policy_tracer.utils.logger import configure_logging

from .claude_extractor import DEFAULT_CLAUDE_MODEL, ClaudeClaimExtractor, ClaudeEffort
from .extractor import AbstractClaimExtractor
from .indexing import SQLiteClaimIndexWriter, index_claims
from .models import ExtractionReport
from .openai_extractor import OpenAIClaimExtractor, ReasoningEffort, ServiceTier
from .repository import SQLiteClaimRepository
from .service_layer import extract_claims
from .speech_source import SpeechSelection, SQLiteSpeechSource


def run_claims_cli(argv: Sequence[str], *, stdout: TextIO) -> int:
    """Extract claims from chosen speeches, or index the ones already extracted."""
    load_dotenv(override=False)
    parser = argparse.ArgumentParser(
        prog="ddd-policy-tracer claims",
        description="Extract quoted policy claims from saved Hansard speeches.",
    )
    commands = parser.add_subparsers(dest="action", required=True)
    extract = commands.add_parser(
        "extract",
        help="Send unread speeches to the model and save the claims it finds",
    )
    scope = extract.add_mutually_exclusive_group(required=True)
    scope.add_argument(
        "--containing",
        action="append",
        default=[],
        metavar="PHRASE",
        help="Read speeches where the speaker says this phrase; repeat for alternatives",
    )
    scope.add_argument(
        "--speech-id",
        action="append",
        default=[],
        help="Read this speech; repeat for several",
    )
    scope.add_argument(
        "--speech-ids-file",
        type=Path,
        help="Read the speeches listed in this file, one ID per line",
    )
    scope.add_argument("--all", action="store_true", help="Read every speech")
    extract.add_argument("--limit", type=_positive, help="Stop after reading this many speeches")
    extract.add_argument(
        "--concurrency",
        type=_positive,
        default=4,
        help="Speeches to read at once (default: 4)",
    )
    extract.add_argument(
        "--provider",
        choices=["openai", "claude"],
        default="openai",
        help="claude runs Claude Code and uses your Claude plan (default: openai)",
    )
    extract.add_argument(
        "--model",
        help="Model name (default: OPENAI_MODEL then gpt-6-luna, or "
        f"{DEFAULT_CLAUDE_MODEL} for claude)",
    )
    extract.add_argument(
        "--reasoning-effort",
        choices=get_args(ReasoningEffort),
        help="How long the model thinks before answering (default: the model's own)",
    )
    extract.add_argument(
        "--service-tier",
        choices=get_args(ServiceTier),
        help="OpenAI only. Use flex for half-price, slower requests (default: the provider's own)",
    )
    index = commands.add_parser(
        "index",
        help="Make new claims searchable, using the local embedding model",
    )
    for command in (extract, index):
        command.add_argument(
            "--db",
            type=Path,
            default=DB_PATH,
            help=f"Database (default: {DB_PATH})",
        )
        command.add_argument(
            "--log-level",
            choices=["debug", "info", "warning", "error"],
            default="info",
            help="Logging verbosity",
        )
    args = parser.parse_args(list(argv))
    configure_logging(args.log_level)
    if not args.db.is_file():
        parser.error(f"database {args.db} does not exist")
    if args.action == "index":
        indexed = asyncio.run(_index(args.db))
        stdout.write(f"action=index-claims indexed_claims={indexed} run_status=completed\n")
        return 0
    try:
        extractor = _extractor(
            args.provider,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            service_tier=args.service_tier,
        )
    except ValueError as exc:
        parser.error(str(exc))
    speech_ids = list(args.speech_id)
    if args.speech_ids_file is not None:
        speech_ids = args.speech_ids_file.read_text(encoding="utf-8").split()
        if not speech_ids:
            parser.error(f"{args.speech_ids_file} lists no speeches")
    selection = SpeechSelection(
        phrases=tuple(args.containing),
        speech_ids=tuple(speech_ids),
        limit=args.limit,
    )

    with collect_model_calls() as calls:
        report = asyncio.run(
            _run(
                args.db,
                extractor=extractor,
                selection=selection,
                concurrency=args.concurrency,
            ),
        )
    failed = bool(report.failures)
    stdout.write(
        "action=extract-claims "
        f"selected_speeches={report.selected_speeches} "
        f"extracted_speeches={report.extracted_speeches} "
        f"skipped_speeches={report.skipped_speeches} "
        f"saved_claims={report.saved_claims} "
        f"rejected_claims={report.rejected_claims} "
        f"failures={len(report.failures)} "
        f"input_tokens={sum(call.input_tokens for call in calls)} "
        f"output_tokens={sum(call.output_tokens for call in calls)} "
        f"run_status={_status(report)}\n",
    )
    return int(failed)


def _extractor(
    provider: str,
    *,
    model: str | None,
    reasoning_effort: ReasoningEffort | None,
    service_tier: ServiceTier | None,
) -> AbstractClaimExtractor:
    """Build the chosen provider's extractor, refusing settings it does not have."""
    if provider == "claude":
        if service_tier is not None:
            raise ValueError("--service-tier works only with --provider openai")
        if reasoning_effort == "none":
            raise ValueError("Claude cannot turn thinking off; use --reasoning-effort low")
        effort: ClaudeEffort | None = reasoning_effort
        return ClaudeClaimExtractor(model=model or DEFAULT_CLAUDE_MODEL, reasoning_effort=effort)
    return OpenAIClaimExtractor(
        model=model or os.environ.get("OPENAI_MODEL", "gpt-6-luna"),
        reasoning_effort=reasoning_effort,
        service_tier=service_tier,
    )


async def _index(database: Path) -> int:
    """Wire the indexing use case to SQLite and close the database afterwards."""
    # The embedding model takes seconds to import, so extraction does without it.
    from ddd_policy_tracer.enrichment.embedding import EmbeddingService

    manager = DbManager(str(database))
    connection = await manager.get_db()
    try:
        # Prepares the claims tables, so a database with no claims yet indexes none.
        await SQLiteClaimRepository(manager).prepare()
        return await index_claims(
            index=SQLiteClaimIndexWriter(manager),
            embedder=EmbeddingService.get_instance(),
        )
    finally:
        await connection.close()


async def _run(
    database: Path,
    *,
    extractor: AbstractClaimExtractor,
    selection: SpeechSelection,
    concurrency: int,
) -> ExtractionReport:
    """Wire the use case to SQLite and close the database afterwards."""
    manager = DbManager(str(database))
    connection = await manager.get_db()
    try:
        return await extract_claims(
            speeches=SQLiteSpeechSource(manager),
            claims=SQLiteClaimRepository(manager),
            extractor=extractor,
            selection=selection,
            concurrency=concurrency,
        )
    finally:
        await connection.close()


def _status(report: ExtractionReport) -> str:
    """Summarize how the run ended."""
    if report.stopped_early:
        return "stopped_after_repeated_failures"
    return "completed_with_failures" if report.failures else "completed"


def _positive(value: str) -> int:
    """Read a whole number of at least one."""
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a whole number") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least one")
    return number
