"""One-shot operator commands for acquiring, parsing, and chunking Hansard proceedings."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, TextIO

from ddd_policy_tracer.enrichment.chunking.adapters import SQLiteDocumentChunkRepository
from ddd_policy_tracer.ingestion.hansard.bill_repository import SQLiteBillRepository
from ddd_policy_tracer.ingestion.hansard.division_repository import SQLiteDivisionRepository
from ddd_policy_tracer.ingestion.hansard.part_repository import SQLitePartRepository
from ddd_policy_tracer.ingestion.hansard.party_corrections import (
    SQLitePartyLabelRepository,
    correct_party_labels,
)
from ddd_policy_tracer.ingestion.hansard.service_layer import (
    acquire_and_chunk_hansard_documents,
    recover_unchunked_hansard_documents,
    save_hansard_speech_parts,
)
from ddd_policy_tracer.ingestion.hansard.talker_repository import SQLiteTalkerRepository
from ddd_policy_tracer.paths import DATA_DIR
from ddd_policy_tracer.utils.db_manager import DB_PATH, DbManager
from ddd_policy_tracer.utils.logger import configure_logging

DEFAULT_STATE_PATH = DATA_DIR / "hansard" / "source_versions.jsonl"
DEFAULT_ARTIFACT_DIR = DATA_DIR / "hansard" / "artifacts"


def run_hansard_cli(
    argv: Sequence[str],
    *,
    stdout: TextIO,
    fetch: Callable[[str, str], str],
) -> int:
    """Run one Hansard acquisition, chunking, part backfill, or explicit recovery command."""
    parser = argparse.ArgumentParser(
        prog="ddd-policy-tracer hansard",
        description="Acquire APH Hansard proceedings and persist speech parts and chunks.",
    )
    commands = parser.add_subparsers(dest="action", required=True)
    run_parser = commands.add_parser(
        "run",
        help=(
            "Discover recent proceedings, acquire changed versions, "
            "and save their speech parts and chunks"
        ),
    )
    _add_state_and_database_options(run_parser)
    run_parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=DEFAULT_ARTIFACT_DIR,
        help=f"Directory for raw Hansard XML artifacts (default: {DEFAULT_ARTIFACT_DIR})",
    )
    run_parser.add_argument(
        "--published-since",
        type=_parse_datetime,
        default=None,
        help="Override the routine 30-day discovery window with an ISO-8601 cutoff",
    )
    run_parser.add_argument(
        "--limit",
        type=_positive_limit,
        default=None,
        help="Maximum number of discovered proceedings to process",
    )
    run_parser.add_argument(
        "--log-level",
        choices=["debug", "info", "warning", "error"],
        default="info",
        help="Logging verbosity",
    )

    recovery_parser = commands.add_parser(
        "recover-chunks",
        help="Retry chunking the latest persisted Hansard versions not yet chunked",
    )
    _add_state_and_database_options(recovery_parser)
    recovery_parser.add_argument(
        "--log-level",
        choices=["debug", "info", "warning", "error"],
        default="info",
        help="Logging verbosity",
    )

    parts_parser = commands.add_parser(
        "save-parts",
        help=(
            "Re-parse every latest persisted Hansard version and save its speech parts, "
            "divisions, talkers, and bills"
        ),
    )
    _add_state_and_database_options(parts_parser)
    parts_parser.add_argument(
        "--log-level",
        choices=["debug", "info", "warning", "error"],
        default="info",
        help="Logging verbosity",
    )

    parties_parser = commands.add_parser(
        "correct-parties",
        help=(
            "List saved passages and claims with the wrong party for members who changed "
            "party, and correct them with --apply"
        ),
    )
    _add_database_option(parties_parser)
    parties_parser.add_argument(
        "--apply",
        action="store_true",
        help="Save the corrections instead of only listing them",
    )
    parties_parser.add_argument(
        "--log-level",
        choices=["debug", "info", "warning", "error"],
        default="info",
        help="Logging verbosity",
    )

    args = parser.parse_args(list(argv))
    configure_logging(args.log_level)
    args.chunk_db.parent.mkdir(parents=True, exist_ok=True)
    db_manager = DbManager(str(args.chunk_db))
    chunk_repository = SQLiteDocumentChunkRepository(db_manager)
    part_repository = SQLitePartRepository(db_manager)
    talker_repository = SQLiteTalkerRepository(db_manager)
    bill_repository = SQLiteBillRepository(db_manager)
    division_repository = SQLiteDivisionRepository(db_manager)

    async def execute() -> int:
        """Run the selected Hansard use case and close its database connection."""
        db = await db_manager.get_db()
        try:
            if args.action == "run":
                report = await acquire_and_chunk_hansard_documents(
                    fetch=fetch,
                    artifact_dir=args.artifact_dir,
                    state_path=args.state_path,
                    chunk_repository=chunk_repository,
                    part_repository=part_repository,
                    talker_repository=talker_repository,
                    bill_repository=bill_repository,
                    division_repository=division_repository,
                    published_since=args.published_since,
                    limit=args.limit,
                )
                run_status = _run_status(
                    acquisition_status=report.acquisition.run_status,
                    ingested_documents=report.acquisition.ingested_documents,
                    chunked_documents=report.chunked_documents,
                    failed_documents=report.acquisition.failed_documents,
                    chunk_failures=report.chunk_failures,
                )
                stdout.write(
                    "action=run "
                    f"discovery_pages_scanned={report.discovery_pages_scanned} "
                    f"processed_urls={report.acquisition.processed_urls} "
                    f"ingested_documents={report.acquisition.ingested_documents} "
                    f"chunked_documents={report.chunked_documents} "
                    f"skipped_documents={report.skipped_documents} "
                    f"failed_documents={report.acquisition.failed_documents} "
                    f"chunk_failures={len(report.chunk_failures)} "
                    f"run_status={run_status}\n",
                )
                return int(bool(report.acquisition.failed_documents or report.chunk_failures))

            if args.action == "correct-parties":
                corrections = await correct_party_labels(
                    SQLitePartyLabelRepository(db_manager),
                    apply=args.apply,
                )
                counts: Counter[str] = Counter()
                for correction in corrections:
                    counts[correction.table] += len(correction.row_ids)
                    stdout.write(
                        f"{correction.table} talker_id={correction.talker_id} "
                        f"date={correction.day} recorded={correction.recorded} "
                        f"correct={correction.correct} rows={len(correction.row_ids)}\n",
                    )
                stdout.write(
                    "action=correct-parties "
                    f"wrong_chunks={counts['document_chunks']} "
                    f"wrong_claims={counts['claims']} "
                    f"run_status={'corrected' if args.apply else 'listed_only'}\n",
                )
                return 0

            if args.action == "save-parts":
                parts_report = await save_hansard_speech_parts(
                    state_path=args.state_path,
                    part_repository=part_repository,
                    talker_repository=talker_repository,
                    bill_repository=bill_repository,
                    division_repository=division_repository,
                )
                stdout.write(
                    "action=save-parts "
                    f"parsed_documents={parts_report.parsed_documents} "
                    f"saved_parts={parts_report.saved_parts} "
                    f"saved_divisions={parts_report.saved_divisions} "
                    f"failures={len(parts_report.failures)} "
                    "run_status="
                    f"{'completed_with_failures' if parts_report.failures else 'completed'}\n",
                )
                return int(bool(parts_report.failures))

            recovery_report = await recover_unchunked_hansard_documents(
                state_path=args.state_path,
                chunk_repository=chunk_repository,
                part_repository=part_repository,
                talker_repository=talker_repository,
                bill_repository=bill_repository,
                division_repository=division_repository,
            )
            stdout.write(
                "action=recover-chunks "
                f"chunked_documents={recovery_report.chunked_documents} "
                f"skipped_documents={recovery_report.skipped_documents} "
                f"chunk_failures={len(recovery_report.chunk_failures)} "
                "run_status="
                f"{'completed_with_failures' if recovery_report.chunk_failures else 'completed'}\n",
            )
            return int(bool(recovery_report.chunk_failures))
        finally:
            await db.close()

    return asyncio.run(execute())


def _add_state_and_database_options(parser: argparse.ArgumentParser) -> None:
    """Add the source-version and SQLite database locations to a command."""
    parser.add_argument(
        "--state-path",
        type=Path,
        default=DEFAULT_STATE_PATH,
        help=f"JSONL source-version state file (default: {DEFAULT_STATE_PATH})",
    )
    _add_database_option(parser)


def _add_database_option(parser: argparse.ArgumentParser) -> None:
    """Add the SQLite database location to a command."""
    parser.add_argument(
        "--chunk-db",
        type=Path,
        default=DB_PATH,
        help=f"SQLite database for speech parts and chunks (default: {DB_PATH})",
    )


def _parse_datetime(value: str) -> datetime:
    """Parse an ISO-8601 cutoff and normalize it to UTC."""
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an ISO-8601 datetime") from exc
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _positive_limit(value: str) -> int:
    """Require a positive candidate limit for a routine Hansard run."""
    try:
        limit = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("limit must be a positive integer") from exc
    if limit <= 0:
        raise argparse.ArgumentTypeError("limit must be a positive integer")
    return limit


def _run_status(
    *,
    acquisition_status: Literal["completed", "completed_with_failures", "failed"],
    ingested_documents: int,
    chunked_documents: int,
    failed_documents: int,
    chunk_failures: tuple[str, ...],
) -> str:
    """Summarize partial failures without discarding successful document work."""
    if not failed_documents and not chunk_failures:
        return "completed"
    if (
        acquisition_status == "failed"
        and not ingested_documents
        and not chunked_documents
    ):
        return "failed"
    return "completed_with_failures"
