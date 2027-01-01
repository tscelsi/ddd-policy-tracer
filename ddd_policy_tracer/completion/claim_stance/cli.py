"""Operator command for labelling the stance of claims found for a question."""

from __future__ import annotations

import argparse
import asyncio
import os
from collections import Counter
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import TextIO, get_args

from dotenv import load_dotenv

from ddd_policy_tracer.completion.claim_search.reading import RuleBasedQuestionReader
from ddd_policy_tracer.completion.claim_search.service_layer import ClaimSearchService
from ddd_policy_tracer.completion.claim_search.sqlite_claims import SQLiteClaimIndex
from ddd_policy_tracer.enrichment.claims.openai_extractor import ReasoningEffort, ServiceTier
from ddd_policy_tracer.footprint.ledger import collect_model_calls
from ddd_policy_tracer.ingestion.hansard.talker_repository import SQLiteTalkerRepository
from ddd_policy_tracer.utils.db_manager import DB_PATH
from ddd_policy_tracer.utils.logger import configure_logging

from .models import StanceSearch
from .openai_models import OpenAIStanceLabeller, OpenAIStatementProposer
from .repository import SQLiteStanceRepository
from .service_layer import ClaimStanceService


def run_stance_cli(argv: Sequence[str], *, stdout: TextIO) -> int:
    """Label the claims a question finds and print how they fall on each statement."""
    load_dotenv(override=False)
    parser = argparse.ArgumentParser(
        prog="ddd-policy-tracer stance",
        description="Label what stance the claims found for a question take.",
    )
    parser.add_argument("question", help="A plain question, such as the Claims page takes")
    parser.add_argument("--statement", help="Judge claims on this sentence, not proposed ones")
    parser.add_argument(
        "--limit",
        type=int,
        default=200,
        help="Label at most this many claims, most relevant first (default: 200)",
    )
    parser.add_argument(
        "--saved-only",
        action="store_true",
        help="Call no model: show saved labels and count the ones missing",
    )
    parser.add_argument("--show-claims", action="store_true", help="Print every labelled claim")
    parser.add_argument("--model", help="Model name (default: OPENAI_MODEL then gpt-6-luna)")
    parser.add_argument(
        "--reasoning-effort",
        choices=get_args(ReasoningEffort),
        default="low",
        help="How long the model thinks before answering (default: low)",
    )
    parser.add_argument(
        "--service-tier",
        choices=get_args(ServiceTier),
        help="Use flex for half-price, slower requests (default: the provider's own)",
    )
    parser.add_argument("--db", type=Path, default=DB_PATH, help=f"Database (default: {DB_PATH})")
    parser.add_argument(
        "--log-level",
        choices=["debug", "info", "warning", "error"],
        default="info",
        help="Logging verbosity",
    )
    args = parser.parse_args(list(argv))
    configure_logging(args.log_level)
    if args.limit < 1:
        parser.error("--limit must be at least one")
    if not args.db.is_file():
        parser.error(f"database {args.db} does not exist")
    service = _service(
        args.db,
        model=args.model or os.environ.get("OPENAI_MODEL", "gpt-6-luna"),
        reasoning_effort=args.reasoning_effort,
        service_tier=args.service_tier,
    )
    with collect_model_calls() as calls:
        result = service.assess(
            args.question,
            today=date.today(),
            statement=args.statement,
            limit=args.limit,
            use_models=not args.saved_only,
        )
    _write(result, stdout, show_claims=args.show_claims)
    stdout.write(
        "action=label-stance "
        f"matching_claims={result.search.total} "
        f"claims_considered={len(result.search.items)} "
        f"newly_labelled={result.newly_labelled} "
        f"unlabelled={sum(judged.unlabelled for judged in result.statements)} "
        f"failures={len(result.failures)} "
        f"input_tokens={sum(call.input_tokens for call in calls)} "
        f"output_tokens={sum(call.output_tokens for call in calls)}\n",
    )
    return int(bool(result.failures))


def _service(
    database: Path,
    *,
    model: str,
    reasoning_effort: ReasoningEffort,
    service_tier: ServiceTier | None,
) -> ClaimStanceService:
    """Wire the use case to SQLite, the local embedding model and OpenAI."""
    from ddd_policy_tracer.enrichment.embedding import EmbeddingService

    talkers = asyncio.run(SQLiteTalkerRepository(database).list_talkers())
    return ClaimStanceService(
        search=ClaimSearchService(
            index=SQLiteClaimIndex(database),
            embedding_service=EmbeddingService.get_instance(),
            reader=RuleBasedQuestionReader(talkers),
        ),
        repository=SQLiteStanceRepository(database),
        proposer=OpenAIStatementProposer(
            model=model,
            reasoning_effort=reasoning_effort,
            service_tier=service_tier,
        ),
        labeller=OpenAIStanceLabeller(
            model=model,
            reasoning_effort=reasoning_effort,
            service_tier=service_tier,
        ),
    )


def _write(result: StanceSearch, stdout: TextIO, *, show_claims: bool) -> None:
    """Print the counts for each statement, then its claims oldest first if asked."""
    claims = {claim.claim_id: claim for claim in result.search.items}
    for judged in result.statements:
        stdout.write(f"\n{judged.statement.text}\n")
        counts = Counter(assessment.stance for assessment in judged.assessments)
        stdout.write(
            "  " + ", ".join(f"{stance}: {count}" for stance, count in counts.most_common()) + "\n",
        )
        if not show_claims:
            continue
        for assessment in sorted(
            judged.assessments,
            key=lambda assessment: claims[assessment.claim_id].date,
        ):
            claim = claims[assessment.claim_id]
            basis = f" ({assessment.basis})" if assessment.basis else ""
            stdout.write(
                f"  {claim.date} {claim.speaker_name} [{claim.party}] "
                f"{assessment.stance}{basis}: {' '.join(claim.quote.split())}\n"
                f"      reason: {assessment.reason}\n",
            )
            if assessment.condition:
                stdout.write(f"      condition: {assessment.condition}\n")
    stdout.write("\n")
