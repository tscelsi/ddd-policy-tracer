"""Score the stance labeller on the answer key, which costs a few model calls.

Most of the claims are read from the database, which is not changed.

Labels are written to ``--labels`` so they can be read or scored again for free:

    uv run python -m scripts.evaluate_claim_stance --labels /tmp/stance.json
    uv run python -m scripts.evaluate_claim_stance --labels /tmp/stance.json --saved-only
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from dotenv import load_dotenv
from pydantic import TypeAdapter

from ddd_policy_tracer.completion.claim_search.sqlite_claims import SQLiteClaimIndex
from ddd_policy_tracer.completion.claim_stance.evaluation import (
    StanceAnswer,
    StanceScore,
    score_stances,
)
from ddd_policy_tracer.completion.claim_stance.models import ClaimToLabel, Stance, StanceStatement
from ddd_policy_tracer.completion.claim_stance.openai_models import OpenAIStanceLabeller
from ddd_policy_tracer.completion.claim_stance.repository import SQLiteStanceRepository
from ddd_policy_tracer.completion.claim_stance.service_layer import BATCH_SIZE, to_label
from ddd_policy_tracer.footprint.ledger import collect_model_calls
from ddd_policy_tracer.utils.db_manager import DB_PATH

ANSWERS_PATH = Path(__file__).with_name("claim_stance_answers.json")


def main() -> int:
    """Label the answer key's claims, or read earlier labels, and print the scores."""
    load_dotenv(override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", type=Path, default=ANSWERS_PATH)
    parser.add_argument("--labels", type=Path, required=True, help="Where labels are kept")
    parser.add_argument("--saved-only", action="store_true", help="Score the saved labels again")
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-6-luna"))
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--db", type=Path, default=DB_PATH)
    args = parser.parse_args()
    answers = TypeAdapter(list[StanceAnswer]).validate_json(args.answers.read_bytes())
    claims = _claims(answers, args.db)
    if missing := sorted({answer.claim_id for answer in answers} - claims.keys()):
        parser.error(f"not in {args.db}: {', '.join(missing)}")
    if not args.saved_only:
        _label(answers, claims, args)
    saved = json.loads(args.labels.read_text(encoding="utf-8"))
    labels = [
        Stance(found["stance"]) if (found := saved["labels"].get(_key(answer))) else None
        for answer in answers
    ]

    sys.stdout.write(f"labeller: {saved['version']}\n")
    reviewed = sum(answer.reviewed for answer in answers)
    sys.stdout.write(f"answers a person has reviewed: {reviewed}/{len(answers)}\n")
    groups: dict[str, list[int]] = defaultdict(list)
    for index, answer in enumerate(answers):
        groups["all"].append(index)
        groups[f"statement: {answer.statement}"].append(index)
        groups[f"speaker: {answer.speaker}"].append(index)
    for name, indexes in groups.items():
        score = score_stances([answers[i] for i in indexes], [labels[i] for i in indexes])
        sys.stdout.write(f"{name}\n  {_line(score)}\n")
    sys.stdout.write("\ndisagreements\n")
    for answer, label in zip(answers, labels, strict=True):
        if label is not None and label is not answer.stance:
            sys.stdout.write(
                f"- {answer.speaker}: {' '.join(claims[answer.claim_id].quote.split())}\n"
                f"  on: {answer.statement}\n  answer {answer.stance}, labelled {label}: "
                f"{saved['labels'][_key(answer)]['reason']}\n",
            )
    return 0


def _claims(answers: list[StanceAnswer], database: Path) -> dict[str, ClaimToLabel]:
    """Return what the labeller may see of each claim, by claim ID."""
    given = {
        answer.claim_id: ClaimToLabel(answer.claim_id, answer.quote, answer.restated)
        for answer in answers
        if answer.quote and answer.restated
    }
    wanted = list({answer.claim_id for answer in answers} - given.keys())
    if not wanted:
        return given
    neighbours = SQLiteStanceRepository(database).load_neighbours(wanted)
    found = SQLiteClaimIndex(database).load(wanted)
    return given | {claim.claim_id: to_label(claim, neighbours) for claim in found}


def _label(
    answers: list[StanceAnswer],
    claims: dict[str, ClaimToLabel],
    args: argparse.Namespace,
) -> None:
    """Ask the labeller about every answer's claim and keep what it says."""
    labeller = OpenAIStanceLabeller(model=args.model, reasoning_effort=args.reasoning_effort)
    by_statement: dict[str, list[StanceAnswer]] = defaultdict(list)
    for answer in answers:
        by_statement[answer.statement].append(answer)
    labels: dict[str, dict[str, str | None]] = {}
    with collect_model_calls() as calls:
        for text, group in by_statement.items():
            for start in range(0, len(group), BATCH_SIZE):
                batch = group[start : start + BATCH_SIZE]
                shown = [
                    replace(claims[answer.claim_id], claim_id=_key(answer)) for answer in batch
                ]
                for found in labeller.label(StanceStatement(text=text), shown):
                    labels[found.claim_id] = {
                        "stance": found.stance,
                        "basis": found.basis,
                        "condition": found.condition,
                        "reason": found.reason,
                    }
    args.labels.write_text(
        json.dumps({"version": labeller.version, "labels": labels}, indent=1),
        encoding="utf-8",
    )
    sys.stdout.write(
        f"calls: {len(calls)}, input tokens: {sum(call.input_tokens for call in calls)}, "
        f"output tokens: {sum(call.output_tokens for call in calls)}\n",
    )


def _key(answer: StanceAnswer) -> str:
    """Name one claim on one statement, since a claim can be judged on several."""
    return f"{StanceStatement(text=answer.statement).statement_id}/{answer.claim_id}"


def _line(score: StanceScore) -> str:
    """State the counts behind a score."""
    labelled = score.answers - score.unlabelled
    f1 = "n/a" if score.stated_f1 is None else f"{score.stated_f1:.2f}"
    return (
        f"agree {score.agreed}/{labelled}, opposite side {score.opposite}, "
        f"no label {score.unlabelled}, stated F1 {f1} (bar: 0.80)"
    )


if __name__ == "__main__":
    raise SystemExit(main())
