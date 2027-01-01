"""Score the current claims in the database against the reviewed answer key.

Extract the reviewed speeches first; ``--list-speeches`` prints their IDs for that:

    uv run python -m scripts.evaluate_claim_extraction --list-speeches > /tmp/reviewed.txt
    uv run python -m ddd_policy_tracer claims extract --speech-ids-file /tmp/reviewed.txt
    uv run python -m scripts.evaluate_claim_extraction --report /tmp/claims.md
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

from pydantic import TypeAdapter

from ddd_policy_tracer.enrichment.claims.evaluation import (
    LocatedClaim,
    ReviewedSpeech,
    SpeechScore,
    score_speech,
)
from ddd_policy_tracer.utils.db_manager import DB_PATH

ANSWERS_PATH = Path(__file__).with_name("claim_extraction_answers.json")


def main() -> int:
    """Print the scores and optionally write a side-by-side report for reading."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--answers", type=Path, default=ANSWERS_PATH)
    parser.add_argument("--report", type=Path, help="Write every claim side by side to this file")
    parser.add_argument("--list-speeches", action="store_true", help="Print the reviewed IDs")
    parser.add_argument(
        "--count-unreviewed",
        action="store_true",
        help="Treat drafted answers nobody has reviewed as correct, for a provisional score",
    )
    args = parser.parse_args()
    speeches = TypeAdapter(list[ReviewedSpeech]).validate_json(args.answers.read_bytes())
    if args.list_speeches:
        sys.stdout.write("".join(f"{speech.speech_id}\n" for speech in speeches))
        return 0

    scores: list[tuple[ReviewedSpeech, SpeechScore]] = []
    versions: set[str] = set()
    connection = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        for speech in speeches:
            run = connection.execute(
                "SELECT extractor_version FROM claim_extraction_runs "
                "WHERE speech_id = ? AND status = 'completed' ORDER BY updated_at DESC LIMIT 1",
                (speech.speech_id,),
            ).fetchone()
            if run is None:
                parser.error(f"speech {speech.speech_id} has not been extracted")
            rows = connection.execute(
                "SELECT * FROM claims WHERE speech_id = ? AND is_current = 1 "
                "ORDER BY part_id, start_char",
                (speech.speech_id,),
            ).fetchall()
            versions.update({r["extractor_version"] for r in rows} or {run["extractor_version"]})
            extracted = [LocatedClaim.model_validate(dict(row)) for row in rows]
            answers = [
                answer.model_copy(update={"reviewed": answer.reviewed or args.count_unreviewed})
                for answer in speech.claims
            ]
            scores.append((speech, score_speech(answers, extracted)))
    finally:
        connection.close()

    summary = _summary([score for _, score in scores], versions)
    sys.stdout.write(summary)
    if args.report is not None:
        args.report.write_text(summary + "\n" + _side_by_side(scores), encoding="utf-8")
    return 0


def _summary(scores: list[SpeechScore], versions: set[str]) -> str:
    """State the counts behind each rate, so small samples are not over-read."""
    matched = [pair for score in scores for pair in score.matched]
    missed = sum(len(score.missed) for score in scores)
    extra = sum(len(score.extra) for score in scores)
    to_read = sum(len(score.to_read) for score in scores)
    extracted = len(matched) + extra + to_read
    return "\n".join(
        [
            f"extractor: {', '.join(sorted(versions))}",
            f"reviewed claims found: {_rate(len(matched), len(matched) + missed)} (bar: 90%)",
            f"extracted claims with no reviewed match nearby: {_rate(extra, extracted)}",
            f"extracted claims to read: {to_read}",
            f"kind agrees: {_rate(sum(a.kind == e.kind for a, e in matched), len(matched))}",
            f"voice agrees: {_rate(sum(a.voice == e.voice for a, e in matched), len(matched))}"
            " (bar: 95%)",
            "",
        ],
    )


def _rate(part: int, whole: int) -> str:
    """Write a share with its counts."""
    return f"{part}/{whole}" + (f" = {part / whole:.0%}" if whole else "")


def _side_by_side(scores: list[tuple[ReviewedSpeech, SpeechScore]]) -> str:
    """List matched, missed, extra and unsettled claims for a person to read."""
    lines: list[str] = []
    for speech, score in scores:
        lines.append(f"\n## {speech.speaker} ({speech.speech_id})\n")
        for answer, claim in score.matched:
            lines += [
                f"- **Quote:** {claim.quote}",
                f"  - reviewed ({answer.kind}, {answer.voice}): {answer.restated}",
                f"  - extracted ({claim.kind}, {claim.voice}): {claim.restated}",
            ]
        for title, claims in (
            ("Missed", score.missed),
            ("Extra", score.extra),
            ("To read", score.to_read),
        ):
            lines += [
                f"- **{title}** ({claim.kind}, {claim.voice}): {claim.restated}"
                f"\n  - quote: {claim.quote}"
                for claim in claims
            ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
