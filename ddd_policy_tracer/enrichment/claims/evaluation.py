"""Score extracted claims against claims a person has reviewed."""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict


class LocatedClaim(BaseModel):
    """A claim and where its quote sits, whether reviewed or extracted."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    part_id: str
    start_char: int
    end_char: int
    quote: str
    restated: str
    kind: str
    voice: str
    reviewed: bool = True


class ReviewedSpeech(BaseModel):
    """The answer key for one speech whose claims a person has been through."""

    model_config = ConfigDict(frozen=True)

    speech_id: str
    speaker: str
    claims: tuple[LocatedClaim, ...]


class SpeechScore(BaseModel):
    """How one speech's extracted claims compare with its reviewed claims.

    ``to_read`` holds extracted claims on a passage that already has an answer, or whose
    answer nobody has judged. They may be good or bad, so they count neither way.
    """

    model_config = ConfigDict(frozen=True)

    matched: tuple[tuple[LocatedClaim, LocatedClaim], ...]
    missed: tuple[LocatedClaim, ...]
    extra: tuple[LocatedClaim, ...]
    to_read: tuple[LocatedClaim, ...]


def score_speech(
    answers: Sequence[LocatedClaim],
    extracted: Sequence[LocatedClaim],
) -> SpeechScore:
    """Pair claims whose quotes overlap, best fit first, each used at most once."""
    pairs = sorted(
        (
            (_fit(answer, claim), -a, -e)
            for a, answer in enumerate(answers)
            for e, claim in enumerate(extracted)
            if _overlap(answer, claim)
        ),
        reverse=True,
    )
    paired: dict[int, int] = {}
    used: set[int] = set()
    for _, a, e in pairs:
        if -a not in paired and -e not in used:
            paired[-a] = -e
            used.add(-e)
    matched = [(a, e) for a, e in sorted(paired.items()) if answers[a].reviewed]
    counted = {e for _, e in matched}
    others = [claim for e, claim in enumerate(extracted) if e not in counted]
    return SpeechScore(
        matched=tuple((answers[a], extracted[e]) for a, e in matched),
        missed=tuple(
            answer for a, answer in enumerate(answers) if answer.reviewed and a not in paired
        ),
        extra=tuple(c for c in others if not any(_overlap(answer, c) for answer in answers)),
        to_read=tuple(c for c in others if any(_overlap(answer, c) for answer in answers)),
    )


def _overlap(first: LocatedClaim, second: LocatedClaim) -> int:
    """Count the characters two quotes share."""
    if first.part_id != second.part_id:
        return 0
    shared = min(first.end_char, second.end_char) - max(first.start_char, second.start_char)
    return max(shared, 0)


def _fit(first: LocatedClaim, second: LocatedClaim) -> float:
    """Rate a pair by how far the quotes coincide and how alike the rewordings are."""
    shared = _overlap(first, second)
    covered = (
        first.end_char - first.start_char + second.end_char - second.start_char - shared
    )
    words, other_words = _words(first.restated), _words(second.restated)
    alike = len(words & other_words) / max(len(words | other_words), 1)
    return shared / covered + alike


def _words(text: str) -> set[str]:
    """Reduce a sentence to its distinct words."""
    return set(re.findall(r"\w+", text.casefold()))
