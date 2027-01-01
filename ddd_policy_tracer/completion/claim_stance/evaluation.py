"""Score stance labels against an answer key."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from .models import Stance, StanceBasis

_SIDES = (Stance.SUPPORTS, Stance.OPPOSES, Stance.CONDITIONAL)


class StanceAnswer(BaseModel):
    """The right label for one claim on one statement.

    A claim without its own text is one in the database, found by its ID.
    """

    model_config = ConfigDict(frozen=True)

    statement: str
    claim_id: str
    speaker: str
    quote: str | None = None
    restated: str | None = None
    stance: Stance
    basis: StanceBasis | None
    reviewed: bool = False


class StanceScore(BaseModel):
    """How labels compare with the answers, leaving out claims that got no label.

    ``stated_f1`` averages the F1 of each side that appears in the answers, over claims whose
    answer is a stated stance or none.
    """

    model_config = ConfigDict(frozen=True)

    answers: int
    unlabelled: int
    agreed: int
    opposite: int
    stated_f1: float | None


def score_stances(
    answers: Sequence[StanceAnswer],
    labels: Sequence[Stance | None],
) -> StanceScore:
    """Compare labels with answers, given in the same order."""
    pairs = [
        (answer, label) for answer, label in zip(answers, labels, strict=True) if label is not None
    ]
    stated = [
        (answer.stance, label) for answer, label in pairs if answer.basis is not StanceBasis.IMPLIED
    ]
    scores = [_f1(stated, side) for side in _SIDES if any(answer is side for answer, _ in stated)]
    return StanceScore(
        answers=len(answers),
        unlabelled=len(answers) - len(pairs),
        agreed=sum(answer.stance is label for answer, label in pairs),
        opposite=sum(
            {answer.stance, label} == {Stance.SUPPORTS, Stance.OPPOSES} for answer, label in pairs
        ),
        stated_f1=sum(scores) / len(scores) if scores else None,
    )


def _f1(pairs: Sequence[tuple[Stance, Stance]], side: Stance) -> float:
    """Balance how many of a side's claims were found with how many labels were right."""
    right = sum(answer is side and label is side for answer, label in pairs)
    named = sum(answer is side for answer, _ in pairs) + sum(label is side for _, label in pairs)
    return 2 * right / named if named else 0.0
