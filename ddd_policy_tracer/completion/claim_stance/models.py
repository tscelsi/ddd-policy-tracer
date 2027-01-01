"""Domain contracts for labelling claims against stance statements."""

from __future__ import annotations

import enum
from dataclasses import dataclass

from ddd_policy_tracer.completion.claim_search.models import ClaimSearch
from ddd_policy_tracer.utils.hashing import short_hash


class ContextKind(enum.StrEnum):
    """What part of a topic a statement is about."""

    GOAL = "goal"
    MEASURE = "measure"
    HANDLING = "handling"


class Stance(enum.StrEnum):
    """What a claim says about a statement; ``not_about`` means it takes no stance on it."""

    SUPPORTS = "supports"
    OPPOSES = "opposes"
    CONDITIONAL = "conditional"
    UNCLEAR = "unclear"
    NOT_ABOUT = "not_about"


class StanceBasis(enum.StrEnum):
    """Whether a claim says its stance outright or only implies it."""

    STATED = "stated"
    IMPLIED = "implied"


@dataclass(frozen=True)
class StanceStatement:
    """One context written as a sentence someone could support or oppose."""

    text: str
    context: ContextKind | None = None

    def __post_init__(self) -> None:
        """Tidy the spacing and reject a blank statement."""
        object.__setattr__(self, "text", " ".join(self.text.split()))
        if not self.text:
            raise ValueError("a stance statement must not be blank")

    @property
    def statement_id(self) -> str:
        """Identify the wording, ignoring case and a final full stop."""
        return "statement_" + short_hash(self.text.casefold().rstrip("."))


@dataclass(frozen=True)
class ClaimToLabel:
    """What a labeller may see of a claim, which leaves out its speaker and their party."""

    claim_id: str
    quote: str
    restated: str
    debate_title: str | None = None
    before: str = ""
    after: str = ""


@dataclass(frozen=True)
class Assessment:
    """The stance one claim takes on one statement."""

    claim_id: str
    stance: Stance
    basis: StanceBasis | None
    condition: str | None
    reason: str

    def __post_init__(self) -> None:
        """Reject a stance without its basis, or a conditional one without its condition."""
        takes_side = self.stance in {Stance.SUPPORTS, Stance.OPPOSES, Stance.CONDITIONAL}
        if takes_side != (self.basis is not None):
            raise ValueError("only a claim that takes a side says whether it is stated or implied")
        if self.stance is Stance.CONDITIONAL and not self.condition:
            raise ValueError("a conditional stance must name its condition")


@dataclass(frozen=True)
class StatementProposal:
    """The statements to label a question's claims against.

    ``named`` is true when the question itself says what to judge.
    """

    statements: tuple[StanceStatement, ...]
    named: bool

    def __post_init__(self) -> None:
        """Hold one named statement, or two to five different proposed ones."""
        if len({statement.statement_id for statement in self.statements}) != len(self.statements):
            raise ValueError("proposed statements must differ")
        if self.named and len(self.statements) != 1:
            raise ValueError("a question that names its context has one statement")
        if not self.named and not 2 <= len(self.statements) <= 5:
            raise ValueError("a bare topic needs two to five statements")


@dataclass(frozen=True)
class StatementAssessments:
    """One statement with the labels its claims have, in the order the claims were found."""

    statement: StanceStatement
    assessments: tuple[Assessment, ...]
    unlabelled: int


@dataclass(frozen=True)
class StanceSearch:
    """The claims found for a question and their stance on each statement."""

    search: ClaimSearch
    statements: tuple[StatementAssessments, ...]
    newly_labelled: int = 0
    failures: tuple[str, ...] = ()
