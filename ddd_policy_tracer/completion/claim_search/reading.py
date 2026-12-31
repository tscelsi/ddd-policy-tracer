"""Read a plain question as a topic and filters, with rules instead of a model.

Rules cannot invent a member or a party, answer at once and cost nothing. The page
shows the reading, so a reader can correct whatever they miss.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import date
from typing import Protocol

from ddd_policy_tracer.completion.filtering.catalog_names import (
    ROLE_REFERENCE,
    CatalogSpeakerStrategy,
    is_searched_speaker,
)
from ddd_policy_tracer.completion.filtering.rule_based_dates import RuleBasedDateStrategy
from ddd_policy_tracer.enrichment.claims.models import ClaimKind
from ddd_policy_tracer.ingestion.hansard.models import Talker

from .models import ClaimFilters, ClaimSort, QuestionReading
from .parties import PARTY_GROUPS

_FLAGS = re.IGNORECASE
# "Criticism of Labor" and "said about Labor" are about the party; "the stance of Labor" is
# Labor's own.
_ABOUT_BEFORE = re.compile(
    r"\b(?:about|of|on|against|to|regarding|at|towards?|than|like|with|for|not|except|"
    r"excluding|criticis\w*|attack\w*|blam\w*|oppos\w*|support\w*|defend\w*|prais\w*)\s+$",
    flags=_FLAGS,
)
_OWN_BEFORE = re.compile(
    r"\b(?:stances?|positions?|views?|plans?|polic(?:y|ies)|approach|claims?|promises|pledges)"
    r"\s+of\s+$",
    flags=_FLAGS,
)
_COMMITMENTS = re.compile(
    r"\b(?:promis(?:e|es|ed|ing)|pledg(?:e|es|ed|ing)|commitments)\b",
    flags=_FLAGS,
)
_OVER_TIME = re.compile(
    r"\b(?:over\s+time|over\s+the\s+years|changed|shifted|evolved)\b",
    flags=_FLAGS,
)
_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_DATE = (
    rf"(?:(?:\d{{1,2}}(?:st|nd|rd|th)?\s+)?{_MONTH}\s+)?(?:19|20)\d{{2}}|"
    r"\d{4}-\d{2}-\d{2}|"
    rf"(?:last|this|past|previous)\s+(?:\d+\s+|\w+\s+)?(?:days?|weeks?|months?|years?|{_MONTH})|"
    r"yesterday|today"
)
_DATE_PHRASE = re.compile(
    r"\b(?:(?:in|on|during|since|before|after|from|between|until|by|over|within|early|late|mid)"
    rf"\s+)*(?:the\s+)?(?:{_DATE})(?:\s*(?:to|and|until|-)\s*(?:{_DATE}))*\b",
    flags=_FLAGS,
)
# Words that ask, rather than say what about.
_ASKING = re.compile(
    r"\b(?:(?:plans?|polic(?:y|ies)|approach(?:es)?)\s+(?:for|on|to|towards?|about)|what|whats|which|who|whose|when|where|why|how|has|have|had|did|do|does|is|are|was|"
    r"were|been|being|would|could|should|can|say|says|said|saying|tell|told|speak|spoke|spoken|"
    r"talk|talked|think|thinks|thought|claims?|claimed|argues?|argued|stances?|positions?|views?|"
    r"wants?|wanted|made|make|show|find|list|give|me|us|anyone|everyone|people|members?|"
    r"senators?|mps?|politicians?|parliament|stands?|stood|over\s+time|over\s+the\s+years|changed|"
    r"shifted|evolved)\b",
    flags=_FLAGS,
)
_EDGE_WORDS = frozenset(
    "a about an and any as at be but by for from in it its not of on or over regarding s so than "
    "that the their them there they this to toward towards with".split(),
)
_WORD = re.compile(r"[^\W_]+(?:['-][^\W_]+)*")


class QuestionReader(Protocol):
    """Port for turning a question into a topic and filters."""

    def read(self, question: str, *, today: date) -> QuestionReading:
        """Return how the question was understood."""
        ...


class RuleBasedQuestionReader(QuestionReader):
    """Read questions with the member catalog, party names and date rules."""

    def __init__(self, talkers: Sequence[Talker], *, corpus_start: date | None = None) -> None:
        """Index the members a question can name."""
        self._speakers = CatalogSpeakerStrategy(talkers)
        self._ids: dict[str, list[str]] = {}
        for talker in talkers:
            if talker.id is None:
                continue
            for name in self._names(talker):
                self._ids.setdefault(name, []).append(talker.id)
        self._dates = RuleBasedDateStrategy(corpus_start=corpus_start)

    def read(self, question: str, *, today: date) -> QuestionReading:
        """Take out the members, parties, period and kind; what is left is the topic."""
        text = question.replace("\u2019", "'").strip()
        used: list[tuple[int, int]] = []
        notes: list[str] = []

        talker_ids = self._read_speakers(text, today, used, notes)
        parties = self._read_parties(text, used)
        period = self._read_period(text, today, used, notes)
        commitments = _COMMITMENTS.search(text)
        if commitments:
            used.append(commitments.span())

        topic = _topic(text, used)
        filters = ClaimFilters(
            talker_ids=tuple(talker_ids),
            parties=tuple(parties),
            kind=ClaimKind.COMMITMENT if commitments else None,
            date_from=period[0],
            date_to=period[1],
        )
        return QuestionReading(
            topic=topic,
            filters=filters,
            sort=ClaimSort.OLDEST if _OVER_TIME.search(text) else None,
            notes=tuple(notes),
        )

    @staticmethod
    def _names(talker: Talker) -> set[str]:
        """List the names the catalog matcher can return for a member."""
        first = talker.first_name.split()
        full = f"{first[0]} {talker.last_name}" if first else talker.last_name
        return {full.strip().casefold(), talker.last_name.casefold()}

    def _read_speakers(
        self,
        text: str,
        today: date,
        used: list[tuple[int, int]],
        notes: list[str],
    ) -> list[str]:
        """Return the IDs of the members whose own claims are wanted."""
        names: list[str] = []
        described = self._speakers.described_members(text, today)
        if described:
            names.extend(described)
            used.extend(match.span() for match in ROLE_REFERENCE.finditer(text))
        for match in self._speakers.find_names(text):
            if is_searched_speaker(text, match.start, match.end):
                names.append(match.canonical)
                used.append((match.start, match.end))
        talker_ids: list[str] = []
        for name in dict.fromkeys(names):
            found = list(dict.fromkeys(self._ids.get(name.casefold(), [])))
            if len(found) == 1:
                talker_ids.extend(found)
            elif found:
                notes.append(f"More than one member is called {name}. Choose one under Speaker.")
        return list(dict.fromkeys(talker_ids))

    @staticmethod
    def _read_parties(text: str, used: list[tuple[int, int]]) -> list[str]:
        """Return the parties whose own claims are wanted, not those spoken about."""
        parties: list[str] = []
        for group in PARTY_GROUPS:
            for match in group.pattern.finditer(text):
                before = text[: match.start()]
                if _ABOUT_BEFORE.search(before) and not _OWN_BEFORE.search(before):
                    continue
                parties.append(group.key)
                used.append(match.span())
        return list(dict.fromkeys(parties))

    def _read_period(
        self,
        text: str,
        today: date,
        used: list[tuple[int, int]],
        notes: list[str],
    ) -> tuple[date | None, date | None]:
        """Return the period the claims should come from."""
        found = self._dates.extract(text, reference_date=today)
        if found is None:
            notes.append("The dates in this question were not clear. Set them under From and To.")
            return None, None
        date_from, date_to = found["date_from"], found["date_to"]
        if date_from is not None or date_to is not None:
            used.extend(match.span() for match in _DATE_PHRASE.finditer(text))
        return date_from, date_to


def _topic(text: str, used: Sequence[tuple[int, int]]) -> str:
    """Remove what became a filter and the words that only ask."""
    kept = "".join(
        " " if any(start <= index < end for start, end in used) else character
        for index, character in enumerate(text)
    )
    words = _WORD.findall(_ASKING.sub(" ", re.sub(r"(?<!\w)'s?\b", " ", kept)))
    while words and words[0].casefold() in _EDGE_WORDS:
        words.pop(0)
    while words and words[-1].casefold() in _EDGE_WORDS:
        words.pop()
    return " ".join(words)


def topic_words(topic: str) -> tuple[str, ...]:
    """Return the words of a topic that a keyword match must contain."""
    return tuple(
        dict.fromkeys(
            word.casefold() for word in _WORD.findall(topic) if word.casefold() not in _EDGE_WORDS
        ),
    )
