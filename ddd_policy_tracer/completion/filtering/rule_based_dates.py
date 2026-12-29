"""Extract a question's date range with deterministic rules instead of a language model.

The rules work in three passes: find every date expression and turn it into a
calendar span, drop the ones that describe the topic rather than the search
window (a named event, a negated or hypothetical period, a quotation, a period
before the corpus), then combine what is left into one inclusive range. When
the question looks like it needs a reading the rules cannot give safely, such
as a chronology, an unknown event or a vague period, the strategy defers.
"""

from __future__ import annotations

import calendar
import itertools
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import date, timedelta
from difflib import get_close_matches
from typing import Any, Protocol

from ddd_policy_tracer.completion.filtering.metadata_filters import MetadataFilterContext
from ddd_policy_tracer.completion.page_context import PageContextPrompt

RECENT_PERIOD_DAYS = 90
"""How far back "recently" and "lately" reach from the reference date."""

FEDERAL_ELECTIONS = (date(2022, 5, 21), date(2025, 5, 3))
"""Australian federal election days, for questions anchored to an election."""

_FULL_MONTHS = [calendar.month_name[number] for number in range(1, 13)]
_MONTHS = {
    name.casefold(): number
    for number in range(1, 13)
    for name in (calendar.month_name[number], calendar.month_abbr[number])
}
_MONTHS["sept"] = 9
_MONTH = (
    r"(?:january|february|march|april|may|june|july|august|september|october|november|"
    r"december|jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec)\.?"
)
_YEAR = r"(?:19|20)\d{2}"
_ORDINAL_SUFFIX = r"(?:st|nd|rd|th)?"
_ORDINAL_WORDS = {
    word: number
    for number, word in enumerate(
        (
            "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
            "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth"
        ).split(),
        start=1,
    )
}
for _number, _word in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth".split(),
    start=1,
):
    _ORDINAL_WORDS[f"twenty-{_word}"] = 20 + _number
    _ORDINAL_WORDS[f"twenty {_word}"] = 20 + _number
_ORDINAL_WORDS.update({"thirtieth": 30, "thirty-first": 31, "thirty first": 31})
_ORDINAL_WORD = (
    "(?:" + "|".join(sorted(map(re.escape, _ORDINAL_WORDS), key=len, reverse=True)) + ")"
)
_NUMBER_WORDS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "twenty": 20,
    "few": 3,
    "couple of": 2,
}
_COUNT = (
    r"(?:\d{1,3}|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"twenty|few|couple of)"
)
_UNIT = r"(?:day|week|fortnight|month|quarter|year|decade)s?"
_PREPOSITION = (
    r"(?:in|during|since|from|until|till|before|after|between|and|to|of|through|over|"
    r"throughout|by)"
)
_FLAGS = re.IGNORECASE

# Bill and Act titles end in a year that names the bill, not a period to search.
_TITLE_YEAR = re.compile(r"\b(Bill|Act)\s+(?:\(No\.\s*\d+\)\s+)?" + _YEAR + r"\b")
_QUOTED = re.compile(
    r"\"[^\"]*\"|\u201c[^\u201d]*\u201d|\u2018[^\u2019]*\u2019|(?<!\w)'[^']+'(?!\w)",
)
# Several separately scoped periods belong to evidence lanes, not one top-level range.
_CHRONOLOGY_CUE = re.compile(
    r"\b(?:chang\w*|shift\w*|evolv\w*|compar\w*|contrast\w*|versus|vs\.?|over time|"
    r"and later|later in|then in|differ\w*|before and after)\b",
    flags=_FLAGS,
)
# Time vocabulary left over after every recognised expression is removed means
# the question holds a period the rules did not understand, so they defer.
_UNEXPLAINED_TIME = re.compile(
    r"\b(?:january|february|april|june|july|august|september|october|november|december|"
    r"jan|feb|apr|jun|jul|aug|sept?|oct|nov|dec|Q[1-4]|FY|quarters?|fortnights?|weeks?|"
    r"months?|years?|decades?|days?|summer|autumn|winter|spring|today|yesterday|ago|"
    r"recent(?:ly)?|lately|since|until|till|onwards?|election)\b|\b(?:19|20)\d{2}\b|"
    r"\b(?:end|start|beginning|middle)\s+of\b|\bMa(?:y|rch)\b",
    flags=_FLAGS,
)
# Phrases that always split a question into separately scoped periods.
_LANE_ONLY_CUE = re.compile(
    r"\bbefore\s+and\s+after\b|\bsince\s*(?:[?.!]|$)",
    flags=_FLAGS,
)
_NEGATION_BEFORE = re.compile(
    r"\b(?:not|ignoring|ignore|excluding|exclude|except|apart from|other than|rather than|"
    r"instead of|outside)\s+(?:just\s+|only\s+|for\s+|in\s+|of\s+|the\s+)*$",
    flags=_FLAGS,
)
_PARTICIPLE_BEFORE = re.compile(
    r"\b(?:introduced|passed|tabled|released|published|announced|held|elected|made|signed|"
    r"set|founded|established|promised|happened|occurred|began|started|ended)\s+"
    r"(?:in|on|during|back in)\s+$",
    flags=_FLAGS,
)
_DETERMINER_BEFORE = re.compile(
    r"(?:\b(?:the|a|an|his|her|their|its|this|that|our|your)|'s)\s+$",
    flags=_FLAGS,
)
# A word after a period that makes the period a modifier of a noun: "the 2024 gas review".
_CONTINUATION = re.compile(
    r"^\s+(?:[a-z][\w-]*)",
    flags=_FLAGS,
)
_NOT_A_NOUN = re.compile(
    r"^\s+(?:and|or|to|until|till|through|onward|onwards|on|about|in|on|for|from|with|"
    r"what|who|which|when|how|regarding|concerning|of|at|by|as|but|so|then|is|was|were|"
    r"did|do|does|has|have|had|speech|speeches|sitting|sittings)\b",
    flags=_FLAGS,
)
_SPEECH_WORDS = (
    r"(?:said|say|says|saying|spoke|speak|speaks|speaking|talked|talk|talking|argued|argue|"
    r"raised|raise|mentioned|mention|discussed|discuss|commented|comment|stated|state|"
    r"claimed|claim|been|debated|debate|asked|ask|written|wrote|suggested|suggest|noted)"
)
_RECENT_NOUNS = (
    r"(?:speech|speeches|remarks|comments|statements|debate|debates|contributions|days|"
    r"weeks|months|times|sittings|sitting|parliamentary|questions|interventions|"
    r"discussions|discussion)"
)
_EVENT_AFTER_CUE = re.compile(
    r"\b(?:since|after|before|following|prior to|until)\s+the\s+$",
    flags=_FLAGS,
)
_CORPUS_SLACK = timedelta(days=30)

# "from" alone usually means "during" ("speeches from March 2025"), so it opens a
# range only with "the start of" or a trailing "onward".
_START_CUE = re.compile(
    r"\b(?:since|after|starting(?: from)?|beginning|following)\s+"
    r"(?:the\s+(?:start|beginning)\s+of\s+)?$|\bfrom\s+the\s+(?:start|beginning)\s+of\s+$",
    flags=_FLAGS,
)
_AFTER_CUE = re.compile(r"\b(?:after|following)\s+(?:the\s+)?$", flags=_FLAGS)
_END_CUE = re.compile(
    r"\b(?:until|till|up to|up until|through|before|prior to|by)\s+"
    r"(?:the\s+(?:end|close)\s+of\s+)?$",
    flags=_FLAGS,
)
_BEFORE_CUE = re.compile(r"\b(?:before|prior to)\s+(?:the\s+)?$", flags=_FLAGS)
_START_OF = re.compile(r"\bthe\s+(?:start|beginning)\s+of\s+$", flags=_FLAGS)
_ONWARD_AFTER = re.compile(r"^\s*(?:onwards?|and later|and beyond)\b", flags=_FLAGS)
_RANGE_JOIN = re.compile(r"^\s*(?:and|to|until|till|through|-|\u2013)\s*$", flags=_FLAGS)
_RANGE_OPEN = re.compile(r"\b(?:between|from)\s*$", flags=_FLAGS)
_IF_CLAUSE = re.compile(r"\bif\b[^,?]*$", flags=_FLAGS)
_SENTENCE_END = re.compile(
    r"(?<!\b[A-Z][a-z]{2}\.)(?<!\bSept\.)(?<!\b(?:Mr|Ms|Dr|St)\.)(?<=[.!?])\s+(?=[A-Z])",
)


class _MatchLike(Protocol):
    """The parts of a regex match that period builders read."""

    def __getitem__(self, key: str, /) -> Any:  # noqa: ANN401 - mirrors re.Match.
        """Return a named group."""
        ...

    def span(self) -> tuple[int, int]:
        """Return where the expression was written."""
        ...


@dataclass(frozen=True)
class _Period:
    """One date expression found in a question, as an inclusive calendar span."""

    start: date
    end: date
    span: tuple[int, int]
    relative: bool = False
    kind: str = ""
    year_stated: bool = True
    month: int | None = None


class _Defer(Exception):  # noqa: N818 - control flow, not an error.
    """Signal that the rules cannot read this question's dates safely."""


class RuleBasedDateStrategy:
    """Extract an inclusive date range from explicit and relative date phrases.

    Defers to the fallback when the question names several separately scoped
    periods (those become evidence lanes), is a follow-up correction, or uses a
    period the rules cannot pin down, such as an unknown event or "mid-2025".
    Pass ``corpus_start`` to ignore periods that end well before the corpus
    begins, which describe the topic ("the 1975 dismissal") rather than when
    the speeches were given.
    """

    name = "rule_based_dates"
    fields = frozenset({"date_from", "date_to"})

    def __init__(self, *, corpus_start: date | None = None) -> None:
        """Accept the first date the corpus covers, when it is known."""
        self._corpus_start = corpus_start

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> Mapping[str, Any] | None:
        """Return date_from and date_to, or None when the question needs a fuller reading."""
        if context is not None:
            return None
        text = _focus_sentence(_QUOTED.sub(" ", _TITLE_YEAR.sub(r"\1", question)))
        text = _correct_month_spelling(text)
        if _LANE_ONLY_CUE.search(text):
            return None
        try:
            found, read_spans = _scan(text, reference_date)
            if _UNEXPLAINED_TIME.search(_mask(text, read_spans)):
                return None
            periods = [period for period in found if self._is_search_window(text, period, found)]
            if not periods:
                return {"date_from": None, "date_to": None}
            if len(periods) > 1 and _CHRONOLOGY_CUE.search(text):
                return None
            if len(periods) == 1:
                date_from, date_to = _bound_single(text, periods[0])
                return {"date_from": date_from, "date_to": date_to}
            if len(periods) == 2:
                joined = _as_range(text, *periods)
                if joined is not None:
                    return {"date_from": joined[0], "date_to": joined[1]}
        except _Defer:
            return None
        return None

    def lane_periods(
        self,
        question: str,
        *,
        reference_date: date,
    ) -> tuple[tuple[date | None, date | None], ...] | None:
        """Return the separately scoped periods of a chronology question, in order.

        "Between 2024 and 2026" with a change cue, "in July and later in October
        2025", "on 25 and 27 November 2025" and "before and after the 2025
        election" each give two periods; a period without a year takes the year of
        a later one that states it. Returns None when the question has fewer than
        two such periods, or when they form one range ("between March and May").
        """
        text = _focus_sentence(_QUOTED.sub(" ", _TITLE_YEAR.sub(r"\1", question)))
        text = _correct_month_spelling(text)
        try:
            found, _ = _scan(text, reference_date)
            periods = [period for period in found if self._is_search_window(text, period, found)]
        except _Defer:
            return None
        if re.search(r"\bbefore\s+and\s+after\b", text, flags=_FLAGS):
            events = [period for period in periods if period.kind == "event"]
            if len(events) == 1:
                day = events[0].start
                return ((None, day - timedelta(days=1)), (day, None))
            return None
        if len(periods) < 2 or any(
            period.relative and period.kind == "recent" for period in periods
        ):
            return None
        joined = all(
            first.span == second.span or _LANE_JOIN.match(text[first.span[1] : second.span[0]])
            for first, second in itertools.pairwise(periods)
        )
        if not _CHRONOLOGY_CUE.search(text) and not (
            joined and not _RANGE_OPEN.search(text[: periods[0].span[0]])
        ):
            return None
        periods = _share_stated_years(periods)
        return tuple((period.start, period.end) for period in periods)

    def _is_search_window(self, text: str, period: _Period, periods: list[_Period]) -> bool:
        """Drop periods that name the topic, are negated or hypothetical, or predate the corpus."""
        before = text[: period.span[0]]
        after = text[period.span[1] :]
        if _NEGATION_BEFORE.search(before) or _IF_CLAUSE.search(before):
            return False
        if _PARTICIPLE_BEFORE.search(before) and len(periods) > 1:
            return False
        if period.kind in {"rolling", "recent_adjective"} and re.match(r"^\s+of\b", after):
            return False
        if (
            period.kind not in {"recent", "rolling", "this_period", "today", "event"}
            and (
                _DETERMINER_BEFORE.search(before)
                or text[period.span[0] : period.span[1]].casefold().startswith("the ")
            )
            and _CONTINUATION.match(after)
            and not _NOT_A_NOUN.match(after)
        ):
            if _EVENT_AFTER_CUE.search(before):
                raise _Defer
            return False
        if self._corpus_start is not None:
            if period.end < self._corpus_start - _CORPUS_SLACK:
                return False
            if period.relative and period.start < self._corpus_start - timedelta(days=365):
                return False
        return True


_CUE_BEFORE_SPAN = re.compile(
    r"(?:\b(?:since|until|till|up until|up to|through|from|before|after|by|during|at|"
    r"towards|around|following|prior to)\s+)?(?:the\s+(?:start|beginning|end|middle|month|"
    r"year|week)\s+of\s+)?$",
    flags=_FLAGS,
)
_CUE_AFTER_SPAN = re.compile(r"^\s*(?:onwards?|and beyond)\b", flags=_FLAGS)


def _mask(text: str, spans: list[tuple[int, int]]) -> str:
    """Blank out every recognised date expression and its cue words."""
    chars = list(text)
    for span_start, span_end in spans:
        before = _CUE_BEFORE_SPAN.search(text[:span_start])
        start = before.start() if before else span_start
        after = _CUE_AFTER_SPAN.match(text[span_end:])
        end = span_end + (after.end() if after else 0)
        for index in range(start, end):
            chars[index] = " "
    for start, end in _IGNORED_SPANS(text):
        for index in range(start, end):
            chars[index] = " "
    return "".join(chars)


def _IGNORED_SPANS(text: str) -> list[tuple[int, int]]:  # noqa: N802
    """Find words the patterns read but discard, such as verb "may" and "most recent"."""
    return [match.span() for pattern in _DISCARDED for match in pattern.finditer(text)]


def _focus_sentence(text: str) -> str:
    """Keep the sentence that asks the question; earlier sentences are background."""
    sentences = [sentence for sentence in _SENTENCE_END.split(text.strip()) if sentence]
    if len(sentences) <= 1:
        return text
    questions = [sentence for sentence in sentences if sentence.rstrip().endswith("?")]
    return questions[-1] if questions else sentences[-1]


def _correct_month_spelling(text: str) -> str:
    """Fix a misspelled month name that is followed by a year, such as "Feburary 2025"."""

    def fix(match: re.Match[str]) -> str:
        word = match.group("word")
        if word.casefold() in _MONTHS:
            return match.group(0)
        close = get_close_matches(word.capitalize(), _FULL_MONTHS, n=1, cutoff=0.8)
        return match.group(0) if not close else close[0] + match.group("rest")

    return re.sub(r"\b(?P<word>[A-Za-z]{4,10})(?P<rest>,?\s+" + _YEAR + r")\b", fix, text)


_Builder = Callable[[re.Match[str], date], list[_Period]]


def _find_periods(text: str, reference_date: date) -> list[_Period]:
    """Locate every non-overlapping date expression, most specific patterns first."""
    return _scan(text, reference_date)[0]


def _scan(text: str, reference_date: date) -> tuple[list[_Period], list[tuple[int, int]]]:
    """Return the periods found and every span a pattern read, kept or discarded."""
    taken: list[tuple[int, int]] = []
    periods: list[_Period] = []
    for pattern, build in _PATTERNS:
        for match in pattern.finditer(text):
            span = match.span()
            if any(span[0] < end and start < span[1] for start, end in taken):
                continue
            found = build(match, reference_date)
            taken.append(span)
            periods.extend(found)
    return sorted(periods, key=lambda period: period.span[0]), taken


def _day(match: re.Match[str], reference: date) -> list[_Period]:
    """Read a single calendar day in any of its written forms."""
    groups = match.groupdict()
    if groups.get("iso_y"):
        year, month, day = int(groups["iso_y"]), int(groups["iso_m"]), int(groups["iso_d"])
        stated = True
    elif groups.get("dmy_y"):
        year, month, day = int(groups["dmy_y"]), int(groups["dmy_m"]), int(groups["dmy_d"])
        stated = True
    else:
        month = _month(groups["mon"])
        stated = groups.get("y") is not None
        year = _year(groups.get("y"), month, reference)
        day_text = groups["d"]
        day = int(day_text) if day_text.isdigit() else _ORDINAL_WORDS[_spaces(day_text)]
    value = _safe_date(year, month, day)
    if value is None:
        return []
    return [_Period(value, value, match.span(), kind="day", year_stated=stated, month=month)]


def _two_days(match: re.Match[str], reference: date) -> list[_Period]:
    """Read "25 and 27 November 2025" as two separate days."""
    month = _month(match["mon"])
    year = _year(match["y"], month, reference)
    days = [_safe_date(year, month, int(match[key])) for key in ("d1", "d2")]
    return [
        _Period(value, value, match.span(), kind="day", month=month)
        for value in days
        if value is not None
    ]


def _part_of_month(match: re.Match[str], reference: date) -> list[_Period]:
    """Read "early", "mid" or "late" October as days 1-10, 11-20 or 21 to the end."""
    month = _month(match["mon"])
    year = _year(match["y"], month, reference)
    last_day = calendar.monthrange(year, month)[1]
    first, last = {"early": (1, 10), "mid": (11, 20), "late": (21, last_day)}[
        match["part"].casefold()
    ]
    return [
        _Period(
            date(year, month, first),
            date(year, month, last),
            match.span(),
            year_stated=match["y"] is not None,
            month=month,
        ),
    ]


def _week_of_month(match: re.Match[str], reference: date) -> list[_Period]:
    """Read "the first week of January 2026" or "the last week of June"."""
    month = _month(match["mon"])
    year = _year(match["y"], month, reference)
    last_day = calendar.monthrange(year, month)[1]
    if match["which"].casefold() in {"last", "final"}:
        return [_Period(date(year, month, last_day - 6), date(year, month, last_day), match.span())]
    index = {"first": 0, "second": 1, "third": 2, "fourth": 3}[match["which"].casefold()]
    start = date(year, month, 1 + 7 * index)
    return [_Period(start, min(start + timedelta(days=6), _month_end(year, month)), match.span())]


def _month_period(match: re.Match[str], reference: date) -> list[_Period]:
    """Read a whole month, taking the latest year in which it has started when none is given."""
    month = _month(match["mon"])
    stated = match.groupdict().get("y") is not None
    year = _year(match.groupdict().get("y"), month, reference)
    return [
        _Period(
            date(year, month, 1),
            _month_end(year, month),
            match.span(),
            kind="month",
            year_stated=stated,
            month=month,
        ),
    ]


def _quarter(match: _MatchLike, _reference: date) -> list[_Period]:
    """Read "Q3 2025" or "the final quarter of 2025"."""
    year = int(match["y"])
    which = match["q"].casefold()
    index = {"first": 1, "second": 2, "third": 3, "fourth": 4, "final": 4, "last": 4}.get(which)
    quarter = index if index is not None else int(which)
    start = date(year, 3 * quarter - 2, 1)
    return [_Period(start, _month_end(year, 3 * quarter), match.span())]


def _half(match: _MatchLike, _reference: date) -> list[_Period]:
    """Read "the second half of 2025" or "H1 2026"."""
    year = int(match["y"])
    first = match["h"].casefold() in {"first", "1"}
    if first:
        return [_Period(date(year, 1, 1), date(year, 6, 30), match.span())]
    return [_Period(date(year, 7, 1), date(year, 12, 31), match.span())]


def _early_late_year(match: _MatchLike, _reference: date) -> list[_Period]:
    """Read "early 2025" as its first quarter and "late 2025" as its last; "mid" is too vague."""
    year = int(match["y"])
    part = match["part"].casefold()
    if part == "early":
        return [_Period(date(year, 1, 1), date(year, 3, 31), match.span())]
    if part == "late":
        return [_Period(date(year, 10, 1), date(year, 12, 31), match.span())]
    raise _Defer


def _season(match: re.Match[str], _reference: date) -> list[_Period]:
    """Read Australian seasons; a summer needs both years ("summer 2025-26") to be clear."""
    season = match["season"].casefold()
    year = int(match["y"])
    if season == "summer":
        if match["y2"] is None or (year + 1) % 100 != int(match["y2"]):
            raise _Defer
        return [_Period(date(year, 12, 1), _month_end(year + 1, 2), match.span())]
    first_month = {"autumn": 3, "fall": 3, "winter": 6, "spring": 9}[season]
    return [
        _Period(date(year, first_month, 1), _month_end(year, first_month + 2), match.span()),
    ]


def _financial_year(match: re.Match[str], _reference: date) -> list[_Period]:
    """Read "2025-26" as the Australian financial year, 1 July to 30 June."""
    start_year = int(match["y"])
    if (start_year + 1) % 100 != int(match["y2"]):
        return []
    return [_Period(date(start_year, 7, 1), date(start_year + 1, 6, 30), match.span())]


def _year_period(match: re.Match[str], reference: date) -> list[_Period]:
    """Read a whole calendar year, ignoring future years, which name targets."""
    year = int(match["y"])
    if year > reference.year:
        return []
    return [_Period(date(year, 1, 1), date(year, 12, 31), match.span(), kind="year")]


def _year_before_last(match: re.Match[str], reference: date) -> list[_Period]:
    """Read "the year before last" as the calendar year two years back."""
    year = reference.year - 2
    return [_Period(date(year, 1, 1), date(year, 12, 31), match.span(), relative=True)]


def _election(match: re.Match[str], reference: date) -> list[_Period]:
    """Anchor to a federal election: the latest one, or the one in the named year."""
    year = match["y"]
    held = [day for day in FEDERAL_ELECTIONS if day <= reference]
    if year is not None:
        held = [day for day in held if day.year == int(year)]
    if not held:
        raise _Defer
    day = held[-1]
    return [_Period(day, day, match.span(), kind="event")]


def _recent(match: re.Match[str], reference: date) -> list[_Period]:
    """Read "recently" and "lately" as the recent period, when they qualify the speaking."""
    start = reference - timedelta(days=RECENT_PERIOD_DAYS)
    return [_Period(start, reference, match.span(), relative=True, kind="recent")]


def _recently(match: re.Match[str], reference: date) -> list[_Period]:
    """Count "recently" only when it qualifies the speaking, not "recently arrived migrants"."""
    before = match.string[: match.start()]
    after = match.string[match.end() :]
    speaking_before = re.search(
        r"\b" + _SPEECH_WORDS + r"\b(?:\s+(?!about\b|on\b|of\b|for\b|regarding\b)\w+){0,4}\s*$",
        before,
        flags=_FLAGS,
    )
    speaking_after = re.match(r"^\s+" + _SPEECH_WORDS + r"\b", after, flags=_FLAGS)
    clause_end = re.match(r"^\s*(?:[?.!,;]|$)", after)
    if speaking_before or speaking_after or clause_end:
        return _recent(match, reference)
    return []


def _bare_month(match: re.Match[str], reference: date) -> list[_Period]:
    """Read a month without a year only after a preposition, so "may" stays a verb."""
    before = match.string[: match.start()]
    if not re.search(r"\b" + _PREPOSITION + r"\s+$", before, flags=_FLAGS):
        return []
    return _month_period(match, reference)


def _recent_adjective(match: re.Match[str], reference: date) -> list[_Period]:
    """Read "recent speeches" or "in recent weeks" as the recent period, not "recent floods"."""
    start = reference - timedelta(days=RECENT_PERIOD_DAYS)
    return [_Period(start, reference, match.span(), relative=True, kind="recent")]


def _rolling(match: re.Match[str], reference: date) -> list[_Period]:
    """Read "last month" as the previous calendar period and "past N months" as rolling."""
    span = match.span()
    unit = match["unit"].casefold().rstrip("s")
    count_text = match["n"]
    anchor = match["anchor"].casefold()
    rolling_article = match["the"] is not None and match["the"].casefold() != "the"
    calendar_period = count_text is None and (
        anchor == "previous" or (anchor == "last" and not rolling_article)
    )
    if calendar_period and unit in {"week", "month", "year"}:
        if unit == "week":
            this_monday = reference - timedelta(days=reference.weekday())
            start = this_monday - timedelta(days=7)
            end = start + timedelta(days=6)
        elif unit == "month":
            end = reference.replace(day=1) - timedelta(days=1)
            start = end.replace(day=1)
        else:
            start, end = date(reference.year - 1, 1, 1), date(reference.year - 1, 12, 31)
        return [_Period(start, end, span, relative=True, kind="rolling")]
    count = 1 if count_text is None else _count(count_text)
    days = {"day": 1, "week": 7, "fortnight": 14}.get(unit)
    if days is not None:
        start = reference - timedelta(days=days * count)
    else:
        months = {"month": 1, "quarter": 3, "year": 12, "decade": 120}[unit] * count
        start = _shift_months(reference, -months)
    return [_Period(start, reference, span, relative=True, kind="rolling")]


def _this_period(match: re.Match[str], reference: date) -> list[_Period]:
    """Read "this year" from 1 January, and "this past month" as a rolling month."""
    unit = match["unit"].casefold()
    if match["past"]:
        months = {"week": 0, "month": 1, "year": 12}[unit]
        start = (
            reference - timedelta(days=7)
            if unit == "week"
            else _shift_months(
                reference,
                -months,
            )
        )
    elif unit == "week":
        start = reference - timedelta(days=reference.weekday())
    elif unit == "month":
        start = reference.replace(day=1)
    else:
        start = date(reference.year, 1, 1)
    return [_Period(start, reference, match.span(), relative=True, kind="this_period")]


def _today(match: re.Match[str], reference: date) -> list[_Period]:
    """Read "today" and "yesterday"."""
    day = reference if match["word"].casefold() == "today" else reference - timedelta(days=1)
    return [_Period(day, day, match.span(), relative=True, kind="today")]


def _vague(_match: re.Match[str], _reference: date) -> list[_Period]:
    """Defer on periods the rules cannot pin down, such as "two years ago"."""
    raise _Defer


# Words the patterns recognise and deliberately read as no period.
_DISCARDED = (
    re.compile(r"\bmost\s+recent(?:ly)?\b|\blatest\b", flags=_FLAGS),
    re.compile(r"\bmay\b(?!\s+(?:19|20)\d{2})", flags=_FLAGS),
    re.compile(
        r"\bmarch(?:es|ed|ing)?\b(?!\s+(?:19|20)\d{2})(?=\s+(?:on|to|through|against))",
        flags=_FLAGS,
    ),
)

_PATTERNS: tuple[tuple[re.Pattern[str], _Builder], ...] = (
    (
        re.compile(
            r"\b(?:since|after|before|following|prior to|until)\s+the\s+"
            r"(?:(?:last|most recent|previous)\s+|(?:"
            + _MONTH
            + r"\s+)?(?P<y>"
            + _YEAR
            + r")\s+)?(?:federal\s+)?election\b",
            flags=_FLAGS,
        ),
        _election,
    ),
    (re.compile(r"\bthe\s+year\s+before\s+last\b", flags=_FLAGS), _year_before_last),
    (
        re.compile(
            r"\b(?:\d{1,2}|a|one|two|three|four|five|six|few|couple of)\s+"
            r"(?:days?|weeks?|months?|years?)\s+ago\b",
            flags=_FLAGS,
        ),
        _vague,
    ),
    (re.compile(r"\b(?P<iso_y>" + _YEAR + r")-(?P<iso_m>\d{2})-(?P<iso_d>\d{2})\b"), _day),
    (
        re.compile(r"\b(?P<dmy_d>\d{1,2})/(?P<dmy_m>\d{1,2})/(?P<dmy_y>" + _YEAR + r")\b"),
        _day,
    ),
    (
        re.compile(
            r"\b(?:the\s+)?(?P<which>first|second|third|fourth|last|final)\s+week\s+of\s+"
            r"(?P<mon>" + _MONTH + r")(?:,?\s+(?:of\s+)?(?P<y>" + _YEAR + r"))?",
            flags=_FLAGS,
        ),
        _week_of_month,
    ),
    (
        re.compile(
            r"\b(?P<part>early|mid|late)[- ](?P<mon>"
            + _MONTH
            + r")(?:,?\s+(?P<y>"
            + _YEAR
            + r"))?\b",
            flags=_FLAGS,
        ),
        _part_of_month,
    ),
    (
        re.compile(
            r"\b(?P<d1>\d{1,2})"
            + _ORDINAL_SUFFIX
            + r"\s+(?:and|&)\s+(?P<d2>\d{1,2})"
            + _ORDINAL_SUFFIX
            + r"\s+(?:of\s+)?(?P<mon>"
            + _MONTH
            + r")(?:,?\s+(?P<y>"
            + _YEAR
            + r"))?",
            flags=_FLAGS,
        ),
        _two_days,
    ),
    (
        re.compile(
            r"\b(?:the\s+)?(?P<d>\d{1,2}"
            + _ORDINAL_SUFFIX
            + r"|"
            + _ORDINAL_WORD
            + r")\s+(?:of\s+)?(?P<mon>"
            + _MONTH
            + r")(?:,?\s+(?P<y>"
            + _YEAR
            + r"))?\b",
            flags=_FLAGS,
        ),
        lambda match, reference: _day(_strip_suffix(match), reference),
    ),
    (
        re.compile(
            r"\b(?P<mon>"
            + _MONTH
            + r")\s+(?:the\s+)?(?P<d>\d{1,2}"
            + _ORDINAL_SUFFIX
            + r")(?:,?\s+(?P<y>"
            + _YEAR
            + r"))?\b",
            flags=_FLAGS,
        ),
        lambda match, reference: _day(_strip_suffix(match), reference),
    ),
    (
        re.compile(
            r"\b(?:Q(?P<qn>[1-4])\s+(?P<yq>" + _YEAR + r"))\b|\b(?:the\s+)?"
            r"(?P<qw>first|second|third|fourth|final|last)\s+quarter\s+of\s+(?P<yw>"
            + _YEAR
            + r")\b",
            flags=_FLAGS,
        ),
        lambda match, reference: _quarter(_QuarterMatch(match), reference),
    ),
    (
        re.compile(
            r"\b(?:the\s+)?(?P<h>first|second)\s+half\s+of\s+(?P<y>" + _YEAR + r")\b|"
            r"\bH(?P<hn>[12])\s+(?P<yn>" + _YEAR + r")\b",
            flags=_FLAGS,
        ),
        lambda match, reference: _half(_HalfMatch(match), reference),
    ),
    (
        re.compile(r"\b(?P<part>early|mid|late)[- ](?P<y>" + _YEAR + r")\b", flags=_FLAGS),
        _early_late_year,
    ),
    (
        re.compile(
            r"\b(?:at|towards|toward|around)\s+the\s+(?P<part>end|start|beginning)\s+of\s+"
            r"(?P<y>" + _YEAR + r")\b",
            flags=_FLAGS,
        ),
        lambda match, reference: _early_late_year(_EndOfYear(match), reference),
    ),
    (
        re.compile(
            r"\b(?P<m1>"
            + _MONTH
            + r")\s*[-\u2013]\s*(?P<m2>"
            + _MONTH
            + r"),?\s+(?P<y>"
            + _YEAR
            + r")\b",
            flags=_FLAGS,
        ),
        lambda match, reference: _month_span(match, reference),
    ),
    (
        re.compile(
            r"\b(?P<season>summer|autumn|fall|winter|spring)\s+(?:of\s+)?(?P<y>"
            + _YEAR
            + r")(?:[-\u2013/](?P<y2>\d{2}))?\b",
            flags=_FLAGS,
        ),
        _season,
    ),
    (
        re.compile(
            r"\b(?P<y>" + _YEAR + r")(?:[-\u2013/](?P<y2>\d{2}))?\s+"
            r"(?P<season>summer|autumn|fall|winter|spring)\b",
            flags=_FLAGS,
        ),
        _season,
    ),
    (
        re.compile(
            r"\b(?P<mon>" + _MONTH + r"),?\s+(?:of\s+)?(?P<y>" + _YEAR + r")\b",
            flags=_FLAGS,
        ),
        _month_period,
    ),
    # A bare month needs a preposition: "in October", never "march" or "may" alone.
    (re.compile(r"\b(?P<mon>" + _MONTH + r")(?![\w])", flags=_FLAGS), _bare_month),
    (
        re.compile(r"\b(?:FY\s?)?(?P<y>" + _YEAR + r")[-\u2013/](?P<y2>\d{2})\b", flags=_FLAGS),
        _financial_year,
    ),
    (re.compile(r"(?<![\w-])(?P<y>" + _YEAR + r")(?![\w-])"), _year_period),
    (re.compile(r"\b(?:lately|of late|these days)\b", flags=_FLAGS), _recent),
    (re.compile(r"(?<!most )\brecently\b", flags=_FLAGS), _recently),
    (
        re.compile(
            r"(?<!most )\brecent\s+" + _RECENT_NOUNS + r"\b",
            flags=_FLAGS,
        ),
        _recent_adjective,
    ),
    (
        re.compile(
            r"\b(?:(?P<the>the|over the|in the|within the|during the|for the)\s+)?"
            r"(?P<anchor>last|past|previous)\s+(?:(?P<n>"
            + _COUNT
            + r")\s+)?(?P<unit>"
            + _UNIT
            + r")\b",
            flags=_FLAGS,
        ),
        _rolling,
    ),
    (
        re.compile(r"\bthis\s+(?P<past>past\s+)?(?P<unit>week|month|year)\b", flags=_FLAGS),
        _this_period,
    ),
    (re.compile(r"\b(?P<word>today|yesterday)\b", flags=_FLAGS), _today),
)


class _EndOfYear:
    """Read "at the end of 2025" as late 2025 and "at the start of 2025" as early 2025."""

    def __init__(self, match: re.Match[str]) -> None:
        """Wrap an end-of-year match."""
        self._match = match

    def __getitem__(self, key: str) -> str:
        """Return the year, or the part of the year it names."""
        if key == "y":
            return self._match["y"]
        return "late" if self._match["part"].casefold() == "end" else "early"

    def span(self) -> tuple[int, int]:
        """Return where the phrase was written."""
        return self._match.span()


def _month_span(match: re.Match[str], _reference: date) -> list[_Period]:
    """Read "January-March 2025" as one span from the first month to the last."""
    year = int(match["y"])
    first, last = _month(match["m1"]), _month(match["m2"])
    if first > last:
        return []
    return [_Period(date(year, first, 1), _month_end(year, last), match.span())]


class _QuarterMatch:
    """Present either quarter spelling with the same group names."""

    def __init__(self, match: re.Match[str]) -> None:
        """Wrap a quarter match."""
        self._match = match

    def __getitem__(self, key: str) -> str:
        """Return the quarter number or word, or the year, from whichever form matched."""
        if key == "y":
            return self._match["yq"] or self._match["yw"]
        return self._match["qn"] or self._match["qw"]

    def span(self) -> tuple[int, int]:
        """Return where the quarter was written."""
        return self._match.span()


class _HalfMatch(_QuarterMatch):
    """Present either half-year spelling with the same group names."""

    def __getitem__(self, key: str) -> str:
        """Return the half or the year from whichever form matched."""
        if key == "y":
            return self._match["y"] or self._match["yn"]
        return self._match["h"] or self._match["hn"]


def _strip_suffix(match: re.Match[str]) -> re.Match[str]:
    """Leave day matches as they are; ordinal suffixes are removed when read."""
    return _DayMatch(match)  # type: ignore[return-value]


class _DayMatch:
    """Expose a day match with its ordinal suffix removed."""

    def __init__(self, match: re.Match[str]) -> None:
        """Wrap a day match."""
        self._match = match

    def groupdict(self) -> dict[str, str | None]:
        """Return the match groups with "3rd" read as "3"."""
        groups = self._match.groupdict()
        day = groups.get("d")
        if day is not None and day[:1].isdigit():
            groups["d"] = re.sub(r"\D", "", day)
        return groups

    def span(self) -> tuple[int, int]:
        """Return where the day was written."""
        return self._match.span()


def _bound_single(text: str, period: _Period) -> tuple[date | None, date | None]:
    """Turn one period into a range, opening it when "since" or "before" introduces it."""
    prefix = text[: period.span[0]]
    suffix = text[period.span[1] :]
    if period.relative:
        return period.start, period.end
    if period.kind == "event":
        if _BEFORE_CUE.search(_event_prefix(text, period)):
            return None, period.start - timedelta(days=1)
        if re.search(r"\b(?:after|following)\b", text[period.span[0] : period.span[1]], _FLAGS):
            return period.start + timedelta(days=1), None
        if re.search(r"\buntil\b", text[period.span[0] : period.span[1]], _FLAGS):
            return None, period.start
        return period.start, None
    if _AFTER_CUE.search(prefix):
        return period.end + timedelta(days=1), None
    if _START_CUE.search(prefix) or _ONWARD_AFTER.match(suffix):
        return period.start, None
    if _BEFORE_CUE.search(prefix):
        return None, period.start - timedelta(days=1)
    if _END_CUE.search(prefix):
        return None, period.end
    if _START_OF.search(prefix):
        return period.start, None
    return period.start, period.end


def _event_prefix(text: str, period: _Period) -> str:
    """Return the cue word that opens an event-anchored period, such as "before the"."""
    phrase = text[period.span[0] : period.span[1]]
    cue = re.match(r"\s*(\w+(?:\s+to)?)\s+the\b", phrase, _FLAGS)
    return (cue.group(1) + " ") if cue else ""


# What may separate two periods that are listed as separate lanes.
_LANE_JOIN = re.compile(
    r"^\s*,?\s*(?:and|and then|then|and later|and again|as well as)\s+(?:later\s+)?"
    r"(?:(?:in|on|during|at|about\s+[\w\s-]+?\s+in)\s+)?$",
    flags=_FLAGS,
)


def _share_stated_years(periods: list[_Period]) -> list[_Period]:
    """Give a month without a year the year of the next period that states one."""
    shared = []
    for index, period in enumerate(periods):
        later = next(
            (other for other in periods[index + 1 :] if other.year_stated),
            None,
        )
        if not period.year_stated and period.month is not None and later is not None:
            shift = later.start.year - period.start.year
            if shift:
                period = replace(
                    period,
                    start=_shift_year(period.start, shift),
                    end=_shift_year(period.end, shift),
                )
        shared.append(period)
    return shared


def _shift_year(day: date, years: int) -> date:
    """Move a date by whole years, keeping the last day of February valid."""
    year = day.year + years
    last = calendar.monthrange(year, day.month)[1]
    return date(year, day.month, min(day.day, last))


def _as_range(text: str, first: _Period, second: _Period) -> tuple[date, date] | None:
    """Join two periods written as the ends of one range, as in "between X and Y"."""
    if first.relative or second.relative:
        return None
    between = text[first.span[1] : second.span[0]]
    if not _RANGE_JOIN.match(between):
        return None
    joiner = between.strip().casefold()
    if joiner == "and" and not _RANGE_OPEN.search(text[: first.span[0]]):
        return None
    if not first.year_stated and second.year_stated and first.month is not None:
        first = replace(
            first,
            start=date(second.start.year, first.month, first.start.day),
        )
    if first.start > second.end:
        return None
    return first.start, second.end


def _month(name: str) -> int:
    """Return the month number for a full or abbreviated month name."""
    return _MONTHS[name.rstrip(".").casefold()]


def _year(year_text: str | None, month: int, reference: date) -> int:
    """Use the stated year, or the latest year in which that month has started."""
    if year_text is not None:
        return int(year_text)
    return reference.year if month <= reference.month else reference.year - 1


def _count(text: str) -> int:
    """Read a numeral or a number word such as "six" or "few"."""
    return int(text) if text.isdigit() else _NUMBER_WORDS[_spaces(text)]


def _spaces(text: str) -> str:
    """Normalise case and internal whitespace in a number or ordinal word."""
    return " ".join(text.casefold().split())


def _safe_date(year: int, month: int, day: int) -> date | None:
    """Build a date, or None when the numbers do not name a real calendar day."""
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _month_end(year: int, month: int) -> date:
    """Return the last day of a month."""
    return date(year, month, calendar.monthrange(year, month)[1])


def _shift_months(day: date, months: int) -> date:
    """Move a date by whole months, clamping to the end of shorter months."""
    index = day.year * 12 + day.month - 1 + months
    year, month = divmod(index, 12)
    month += 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))
