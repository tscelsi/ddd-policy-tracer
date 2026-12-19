"""Extract a question's date range with deterministic rules instead of a language model."""

from __future__ import annotations

import calendar
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from ddd_policy_tracer.completion.filtering.metadata_filters import MetadataFilterContext
from ddd_policy_tracer.completion.page_context import PageContextPrompt

RECENT_PERIOD_DAYS = 90
"""How far back "recently" and "lately" reach from the reference date."""

_MONTHS = {
    name.casefold(): number
    for number in range(1, 13)
    for name in (calendar.month_name[number], calendar.month_abbr[number])
}
_MONTHS["sept"] = 9
_MONTH = (
    r"(?:January|February|March|April|May|June|July|August|September|October|November|"
    r"December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)\.?"
)
_YEAR = r"(?:19|20)\d{2}"
_ORDINAL = r"(?:st|nd|rd|th)?"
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
    "few": 3,
    "couple of": 2,
}
_COUNT = (
    r"(?:\d{1,3}|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|few|couple of)"
)
_UNIT = r"(?:day|week|fortnight|month|year)s?"

# Bill and Act titles end in a year that names the bill, not a period to search.
_TITLE_YEAR = re.compile(r"\b(Bill|Act)\s+(?:\(No\.\s*\d+\)\s+)?" + _YEAR + r"\b")
# Several separately scoped periods belong to evidence lanes, not one top-level range.
_CHRONOLOGY_CUE = re.compile(
    r"\b(?:chang\w*|shift\w*|evolv\w*|compar\w*|contrast\w*|versus|vs\.?|over time|"
    r"and later|later in|then in|differ\w*)\b",
    flags=re.IGNORECASE,
)

_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("iso_day", re.compile(r"\b(?P<y>" + _YEAR + r")-(?P<m>\d{2})-(?P<d>\d{2})\b")),
    ("slash_day", re.compile(r"\b(?P<d>\d{1,2})/(?P<m>\d{1,2})/(?P<y>" + _YEAR + r")\b")),
    (
        "part_month",
        re.compile(
            r"\b(?P<part>early|mid|late)[- ](?P<mon>"
            + _MONTH
            + r")(?:,?\s+(?P<y>"
            + _YEAR
            + r"))?",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "two_days",
        re.compile(
            r"\b(?P<d1>\d{1,2})"
            + _ORDINAL
            + r"\s+(?:and|&)\s+(?P<d2>\d{1,2})"
            + _ORDINAL
            + r"\s+(?:of\s+)?(?P<mon>"
            + _MONTH
            + r")(?:,?\s+(?P<y>"
            + _YEAR
            + r"))?",
        ),
    ),
    (
        "day_month",
        re.compile(
            r"\b(?P<d>\d{1,2})"
            + _ORDINAL
            + r"\s+(?:of\s+)?(?P<mon>"
            + _MONTH
            + r")(?:,?\s+(?P<y>"
            + _YEAR
            + r"))?",
        ),
    ),
    (
        "month_day",
        re.compile(
            r"\b(?P<mon>"
            + _MONTH
            + r")\s+(?P<d>\d{1,2})"
            + _ORDINAL
            + r"(?:,?\s+(?P<y>"
            + _YEAR
            + r"))?\b",
        ),
    ),
    ("month_year", re.compile(r"\b(?P<mon>" + _MONTH + r"),?\s+(?P<y>" + _YEAR + r")\b")),
    # A bare "May" is usually the verb, so only a preposition makes it a month.
    (
        "month",
        re.compile(
            r"(?:\b(?:in|during|since|from|until|till|before|after|between|and|to|of|through)\s+)"
            r"(?P<mon>May)\b|\b(?P<mon2>(?!May\b)" + _MONTH + r")(?![\w])",
        ),
    ),
    (
        "financial_year",
        re.compile(r"\b(?P<y>" + _YEAR + r")[-\u2013/](?P<y2>\d{2})\b"),
    ),
    ("year", re.compile(r"(?<![\w-])(?P<y>" + _YEAR + r")(?![\w-])")),
    (
        "recent",
        re.compile(
            r"(?<!most )\brecent(?:ly)?\b(?!\s+speech\b)|\blately\b|\bof late\b|\bthese days\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "rolling",
        re.compile(
            r"\b(?:(?P<the>the|over the|in the|within the|during the)\s+)?"
            r"(?P<anchor>last|past|previous)\s+"
            r"(?:(?P<n>" + _COUNT + r")\s+)?(?P<unit>" + _UNIT + r")\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "this_period",
        re.compile(r"\bthis\s+(?P<unit>week|month|year)\b", flags=re.IGNORECASE),
    ),
    ("today", re.compile(r"\b(?P<word>today|yesterday)\b", flags=re.IGNORECASE)),
)

_START_CUE = re.compile(r"\b(?:since|from|after|starting|beginning)\s*$", flags=re.IGNORECASE)
_AFTER_CUE = re.compile(r"\bafter\s*$", flags=re.IGNORECASE)
_END_CUE = re.compile(r"\b(?:until|till|up to|through|before|prior to)\s*$", flags=re.IGNORECASE)
_BEFORE_CUE = re.compile(r"\b(?:before|prior to)\s*$", flags=re.IGNORECASE)
_RANGE_JOIN = re.compile(r"^\s*(?:and|to|until|till|through|-|\u2013)\s*$", flags=re.IGNORECASE)
_RANGE_OPEN = re.compile(r"\b(?:between|from)\s*$", flags=re.IGNORECASE)


@dataclass(frozen=True)
class _Period:
    """One date expression found in a question, as an inclusive calendar span."""

    start: date
    end: date
    span: tuple[int, int]
    relative: bool = False


class RuleBasedDateStrategy:
    """Extract an inclusive date range from explicit and relative date phrases.

    Defers to the fallback when the question names several separately scoped
    periods, such as a chronology or comparison, because those become evidence
    lanes rather than one top-level range.
    """

    name = "rule_based_dates"
    fields = frozenset({"date_from", "date_to"})

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> Mapping[str, Any] | None:
        """Return date_from and date_to, or None when the question needs a lane-aware reading."""
        if context is not None:
            return None
        text = _TITLE_YEAR.sub(r"\1", question)
        periods = _find_periods(text, reference_date)
        if not periods:
            return {"date_from": None, "date_to": None}
        if _CHRONOLOGY_CUE.search(text) and len(periods) > 1:
            return None
        if len(periods) == 1:
            date_from, date_to = _bound_single(text, periods[0])
            return {"date_from": date_from, "date_to": date_to}
        if len(periods) == 2 and _is_range(text, *periods):
            return {"date_from": periods[0].start, "date_to": periods[1].end}
        return None


def _find_periods(text: str, reference_date: date) -> list[_Period]:
    """Locate every non-overlapping date expression, most specific patterns first."""
    taken: list[tuple[int, int]] = []
    periods: list[_Period] = []
    for kind, pattern in _PATTERNS:
        for match in pattern.finditer(text):
            span = match.span()
            if any(span[0] < end and start < span[1] for start, end in taken):
                continue
            found = _to_periods(kind, match, reference_date)
            if found is None:
                continue
            taken.append(span)
            periods.extend(found)
    return sorted(periods, key=lambda period: period.span[0])


def _to_periods(
    kind: str,
    match: re.Match[str],
    reference: date,
) -> list[_Period] | None:
    """Convert one matched expression to calendar spans, or None when it is not a filter."""
    span = match.span()
    groups = match.groupdict()
    if kind in {"iso_day", "slash_day"}:
        day = _safe_date(int(groups["y"]), int(groups["m"]), int(groups["d"]))
        return None if day is None or day > reference else [_Period(day, day, span)]
    if kind in {"day_month", "month_day"}:
        month = _month(groups["mon"])
        year = _year(groups["y"], month, reference)
        day = _safe_date(year, month, int(groups["d"]))
        return None if day is None else [_Period(day, day, span)]
    if kind == "two_days":
        month = _month(groups["mon"])
        year = _year(groups["y"], month, reference)
        days = [_safe_date(year, month, int(groups[key])) for key in ("d1", "d2")]
        if any(day is None for day in days):
            return None
        return [_Period(day, day, span) for day in days if day is not None]
    if kind == "part_month":
        month = _month(groups["mon"])
        year = _year(groups["y"], month, reference)
        last_day = calendar.monthrange(year, month)[1]
        first, last = {"early": (1, 10), "mid": (11, 20), "late": (21, last_day)}[
            groups["part"].casefold()
        ]
        return [_Period(date(year, month, first), date(year, month, last), span)]
    if kind in {"month_year", "month"}:
        month = _month(groups.get("mon") or groups["mon2"])
        year = _year(groups.get("y"), month, reference)
        return [_Period(date(year, month, 1), _month_end(year, month), span)]
    if kind == "financial_year":
        start_year = int(groups["y"])
        if (start_year + 1) % 100 != int(groups["y2"]):
            return None
        return [_Period(date(start_year, 7, 1), date(start_year + 1, 6, 30), span)]
    if kind == "year":
        year = int(groups["y"])
        if year > reference.year:
            return None
        return [_Period(date(year, 1, 1), date(year, 12, 31), span)]
    if kind == "recent":
        start = reference - timedelta(days=RECENT_PERIOD_DAYS)
        return [_Period(start, reference, span, relative=True)]
    if kind == "rolling":
        return [_rolling(groups, reference, span)]
    if kind == "this_period":
        unit = groups["unit"].casefold()
        if unit == "week":
            start = reference - timedelta(days=reference.weekday())
        elif unit == "month":
            start = reference.replace(day=1)
        else:
            start = date(reference.year, 1, 1)
        return [_Period(start, reference, span, relative=True)]
    if kind == "today":
        day = reference if groups["word"].casefold() == "today" else reference - timedelta(days=1)
        return [_Period(day, day, span, relative=True)]
    return None


def _rolling(groups: dict[str, str | None], reference: date, span: tuple[int, int]) -> _Period:
    """Read "last month" as the previous calendar period and "past N months" as rolling."""
    unit = (groups["unit"] or "").casefold().rstrip("s")
    count_text = groups["n"]
    calendar_period = (
        count_text is None
        and groups["the"] is None
        and ((groups["anchor"] or "").casefold() in {"last", "previous"})
    )
    if calendar_period and unit in {"week", "month", "year"}:
        if unit == "week":
            this_monday = reference - timedelta(days=reference.weekday())
            start = this_monday - timedelta(days=7)
            return _Period(start, start + timedelta(days=6), span, relative=True)
        if unit == "month":
            end = reference.replace(day=1) - timedelta(days=1)
            return _Period(end.replace(day=1), end, span, relative=True)
        year = reference.year - 1
        return _Period(date(year, 1, 1), date(year, 12, 31), span, relative=True)
    count = 1 if count_text is None else _count(count_text)
    if unit == "day":
        start = reference - timedelta(days=count)
    elif unit == "week":
        start = reference - timedelta(weeks=count)
    elif unit == "fortnight":
        start = reference - timedelta(weeks=2 * count)
    elif unit == "month":
        start = _shift_months(reference, -count)
    else:
        start = _shift_months(reference, -12 * count)
    return _Period(start, reference, span, relative=True)


def _bound_single(text: str, period: _Period) -> tuple[date | None, date | None]:
    """Turn one period into a range, opening it when "since" or "before" introduces it."""
    prefix = text[: period.span[0]]
    if period.relative:
        return period.start, period.end
    if _AFTER_CUE.search(prefix):
        return period.end + timedelta(days=1), None
    if _START_CUE.search(prefix):
        return period.start, None
    if _BEFORE_CUE.search(prefix):
        return None, period.start - timedelta(days=1)
    if _END_CUE.search(prefix):
        return None, period.end
    return period.start, period.end


def _is_range(text: str, first: _Period, second: _Period) -> bool:
    """Report whether two periods are the ends of one range, as in "between X and Y"."""
    if first.relative or second.relative or first.start > second.end:
        return False
    between = text[first.span[1] : second.span[0]]
    if not _RANGE_JOIN.match(between):
        return False
    joiner = between.strip().casefold()
    return joiner != "and" or bool(_RANGE_OPEN.search(text[: first.span[0]]))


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
    return int(text) if text.isdigit() else _NUMBER_WORDS[text.casefold()]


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
