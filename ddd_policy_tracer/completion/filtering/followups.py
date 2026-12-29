"""Apply a follow-up correction or clarification answer to the earlier filters.

A follow-up arrives with the filters the last answer used and either a
correction ("Actually, I meant Rick Wilson", "Forget the dates", "Go back one
more month as well") or the user's answer to a clarification question. The
earlier filters are the baseline: a correction replaces, adds to or drops one
dimension and leaves the rest alone, and a clarification answer settles the
part of the question it was asked about.

The correction is read with the same catalog and date rules as a question.
When it changes nothing they recognise, the optional fallback extractor (the
LLM) reads the whole follow-up instead.
"""

from __future__ import annotations

import calendar
import re
from datetime import date, timedelta
from typing import Any

from ddd_policy_tracer.completion.filtering.catalog_names import (
    CatalogBillStrategy,
    CatalogSpeakerStrategy,
)
from ddd_policy_tracer.completion.filtering.metadata_filter_extractor import (
    AbstractMetadataFilterExtractor,
)
from ddd_policy_tracer.completion.filtering.metadata_filters import (
    MetadataFilterContext,
    MetadataFilterExtraction,
)
from ddd_policy_tracer.completion.filtering.rule_based_dates import RuleBasedDateStrategy
from ddd_policy_tracer.completion.filtering.rule_based_roles import UnsupportedFilterStrategy
from ddd_policy_tracer.completion.page_context import PageContextPrompt

_FLAGS = re.IGNORECASE
_DROP = re.compile(
    r"\b(?:drop|remove|forget|ignore|clear|lose|without|no|never ?mind)\b(?:\s+(?:about|the|any|"
    r"that|those|this))*\s+(?P<what>speakers?|him|her|them|member|members|person|people|names?|"
    r"dates?|date range|period|time ?frame|times?|years?|months?|bills?|legislation)\b",
    flags=_FLAGS,
)
_ADD = re.compile(r"\b(?:too|also|as well|add|plus|include|and)\b", flags=_FLAGS)
_NEGATED = re.compile(r"\b(?:not|instead of|rather than)\s+$", flags=_FLAGS)
_EXTEND_BACK = re.compile(
    r"\b(?:go|going|extend(?:\s+it)?|reach)\s+back\s+(?:by\s+)?(?P<count>one|a|an|two|three|\d+)"
    r"\s+(?:more\s+)?(?P<unit>day|week|month|year)s?\b",
    flags=_FLAGS,
)
_COUNTS = {"one": 1, "a": 1, "an": 1, "two": 2, "three": 3}
_DIMENSIONS = {
    "speaker": "speakers",
    "him": "speakers",
    "her": "speakers",
    "them": "speakers",
    "member": "speakers",
    "person": "speakers",
    "people": "speakers",
    "name": "speakers",
    "date": "dates",
    "period": "dates",
    "time": "dates",
    "year": "dates",
    "month": "dates",
    "bill": "bills",
    "legislation": "bills",
}


class FollowUpExtractor(AbstractMetadataFilterExtractor):
    """Read first questions with the wrapped extractor, and follow-ups against their baseline."""

    def __init__(
        self,
        extractor: AbstractMetadataFilterExtractor,
        speakers: CatalogSpeakerStrategy,
        bills: CatalogBillStrategy,
        *,
        dates: RuleBasedDateStrategy | None = None,
        unsupported: UnsupportedFilterStrategy | None = None,
        fallback: AbstractMetadataFilterExtractor | None = None,
    ) -> None:
        """Wrap the first-question extractor and the rules used to read corrections."""
        self._extractor = extractor
        self._speakers = speakers
        self._bills = bills
        self._dates = dates or RuleBasedDateStrategy()
        self._unsupported = unsupported or UnsupportedFilterStrategy()
        self._fallback = fallback

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> MetadataFilterExtraction:
        """Return the complete filters for a question or a follow-up."""
        reading = self._extractor.extract(
            question,
            reference_date=reference_date,
            page_context=page_context,
        )
        if context is None:
            return reading
        values = reading.model_dump()
        applied = context.applied_filters
        if applied is not None:
            values.update(
                speaker_names=tuple(value.name for value in applied.speakers),
                bill_names=tuple(value.name for value in applied.bills),
                date_from=applied.date_from,
                date_to=applied.date_to,
            )
        changed = False
        for exchange in context.clarification_history:
            changed |= self._apply_answer(values, exchange.answer, reference_date)
        if context.correction is not None:
            changed |= self._apply_correction(values, context.correction, reference_date)
        if not changed and self._fallback is not None:
            return self._fallback.extract(
                question,
                reference_date=reference_date,
                context=context,
                page_context=page_context,
            )
        values["clarification_question"] = None
        return MetadataFilterExtraction.model_validate(values)

    def _apply_answer(self, values: dict[str, Any], answer: str, reference_date: date) -> bool:
        """Settle what a clarification asked: the members, bill or dates the answer names."""
        changed = False
        named = self._named_speakers(answer, reference_date)
        if named:
            kept = [
                name
                for name in values["speaker_names"]
                if not any(_share_name(name, other) for other in named)
            ]
            values["speaker_names"] = tuple(dict.fromkeys([*kept, *named]))
            changed = True
        bills = self._named_bills(answer, reference_date)
        if bills:
            values["bill_names"] = bills
            changed = True
        dates = self._dates.extract(answer, reference_date=reference_date)
        if dates and (dates["date_from"] or dates["date_to"]):
            values.update(dates)
            changed = True
        return changed

    def _apply_correction(
        self,
        values: dict[str, Any],
        correction: str,
        reference_date: date,
    ) -> bool:
        """Replace, add to or drop the dimensions a correction names."""
        text = correction.replace("\u2019", "'")
        changed = False
        for match in _DROP.finditer(text):
            dimension = _DIMENSIONS[re.sub(r"s$", "", match["what"].casefold().split()[0])]
            if dimension == "speakers":
                values["speaker_names"] = ()
            elif dimension == "bills":
                values["bill_names"] = ()
            else:
                values.update(date_from=None, date_to=None)
            changed = True
        adding = _ADD.search(text) is not None
        named = self._named_speakers(text, reference_date)
        if named:
            current = () if not adding else values["speaker_names"]
            values["speaker_names"] = tuple(dict.fromkeys([*current, *named]))
            changed = True
        bills = self._named_bills(text, reference_date)
        if bills:
            current = () if not adding else values["bill_names"]
            values["bill_names"] = tuple(dict.fromkeys([*current, *bills]))
            changed = True
        if extended := _extend_back(text, values["date_from"]):
            values["date_from"] = extended
            changed = True
        else:
            dates = self._dates.extract(text, reference_date=reference_date)
            if dates and (dates["date_from"] or dates["date_to"]):
                values.update(dates)
                changed = True
        unsupported = self._unsupported.extract(text, reference_date=reference_date)
        if unsupported and unsupported["unsupported_filters"]:
            values["unsupported_filters"] = tuple(
                dict.fromkeys(
                    [*values["unsupported_filters"], *unsupported["unsupported_filters"]],
                ),
            )
            changed = True
        return changed

    def _named_speakers(self, text: str, reference_date: date) -> tuple[str, ...]:
        """Return the members a short answer or correction names, skipping negated ones."""
        described = self._speakers.described_members(text, reference_date) or []
        named = [
            match.canonical
            for match in self._speakers.find_names(text)
            if not _NEGATED.search(text[: match.start])
        ]
        return tuple(dict.fromkeys([*described, *named]))

    def _named_bills(self, text: str, reference_date: date) -> tuple[str, ...]:
        """Return the bills a short answer or correction names."""
        result = self._bills.extract(text, reference_date=reference_date)
        return tuple(result["bill_names"]) if result else ()


def _share_name(first: str, second: str) -> bool:
    """Report whether two member names share a surname, as "Wilson" and "Rick Wilson" do."""
    return first.split()[-1].casefold() == second.split()[-1].casefold()


def _extend_back(text: str, date_from: date | None) -> date | None:
    """Move the start of the range back by the period a correction names, if it names one."""
    match = _EXTEND_BACK.search(text)
    if match is None or date_from is None:
        return None
    count = match["count"].casefold()
    number = int(count) if count.isdigit() else _COUNTS[count]
    unit = match["unit"].casefold()
    if unit == "day":
        return date_from - timedelta(days=number)
    if unit == "week":
        return date_from - timedelta(weeks=number)
    months = number * (12 if unit == "year" else 1)
    year, month = divmod(date_from.month - 1 - months, 12)
    year += date_from.year
    month += 1
    return date(year, month, min(date_from.day, calendar.monthrange(year, month)[1]))
