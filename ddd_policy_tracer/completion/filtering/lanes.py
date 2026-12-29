"""Split comparison and chronology questions into evidence lanes, without a model.

A comparison of members ("How do Haines and Wilson differ on ...") becomes one
lane per member; a chronology ("changed between 2024 and 2026", "in July and
later in October 2025") becomes one lane per period. Speakers and dates that
apply to every lane stay at the top level, as the extraction contract asks.

Lanes decide what the top-level speakers and dates mean, so this strategy owns
those fields too. When a question has no lanes it hands them to the speaker and
date strategies it wraps, and passes on their deferrals field by field.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date, timedelta
from typing import Any

from ddd_policy_tracer.completion.filtering.catalog_names import (
    LANE_CUE,
    ROLE_REFERENCE,
    CatalogSpeakerStrategy,
    is_searched_speaker,
)
from ddd_policy_tracer.completion.filtering.composite_extractor import FieldExtractionStrategy
from ddd_policy_tracer.completion.filtering.metadata_filters import (
    EvidenceLaneExtraction,
    MetadataFilterContext,
)
from ddd_policy_tracer.completion.filtering.rule_based_dates import RuleBasedDateStrategy
from ddd_policy_tracer.completion.page_context import PageContextPrompt

_FLAGS = re.IGNORECASE
# "Compare Witty's description with Colbeck's criticism": the second member is
# named after a comparison word, which elsewhere would make them a mention.
_COMPARED_BEFORE = re.compile(r"\b(?:with|and|versus|vs\.?|to)\s+(?:what\s+)?$", flags=_FLAGS)
# "How do Kate Chaney and Zali Steggall characterise ...": each answers separately.
_HOW_DO_BEFORE = re.compile(r"\bhow\s+(?:do|does|did|have|has)\s+$", flags=_FLAGS)
_SINCE_ALONE = re.compile(r"\bsince\s*[?.!]?\s*$", flags=_FLAGS)
_LANE_FIELDS = frozenset({"speaker_names", "date_from", "date_to", "evidence_lanes"})


class EvidenceLaneStrategy:
    """Return evidence lanes, with the top-level speakers and dates that go with them."""

    name = "rule_based_lanes"
    fields = _LANE_FIELDS

    def __init__(
        self,
        speakers: CatalogSpeakerStrategy,
        dates: FieldExtractionStrategy,
        *,
        rules: RuleBasedDateStrategy | None = None,
    ) -> None:
        """Wrap the speaker and date strategies used when a question has no lanes."""
        self._speakers = speakers
        self._dates = dates
        self._rules = rules or RuleBasedDateStrategy()

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> Mapping[str, Any] | None:
        """Return lanes and top-level speakers and dates, leaving out what defers."""
        if context is not None:
            return None
        text = question.replace("\u2019", "'")
        lane_speakers = self._lane_speakers(text)
        if lane_speakers is not None:
            return self._speaker_lanes(text, lane_speakers, reference_date)
        answer: dict[str, Any] = {"evidence_lanes": ()}
        periods = self._rules.lane_periods(text, reference_date=reference_date)
        if periods is not None:
            answer["evidence_lanes"] = tuple(
                EvidenceLaneExtraction(name=_period_name(start, end), date_from=start, date_to=end)
                for start, end in periods
            )
            answer.update(date_from=None, date_to=None)
        else:
            dates = self._dates.extract(
                question,
                reference_date=reference_date,
                page_context=page_context,
            )
            if dates is not None:
                answer.update(dates)
        speakers = self._speakers.extract(
            question,
            reference_date=reference_date,
            page_context=page_context,
        )
        if speakers is not None:
            answer.update(speakers)
        return answer

    def _lane_speakers(self, text: str) -> list[tuple[int, int, str]] | None:
        """Return each compared member with where they are named, or None if no comparison."""
        if ROLE_REFERENCE.search(text):
            return None
        compared: dict[str, tuple[int, int, str]] = {}
        for match in self._speakers.find_names(text):
            before = text[: match.start]
            if is_searched_speaker(text, match.start, match.end) or _COMPARED_BEFORE.search(before):
                compared.setdefault(match.canonical, (match.start, match.end, match.canonical))
        if len(compared) < 2:
            return None
        ordered = sorted(compared.values())
        first, second = ordered[0], ordered[1]
        how_do = _HOW_DO_BEFORE.search(text[: first[0]]) and re.fullmatch(
            r"\s*(?:,|and)\s*",
            text[first[1] : second[0]],
        )
        if not LANE_CUE.search(text) and not how_do:
            return None
        return ordered

    def _speaker_lanes(
        self,
        text: str,
        speakers: list[tuple[int, int, str]],
        reference_date: date,
    ) -> Mapping[str, Any] | None:
        """Give each compared member a lane, with their own period when one is named."""
        bounds = [*(start for start, _end, _name in speakers[1:]), len(text)]
        segments = [
            text[(0 if index == 0 else speakers[index][0]) : bounds[index]]
            for index in range(len(speakers))
        ]
        periods: list[tuple[date | None, date | None] | None] = []
        for index, segment in enumerate(segments):
            if index and _SINCE_ALONE.search(segment) and periods and periods[-1]:
                end = periods[-1][1]
                periods.append((end + timedelta(days=1) if end else None, None))
                continue
            found = self._rules.extract(segment, reference_date=reference_date)
            if found is None:
                return None
            span = (found["date_from"], found["date_to"])
            periods.append(span if span != (None, None) else None)
        shared: tuple[date | None, date | None] = (None, None)
        if len(periods) > 1 and periods[-1] is not None and not any(periods[:-1]):
            shared, periods[-1] = periods[-1], None
        lanes = []
        for (_start, _end, name), period in zip(speakers, periods, strict=True):
            date_from, date_to = period or (None, None)
            label = name if period is None else f"{name}, {_period_name(date_from, date_to)}"
            lanes.append(
                EvidenceLaneExtraction(
                    name=label,
                    speaker_names=(name,),
                    date_from=date_from,
                    date_to=date_to,
                ),
            )
        return {
            "speaker_names": (),
            "date_from": shared[0],
            "date_to": shared[1],
            "evidence_lanes": tuple(lanes),
        }


def _period_name(start: date | None, end: date | None) -> str:
    """Name a lane by its period."""
    if start is None:
        return f"until {end.isoformat()}" if end else "any time"
    if end is None:
        return f"from {start.isoformat()}"
    if start == end:
        return start.isoformat()
    return f"{start.isoformat()} to {end.isoformat()}"
