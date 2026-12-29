"""Ask the user to clarify a question the filters cannot be read from safely.

Three cases come up: a pronoun with nothing to refer to ("What did he say about
it?" with no page and no earlier request), a relative period that contradicts a
stated year ("last week in 2024"), and a bill described in words that fit more
than one title ("the bill to scrap net zero"). Ambiguous member names are not
asked about here: the speaker resolver already asks which member was meant.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date
from typing import Any

from ddd_policy_tracer.completion.filtering.catalog_names import (
    CatalogBillStrategy,
    CatalogSpeakerStrategy,
)
from ddd_policy_tracer.completion.filtering.metadata_filters import MetadataFilterContext
from ddd_policy_tracer.completion.page_context import PageContextPrompt

_FLAGS = re.IGNORECASE
_PERSON_PRONOUN = re.compile(r"\b(?P<pronoun>he|she|they|him|her|them|his|their)\b", flags=_FLAGS)
# Groups and question words that a pronoun can refer back to within the question.
_GROUP_REFERENT = re.compile(
    r"\b(?:members?|senators?|mps?|politicians|speakers|people|anyone|anybody|someone|who|"
    r"government|opposition|minister|ministers|parties|party|crossbench\w*|independents?|"
    r"greens|labor|liberals?|nationals|coalition|teals?|member for|senator for)\b",
    flags=_FLAGS,
)
_RELATIVE_IN_YEAR = re.compile(
    r"\b(?P<relative>(?:last|this|past|previous)\s+(?:week|fortnight|month)|yesterday|today|"
    r"recently|lately)\b[^?.;]*?\b(?:in|of|during)\s+(?P<year>(?:19|20)\d{2})\b",
    flags=_FLAGS,
)


class ClarificationStrategy:
    """Return a clarification question, or none when the filters can be read."""

    name = "rule_based_clarification"
    fields = frozenset({"clarification_question"})

    def __init__(self, speakers: CatalogSpeakerStrategy, bills: CatalogBillStrategy) -> None:
        """Use the catalogs to tell a named member or bill from an unresolved reference."""
        self._speakers = speakers
        self._bills = bills

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> Mapping[str, Any] | None:
        """Return the question to ask, or None to defer follow-ups."""
        if context is not None:
            return None
        text = question.replace("\u2019", "'")
        return {"clarification_question": self._ask(text, reference_date, page_context)}

    def _ask(
        self,
        text: str,
        reference_date: date,
        page_context: PageContextPrompt | None,
    ) -> str | None:
        """Find the first reason to ask, in the order a user would want it fixed."""
        pronoun = _PERSON_PRONOUN.search(text)
        if (
            pronoun is not None
            and page_context is None
            and not self._speakers.find_names(text[: pronoun.start()])
            and not _GROUP_REFERENT.search(text)
        ):
            return (
                f"Who do you mean by \u201c{pronoun['pronoun']}\u201d? "
                "Please name the member or members to search."
            )
        contradiction = _RELATIVE_IN_YEAR.search(text)
        if contradiction is not None and int(contradiction["year"]) != reference_date.year:
            relative = contradiction["relative"]
            return (
                f"Did you mean {relative} (relative to today), or a period in "
                f"{contradiction['year']}? Please give the dates to search."
            )
        candidates = self._bills.described_bills(text)
        if len(candidates) > 1:
            listed = "; ".join(candidates)
            return f"Which bill do you mean? Matching bills include: {listed}."
        return None
