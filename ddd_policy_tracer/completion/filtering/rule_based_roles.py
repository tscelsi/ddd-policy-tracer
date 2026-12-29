"""Rule-based strategies for unsupported filters, document references and page roles.

These are the filters a question states in a few recognisable ways, so a small
set of patterns covers them:

- Unsupported filters stop the request with a message, so they need high
  precision: a group only counts when it is who spoke ("What did Labor members
  say"), or a house or debate only when it is where they spoke ("in the Senate",
  "in Question Time"). A topic that names a party or chamber ("the Liberal
  Party's policy", "the Senate inquiry into prices") is not a filter.
- Source and seed speeches: "in/from X's speech on Y" scopes the evidence to that
  speech; "similar to X's speech" uses it as a starting point.
- Page and passage roles, when the question is asked from a page: deictic words
  ("this speech", "she", "it") make the page the scope; "like this", "who else"
  make it a seed; a question about a named member or bill with neither leaves it
  unused.

Every strategy defers follow-ups, whose filters depend on the earlier request.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date
from typing import Any

from ddd_policy_tracer.completion.filtering.metadata_filters import MetadataFilterContext
from ddd_policy_tracer.completion.page_context import PageContextPrompt

_FLAGS = re.IGNORECASE

# A party word in "Leader of the Opposition" or before "leader" or "whip" names one
# person's office, not a party.
_PARTY = (
    r"(?<!leader of the )(?<!leader of )(?:labor|liberals?|coalition|nationals?|national party|"
    r"liberal party|greens?|one nation|lnp|government|opposition|katter's australian party)"
    r"(?!\s+(?:leader|whip|spokes\w+|minister|senator for))"
)
_GROUPING = r"(?:teals?|teal independents|crossbench(?:ers?)?|independents|minor part(?:y|ies))"
_ROLE = (
    r"(?:backbench(?:ers?)?|frontbench(?:ers?)?|ministers|shadow ministers|whips?|"
    r"party leaders|assistant ministers)"
)
_HOUSE_MEMBERS = r"(?:senators|members of the house(?: of representatives)?|lower house mps)"
_GROUP_NOUN = r"(?:members?|mps?|senators?|politicians|representatives|speakers)"
_SPEECH_VERB = (
    r"(?:say|said|says|argue|argued|speak|spoke|spoken|raise|raised|ask|asked|claim|claimed|"
    r"think|thought|state|stated|describe|described|talk|talked|mention|mentioned|"
    r"oppose|opposed|support|supported|respond|responded|vote|voted|criticis\w*|warn\w*)"
)
# The grammatical subject of "What did/have/has <subject> say", "How did <subject> argue".
_SUBJECT = re.compile(
    r"\b(?:what|how|why|when|did|have|has|do|does)\s+(?:did|have|has|do|does\s+)?\s*"
    r"(?P<subject>[^?.,;]+?)\s+(?:(?:ever|really|actually|recently|lately|previously|also|"
    r"publicly|explicitly|specifically|generally)\s+)?" + _SPEECH_VERB + r"\b",
    flags=_FLAGS,
)
# "Which Labor members said", "Show speeches by the Greens", "from Nationals senators".
_GROUP_AS_SPEAKER = re.compile(
    r"\b(?:which|any|by|from|among)\s+(?:the\s+)?(?P<subject>(?:[\w'-]+\s+){0,3}?"
    r"(?:" + _PARTY + "|" + _GROUPING + "|" + _ROLE + "|" + _HOUSE_MEMBERS + r")"
    r"(?:\s+" + _GROUP_NOUN + r")?)\b",
    flags=_FLAGS,
)
_SENATE_PLACE = (
    r"(?:the\s+)?(?:senate|upper house|lower house|house of representatives|house|"
    r"federation chamber|main chamber|chamber)"
)
_HOUSE_PLACE = re.compile(
    r"\b(?:in|from|on the floor of)\s+" + _SENATE_PLACE + r"\b(?!\s+(?:inquiry|inquiries|"
    r"committee|committees|report|estimates|reform|vote on|bill))",
    flags=_FLAGS,
)
# "Senate speeches", "House of Representatives debates": a house used as a qualifier.
_HOUSE_QUALIFIER = re.compile(
    r"\b(?:senate|house of representatives|lower house|upper house)\s+(?:speeches|debates?|"
    r"contributions|members|remarks)\b",
    flags=_FLAGS,
)
_DEBATE_CATEGORY = re.compile(
    r"\b(?:in|during|from|at)\s+(?:the\s+)?(?:senate\s+)?(?:question time|estimates|"
    r"adjournment(?: debate)?s?|matters? of public importance|mpis?|private members' business|"
    r"members' statements|senators' statements|grievance debates?|budget estimates|"
    r"committee hearings?)\b|\b(?:question time|matters? of public importance|adjournment "
    r"debates?|senate estimates|private members' business)\b(?!\s+(?:reform|changes))",
    flags=_FLAGS,
)
_ELECTORATE = re.compile(r"\b(?:the\s+)?member for [A-Z][\w'-]+", flags=re.NOFLAG)
_EXCLUSION = re.compile(
    r"\b(?i:apart from|other than|except(?: for)?|excluding|besides|not counting)\s+"
    r"(?:senator\s+|minister\s+|mr\s+|ms\s+|mrs\s+|dr\s+)?[A-Z][\w'-]+",
)
_PARTY_WORD = re.compile(r"\b" + _PARTY + r"\b", flags=_FLAGS)
_GROUPING_WORD = re.compile(r"\b" + _GROUPING + r"\b", flags=_FLAGS)
_ROLE_WORD = re.compile(r"\b" + _ROLE + r"\b", flags=_FLAGS)
_HOUSE_WORD = re.compile(
    r"\b(?:senators|senate|house of representatives|the house|upper house|lower house)\b",
    flags=_FLAGS,
)
# A possessive or "about/on" before a group makes it the topic, not the speaker.
# "the senator for the ACT who sits on the crossbench" describes one member.
_ONE_MEMBER = re.compile(
    r"^(?:the\s+)?(?:senator|member|minister|mp|treasurer|prime minister|deputy \w+|"
    r"shadow (?:minister|treasurer|attorney-general))\b",
    flags=_FLAGS,
)
_TOPIC_OF = re.compile(r"\b(?:about|on|of|regarding|against|towards?|into|leaving|joining)\s+$")


class UnsupportedFilterStrategy:
    """Find constraints the index cannot apply: party, house, debate type, role, grouping."""

    name = "rule_based_unsupported"
    fields = frozenset({"unsupported_filters"})

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> Mapping[str, Any] | None:
        """Return the unsupported constraints, or None for follow-ups."""
        if context is not None:
            return None
        text = question.replace("\u2019", "'")
        found: dict[str, str] = {}
        for subject in _speaker_subjects(text):
            if not _ONE_MEMBER.match(subject):
                _classify_group(subject, found)
        for kind, pattern in (
            ("house", _HOUSE_PLACE),
            ("house", _HOUSE_QUALIFIER),
            ("debate_category", _DEBATE_CATEGORY),
            ("electorate", _ELECTORATE),
            ("speaker_exclusion", _EXCLUSION),
        ):
            if found_match := pattern.search(text):
                found.setdefault(kind, found_match.group(0).strip())
        return {
            "unsupported_filters": tuple(f"{kind} ({words})" for kind, words in found.items()),
        }


def _speaker_subjects(text: str) -> list[str]:
    """Return the phrases that name who spoke."""
    subjects = []
    for pattern in (_SUBJECT, _GROUP_AS_SPEAKER):
        for match in pattern.finditer(text):
            start = match.start("subject")
            if _TOPIC_OF.search(text[:start]) or (
                re.match(r"[\w\s]*'s?\b", match["subject"]) and ("'" in match["subject"])
            ):
                continue
            subjects.append(match["subject"])
    return subjects


def _classify_group(subject: str, found: dict[str, str]) -> None:
    """Record which kinds of group a speaker phrase names."""
    for kind, pattern in (
        ("party", _PARTY_WORD),
        ("grouping", _GROUPING_WORD),
        ("role", _ROLE_WORD),
        ("house", _HOUSE_WORD),
    ):
        if match := pattern.search(subject):
            found.setdefault(kind, match.group(0))


_DOCUMENT_NOUN = r"(?:speech|statement|remarks|contribution|address|second reading speech)"
_REFERENCE_TAIL = r"(?P<reference>(?:[A-Z][\w'-]*\s+){0,3}[A-Z][\w-]*(?:'s|s')\s+[^?,;]*?" + (
    _DOCUMENT_NOUN + r"\b[^?,;]*?)"
)
_SOURCE_REFERENCE = re.compile(
    r"\b(?i:in|from|within)\s+" + _REFERENCE_TAIL + r"\s*(?:[?,;]|$|\.\s|\.$)",
)
_SEED_REFERENCE = re.compile(
    r"\b(?i:similar to|same case as|same arguments? as|like|resembl\w*)\s+"
    + _REFERENCE_TAIL
    + r"\s*(?:[?,;]|$|\.\s|\.$)",
)


class DocumentReferenceStrategy:
    """Find speeches the question scopes the evidence to, or uses as a starting point."""

    name = "rule_based_document_references"
    fields = frozenset({"source_document_references", "seed_document_references"})

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> Mapping[str, Any] | None:
        """Return named source and seed speeches, or None for follow-ups."""
        if context is not None:
            return None
        text = question.replace("\u2019", "'")
        return {
            "source_document_references": _references(_SOURCE_REFERENCE, text),
            "seed_document_references": _references(_SEED_REFERENCE, text),
        }


def _references(pattern: re.Pattern[str], text: str) -> tuple[str, ...]:
    """Return each speech reference a pattern finds, trimmed of trailing words."""
    return tuple(
        dict.fromkeys(match["reference"].strip().rstrip(".") for match in pattern.finditer(text)),
    )


_SEED_CUE = re.compile(
    r"\b(?:like (?:this|that|her|him|them|it)|similar|who else|anyone else|any(?:one|body) "
    r"(?:\w+ )*?(?:echo|repeat|make|made|argue|say|said)|others? (?:who|that)|other speeches|"
    r"other members|elsewhere|echo\w*|same (?:issues?|arguments?|case|points?|line|claim)|"
    r"resembl\w*|argues? like|in the same vein|also (?:argued|said|made))\b",
    flags=_FLAGS,
)
_SCOPE_CUE = re.compile(
    r"\b(?:this|that|these|those)\b(?!\s+(?:year|month|week|term|parliament|session))|"
    r"\b(?:here|she|he|they|her|his|their|them|it|its)\b",
    flags=_FLAGS,
)
_CAPITALISED_NAME = re.compile(r"(?<![.?!]\s)(?<!^)\b[A-Z][a-z][\w'-]+")


class PageRoleStrategy:
    """Decide how a question asked from a page uses the page and any selected passage."""

    name = "rule_based_page_roles"
    fields = frozenset({"page_context_role", "passage_role"})

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> Mapping[str, Any] | None:
        """Return the page and passage roles, None without a page, or defer when unclear."""
        if page_context is None:
            return {"page_context_role": None, "passage_role": None}
        if context is not None:
            return None
        text = question.replace("\u2019", "'")
        seed = _SEED_CUE.search(text) is not None
        passage_role = None
        if page_context.selected_passage:
            passage_role = "seed" if seed else "subject"
        if page_context.stated_role is not None:
            return {"page_context_role": page_context.stated_role, "passage_role": passage_role}
        if seed:
            role = "seed"
        elif _SCOPE_CUE.search(text) or page_context.selected_passage:
            role = "scope"
        elif _CAPITALISED_NAME.search(text):
            role = "unused"
        else:
            return None
        return {"page_context_role": role, "passage_role": passage_role}
