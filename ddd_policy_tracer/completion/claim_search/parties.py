"""Group Hansard party codes under the names people use for parties."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class PartyGroup:
    """A party, or the Coalition, with its Hansard codes and how questions name it."""

    key: str
    label: str
    codes: frozenset[str]
    pattern: re.Pattern[str]


def _named(pattern: str) -> re.Pattern[str]:
    """Compile the ways a question can name a party."""
    return re.compile(rf"\b(?:the\s+)?(?:{pattern})\b", flags=re.IGNORECASE)


# LNP members sit with either Coalition party; Hansard doesn't say which, so "Liberal"
# takes them and "Nationals" does not.
PARTY_GROUPS = (
    PartyGroup(
        "labor",
        "Labor",
        frozenset({"ALP"}),
        # "Labour market" and "labour hire" are topics.
        _named(
            r"(?:australian\s+)?labou?r(?:\s+party)?"
            r"(?!\s+(?:market|hire|force|shortage|cost|productivity|supply|law|standard)s?\b)",
        ),
    ),
    PartyGroup(
        "coalition",
        "Coalition",
        frozenset({"LP", "LNP", "NATS", "CLP"}),
        _named(r"coalition"),
    ),
    PartyGroup(
        "liberal",
        "Liberal (with LNP)",
        frozenset({"LP", "LNP"}),
        _named(r"liberals|liberal\s+(?:party|members|senators|mps)"),
    ),
    PartyGroup(
        "nationals",
        "Nationals",
        frozenset({"NATS"}),
        _named(r"nationals|national\s+party"),
    ),
    PartyGroup(
        "greens",
        "Greens",
        frozenset({"AG"}),
        _named(r"greens(?:\s+party)?"),
    ),
    PartyGroup(
        "one-nation",
        "One Nation",
        frozenset({"ON", "PHON"}),
        _named(r"(?:pauline\s+hanson's\s+)?one\s+nation(?:\s+party)?"),
    ),
    PartyGroup(
        "independent",
        "Independents",
        frozenset({"IND"}),
        _named(r"independents|independent\s+(?:members|senators|mps)|teals"),
    ),
)
_GROUPS = {group.key: group for group in PARTY_GROUPS}


def party_codes(parties: Iterable[str]) -> tuple[str, ...]:
    """Expand party-group keys to Hansard codes, passing other codes through."""
    codes: set[str] = set()
    for party in parties:
        group = _GROUPS.get(party)
        codes |= group.codes if group is not None else {party}
    return tuple(sorted(codes))


def party_choices(codes: Iterable[str]) -> list[tuple[str, str]]:
    """List the groups that cover the given codes, then any codes in no group."""
    present = set(codes)
    grouped = set().union(*(group.codes for group in PARTY_GROUPS))
    return [(group.key, group.label) for group in PARTY_GROUPS if group.codes & present] + [
        (code, code) for code in sorted(present - grouped)
    ]
