"""Correct the parties Hansard records for members who changed party.

Hansard's files can carry the party a member held when the file was last regenerated,
rather than on the sitting day: Leah Blyth is labelled One Nation six months before she
joined it. Members listed here use the dates of their changes instead. Everyone else keeps
the party Hansard gives.
"""

from __future__ import annotations

from datetime import date

from .models import Talker

# Each member's first party, then every change with the day it took effect. Dates come from
# news reports and the Parliamentary Library, linked beside each member.
PARTY_HISTORIES: dict[str, tuple[tuple[date, str], ...]] = {
    # Barnaby Joyce
    # https://www.indailysa.com.au/news/just-in/2025/11/27/barnaby-joyce-ditches-nationals
    # https://www.indailysa.com.au/news/just-in/2025/12/08/barnaby-joyce-defects-to-one-nation
    "e5d": (
        (date.min, "NATS"),
        (date(2025, 11, 27), "IND"),
        (date(2025, 12, 8), "ON"),
    ),
    # Leah Blyth
    # https://www.abc.net.au/news/2026-11-26/leah-blyth-liberal-one-nation-angus-taylor-/107428224
    "315170": ((date.min, "LP"), (date(2026, 11, 26), "ON")),
    # Dorinda Cox
    # https://nit.com.au/02-06-2025/18306/yamatji-noongar-senator-dorinda-cox-defects-to-labor-party
    "296215": ((date.min, "AG"), (date(2025, 6, 2), "ALP")),
    # Gerard Rennick
    # https://en.wikipedia.org/wiki/47th_Parliament_of_Australia
    "283596": (
        (date.min, "LNP"),
        (date(2024, 8, 25), "IND"),
        (date(2024, 9, 10), "PFP"),
    ),
    # Fatima Payman
    # https://en.wikipedia.org/wiki/47th_Parliament_of_Australia
    # https://www.thenewdaily.com.au/news/politics/australian-politics/2024/10/09/fatima-payman-australias-voice
    "300707": (
        (date.min, "ALP"),
        (date(2024, 7, 4), "IND"),
        (date(2024, 10, 9), "AV"),
    ),
    # Ian Goodenough. His membership lapsed over the 2024-25 summer; sources give 31 December
    # or 12 January, and Parliament did not sit between them.
    # https://en.wikipedia.org/wiki/47th_Parliament_of_Australia
    "74046": ((date.min, "LP"), (date(2025, 1, 1), "IND")),
    # Tammy Tyrrell
    # https://en.wikipedia.org/wiki/Tammy_Tyrrell
    "300639": (
        (date.min, "JLN"),
        (date(2024, 3, 28), "IND"),
        (date(2026, 5, 14), "ALP"),
    ),
}


def party_on(talker_id: str | None, day: date, recorded: str | None) -> str | None:
    """Return a member's party on a day, preferring checked dates over Hansard's label."""
    history = PARTY_HISTORIES.get((talker_id or "").casefold())
    if history is None:
        return recorded
    return next(party for since, party in reversed(history) if since <= day)


def with_party_on(talker: Talker, day: date) -> Talker:
    """Return a member with the party they held on a day."""
    return talker.model_copy(update={"party": party_on(talker.id, day, talker.party)})
