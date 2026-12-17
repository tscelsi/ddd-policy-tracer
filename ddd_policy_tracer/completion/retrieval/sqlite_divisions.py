"""Read-side queries for browsing divisions: the recorded votes of a chamber.

A division is one row in ``hansard_divisions``; each recorded vote is a row in
``hansard_division_votes``, matched to a talker when Hansard's surname and
initials identified exactly one, otherwise kept by its recorded name.

A member votes *against their party* when most of their party's members in
the division voted the other way. Members with no recorded party, and
independents, have no party line to cross.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from ddd_policy_tracer.completion.retrieval.sqlite_explorer import SpeechSummary

DIVISIONS_TABLE = "hansard_divisions"
DIVISION_VOTES_TABLE = "hansard_division_votes"
TALKERS_TABLE = "hansard_talkers"

# Party codes Hansard gives members who sit outside any party.
_NO_PARTY_LINE = ("", "IND", "INDEPENDENT")


class DivisionSort(StrEnum):
    """Order divisions by when they were held or by how close the vote was."""

    DATE = "date"
    MARGIN = "margin"


_DIVISION_SORT_COLUMNS = {
    DivisionSort.DATE: "d.date {direction}, d.time {direction}",
    DivisionSort.MARGIN: "ABS(d.aye_count - d.noe_count) {direction}, d.date DESC",
}


@dataclass(frozen=True)
class DivisionFilters:
    """Constrain division browsing to a house, outcome, bill, dates, member or words."""

    house: str | None = None
    outcome: str | None = None
    bill_id: str | None = None
    date_from: str | None = None
    date_to: str | None = None
    query: str | None = None


@dataclass(frozen=True)
class DivisionSummary:
    """Represent one division in a list: what was voted on, when, and how it went."""

    division_id: str
    debate_id: str
    date: str
    time: str | None
    house: str
    chamber: str
    debate_category: str
    title: str
    stage: str | None
    bill_ids: list[str]
    aye_count: int
    noe_count: int
    pair_count: int
    result: str
    outcome: str
    question: str | None


@dataclass(frozen=True)
class DivisionPage:
    """Represent one page of divisions and its matching result count."""

    items: list[DivisionSummary]
    page: int
    page_size: int
    total: int


@dataclass(frozen=True)
class PartyVote:
    """Count how one party's members voted in a division."""

    party: str | None
    aye_count: int
    noe_count: int
    pair_count: int


@dataclass(frozen=True)
class DivisionVoter:
    """Represent one recorded vote: who cast it, and whether it crossed their party."""

    talker_id: str | None
    name: str
    party: str | None
    electorate: str | None
    vote: str
    against_party: bool


@dataclass(frozen=True)
class DivisionRecord:
    """Describe one division in full: its question, tally, party lines and every vote.

    ``unmatched_count`` counts recorded votes whose name matched no single member.
    """

    division: DivisionSummary
    parties: list[PartyVote]
    voters: list[DivisionVoter]
    unmatched_count: int


@dataclass(frozen=True)
class MemberVote:
    """Represent one member's vote in one division."""

    division: DivisionSummary
    vote: str
    against_party: bool


@dataclass(frozen=True)
class MemberVotingRecord:
    """Summarize how one member voted across divisions, with one page of their votes."""

    talker_id: str
    division_count: int
    aye_count: int
    noe_count: int
    pair_count: int
    against_party_count: int
    items: list[MemberVote]
    page: int
    page_size: int
    total: int


@dataclass(frozen=True)
class DebateItem:
    """One step of an item of business in running order: a speech or a division."""

    kind: Literal["speech", "division"]
    topic: str | None
    stage: str | None
    speech: SpeechSummary | None
    division: DivisionRecord | None


@dataclass(frozen=True)
class DebateRecord:
    """One item of business on a sitting day, with its speeches and divisions in order.

    ``title`` is the only topic taken, or the debate's category when it spans
    several (as question time does). A division appears where it was held, so
    the speeches before it show what was argued and those after it what followed.
    """

    debate_id: str
    date: str
    house: str
    chamber: str
    debate_category: str
    title: str
    topics: list[str]
    bill_ids: list[str]
    speech_count: int
    division_count: int
    items: list[DebateItem]


# Each matched vote with its member's party, and whether it went against that party's majority.
_VOTES_SQL = f"""
    WITH party_lines AS (
        SELECT v.division_id, t.party,
               SUM(CASE WHEN v.vote = 'aye' THEN 1 ELSE 0 END) AS ayes,
               SUM(CASE WHEN v.vote = 'no' THEN 1 ELSE 0 END) AS noes
        FROM {DIVISION_VOTES_TABLE} AS v
        JOIN {TALKERS_TABLE} AS t ON t.id = v.talker_id
        WHERE v.vote IN ('aye', 'no')
          AND UPPER(TRIM(COALESCE(t.party, ''))) NOT IN {_NO_PARTY_LINE}
        GROUP BY v.division_id, t.party
    ),
    votes AS (
        SELECT v.division_id, v.vote, v.seq, v.talker_id, v.recorded_name,
               t.party, t.electorate, t.first_name, t.last_name, t.name AS talker_name,
               COALESCE(
                   (v.vote = 'aye' AND pl.noes > pl.ayes)
                   OR (v.vote = 'no' AND pl.ayes > pl.noes),
                   0
               ) AS against_party
        FROM {DIVISION_VOTES_TABLE} AS v
        LEFT JOIN {TALKERS_TABLE} AS t ON t.id = v.talker_id
        LEFT JOIN party_lines AS pl
            ON pl.division_id = v.division_id AND pl.party = t.party
    )
"""  # noqa: S608


def debate_id(sitting_date: str, house: str, chamber: str, debate_seq: int) -> str:
    """Name one item of business: its sitting date, house, chamber and place in the day."""
    return f"{sitting_date[:10]}_{house}_{chamber}_{debate_seq}"


def parse_debate_id(value: str) -> tuple[str, str, str, int] | None:
    """Split a debate id into its sitting date, house, chamber and place; None if malformed."""
    parts = value.split("_")
    if len(parts) != 4 or not parts[3].isdigit():
        return None
    return parts[0], parts[1], parts[2], int(parts[3])


def list_debate_divisions(
    connection: sqlite3.Connection,
    sitting_date: str,
    house: str,
    chamber: str,
    debate_seq: int,
) -> list[tuple[tuple[int, int, int], DivisionRecord]]:
    """Return every division held in one item of business with its place in the running order.

    The place is (subdebate, stage, position) with -1 for a level the division sits above.
    """
    if not divisions_available(connection):
        return []
    rows = connection.execute(
        f"""
        SELECT id, subdebate_1_seq, subdebate_2_seq, speech_seq FROM {DIVISIONS_TABLE}
        WHERE date = ? AND house = ? AND chamber = ? AND debate_seq = ?
        ORDER BY subdebate_1_seq, subdebate_2_seq, speech_seq
        """,  # noqa: S608
        (sitting_date, house, chamber, debate_seq),
    ).fetchall()
    placed: list[tuple[tuple[int, int, int], DivisionRecord]] = []
    for row in rows:
        record = get_division(connection, str(row["id"]))
        if record is None:
            continue
        place = (
            int(row["subdebate_1_seq"]) if row["subdebate_1_seq"] is not None else -1,
            int(row["subdebate_2_seq"]) if row["subdebate_2_seq"] is not None else -1,
            int(row["speech_seq"]),
        )
        placed.append((place, record))
    return placed


def count_divisions_by_debate(connection: sqlite3.Connection, sitting_date: str) -> dict[str, int]:
    """Count the divisions held in each item of business on one sitting date."""
    if not divisions_available(connection):
        return {}
    rows = connection.execute(
        f"""
        SELECT date, house, chamber, debate_seq, COUNT(*) AS division_count
        FROM {DIVISIONS_TABLE} WHERE date = ?
        GROUP BY date, house, chamber, debate_seq
        """,  # noqa: S608
        (sitting_date,),
    ).fetchall()
    return {
        debate_id(str(row["date"]), str(row["house"]), str(row["chamber"]), int(row["debate_seq"])):
        int(row["division_count"])
        for row in rows
    }


def divisions_available(connection: sqlite3.Connection) -> bool:
    """Report whether any divisions have been saved to this database."""
    rows = connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name IN (?, ?)",
        (DIVISIONS_TABLE, DIVISION_VOTES_TABLE),
    ).fetchall()
    return len(rows) == 2


def list_divisions(
    connection: sqlite3.Connection,
    filters: DivisionFilters,
    *,
    page: int,
    page_size: int,
    sort: DivisionSort = DivisionSort.DATE,
    descending: bool = True,
) -> DivisionPage:
    """Return a filtered page of divisions; newest first unless another order is chosen."""
    if not divisions_available(connection):
        return DivisionPage(items=[], page=page, page_size=page_size, total=0)
    where_sql, values = division_where_clause(filters)
    order_sql = _DIVISION_SORT_COLUMNS[sort].format(direction="DESC" if descending else "ASC")
    total = int(
        connection.execute(
            f"SELECT COUNT(*) FROM {DIVISIONS_TABLE} AS d WHERE {where_sql}",  # noqa: S608
            values,
        ).fetchone()[0],
    )
    rows = connection.execute(
        f"""
        SELECT d.* FROM {DIVISIONS_TABLE} AS d
        WHERE {where_sql}
        ORDER BY {order_sql}, d.house, d.chamber, d.debate_seq, d.subdebate_1_seq,
                 d.subdebate_2_seq, d.speech_seq
        LIMIT ? OFFSET ?
        """,  # noqa: S608
        (*values, page_size, (page - 1) * page_size),
    ).fetchall()
    return DivisionPage(
        items=[_division_summary(row) for row in rows],
        page=page,
        page_size=page_size,
        total=total,
    )


def get_division_summary(
    connection: sqlite3.Connection,
    division_id: str,
) -> DivisionSummary | None:
    """Return one division's summary without its votes, or None."""
    if not divisions_available(connection):
        return None
    row = connection.execute(
        f"SELECT * FROM {DIVISIONS_TABLE} WHERE id = ?",  # noqa: S608
        (division_id,),
    ).fetchone()
    return _division_summary(row) if row is not None else None


def get_division(connection: sqlite3.Connection, division_id: str) -> DivisionRecord | None:
    """Return one division with every vote and how each party voted, or None."""
    if not divisions_available(connection):
        return None
    row = connection.execute(
        f"SELECT * FROM {DIVISIONS_TABLE} WHERE id = ?",  # noqa: S608
        (division_id,),
    ).fetchone()
    if row is None:
        return None
    vote_rows = connection.execute(
        f"""
        {_VOTES_SQL}
        SELECT * FROM votes WHERE division_id = ?
        ORDER BY CASE vote WHEN 'aye' THEN 0 WHEN 'no' THEN 1 ELSE 2 END,
                 COALESCE(last_name, recorded_name) COLLATE NOCASE, first_name
        """,  # noqa: S608
        (division_id,),
    ).fetchall()
    voters = [_voter(vote_row) for vote_row in vote_rows]
    parties: dict[str | None, dict[str, int]] = {}
    for voter in voters:
        if voter.talker_id is None:
            continue
        counts = parties.setdefault(voter.party, {"aye": 0, "no": 0, "pair": 0})
        counts[voter.vote] = counts.get(voter.vote, 0) + 1
    party_votes = sorted(
        (
            PartyVote(
                party=party,
                aye_count=counts["aye"],
                noe_count=counts["no"],
                pair_count=counts["pair"],
            )
            for party, counts in parties.items()
        ),
        key=lambda vote: (-(vote.aye_count + vote.noe_count + vote.pair_count), vote.party or ""),
    )
    return DivisionRecord(
        division=_division_summary(row),
        parties=party_votes,
        voters=voters,
        unmatched_count=sum(1 for voter in voters if voter.talker_id is None),
    )


def get_member_votes(
    connection: sqlite3.Connection,
    talker_id: str,
    *,
    page: int,
    page_size: int,
    against_party_only: bool = False,
) -> MemberVotingRecord:
    """Return how one member voted, newest division first; empty if they never voted."""
    if not divisions_available(connection):
        return MemberVotingRecord(
            talker_id=talker_id,
            division_count=0,
            aye_count=0,
            noe_count=0,
            pair_count=0,
            against_party_count=0,
            items=[],
            page=page,
            page_size=page_size,
            total=0,
        )
    totals = connection.execute(
        f"""
        {_VOTES_SQL}
        SELECT COUNT(*) AS division_count,
               COALESCE(SUM(vote = 'aye'), 0) AS aye_count,
               COALESCE(SUM(vote = 'no'), 0) AS noe_count,
               COALESCE(SUM(vote = 'pair'), 0) AS pair_count,
               COALESCE(SUM(against_party), 0) AS against_party_count
        FROM votes WHERE talker_id = ?
        """,  # noqa: S608
        (talker_id,),
    ).fetchone()
    filter_sql = " AND v.against_party" if against_party_only else ""
    rows = connection.execute(
        f"""
        {_VOTES_SQL}
        SELECT d.*, v.vote AS member_vote, v.against_party AS member_against_party
        FROM votes AS v
        JOIN {DIVISIONS_TABLE} AS d ON d.id = v.division_id
        WHERE v.talker_id = ?{filter_sql}
        ORDER BY d.date DESC, d.time DESC, d.debate_seq DESC, d.speech_seq DESC
        LIMIT ? OFFSET ?
        """,  # noqa: S608
        (talker_id, page_size, (page - 1) * page_size),
    ).fetchall()
    total = (
        int(totals["against_party_count"]) if against_party_only else int(totals["division_count"])
    )
    return MemberVotingRecord(
        talker_id=talker_id,
        division_count=int(totals["division_count"]),
        aye_count=int(totals["aye_count"]),
        noe_count=int(totals["noe_count"]),
        pair_count=int(totals["pair_count"]),
        against_party_count=int(totals["against_party_count"]),
        items=[
            MemberVote(
                division=_division_summary(row),
                vote=str(row["member_vote"]),
                against_party=bool(row["member_against_party"]),
            )
            for row in rows
        ],
        page=page,
        page_size=page_size,
        total=total,
    )


def division_where_clause(filters: DivisionFilters) -> tuple[str, tuple[str, ...]]:
    """Build a parameterized predicate over division rows (aliased ``d``) from browse filters."""
    clauses = ["1 = 1"]
    values: list[str] = []
    if filters.house:
        clauses.append("d.house = ?")
        values.append(filters.house)
    if filters.outcome:
        clauses.append("d.outcome = ?")
        values.append(filters.outcome)
    if filters.bill_id:
        clauses.append(
            "EXISTS (SELECT 1 FROM json_each(COALESCE(d.bill_ids, '[]')) "
            "WHERE json_each.value = ?)",
        )
        values.append(filters.bill_id)
    if filters.date_from:
        clauses.append("d.date >= ?")
        values.append(filters.date_from)
    if filters.date_to:
        clauses.append("d.date <= ?")
        values.append(filters.date_to)
    if filters.query:
        clauses.append(
            "(d.subdebate_1_title LIKE ? ESCAPE '\\' "
            "OR d.subdebate_2_title LIKE ? ESCAPE '\\' "
            "OR d.debate_category LIKE ? ESCAPE '\\' "
            "OR COALESCE(d.question, '') LIKE ? ESCAPE '\\')",
        )
        pattern = "%" + filters.query.replace("\\", "\\\\").replace("%", "\\%").replace(
            "_",
            "\\_",
        ) + "%"
        values.extend((pattern, pattern, pattern, pattern))
    return " AND ".join(clauses), tuple(values)


def _division_summary(row: sqlite3.Row) -> DivisionSummary:
    """Convert a stored division row into a list summary."""
    bill_ids = json.loads(row["bill_ids"]) if row["bill_ids"] else []
    return DivisionSummary(
        division_id=str(row["id"]),
        debate_id=debate_id(
            str(row["date"]),
            str(row["house"]),
            str(row["chamber"]),
            int(row["debate_seq"]),
        ),
        date=str(row["date"]),
        time=row["time"] or None,
        house=str(row["house"]),
        chamber=str(row["chamber"]),
        debate_category=str(row["debate_category"]),
        title=str(row["subdebate_1_title"]),
        stage=row["subdebate_2_title"] or None,
        bill_ids=[str(bill_id) for bill_id in bill_ids],
        aye_count=int(row["aye_count"]),
        noe_count=int(row["noe_count"]),
        pair_count=int(row["pair_count"]),
        result=str(row["result"]),
        outcome=str(row["outcome"]),
        question=(row["question"] or None) if "question" in row.keys() else None,
    )


def _voter(row: sqlite3.Row) -> DivisionVoter:
    """Convert a vote row into a voter, named as a member or as Hansard recorded them."""
    full_name = " ".join(part for part in (row["first_name"], row["last_name"]) if part)
    return DivisionVoter(
        talker_id=row["talker_id"],
        name=full_name or row["talker_name"] or row["recorded_name"] or str(row["talker_id"]),
        party=row["party"] or None,
        electorate=row["electorate"] or None,
        vote=str(row["vote"]),
        against_party=bool(row["against_party"]),
    )
