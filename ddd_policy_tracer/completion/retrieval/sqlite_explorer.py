"""Read-side queries for browsing Hansard speeches rebuilt from their stored parts.

A speech is every stored part that shares a ``speech_id``. Its opening part
(``part_seq = 0``) carries the speech's main speaker and debate context; later
parts are interjections by other talkers and the main speaker's continuations.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import date, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Literal

from ddd_policy_tracer.completion.page_context import (
    PageContextKind,
    PageSubject,
    PassageSource,
)
from ddd_policy_tracer.completion.retrieval import sqlite_divisions
from ddd_policy_tracer.completion.retrieval.sqlite_divisions import (
    DebateItem,
    DebateRecord,
    DivisionFilters,
    DivisionPage,
    DivisionRecord,
    DivisionSort,
    MemberVotingRecord,
    debate_id,
    parse_debate_id,
)

PARTS_TABLE = "hansard_speech_parts"
TALKERS_TABLE = "hansard_talkers"
# Hansard records the Speaker, Deputy Speaker and other chair occupants under this id.
PRESIDING_OFFICER_ID = "10000"


class SpeechCorpusUnavailableError(RuntimeError):
    """Raised when the database holds no saved speech parts to browse yet."""


class BillSort(StrEnum):
    """Order bill references by one of the counts shown for them."""

    SPEECHES = "speeches"
    SPEAKERS = "speakers"
    SITTING_DAYS = "sitting_days"
    LATEST = "latest"


class SpeechSort(StrEnum):
    """Order speeches by when they were given, how often they were interrupted, or who gave them."""

    DATE = "date"
    INTERJECTIONS = "interjections"
    SPEAKER = "speaker"


class SpeakerSort(StrEnum):
    """Order members by name or by one of the counts shown for them."""

    NAME = "name"
    SPEECHES = "speeches"
    INTERJECTIONS = "interjections"
    LATEST = "latest"


class SortDirection(StrEnum):
    """Order results from the highest value or from the lowest."""

    DESC = "desc"
    ASC = "asc"


# Columns of ``_BILL_SELECT_SQL`` each bill sort orders by; never built from request text.
_BILL_SORT_COLUMNS = {
    BillSort.SPEECHES: "speech_count",
    BillSort.SPEAKERS: "speaker_count",
    BillSort.SITTING_DAYS: "sitting_day_count",
    BillSort.LATEST: "latest_date",
}

# Expressions over the speech list query each speech sort orders by; never built from request text.
_SPEECH_SORT_COLUMNS = {
    SpeechSort.DATE: "s.date",
    SpeechSort.INTERJECTIONS: "interjection_count",
    SpeechSort.SPEAKER: "COALESCE(s.last_name, s.talker_name, s.talker_id) COLLATE NOCASE",
}

_SPEAKER_NAME_ORDER_SQL = (
    "COALESCE(t.last_name, t.name, speakers.talker_id) COLLATE NOCASE {direction}, "
    "t.first_name COLLATE NOCASE {direction}"
)

# Expressions over the member list query each member sort orders by; never built from request text.
_SPEAKER_SORT_COLUMNS = {
    SpeakerSort.SPEECHES: "speech_count",
    SpeakerSort.INTERJECTIONS: "interjection_count",
    SpeakerSort.LATEST: "latest_date",
}


@dataclass(frozen=True)
class SpeechFilters:
    """Constrain speech browsing to matching speaker and parliamentary metadata."""

    party: str | None = None
    electorate: str | None = None
    house: str | None = None
    category: str | None = None
    speaker_id: str | None = None
    bill_id: str | None = None
    date_from: str | None = None
    date_to: str | None = None
    query: str | None = None


@dataclass(frozen=True)
class SpeechSummary:
    """Represent one speech in a result list: who gave it, where, and how it opens."""

    speech_id: str
    debate_id: str
    date: str
    house: str
    chamber: str
    debate_category: str
    debate_titles: list[str]
    bill_ids: list[str]
    talker_id: str
    speaker_name: str | None
    party: str | None
    electorate: str | None
    opening_text: str
    part_count: int
    interjection_count: int


@dataclass(frozen=True)
class SpeechPartRecord:
    """Represent one ordered part of a speech and the talker who said it."""

    part_id: str
    part_seq: int
    speech_part_type: str
    talker_id: str | None
    speaker_name: str | None
    party: str | None
    electorate: str | None
    content: str


@dataclass(frozen=True)
class SpeechRecord:
    """Represent a whole speech with its interjections and continuations in order."""

    speech_id: str
    debate_id: str
    date: str
    house: str
    chamber: str
    debate_category: str
    debate_titles: list[str]
    bill_ids: list[str]
    talker_id: str
    speaker_name: str | None
    party: str | None
    electorate: str | None
    parts: list[SpeechPartRecord]


@dataclass(frozen=True)
class SpeechPage:
    """Represent one page of speeches and its matching result count."""

    items: list[SpeechSummary]
    page: int
    page_size: int
    total: int


@dataclass(frozen=True)
class ProceedingItem:
    """One step of the proceedings: a speech, or a division with its votes.

    Each step names the item of business it was taken in and the topic and
    stage (such as the second reading) it belongs to, so a list can be headed.
    """

    kind: Literal["speech", "division"]
    debate_id: str
    topic: str | None
    stage: str | None
    speech: SpeechSummary | None
    division: DivisionRecord | None


@dataclass(frozen=True)
class ProceedingsPage:
    """One page of speeches and divisions, in the order they were taken."""

    items: list[ProceedingItem]
    page: int
    page_size: int
    total: int


@dataclass(frozen=True)
class SpeakerRecord:
    """Represent a member and how often they spoke or interjected."""

    talker_id: str
    speaker_name: str
    party: str | None
    electorate: str | None
    house: str | None
    speech_count: int
    interjection_count: int
    latest_date: str | None


@dataclass(frozen=True)
class SpeakerPage:
    """Represent one page of speakers and its matching result count."""

    items: list[SpeakerRecord]
    page: int
    page_size: int
    total: int


@dataclass(frozen=True)
class BillRecord:
    """Represent a bill reference and the speeches given in its debates."""

    bill_id: str
    associated_debate_title: str | None
    speech_count: int
    speaker_count: int
    sitting_day_count: int
    latest_date: str | None


@dataclass(frozen=True)
class BillPage:
    """Represent one page of bill references and its matching result count."""

    items: list[BillRecord]
    page: int
    page_size: int
    total: int


@dataclass(frozen=True)
class PartyCount:
    """Represent the number of speeches given by members of one party."""

    party: str
    speech_count: int


@dataclass(frozen=True)
class CorpusOverview:
    """Summarize the stored speeches and their coverage."""

    speech_count: int
    speaker_count: int
    sitting_day_count: int
    bill_count: int
    first_date: str | None
    latest_date: str | None
    party_counts: list[PartyCount]


@dataclass(frozen=True)
class BillSitting:
    """Represent one sitting day, in one chamber, on which a bill was debated."""

    date: str
    house: str
    chamber: str
    speech_count: int
    speaker_count: int


@dataclass(frozen=True)
class PartyShare:
    """Represent how much one party's members contributed to a set of speeches."""

    party: str | None
    speech_count: int
    speaker_count: int
    word_count: int


@dataclass(frozen=True)
class SpeakerShare:
    """Represent one member's part in a set of speeches: what they said and the interruptions."""

    talker_id: str
    speaker_name: str
    party: str | None
    speech_count: int
    word_count: int
    interjections_made: int
    interjections_received: int
    first_date: str
    latest_date: str


# A bill's debate summary names its party and speaker shares after the bill.
BillPartyShare = PartyShare
BillSpeaker = SpeakerShare


@dataclass(frozen=True)
class BillStage:
    """Represent one stage of a bill's debates, such as its second reading."""

    title: str
    speech_count: int
    first_date: str
    latest_date: str


@dataclass(frozen=True)
class InterjectionFlow:
    """Count interjections by members of one party during speeches by another party's members."""

    from_party: str
    to_party: str
    count: int


@dataclass(frozen=True)
class BillDebateSummary:
    """Describe where, when, and by whom a bill was debated.

    Speakers are the members who gave the most words in the bill's speeches,
    counting their speeches and continuations but not their interjections.
    """

    bill_id: str
    word_count: int
    interjection_count: int
    sittings: list[BillSitting]
    parties: list[PartyShare]
    speakers: list[SpeakerShare]
    stages: list[BillStage]
    interjections: list[InterjectionFlow]


@dataclass(frozen=True)
class SpeakingDay:
    """Count the speeches one member gave on one sitting day, in one chamber."""

    date: str
    house: str
    chamber: str
    speech_count: int


@dataclass(frozen=True)
class SpeakingTimeline:
    """Describe when a member gave their speeches, per sitting day and chamber."""

    talker_id: str
    sittings: list[SpeakingDay]


@dataclass(frozen=True)
class MemberDay:
    """Count the speeches one member gave on one sitting date."""

    date: str
    speech_count: int


@dataclass(frozen=True)
class MemberActivityRecord:
    """Represent what one member did in a period, and how often they spoke in the period before.

    Words are those said in their own speeches and continuations. Interjections
    made are counted in anyone's speeches; those received, during their own.
    """

    talker_id: str
    speaker_name: str
    party: str | None
    electorate: str | None
    speech_count: int
    word_count: int
    sitting_day_count: int
    interjections_made: int
    interjections_received: int
    previous_speech_count: int
    days: list[MemberDay]


@dataclass(frozen=True)
class BillVoice:
    """Represent one member's speeches on a bill within a period."""

    talker_id: str
    speaker_name: str
    party: str | None
    speech_count: int
    word_count: int


@dataclass(frozen=True)
class ActiveBill:
    """Represent a bill debated in a period, and the members who said most on it."""

    bill_id: str
    title: str | None
    speech_count: int
    speaker_count: int
    word_count: int
    latest_date: str
    voices: list[BillVoice]


@dataclass(frozen=True)
class MemberActivity:
    """Describe which members were most active in a recent period, and on what.

    The period runs from ``date_from`` to ``date_to``; the previous period is
    the same number of days immediately before it. Members are ranked by words
    said, interjectors by interjections made (the chair left out), and risers
    by how many more speeches they gave than in the previous period. Every
    date is ``None`` when no speeches are saved.
    """

    date_from: str | None
    date_to: str | None
    previous_from: str | None
    previous_to: str | None
    sitting_dates: list[str]
    speech_count: int
    speaker_count: int
    word_count: int
    interjection_count: int
    members: list[MemberActivityRecord]
    risers: list[MemberActivityRecord]
    interjectors: list[MemberActivityRecord]
    interrupted: list[MemberActivityRecord]
    bills: list[ActiveBill]
    parties: list[PartyShare]


@dataclass(frozen=True)
class PartyWords:
    """Count the words one party's members said in their own speeches."""

    party: str | None
    word_count: int


@dataclass(frozen=True)
class SittingSpeech:
    """Represent one speech given on a sitting date, with its length and interruptions."""

    speech_id: str
    house: str
    chamber: str
    debate_category: str
    title: str
    talker_id: str
    speaker_name: str
    party: str | None
    word_count: int
    interjection_count: int


@dataclass(frozen=True)
class SittingDebate:
    """Represent one item of business taken in one chamber on a sitting date.

    ``title`` is the debate's only subdebate title, or its category when it
    spans several topics (as question time does); ``topics`` lists them all.
    """

    debate_id: str

    house: str
    chamber: str
    debate_category: str
    title: str
    topics: list[str]
    bill_ids: list[str]
    speech_count: int
    speaker_count: int
    word_count: int
    interjection_count: int
    parties: list[PartyWords]
    division_count: int = 0


@dataclass(frozen=True)
class SittingChamber:
    """Represent one chamber's sitting on a date."""

    house: str
    chamber: str
    debate_count: int
    speech_count: int
    speaker_count: int
    word_count: int
    interjection_count: int


@dataclass(frozen=True)
class SittingDaySummary:
    """Describe what Parliament did on one date, across every house that sat.

    Debates are in the order they were taken in each chamber. The liveliest
    speeches are those interrupted most often.
    """

    date: str
    previous_date: str | None
    next_date: str | None
    speech_count: int
    speaker_count: int
    word_count: int
    interjection_count: int
    bill_ids: list[str]
    chambers: list[SittingChamber]
    debates: list[SittingDebate]
    parties: list[PartyShare]
    speakers: list[SpeakerShare]
    interjections: list[InterjectionFlow]
    liveliest_speeches: list[SittingSpeech]


# One row per speech: its opening part joined with the main speaker's details.
_SPEECHES_SQL = f"""
    SELECT sp.speech_id, sp.date, sp.house, sp.chamber, sp.debate_category,
           sp.debate_seq, sp.subdebate_1_seq, sp.subdebate_2_seq, sp.speech_seq,
           sp.subdebate_1_title, sp.subdebate_2_title, sp.bill_ids,
           sp.talker_id, sp.speech_content,
           t.name AS talker_name, t.first_name, t.last_name,
           t.party, t.electorate
    FROM {PARTS_TABLE} AS sp
    LEFT JOIN {TALKERS_TABLE} AS t ON t.id = sp.talker_id
    WHERE sp.type = 'speech' AND sp.part_seq = 0
"""  # noqa: S608

_SPEAKER_NAME_SQL = """
    COALESCE(
        NULLIF(TRIM(COALESCE(t.first_name, '') || ' ' || COALESCE(t.last_name, '')), ''),
        NULLIF(t.name, '')
    )
"""


class SQLiteSpeechExplorer:
    """Query speeches from saved parts; generated predicates use fixed columns and bound values."""

    def __init__(self, database_path: Path) -> None:
        """Bind the read-side adapter to an existing SQLite database."""
        resolved_path = database_path.resolve(strict=True)
        if not resolved_path.is_file():
            raise FileNotFoundError(f"Speech database is not a file: {resolved_path}")
        self._database_uri = f"{resolved_path.as_uri()}?mode=ro"

    def list_filter_options(self) -> dict[str, list[str]]:
        """Return distinct speaker and debate values that can filter speeches."""
        with closing(self._connect()) as connection:
            return {
                "parties": self._distinct(connection, "party"),
                "electorates": self._distinct(connection, "electorate"),
                "houses": self._distinct(connection, "house"),
                "categories": self._distinct(connection, "debate_category"),
            }

    def overview(self) -> CorpusOverview:
        """Summarize stored speeches, speakers, sitting days, bills, and parties."""
        with closing(self._connect()) as connection:
            totals = connection.execute(
                f"""
                SELECT COUNT(*) AS speech_count,
                       COUNT(DISTINCT talker_id) AS speaker_count,
                       COUNT(DISTINCT date || ':' || house) AS sitting_day_count,
                       MIN(date) AS first_date,
                       MAX(date) AS latest_date
                FROM ({_SPEECHES_SQL})
                """,  # noqa: S608
            ).fetchone()
            bill_count = connection.execute(
                f"""
                SELECT COUNT(DISTINCT bills.value)
                FROM ({_SPEECHES_SQL}) AS s
                JOIN json_each(COALESCE(s.bill_ids, '[]')) AS bills
                """,  # noqa: S608
            ).fetchone()[0]
            party_rows = connection.execute(
                f"""
                SELECT party, COUNT(*) AS speech_count
                FROM ({_SPEECHES_SQL})
                WHERE party IS NOT NULL AND party != ''
                GROUP BY party
                ORDER BY speech_count DESC, party
                """,  # noqa: S608
            ).fetchall()
        return CorpusOverview(
            speech_count=int(totals["speech_count"]),
            speaker_count=int(totals["speaker_count"]),
            sitting_day_count=int(totals["sitting_day_count"]),
            bill_count=int(bill_count),
            first_date=_optional_text(totals["first_date"]),
            latest_date=_optional_text(totals["latest_date"]),
            party_counts=[
                PartyCount(party=str(row["party"]), speech_count=int(row["speech_count"]))
                for row in party_rows
            ],
        )

    def list_speeches(
        self,
        filters: SpeechFilters,
        *,
        page: int,
        page_size: int,
        sort: SpeechSort = SpeechSort.DATE,
        direction: SortDirection = SortDirection.DESC,
    ) -> SpeechPage:
        """Return a filtered page of speeches in the chosen order.

        Speeches are ordered by the chosen value, then newest sitting day first,
        then by speech id so pages stay stable.
        """
        where_sql, values = _where_clause(filters)
        offset = (page - 1) * page_size
        order_sql = (
            f"{_SPEECH_SORT_COLUMNS[sort]} {direction.value.upper()}, s.date DESC, s.speech_id"
        )
        with closing(self._connect()) as connection:
            total = int(
                connection.execute(
                    f"SELECT COUNT(*) FROM ({_SPEECHES_SQL}) AS s WHERE {where_sql}",  # noqa: S608
                    values,
                ).fetchone()[0],
            )
            rows = connection.execute(
                f"""
                SELECT s.*,
                       (SELECT COUNT(*) FROM {PARTS_TABLE} AS p
                        WHERE p.speech_id = s.speech_id) AS part_count,
                       (SELECT COUNT(*) FROM {PARTS_TABLE} AS p
                        WHERE p.speech_id = s.speech_id
                          AND p.speech_part_type = 'interjection') AS interjection_count
                FROM ({_SPEECHES_SQL}) AS s
                WHERE {where_sql}
                ORDER BY {order_sql}
                LIMIT ? OFFSET ?
                """,  # noqa: S608
                (*values, page_size, offset),
            ).fetchall()
        return SpeechPage(
            items=[_speech_summary(row) for row in rows],
            page=page,
            page_size=page_size,
            total=total,
        )

    def get_speech(self, speech_id: str) -> SpeechRecord | None:
        """Rebuild one whole speech from its parts, in the order they were spoken."""
        with closing(self._connect()) as connection:
            opening = connection.execute(
                f"SELECT s.* FROM ({_SPEECHES_SQL}) AS s WHERE s.speech_id = ?",  # noqa: S608
                (speech_id,),
            ).fetchone()
            if opening is None:
                return None
            part_rows = connection.execute(
                f"""
                SELECT p.id, p.part_seq, p.speech_part_type, p.talker_id,
                       p.speech_content, t.party, t.electorate,
                       {_SPEAKER_NAME_SQL} AS speaker_name
                FROM {PARTS_TABLE} AS p
                LEFT JOIN {TALKERS_TABLE} AS t ON t.id = p.talker_id
                WHERE p.speech_id = ?
                ORDER BY p.part_seq
                """,  # noqa: S608
                (speech_id,),
            ).fetchall()
        summary = _speech_summary(opening)
        return SpeechRecord(
            speech_id=summary.speech_id,
            debate_id=summary.debate_id,
            date=summary.date,
            house=summary.house,
            chamber=summary.chamber,
            debate_category=summary.debate_category,
            debate_titles=summary.debate_titles,
            bill_ids=summary.bill_ids,
            talker_id=summary.talker_id,
            speaker_name=summary.speaker_name,
            party=summary.party,
            electorate=summary.electorate,
            parts=[
                SpeechPartRecord(
                    part_id=str(row["id"]),
                    part_seq=int(row["part_seq"]),
                    speech_part_type=str(row["speech_part_type"]),
                    talker_id=_optional_text(row["talker_id"]),
                    speaker_name=_part_speaker_name(row),
                    party=_optional_text(row["party"]),
                    electorate=_optional_text(row["electorate"]),
                    content=str(row["speech_content"]),
                )
                for row in part_rows
            ],
        )

    def list_speakers(
        self,
        *,
        query: str | None,
        party: str | None,
        electorate: str | None,
        house: str | None,
        date_from: str | None,
        date_to: str | None,
        page: int,
        page_size: int,
        sort: SpeakerSort = SpeakerSort.NAME,
        direction: SortDirection = SortDirection.ASC,
    ) -> SpeakerPage:
        """Return members who gave matching speeches in the chosen order.

        Members are ordered by the chosen value, then by surname and first
        name, then by talker id so pages stay stable.
        """
        filters = SpeechFilters(
            party=party,
            electorate=electorate,
            house=house,
            date_from=date_from,
            date_to=date_to,
        )
        where_sql, values = _where_clause(filters)
        if query:
            name_sql, name_values = _member_name_clause(query)
            where_sql += f" AND {name_sql}"
            values = (*values, *name_values)
        offset = (page - 1) * page_size
        if sort is SpeakerSort.NAME:
            order_sql = _SPEAKER_NAME_ORDER_SQL.format(direction=direction.value.upper())
        else:
            order_sql = (
                f"{_SPEAKER_SORT_COLUMNS[sort]} {direction.value.upper()}, "
                f"{_SPEAKER_NAME_ORDER_SQL.format(direction='ASC')}"
            )
        with closing(self._connect()) as connection:
            total = int(
                connection.execute(
                    f"""
                    SELECT COUNT(DISTINCT s.talker_id)
                    FROM ({_SPEECHES_SQL}) AS s
                    WHERE {where_sql}
                    """,  # noqa: S608
                    values,
                ).fetchone()[0],
            )
            rows = connection.execute(
                f"""
                WITH speakers AS (
                    SELECT s.talker_id, COUNT(*) AS speech_count,
                           MAX(s.date) AS latest_date,
                           MAX(s.house) AS house
                    FROM ({_SPEECHES_SQL}) AS s
                    WHERE {where_sql}
                    GROUP BY s.talker_id
                )
                SELECT speakers.*, t.name AS talker_name, t.first_name,
                       t.last_name, t.party, t.electorate,
                       {_SPEAKER_NAME_SQL} AS speaker_name,
                       (SELECT COUNT(*) FROM {PARTS_TABLE} AS p
                        WHERE p.talker_id = speakers.talker_id
                          AND p.speech_part_type = 'interjection') AS interjection_count
                FROM speakers
                LEFT JOIN {TALKERS_TABLE} AS t ON t.id = speakers.talker_id
                ORDER BY {order_sql}, speakers.talker_id
                LIMIT ? OFFSET ?
                """,  # noqa: S608
                (*values, page_size, offset),
            ).fetchall()
        return SpeakerPage(
            items=[_speaker_record(row) for row in rows],
            page=page,
            page_size=page_size,
            total=total,
        )

    def get_speaker(self, talker_id: str) -> SpeakerRecord | None:
        """Return one member's stored details and how often they spoke or interjected."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                f"""
                SELECT t.id AS talker_id, t.name AS talker_name, t.first_name,
                       t.last_name, t.party, t.electorate,
                       {_SPEAKER_NAME_SQL} AS speaker_name,
                       (SELECT COUNT(*) FROM ({_SPEECHES_SQL}) AS s
                        WHERE s.talker_id = t.id) AS speech_count,
                       (SELECT MAX(p.house) FROM {PARTS_TABLE} AS p
                        WHERE p.talker_id = t.id) AS house,
                       (SELECT MAX(p.date) FROM {PARTS_TABLE} AS p
                        WHERE p.talker_id = t.id) AS latest_date,
                       (SELECT COUNT(*) FROM {PARTS_TABLE} AS p
                        WHERE p.talker_id = t.id
                          AND p.speech_part_type = 'interjection') AS interjection_count
                FROM {TALKERS_TABLE} AS t
                WHERE t.id = ?
                """,  # noqa: S608
                (talker_id,),
            ).fetchone()
        return _speaker_record(row) if row is not None else None

    def get_speaking_timeline(self, talker_id: str) -> SpeakingTimeline:
        """Return when one member gave their speeches; empty when they never gave one."""
        member_speeches = f"SELECT s.* FROM ({_SPEECHES_SQL}) AS s WHERE s.talker_id = ?"  # noqa: S608
        with closing(self._connect()) as connection:
            sitting_rows = connection.execute(
                f"""
                SELECT date, house, chamber, COUNT(*) AS speech_count
                FROM ({member_speeches})
                GROUP BY date, house, chamber
                ORDER BY date, house, chamber
                """,  # noqa: S608
                (talker_id,),
            ).fetchall()
        return SpeakingTimeline(
            talker_id=talker_id,
            sittings=[
                SpeakingDay(
                    date=str(row["date"]),
                    house=str(row["house"]),
                    chamber=str(row["chamber"]),
                    speech_count=int(row["speech_count"]),
                )
                for row in sitting_rows
            ],
        )

    def get_member_activity(
        self,
        *,
        query: str | None = None,
        party: str | None = None,
        electorate: str | None = None,
        house: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        recent_days: int = 90,
        member_limit: int = 10,
        bill_limit: int = 6,
        voice_limit: int = 5,
        list_limit: int = 5,
    ) -> MemberActivity:
        """Summarize who was most active in a period, and on which bills.

        Without dates the period is the ``recent_days`` up to the latest saved
        speech in the chosen house. Speeches by any member count toward the
        period's sitting days, but only members matching the name, party and
        electorate filters are ranked.
        """
        with closing(self._connect()) as connection:
            window = _activity_window(connection, house, date_from, date_to, recent_days)
            if window is None:
                return MemberActivity(
                    date_from=None,
                    date_to=None,
                    previous_from=None,
                    previous_to=None,
                    sitting_dates=[],
                    speech_count=0,
                    speaker_count=0,
                    word_count=0,
                    interjection_count=0,
                    members=[],
                    risers=[],
                    interjectors=[],
                    interrupted=[],
                    bills=[],
                    parties=[],
                )
            start, end, previous_start, previous_end = window
            scope_filters = SpeechFilters(house=house, date_from=start, date_to=end)
            scope_where, scope_values = _where_clause(scope_filters)
            member_where, member_values = _where_clause(
                SpeechFilters(party=party, electorate=electorate),
            )
            if query:
                name_sql, name_values = _member_name_clause(query)
                member_where += f" AND {name_sql}"
                member_values = (*member_values, *name_values)
            prefix = _scope_parts_sql(
                f"SELECT s.* FROM ({_SPEECHES_SQL}) AS s WHERE {scope_where}",  # noqa: S608
            ) + _members_sql(member_where)
            params = (*scope_values, *member_values)
            member_rows = connection.execute(
                f"""
                {prefix},
                spoken AS (
                    SELECT talker_id,
                           SUM(CASE WHEN is_main THEN words ELSE 0 END) AS word_count,
                           SUM(CASE WHEN speech_part_type = 'interjection'
                                    THEN 1 ELSE 0 END) AS interjections_made
                    FROM scope_parts GROUP BY talker_id
                ),
                received AS (
                    SELECT main_talker_id AS talker_id, COUNT(*) AS interjections_received
                    FROM scope_parts WHERE speech_part_type = 'interjection'
                    GROUP BY main_talker_id
                ),
                given AS (
                    SELECT talker_id, COUNT(*) AS speech_count,
                           COUNT(DISTINCT date) AS sitting_day_count
                    FROM scope_speeches GROUP BY talker_id
                )
                SELECT t.talker_id, t.talker_name, t.first_name, t.last_name,
                       NULLIF(t.party, '') AS party, NULLIF(t.electorate, '') AS electorate,
                       {_SPEAKER_NAME_SQL} AS speaker_name,
                       COALESCE(given.speech_count, 0) AS speech_count,
                       COALESCE(given.sitting_day_count, 0) AS sitting_day_count,
                       COALESCE(spoken.word_count, 0) AS word_count,
                       COALESCE(spoken.interjections_made, 0) AS interjections_made,
                       COALESCE(received.interjections_received, 0) AS interjections_received
                FROM members AS t
                LEFT JOIN given ON given.talker_id = t.talker_id
                LEFT JOIN spoken ON spoken.talker_id = t.talker_id
                LEFT JOIN received ON received.talker_id = t.talker_id
                WHERE given.speech_count > 0 OR spoken.interjections_made > 0
                """,  # noqa: S608
                params,
            ).fetchall()
            day_rows = connection.execute(
                f"""
                {prefix}
                SELECT s.talker_id, s.date, COUNT(*) AS speech_count
                FROM scope_speeches AS s
                JOIN members AS m ON m.talker_id = s.talker_id
                GROUP BY s.talker_id, s.date
                ORDER BY s.date
                """,  # noqa: S608
                params,
            ).fetchall()
            sitting_dates = [
                str(row[0])
                for row in connection.execute(
                    f"{prefix} SELECT DISTINCT date FROM scope_speeches ORDER BY date",  # noqa: S608
                    params,
                )
            ]
            previous_where, previous_values = _where_clause(
                SpeechFilters(house=house, date_from=previous_start, date_to=previous_end),
            )
            previous_counts = {
                str(row["talker_id"]): int(row["speech_count"])
                for row in connection.execute(
                    f"""
                    SELECT s.talker_id, COUNT(*) AS speech_count
                    FROM ({_SPEECHES_SQL}) AS s
                    WHERE {previous_where}
                    GROUP BY s.talker_id
                    """,  # noqa: S608
                    previous_values,
                )
            }
            interjection_count = int(
                connection.execute(
                    f"""
                    {prefix}
                    SELECT COUNT(*) FROM scope_parts AS p
                    JOIN members AS m ON m.talker_id = p.talker_id
                    WHERE p.speech_part_type = 'interjection'
                    """,  # noqa: S608
                    params,
                ).fetchone()[0],
            )
            bills = _active_bills(connection, prefix, params, bill_limit, voice_limit)

        days_by_member: dict[str, list[MemberDay]] = {}
        for row in day_rows:
            days_by_member.setdefault(str(row["talker_id"]), []).append(
                MemberDay(date=str(row["date"]), speech_count=int(row["speech_count"])),
            )
        records = [
            MemberActivityRecord(
                talker_id=str(row["talker_id"]),
                speaker_name=_part_speaker_name(row) or str(row["talker_id"]),
                party=_optional_text(row["party"]),
                electorate=_optional_text(row["electorate"]),
                speech_count=int(row["speech_count"]),
                word_count=int(row["word_count"]),
                sitting_day_count=int(row["sitting_day_count"]),
                interjections_made=int(row["interjections_made"]),
                interjections_received=int(row["interjections_received"]),
                previous_speech_count=previous_counts.get(str(row["talker_id"]), 0),
                days=days_by_member.get(str(row["talker_id"]), []),
            )
            for row in member_rows
        ]
        speakers = [record for record in records if record.speech_count > 0]
        return MemberActivity(
            date_from=start,
            date_to=end,
            previous_from=previous_start,
            previous_to=previous_end,
            sitting_dates=sitting_dates,
            speech_count=sum(record.speech_count for record in records),
            speaker_count=len(speakers),
            word_count=sum(record.word_count for record in records),
            interjection_count=interjection_count,
            members=_ranked(speakers, lambda r: (r.word_count, r.speech_count))[:member_limit],
            risers=_ranked(
                [r for r in speakers if r.speech_count > r.previous_speech_count],
                lambda r: (r.speech_count - r.previous_speech_count, r.speech_count),
            )[:list_limit],
            interjectors=_ranked(
                [r for r in records if r.interjections_made > 0],
                lambda r: (r.interjections_made, r.word_count),
            )[:list_limit],
            interrupted=_ranked(
                [r for r in speakers if r.interjections_received > 0],
                lambda r: (r.interjections_received, r.word_count),
            )[:list_limit],
            bills=bills,
            parties=_activity_party_shares(speakers),
        )

    def list_bills(
        self,
        filters: SpeechFilters,
        *,
        page: int,
        page_size: int,
        sort: BillSort = BillSort.SPEECHES,
        direction: SortDirection = SortDirection.DESC,
    ) -> BillPage:
        """Return bill references aggregated from the speeches given in their debates.

        Bills are ordered by the chosen count, then by speech count and latest
        speech date (most first), then by bill id so pages stay stable.
        """
        where_sql, values = _where_clause(filters, include_query=False)
        if filters.query:
            where_sql += (
                " AND (bills.value LIKE ? ESCAPE '\\' "
                "OR s.subdebate_1_title LIKE ? ESCAPE '\\' "
                "OR s.subdebate_2_title LIKE ? ESCAPE '\\')"
            )
            pattern = f"%{_escape_like(filters.query)}%"
            values = (*values, pattern, pattern, pattern)
        offset = (page - 1) * page_size
        order_sql = (
            f"{_BILL_SORT_COLUMNS[sort]} {direction.value.upper()}, "
            "speech_count DESC, latest_date DESC, bills.value"
        )
        join_sql = f"""
            FROM ({_SPEECHES_SQL}) AS s
            JOIN json_each(COALESCE(s.bill_ids, '[]')) AS bills
        """
        with closing(self._connect()) as connection:
            total = int(
                connection.execute(
                    f"SELECT COUNT(DISTINCT bills.value) {join_sql} WHERE {where_sql}",
                    values,
                ).fetchone()[0],
            )
            rows = connection.execute(
                f"""
                {_BILL_SELECT_SQL}
                {join_sql}
                WHERE {where_sql}
                GROUP BY bills.value
                ORDER BY {order_sql}
                LIMIT ? OFFSET ?
                """,
                (*values, page_size, offset),
            ).fetchall()
        return BillPage(
            items=[_bill_record(row) for row in rows],
            page=page,
            page_size=page_size,
            total=total,
        )

    def get_bill(self, bill_id: str) -> BillRecord | None:
        """Summarize the speeches given in debates on one bill."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                f"""
                {_BILL_SELECT_SQL}
                FROM ({_SPEECHES_SQL}) AS s
                JOIN json_each(COALESCE(s.bill_ids, '[]')) AS bills
                WHERE bills.value = ?
                GROUP BY bills.value
                """,
                (bill_id,),
            ).fetchone()
        return _bill_record(row) if row is not None else None

    def get_bill_debate_summary(
        self,
        bill_id: str,
        *,
        speaker_limit: int = 10,
    ) -> BillDebateSummary | None:
        """Summarize where, when, and by whom one bill was debated, or None if it never was."""
        params = (bill_id,)
        with closing(self._connect()) as connection:
            speech_count = connection.execute(
                f"{_BILL_PARTS_SQL} SELECT COUNT(*) FROM scope_speeches",  # noqa: S608
                params,
            ).fetchone()
            if int(speech_count[0]) == 0:
                return None
            word_count, interjection_count = _scope_totals(connection, _BILL_PARTS_SQL, params)
            sitting_rows = connection.execute(
                f"""
                {_BILL_PARTS_SQL}
                SELECT date, house, chamber, COUNT(*) AS speech_count,
                       COUNT(DISTINCT talker_id) AS speaker_count
                FROM scope_speeches
                GROUP BY date, house, chamber
                ORDER BY date, house, chamber
                """,  # noqa: S608
                params,
            ).fetchall()
            stage_rows = connection.execute(
                f"""
                {_BILL_PARTS_SQL}
                SELECT COALESCE(NULLIF(subdebate_2_title, ''), subdebate_1_title) AS title,
                       COUNT(*) AS speech_count, MIN(date) AS first_date,
                       MAX(date) AS latest_date
                FROM scope_speeches
                GROUP BY title
                ORDER BY first_date, latest_date, title
                """,  # noqa: S608
                params,
            ).fetchall()
            parties = _party_shares(connection, _BILL_PARTS_SQL, params)
            speakers = _speaker_shares(connection, _BILL_PARTS_SQL, params, speaker_limit)
            interjections = _interjection_flows(connection, _BILL_PARTS_SQL, params)
        return BillDebateSummary(
            bill_id=bill_id,
            word_count=word_count,
            interjection_count=interjection_count,
            sittings=[
                BillSitting(
                    date=str(row["date"]),
                    house=str(row["house"]),
                    chamber=str(row["chamber"]),
                    speech_count=int(row["speech_count"]),
                    speaker_count=int(row["speaker_count"]),
                )
                for row in sitting_rows
            ],
            parties=parties,
            speakers=speakers,
            stages=[
                BillStage(
                    title=str(row["title"]),
                    speech_count=int(row["speech_count"]),
                    first_date=str(row["first_date"]),
                    latest_date=str(row["latest_date"]),
                )
                for row in stage_rows
            ],
            interjections=interjections,
        )

    def latest_sitting_date(self) -> str | None:
        """Return the most recent date on which any saved speech was given."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                f"SELECT MAX(date) FROM {PARTS_TABLE} WHERE type = 'speech' AND part_seq = 0",  # noqa: S608
            ).fetchone()
        return _optional_text(row[0])

    def get_sitting_day_summary(
        self,
        sitting_date: str,
        *,
        speaker_limit: int = 10,
        speech_limit: int = 5,
    ) -> SittingDaySummary | None:
        """Summarize what Parliament did on one date in every house, or None if nothing sat."""
        params = (sitting_date,)
        with closing(self._connect()) as connection:
            speech_rows = connection.execute(
                f"""
                {_SITTING_PARTS_SQL},
                speech_totals AS (
                    SELECT speech_id,
                           SUM(CASE WHEN is_main THEN words ELSE 0 END) AS word_count,
                           SUM(CASE WHEN speech_part_type = 'interjection'
                                    THEN 1 ELSE 0 END) AS interjection_count
                    FROM scope_parts GROUP BY speech_id
                )
                SELECT s.speech_id, s.house, s.chamber, s.debate_seq, s.debate_category,
                       s.subdebate_1_seq, s.subdebate_1_title, s.subdebate_2_title,
                       s.bill_ids, s.talker_id, NULLIF(s.party, '') AS party,
                       s.first_name, s.last_name, s.talker_name,
                       COALESCE(w.word_count, 0) AS word_count,
                       COALESCE(w.interjection_count, 0) AS interjection_count
                FROM scope_speeches AS s
                LEFT JOIN speech_totals AS w ON w.speech_id = s.speech_id
                ORDER BY s.house, s.chamber, s.debate_seq, s.subdebate_1_seq, s.speech_seq
                """,  # noqa: S608
                params,
            ).fetchall()
            if not speech_rows:
                return None
            word_count, interjection_count = _scope_totals(connection, _SITTING_PARTS_SQL, params)
            parties = _party_shares(connection, _SITTING_PARTS_SQL, params)
            speakers = _speaker_shares(connection, _SITTING_PARTS_SQL, params, speaker_limit)
            interjections = _interjection_flows(connection, _SITTING_PARTS_SQL, params)
            division_counts = sqlite_divisions.count_divisions_by_debate(connection, sitting_date)
            neighbours = connection.execute(
                f"""
                SELECT
                    (SELECT MAX(date) FROM {PARTS_TABLE}
                     WHERE type = 'speech' AND part_seq = 0 AND date < ?) AS previous_date,
                    (SELECT MIN(date) FROM {PARTS_TABLE}
                     WHERE type = 'speech' AND part_seq = 0 AND date > ?) AS next_date
                """,  # noqa: S608
                (sitting_date, sitting_date),
            ).fetchone()

        speeches = [_sitting_speech(row) for row in speech_rows]
        debates = _sitting_debates(sitting_date, speech_rows, division_counts)
        return SittingDaySummary(
            date=sitting_date,
            previous_date=_optional_text(neighbours["previous_date"]),
            next_date=_optional_text(neighbours["next_date"]),
            speech_count=len(speeches),
            speaker_count=len({speech.talker_id for speech in speeches}),
            word_count=word_count,
            interjection_count=interjection_count,
            bill_ids=sorted({bill for debate in debates for bill in debate.bill_ids}),
            chambers=_sitting_chambers(speeches, debates),
            debates=debates,
            parties=parties,
            speakers=speakers,
            interjections=interjections,
            liveliest_speeches=sorted(
                (speech for speech in speeches if speech.interjection_count > 0),
                key=lambda speech: (-speech.interjection_count, -speech.word_count),
            )[:speech_limit],
        )

    def get_passage_source(self, part_id: str) -> PassageSource | None:
        """Return one stored speech part with its talker and sitting details."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                f"""
                SELECT p.id, p.speech_id, p.talker_id, p.speech_content, p.date,
                       p.house, p.chamber, {_SPEAKER_NAME_SQL} AS speaker_name
                FROM {PARTS_TABLE} AS p
                LEFT JOIN {TALKERS_TABLE} AS t ON t.id = p.talker_id
                WHERE p.id = ?
                """,  # noqa: S608
                (part_id,),
            ).fetchone()
        if row is None:
            return None
        return PassageSource(
            part_id=str(row["id"]),
            speech_id=str(row["speech_id"]),
            talker_id=str(row["talker_id"]),
            speaker_name=_part_speaker_name(row),
            date=str(row["date"]),
            house=_optional_text(row["house"]),
            chamber=_optional_text(row["chamber"]),
            content=str(row["speech_content"]),
        )

    def list_divisions(
        self,
        filters: DivisionFilters,
        *,
        page: int,
        page_size: int,
        sort: DivisionSort = DivisionSort.DATE,
        direction: SortDirection = SortDirection.DESC,
    ) -> DivisionPage:
        """Return a filtered page of divisions in the chosen order; empty before any are saved."""
        with closing(self._connect()) as connection:
            return sqlite_divisions.list_divisions(
                connection,
                filters,
                page=page,
                page_size=page_size,
                sort=sort,
                descending=direction is SortDirection.DESC,
            )

    def get_debate(self, debate: str) -> DebateRecord | None:
        """Rebuild one item of business in running order: its speeches and divisions.

        Each speech is shown by its opening; each division with its question,
        tally and votes, in the place it was held. None when nothing is saved for it.
        """
        place = parse_debate_id(debate)
        if place is None:
            return None
        sitting_date, house, chamber, debate_seq = place
        with closing(self._connect()) as connection:
            speech_rows = connection.execute(
                f"""
                SELECT s.*,
                       (SELECT COUNT(*) FROM {PARTS_TABLE} AS p
                        WHERE p.speech_id = s.speech_id) AS part_count,
                       (SELECT COUNT(*) FROM {PARTS_TABLE} AS p
                        WHERE p.speech_id = s.speech_id
                          AND p.speech_part_type = 'interjection') AS interjection_count
                FROM ({_SPEECHES_SQL}) AS s
                WHERE s.date = ? AND s.house = ? AND s.chamber = ? AND s.debate_seq = ?
                """,  # noqa: S608
                (sitting_date, house, chamber, debate_seq),
            ).fetchall()
            divisions = sqlite_divisions.list_debate_divisions(
                connection,
                sitting_date,
                house,
                chamber,
                debate_seq,
            )
        if not speech_rows and not divisions:
            return None
        placed: list[tuple[tuple[int, int, int], DebateItem]] = []
        for row in speech_rows:
            speech = _speech_summary(row)
            placed.append(
                (
                    (
                        int(row["subdebate_1_seq"]) if row["subdebate_1_seq"] is not None else -1,
                        int(row["subdebate_2_seq"]) if row["subdebate_2_seq"] is not None else -1,
                        int(row["speech_seq"]),
                    ),
                    DebateItem(
                        kind="speech",
                        topic=_optional_text(row["subdebate_1_title"]),
                        stage=_optional_text(row["subdebate_2_title"]),
                        speech=speech,
                        division=None,
                    ),
                ),
            )
        for division_place, record in divisions:
            placed.append(
                (
                    division_place,
                    DebateItem(
                        kind="division",
                        topic=record.division.title,
                        stage=record.division.stage,
                        speech=None,
                        division=record,
                    ),
                ),
            )
        items = [item for _, item in sorted(placed, key=lambda entry: entry[0])]
        first_speech = speech_rows[0] if speech_rows else None
        first_division = divisions[0][1].division if divisions else None
        category = (
            str(first_speech["debate_category"])
            if first_speech is not None
            else first_division.debate_category if first_division is not None else ""
        )
        topics = list(dict.fromkeys(item.topic for item in items if item.topic))
        bill_ids = list(
            dict.fromkeys(
                bill
                for item in items
                for bill in (
                    item.speech.bill_ids
                    if item.speech is not None
                    else item.division.division.bill_ids
                    if item.division is not None
                    else []
                )
            ),
        )
        return DebateRecord(
            debate_id=debate,
            date=sitting_date,
            house=house,
            chamber=chamber,
            debate_category=category,
            title=topics[0] if len(topics) == 1 else category,
            topics=topics,
            bill_ids=bill_ids,
            speech_count=sum(1 for item in items if item.kind == "speech"),
            division_count=sum(1 for item in items if item.kind == "division"),
            items=items,
        )

    def list_proceedings(
        self,
        filters: SpeechFilters,
        *,
        bill_id: str | None = None,
        debate: str | None = None,
        include_divisions: bool,
        page: int,
        page_size: int,
        direction: SortDirection = SortDirection.ASC,
    ) -> ProceedingsPage:
        """Return speeches and divisions as one list, in the order they were taken.

        Scoped to a bill, to one item of business (a debate id), or both.
        Speeches match the text search by their words, speaker or headings;
        divisions by their question or headings. Earliest first unless asked otherwise.
        """
        speech_where, speech_values = _where_clause(replace(filters, bill_id=bill_id))
        division_where, division_values = sqlite_divisions.division_where_clause(
            DivisionFilters(
                bill_id=bill_id,
                date_from=filters.date_from,
                date_to=filters.date_to,
                query=filters.query,
            ),
        )
        if debate is not None:
            place = parse_debate_id(debate)
            if place is None:
                return ProceedingsPage(items=[], page=page, page_size=page_size, total=0)
            sitting_date, house, chamber, debate_seq = place
            speech_where += (
                " AND substr(s.date, 1, 10) = ? AND s.house = ?"
                " AND s.chamber = ? AND s.debate_seq = CAST(? AS INTEGER)"
            )
            speech_values = (*speech_values, sitting_date, house, chamber, str(debate_seq))
            division_where += (
                " AND substr(d.date, 1, 10) = ? AND d.house = ?"
                " AND d.chamber = ? AND d.debate_seq = CAST(? AS INTEGER)"
            )
            division_values = (*division_values, sitting_date, house, chamber, str(debate_seq))
        order = direction.value.upper()
        with closing(self._connect()) as connection:
            selects = [
                f"""
                SELECT 'speech' AS kind, s.speech_id AS item_id, s.date, s.house, s.chamber,
                       s.debate_seq, COALESCE(s.subdebate_1_seq, -1) AS s1,
                       COALESCE(s.subdebate_2_seq, -1) AS s2, s.speech_seq AS seq,
                       s.subdebate_1_title AS topic, s.subdebate_2_title AS stage
                FROM ({_SPEECHES_SQL}) AS s
                WHERE {speech_where}
                """,  # noqa: S608
            ]
            values: tuple[str, ...] = speech_values
            if include_divisions and sqlite_divisions.divisions_available(connection):
                selects.append(
                    f"""
                    SELECT 'division' AS kind, d.id AS item_id, d.date, d.house, d.chamber,
                           d.debate_seq, COALESCE(d.subdebate_1_seq, -1) AS s1,
                           COALESCE(d.subdebate_2_seq, -1) AS s2, d.speech_seq AS seq,
                           d.subdebate_1_title AS topic, d.subdebate_2_title AS stage
                    FROM {sqlite_divisions.DIVISIONS_TABLE} AS d
                    WHERE {division_where}
                    """,  # noqa: S608
                )
                values = (*values, *division_values)
            union_sql = " UNION ALL ".join(selects)
            total = int(
                connection.execute(
                    f"SELECT COUNT(*) FROM ({union_sql})",  # noqa: S608
                    values,
                ).fetchone()[0],
            )
            rows = connection.execute(
                f"""
                SELECT * FROM ({union_sql})
                ORDER BY date {order}, house, chamber, debate_seq {order}, s1 {order},
                         s2 {order}, seq {order}
                LIMIT ? OFFSET ?
                """,  # noqa: S608
                (*values, page_size, (page - 1) * page_size),
            ).fetchall()
            speeches = self._speech_summaries(
                connection,
                [str(row["item_id"]) for row in rows if row["kind"] == "speech"],
            )
            divisions = {
                str(row["item_id"]): sqlite_divisions.get_division(connection, str(row["item_id"]))
                for row in rows
                if row["kind"] == "division"
            }
        items: list[ProceedingItem] = []
        for row in rows:
            item_id = str(row["item_id"])
            debate_of_step = sqlite_divisions.debate_id(
                str(row["date"]),
                str(row["house"]),
                str(row["chamber"]),
                int(row["debate_seq"]),
            )
            speech = speeches.get(item_id) if row["kind"] == "speech" else None
            division = divisions.get(item_id) if row["kind"] == "division" else None
            if speech is None and division is None:
                continue
            items.append(
                ProceedingItem(
                    kind="speech" if speech is not None else "division",
                    debate_id=debate_of_step,
                    topic=_optional_text(row["topic"]),
                    stage=_optional_text(row["stage"]),
                    speech=speech,
                    division=division,
                ),
            )
        return ProceedingsPage(items=items, page=page, page_size=page_size, total=total)

    @staticmethod
    def _speech_summaries(
        connection: sqlite3.Connection,
        speech_ids: list[str],
    ) -> dict[str, SpeechSummary]:
        """Look up list summaries for the given speeches, keyed by speech id."""
        if not speech_ids:
            return {}
        placeholders = ", ".join("?" for _ in speech_ids)
        speech_rows = connection.execute(
            f"""
            SELECT s.*,
                   (SELECT COUNT(*) FROM {PARTS_TABLE} AS p
                    WHERE p.speech_id = s.speech_id) AS part_count,
                   (SELECT COUNT(*) FROM {PARTS_TABLE} AS p
                    WHERE p.speech_id = s.speech_id
                      AND p.speech_part_type = 'interjection') AS interjection_count
            FROM ({_SPEECHES_SQL}) AS s
            WHERE s.speech_id IN ({placeholders})
            """,  # noqa: S608
            speech_ids,
        ).fetchall()
        return {str(row["speech_id"]): _speech_summary(row) for row in speech_rows}

    def get_division(self, division_id: str) -> DivisionRecord | None:
        """Return one division with every recorded vote and each party's line, or None."""
        with closing(self._connect()) as connection:
            return sqlite_divisions.get_division(connection, division_id)

    def get_member_votes(
        self,
        talker_id: str,
        *,
        page: int,
        page_size: int,
        against_party_only: bool = False,
    ) -> MemberVotingRecord:
        """Return how one member voted in divisions, newest first."""
        with closing(self._connect()) as connection:
            return sqlite_divisions.get_member_votes(
                connection,
                talker_id,
                page=page,
                page_size=page_size,
                against_party_only=against_party_only,
            )

    def _connect(self) -> sqlite3.Connection:
        """Open a read-only connection and check that speech parts have been saved."""
        connection = sqlite3.connect(self._database_uri, uri=True)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        tables = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name IN (?, ?)",
                (PARTS_TABLE, TALKERS_TABLE),
            )
        }
        if tables != {PARTS_TABLE, TALKERS_TABLE}:
            connection.close()
            raise SpeechCorpusUnavailableError(
                "No Hansard speech parts are saved yet. "
                "Run `ddd-policy-tracer hansard save-parts` to save them.",
            )
        return connection

    @staticmethod
    def _distinct(connection: sqlite3.Connection, column: str) -> list[str]:
        """Return ordered non-empty values of one known speech column."""
        allowed = {"party", "electorate", "house", "debate_category"}
        if column not in allowed:
            raise ValueError(f"Unsupported speech metadata column: {column}")
        rows = connection.execute(
            f"""
            SELECT DISTINCT {column}
            FROM ({_SPEECHES_SQL})
            WHERE {column} IS NOT NULL AND {column} != ''
            ORDER BY {column} COLLATE NOCASE
            """,  # noqa: S608
        ).fetchall()
        return [str(row[0]) for row in rows]


_BILL_SELECT_SQL = """
    SELECT bills.value AS bill_id,
           MAX(s.subdebate_1_title) AS associated_debate_title,
           COUNT(*) AS speech_count,
           COUNT(DISTINCT s.talker_id) AS speaker_count,
           COUNT(DISTINCT s.date || ':' || s.house) AS sitting_day_count,
           MAX(s.date) AS latest_date
"""


def _scope_parts_sql(scope_speeches_sql: str) -> str:
    """Build CTEs over one scope of speeches and every part of them.

    ``scope_speeches`` holds the chosen speeches; ``scope_parts`` holds each of
    their parts with its word count and whether the speech's main speaker said
    it. Later CTEs may follow with a comma.
    """
    return f"""
    WITH scope_speeches AS ({scope_speeches_sql}),
    scope_parts AS (
        SELECT p.speech_id, p.talker_id, p.speech_part_type, p.date,
               bs.talker_id AS main_talker_id,
               p.speech_part_type != 'interjection' AND p.talker_id = bs.talker_id AS is_main,
               CASE WHEN TRIM(p.speech_content) = '' THEN 0
                    ELSE LENGTH(TRIM(p.speech_content))
                         - LENGTH(REPLACE(TRIM(p.speech_content), ' ', '')) + 1
               END AS words
        FROM {PARTS_TABLE} AS p
        JOIN scope_speeches AS bs ON bs.speech_id = p.speech_id
    )
"""  # noqa: S608


# The speeches given in one bill's debates and their parts. Bound to the bill id.
_BILL_PARTS_SQL = _scope_parts_sql(
    f"""
        SELECT DISTINCT s.*
        FROM ({_SPEECHES_SQL}) AS s
        JOIN json_each(COALESCE(s.bill_ids, '[]')) AS bills
        WHERE bills.value = ?
    """,  # noqa: S608
)

# The speeches given on one sitting date, in every house, and their parts. Bound to the date.
_SITTING_PARTS_SQL = _scope_parts_sql(
    f"SELECT s.* FROM ({_SPEECHES_SQL}) AS s WHERE s.date = ?",  # noqa: S608
)


def _members_sql(member_where: str) -> str:
    """Add a ``members`` CTE of the talkers matching a predicate, the chair left out."""
    return f""",
    members AS (
        SELECT s.* FROM (
            SELECT id AS talker_id, name, name AS talker_name, first_name, last_name,
                   party, electorate
            FROM {TALKERS_TABLE}
        ) AS s
        WHERE {member_where} AND s.talker_id != '{PRESIDING_OFFICER_ID}'
    )
"""  # noqa: S608


def _activity_window(
    connection: sqlite3.Connection,
    house: str | None,
    date_from: str | None,
    date_to: str | None,
    recent_days: int,
) -> tuple[str, str, str, str] | None:
    """Settle a period and the equally long one before it; None when nothing was said.

    A missing end is the latest saved speech in the house; a missing start
    reaches back ``recent_days`` from the end, the end day included.
    """
    if date_to is None:
        where_sql, values = _where_clause(SpeechFilters(house=house))
        latest = connection.execute(
            f"SELECT MAX(s.date) FROM ({_SPEECHES_SQL}) AS s WHERE {where_sql}",  # noqa: S608
            values,
        ).fetchone()[0]
        if latest is None:
            return None
        date_to = str(latest)
    end = date.fromisoformat(date_to)
    start = (
        date.fromisoformat(date_from)
        if date_from
        else end - timedelta(days=max(recent_days, 1) - 1)
    )
    if start > end:
        start = end
    length = end - start + timedelta(days=1)
    previous_end = start - timedelta(days=1)
    previous_start = previous_end - length + timedelta(days=1)
    return (
        start.isoformat(),
        end.isoformat(),
        previous_start.isoformat(),
        previous_end.isoformat(),
    )


def _ranked(
    records: list[MemberActivityRecord],
    key: Callable[[MemberActivityRecord], tuple[int, int]],
) -> list[MemberActivityRecord]:
    """Order members by a measure, most first, then by name so ties read alphabetically."""
    return sorted(
        records,
        key=lambda record: (*(-value for value in key(record)), record.speaker_name),
    )


def _activity_party_shares(speakers: list[MemberActivityRecord]) -> list[PartyShare]:
    """Share the period's speeches and words between the members' parties."""
    shares: dict[str | None, list[int]] = {}
    for record in speakers:
        totals = shares.setdefault(record.party, [0, 0, 0])
        totals[0] += record.speech_count
        totals[1] += 1
        totals[2] += record.word_count
    return sorted(
        (
            PartyShare(
                party=party,
                speech_count=speech_count,
                speaker_count=speaker_count,
                word_count=word_count,
            )
            for party, (speech_count, speaker_count, word_count) in shares.items()
        ),
        key=lambda share: (-share.word_count, -share.speech_count, share.party or "~"),
    )


def _active_bills(
    connection: sqlite3.Connection,
    prefix: str,
    params: tuple[str, ...],
    bill_limit: int,
    voice_limit: int,
) -> list[ActiveBill]:
    """Rank the bills the chosen members spoke on most in a period, with who said most."""
    bill_speeches = f"""
        {prefix},
        speech_words AS (
            SELECT speech_id, SUM(words) AS words FROM scope_parts
            WHERE is_main GROUP BY speech_id
        ),
        bill_speeches AS (
            SELECT DISTINCT bills.value AS bill_id, s.speech_id, s.talker_id, s.date,
                   s.subdebate_1_title, COALESCE(w.words, 0) AS words
            FROM scope_speeches AS s
            JOIN json_each(COALESCE(s.bill_ids, '[]')) AS bills
            JOIN members AS m ON m.talker_id = s.talker_id
            LEFT JOIN speech_words AS w ON w.speech_id = s.speech_id
        )
    """  # noqa: S608
    bill_rows = connection.execute(
        f"""
        {bill_speeches}
        SELECT bill_id, MAX(subdebate_1_title) AS title, COUNT(*) AS speech_count,
               COUNT(DISTINCT talker_id) AS speaker_count, SUM(words) AS word_count,
               MAX(date) AS latest_date
        FROM bill_speeches
        GROUP BY bill_id
        ORDER BY speech_count DESC, word_count DESC, latest_date DESC, bill_id
        LIMIT ?
        """,  # noqa: S608
        (*params, bill_limit),
    ).fetchall()
    if not bill_rows:
        return []
    bill_ids = [str(row["bill_id"]) for row in bill_rows]
    placeholders = ", ".join("?" for _ in bill_ids)
    voice_rows = connection.execute(
        f"""
        {bill_speeches}
        SELECT b.bill_id, b.talker_id, COUNT(*) AS speech_count,
               SUM(b.words) AS word_count, NULLIF(t.party, '') AS party,
               t.talker_name, {_SPEAKER_NAME_SQL} AS speaker_name
        FROM bill_speeches AS b
        JOIN members AS t ON t.talker_id = b.talker_id
        WHERE b.bill_id IN ({placeholders})
        GROUP BY b.bill_id, b.talker_id
        ORDER BY word_count DESC, speech_count DESC, b.talker_id
        """,  # noqa: S608
        (*params, *bill_ids),
    ).fetchall()
    voices: dict[str, list[BillVoice]] = {}
    for row in voice_rows:
        voices.setdefault(str(row["bill_id"]), []).append(
            BillVoice(
                talker_id=str(row["talker_id"]),
                speaker_name=_part_speaker_name(row) or str(row["talker_id"]),
                party=_optional_text(row["party"]),
                speech_count=int(row["speech_count"]),
                word_count=int(row["word_count"]),
            ),
        )
    return [
        ActiveBill(
            bill_id=str(row["bill_id"]),
            title=_optional_text(row["title"]),
            speech_count=int(row["speech_count"]),
            speaker_count=int(row["speaker_count"]),
            word_count=int(row["word_count"]),
            latest_date=str(row["latest_date"]),
            voices=voices.get(str(row["bill_id"]), [])[:voice_limit],
        )
        for row in bill_rows
    ]


def _scope_totals(
    connection: sqlite3.Connection,
    prefix: str,
    params: tuple[object, ...],
) -> tuple[int, int]:
    """Count the main speakers' words and the interjections across a scope of speeches."""
    row = connection.execute(
        f"""
        {prefix}
        SELECT COALESCE(SUM(CASE WHEN is_main THEN words END), 0) AS word_count,
               COALESCE(SUM(CASE WHEN speech_part_type = 'interjection'
                             THEN 1 END), 0) AS interjection_count
        FROM scope_parts
        """,  # noqa: S608
        params,
    ).fetchone()
    return int(row["word_count"]), int(row["interjection_count"])


def _party_shares(
    connection: sqlite3.Connection,
    prefix: str,
    params: tuple[object, ...],
) -> list[PartyShare]:
    """Share a scope's speeches and words between the main speakers' parties."""
    rows = connection.execute(
        f"""
        {prefix}
        SELECT NULLIF(s.party, '') AS party, COUNT(*) AS speech_count,
               COUNT(DISTINCT s.talker_id) AS speaker_count,
               COALESCE(SUM(w.words), 0) AS word_count
        FROM scope_speeches AS s
        LEFT JOIN (
            SELECT speech_id, SUM(words) AS words FROM scope_parts
            WHERE is_main GROUP BY speech_id
        ) AS w ON w.speech_id = s.speech_id
        GROUP BY NULLIF(s.party, '')
        ORDER BY word_count DESC, speech_count DESC, party
        """,  # noqa: S608
        params,
    ).fetchall()
    return [
        PartyShare(
            party=_optional_text(row["party"]),
            speech_count=int(row["speech_count"]),
            speaker_count=int(row["speaker_count"]),
            word_count=int(row["word_count"]),
        )
        for row in rows
    ]


def _speaker_shares(
    connection: sqlite3.Connection,
    prefix: str,
    params: tuple[object, ...],
    limit: int,
) -> list[SpeakerShare]:
    """Rank a scope's main speakers by words said, with the interruptions they made and took."""
    rows = connection.execute(
        f"""
        {prefix},
        spoken AS (
            SELECT talker_id, SUM(CASE WHEN is_main THEN words ELSE 0 END) AS word_count,
                   SUM(CASE WHEN speech_part_type = 'interjection'
                            THEN 1 ELSE 0 END) AS interjections_made
            FROM scope_parts GROUP BY talker_id
        ),
        received AS (
            SELECT main_talker_id AS talker_id, COUNT(*) AS interjections_received
            FROM scope_parts WHERE speech_part_type = 'interjection'
            GROUP BY main_talker_id
        ),
        speakers AS (
            SELECT talker_id, COUNT(*) AS speech_count,
                   MIN(date) AS first_date, MAX(date) AS latest_date
            FROM scope_speeches GROUP BY talker_id
        )
        SELECT speakers.*, COALESCE(spoken.word_count, 0) AS word_count,
               COALESCE(spoken.interjections_made, 0) AS interjections_made,
               COALESCE(received.interjections_received, 0) AS interjections_received,
               t.party, {_SPEAKER_NAME_SQL} AS speaker_name
        FROM speakers
        LEFT JOIN spoken ON spoken.talker_id = speakers.talker_id
        LEFT JOIN received ON received.talker_id = speakers.talker_id
        LEFT JOIN {TALKERS_TABLE} AS t ON t.id = speakers.talker_id
        ORDER BY word_count DESC, speech_count DESC, speakers.talker_id
        LIMIT ?
        """,  # noqa: S608
        (*params, limit),
    ).fetchall()
    return [
        SpeakerShare(
            talker_id=str(row["talker_id"]),
            speaker_name=_part_speaker_name(row) or str(row["talker_id"]),
            party=_optional_text(row["party"]),
            speech_count=int(row["speech_count"]),
            word_count=int(row["word_count"]),
            interjections_made=int(row["interjections_made"]),
            interjections_received=int(row["interjections_received"]),
            first_date=str(row["first_date"]),
            latest_date=str(row["latest_date"]),
        )
        for row in rows
    ]


def _interjection_flows(
    connection: sqlite3.Connection,
    prefix: str,
    params: tuple[object, ...],
) -> list[InterjectionFlow]:
    """Count interjections between parties in a scope, leaving out the partyless chair."""
    rows = connection.execute(
        f"""
        {prefix}
        SELECT interjector.party AS from_party, speaker.party AS to_party,
               COUNT(*) AS count
        FROM scope_parts AS p
        JOIN {TALKERS_TABLE} AS interjector ON interjector.id = p.talker_id
        JOIN {TALKERS_TABLE} AS speaker ON speaker.id = p.main_talker_id
        WHERE p.speech_part_type = 'interjection'
          AND interjector.party IS NOT NULL AND interjector.party != ''
          AND speaker.party IS NOT NULL AND speaker.party != ''
        GROUP BY interjector.party, speaker.party
        ORDER BY count DESC, from_party, to_party
        """,  # noqa: S608
        params,
    ).fetchall()
    return [
        InterjectionFlow(
            from_party=str(row["from_party"]),
            to_party=str(row["to_party"]),
            count=int(row["count"]),
        )
        for row in rows
    ]


def _sitting_speech(row: sqlite3.Row) -> SittingSpeech:
    """Convert a sitting date's speech row into a speech with its title and totals."""
    title = _optional_text(row["subdebate_2_title"]) or _optional_text(row["subdebate_1_title"])
    if _optional_text(row["subdebate_1_title"]) and _optional_text(row["subdebate_2_title"]):
        title = f"{row['subdebate_1_title']}: {row['subdebate_2_title']}"
    return SittingSpeech(
        speech_id=str(row["speech_id"]),
        house=str(row["house"]),
        chamber=str(row["chamber"]),
        debate_category=str(row["debate_category"]),
        title=title or str(row["debate_category"]),
        talker_id=str(row["talker_id"]),
        speaker_name=_display_name(row) or str(row["talker_id"]),
        party=_optional_text(row["party"]),
        word_count=int(row["word_count"]),
        interjection_count=int(row["interjection_count"]),
    )


def _sitting_debates(
    sitting_date: str,
    rows: list[sqlite3.Row],
    division_counts: dict[str, int] | None = None,
) -> list[SittingDebate]:
    """Group a sitting date's speech rows, already in running order, into debates."""
    groups: dict[tuple[str, str, int], list[sqlite3.Row]] = {}
    for row in rows:
        groups.setdefault(
            (str(row["house"]), str(row["chamber"]), int(row["debate_seq"])),
            [],
        ).append(
            row,
        )
    debates: list[SittingDebate] = []
    for (house, chamber, debate_seq), debate_rows in groups.items():
        topics = list(
            dict.fromkeys(
                str(row["subdebate_1_title"]) for row in debate_rows if row["subdebate_1_title"]
            ),
        )
        category = str(debate_rows[0]["debate_category"])
        party_words: dict[str | None, int] = {}
        for row in debate_rows:
            party = _optional_text(row["party"])
            party_words[party] = party_words.get(party, 0) + int(row["word_count"])
        debates.append(
            SittingDebate(
                debate_id=debate_id(sitting_date, house, chamber, debate_seq),
                house=house,
                chamber=chamber,
                debate_category=category,
                title=topics[0] if len(topics) == 1 else category,
                topics=topics,
                bill_ids=list(
                    dict.fromkeys(
                        bill for row in debate_rows for bill in _json_string_list(row["bill_ids"])
                    ),
                ),
                speech_count=len(debate_rows),
                speaker_count=len({row["talker_id"] for row in debate_rows}),
                word_count=sum(int(row["word_count"]) for row in debate_rows),
                interjection_count=sum(int(row["interjection_count"]) for row in debate_rows),
                parties=[
                    PartyWords(party=party, word_count=words)
                    for party, words in sorted(
                        party_words.items(),
                        key=lambda item: (-item[1], item[0] or ""),
                    )
                ],
                division_count=(division_counts or {}).get(
                    debate_id(sitting_date, house, chamber, debate_seq),
                    0,
                ),
            ),
        )
    return debates


def _sitting_chambers(
    speeches: list[SittingSpeech],
    debates: list[SittingDebate],
) -> list[SittingChamber]:
    """Total a sitting date's speeches and debates for each chamber that sat."""
    chambers: list[SittingChamber] = []
    for house, chamber in dict.fromkeys((speech.house, speech.chamber) for speech in speeches):
        in_chamber = [s for s in speeches if (s.house, s.chamber) == (house, chamber)]
        chambers.append(
            SittingChamber(
                house=house,
                chamber=chamber,
                debate_count=sum(1 for d in debates if (d.house, d.chamber) == (house, chamber)),
                speech_count=len(in_chamber),
                speaker_count=len({speech.talker_id for speech in in_chamber}),
                word_count=sum(speech.word_count for speech in in_chamber),
                interjection_count=sum(speech.interjection_count for speech in in_chamber),
            ),
        )
    return chambers


def _where_clause(
    filters: SpeechFilters,
    *,
    include_query: bool = True,
) -> tuple[str, tuple[str, ...]]:
    """Build a parameterized predicate over speech rows from browse filters."""
    clauses = ["1 = 1"]
    values: list[str] = []
    for column, value in (
        ("party", filters.party),
        ("electorate", filters.electorate),
        ("house", filters.house),
        ("debate_category", filters.category),
        ("talker_id", filters.speaker_id),
    ):
        if value:
            clauses.append(f"s.{column} = ?")
            values.append(value)
    if filters.bill_id:
        clauses.append(
            "EXISTS (SELECT 1 FROM json_each(COALESCE(s.bill_ids, '[]')) "
            "WHERE json_each.value = ?)",
        )
        values.append(filters.bill_id)
    if filters.date_from:
        clauses.append("s.date >= ?")
        values.append(filters.date_from)
    if filters.date_to:
        clauses.append("s.date <= ?")
        values.append(filters.date_to)
    if filters.query and include_query:
        clauses.append(
            "(s.subdebate_1_title LIKE ? ESCAPE '\\' "
            "OR s.subdebate_2_title LIKE ? ESCAPE '\\' "
            "OR s.talker_name LIKE ? ESCAPE '\\' "
            "OR EXISTS (SELECT 1 FROM hansard_speech_parts AS qp "
            "WHERE qp.speech_id = s.speech_id "
            "AND qp.speech_content LIKE ? ESCAPE '\\'))",
        )
        pattern = f"%{_escape_like(filters.query)}%"
        values.extend((pattern, pattern, pattern, pattern))
    return " AND ".join(clauses), tuple(values)


def _speech_summary(row: sqlite3.Row) -> SpeechSummary:
    """Convert a speech row into a summary with decoded titles and bill references."""
    keys = row.keys()
    return SpeechSummary(
        speech_id=str(row["speech_id"]),
        debate_id=debate_id(
            str(row["date"]),
            str(row["house"]),
            str(row["chamber"]),
            int(row["debate_seq"]),
        ),
        date=str(row["date"]),
        house=str(row["house"]),
        chamber=str(row["chamber"]),
        debate_category=str(row["debate_category"]),
        debate_titles=[
            str(title) for title in (row["subdebate_1_title"], row["subdebate_2_title"]) if title
        ],
        bill_ids=_json_string_list(row["bill_ids"]),
        talker_id=str(row["talker_id"]),
        speaker_name=_display_name(row),
        party=_optional_text(row["party"]),
        electorate=_optional_text(row["electorate"]),
        opening_text=str(row["speech_content"]),
        part_count=int(row["part_count"]) if "part_count" in keys else 1,
        interjection_count=(int(row["interjection_count"]) if "interjection_count" in keys else 0),
    )


def _speaker_record(row: sqlite3.Row) -> SpeakerRecord:
    """Convert a speaker row into a member record."""
    return SpeakerRecord(
        talker_id=str(row["talker_id"]),
        speaker_name=_part_speaker_name(row) or str(row["talker_id"]),
        party=_optional_text(row["party"]),
        electorate=_optional_text(row["electorate"]),
        house=_optional_text(row["house"]),
        speech_count=int(row["speech_count"]),
        interjection_count=int(row["interjection_count"]),
        latest_date=_optional_text(row["latest_date"]),
    )


def _bill_record(row: sqlite3.Row) -> BillRecord:
    """Convert an aggregated bill row into a bill record."""
    return BillRecord(
        bill_id=str(row["bill_id"]),
        associated_debate_title=_optional_text(row["associated_debate_title"]),
        speech_count=int(row["speech_count"]),
        speaker_count=int(row["speaker_count"]),
        sitting_day_count=int(row["sitting_day_count"]),
        latest_date=_optional_text(row["latest_date"]),
    )


def _display_name(row: sqlite3.Row) -> str | None:
    """Present a talker as "First Last", falling back to the stored Hansard name."""
    full_name = " ".join(part for part in (row["first_name"], row["last_name"]) if part).strip()
    return full_name or _optional_text(row["talker_name"])


def _part_speaker_name(row: sqlite3.Row) -> str | None:
    """Name who said a part, labelling the chair when Hansard gives it no personal name."""
    name = _optional_text(row["speaker_name"])
    if name is None and row["talker_id"] == PRESIDING_OFFICER_ID:
        return "Presiding officer"
    return name


def _json_string_list(value: object) -> list[str]:
    """Decode a stored JSON string array of bill identifiers."""
    if value is None:
        return []
    if not isinstance(value, str):
        raise TypeError("Speech part bill_ids must be stored as JSON text.")
    decoded = json.loads(value)
    if not isinstance(decoded, list) or not all(isinstance(item, str) for item in decoded):
        raise ValueError("Speech part bill_ids must contain a JSON string array.")
    return decoded


def _optional_text(value: object) -> str | None:
    """Represent a nullable or blank SQLite text value as an optional string."""
    return str(value) if value is not None and value != "" else None


def _member_name_clause(query: str) -> tuple[str, tuple[str, ...]]:
    """Match members whose names hold every word of the query, in any order.

    Hansard stores names as "Surname, First", so a search for "First Surname"
    is split into words and each word may match the stored name, the first or
    last name, or the talker id.
    """
    words = query.replace(",", " ").split()
    clauses: list[str] = []
    values: list[str] = []
    for word in words:
        clauses.append(
            "(s.talker_name LIKE ? ESCAPE '\\' "
            "OR s.first_name LIKE ? ESCAPE '\\' "
            "OR s.last_name LIKE ? ESCAPE '\\' "
            "OR s.talker_id LIKE ? ESCAPE '\\')",
        )
        pattern = f"%{_escape_like(word)}%"
        values.extend((pattern, pattern, pattern, pattern))
    if not clauses:
        return "1 = 1", ()
    return " AND ".join(clauses), tuple(values)


def _escape_like(value: str) -> str:
    """Escape SQL LIKE wildcards so searches treat user text literally."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class SQLitePageContextCatalog:
    """Resolve page context identities and speech parts from the saved Hansard parts."""

    def __init__(self, database_path: Path) -> None:
        """Read pages through the speech explorer bound to the same database."""
        self._explorer = SQLiteSpeechExplorer(database_path)

    def page_subject(self, kind: PageContextKind, page_id: str) -> PageSubject | None:
        """Return the page's canonical label, or None when it is not saved."""
        if kind == "speech":
            speech = self._explorer.get_speech(page_id)
            if speech is None:
                return None
            title = speech.debate_titles[0] if speech.debate_titles else speech.debate_category
            label = " · ".join(
                value for value in (title, speech.speaker_name, speech.date) if value
            )
            return PageSubject(
                kind=kind,
                id=page_id,
                label=label,
                main_talker_id=speech.talker_id,
            )
        if kind == "member":
            speaker = self._explorer.get_speaker(page_id)
            if speaker is None:
                return None
            return PageSubject(kind=kind, id=page_id, label=speaker.speaker_name)
        bill = self._explorer.get_bill(page_id)
        if bill is None:
            return None
        return PageSubject(kind=kind, id=page_id, label=bill.associated_debate_title or page_id)

    def passage_source(self, part_id: str) -> PassageSource | None:
        """Return one stored speech part with its talker and sitting details."""
        return self._explorer.get_passage_source(part_id)
