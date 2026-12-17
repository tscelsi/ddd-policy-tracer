"""Tests for the SQLite speech browse adapter and its HTTP boundary."""

import asyncio
import sqlite3
from datetime import date
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ddd_policy_tracer.api.explore import get_speech_explorer, router
from ddd_policy_tracer.completion.retrieval.sqlite_explorer import (
    BillSort,
    SortDirection,
    SpeakerSort,
    SpeechCorpusUnavailableError,
    SpeechFilters,
    SpeechSort,
    SQLiteSpeechExplorer,
)
from ddd_policy_tracer.ingestion.hansard.models import (
    ChamberType,
    HouseType,
    PartType,
    SpeechPart,
    SpeechPartType,
    Talker,
)
from ddd_policy_tracer.ingestion.hansard.part_repository import SQLitePartRepository
from ddd_policy_tracer.ingestion.hansard.talker_repository import SQLiteTalkerRepository

_TALKERS = [
    Talker(
        id="talker-a",
        name="Example, Alex",
        first_name="Alex",
        last_name="Example",
        electorate="Seat A",
        party="Red",
    ),
    Talker(
        id="talker-b",
        name="Sample, Blair",
        first_name="Blair",
        last_name="Sample",
        electorate="Seat B",
        party="Blue",
    ),
    Talker(id="10000", name="", first_name="", last_name="", electorate="", party=""),
]


def _part(
    *,
    sitting_day: date,
    speech_seq: int,
    part_seq: int,
    talker_id: str,
    content: str,
    part_type: SpeechPartType = SpeechPartType.SPEECH,
    bill_ids: list[str] | None = None,
    title: str = "Housing Bill 2025",
) -> SpeechPart:
    """Build one speech part in a single BILLS debate."""
    return SpeechPart(
        date=sitting_day,
        bill_ids=bill_ids,
        house=HouseType.HOR,
        chamber=ChamberType.HOR_MAIN,
        type=PartType.SPEECH,
        debate_category="BILLS",
        debate_seq=1,
        subdebate_1_title=title,
        subdebate_1_seq=0,
        subdebate_2_title="Second Reading",
        subdebate_2_seq=0,
        speech_seq=speech_seq,
        part_seq=part_seq,
        talker_id=talker_id,
        speech_content=content,
        speech_part_type=part_type,
    )


_DAY_ONE = date(2025, 2, 1)
_DAY_TWO = date(2025, 2, 2)
_PARTS = [
    # Alex's housing speech, interrupted by Blair and the chair.
    _part(
        sitting_day=_DAY_ONE,
        speech_seq=0,
        part_seq=0,
        talker_id="talker-a",
        content="Housing should be affordable.",
        bill_ids=["bill-1"],
    ),
    _part(
        sitting_day=_DAY_ONE,
        speech_seq=0,
        part_seq=1,
        talker_id="talker-b",
        content="Rubbish!",
        part_type=SpeechPartType.INTERJECTION,
        bill_ids=["bill-1"],
    ),
    _part(
        sitting_day=_DAY_ONE,
        speech_seq=0,
        part_seq=2,
        talker_id="10000",
        content="Order!",
        part_type=SpeechPartType.INTERJECTION,
        bill_ids=["bill-1"],
    ),
    _part(
        sitting_day=_DAY_ONE,
        speech_seq=0,
        part_seq=3,
        talker_id="talker-a",
        content="As I was saying, families need homes.",
        part_type=SpeechPartType.CONTINUATION,
        bill_ids=["bill-1"],
    ),
    # Blair's reply the next day, on a second bill.
    _part(
        sitting_day=_DAY_TWO,
        speech_seq=0,
        part_seq=0,
        talker_id="talker-b",
        content="The tax bill is the priority.",
        bill_ids=["bill-2"],
        title="Tax Bill 2025",
    ),
]


def _create_database(path: Path) -> None:
    """Save a small set of speech parts and talkers with the ingestion repositories."""

    async def save() -> None:
        """Persist the fixture talkers and parts."""
        await SQLiteTalkerRepository(path).save_talkers(_TALKERS)
        await SQLitePartRepository(path).save_speech_parts(_PARTS)

    asyncio.run(save())


def test_speeches_are_rebuilt_from_parts_with_interjections_in_order(tmp_path: Path) -> None:
    """Show a whole speech, including other members' interjections, in spoken order."""
    database_path = tmp_path / "speeches.db"
    _create_database(database_path)
    explorer = SQLiteSpeechExplorer(database_path)

    speech_id = _PARTS[0].speech_id
    speech = explorer.get_speech(speech_id)

    assert speech is not None
    assert speech.speaker_name == "Alex Example"
    assert speech.party == "Red"
    assert speech.debate_titles == ["Housing Bill 2025", "Second Reading"]
    assert [(part.speech_part_type, part.speaker_name, part.content) for part in speech.parts] == [
        ("speech", "Alex Example", "Housing should be affordable."),
        ("interjection", "Blair Sample", "Rubbish!"),
        ("interjection", "Presiding officer", "Order!"),
        ("continuation", "Alex Example", "As I was saying, families need homes."),
    ]
    assert explorer.get_speech("missing") is None


def test_list_speeches_counts_whole_speeches_and_applies_filters(tmp_path: Path) -> None:
    """List one result per speech and match text said anywhere in it."""
    database_path = tmp_path / "speeches.db"
    _create_database(database_path)
    explorer = SQLiteSpeechExplorer(database_path)

    everything = explorer.list_speeches(SpeechFilters(), page=1, page_size=10)
    interjection_text = explorer.list_speeches(
        SpeechFilters(query="Rubbish"),
        page=1,
        page_size=10,
    )
    blue = explorer.list_speeches(SpeechFilters(party="Blue"), page=1, page_size=10)
    first_day = explorer.list_speeches(
        SpeechFilters(date_to="2025-02-01", bill_id="bill-1"),
        page=1,
        page_size=10,
    )

    assert everything.total == 2
    assert [item.date for item in everything.items] == ["2025-02-02", "2025-02-01"]
    housing = everything.items[1]
    assert housing.part_count == 4
    assert housing.interjection_count == 2
    assert housing.opening_text == "Housing should be affordable."
    assert [item.speech_id for item in interjection_text.items] == [_PARTS[0].speech_id]
    assert [item.speech_id for item in blue.items] == [_PARTS[4].speech_id]
    assert [item.speech_id for item in first_day.items] == [_PARTS[0].speech_id]


def test_speakers_and_bills_are_counted_in_speeches(tmp_path: Path) -> None:
    """Count speeches and interjections per member, and speeches per bill."""
    database_path = tmp_path / "speeches.db"
    _create_database(database_path)
    explorer = SQLiteSpeechExplorer(database_path)

    speakers = explorer.list_speakers(
        query=None,
        party=None,
        electorate=None,
        house=None,
        date_from=None,
        date_to=None,
        page=1,
        page_size=10,
    )
    blair = explorer.get_speaker("talker-b")
    bills = explorer.list_bills(SpeechFilters(), page=1, page_size=10)
    overview = explorer.overview()

    assert [(item.speaker_name, item.speech_count) for item in speakers.items] == [
        ("Alex Example", 1),
        ("Blair Sample", 1),
    ]
    assert blair is not None
    assert blair.interjection_count == 1
    assert blair.latest_date == "2025-02-02"
    assert {bill.bill_id: bill.speech_count for bill in bills.items} == {
        "bill-1": 1,
        "bill-2": 1,
    }
    assert overview.speech_count == 2
    assert overview.sitting_day_count == 2
    assert overview.bill_count == 2


def test_bills_can_be_ordered_by_a_chosen_count(tmp_path: Path) -> None:
    """Order bills by latest speech date either way, and by tied counts with stable tie-breaks."""
    database_path = tmp_path / "speeches.db"
    _create_database(database_path)
    explorer = SQLiteSpeechExplorer(database_path)

    def bill_ids(sort: BillSort, direction: SortDirection) -> list[str]:
        page = explorer.list_bills(
            SpeechFilters(),
            page=1,
            page_size=10,
            sort=sort,
            direction=direction,
        )
        return [bill.bill_id for bill in page.items]

    assert bill_ids(BillSort.LATEST, SortDirection.DESC) == ["bill-2", "bill-1"]
    assert bill_ids(BillSort.LATEST, SortDirection.ASC) == ["bill-1", "bill-2"]
    # Both bills have one speech by one speaker on one day, so the latest speech breaks the tie.
    for sort in (BillSort.SPEECHES, BillSort.SPEAKERS, BillSort.SITTING_DAYS):
        assert bill_ids(sort, SortDirection.DESC) == ["bill-2", "bill-1"]
        assert bill_ids(sort, SortDirection.ASC) == ["bill-2", "bill-1"]


def test_speeches_can_be_ordered_by_date_interjections_or_speaker(tmp_path: Path) -> None:
    """Order speeches by sitting day, interruptions, or speaker surname, either way."""
    database_path = tmp_path / "speeches.db"
    _create_database(database_path)
    explorer = SQLiteSpeechExplorer(database_path)
    housing, tax = _PARTS[0].speech_id, _PARTS[4].speech_id

    def speech_ids(sort: SpeechSort, direction: SortDirection) -> list[str]:
        page = explorer.list_speeches(
            SpeechFilters(),
            page=1,
            page_size=10,
            sort=sort,
            direction=direction,
        )
        return [speech.speech_id for speech in page.items]

    assert speech_ids(SpeechSort.DATE, SortDirection.DESC) == [tax, housing]
    assert speech_ids(SpeechSort.DATE, SortDirection.ASC) == [housing, tax]
    assert speech_ids(SpeechSort.INTERJECTIONS, SortDirection.DESC) == [housing, tax]
    assert speech_ids(SpeechSort.INTERJECTIONS, SortDirection.ASC) == [tax, housing]
    # Alex Example gave the housing speech; Blair Sample gave the tax speech.
    assert speech_ids(SpeechSort.SPEAKER, SortDirection.ASC) == [housing, tax]
    assert speech_ids(SpeechSort.SPEAKER, SortDirection.DESC) == [tax, housing]


def test_members_can_be_ordered_by_name_or_a_chosen_count(tmp_path: Path) -> None:
    """Order members by surname, interjections made, or latest speech, either way."""
    database_path = tmp_path / "speeches.db"
    _create_database(database_path)
    explorer = SQLiteSpeechExplorer(database_path)

    def names(sort: SpeakerSort, direction: SortDirection) -> list[str]:
        page = explorer.list_speakers(
            query=None,
            party=None,
            electorate=None,
            house=None,
            date_from=None,
            date_to=None,
            page=1,
            page_size=10,
            sort=sort,
            direction=direction,
        )
        return [speaker.speaker_name for speaker in page.items]

    assert names(SpeakerSort.NAME, SortDirection.ASC) == ["Alex Example", "Blair Sample"]
    assert names(SpeakerSort.NAME, SortDirection.DESC) == ["Blair Sample", "Alex Example"]
    # Blair interjected once and spoke last; Alex never interjected.
    assert names(SpeakerSort.INTERJECTIONS, SortDirection.DESC) == [
        "Blair Sample",
        "Alex Example",
    ]
    assert names(SpeakerSort.LATEST, SortDirection.ASC) == ["Alex Example", "Blair Sample"]
    # Equal speech counts fall back to surname order.
    assert names(SpeakerSort.SPEECHES, SortDirection.DESC) == [
        "Alex Example",
        "Blair Sample",
    ]


def test_bill_debate_summary_shows_where_when_and_who(tmp_path: Path) -> None:
    """Summarize a bill's sittings, parties, leading speakers, stages and interjections."""
    database_path = tmp_path / "speeches.db"
    _create_database(database_path)
    explorer = SQLiteSpeechExplorer(database_path)

    summary = explorer.get_bill_debate_summary("bill-1")

    assert summary is not None
    # Alex's opening and continuation count; interjections do not.
    assert summary.word_count == 4 + 7
    assert summary.interjection_count == 2
    assert [(s.date, s.house, s.chamber, s.speech_count) for s in summary.sittings] == [
        ("2025-02-01", "hor", "main", 1),
    ]
    assert [(p.party, p.speech_count, p.word_count) for p in summary.parties] == [
        ("Red", 1, 11),
    ]
    alex = summary.speakers[0]
    assert (alex.speaker_name, alex.party, alex.word_count) == ("Alex Example", "Red", 11)
    assert (alex.interjections_made, alex.interjections_received) == (0, 2)
    assert [(stage.title, stage.speech_count) for stage in summary.stages] == [
        ("Second Reading", 1),
    ]
    # The chair has no party, so only Blair's interjection is a party-to-party flow.
    assert [(f.from_party, f.to_party, f.count) for f in summary.interjections] == [
        ("Blue", "Red", 1),
    ]
    assert explorer.get_bill_debate_summary("missing") is None


def test_speaking_timeline_shows_when_a_member_spoke(tmp_path: Path) -> None:
    """Count a member's speeches per sitting day and chamber."""
    database_path = tmp_path / "speeches.db"
    _create_database(database_path)
    explorer = SQLiteSpeechExplorer(database_path)

    alex = explorer.get_speaking_timeline("talker-a")
    blair = explorer.get_speaking_timeline("talker-b")

    # Alex's continuation is part of one speech, and Blair's interjection is not Blair's speech.
    assert [(s.date, s.house, s.chamber, s.speech_count) for s in alex.sittings] == [
        ("2025-02-01", "hor", "main", 1),
    ]
    assert [s.date for s in blair.sittings] == ["2025-02-02"]
    # The chair only interjects, so has no speeches to place on a timeline.
    assert explorer.get_speaking_timeline("10000").sittings == []


def test_member_activity_ranks_who_was_busiest_in_the_latest_period(tmp_path: Path) -> None:
    """Rank members by words, interruptions and growth over the latest days, with their bills."""
    database_path = tmp_path / "speeches.db"
    _create_database(database_path)
    explorer = SQLiteSpeechExplorer(database_path)

    activity = explorer.get_member_activity()

    # Without dates the period reaches back 90 days from the latest speech.
    assert (activity.date_from, activity.date_to) == ("2024-11-05", "2025-02-02")
    assert (activity.previous_from, activity.previous_to) == ("2024-08-07", "2024-11-04")
    assert activity.sitting_dates == ["2025-02-01", "2025-02-02"]
    assert (activity.speech_count, activity.speaker_count, activity.word_count) == (2, 2, 17)
    # Blair's interjection counts; the chair's does not.
    assert activity.interjection_count == 1
    alex, blair = activity.members
    assert (alex.speaker_name, alex.word_count, alex.speech_count) == ("Alex Example", 11, 1)
    assert alex.interjections_received == 2
    assert [(day.date, day.speech_count) for day in alex.days] == [("2025-02-01", 1)]
    assert (blair.word_count, blair.interjections_made) == (6, 1)
    assert [m.talker_id for m in activity.interjectors] == ["talker-b"]
    assert [m.talker_id for m in activity.interrupted] == ["talker-a"]
    assert [m.talker_id for m in activity.risers] == ["talker-a", "talker-b"]
    assert [bill.bill_id for bill in activity.bills] == ["bill-1", "bill-2"]
    assert activity.bills[0].title == "Housing Bill 2025"
    assert [(v.speaker_name, v.word_count) for v in activity.bills[0].voices] == [
        ("Alex Example", 11),
    ]
    assert [(p.party, p.word_count) for p in activity.parties] == [("Red", 11), ("Blue", 6)]


def test_member_activity_follows_the_member_filters_and_chosen_dates(tmp_path: Path) -> None:
    """Rank only matching members, and compare a chosen period with the one before it."""
    database_path = tmp_path / "speeches.db"
    _create_database(database_path)
    explorer = SQLiteSpeechExplorer(database_path)

    blue = explorer.get_member_activity(party="Blue")
    second_day = explorer.get_member_activity(date_from="2025-02-02", date_to="2025-02-02")
    by_name = explorer.get_member_activity(query="alex example")

    assert [m.talker_id for m in blue.members] == ["talker-b"]
    assert [bill.bill_id for bill in blue.bills] == ["bill-2"]
    assert blue.sitting_dates == ["2025-02-01", "2025-02-02"]
    assert (second_day.previous_from, second_day.previous_to) == ("2025-02-01", "2025-02-01")
    assert [(m.talker_id, m.previous_speech_count) for m in second_day.members] == [
        ("talker-b", 0),
    ]
    assert second_day.interjectors == []
    assert [m.talker_id for m in by_name.members] == ["talker-a"]


def test_member_activity_is_empty_without_saved_speeches(tmp_path: Path) -> None:
    """Report no period at all when nothing has been said in the chosen house."""
    database_path = tmp_path / "speeches.db"
    _create_database(database_path)
    explorer = SQLiteSpeechExplorer(database_path)

    senate = explorer.get_member_activity(house="senate")

    assert senate.date_to is None
    assert senate.members == []


def test_sitting_day_summary_shows_the_business_of_one_date(tmp_path: Path) -> None:
    """Summarize one date's chambers, debates, parties, speakers and interruptions."""
    database_path = tmp_path / "speeches.db"
    _create_database(database_path)
    explorer = SQLiteSpeechExplorer(database_path)

    summary = explorer.get_sitting_day_summary("2025-02-01")

    assert explorer.latest_sitting_date() == "2025-02-02"
    assert summary is not None
    assert (summary.previous_date, summary.next_date) == (None, "2025-02-02")
    assert (summary.speech_count, summary.speaker_count) == (1, 1)
    # Alex's opening and continuation count; interjections do not.
    assert summary.word_count == 4 + 7
    assert summary.interjection_count == 2
    assert summary.bill_ids == ["bill-1"]
    assert [
        (c.house, c.chamber, c.debate_count, c.speech_count, c.word_count) for c in summary.chambers
    ] == [("hor", "main", 1, 1, 11)]
    debate = summary.debates[0]
    assert (debate.title, debate.debate_category, debate.bill_ids) == (
        "Housing Bill 2025",
        "BILLS",
        ["bill-1"],
    )
    assert [(p.party, p.word_count) for p in debate.parties] == [("Red", 11)]
    assert [(p.party, p.word_count) for p in summary.parties] == [("Red", 11)]
    assert summary.speakers[0].speaker_name == "Alex Example"
    assert [(f.from_party, f.to_party, f.count) for f in summary.interjections] == [
        ("Blue", "Red", 1),
    ]
    lively = summary.liveliest_speeches[0]
    assert (lively.speech_id, lively.title, lively.interjection_count) == (
        _PARTS[0].speech_id,
        "Housing Bill 2025: Second Reading",
        2,
    )
    assert explorer.get_sitting_day_summary("2025-03-01") is None


def test_sitting_day_debates_with_many_topics_are_named_by_category(tmp_path: Path) -> None:
    """Name question time by its category, keep its topics, and keep the running order."""
    database_path = tmp_path / "questions.db"
    questions = [
        _part(
            sitting_day=_DAY_ONE,
            speech_seq=0,
            part_seq=0,
            talker_id=talker,
            content="A question.",
            title=title,
        ).model_copy(
            update={
                "debate_category": "QUESTIONS WITHOUT NOTICE",
                "subdebate_1_seq": topic_seq,
                "subdebate_2_title": None,
            },
        )
        for topic_seq, (talker, title) in enumerate(
            [("talker-b", "Housing"), ("talker-a", "Energy")],
        )
    ]

    async def save() -> None:
        await SQLiteTalkerRepository(database_path).save_talkers(_TALKERS)
        await SQLitePartRepository(database_path).save_speech_parts(questions)

    asyncio.run(save())

    summary = SQLiteSpeechExplorer(database_path).get_sitting_day_summary("2025-02-01")

    assert summary is not None
    assert [(d.title, d.topics, d.speech_count) for d in summary.debates] == [
        ("QUESTIONS WITHOUT NOTICE", ["Housing", "Energy"], 2),
    ]
    assert [(p.party, p.word_count) for p in summary.debates[0].parties] == [
        ("Blue", 2),
        ("Red", 2),
    ]
    assert summary.liveliest_speeches == []


def test_explorer_reports_a_database_without_saved_parts(tmp_path: Path) -> None:
    """Tell the operator to save parts rather than failing with a SQL error."""
    database_path = tmp_path / "empty.db"
    sqlite3.connect(database_path).close()
    explorer = SQLiteSpeechExplorer(database_path)

    with pytest.raises(SpeechCorpusUnavailableError, match="save-parts"):
        explorer.overview()


def test_explore_http_routes_expose_whole_speeches(tmp_path: Path) -> None:
    """Return speech lists, a whole speech, and speech-based aggregates over HTTP."""
    database_path = tmp_path / "speeches.db"
    _create_database(database_path)
    explorer = SQLiteSpeechExplorer(database_path)
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.dependency_overrides[get_speech_explorer] = lambda: explorer

    with TestClient(app) as client:
        speech = client.get(f"/api/explore/speeches/{_PARTS[0].speech_id}")
        missing = client.get("/api/explore/speeches/missing")
        page = client.get("/api/explore/speeches?page_size=1&speaker_id=talker-a")
        speaker = client.get("/api/explore/speakers/talker-a")
        timeline = client.get("/api/explore/speakers/talker-a/timeline")
        activity = client.get("/api/explore/activity?date_to=2025-02-01")
        missing_timeline = client.get("/api/explore/speakers/missing/timeline")
        bill = client.get("/api/explore/bills/bill-1")
        bill_summary = client.get("/api/explore/bills/bill-2/summary")
        missing_bill_summary = client.get("/api/explore/bills/missing/summary")
        oldest_bills = client.get("/api/explore/bills?sort=latest&direction=asc")
        bad_sort = client.get("/api/explore/bills?sort=title")
        oldest_speeches = client.get("/api/explore/speeches?sort=date&direction=asc")
        bad_speech_sort = client.get("/api/explore/speeches?sort=title")
        busiest_members = client.get(
            "/api/explore/speakers?sort=interjections&direction=desc",
        )
        overview = client.get("/api/explore/overview")
        filters = client.get("/api/explore/filters")
        chunks = client.get("/api/explore/chunks")
        latest_sitting = client.get("/api/explore/sittings/latest")
        first_sitting = client.get("/api/explore/sittings/2025-02-01")
        missing_sitting = client.get("/api/explore/sittings/2025-03-01")
        bad_sitting = client.get("/api/explore/sittings/yesterday")

    assert speech.status_code == 200
    assert [part["speech_part_type"] for part in speech.json()["parts"]] == [
        "speech",
        "interjection",
        "interjection",
        "continuation",
    ]
    assert missing.status_code == 404
    assert page.json()["total"] == 1
    assert page.json()["items"][0]["interjection_count"] == 2
    assert speaker.json()["speech_count"] == 1
    assert timeline.json()["sittings"][0]["speech_count"] == 1
    assert missing_timeline.json()["sittings"] == []
    assert activity.json()["members"][0]["days"] == [{"date": "2025-02-01", "speech_count": 1}]
    assert bill.json()["speech_count"] == 1
    assert bill_summary.json()["speakers"][0]["speaker_name"] == "Blair Sample"
    assert bill_summary.json()["parties"][0]["word_count"] == 6
    assert missing_bill_summary.status_code == 404
    assert [item["bill_id"] for item in oldest_bills.json()["items"]] == ["bill-1", "bill-2"]
    assert bad_sort.status_code == 422
    assert [item["date"] for item in oldest_speeches.json()["items"]] == [
        "2025-02-01",
        "2025-02-02",
    ]
    assert bad_speech_sort.status_code == 422
    assert busiest_members.json()["items"][0]["talker_id"] == "talker-b"
    assert overview.json()["speech_count"] == 2
    assert filters.json()["electorates"] == ["Seat A", "Seat B"]
    assert chunks.status_code == 404
    assert latest_sitting.json()["date"] == "2025-02-02"
    assert latest_sitting.json()["previous_date"] == "2025-02-01"
    assert latest_sitting.json()["debates"][0]["title"] == "Tax Bill 2025"
    assert first_sitting.json()["liveliest_speeches"][0]["interjection_count"] == 2
    assert missing_sitting.status_code == 404
    assert bad_sitting.status_code == 422


def test_members_are_found_by_first_and_last_name_in_any_order(tmp_path: Path) -> None:
    """Find a member stored as "Surname, First" by searching "First Surname"."""
    database_path = tmp_path / "speeches.db"
    _create_database(database_path)
    explorer = SQLiteSpeechExplorer(database_path)

    def names(query: str) -> list[str]:
        page = explorer.list_speakers(
            query=query,
            party=None,
            electorate=None,
            house=None,
            date_from=None,
            date_to=None,
            page=1,
            page_size=10,
        )
        return [speaker.speaker_name for speaker in page.items]

    assert names("Alex Example") == ["Alex Example"]
    assert names("example alex") == ["Alex Example"]
    assert names("Example, Alex") == ["Alex Example"]
    assert names("  blair  ") == ["Blair Sample"]
    assert names("Alex Sample") == []
