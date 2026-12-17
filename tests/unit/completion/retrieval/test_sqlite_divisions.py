"""Tests for browsing divisions: lists, one division's votes, and a member's voting record."""

import asyncio
from datetime import date
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from ddd_policy_tracer.api.explore import get_speech_explorer, router
from ddd_policy_tracer.completion.retrieval.sqlite_divisions import (
    DivisionFilters,
    DivisionSort,
)
from ddd_policy_tracer.completion.retrieval.sqlite_explorer import (
    SortDirection,
    SpeechFilters,
    SQLiteSpeechExplorer,
)
from ddd_policy_tracer.ingestion.hansard.division_repository import SQLiteDivisionRepository
from ddd_policy_tracer.ingestion.hansard.models import (
    ChamberType,
    DivisionPart,
    HouseType,
    PartType,
    SpeechPart,
    SpeechPartType,
    Talker,
)
from ddd_policy_tracer.ingestion.hansard.part_repository import SQLitePartRepository
from ddd_policy_tracer.ingestion.hansard.talker_repository import SQLiteTalkerRepository


def _talker(talker_id: str, last_name: str, party: str | None) -> Talker:
    """Build one member with a party."""
    return Talker(
        id=talker_id,
        name=f"{last_name}, Sam",
        first_name="Sam",
        last_name=last_name,
        electorate=f"{last_name} seat",
        party=party,
    )


_TALKERS = [
    _talker("red-1", "Adams", "Red"),
    _talker("red-2", "Baker", "Red"),
    _talker("red-3", "Clark", "Red"),
    _talker("blue-1", "Dunn", "Blue"),
    _talker("blue-2", "Evans", "Blue"),
    _talker("ind-1", "Ford", "IND"),
]

_DAY_ONE = date(2025, 3, 1)
_DAY_TWO = date(2025, 3, 2)


def _division(sitting_day: date, speech_seq: int, **values: object) -> DivisionPart:
    """Build one House division in a debate on the housing bill."""
    base: dict[str, object] = {
        "date": sitting_day,
        "bill_ids": ["bill-1"],
        "house": HouseType.HOR,
        "chamber": ChamberType.HOR_MAIN,
        "type": PartType.DIVISION,
        "debate_category": "BILLS",
        "debate_seq": 1,
        "subdebate_1_title": "Housing Bill 2025",
        "subdebate_1_seq": 0,
        "subdebate_2_title": "Second Reading",
        "subdebate_2_seq": 0,
        "speech_seq": speech_seq,
        "pairs": [],
        "pair_count": 0,
    }
    base.update(values)
    return DivisionPart.model_validate(base)


# Day one: Red carries the bill, but Clark crosses the floor; an unmatched name votes no.
_CLOSE_VOTE = _division(
    _DAY_ONE,
    1,
    time="10:15",
    question="That the bill be now read a second time.",
    ayes=["red-1", "red-2", "ind-1"],
    aye_count=3,
    noes=["red-3", "blue-1", "blue-2"],
    unknown_noes=["Nobody, Z."],
    noe_count=4,
    result="Question negatived.",
)
# Day two: a lopsided vote on a different debate.
_CLEAR_VOTE = _division(
    _DAY_TWO,
    0,
    time="09:00",
    subdebate_1_title="Tax Bill 2025",
    subdebate_2_title="Third Reading",
    bill_ids=["bill-2"],
    ayes=["red-1", "red-2", "red-3", "blue-1", "blue-2"],
    aye_count=5,
    noes=[],
    noe_count=0,
    pairs=["ind-1"],
    pair_count=1,
    result="Question agreed to.",
)


def _create_database(path: Path) -> SQLiteSpeechExplorer:
    """Save members, one speech part and two divisions, and open the browse adapter."""
    part = SpeechPart(
        date=_DAY_ONE,
        bill_ids=["bill-1"],
        house=HouseType.HOR,
        chamber=ChamberType.HOR_MAIN,
        type=PartType.SPEECH,
        debate_category="BILLS",
        debate_seq=1,
        subdebate_1_title="Housing Bill 2025",
        subdebate_1_seq=0,
        speech_seq=0,
        part_seq=0,
        talker_id="red-1",
        speech_content="Housing matters.",
        speech_part_type=SpeechPartType.SPEECH,
    )

    # The reply given in the second reading after the close vote.
    reply = part.model_copy(
        update={
            "subdebate_2_title": "Second Reading",
            "subdebate_2_seq": 0,
            "speech_seq": 2,
            "talker_id": "blue-1",
            "speech_content": "We will keep fighting this bill.",
        },
    )

    async def save() -> None:
        """Persist the fixture records with the ingestion repositories."""
        await SQLiteTalkerRepository(path).save_talkers(_TALKERS)
        await SQLitePartRepository(path).save_speech_parts([part, reply])
        await SQLiteDivisionRepository(path).replace_sitting_day_divisions(
            [],
            [_CLOSE_VOTE, _CLEAR_VOTE],
        )

    asyncio.run(save())
    return SQLiteSpeechExplorer(path)


def test_divisions_are_listed_newest_first_and_filtered(tmp_path: Path) -> None:
    """List divisions by date or margin, and filter by bill, outcome and words."""
    explorer = _create_database(tmp_path / "divisions.db")

    newest = explorer.list_divisions(DivisionFilters(), page=1, page_size=10)
    closest = explorer.list_divisions(
        DivisionFilters(),
        page=1,
        page_size=10,
        sort=DivisionSort.MARGIN,
        direction=SortDirection.ASC,
    )
    on_bill = explorer.list_divisions(DivisionFilters(bill_id="bill-1"), page=1, page_size=10)
    negatived = explorer.list_divisions(
        DivisionFilters(outcome="negatived"),
        page=1,
        page_size=10,
    )
    third_reading = explorer.list_divisions(
        DivisionFilters(query="third"),
        page=1,
        page_size=10,
    )

    assert [d.division_id for d in newest.items] == [
        _CLEAR_VOTE.division_id,
        _CLOSE_VOTE.division_id,
    ]
    assert newest.items[0].title == "Tax Bill 2025"
    assert newest.items[0].stage == "Third Reading"
    assert newest.items[0].outcome == "agreed"
    assert closest.items[0].division_id == _CLOSE_VOTE.division_id
    assert [d.division_id for d in on_bill.items] == [_CLOSE_VOTE.division_id]
    assert negatived.total == 1
    assert [d.division_id for d in third_reading.items] == [_CLEAR_VOTE.division_id]


def test_a_division_shows_every_vote_and_who_crossed_the_floor(tmp_path: Path) -> None:
    """Count each party's votes and flag members who voted against their party."""
    explorer = _create_database(tmp_path / "divisions.db")

    record = explorer.get_division(_CLOSE_VOTE.division_id)

    assert record is not None
    assert record.unmatched_count == 1
    parties = {party.party: (party.aye_count, party.noe_count) for party in record.parties}
    assert parties == {"Red": (2, 1), "Blue": (0, 2), "IND": (1, 0)}
    against = [voter.talker_id for voter in record.voters if voter.against_party]
    assert against == ["red-3"]
    unmatched = [voter for voter in record.voters if voter.talker_id is None]
    assert [(voter.name, voter.vote) for voter in unmatched] == [("Nobody, Z.", "no")]
    assert explorer.get_division("missing") is None


def test_a_members_voting_record_counts_votes_against_their_party(tmp_path: Path) -> None:
    """Summarize a member's votes and list them newest first, or only those against party."""
    explorer = _create_database(tmp_path / "divisions.db")

    record = explorer.get_member_votes("red-3", page=1, page_size=10)
    rebellions = explorer.get_member_votes(
        "red-3",
        page=1,
        page_size=10,
        against_party_only=True,
    )
    independent = explorer.get_member_votes("ind-1", page=1, page_size=10)

    assert (record.division_count, record.aye_count, record.noe_count) == (2, 1, 1)
    assert record.against_party_count == 1
    assert [vote.vote for vote in record.items] == ["aye", "no"]
    assert [vote.division.division_id for vote in rebellions.items] == [_CLOSE_VOTE.division_id]
    assert rebellions.total == 1
    assert independent.against_party_count == 0
    assert independent.pair_count == 1


def test_a_debate_places_each_division_among_its_speeches(tmp_path: Path) -> None:
    """Rebuild an item of business in running order, with the question each division decided."""
    explorer = _create_database(tmp_path / "divisions.db")
    debate_id = f"{_DAY_ONE.isoformat()}_hor_main_1"

    debate = explorer.get_debate(debate_id)

    assert debate is not None
    assert [item.kind for item in debate.items] == ["speech", "division", "speech"]
    assert [item.stage for item in debate.items] == [None, "Second Reading", "Second Reading"]
    division = debate.items[1].division
    assert division is not None
    assert division.division.question == "That the bill be now read a second time."
    assert division.division.debate_id == debate_id
    assert debate.items[2].speech is not None
    assert debate.items[2].speech.debate_id == debate_id
    assert (debate.speech_count, debate.division_count) == (2, 1)
    assert debate.title == "Housing Bill 2025"
    assert explorer.get_debate(f"{_DAY_TWO.isoformat()}_hor_main_7") is None
    assert explorer.get_debate("not-a-debate") is None
    sitting = explorer.get_sitting_day_summary(_DAY_ONE.isoformat())
    assert sitting is not None
    assert [(d.debate_id, d.division_count) for d in sitting.debates] == [(debate_id, 1)]


def test_a_bills_proceedings_interleave_speeches_and_divisions(tmp_path: Path) -> None:
    """List a bill's speeches and divisions in the order taken, optionally without divisions."""
    explorer = _create_database(tmp_path / "divisions.db")

    proceedings = explorer.list_proceedings(
        SpeechFilters(),
        bill_id="bill-1",
        include_divisions=True,
        page=1,
        page_size=10,
    )
    newest_first = explorer.list_proceedings(
        SpeechFilters(),
        bill_id="bill-1",
        include_divisions=True,
        page=1,
        page_size=2,
        direction=SortDirection.DESC,
    )
    speeches_only = explorer.list_proceedings(
        SpeechFilters(),
        bill_id="bill-1",
        include_divisions=False,
        page=1,
        page_size=10,
    )
    searched = explorer.list_proceedings(
        SpeechFilters(query="second time"),
        bill_id="bill-1",
        include_divisions=True,
        page=1,
        page_size=10,
    )

    assert [item.kind for item in proceedings.items] == ["speech", "division", "speech"]
    assert proceedings.total == 3
    division = proceedings.items[1].division
    assert division is not None
    assert division.division.division_id == _CLOSE_VOTE.division_id
    assert division.voters
    assert proceedings.items[1].stage == "Second Reading"
    assert proceedings.items[1].debate_id == proceedings.items[0].debate_id
    assert [item.kind for item in newest_first.items] == ["speech", "division"]
    assert newest_first.total == 3
    assert [item.kind for item in speeches_only.items] == ["speech", "speech"]
    assert [item.kind for item in searched.items] == ["division"]


def test_one_debates_proceedings_keep_to_that_debate(tmp_path: Path) -> None:
    """Scope the proceedings to one item of business by its debate id."""
    explorer = _create_database(tmp_path / "divisions.db")
    debate = f"{_DAY_ONE.isoformat()}_hor_main_1"

    proceedings = explorer.list_proceedings(
        SpeechFilters(),
        debate=debate,
        include_divisions=True,
        page=1,
        page_size=50,
    )
    malformed = explorer.list_proceedings(
        SpeechFilters(),
        debate="not-a-debate",
        include_divisions=True,
        page=1,
        page_size=50,
    )

    assert [item.kind for item in proceedings.items] == ["speech", "division", "speech"]
    assert {item.debate_id for item in proceedings.items} == {debate}
    assert malformed.total == 0


def test_division_http_routes(tmp_path: Path) -> None:
    """Expose division lists, one division, and a member's votes over HTTP."""
    explorer = _create_database(tmp_path / "divisions.db")
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.dependency_overrides[get_speech_explorer] = lambda: explorer

    with TestClient(app) as client:
        page = client.get("/api/explore/divisions?house=hor&sort=margin&direction=asc")
        division = client.get(f"/api/explore/divisions/{_CLOSE_VOTE.division_id}")
        missing = client.get("/api/explore/divisions/missing")
        votes = client.get("/api/explore/speakers/red-3/votes?against_party=true")
        debate = client.get(f"/api/explore/debates/{_DAY_ONE.isoformat()}_hor_main_1")
        proceedings = client.get("/api/explore/proceedings?bill_id=bill-1&divisions=false")
        unscoped = client.get("/api/explore/proceedings")
        missing_debate = client.get("/api/explore/debates/2020-01-01_hor_main_0")

    assert page.status_code == 200
    assert page.json()["total"] == 2
    assert division.status_code == 200
    assert division.json()["division"]["aye_count"] == 3
    assert missing.status_code == 404
    assert votes.json()["total"] == 1
    assert [item["kind"] for item in debate.json()["items"]] == ["speech", "division", "speech"]
    assert missing_debate.status_code == 404
    assert [item["kind"] for item in proceedings.json()["items"]] == ["speech", "speech"]
    assert unscoped.status_code == 422


def test_divisions_are_empty_before_any_are_saved(tmp_path: Path) -> None:
    """Treat a database saved before divisions were stored as having none."""
    path = tmp_path / "speeches.db"

    async def save() -> None:
        """Persist only members and no divisions."""
        await SQLiteTalkerRepository(path).save_talkers(_TALKERS)
        await SQLitePartRepository(path).save_speech_parts([])

    asyncio.run(save())
    explorer = SQLiteSpeechExplorer(path)

    assert explorer.list_divisions(DivisionFilters(), page=1, page_size=5).total == 0
    assert explorer.get_division("anything") is None
    assert explorer.get_member_votes("red-1", page=1, page_size=5).division_count == 0
