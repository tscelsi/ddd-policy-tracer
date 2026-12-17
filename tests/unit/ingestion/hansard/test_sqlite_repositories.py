"""Verify the SQLite Hansard repositories round-trip domain records."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from ddd_policy_tracer.ingestion.hansard.bill_repository import SQLiteBillRepository
from ddd_policy_tracer.ingestion.hansard.models import Bill, SpeechPart, Talker
from ddd_policy_tracer.ingestion.hansard.part_repository import (
    ChamberType,
    HouseType,
    PartType,
    SpeechPartType,
    SQLitePartRepository,
)
from ddd_policy_tracer.ingestion.hansard.talker_repository import SQLiteTalkerRepository


@pytest.mark.asyncio
async def test_sqlite_bill_repository_round_trip(tmp_path: Path) -> None:
    """Save, list, update, and retrieve Hansard bills."""
    repository = SQLiteBillRepository(tmp_path / "hansard.db")

    await repository.save_bills([Bill(id="bill-1", name="Original name")])
    await repository.save_bills([Bill(id="bill-1", name="Updated name")])

    assert await repository.get_bill_by_id("bill-1") == Bill(
        id="bill-1",
        name="Updated name",
    )
    assert await repository.list_bills() == [
        Bill(id="bill-1", name="Updated name"),
    ]


@pytest.mark.asyncio
async def test_sqlite_talker_repository_round_trip(tmp_path: Path) -> None:
    """Save, list, update, and find Hansard talkers."""
    repository = SQLiteTalkerRepository(tmp_path / "hansard.db")
    talker = Talker(
        id="talker-1",
        name="Smith, Alex MP",
        first_name="Alex",
        last_name="Smith",
        electorate="Example",
        party="ALP",
    )

    await repository.save_talkers([talker])
    assert await repository.find_by_name("Smith, Alex MP") == talker
    assert await repository.list_talkers() == [talker]

    updated = talker.model_copy(update={"party": "IND"})
    await repository.save_talkers([updated])
    assert await repository.find_by_name("Smith, Alex MP") == updated


@pytest.mark.asyncio
async def test_sqlite_part_repository_round_trip(tmp_path: Path) -> None:
    """Save, list, and update Hansard speech parts."""
    repository = SQLitePartRepository(tmp_path / "hansard.db")
    part = SpeechPart(
        date=datetime(2025, 1, 2, tzinfo=UTC),
        bill_ids=["bill-1"],
        house=HouseType.HOR,
        chamber=ChamberType.HOR_MAIN,
        type=PartType.SPEECH,
        debate_category="BILLS",
        debate_seq=1,
        subdebate_1_title="Example bill",
        subdebate_1_info=None,
        subdebate_1_seq=1,
        subdebate_2_title=None,
        subdebate_2_info=None,
        subdebate_2_seq=None,
        speech_seq=1,
        part_seq=1,
        talker_id="talker-1",
        speech_content="A parliamentary speech.",
        speech_part_type=SpeechPartType.SPEECH,
    )

    await repository.save_speech_parts([part])

    saved = await repository.list_all_speech_parts()
    assert len(saved) == 1
    assert saved[0].part_id == part.part_id
    assert saved[0].bill_ids == ["bill-1"]
    assert saved[0].speech_content == "A parliamentary speech."


@pytest.mark.asyncio
async def test_sqlite_part_repository_replaces_a_re_parsed_sitting_day(tmp_path: Path) -> None:
    """Drop a sitting day's stale parts when its proceedings are parsed again."""
    repository = SQLitePartRepository(tmp_path / "hansard.db")

    def part(*, day: int, speech_seq: int, content: str) -> SpeechPart:
        """Build one opening speech part on a February 2025 sitting day."""
        return SpeechPart(
            date=datetime(2025, 2, day, tzinfo=UTC),
            bill_ids=None,
            house=HouseType.HOR,
            chamber=ChamberType.HOR_MAIN,
            type=PartType.SPEECH,
            debate_category="BILLS",
            debate_seq=1,
            subdebate_1_title="Example bill",
            speech_seq=speech_seq,
            part_seq=0,
            talker_id="talker-1",
            speech_content=content,
            speech_part_type=SpeechPartType.SPEECH,
        )

    other_day = part(day=1, speech_seq=0, content="Another sitting day.")
    await repository.save_speech_parts(
        [
            other_day,
            part(day=2, speech_seq=0, content="First draft."),
            part(day=2, speech_seq=1, content="Dropped on re-parse."),
        ],
    )

    await repository.replace_sitting_day_parts(
        [part(day=2, speech_seq=0, content="Corrected.")],
    )

    saved = await repository.list_all_speech_parts()
    assert [(item.date.day, item.speech_content) for item in saved] == [
        (1, "Another sitting day."),
        (2, "Corrected."),
    ]
