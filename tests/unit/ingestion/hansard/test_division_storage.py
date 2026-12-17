"""Verify divisions are parsed from proceedings, judged, and saved with their votes."""

from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from ddd_policy_tracer.ingestion.domain import SourceDocument
from ddd_policy_tracer.ingestion.hansard.division_repository import (
    InMemoryDivisionRepository,
    SQLiteDivisionRepository,
)
from ddd_policy_tracer.ingestion.hansard.models import (
    ChamberType,
    DivisionOutcome,
    DivisionPart,
    HouseType,
    PartType,
    Talker,
)
from ddd_policy_tracer.ingestion.hansard.service_layer import parse_proceedings

_FILES = Path(__file__).parent / "_files"


def _division(**overrides: object) -> DivisionPart:
    """Build one division in the House with two ayes and one no."""
    values: dict[str, object] = {
        "date": date(2025, 11, 27),
        "bill_ids": ["r7349"],
        "house": HouseType.HOR,
        "chamber": ChamberType.HOR_MAIN,
        "type": PartType.DIVISION,
        "debate_category": "BILLS",
        "debate_seq": 2,
        "subdebate_1_title": "Example Bill 2025",
        "subdebate_1_seq": 0,
        "subdebate_2_title": "Second Reading",
        "subdebate_2_seq": 1,
        "speech_seq": 4,
        "ayes": ["A1", "A2"],
        "aye_count": 2,
        "noes": ["N1"],
        "noe_count": 2,
        "pairs": [],
        "pair_count": 0,
        "unknown_noes": ["Nobody, X. Y."],
        "result": "Question agreed to.",
        "time": "09:11",
        "question": "That the bill be now read a second time.",
    }
    values.update(overrides)
    return DivisionPart.model_validate(values)


def _talker(talker_id: str, first_name: str, last_name: str) -> Talker:
    """Build one talker who can be matched to a recorded division vote."""
    return Talker(
        id=talker_id,
        name=f"{last_name}, {first_name}",
        first_name=first_name,
        last_name=last_name,
        electorate=None,
        party="ALP",
    )


@pytest.mark.parametrize(
    ("result", "ayes", "noes", "expected"),
    [
        ("Question agreed to.", 1, 9, DivisionOutcome.AGREED),
        ("Question negatived.", 9, 1, DivisionOutcome.NEGATIVED),
        ("Question resolved in the affirmative.", 1, 1, DivisionOutcome.AGREED),
        ("Question resolved in the negative.", 1, 1, DivisionOutcome.NEGATIVED),
        ("", 5, 3, DivisionOutcome.AGREED),
        ("", 3, 5, DivisionOutcome.NEGATIVED),
        ("", 4, 4, DivisionOutcome.UNKNOWN),
    ],
)
def test_division_outcome_follows_the_result_line_then_the_count(
    result: str,
    ayes: int,
    noes: int,
    expected: DivisionOutcome,
) -> None:
    """Trust the clerk's result line, and fall back to the vote count when it is silent."""
    division = _division(result=result, aye_count=ayes, noe_count=noes)

    assert division.outcome is expected


@pytest.mark.asyncio
async def test_parse_proceedings_returns_divisions_matched_to_known_talkers() -> None:
    """Parse a division's time, tallies and result, matching voters to known talkers."""
    document = SourceDocument(
        source_id="hansard",
        source_document_id="https://www.aph.gov.au/proceedings/house/2025-11-27",
        source_url="https://www.aph.gov.au/proceedings/house/2025-11-27",
        published_at="2025-11-27T00:00:00+00:00",
        retrieved_at=datetime.now(UTC).isoformat(),
        checksum="source-checksum",
        normalized_text="Full proceedings transcript.",
        raw_content_ref=str(_FILES / "test_division.xml"),
        content_type="application/xml",
        created_at=datetime.now(UTC).isoformat(),
        updated_at=datetime.now(UTC).isoformat(),
        metadata={"house": "hor"},
    )
    known_talkers = {"ABD": _talker("ABD", "Basem James", "Abdo")}

    parsed = await parse_proceedings(document, known_talkers=known_talkers)

    assert len(parsed.divisions) == 1
    division = parsed.divisions[0]
    assert division.time == "09:11"
    assert division.result == "Question agreed to."
    assert division.outcome is DivisionOutcome.AGREED
    assert (division.aye_count, division.noe_count, division.pair_count) == (1, 1, 0)
    assert division.ayes == ["ABD"]
    assert division.unknown_noes == ["Aldred, M. R."]
    assert parsed.sitting_days == [(division.date, HouseType.HOR)]
    assert "R36" in known_talkers  # the day's talkers join the catalog for later days


@pytest.mark.asyncio
async def test_sqlite_division_repository_round_trips_votes(tmp_path: Path) -> None:
    """Save a division with matched and unmatched votes and read it back unchanged."""
    repository = SQLiteDivisionRepository(tmp_path / "hansard.db")
    division = _division()

    await repository.replace_sitting_day_divisions([(division.date, division.house)], [division])

    assert await repository.list_divisions() == [division]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "repository_factory",
    [
        lambda tmp_path: InMemoryDivisionRepository(),
        lambda tmp_path: SQLiteDivisionRepository(tmp_path / "hansard.db"),
    ],
)
async def test_replacing_a_sitting_day_drops_its_old_divisions_only(
    tmp_path: Path,
    repository_factory,  # noqa: ANN001
) -> None:
    """Re-saving a sitting day removes its stale divisions and keeps other days'."""
    repository = repository_factory(tmp_path)
    kept = _division(date=date(2025, 11, 26))
    stale = _division(speech_seq=7)
    fresh = _division(speech_seq=5, result="Question negatived.")
    await repository.replace_sitting_day_divisions([], [kept, stale])

    await repository.replace_sitting_day_divisions([(fresh.date, fresh.house)], [fresh])

    assert [d.division_id for d in await repository.list_divisions()] == [
        kept.division_id,
        fresh.division_id,
    ]
    await repository.replace_sitting_day_divisions([(fresh.date, fresh.house)], [])
    assert [d.division_id for d in await repository.list_divisions()] == [kept.division_id]


@pytest.mark.asyncio
async def test_sqlite_division_repository_adds_the_question_to_an_older_table(
    tmp_path: Path,
) -> None:
    """Upgrade a divisions table saved before questions were captured, keeping its rows."""
    import aiosqlite

    path = tmp_path / "hansard.db"
    division = _division(question=None)
    await SQLiteDivisionRepository(path).replace_sitting_day_divisions([], [division])
    async with aiosqlite.connect(path) as connection:
        await connection.execute("ALTER TABLE hansard_divisions DROP COLUMN question")
        await connection.commit()

    divisions = await SQLiteDivisionRepository(path).list_divisions()

    assert divisions == [division]


@pytest.mark.parametrize(
    ("before", "expected"),
    [
        (
            "<speech><p>The SPEAKER (12:06): The question is that the amendment be agreed to.</p>"
            "</speech>",
            "That the amendment be agreed to.",
        ),
        (
            "<p>Question put:</p><p>That the words proposed to be omitted (Mr Fletcher's "
            "amendment) stand part of the question.</p>",
            "That the words proposed to be omitted (Mr Fletcher's amendment) stand part of the "
            "question.",
        ),
        (
            "<p>The question now is that the bill be now read a third time.</p>"
            "<p>Question put.</p>",
            "That the bill be now read a third time.",
        ),
        ("<p>Original question put: that this bill be now read a second time</p>",
         "That this bill be now read a second time."),
        ("<p>I rise to speak.</p>", None),
        (
            "<p>The question is that the motion be agreed to.</p><division/><p>Debate resumed.</p>",
            None,
        ),
    ],
)
def test_division_question_is_read_from_the_text_just_before_it(
    before: str,
    expected: str | None,
) -> None:
    """Read the question the chair put, but never from before an earlier division."""
    from bs4 import BeautifulSoup

    from ddd_policy_tracer.ingestion.hansard.parser import extract_division_question

    soup = BeautifulSoup(f"<subdebate.2>{before}<division id='this'/></subdebate.2>", "xml")

    assert extract_division_question(soup.find("division", id="this")) == expected
