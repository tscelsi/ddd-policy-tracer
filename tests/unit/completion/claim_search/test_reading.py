"""Verify how plain questions become a topic and filters."""

from __future__ import annotations

from datetime import date

import pytest

from ddd_policy_tracer.completion.claim_search.models import ClaimSort
from ddd_policy_tracer.completion.claim_search.reading import RuleBasedQuestionReader
from ddd_policy_tracer.enrichment.claims.models import ClaimKind
from ddd_policy_tracer.ingestion.hansard.models import Talker

TODAY = date(2026, 12, 31)


def _talker(talker_id: str, first: str, last: str, party: str) -> Talker:
    """Build a catalog member."""
    return Talker(
        id=talker_id,
        name=f"{last}, {first}",
        first_name=first,
        last_name=last,
        electorate=None,
        party=party,
    )


READER = RuleBasedQuestionReader(
    [
        _talker("hogan", "Kevin John", "Hogan", "NATS"),
        _talker("dutton", "Peter", "Dutton", "LNP"),
        _talker("king-c", "Catherine", "King", "ALP"),
        _talker("king-m", "Madeleine", "King", "ALP"),
    ],
    corpus_start=date(2024, 2, 6),
)


@pytest.mark.parametrize(
    ("question", "topic", "talkers", "parties"),
    [
        ("What did Kevin Hogan say about net zero?", "net zero", ("hogan",), ()),
        ("How has Kevin Hogan\u2019s stance on net zero changed?", "net zero", ("hogan",), ()),
        ("How has Labor's plan for net zero changed over time?", "net zero", (), "labor"),
        ("What do the Greens think about gas and coal?", "gas and coal", (), "greens"),
        ("the NDIS plan budget", "NDIS plan budget", (), ()),
        ("Who wants to scrap net zero?", "scrap net zero", (), ()),
        ("climate change", "climate change", (), ()),
        ("What has the Coalition said about Labor's plan?", "Labor's plan", (), "coalition"),
        ("What did Hogan say about Peter Dutton?", "Peter Dutton", ("hogan",), ()),
        ("cost of living and the labour market", "cost of living and the labour market", (), ()),
        ("What is the stance of One Nation on wind farms?", "wind farms", (), "one-nation"),
        ("", "", (), ()),
    ],
)
def test_question_is_split_into_a_topic_and_who_is_speaking(
    question: str,
    topic: str,
    talkers: tuple[str, ...],
    parties: tuple[str, ...] | str,
) -> None:
    """Search the speaker's own claims, and leave people spoken about in the topic."""
    reading = READER.read(question, today=TODAY)

    assert reading.topic == topic
    assert reading.filters.talker_ids == talkers
    assert reading.filters.parties == ((parties,) if isinstance(parties, str) else parties)
    assert reading.notes == ()


@pytest.mark.parametrize(
    ("question", "date_from", "date_to"),
    [
        ("What did Kevin Hogan say about net zero in 2025?", "2025-01-01", "2025-12-31"),
        ("Kevin Hogan on net zero since March 2025", "2025-03-01", None),
        (
            "What did Kevin Hogan say about net zero between 2024 and 2025?",
            "2024-01-01",
            "2025-12-31",
        ),
    ],
)
def test_period_becomes_a_filter(question: str, date_from: str, date_to: str | None) -> None:
    """Take the dates out of the topic."""
    reading = READER.read(question, today=TODAY)

    assert reading.topic == "net zero"
    assert reading.filters.date_from == date.fromisoformat(date_from)
    assert reading.filters.date_to == (date.fromisoformat(date_to) if date_to else None)


def test_target_year_stays_in_the_topic() -> None:
    """Do not read "net zero by 2050" as a period to search."""
    reading = READER.read("What did Hogan say about net zero by 2050?", today=TODAY)

    assert reading.topic == "net zero by 2050"
    assert (reading.filters.date_from, reading.filters.date_to) == (None, None)


def test_asking_for_promises_filters_by_commitment() -> None:
    """Show commitments when the question asks what was promised."""
    reading = READER.read("What has Labor promised on nuclear?", today=TODAY)

    assert reading.topic == "nuclear"
    assert reading.filters.kind is ClaimKind.COMMITMENT
    assert reading.filters.parties == ("labor",)


def test_change_over_time_lists_oldest_first() -> None:
    """Put claims in date order when the question is about change."""
    assert READER.read("How has Hogan's view changed?", today=TODAY).sort is ClaimSort.OLDEST
    assert READER.read("Hogan on climate change", today=TODAY).sort is None


def test_shared_surname_is_left_to_the_reader() -> None:
    """Say that a name is ambiguous instead of guessing."""
    reading = READER.read("What did King say about roads?", today=TODAY)

    assert reading.filters.talker_ids == ()
    assert "called King" in reading.notes[0]
