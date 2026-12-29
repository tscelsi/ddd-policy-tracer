"""Tests for the catalog gazetteer speaker and bill strategies."""

from __future__ import annotations

from datetime import date

import pytest

from ddd_policy_tracer.completion.filtering.catalog_names import (
    CatalogBillStrategy,
    CatalogSpeakerStrategy,
)
from ddd_policy_tracer.completion.filtering.metadata_filters import MetadataFilterContext
from ddd_policy_tracer.ingestion.hansard.models import Bill, Talker

REFERENCE = date(2026, 11, 26)


def _talker(talker_id: str, first: str, last: str) -> Talker:
    return Talker(
        id=talker_id,
        name=f"{last}, {first}",
        first_name=first,
        last_name=last,
        electorate=None,
        party=None,
    )


TALKERS = [
    _talker("1", "Helen", "Haines"),
    _talker("2", "Rick", "Wilson"),
    _talker("3", "Tim", "Wilson"),
    _talker("4", "Peter Craig", "Dutton"),
    _talker("5", "Jacinta", "Nampijinpa Price"),
    _talker("6", "Melissa Lee", "Price"),
    _talker("7", "Sarah", "Hanson-Young"),
    _talker("8", "Anthony", "Albanese"),
]
BILLS = [
    Bill(id="b1", name="Repeal Net Zero Bill 2025"),
    Bill(id="b2", name="Domestic Gas Reservation Bill 2026"),
    Bill(id="b3", name="Domestic Gas Reservation (Consequential Amendments) Bill 2026"),
    Bill(id="b4", name="Scrap Net Zero (Cheaper Energy) Bill 2026"),
]


def _speakers(question: str) -> tuple[str, ...] | None:
    result = CatalogSpeakerStrategy(TALKERS).extract(question, reference_date=REFERENCE)
    return None if result is None else tuple(result["speaker_names"])


def _bills(question: str) -> tuple[str, ...] | None:
    result = CatalogBillStrategy(BILLS).extract(question, reference_date=REFERENCE)
    return None if result is None else tuple(result["bill_names"])


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What has Helen Haines said about aged care?", ("Helen Haines",)),
        ("What did Haines say about farmers?", ("Helen Haines",)),
        ("what did helen haines say about farmers", ("Helen Haines",)),
        ("Summarise Haines's remarks on net zero.", ("Helen Haines",)),
        ("What did Peter Dutton say about nuclear power?", ("Peter Dutton",)),
        ("What has Jacinta Price said about the Voice?", ("Jacinta Nampijinpa Price",)),
        ("What did Melissa Price say?", ("Melissa Price",)),
        ("Find Sarah Hanson-Young's speeches on forests.", ("Sarah Hanson-Young",)),
        ("What did Rick Wilson say about gas?", ("Rick Wilson",)),
        ("What did Wilson say about gas?", ("Wilson",)),
        ("What did Albo say about housing?", ("Anthony Albanese",)),
    ],
)
def test_finds_searched_speakers(question: str, expected: tuple[str, ...]) -> None:
    """Names in the catalog come out as one canonical member, or the surname if ambiguous."""
    assert _speakers(question) == expected


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What did Helen Haines say about Peter Dutton?", ("Helen Haines",)),
        ("Who criticised Peter Dutton's nuclear plan?", ()),
        ("What has been said about Peter Dutton's claims?", ()),
        ("Apart from Helen Haines, who spoke on aged care?", ()),
        ("What was said about the Black Summer fires?", ()),
    ],
)
def test_mentioned_people_are_not_speakers(question: str, expected: tuple[str, ...]) -> None:
    """People the question is about, or excludes, are not the speakers searched."""
    assert _speakers(question) == expected


@pytest.mark.parametrize(
    "question",
    [
        "Compare what Helen Haines and Rick Wilson said about net zero.",
        "What has the Minister for Housing said about rents?",
    ],
)
def test_defers_comparisons_and_unknown_roles(question: str) -> None:
    """Comparisons (evidence lanes) and offices without a known holder go to the fallback."""
    assert _speakers(question) is None


def test_a_named_source_speech_is_not_a_speaker_filter() -> None:
    """A question scoped to a named speech searches that document, not that speaker."""
    question = "In Helen Haines's speech on the Repeal Net Zero Bill 2025, what did she say?"
    assert _speakers(question) == ()
    assert _bills(question) == ()


def test_defers_follow_ups() -> None:
    """A follow-up depends on the earlier filters, which only the fallback reads."""
    strategy = CatalogSpeakerStrategy(TALKERS)
    context = MetadataFilterContext(correction="Rick Wilson, not Tim.")
    assert strategy.extract("And Wilson?", reference_date=REFERENCE, context=context) is None


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        (
            "What were the arguments on the Repeal Net Zero Bill 2025?",
            ("Repeal Net Zero Bill 2025",),
        ),
        ("what was said about the repeal net zero bill", ("Repeal Net Zero Bill 2025",)),
        (
            "Summarise the debate on the gas reservation bill.",
            ("Domestic Gas Reservation Bill 2026",),
        ),
        ("What did Rick Wilson say about this bill?", ()),
        ("What did members say about housing?", ()),
        (
            "Not the Scrap Net Zero (Cheaper Energy) Bill 2026, the other one: the Repeal Net Zero "
            "Bill 2025.",
            ("Repeal Net Zero Bill 2025",),
        ),
    ],
)
def test_finds_named_bills(question: str, expected: tuple[str, ...]) -> None:
    """Full titles, titles without the year and short names resolve to one catalog bill."""
    assert _bills(question) == expected


def test_defers_unknown_bills_and_leaves_ambiguous_descriptions_to_a_question() -> None:
    """An unknown bill goes to the fallback; a description fitting two titles names none."""
    assert _bills("What was said about the widget bill?") is None
    assert _bills("What did members say about the bill to scrap net zero?") == ()
