"""Tests for evidence lanes, follow-ups, clarifications and described members and bills."""

from __future__ import annotations

from datetime import date

import pytest

from ddd_policy_tracer.completion.filtering.catalog_names import (
    CatalogBillStrategy,
    CatalogSpeakerStrategy,
)
from ddd_policy_tracer.completion.filtering.clarification import ClarificationStrategy
from ddd_policy_tracer.completion.filtering.composite_extractor import (
    CompositeMetadataFilterExtractor,
)
from ddd_policy_tracer.completion.filtering.followups import FollowUpExtractor
from ddd_policy_tracer.completion.filtering.lanes import EvidenceLaneStrategy
from ddd_policy_tracer.completion.filtering.metadata_filters import (
    AppliedFilterValue,
    AppliedMetadataFilters,
    ClarificationExchange,
    MetadataFilterContext,
    MetadataFilterExtraction,
)
from ddd_policy_tracer.completion.filtering.rule_based_dates import RuleBasedDateStrategy
from ddd_policy_tracer.ingestion.hansard.models import Bill, Talker

REFERENCE = date(2026, 11, 26)


def _talker(talker_id: str, first: str, last: str, electorate: str, party: str) -> Talker:
    return Talker(
        id=talker_id,
        name=f"{last}, {first}",
        first_name=first,
        last_name=last,
        electorate=electorate,
        party=party,
    )


TALKERS = [
    _talker("1", "Helen", "Haines", "Indi", "IND"),
    _talker("2", "Rick", "Wilson", "O'Connor", "LP"),
    _talker("3", "Tim", "Wilson", "Goldstein", "LP"),
    _talker("4", "Sussan Penelope", "Ley", "Farrer", "LP"),
    _talker("5", "Peter Craig", "Dutton", "Dickson", "LP"),
    _talker("6", "David", "Pocock", "Australian Capital Territory", "IND"),
    _talker("7", "Katy", "Gallagher", "Australian Capital Territory", "ALP"),
    _talker("8", "Kevin", "Hogan", "Page", "NATS"),
]
BILLS = [
    Bill(id="b1", name="Repeal Net Zero Bill 2025"),
    Bill(id="b2", name="Scrap Net Zero (Cheaper Energy) Bill 2026"),
    Bill(id="b3", name="Early Childhood Education and Care (Three Day Guarantee) Bill 2025"),
]
SPEAKERS = CatalogSpeakerStrategy(TALKERS)
BILL_STRATEGY = CatalogBillStrategy(BILLS)
LANES = EvidenceLaneStrategy(SPEAKERS, RuleBasedDateStrategy())


def _lanes(question: str) -> list[tuple[tuple[str, ...], date | None, date | None]]:
    result = LANES.extract(question, reference_date=REFERENCE)
    assert result is not None
    return [(lane.speaker_names, lane.date_from, lane.date_to) for lane in result["evidence_lanes"]]


def test_a_comparison_of_members_gives_one_lane_each() -> None:
    """Each compared member gets a lane, and no top-level speaker filter."""
    result = LANES.extract(
        "How do Helen Haines and Rick Wilson differ on the Repeal Net Zero Bill 2025?",
        reference_date=REFERENCE,
    )
    assert result is not None
    assert result["speaker_names"] == ()
    assert _lanes("Compare Helen Haines and Rick Wilson on net zero.") == [
        (("Helen Haines",), None, None),
        (("Rick Wilson",), None, None),
    ]


def test_each_member_keeps_their_own_period_and_a_shared_one_stays_on_top() -> None:
    """A period named for one member scopes their lane; one after all of them scopes every lane."""
    assert _lanes("Compare what Haines said in 2024 with what Rick Wilson said in 2026.") == [
        (("Helen Haines",), date(2024, 1, 1), date(2024, 12, 31)),
        (("Rick Wilson",), date(2026, 1, 1), date(2026, 12, 31)),
    ]
    shared = LANES.extract(
        "Compare Helen Haines and Rick Wilson on gas over the last 12 months.",
        reference_date=REFERENCE,
    )
    assert shared is not None
    assert (shared["date_from"], shared["date_to"]) == (date(2025, 11, 26), date(2026, 11, 26))


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        (
            "How has Kevin Hogan's approach changed between 2024 and 2026?",
            [(date(2024, 1, 1), date(2024, 12, 31)), (date(2026, 1, 1), date(2026, 12, 31))],
        ),
        (
            "What did Kevin Hogan raise in July and later in October 2025?",
            [(date(2025, 7, 1), date(2025, 7, 31)), (date(2025, 10, 1), date(2025, 10, 31))],
        ),
        (
            "How did Kevin Hogan talk about nuclear before and after the 2025 federal election?",
            [(None, date(2025, 5, 2)), (date(2025, 5, 3), None)],
        ),
    ],
)
def test_a_chronology_gives_one_lane_per_period(
    question: str,
    expected: list[tuple[date | None, date | None]],
) -> None:
    """The member stays on top and each period becomes a lane."""
    result = LANES.extract(question, reference_date=REFERENCE)
    assert result is not None
    assert result["speaker_names"] == ("Kevin Hogan",)
    assert [(lane.date_from, lane.date_to) for lane in result["evidence_lanes"]] == expected


def test_a_range_and_a_plain_list_are_not_lanes() -> None:
    """A "between March and May" range is one period; two members who both spoke are speakers."""
    ranged = LANES.extract(
        "What did Haines say between March and May 2025?",
        reference_date=REFERENCE,
    )
    listed = LANES.extract("What did Helen Haines and Rick Wilson say?", reference_date=REFERENCE)
    assert ranged is not None
    assert listed is not None
    assert ranged["evidence_lanes"] == ()
    assert (ranged["date_from"], ranged["date_to"]) == (date(2025, 3, 1), date(2025, 5, 31))
    assert listed["speaker_names"] == ("Helen Haines", "Rick Wilson")


def test_offices_and_descriptions_resolve_to_one_member() -> None:
    """The office holder on the reference date, or the one senator a description fits."""
    assert SPEAKERS.extract(
        "What has the Opposition Leader said about energy?",
        reference_date=REFERENCE,
    ) == {"speaker_names": ("Sussan Ley",)}
    assert SPEAKERS.extract(
        "What has the Opposition Leader said about energy?",
        reference_date=date(2024, 6, 1),
    ) == {"speaker_names": ("Peter Dutton",)}
    assert SPEAKERS.extract(
        "What did the senator for the ACT who sits on the crossbench say about gas?",
        reference_date=REFERENCE,
    ) == {"speaker_names": ("David Pocock",)}


def test_a_described_bill_resolves_only_when_one_title_fits() -> None:
    """A clear description names its bill; a description fitting several titles names none."""
    assert BILL_STRATEGY.extract(
        "What did members say about the bill guaranteeing three days of childcare?",
        reference_date=REFERENCE,
    ) == {"bill_names": ("Early Childhood Education and Care (Three Day Guarantee) Bill 2025",)}
    assert BILL_STRATEGY.extract(
        "What did members say about the bill to scrap net zero?",
        reference_date=REFERENCE,
    ) == {"bill_names": ()}


@pytest.mark.parametrize(
    ("question", "asks"),
    [
        ("What did he say about it?", True),
        ("Compare them on net zero.", True),
        ("What did Helen Haines say last week in 2024?", True),
        ("What did members say about the bill to scrap net zero?", True),
        ("What did Helen Haines say about her electorate?", False),
        ("Which members said they opposed the bill?", False),
        ("What did Helen Haines say last week?", False),
    ],
)
def test_clarification_questions(question: str, *, asks: bool) -> None:
    """Ask about pronouns with no referent, contradictory dates and ambiguous descriptions."""
    result = ClarificationStrategy(SPEAKERS, BILL_STRATEGY).extract(
        question,
        reference_date=REFERENCE,
    )
    assert result is not None
    assert (result["clarification_question"] is not None) == asks


class _Fallback:
    def __init__(self) -> None:
        self.calls = 0

    def extract(self, question: str, **_kwargs: object) -> MetadataFilterExtraction:
        self.calls += 1
        return MetadataFilterExtraction(speaker_names=("Kevin Hogan",))


def _follow_up(
    context: MetadataFilterContext,
    question: str = "What did they say?",
) -> tuple[
    MetadataFilterExtraction,
    _Fallback,
]:
    fallback = _Fallback()
    extractor = FollowUpExtractor(
        CompositeMetadataFilterExtractor([LANES, BILL_STRATEGY]),
        SPEAKERS,
        BILL_STRATEGY,
        fallback=fallback,
    )
    return extractor.extract(question, reference_date=REFERENCE, context=context), fallback


HAINES = AppliedMetadataFilters(
    speakers=(AppliedFilterValue(id="1", name="Helen Haines"),),
    date_from=date(2026, 10, 1),
    date_to=date(2026, 10, 31),
)


@pytest.mark.parametrize(
    ("correction", "speakers", "dates"),
    [
        (
            "Actually, I meant Rick Wilson.",
            ("Rick Wilson",),
            (date(2026, 10, 1), date(2026, 10, 31)),
        ),
        (
            "And Rick Wilson too.",
            ("Helen Haines", "Rick Wilson"),
            (date(2026, 10, 1), date(2026, 10, 31)),
        ),
        ("Forget the dates.", ("Helen Haines",), (None, None)),
        (
            "Make that all of 2025 instead.",
            ("Helen Haines",),
            (date(2025, 1, 1), date(2025, 12, 31)),
        ),
        (
            "Go back one more month as well.",
            ("Helen Haines",),
            (date(2026, 9, 1), date(2026, 10, 31)),
        ),
        (
            "Not her, the independent senator from the ACT.",
            ("David Pocock",),
            (date(2026, 10, 1), date(2026, 10, 31)),
        ),
    ],
)
def test_corrections_change_one_dimension_of_the_earlier_filters(
    correction: str,
    speakers: tuple[str, ...],
    dates: tuple[date | None, date | None],
) -> None:
    """A correction replaces, adds to, drops or extends what it names and keeps the rest."""
    extraction, fallback = _follow_up(
        MetadataFilterContext(applied_filters=HAINES, correction=correction),
    )
    assert extraction.speaker_names == speakers
    assert (extraction.date_from, extraction.date_to) == dates
    assert fallback.calls == 0


def test_a_clarification_answer_settles_the_ambiguous_name() -> None:
    """The answer "Rick Wilson" settles which Wilson the question meant."""
    context = MetadataFilterContext(
        clarification_history=(
            ClarificationExchange(question="Which Wilson?", answer="Rick Wilson"),
        ),
    )
    extraction, _ = _follow_up(context, "What did Wilson say about net zero?")
    assert extraction.speaker_names == ("Rick Wilson",)


def test_an_unreadable_correction_goes_to_the_fallback() -> None:
    """When the rules recognise nothing in a correction, the fallback reads the follow-up."""
    extraction, fallback = _follow_up(
        MetadataFilterContext(applied_filters=HAINES, correction="Hmm, the other one."),
    )
    assert fallback.calls == 1
    assert extraction.speaker_names == ("Kevin Hogan",)
