"""Tests for the GLiNER2 speaker and bill strategies, with a stand-in model."""

from __future__ import annotations

from datetime import date
from typing import Any

from ddd_policy_tracer.completion.filtering.catalog_names import (
    CatalogBillStrategy,
    CatalogSpeakerStrategy,
)
from ddd_policy_tracer.completion.filtering.gliner_names import (
    BILL_LABEL,
    MENTIONED_LABEL,
    SPEAKER_LABEL,
    Gliner2BillStrategy,
    Gliner2NameModel,
    Gliner2SpeakerStrategy,
)
from ddd_policy_tracer.ingestion.hansard.models import Bill, Talker

REFERENCE = date(2026, 11, 26)
TALKERS = [
    Talker(
        id="1",
        name="Haines, Helen",
        first_name="Helen",
        last_name="Haines",
        electorate=None,
        party=None,
    ),
    Talker(
        id="2",
        name="Wilson, Rick",
        first_name="Rick",
        last_name="Wilson",
        electorate=None,
        party=None,
    ),
]
BILLS = [Bill(id="b1", name="Repeal Net Zero Bill 2025")]


class _Extractor:
    def __init__(self, entities: dict[str, list[str]]) -> None:
        self.entities = entities
        self.calls = 0

    def extract_entities(
        self,
        text: str,
        entity_types: dict[str, str],
        threshold: float = 0.5,
    ) -> dict[str, Any]:
        self.calls += 1
        return {"entities": self.entities}


def _strategies(entities: dict[str, list[str]]) -> tuple[Any, Any, _Extractor]:
    extractor = _Extractor(entities)
    model = Gliner2NameModel(extractor)
    return (
        Gliner2SpeakerStrategy(model, CatalogSpeakerStrategy(TALKERS)),
        Gliner2BillStrategy(model, CatalogBillStrategy(BILLS)),
        extractor,
    )


def test_maps_speaker_and_bill_spans_onto_the_catalogs() -> None:
    """Spans come out as catalog names, from one model call shared by both fields."""
    speakers, bills, extractor = _strategies(
        {SPEAKER_LABEL: ["Haines"], MENTIONED_LABEL: [], BILL_LABEL: ["repeal net zero bill"]},
    )
    question = "What did Haines say about the repeal net zero bill?"
    assert speakers.extract(question, reference_date=REFERENCE) == {
        "speaker_names": ("Helen Haines",),
    }
    assert bills.extract(question, reference_date=REFERENCE) == {
        "bill_names": ("Repeal Net Zero Bill 2025",),
    }
    assert extractor.calls == 1


def test_drops_mentions_and_names_outside_the_catalog() -> None:
    """A span also labelled as mentioned, or naming nobody in the catalog, is dropped."""
    speakers, _, _ = _strategies(
        {
            SPEAKER_LABEL: ["Rick Wilson", "Penny Wong"],
            MENTIONED_LABEL: ["Rick Wilson"],
            BILL_LABEL: [],
        },
    )
    result = speakers.extract(
        "What did Penny Wong say about Rick Wilson?",
        reference_date=REFERENCE,
    )
    assert result == {"speaker_names": ()}


def test_defers_comparisons_and_unknown_bills() -> None:
    """Several speakers in a comparison, or a bill span with no catalog match, defer."""
    speakers, bills, _ = _strategies(
        {
            SPEAKER_LABEL: ["Helen Haines", "Rick Wilson"],
            MENTIONED_LABEL: [],
            BILL_LABEL: ["the widget bill"],
        },
    )
    question = "Compare Helen Haines and Rick Wilson on the widget bill."
    assert speakers.extract(question, reference_date=REFERENCE) is None
    assert bills.extract(question, reference_date=REFERENCE) is None
