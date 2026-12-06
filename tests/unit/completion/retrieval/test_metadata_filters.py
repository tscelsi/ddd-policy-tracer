"""Verify structured metadata filter parsing and date-bound conversion."""

import json
from datetime import date

import pytest
from pydantic import ValidationError

from ddd_policy_tracer.completion.filtering.metadata_filters import (
    AppliedFilterValue,
    AppliedMetadataFilters,
    MetadataFilter,
    MetadataFilterExtraction,
)


def test_parse_metadata_filter_extraction_returns_typed_values() -> None:
    """Convert provider JSON into dates, speaker names, and unsupported constraints."""
    extracted = MetadataFilterExtraction.model_validate_json(
        json.dumps(
            {
                "date_from": "2024-01-01",
                "date_to": None,
                "speaker_names": ["Tanya Plibersek"],
                "source_document_references": ["scope-speech"],
                "seed_document_references": ["seed-speech"],
                "unsupported_filters": [],
                "clarification_question": None,
            },
        ),
    )

    assert extracted == MetadataFilterExtraction(
        date_from=date(2024, 1, 1),
        date_to=None,
        speaker_names=("Tanya Plibersek",),
        source_document_references=("scope-speech",),
        seed_document_references=("seed-speech",),
        unsupported_filters=(),
        clarification_question=None,
    )


def test_bill_only_filter_is_not_empty_and_round_trips_as_applied_filter() -> None:
    """Keep bill-only retrieval constraints visible in the completion response."""
    metadata_filter = MetadataFilter(bill_ids=("bill-1",))
    applied_filters = AppliedMetadataFilters(
        bills=(AppliedFilterValue(id="bill-1", name="Example Bill"),),
    )

    assert not metadata_filter.is_empty
    assert not applied_filters.is_empty
    assert applied_filters.to_retrieval_filter() == metadata_filter


def test_empty_applied_filter_state_is_explicit() -> None:
    """Represent a broad retrieval with an empty applied-filter state."""
    applied_filters = AppliedMetadataFilters()

    assert applied_filters.is_empty
    assert applied_filters.to_retrieval_filter().is_empty


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("not json", "Invalid JSON: expected ident at line 1 column 2"),
        (
            '{"date_from":"2024-02-31","date_to":null,"speaker_names":[],"unsupported_filters":[],"clarification_question":null}',
            "Input should be a valid date or datetime, day value is outside expected range",
        ),
    ],
)
def test_parse_metadata_filter_extraction_rejects_malformed_content(
    content: str,
    message: str,
) -> None:
    """Raise an explicit error for invalid structured provider output."""
    with pytest.raises(ValidationError) as e:
        MetadataFilterExtraction.model_validate_json(content)
    assert e.value.errors()[0]["msg"] == message
