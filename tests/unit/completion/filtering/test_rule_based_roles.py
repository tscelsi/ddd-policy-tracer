"""Tests for rule-based unsupported filters, document references and page roles."""

from __future__ import annotations

from datetime import date

import pytest

from ddd_policy_tracer.completion.filtering.metadata_filters import MetadataFilterContext
from ddd_policy_tracer.completion.filtering.rule_based_roles import (
    DocumentReferenceStrategy,
    PageRoleStrategy,
    UnsupportedFilterStrategy,
)
from ddd_policy_tracer.completion.page_context import PageContextPrompt

REFERENCE = date(2026, 11, 26)
MEMBER = PageContextPrompt(kind="member", label="Helen Haines")
PASSAGE = PageContextPrompt(
    kind="speech",
    label="Kate Chaney, second reading",
    selected_passage="The bill would cut approvals to 30 days.",
)


def _unsupported(question: str) -> set[str]:
    result = UnsupportedFilterStrategy().extract(question, reference_date=REFERENCE)
    assert result is not None
    return {value.split(" (")[0] for value in result["unsupported_filters"]}


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What have Labor members said about housing lately?", {"party"}),
        ("What did Greens members of the House of Representatives say?", {"party", "house"}),
        ("What did senators say about the bill?", {"house"}),
        ("What did Kerrynne Liddle say in the Senate about housing?", {"house"}),
        ("Show speeches from Question Time about energy prices.", {"debate_category"}),
        ("What did government backbenchers say about gas?", {"party", "role"}),
        ("What did the Teals say about the reform bill?", {"grouping"}),
        ("What did the member for Indi say about water?", {"electorate"}),
        ("Apart from Matthew Canavan, who argued for gas reservation?", {"speaker_exclusion"}),
    ],
)
def test_finds_constraints_the_index_cannot_apply(question: str, expected: set[str]) -> None:
    """Groups that spoke, and houses or debates where they spoke, are unsupported."""
    assert _unsupported(question) == expected


@pytest.mark.parametrize(
    "question",
    [
        "What did Helen Haines say about the Liberal Party's net zero policy?",
        "What did Helen Haines say about the Senate inquiry into supermarket prices?",
        "What did Andrew Gee say about leaving the National Party?",
        "What did Senator Canavan say about gas exports?",
        "What has the Opposition Leader said about energy prices?",
        "What has the Leader of the Opposition said about migration?",
        "What did the senator for the ACT who sits on the crossbench say about gas?",
        "What did Kate Chaney say about Question Time reform?",
    ],
)
def test_topics_and_single_members_are_not_unsupported(question: str) -> None:
    """A party or chamber named as a topic, or one member's office, is no filter."""
    assert _unsupported(question) == set()


def test_finds_source_and_seed_speeches() -> None:
    """A speech introduced with "in" scopes the evidence; "similar to" seeds discovery."""
    strategy = DocumentReferenceStrategy()
    source = strategy.extract(
        "In Helen Haines's speech on the Repeal Net Zero Bill 2025, what did she say?",
        reference_date=REFERENCE,
    )
    seed = strategy.extract(
        "Find speeches similar to Kate Chaney's second reading speech on the bill.",
        reference_date=REFERENCE,
    )
    assert source == {
        "source_document_references": ("Helen Haines's speech on the Repeal Net Zero Bill 2025",),
        "seed_document_references": (),
    }
    assert seed == {
        "source_document_references": (),
        "seed_document_references": ("Kate Chaney's second reading speech on the bill",),
    }


@pytest.mark.parametrize(
    ("question", "page", "expected"),
    [
        ("What has this member said about childcare?", MEMBER, ("scope", None)),
        ("Has she been consistent on net zero?", MEMBER, ("scope", None)),
        ("Who else argues like this member on net zero?", MEMBER, ("seed", None)),
        ("What did Sussan Ley say about energy prices last month?", MEMBER, ("unused", None)),
        ("Is this accurate?", PASSAGE, ("scope", "subject")),
        ("Who else argued this?", PASSAGE, ("seed", "seed")),
    ],
)
def test_page_and_passage_roles(
    question: str,
    page: PageContextPrompt,
    expected: tuple[str, str | None],
) -> None:
    """Deictic words scope to the page, "who else" seeds from it, a named subject skips it."""
    result = PageRoleStrategy().extract(question, reference_date=REFERENCE, page_context=page)
    assert result == {"page_context_role": expected[0], "passage_role": expected[1]}


def test_page_roles_follow_a_stated_role_and_defer_when_unclear() -> None:
    """A role the user chose wins; a question with no cue at all defers."""
    stated = PageContextPrompt(kind="member", label="Helen Haines", stated_role="seed")
    strategy = PageRoleStrategy()
    assert strategy.extract("Find more on gas.", reference_date=REFERENCE, page_context=stated) == {
        "page_context_role": "seed",
        "passage_role": None,
    }
    assert (
        strategy.extract("Any more on gas?", reference_date=REFERENCE, page_context=MEMBER) is None
    )
    assert strategy.extract("q", reference_date=REFERENCE) == {
        "page_context_role": None,
        "passage_role": None,
    }


def test_follow_ups_defer() -> None:
    """Follow-ups depend on the earlier request, so the fallback reads them."""
    context = MetadataFilterContext(correction="Only the Senate.")
    for strategy in (UnsupportedFilterStrategy(), DocumentReferenceStrategy()):
        assert strategy.extract("q", reference_date=REFERENCE, context=context) is None
