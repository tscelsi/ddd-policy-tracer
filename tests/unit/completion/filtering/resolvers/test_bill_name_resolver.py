"""Tests for resolving English bill names against the Hansard bill catalog."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from ddd_policy_tracer.completion.filtering.resolvers.base_resolver import ResolutionResult
from ddd_policy_tracer.completion.filtering.resolvers.bill_name_resolver import (
    MongoBillNameResolver,
)
from ddd_policy_tracer.ingestion.hansard.models import Bill

_UNIVERSITIES_BILL = Bill(
    id="r7311",
    name=(
        "Universities Accord (National Higher Education Code to Prevent and Respond "
        "to Gender-based Violence) (Consequential Amendments) Bill 2025"
    ),
)


class FakeBillRepository:
    """Return a fixed bill catalog while counting catalog reads."""

    def __init__(self, bills: Sequence[Bill]) -> None:
        """Store the catalog and initialize the read counter."""
        self.bills = list(bills)
        self.read_count = 0

    async def list_bills(self) -> list[Bill]:
        """Return the configured bill catalog."""
        self.read_count += 1
        return self.bills

    async def save_bills(self, bills: list[Bill]) -> None:
        """Replace the configured catalog for contract compatibility."""
        self.bills = bills

    async def get_bill_by_id(self, id: str) -> Bill | None:
        """Return the bill with the requested identifier."""
        return next((bill for bill in self.bills if bill.id == id), None)


@pytest.mark.parametrize(
    "query",
    [
        _UNIVERSITIES_BILL.name,
        "Universities Accord",
        "Uni Accord",
        "Universties Accord",
        "gender based violence consequential amendments",
    ],
)
async def test_bill_name_matches_full_shortened_and_colloquial_names(query: str) -> None:
    """Resolve canonical titles and meaningful shortened or abbreviated forms."""
    resolver = MongoBillNameResolver(FakeBillRepository([_UNIVERSITIES_BILL]))

    result = await resolver.resolve([query])

    assert result == ResolutionResult(
        ids=("r7311",),
        canonical_names=(_UNIVERSITIES_BILL.name,),
    )


async def test_resolver_matches_canonical_id_case_insensitively() -> None:
    """Resolve an explicit bill identifier as an exact match."""
    resolver = MongoBillNameResolver(FakeBillRepository([_UNIVERSITIES_BILL]))

    result = await resolver.resolve(["R7311"])

    assert result == ResolutionResult(
        ids=("r7311",),
        canonical_names=(_UNIVERSITIES_BILL.name,),
    )


@pytest.mark.parametrize("query", ["", " ", "education bill"])
async def test_bill_name_rejects_blank_or_generic_names(query: str) -> None:
    """Ask for clarification instead of resolving blank or generic names."""
    resolver = MongoBillNameResolver(FakeBillRepository([_UNIVERSITIES_BILL]))

    result = await resolver.resolve([query])

    assert result.ids == ()
    assert result.clarification_question is not None


async def test_resolver_returns_bill_id_for_short_name_and_caches_catalog() -> None:
    """Resolve a shortened name and reuse the loaded bill catalog."""
    repository = FakeBillRepository([_UNIVERSITIES_BILL])
    resolver = MongoBillNameResolver(repository)

    first = await resolver.resolve(["Universities Accord"])
    second = await resolver.resolve(["Uni Accord"])

    expected = ResolutionResult(
        ids=("r7311",),
        canonical_names=(_UNIVERSITIES_BILL.name,),
    )
    assert first == expected
    assert second == expected
    assert repository.read_count == 1


async def test_resolver_requests_clarification_for_ambiguous_short_name() -> None:
    """Do not choose arbitrarily when a shortened title matches multiple bills."""
    repository = FakeBillRepository(
        [
            _UNIVERSITIES_BILL,
            Bill(
                id="r9000",
                name="Universities Accord (Implementation) Bill 2025",
            ),
        ],
    )
    resolver = MongoBillNameResolver(repository)

    result = await resolver.resolve(["Universities Accord"])

    assert result.ids == ()
    assert result.clarification_question is not None
    assert "multiple matches" in result.clarification_question


async def test_resolver_returns_empty_result_without_loading_catalog_for_no_names() -> None:
    """Avoid a repository read when there is no bill constraint to resolve."""
    repository = FakeBillRepository([_UNIVERSITIES_BILL])

    result = await MongoBillNameResolver(repository).resolve([])

    assert result == ResolutionResult()
    assert repository.read_count == 0


_GAS_BILL = Bill(id="r7400", name="Domestic Gas Reservation Bill 2026")


@pytest.mark.parametrize(
    "query",
    ["Domestic Gas Reservation Bill 2026", "domestic gas reservation bill", "r7400"],
)
async def test_resolver_finds_bill_added_to_catalog_after_it_was_loaded(query: str) -> None:
    """Reload a cached catalog on a miss, so newly ingested bills still resolve."""
    repository = FakeBillRepository([_UNIVERSITIES_BILL])
    resolver = MongoBillNameResolver(repository)
    await resolver.resolve(["Universities Accord"])

    repository.bills = [_UNIVERSITIES_BILL, _GAS_BILL]
    result = await resolver.resolve([query])

    assert result == ResolutionResult(ids=("r7400",), canonical_names=(_GAS_BILL.name,))
    assert repository.read_count == 2


async def test_resolver_reloads_catalog_once_for_a_name_no_bill_matches() -> None:
    """Ask for clarification after one reload, without a reload per unmatched name."""
    repository = FakeBillRepository([_UNIVERSITIES_BILL])
    resolver = MongoBillNameResolver(repository)

    result = await resolver.resolve(["Domestic Gas Reservation", "Gas Reservation"])

    assert result.ids == ()
    assert result.clarification_question is not None
    assert "couldn't find" in result.clarification_question
    assert repository.read_count == 2


_GAS_BILLS = [
    Bill(id="r7559", name="Domestic Gas Reservation Bill 2026"),
    Bill(id="r7561", name="Domestic Gas Reservation (Consequential Amendments) Bill 2026"),
    Bill(id="r7560", name="Domestic Gas Reservation Levy Bill 2026"),
]


async def test_exact_bill_name_wins_over_longer_related_bills() -> None:
    """Resolve a full title to that bill, not to every bill whose title contains it."""
    resolver = MongoBillNameResolver(FakeBillRepository(_GAS_BILLS))

    result = await resolver.resolve(["Domestic Gas Reservation Bill 2026"])

    assert result == ResolutionResult(
        ids=("r7559",),
        canonical_names=("Domestic Gas Reservation Bill 2026",),
    )


async def test_same_named_house_and_senate_bills_resolve_together() -> None:
    """Treat bills that share one title, such as House and Senate versions, as alternatives."""
    resolver = MongoBillNameResolver(
        FakeBillRepository(
            [
                Bill(id="s1469", name="Repeal Net Zero Bill 2025"),
                Bill(id="r7346", name="Repeal Net Zero Bill 2025"),
            ],
        ),
    )

    result = await resolver.resolve(["Repeal Net Zero Bill"])

    assert result == ResolutionResult(
        ids=("s1469", "r7346"),
        canonical_names=("Repeal Net Zero Bill 2025", "Repeal Net Zero Bill 2025"),
    )


async def test_shortened_name_matching_differently_named_bills_still_asks() -> None:
    """Keep asking when a short name fits bills with different titles."""
    resolver = MongoBillNameResolver(FakeBillRepository(_GAS_BILLS))

    result = await resolver.resolve(["gas reservation"])

    assert result.ids == ()
    assert result.clarification_question is not None
