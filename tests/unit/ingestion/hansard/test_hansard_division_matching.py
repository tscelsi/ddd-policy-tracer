"""Verify division voter names resolve to reliable Hansard talker IDs."""

import pytest

from ddd_policy_tracer.ingestion.hansard.division import parse_name
from ddd_policy_tracer.ingestion.hansard.models import Talker
from ddd_policy_tracer.ingestion.hansard.parser import resolve_talker_names
from ddd_policy_tracer.ingestion.hansard.service_layer import find_talker_from_name


class _TalkerRepository:
    """Provide an in-memory catalog through the talker repository port."""

    def __init__(self, talkers: list[Talker]) -> None:
        """Store the talkers available for name resolution."""
        self._talkers = talkers

    async def list_talkers(self) -> list[Talker]:
        """Return the catalog used by division matching."""
        return self._talkers

    async def find_by_name(self, name: str) -> Talker | None:
        """Return no direct match because tests exercise catalog-based matching."""
        return None


def _talker(talker_id: str, first_name: str) -> Talker:
    """Create one Smith talker for matching scenarios."""
    return Talker(
        id=talker_id,
        name=f"Smith, {first_name} MP",
        first_name=first_name,
        last_name="Smith",
        electorate=None,
        party=None,
    )


def test_parse_name_splits_initials_without_spaces() -> None:
    """Treat adjacent dotted initials as separate given-name initials."""
    assert parse_name(" Smith, A.B. (Teller) ") == ["smith", "a", "b"]


@pytest.mark.asyncio
async def test_find_talker_prefers_the_best_initial_sequence_match() -> None:
    """Prefer a full initials match over a less specific first-name match."""
    repository = _TalkerRepository(
        [
            _talker("single-name", "Alex"),
            _talker("full-match", "Alex Benjamin"),
            _talker("different-middle", "Andrew Colin"),
        ],
    )

    exact = await find_talker_from_name("Smith, A.B.", repository)
    shorter = await find_talker_from_name("Smith, A.", repository)

    assert exact is not None
    assert exact.id == "full-match"
    assert shorter is not None
    assert shorter.id == "single-name"


@pytest.mark.asyncio
async def test_find_talker_returns_none_for_ambiguous_or_unparseable_names() -> None:
    """Avoid choosing arbitrarily when matching initials identify multiple talkers."""
    repository = _TalkerRepository(
        [_talker("alex", "Alex"), _talker("andrew", "Andrew")],
    )

    ambiguous = await find_talker_from_name("Smith, A.", repository)
    invalid = await find_talker_from_name("Smith, 123", repository)
    unknown = await find_talker_from_name("Jones, A.", repository)

    assert ambiguous is None
    assert invalid is None
    assert unknown is None


@pytest.mark.asyncio
async def test_resolve_talker_names_builds_matched_and_unknown_lists() -> None:
    """Keep resolved IDs separate from division names that could not be matched."""
    repository = _TalkerRepository(
        [
            _talker("alex", "Alex Benjamin"),
            _talker("jordan", "Jordan"),
        ],
    )

    talker_ids, unknown_names = await resolve_talker_names(
        ["Smith, A.B.", "Jones, J.", "Smith, J."],
        repository,
    )

    assert talker_ids == ["alex", "jordan"]
    assert unknown_names == ["Jones, J."]
