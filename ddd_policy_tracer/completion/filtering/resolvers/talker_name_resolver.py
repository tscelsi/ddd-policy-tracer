"""Module for resolving speaker names against the Hansard talker catalog."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence

from ddd_policy_tracer.completion.filtering.resolvers.base_resolver import (
    AbstractBaseResolver,
    ResolutionResult,
)
from ddd_policy_tracer.ingestion.hansard.models import Talker
from ddd_policy_tracer.ingestion.hansard.talker_repository import (
    AbstractTalkerRepository,
)

_WORD = re.compile(r"[^\W_]+", flags=re.UNICODE)


class TalkerNameResolver(AbstractBaseResolver):
    """Resolve canonical names against a lazily loaded, process-cached catalog."""

    def __init__(self, repository: AbstractTalkerRepository) -> None:
        """Accept the talker repository port."""
        self._repository = repository
        self._talkers: tuple[Talker, ...] | None = None
        self._catalog_lock = asyncio.Lock()

    async def resolve(self, to_resolve: Sequence[str]) -> ResolutionResult:
        """Return unique talker IDs, or a clarification for the first unresolved name."""
        if not to_resolve:
            return ResolutionResult()
        talkers = await self._load_catalog()
        resolved: dict[str, str] = {}
        for speaker_name in to_resolve:
            matches = {
                talker.id: talker.name
                for talker in talkers
                if talker.id is not None and _matches_talker(speaker_name, talker)
            }
            if len(matches) != 1:
                reason = "I couldn't find" if not matches else "I found multiple matches for"
                return ResolutionResult(
                    clarification_question=(
                        f"{reason} the Hansard speaker “{speaker_name}”. "
                        "Could you provide a more specific name?"
                    ),
                )
            resolved.update(matches)
        return ResolutionResult(
            ids=tuple(resolved),
            canonical_names=tuple(resolved.values()),
        )

    async def _load_catalog(self) -> tuple[Talker, ...]:
        """Load the catalog once, preserving a single concurrent repository request."""
        if self._talkers is not None:
            return self._talkers
        async with self._catalog_lock:
            if self._talkers is None:
                self._talkers = tuple(await self._repository.list_talkers())
        return self._talkers


def talker_matches(query: str, talker: Talker) -> bool:
    """Report whether a written name refers to a talker, as the resolver decides it."""
    return _matches_talker(query, talker)


def _matches_talker(query: str, talker: Talker) -> bool:
    """Match exact canonical, first-last, or unique last-name forms."""
    query_tokens = _tokens(query)
    last_name_tokens = _tokens(talker.last_name)
    first_last_tokens = set(_tokens(f"{talker.first_name} {talker.last_name}"))
    canonical_tokens = set(_tokens(talker.name))
    if not query_tokens or not last_name_tokens:
        return False
    if len(query_tokens) == 1:
        return query_tokens[0] == last_name_tokens[-1]
    query_set = set(query_tokens)
    return query_set == canonical_tokens or (
        query_set.issubset(first_last_tokens) and last_name_tokens[-1] in query_set
    )


def _tokens(value: str) -> tuple[str, ...]:
    """Normalize a name into case-folded alphanumeric tokens."""
    return tuple(token.casefold() for token in _WORD.findall(value))
