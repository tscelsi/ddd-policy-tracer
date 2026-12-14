"""Base resolver for filtering and ranking evidence."""

import typing

from pydantic import BaseModel, ConfigDict


class ResolutionResult(BaseModel):
    """Represent the result of a resolver's filtering and ranking of evidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ids: tuple[str, ...] = ()
    canonical_names: tuple[str, ...] = ()
    clarification_question: str | None = None


class AbstractBaseResolver(typing.Protocol):
    """Abstract base class for resolvers that filter and rank evidence."""

    async def resolve(
        self,
        to_resolve: typing.Sequence[str],
    ) -> ResolutionResult:
        """Resolve the evidence based on the provided filters."""
        ...
