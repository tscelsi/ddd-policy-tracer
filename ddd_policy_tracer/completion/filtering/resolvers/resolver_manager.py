"""Resolver manager for handling multiple resolvers in parallel.

TODO: add clarification request handling for multiple resolvers in parallel. i.e.
bundle clarification requests together.
"""

import asyncio
from collections.abc import Mapping, Sequence

from ddd_policy_tracer.completion.filtering.resolvers.base_resolver import (
    AbstractBaseResolver,
    ResolutionResult,
)

ResolverName = str


class UnsupportedResolverError(ValueError):
    """Raise when a user-specified resolver cannot be applied to the Hansard corpus."""

    pass


class ResolverManager:
    """Manage a set of resolvers for different metadata types."""

    def __init__(
        self,
        resolvers: Sequence[AbstractBaseResolver] | Mapping[ResolverName, AbstractBaseResolver],
    ) -> None:
        """Register resolvers by class name, or under the names given in a mapping."""
        if isinstance(resolvers, Mapping):
            self._resolvers: dict[str, AbstractBaseResolver] = dict(resolvers)
        else:
            self._resolvers = {resolver.__class__.__name__: resolver for resolver in resolvers}

    def add_resolver(self, resolver: AbstractBaseResolver) -> None:
        """Add a resolver to the manager."""
        self._resolvers[resolver.__class__.__name__] = resolver

    def get_resolver(self, name: str) -> AbstractBaseResolver | None:
        """Retrieve a resolver by name."""
        return self._resolvers.get(name)

    def remove_resolver(self, name: str) -> None:
        """Remove a resolver by name."""
        if name in self._resolvers:
            del self._resolvers[name]

    async def resolve_all(
        self,
        *args: tuple[ResolverName, Sequence[str]],
    ) -> dict[ResolverName, ResolutionResult]:
        """Resolve all resolvers given and return mapping of resolver names to their results.

        Uses parallel processing asynchronously to resolve all resolvers 'concurrently'.

        Args:
            *args: A variable number of tuples, each containing a resolver name and a sequence of
                names to resolve.
        """
        results: dict[ResolverName, ResolutionResult] = {}
        jobs: list[asyncio.Task[ResolutionResult]] = []
        for resolver_name, names in args:
            resolver = self._resolvers.get(resolver_name)
            if resolver is None:
                raise UnsupportedResolverError(f"Resolver '{resolver_name}' not found.")
            jobs.append(asyncio.create_task(resolver.resolve(names), name=resolver_name))
        results_list = await asyncio.gather(*jobs)
        for i, (resolver_name, _) in enumerate(args):
            results[resolver_name] = results_list[i]
        return results

    async def resolve_one(
        self,
        resolver_name: ResolverName,
        names: Sequence[str],
    ) -> ResolutionResult:
        """Resolve a single resolver for the given names and return the result.

        Args:
            resolver_name: The name of the resolver to use.
            names: A sequence of names to resolve.
        """
        resolver = self._resolvers.get(resolver_name)
        if resolver is None:
            raise UnsupportedResolverError(f"Resolver '{resolver_name}' not found.")
        return await resolver.resolve(names)
