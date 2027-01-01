"""Top-level CLI that routes to discovery and analysis commands."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TextIO

import httpx

from .enrichment.claims.cli import run_claims_cli
from .ingestion.cli import run_cli as run_discovery_cli
from .ingestion.hansard.cli import run_hansard_cli


def run_cli(
    argv: Sequence[str],
    *,
    stdout: TextIO,
    fetch: Callable[[str, str], str] | None = None,
) -> int:
    """Route CLI requests to discovery and analysis command flows."""
    args = list(argv)
    resolved_fetch = fetch or _fetch_text
    if not args:
        return run_discovery_cli(args, stdout=stdout, fetch=resolved_fetch)

    command = args[0]
    if command == "chunk-map":
        from .chunk_map.cli import run_chunk_map_cli

        return run_chunk_map_cli(args[1:], stdout=stdout)
    if command == "hansard":
        return run_hansard_cli(args[1:], stdout=stdout, fetch=resolved_fetch)
    if command == "claims":
        return run_claims_cli(args[1:], stdout=stdout)
    if command == "stance":
        from .completion.claim_stance.cli import run_stance_cli

        return run_stance_cli(args[1:], stdout=stdout)
    if command == "acquire":
        return run_discovery_cli(args, stdout=stdout, fetch=resolved_fetch)

    return run_discovery_cli(args, stdout=stdout, fetch=resolved_fetch)


def _fetch_text(url: str, user_agent: str) -> str:
    """Fetch one discovery page using the source strategy's user agent."""
    response = httpx.get(
        url,
        headers={"User-Agent": user_agent},
        timeout=30,
        follow_redirects=True,
    )
    response.raise_for_status()
    return response.text
