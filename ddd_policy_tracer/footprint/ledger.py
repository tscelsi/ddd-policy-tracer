"""Collect model-call usage for the run in progress without threading it through every port.

Adapters call `record_model_call` after each provider response. A use case opens
`collect_model_calls()` around the work it wants to account for. The collector lives in a
context variable, so it follows `asyncio.to_thread` and tasks started inside the block, and
concurrent requests never see each other's calls. Nested collectors each receive the call.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from .models import ModelCallUsage

_collectors: ContextVar[tuple[list[ModelCallUsage], ...]] = ContextVar(
    "model_call_collectors",
    default=(),
)


def record_model_call(usage: ModelCallUsage) -> None:
    """Add one call to every collector open in the current context, if any."""
    for collector in _collectors.get():
        collector.append(usage)


@contextmanager
def collect_model_calls() -> Iterator[list[ModelCallUsage]]:
    """Gather the calls made inside the block, in the order they finished."""
    collected: list[ModelCallUsage] = []
    token = _collectors.set((*_collectors.get(), collected))
    try:
        yield collected
    finally:
        _collectors.reset(token)
