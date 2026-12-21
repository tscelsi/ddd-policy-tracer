"""Read token counts and timings from provider responses and record them for the current run."""

from __future__ import annotations

from .ledger import record_model_call
from .models import ModelCallUsage

_NANOSECONDS_PER_MS = 1_000_000


def record_openai_call(*, stage: str, model: str, response: object, duration_ms: float) -> None:
    """Record an OpenAI chat completion's token usage, tolerating responses without usage."""
    usage = getattr(response, "usage", None)
    record_model_call(
        ModelCallUsage(
            stage=stage,
            provider="openai",
            model=model,
            input_tokens=_count(getattr(usage, "prompt_tokens", None)),
            output_tokens=_count(getattr(usage, "completion_tokens", None)),
            duration_ms=max(duration_ms, 0.0),
        ),
    )


def record_ollama_call(*, stage: str, model: str, response: object, duration_ms: float) -> None:
    """Record an Ollama chat response, preferring Ollama's own timing over our wall clock."""
    total_ns = getattr(response, "total_duration", None)
    record_model_call(
        ModelCallUsage(
            stage=stage,
            provider="ollama",
            model=model,
            input_tokens=_count(getattr(response, "prompt_eval_count", None)),
            output_tokens=_count(getattr(response, "eval_count", None)),
            duration_ms=(
                total_ns / _NANOSECONDS_PER_MS
                if isinstance(total_ns, int) and total_ns > 0
                else max(duration_ms, 0.0)
            ),
        ),
    )


def record_local_call(
    *,
    stage: str,
    model: str,
    duration_ms: float,
    input_tokens: int = 0,
) -> None:
    """Record an in-process model call, such as the query embedder, by its elapsed time."""
    record_model_call(
        ModelCallUsage(
            stage=stage,
            provider="local",
            model=model,
            input_tokens=max(input_tokens, 0),
            duration_ms=max(duration_ms, 0.0),
        ),
    )


def _count(value: object) -> int:
    """Return a provider token count, or zero when it is missing."""
    return value if isinstance(value, int) and value > 0 else 0
