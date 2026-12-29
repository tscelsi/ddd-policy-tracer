"""Tests for the dates-only small-model strategy."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from datetime import date
from typing import Any

import pytest
from ollama import ChatResponse, Message, ResponseError

from ddd_policy_tracer.completion.filtering.small_model_dates import OllamaDateStrategy

REFERENCE = date(2026, 11, 26)


class _Client:
    def __init__(self, content: str) -> None:
        self.content = content
        self.messages: Sequence[Mapping[str, Any]] = ()
        self.options: Mapping[str, float] = {}

    def chat(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        format: dict[str, Any],
        options: Mapping[str, float],
        stream: bool,
    ) -> ChatResponse | Iterator[ChatResponse]:
        self.messages = messages
        self.options = options
        return ChatResponse(message=Message(role="assistant", content=self.content))


def test_returns_the_model_range_and_sends_the_reference_date() -> None:
    """Pass the current date so relative phrases can be resolved."""
    client = _Client('{"date_from": "2026-08-28", "date_to": "2026-11-26"}')
    strategy = OllamaDateStrategy("qwen2.5:3b", client=client)

    result = strategy.extract("What was said recently?", reference_date=REFERENCE)

    assert result == {"date_from": date(2026, 8, 28), "date_to": date(2026, 11, 26)}
    assert "2026-11-26" in client.messages[-1]["content"]


def test_caps_the_answer_length_and_context_window() -> None:
    """Stop generating after a short JSON answer and keep the context window small."""
    client = _Client('{"date_from": null, "date_to": null}')
    OllamaDateStrategy("qwen2.5:1.5b", client=client).extract("q", reference_date=REFERENCE)

    assert client.options["num_predict"] <= 64
    assert client.options["num_ctx"] == 2048
    assert client.options["temperature"] == 0.0


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        '{"date_from": "2026-13-01", "date_to": null}',
        '{"date_from": "2026-05-01", "date_to": "2026-01-01"}',
    ],
)
def test_unusable_answers_defer(content: str) -> None:
    """Defer to the fallback on malformed or contradictory output."""
    strategy = OllamaDateStrategy("qwen2.5:3b", client=_Client(content))

    assert strategy.extract("q", reference_date=REFERENCE) is None


class _Unreachable(_Client):
    def chat(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        format: dict[str, Any],
        options: Mapping[str, float],
        stream: bool,
    ) -> ChatResponse | Iterator[ChatResponse]:
        raise ResponseError("model 'qwen2.5:3b' not found", 404)


def test_server_errors_raise_unless_told_to_defer() -> None:
    """In the eval a missing model is an error; in the app it defers to the fallback."""
    with pytest.raises(ResponseError):
        OllamaDateStrategy("qwen2.5:3b", client=_Unreachable("")).extract(
            "q",
            reference_date=REFERENCE,
        )

    deferring = OllamaDateStrategy("qwen2.5:3b", client=_Unreachable(""), defer_on_error=True)
    assert deferring.extract("q", reference_date=REFERENCE) is None
