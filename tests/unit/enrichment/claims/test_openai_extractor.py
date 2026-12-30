"""Verify the OpenAI claim extractor's request and response handling."""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import httpx
import pytest
from openai import OpenAI

from ddd_policy_tracer.enrichment.claims.models import ClaimKind, SectionLine, SpeechSection
from ddd_policy_tracer.enrichment.claims.openai_extractor import (
    OpenAIClaimExtractor,
    ReasoningEffort,
    ServiceTier,
)

SECTION = SpeechSection(
    speaker="Hogan, Kevin John MP",
    party="NATS",
    date=date(2025, 11, 3),
    debate="BILLS > Repeal Net Zero Bill 2025",
    lines=(
        SectionLine(number=1, text="We oppose net zero."),
        SectionLine(number=None, text="You supported it!", interjection=True),
    ),
)
CLAIM = {
    "first_sentence": 1,
    "last_sentence": 1,
    "restated": "The Nationals oppose net zero.",
    "kind": "position",
    "voice": "own",
    "reported_holder": None,
    "subjects": ["net zero"],
}


def _extractor(
    content: str | None,
    *,
    finish_reason: str = "stop",
    requests: list[dict[str, Any]] | None = None,
    model: str = "test-model",
    reasoning_effort: ReasoningEffort | None = None,
    service_tier: ServiceTier | None = None,
) -> OpenAIClaimExtractor:
    """Build an extractor backed by one canned HTTP response."""

    def respond(request: httpx.Request) -> httpx.Response:
        """Record the request and answer it."""
        if requests is not None:
            requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": finish_reason,
                        "message": {"role": "assistant", "content": content},
                    },
                ],
            },
        )

    client = OpenAI(
        api_key="test-key",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )
    return OpenAIClaimExtractor(
        model=model,
        reasoning_effort=reasoning_effort,
        service_tier=service_tier,
        client=client,
    )


def test_section_is_sent_with_numbers_and_a_strict_schema() -> None:
    """Send numbered sentences, mark interjections, and demand structured output."""
    requests: list[dict[str, Any]] = []

    [draft] = _extractor(json.dumps({"claims": [CLAIM]}), requests=requests).extract(SECTION)

    assert draft.kind is ClaimKind.POSITION
    assert draft.restated == "The Nationals oppose net zero."
    [request] = requests
    assert request["response_format"]["json_schema"]["strict"] is True
    user_message = request["messages"][1]["content"]
    assert "[1] We oppose net zero." in user_message
    assert "[interjection] You supported it!" in user_message
    assert "Hogan, Kevin John MP" in user_message


@pytest.mark.parametrize(
    ("content", "finish_reason"),
    [
        ('{"claims": [', "length"),
        (None, "stop"),
        ("not json", "stop"),
        (json.dumps({"claims": [{**CLAIM, "kind": "opinion"}]}), "stop"),
    ],
)
def test_unusable_responses_are_errors(content: str | None, finish_reason: str) -> None:
    """Fail rather than save claims from a cut-off, empty or malformed response."""
    with pytest.raises(ValueError, match="OpenAI"):
        _extractor(content, finish_reason=finish_reason).extract(SECTION)


def test_version_names_the_model_and_is_stable() -> None:
    """Identify the model and prompt so a change to either starts a new version."""
    first = _extractor("{}", model="model-a").version

    assert first.startswith("model-a:")
    assert first == _extractor("{}", model="model-a").version
    assert first != _extractor("{}", model="model-b").version


def test_effort_and_tier_are_sent_only_when_chosen() -> None:
    """Let the provider's defaults apply, and other providers work, unless asked otherwise."""
    requests: list[dict[str, Any]] = []
    empty = json.dumps({"claims": []})

    _extractor(empty, requests=requests).extract(SECTION)
    _extractor(
        empty,
        requests=requests,
        reasoning_effort="none",
        service_tier="flex",
    ).extract(SECTION)

    assert not {"reasoning_effort", "service_tier"} & requests[0].keys()
    assert (requests[1]["reasoning_effort"], requests[1]["service_tier"]) == ("none", "flex")


def test_effort_changes_the_version_but_price_tier_does_not() -> None:
    """Start a new version only for settings that can change the claims."""
    default = _extractor("{}").version

    assert _extractor("{}", reasoning_effort="none").version != default
    assert _extractor("{}", service_tier="flex").version == default
