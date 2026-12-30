"""Verify the Claude claim extractor's command and response handling."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from datetime import date
from typing import Any

import pytest

from ddd_policy_tracer.enrichment.claims.claude_extractor import (
    ClaudeClaimExtractor,
    ClaudeEffort,
    run_claude_code,
)
from ddd_policy_tracer.enrichment.claims.models import ClaimKind, SectionLine, SpeechSection
from ddd_policy_tracer.footprint.ledger import collect_model_calls

SECTION = SpeechSection(
    speaker="Hogan, Kevin John MP",
    party="NATS",
    date=date(2025, 11, 3),
    debate="BILLS > Repeal Net Zero Bill 2025",
    lines=(SectionLine(number=1, text="We oppose net zero."),),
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
SUCCESS = {
    "is_error": False,
    "subtype": "success",
    "structured_output": {"claims": [CLAIM]},
    "usage": {
        "input_tokens": 5,
        "cache_creation_input_tokens": 1000,
        "cache_read_input_tokens": 200,
        "output_tokens": 70,
    },
}


def _extractor(
    output: str,
    *,
    calls: list[tuple[list[str], str]] | None = None,
    reasoning_effort: ClaudeEffort | None = None,
) -> ClaudeClaimExtractor:
    """Build an extractor whose command prints one canned result."""

    def run(command: Sequence[str], prompt: str) -> str:
        """Record the call and answer it."""
        if calls is not None:
            calls.append((list(command), prompt))
        return output

    return ClaudeClaimExtractor(
        model="claude-test",
        reasoning_effort=reasoning_effort,
        run_command=run,
    )


def test_section_is_sent_without_tools_and_claims_are_read() -> None:
    """Send the numbered speech as input, give Claude no tools, and read its claims."""
    calls: list[tuple[list[str], str]] = []

    [draft] = _extractor(
        json.dumps(SUCCESS),
        calls=calls,
        reasoning_effort="medium",
    ).extract(SECTION)

    assert draft.kind is ClaimKind.POSITION
    [(command, prompt)] = calls
    assert "[1] We oppose net zero." in prompt
    assert command[command.index("--tools") + 1] == ""
    assert command[command.index("--effort") + 1] == "medium"
    assert "claims" in json.loads(command[command.index("--json-schema") + 1])["properties"]


def test_cached_input_counts_as_input() -> None:
    """Count every token Claude read, because Claude Code caches most of the prompt."""
    with collect_model_calls() as calls:
        _extractor(json.dumps(SUCCESS)).extract(SECTION)

    [call] = calls
    assert (call.provider, call.input_tokens, call.output_tokens) == ("claude-code", 1205, 70)


@pytest.mark.parametrize(
    ("response", "message"),
    [
        ({"is_error": True, "subtype": "success", "result": "Not signed in"}, "Not signed in"),
        ({"is_error": False, "subtype": "success", "result": "I cannot"}, "no claims"),
        ({**SUCCESS, "structured_output": {"claims": [{**CLAIM, "kind": "opinion"}]}}, "schema"),
        ("not an object", "JSON"),
    ],
)
def test_unusable_results_are_errors(response: Any, message: str) -> None:  # noqa: ANN401
    """Fail with the reason rather than save an empty speech."""
    with pytest.raises(ValueError, match=message):
        _extractor(json.dumps(response)).extract(SECTION)


def test_command_uses_the_sign_in_rather_than_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep API keys from the command, so a run cannot bill the API by accident."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    show = "import os, sys; print(sys.stdin.read(), 'ANTHROPIC_API_KEY' in os.environ)"

    assert run_claude_code([sys.executable, "-c", show], "hello").strip() == "hello False"


def test_command_that_prints_nothing_reports_its_error() -> None:
    """Pass on what the command said when it could not start properly."""
    fail = "import sys; sys.exit('unknown option')"

    with pytest.raises(ValueError, match="unknown option"):
        run_claude_code([sys.executable, "-c", fail], "")
