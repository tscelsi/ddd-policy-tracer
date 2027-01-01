"""Extract claim drafts with Claude, through the operator's Claude Code sign-in."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from time import perf_counter
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from ddd_policy_tracer.footprint.provider_usage import record_claude_code_call

from .extractor import (
    CLAIMS_SCHEMA,
    SYSTEM_PROMPT,
    AbstractClaimExtractor,
    extractor_version,
    render_section,
)
from .models import ClaimDraft, SpeechSection

ClaudeEffort = Literal["low", "medium", "high"]
CommandRunner = Callable[[Sequence[str], str], str]

DEFAULT_CLAUDE_MODEL = "claude-opus-5-6"
REQUEST_TIMEOUT_SECONDS = 900.0
# Claude Code prefers these over the sign-in, which would bill the API instead of the plan.
API_CREDENTIALS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")


class _ClaimsResponse(BaseModel):
    """The model's whole answer for one section."""

    model_config = ConfigDict(extra="forbid")

    claims: list[ClaimDraft]


class ClaudeClaimExtractor(AbstractClaimExtractor):
    """Adapt non-interactive Claude Code to the claim extraction port."""

    def __init__(
        self,
        *,
        model: str,
        reasoning_effort: ClaudeEffort | None = None,
        run_command: CommandRunner | None = None,
    ) -> None:
        """Use an injected command runner, or run the installed `claude` command."""
        if not model.strip():
            raise ValueError("model must not be empty")
        self._model = model
        self._reasoning_effort = reasoning_effort
        self._run_command = run_command if run_command is not None else run_claude_code

    @property
    def version(self) -> str:
        """Identify the model and instructions."""
        return extractor_version(self._model, self._reasoning_effort)

    def extract(self, section: SpeechSection) -> list[ClaimDraft]:
        """Ask Claude for the claims in one section."""
        started = perf_counter()
        output = self._run_command(self._command(), render_section(section))
        try:
            response = json.loads(output)
        except json.JSONDecodeError as exc:
            raise ValueError("Claude Code did not return a JSON result") from exc
        if not isinstance(response, dict):
            raise ValueError("Claude Code did not return a JSON result")
        record_claude_code_call(
            stage="claim_extraction",
            model=self._model,
            response=response,
            duration_ms=(perf_counter() - started) * 1000,
        )
        return _read_claims(response)

    def _command(self) -> list[str]:
        """Build a one-shot call with no tools and none of the operator's own settings."""
        effort = [] if self._reasoning_effort is None else ["--effort", self._reasoning_effort]
        return [
            "claude",
            "--print",
            "--model",
            self._model,
            *effort,
            "--system-prompt",
            SYSTEM_PROMPT,
            "--json-schema",
            json.dumps(CLAIMS_SCHEMA),
            "--output-format",
            "json",
            "--tools",
            "",
            "--setting-sources",
            "",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--no-session-persistence",
        ]


def run_claude_code(command: Sequence[str], prompt: str) -> str:
    """Run Claude Code away from the project, so it reads no local instructions.

    A failed call still prints a JSON result that says why, so the exit code matters only
    when nothing was printed.
    """
    environment = {
        name: value for name, value in os.environ.items() if name not in API_CREDENTIALS
    }
    with tempfile.TemporaryDirectory() as folder:
        completed = subprocess.run(  # noqa: S603 - fixed command; the speech goes to stdin
            list(command),
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=folder,
            env=environment,
            timeout=REQUEST_TIMEOUT_SECONDS,
            check=False,
        )
    if not completed.stdout.strip():
        raise ValueError(
            f"Claude Code exited with {completed.returncode}: {completed.stderr.strip()[-500:]}",
        )
    return completed.stdout


def _read_claims(response: dict[str, Any]) -> list[ClaimDraft]:
    """Take the claims from a finished result, or say why there are none."""
    if response.get("is_error"):
        reason = response.get("result") or response.get("subtype")
        raise ValueError(f"Claude Code failed: {reason}")
    if response.get("structured_output") is None:
        raise ValueError(f"Claude returned no claims: {response.get('subtype')}")
    try:
        return _ClaimsResponse.model_validate(response["structured_output"]).claims
    except ValidationError as exc:
        raise ValueError("Claude claims response does not match the schema") from exc
