"""Extract claim drafts with an OpenAI-compatible chat model."""

from __future__ import annotations

from time import perf_counter

from openai import OpenAI
from pydantic import BaseModel, ConfigDict, ValidationError

from ddd_policy_tracer.footprint.provider_usage import record_openai_call

from .extractor import (
    CLAIMS_SCHEMA,
    SYSTEM_PROMPT,
    AbstractClaimExtractor,
    extractor_version,
    render_section,
)
from .models import ClaimDraft, SpeechSection

REQUEST_TIMEOUT_SECONDS = 300.0


class _ClaimsResponse(BaseModel):
    """The model's whole answer for one section."""

    model_config = ConfigDict(extra="forbid")

    claims: list[ClaimDraft]


class OpenAIClaimExtractor(AbstractClaimExtractor):
    """Adapt OpenAI chat completions to the claim extraction port."""

    def __init__(self, *, model: str, client: OpenAI | None = None) -> None:
        """Use an injected client, or create one from the environment."""
        if not model.strip():
            raise ValueError("model must not be empty")
        self._model = model
        self._client = client if client is not None else OpenAI(timeout=REQUEST_TIMEOUT_SECONDS)

    @property
    def version(self) -> str:
        """Identify the model and instructions."""
        return extractor_version(self._model)

    def extract(self, section: SpeechSection) -> list[ClaimDraft]:
        """Ask the model for the claims in one section."""
        started = perf_counter()
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": render_section(section)},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "speech_claims",
                    "strict": True,
                    "schema": CLAIMS_SCHEMA,
                },
            },
        )
        record_openai_call(
            stage="claim_extraction",
            model=self._model,
            response=response,
            duration_ms=(perf_counter() - started) * 1000,
        )
        if not response.choices:
            raise ValueError("OpenAI returned no claims response")
        choice = response.choices[0]
        if choice.message.refusal:
            raise ValueError(f"OpenAI refused to extract claims: {choice.message.refusal}")
        if choice.finish_reason == "length":
            raise ValueError("OpenAI cut the claims response off before it finished")
        if choice.message.content is None:
            raise ValueError("OpenAI returned an empty claims response")
        try:
            return _ClaimsResponse.model_validate_json(choice.message.content).claims
        except ValidationError as exc:
            raise ValueError("OpenAI claims response does not match the schema") from exc
