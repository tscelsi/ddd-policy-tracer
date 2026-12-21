"""Generate structured, evidence-linked answer drafts with OpenAI."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from openai import OpenAI

from ddd_policy_tracer.completion.synthesis.generators.base_generator import (
    ANSWER_SCHEMA,
    SYSTEM_PROMPT,
    AbstractAnswerGenerator,
    parse_answer_response,
)
from ddd_policy_tracer.completion.synthesis.models import (
    AnswerDraft,
    EvidenceChunk,
    LaneEvidenceChunk,
)
from ddd_policy_tracer.footprint.provider_usage import record_openai_call


@dataclass(frozen=True)
class OpenAIAnswerGeneratorConfig:
    """Configure the OpenAI model used to draft grounded answer claims."""

    model: str = "gpt-6-luna"
    request_timeout_seconds: float = 120.0
    temperature: float = 1.0

    def __post_init__(self) -> None:
        """Reject settings that cannot produce a deterministic usable request."""
        if not self.model.strip():
            raise ValueError("model must not be empty")
        if self.request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be greater than zero")
        if self.temperature < 0:
            raise ValueError("temperature must not be negative")


class OpenAIAnswerGenerator(AbstractAnswerGenerator):
    """Adapt OpenAI chat completions to the structured answer-generation port."""

    def __init__(
        self,
        config: OpenAIAnswerGeneratorConfig | None = None,
        *,
        client: OpenAI | None = None,
    ) -> None:
        """Use an injected OpenAI client or create one from its environment configuration."""
        self.config = config or OpenAIAnswerGeneratorConfig()
        self._client = (
            client if client is not None else OpenAI(timeout=self.config.request_timeout_seconds)
        )

    def generate(
        self,
        question: str,
        evidence: Sequence[EvidenceChunk],
    ) -> AnswerDraft:
        """Ask OpenAI for claims linked to the supplied indexed passages."""
        if not question.strip():
            raise ValueError("question must not be empty")
        if not evidence:
            raise ValueError("evidence must not be empty")

        request: dict[str, Any] = {
            "question": question,
            "evidence": [
                _evidence_context(chunk)
                for chunk in evidence
            ],
        }
        started = perf_counter()
        response = self._client.chat.completions.create(
            model=self.config.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(request, ensure_ascii=False),
                },
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "parliamentary_answer",
                    "strict": True,
                    "schema": ANSWER_SCHEMA,
                },
            },
            temperature=self.config.temperature,
        )
        record_openai_call(
            stage="answer_synthesis",
            model=self.config.model,
            response=response,
            duration_ms=(perf_counter() - started) * 1000,
        )
        if not response.choices:
            raise ValueError("OpenAI returned no answer choices")
        message = response.choices[0].message
        if message.refusal:
            raise ValueError(f"OpenAI refused to generate an answer: {message.refusal}")
        if message.content is None:
            raise ValueError("OpenAI returned an empty answer response")
        return parse_answer_response(message.content, provider="OpenAI")


def _evidence_context(chunk: EvidenceChunk) -> dict[str, Any]:
    """Serialize original provenance and add lane identity only for grouped evidence."""
    context: dict[str, Any] = {
        "chunk_id": chunk.chunk_id,
        "source_id": chunk.source_id,
        "source_document_id": chunk.source_document_id,
        "source_date": chunk.published_at,
        "metadata": chunk.metadata,
        "passage": chunk.chunk_text,
    }
    if isinstance(chunk, LaneEvidenceChunk):
        context["evidence_lanes"] = [
            {
                "name": lane.name,
                "date_from": lane.date_from.isoformat() if lane.date_from is not None else None,
                "date_to": lane.date_to.isoformat() if lane.date_to is not None else None,
            }
            for lane in chunk.lane_contexts
        ]
    return context
