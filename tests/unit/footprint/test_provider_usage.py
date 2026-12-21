"""Verify provider adapters record the tokens and timings their responses report."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import date
from types import SimpleNamespace
from typing import Any, cast

from ollama import ChatResponse, Message
from openai import OpenAI

from ddd_policy_tracer.completion.filtering.metadata_filter_extractor import (
    MetadataFilterExtractorConfig,
    OllamaMetadataFilterExtractor,
    OpenAIMetadataFilterExtractor,
)
from ddd_policy_tracer.footprint import collect_model_calls

_EXTRACTION = json.dumps(
    {
        "date_from": None,
        "date_to": None,
        "speaker_names": [],
        "bill_names": [],
        "source_document_references": [],
        "seed_document_references": [],
        "unsupported_filters": [],
        "clarification_question": None,
        "evidence_lanes": [],
        "passage_role": None,
    },
)


class FakeOllamaClient:
    """Return one extraction with Ollama's token counts and nanosecond timing."""

    def chat(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        format: dict[str, Any],
        options: Mapping[str, float],
        stream: bool,
    ) -> ChatResponse:
        """Return a structured response that reports its own work."""
        return ChatResponse(
            message=Message(role="assistant", content=_EXTRACTION),
            prompt_eval_count=900,
            eval_count=80,
            total_duration=2_500_000_000,
        )


class FakeCompletions:
    """Return one OpenAI-shaped chat completion with usage."""

    def create(self, **_: object) -> object:
        """Return the extraction and its token usage."""
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=_EXTRACTION, refusal=None))],
            usage=SimpleNamespace(prompt_tokens=1400, completion_tokens=110),
        )


def test_ollama_extractor_records_reported_tokens_and_duration() -> None:
    """Prefer Ollama's own timing, which excludes queueing in our process."""
    extractor = OllamaMetadataFilterExtractor(
        MetadataFilterExtractorConfig(model="llama3.1:8b"),
        client=FakeOllamaClient(),
    )

    with collect_model_calls() as calls:
        extractor.extract("What did Alice say?", reference_date=date(2026, 1, 1))

    assert len(calls) == 1
    call = calls[0]
    assert (call.stage, call.provider, call.model) == ("metadata_filter", "ollama", "llama3.1:8b")
    assert (call.input_tokens, call.output_tokens) == (900, 80)
    assert call.duration_ms == 2500


def test_openai_extractor_records_prompt_and_completion_tokens() -> None:
    """Use the usage block every OpenAI response carries."""
    client = cast(OpenAI, SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions())))
    extractor = OpenAIMetadataFilterExtractor(
        MetadataFilterExtractorConfig(model="gpt-6-luna"),
        client=client,
    )

    with collect_model_calls() as calls:
        extractor.extract("What did Alice say?", reference_date=date(2026, 1, 1))

    assert [(c.provider, c.input_tokens, c.output_tokens) for c in calls] == [
        ("openai", 1400, 110),
    ]
