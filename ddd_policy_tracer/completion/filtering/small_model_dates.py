"""Extract only a question's date range with a small local model served by Ollama."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from datetime import date
from typing import Any

from httpx import HTTPError
from ollama import ChatResponse, Client, RequestError, ResponseError
from pydantic import BaseModel, ConfigDict, ValidationError

from ddd_policy_tracer.completion.filtering.metadata_filter_extractor import (
    OllamaMetadataChatClient,
)
from ddd_policy_tracer.completion.filtering.metadata_filters import MetadataFilterContext
from ddd_policy_tracer.completion.filtering.rule_based_dates import RECENT_PERIOD_DAYS
from ddd_policy_tracer.completion.page_context import PageContextPrompt

_SYSTEM_PROMPT = f"""You find the period of parliamentary speeches a question asks to search.
Return JSON with "date_from" and "date_to" as inclusive YYYY-MM-DD dates, or null.

Rules, relative to the supplied current_date:
- "recently", "lately", "recent speeches": the {RECENT_PERIOD_DAYS} days ending current_date.
- "last month", "last year", "last week", "the previous year": the previous complete
  calendar period (weeks run Monday to Sunday).
- "past N days/weeks/months/years", "in the last N ...", "over the past year": a rolling
  period ending current_date.
- "this year", "so far this year": 1 January of the current year to current_date.
- A month or season without a year: the latest one that has already started.
- Seasons are Australian: summer is December to February, winter June to August.
- "2025-26" or "FY2025-26" alone is the financial year, 1 July 2025 to 30 June 2026.
- "since X" or "after X": date_from only. "before X" or "until X": date_to only.
- Ignore periods that describe the topic rather than when the speeches were given:
  named events ("the 2019-20 bushfires", "the 1975 dismissal", "the 2024-25 Budget"),
  targets ("net zero by 2050"), negated periods ("not in 2024"), hypotheticals, quotes,
  ordering words ("latest", "most recent"), and years inside bill titles.
- If the question compares or contrasts separate periods, return null for both.
- If follow-up context is supplied, return the full corrected range.
Return only the JSON object."""

logger = logging.getLogger(__name__)

# {"date_from": "2026-01-01", "date_to": "2026-12-31"} is about 30 tokens.
MAX_ANSWER_TOKENS = 64
# The system prompt and a question fit in well under 1,000 tokens; Ollama's default
# window is larger and costs memory and time to allocate.
DEFAULT_CONTEXT_TOKENS = 2048

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "date_from": {"type": ["string", "null"]},
        "date_to": {"type": ["string", "null"]},
    },
    "required": ["date_from", "date_to"],
    "additionalProperties": False,
}


class _DateRange(BaseModel):
    """The date bounds a small model returns."""

    model_config = ConfigDict(extra="forbid")

    date_from: date | None = None
    date_to: date | None = None


class OllamaDateStrategy:
    """Ask a small Ollama model for date_from and date_to only.

    Defers (returns None) when the model's answer is malformed or contradictory, so
    a fallback extractor can answer instead.
    """

    name = "ollama_dates"
    fields = frozenset({"date_from", "date_to"})

    def __init__(
        self,
        model: str,
        *,
        host: str | None = None,
        client: OllamaMetadataChatClient | None = None,
        context_tokens: int = DEFAULT_CONTEXT_TOKENS,
        defer_on_error: bool = False,
    ) -> None:
        """Accept the model name and an injected Ollama client or the local default.

        The answer is a short JSON object, so generation stops after
        MAX_ANSWER_TOKENS, and the context window only needs to hold the prompt.
        With defer_on_error, an unreachable server or a missing model defers to the
        fallback (with a warning) instead of failing the whole extraction.
        """
        if not model.strip():
            raise ValueError("model must not be empty")
        self._model = model
        self._defer_on_error = defer_on_error
        self._options = {
            "temperature": 0.0,
            "num_predict": MAX_ANSWER_TOKENS,
            "num_ctx": context_tokens,
        }
        self._client = client or Client(host=host)

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> Mapping[str, Any] | None:
        """Return the model's date range, or None when its answer cannot be used."""
        request: dict[str, Any] = {
            "current_date": reference_date.isoformat(),
            "question": question,
        }
        if context is not None:
            applied = context.applied_filters
            request["followup"] = {
                "applied_date_from": (
                    applied.date_from.isoformat() if applied and applied.date_from else None
                ),
                "applied_date_to": (
                    applied.date_to.isoformat() if applied and applied.date_to else None
                ),
                "correction": context.correction,
                "clarification_answers": [
                    exchange.answer for exchange in context.clarification_history
                ],
            }
        try:
            response = self._client.chat(
                model=self._model,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(request)},
                ],
                format=_SCHEMA,
                options=self._options,
                stream=False,
            )
        except (ResponseError, RequestError, HTTPError, ConnectionError) as exc:
            if not self._defer_on_error:
                raise
            logger.warning("Dates model %s failed, deferring: %s", self._model, exc)
            return None
        if not isinstance(response, ChatResponse) or response.message.content is None:
            return None
        try:
            parsed = _DateRange.model_validate_json(response.message.content)
        except ValidationError:
            return None
        if (
            parsed.date_from is not None
            and parsed.date_to is not None
            and parsed.date_from > parsed.date_to
        ):
            return None
        return {"date_from": parsed.date_from, "date_to": parsed.date_to}
