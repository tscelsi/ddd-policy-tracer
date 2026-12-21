"""Provider adapters for structured metadata-filter extraction."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from time import perf_counter
from typing import Any, Protocol

from ollama import ChatResponse, Client
from openai import OpenAI
from pydantic import ValidationError

from ddd_policy_tracer.completion.filtering.metadata_filters import (
    METADATA_FILTER_SCHEMA,
    MetadataFilterContext,
    MetadataFilterExtraction,
    MetadataFilterExtractionError,
)
from ddd_policy_tracer.completion.page_context import PageContextPrompt
from ddd_policy_tracer.footprint.provider_usage import record_ollama_call, record_openai_call

_SYSTEM_PROMPT = """Extract only metadata constraints the user requests for narrowing
parliamentary speech retrieval. Never rewrite the question.

Supported constraints:
- `date_from` and `date_to`: inclusive Australian/Canberra calendar dates. Use
  the supplied current date when a year is omitted. "Last month" and "last
  year" mean the previous complete calendar period; "past N days/months/years"
  means a rolling period ending today.
- `speaker_names`: people whose speeches the user explicitly asks to search.
- `bill_names`: bills the user explicitly asks to search.
- `source_document_references`: speeches the user explicitly scopes the searched
  evidence to, such as a speech introduced with "in" or "from".
- `seed_document_references`: speeches the user asks to use as starting context
  for discovery, such as with "similar to" or "other speeches like".

Keep exact source-document scope separate from seed context. A seed reference
must never be repeated as an exact source-document constraint unless the
question independently scopes candidates to that same speech. If the role of a
reference is ambiguous and changes which evidence would be searched, ask for
clarification rather than choosing a role. Return document references as the
specific names or identifiers present in the question; do not invent IDs.

For comparison or chronology questions, populate `evidence_lanes` with one
entry for each requested subject or time period. Give each lane a concise,
distinct name and its own speaker names and/or inclusive date bounds. Do not
combine different subjects or periods in one lane. Return an empty array when
the question does not ask for a comparison or chronology. Put speaker names
and date bounds in the top-level fields only when they constrain every lane;
do not repeat lane-specific constraints at the top level.

Put explicit constraints on other metadata (such as party, house, chamber
or debate category) in `unsupported_filters`; do not silently omit them. Do not
treat a topic merely mentioned in the question as a metadata constraint. Return
an empty object of constraints for ordinary content questions. Use null for
missing dates and clarification_question unless the request itself is unclear.

When follow-up context is supplied, return the complete final constraint set.
Treat the current applied filters as the baseline: preserve dimensions the user
does not change, replace a dimension when the user corrects it, and honor
explicit additions or removals. Use clarification answers to resolve the
original intent; do not mistake the assistant's clarification wording for a
user-requested constraint.

When `page_context` is supplied, the question was asked from that speech,
member, or bill page. References such as "this speech", "this member", "they",
"this bill", or "here" refer to it. Set `page_context_role`:
- `scope` when the question limits evidence to the page ("what did they say in
  this speech", "what has this member said", "arguments on this bill").
- `seed` when the page is a starting point for finding related evidence
  elsewhere ("speeches like this", "who argues like this member", "what else
  resembles this").
- `unused` when the question is about something else.
Never also return the page's speech, member, or bill in `speaker_names`,
`bill_names`, or document references. Ask for clarification only when the role
is genuinely ambiguous and would change which evidence is searched. When
`page_context.stated_role` is set, the user already chose the role: return it
as `page_context_role` and never ask about it. Use null when no page context is
supplied.

When `page_context.selected_passage` is supplied, set `passage_role` to
`subject` when the question is about that passage itself ("is this accurate?",
"what does this mean?") or `seed` when it asks for similar arguments elsewhere
("who else argued this?"). Use null when no passage is supplied.
"""


class OllamaMetadataChatClient(Protocol):
    """Expose the non-streaming Ollama chat operation for filter extraction."""

    def chat(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        format: dict[str, Any],
        options: Mapping[str, float],
        stream: bool,
    ) -> ChatResponse | Iterator[ChatResponse]:
        """Return one structured extraction or a streaming response."""
        ...


@dataclass(frozen=True)
class MetadataFilterExtractorConfig:
    """Configure provider-neutral metadata extraction generation."""

    model: str
    host: str | None = None
    request_timeout_seconds: float = 120.0
    temperature: float = 0.0

    def __post_init__(self) -> None:
        """Reject extraction settings that cannot complete a deterministic request."""
        if not self.model.strip():
            raise ValueError("model must not be empty")
        if self.request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be greater than zero")
        if self.temperature < 0:
            raise ValueError("temperature must not be negative")


class AbstractMetadataFilterExtractor(Protocol):
    """Port for identifying filter intent without rewriting the original query."""

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> MetadataFilterExtraction:
        """Return constraints in the question and the role of any page context."""
        ...


class OllamaMetadataFilterExtractor(AbstractMetadataFilterExtractor):
    """Use Ollama structured output to detect dates and requested speakers."""

    def __init__(
        self,
        config: MetadataFilterExtractorConfig,
        *,
        client: OllamaMetadataChatClient | None = None,
    ) -> None:
        """Accept an injected Ollama client or configure the local default."""
        self.config = config
        self._client = client or Client(
            host=config.host,
            timeout=config.request_timeout_seconds,
        )

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> MetadataFilterExtraction:
        """Extract supported and unsupported retrieval constraints from a question."""
        started = perf_counter()
        response = self._client.chat(
            model=self.config.model,
            messages=_messages(question, reference_date, context, page_context),
            format=METADATA_FILTER_SCHEMA,
            options={"temperature": self.config.temperature},
            stream=False,
        )
        record_ollama_call(
            stage="metadata_filter",
            model=self.config.model,
            response=response,
            duration_ms=(perf_counter() - started) * 1000,
        )
        if not isinstance(response, ChatResponse):
            raise MetadataFilterExtractionError(
                "Ollama returned a streaming metadata-filter response.",
            )
        if response.message.content is None:
            raise MetadataFilterExtractionError(
                "Ollama returned an empty metadata-filter response.",
            )
        return _parse_extraction(response.message.content, provider="Ollama")


class OpenAIMetadataFilterExtractor(AbstractMetadataFilterExtractor):
    """Use OpenAI JSON-schema output to detect dates and requested speakers."""

    def __init__(
        self,
        config: MetadataFilterExtractorConfig,
        *,
        client: OpenAI | None = None,
    ) -> None:
        """Accept an injected OpenAI client or configure the environment-backed client."""
        self.config = config
        self._client = client or OpenAI(timeout=config.request_timeout_seconds)

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> MetadataFilterExtraction:
        """Extract supported and unsupported retrieval constraints from a question."""
        started = perf_counter()
        response = self._client.chat.completions.create(  # type: ignore[call-overload]
            model=self.config.model,
            messages=_messages(question, reference_date, context, page_context),
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "parliamentary_metadata_filters",
                    "strict": True,
                    "schema": METADATA_FILTER_SCHEMA,
                },
            },
            temperature=self.config.temperature,
        )
        record_openai_call(
            stage="metadata_filter",
            model=self.config.model,
            response=response,
            duration_ms=(perf_counter() - started) * 1000,
        )
        if not response.choices:
            raise MetadataFilterExtractionError(
                "OpenAI returned no metadata-filter choices.",
            )
        message = response.choices[0].message
        if message.refusal:
            raise MetadataFilterExtractionError(
                f"OpenAI refused metadata-filter extraction: {message.refusal}",
            )
        if message.content is None:
            raise MetadataFilterExtractionError(
                "OpenAI returned an empty metadata-filter response.",
            )
        return _parse_extraction(message.content, provider="OpenAI")


def _messages(
    question: str,
    reference_date: date,
    context: MetadataFilterContext | None = None,
    page_context: PageContextPrompt | None = None,
) -> list[dict[str, str]]:
    """Build the provider prompt with the current Canberra date for relative terms."""
    request: dict[str, Any] = {
        "current_canberra_date": reference_date.isoformat(),
        "question": question,
    }
    if page_context is not None:
        request["page_context"] = {
            "kind": page_context.kind,
            "label": page_context.label,
            "selected_passage": page_context.selected_passage,
            "stated_role": page_context.stated_role,
        }
    if context is not None:
        applied_filters = context.applied_filters
        request["followup_context"] = {
            "current_applied_filters": (
                {
                    "date_from": (
                        applied_filters.date_from.isoformat()
                        if applied_filters.date_from is not None
                        else None
                    ),
                    "date_to": (
                        applied_filters.date_to.isoformat()
                        if applied_filters.date_to is not None
                        else None
                    ),
                    "speakers": [
                        {"id": speaker.id, "name": speaker.name}
                        for speaker in applied_filters.speakers
                    ],
                    "bills": [
                        {"id": bill.id, "name": bill.name}
                        for bill in applied_filters.bills
                    ],
                }
                if applied_filters is not None
                else None
            ),
            "correction": context.correction,
            "clarification_history": [
                {
                    "assistant_question": exchange.question,
                    "user_answer": exchange.answer,
                }
                for exchange in context.clarification_history
            ],
        }
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps(
                request,
                ensure_ascii=False,
            ),
        },
    ]


def _parse_extraction(content: str, *, provider: str) -> MetadataFilterExtraction:
    """Validate structured plan output and report malformed provider data explicitly."""
    try:
        return MetadataFilterExtraction.model_validate_json(content)
    except ValidationError as exc:
        raise MetadataFilterExtractionError(
            f"{provider} returned invalid metadata-filter output.",
        ) from exc
