"""Tests for the end-to-end question completion API."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from ollama import ChatResponse, Message
from openai import APIConnectionError

from ddd_policy_tracer.api.completion import get_completion_service, router
from ddd_policy_tracer.completion.filtering.metadata_filters import (
    AppliedFilterValue,
    AppliedMetadataFilters,
    MetadataFilter,
    MetadataFilterContext,
    MetadataFilterExtraction,
)
from ddd_policy_tracer.completion.filtering.resolvers.base_resolver import ResolutionResult
from ddd_policy_tracer.completion.filtering.resolvers.resolver_manager import ResolverManager
from ddd_policy_tracer.completion.page_context import PageContextPrompt, PageSubject, PassageSource
from ddd_policy_tracer.completion.retrieval.sqlite_retrieval import SQLiteChunkResult
from ddd_policy_tracer.completion.service_layer import (
    CompletionRun,
    RagCompletionService,
)
from ddd_policy_tracer.completion.synthesis.answer_synthesizer import (
    AnswerSynthesizer,
)
from ddd_policy_tracer.completion.synthesis.generators.ollama_generator import OllamaAnswerGenerator


class StubEmbeddingService:
    """Return a fixed embedding for API completion tests."""

    def embed_one(
        self,
        text: str,
        prompt_name: str = "document",
        return_tensor: bool = False,
    ) -> list[float]:
        """Return the test vector for a query."""
        return [0.0, 1.0, 0.0]


class StubRetriever:
    """Return one ranked speech passage to the completion use case."""

    def __init__(self) -> None:
        """Prepare the retrieved evidence passage."""
        self.results = [
            SQLiteChunkResult(
                chunk_id="chunk-haines",
                source_id="hansard",
                source_document_id="282335_2025-02-12_hor_main_16_0_0_7_0",
                chunk_index=0,
                start_char=0,
                end_char=49,
                chunk_text="I support the bill because it helps children.",
                topics=None,
                metadata='{"doc_metadata":{"talker":{"name":"Helen Haines"}}}',
            ),
        ]
        self.query: str | None = None
        self.filters: MetadataFilter | None = None

    def resolve_source_document_references(
        self,
        references: Sequence[str],
    ) -> dict[str, tuple[str, ...]]:
        """Resolve only source identities included in the prepared test evidence."""
        known_ids = {result.source_document_id for result in self.results}
        return {
            reference: (reference,) if reference in known_ids else () for reference in references
        }

    def source_document_texts(self, source_document_ids: Sequence[str]) -> dict[str, str]:
        """Return prepared speech text for requested seed documents."""
        return {
            document_id: "\n".join(
                result.chunk_text
                for result in self.results
                if result.source_document_id == document_id
            )
            for document_id in source_document_ids
            if any(result.source_document_id == document_id for result in self.results)
        }

    def search_hybrid(
        self,
        *,
        query: str,
        query_embedding: Sequence[float],
        limit: int = 10,
        candidate_limit: int | None = None,
        filters: MetadataFilter | None = None,
        exclude_source_document_ids: Sequence[str] = (),
        exclude_speech_ids: Sequence[str] = (),
        exclude_talker_ids: Sequence[str] = (),
    ) -> Sequence[SQLiteChunkResult]:
        """Return the known evidence and record the requested question."""
        self.query = query
        self.filters = filters
        return self.results[:limit]


class StubMetadataFilterExtractor:
    """Return one deterministic filter extraction for a completion test."""

    def __init__(self, result: MetadataFilterExtraction | None = None) -> None:
        """Store the structured extraction to return."""
        self.result = result or MetadataFilterExtraction()
        self.context: MetadataFilterContext | None = None

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> MetadataFilterExtraction:
        """Return the configured filter extraction."""
        self.context = context
        return self.result


class StubResolver:
    """Return deterministic speaker identities without a talker database."""

    def __init__(self, result: ResolutionResult | None = None) -> None:
        """Store the resolution used by the completion test."""
        self.result = result or ResolutionResult()
        self.names: Sequence[str] = ()

    async def resolve(self, to_resolve: Sequence[str]) -> ResolutionResult:
        """Record requested names and return the configured resolution."""
        self.names = to_resolve
        return self.result


class StubOllamaClient:
    """Return one structured answer response without a live Ollama server."""

    def chat(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        format: dict[str, Any],
        options: Mapping[str, float],
        stream: bool,
    ) -> ChatResponse:
        """Return a claim that cites the retrieved speech chunk."""
        return ChatResponse(
            message=Message(
                role="assistant",
                content=json.dumps(
                    {
                        "claims": [
                            {
                                "text": "Helen Haines says the bill helps children.",
                                "evidence_chunk_ids": ["chunk-haines"],
                            },
                        ],
                        "abstained": False,
                        "abstention_reason": None,
                    },
                ),
            ),
        )


def test_completion_runs_retrieval_and_returns_cited_answer() -> None:
    """Return the answer and citation after hybrid retrieval and synthesis."""
    retriever = StubRetriever()
    completion_service = RagCompletionService(
        retriever=retriever,
        embedding_service=StubEmbeddingService(),
        synthesizer=AnswerSynthesizer(OllamaAnswerGenerator(client=StubOllamaClient())),
        metadata_filter_extractor=StubMetadataFilterExtractor(
            MetadataFilterExtraction(
                date_from=date(2025, 2, 1),
                date_to=date(2025, 2, 28),
                speaker_names=("Helen Haines",),
            ),
        ),
        resolver_manager=ResolverManager(
            {
                "TalkerNameResolver": StubResolver(
                    ResolutionResult(
                        ids=("talker-haines",),
                        canonical_names=("Helen Haines",),
                    ),
                ),
                "BillNameResolver": StubResolver(),
            },
        ),
    )
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.dependency_overrides[get_completion_service] = lambda: completion_service

    with TestClient(app) as client:
        response = client.post(
            "/api/completion",
            json={"question": "Why does Helen Haines support the bill?"},
        )

    assert response.status_code == 200
    body = response.json()
    impact = body.pop("impact")
    assert [stage["stage"] for stage in impact["stages"]] == ["answer_synthesis"]
    assert impact["stages"][0]["methods"] == ["device_power"]
    assert impact["energy_wh"]["low"] <= impact["energy_wh"]["central"]
    assert impact["method_version"]
    assert body == {
        "answer": (
            "Helen Haines says the bill helps children. [1]\n\n"
            "Sources:\n"
            "[1] Helen Haines | 2025-02-12 | House of Representatives (Main) | "
            "source `282335_2025-02-12_hor_main_16_0_0_7_0` | chunk `chunk-haines`"
        ),
        "abstained": False,
        "abstention_reason": None,
        "clarification_required": False,
        "clarification_question": None,
        "applied_filters": {
            "date_from": "2025-02-01",
            "date_to": "2025-02-28",
            "speakers": [{"id": "talker-haines", "name": "Helen Haines"}],
            "bills": [],
        },
        "page_context_usage": None,
        "citations": [
            {
                "number": 1,
                "chunk_id": "chunk-haines",
                "source_document_id": "282335_2025-02-12_hor_main_16_0_0_7_0",
                "passage": "I support the bill because it helps children.",
                "speaker": "Helen Haines",
                "date": "2025-02-12",
                "house": "House of Representatives",
                "chamber": "Main",
            },
        ],
    }
    server_timing = response.headers["server-timing"]
    assert "embedding;dur=" in server_timing
    assert "metadata_filter;dur=" in server_timing
    assert "hybrid_retrieval;dur=" in server_timing
    assert "generation;dur=" in server_timing
    assert "completion;dur=" in server_timing
    assert retriever.query == "Why does Helen Haines support the bill?"
    assert retriever.filters == MetadataFilter(
        talker_ids=("talker-haines",),
        date_from=date(2025, 2, 1),
        date_to=date(2025, 2, 28),
    )


def test_completion_maps_openai_connection_errors_to_service_unavailable() -> None:
    """Return HTTP 503 when OpenAI cannot be reached."""

    class UnavailableCompletionService(RagCompletionService):
        """Raise the provider failure surfaced by the OpenAI SDK."""

        async def completion(
            self,
            question: str,
            *,
            limit: int = 10,
            context: MetadataFilterContext | None = None,
            page_context: PageContextPrompt | None = None,
        ) -> CompletionRun:
            """Raise a connection error without making a network request."""
            raise APIConnectionError(
                request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
            )

    completion_service = UnavailableCompletionService(
        retriever=StubRetriever(),
        embedding_service=StubEmbeddingService(),
        synthesizer=AnswerSynthesizer(OllamaAnswerGenerator(client=StubOllamaClient())),
        metadata_filter_extractor=StubMetadataFilterExtractor(),
        resolver_manager=ResolverManager(
            {
                "TalkerNameResolver": StubResolver(),
                "BillNameResolver": StubResolver(),
            },
        ),
    )
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.dependency_overrides[get_completion_service] = lambda: completion_service

    with TestClient(app) as client:
        response = client.post(
            "/api/completion",
            json={"question": "Why does Helen Haines support the bill?"},
        )

    assert response.status_code == 503
    assert response.json() == {"detail": "The answer generation provider is unavailable."}


def test_completion_returns_clarification_without_retrieval() -> None:
    """Ask the caller to clarify unsupported metadata instead of dropping the filter."""
    retriever = StubRetriever()
    completion_service = RagCompletionService(
        retriever=retriever,
        embedding_service=StubEmbeddingService(),
        synthesizer=AnswerSynthesizer(OllamaAnswerGenerator(client=StubOllamaClient())),
        metadata_filter_extractor=StubMetadataFilterExtractor(
            MetadataFilterExtraction(unsupported_filters=("party",)),
        ),
        resolver_manager=ResolverManager(
            {
                "TalkerNameResolver": StubResolver(),
                "BillNameResolver": StubResolver(),
            },
        ),
    )
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.dependency_overrides[get_completion_service] = lambda: completion_service

    with TestClient(app) as client:
        response = client.post(
            "/api/completion",
            json={"question": "Find speeches by the Labor party."},
        )

    assert response.status_code == 200
    body = response.json()
    impact = body.pop("impact")
    assert impact["stages"] == []
    assert impact["energy_wh"] == {"low": 0.0, "central": 0.0, "high": 0.0}
    assert body == {
        "answer": None,
        "citations": [],
        "abstained": False,
        "abstention_reason": None,
        "clarification_required": True,
        "clarification_question": (
            "I cannot safely apply the requested constraint(s) party to the indexed Hansard "
            "evidence. Could you rephrase your request?"
        ),
        "applied_filters": None,
        "page_context_usage": None,
    }
    assert retriever.query is None


def test_completion_returns_an_explicit_empty_filter_state() -> None:
    """Disclose that retrieval searched broadly when no metadata filters were applied."""
    retriever = StubRetriever()
    completion_service = RagCompletionService(
        retriever=retriever,
        embedding_service=StubEmbeddingService(),
        synthesizer=AnswerSynthesizer(OllamaAnswerGenerator(client=StubOllamaClient())),
        metadata_filter_extractor=StubMetadataFilterExtractor(),
        resolver_manager=ResolverManager(
            {
                "TalkerNameResolver": StubResolver(),
                "BillNameResolver": StubResolver(),
            },
        ),
    )
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.dependency_overrides[get_completion_service] = lambda: completion_service

    with TestClient(app) as client:
        response = client.post(
            "/api/completion",
            json={"question": "What was discussed?"},
        )

    assert response.status_code == 200
    assert response.json()["applied_filters"] == {
        "date_from": None,
        "date_to": None,
        "speakers": [],
        "bills": [],
    }
    assert retriever.filters is not None
    assert retriever.filters.is_empty


def test_bill_filter_is_exposed_with_its_canonical_name() -> None:
    """Return canonical bill labels and retain bill IDs in the applied filter state."""
    retriever = StubRetriever()
    bill_resolver = StubResolver(
        ResolutionResult(
            ids=("r7311",),
            canonical_names=("Example Bill 2025",),
        ),
    )
    completion_service = RagCompletionService(
        retriever=retriever,
        embedding_service=StubEmbeddingService(),
        synthesizer=AnswerSynthesizer(OllamaAnswerGenerator(client=StubOllamaClient())),
        metadata_filter_extractor=StubMetadataFilterExtractor(
            MetadataFilterExtraction(bill_names=("Example Bill",)),
        ),
        resolver_manager=ResolverManager(
            {
                "TalkerNameResolver": StubResolver(),
                "BillNameResolver": bill_resolver,
            },
        ),
    )
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.dependency_overrides[get_completion_service] = lambda: completion_service

    with TestClient(app) as client:
        response = client.post(
            "/api/completion",
            json={"question": "What did MPs say about the Example Bill?"},
        )

    assert response.status_code == 200
    assert retriever.filters == MetadataFilter(bill_ids=("r7311",))
    assert response.json()["applied_filters"]["bills"] == [
        {"id": "r7311", "name": "Example Bill 2025"},
    ]


def test_completion_returns_speaker_clarification_without_retrieval() -> None:
    """Do not search broadly when a requested speaker could not be resolved."""
    retriever = StubRetriever()
    completion_service = RagCompletionService(
        retriever=retriever,
        embedding_service=StubEmbeddingService(),
        synthesizer=AnswerSynthesizer(OllamaAnswerGenerator(client=StubOllamaClient())),
        metadata_filter_extractor=StubMetadataFilterExtractor(
            MetadataFilterExtraction(speaker_names=("Smith",)),
        ),
        resolver_manager=ResolverManager(
            {
                "TalkerNameResolver": StubResolver(
                    ResolutionResult(
                        clarification_question="Which Smith did you mean?",
                    ),
                ),
                "BillNameResolver": StubResolver(),
            },
        ),
    )
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.dependency_overrides[get_completion_service] = lambda: completion_service

    with TestClient(app) as client:
        response = client.post(
            "/api/completion",
            json={"question": "What did Smith say?"},
        )

    assert response.status_code == 200
    assert response.json()["clarification_required"] is True
    assert response.json()["clarification_question"] == "Which Smith did you mean?"
    assert retriever.query is None


def test_completion_rejects_more_than_two_clarification_exchanges() -> None:
    """Bound stateless clarification context to the agreed two exchanges."""
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.dependency_overrides[get_completion_service] = lambda: None

    with TestClient(app) as client:
        response = client.post(
            "/api/completion",
            json={
                "question": "What did Alex say?",
                "context": {
                    "clarification_history": [
                        {"question": f"Which Alex? {index}", "answer": "Alex Smith"}
                        for index in range(3)
                    ],
                },
            },
        )

    assert response.status_code == 422


def test_contextual_correction_preserves_original_query_and_returns_filter_state() -> None:
    """Use follow-up context for filter extraction but keep retrieval on the original query."""
    retriever = StubRetriever()
    extractor = StubMetadataFilterExtractor(
        MetadataFilterExtraction(
            date_from=date(2025, 2, 1),
            speaker_names=("Helen Haines",),
        ),
    )
    completion_service = RagCompletionService(
        retriever=retriever,
        embedding_service=StubEmbeddingService(),
        synthesizer=AnswerSynthesizer(OllamaAnswerGenerator(client=StubOllamaClient())),
        metadata_filter_extractor=extractor,
        resolver_manager=ResolverManager(
            {
                "TalkerNameResolver": StubResolver(
                    ResolutionResult(
                        ids=("talker-haines",),
                        canonical_names=("Helen Haines",),
                    ),
                ),
                "BillNameResolver": StubResolver(),
            },
        ),
    )
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.dependency_overrides[get_completion_service] = lambda: completion_service

    with TestClient(app) as client:
        response = client.post(
            "/api/completion",
            json={
                "question": "What did Helen Haines say about housing?",
                "context": {
                    "applied_filters": {
                        "date_from": None,
                        "date_to": None,
                        "speakers": [
                            {"id": "talker-haines", "name": "Helen Haines"},
                        ],
                        "bills": [],
                    },
                    "correction": "Limit it to February 2025.",
                    "clarification_history": [],
                },
            },
        )

    assert response.status_code == 200
    assert retriever.query == "What did Helen Haines say about housing?"
    assert extractor.context is not None
    assert extractor.context.correction == "Limit it to February 2025."
    assert extractor.context.applied_filters == AppliedMetadataFilters(
        speakers=(AppliedFilterValue(id="talker-haines", name="Helen Haines"),),
    )
    assert response.json()["applied_filters"]["date_from"] == "2025-02-01"
    assert response.json()["applied_filters"]["speakers"] == [
        {"id": "talker-haines", "name": "Helen Haines"},
    ]


class StubPageContextCatalog:
    """Resolve one known speech and its single stored speech part."""

    def page_subject(self, kind: str, page_id: str) -> PageSubject | None:
        """Return the prepared speech page, or None for anything else."""
        if kind == "speech" and page_id == "speech-haines":
            return PageSubject(
                kind="speech",
                id=page_id,
                label="Childcare Bill · Helen Haines · 2025-02-12",
                main_talker_id="talker-haines",
            )
        return None

    def passage_source(self, part_id: str) -> PassageSource | None:
        """Return the prepared speech part, or None for anything else."""
        if part_id != "part-haines":
            return None
        return PassageSource(
            part_id=part_id,
            speech_id="speech-haines",
            talker_id="talker-haines",
            speaker_name="Helen Haines",
            date="2025-02-12",
            house="hor",
            chamber="main",
            content="I support the bill because it helps children.",
        )


def _page_context_client(extraction: MetadataFilterExtraction) -> tuple[TestClient, StubRetriever]:
    """Serve the completion route over a service that knows one speech page."""
    retriever = StubRetriever()
    completion_service = RagCompletionService(
        retriever=retriever,
        embedding_service=StubEmbeddingService(),
        synthesizer=AnswerSynthesizer(OllamaAnswerGenerator(client=StubOllamaClient())),
        metadata_filter_extractor=StubMetadataFilterExtractor(extraction),
        resolver_manager=ResolverManager(
            {
                "TalkerNameResolver": StubResolver(),
                "BillNameResolver": StubResolver(),
            },
        ),
        page_context_catalog=StubPageContextCatalog(),
    )
    app = FastAPI()
    app.include_router(router, prefix="/api")
    app.dependency_overrides[get_completion_service] = lambda: completion_service
    return TestClient(app), retriever


def test_page_context_scopes_retrieval_and_reports_its_usage() -> None:
    """Accept a speech page and report how the answer used it."""
    client, retriever = _page_context_client(
        MetadataFilterExtraction(page_context_role="scope"),
    )

    with client:
        response = client.post(
            "/api/completion",
            json={
                "question": "What did she say in this speech?",
                "page_context": {"kind": "speech", "id": "speech-haines"},
            },
        )

    assert response.status_code == 200
    assert response.json()["page_context_usage"] == {
        "label": "Childcare Bill · Helen Haines · 2025-02-12",
        "role": "scope",
        "role_source": "inferred",
        "seed_passage_count": None,
        "passage_role": None,
    }
    assert retriever.filters is not None
    assert retriever.filters.speech_ids == ("speech-haines",)


def test_stated_role_and_selected_passage_are_accepted() -> None:
    """Rerun with a stated role and a verified selected passage."""
    client, _ = _page_context_client(MetadataFilterExtraction(passage_role="subject"))
    text = "I support the bill"

    with client:
        response = client.post(
            "/api/completion",
            json={
                "question": "Is this accurate?",
                "page_context": {
                    "kind": "speech",
                    "id": "speech-haines",
                    "role": "seed",
                    "passage": {
                        "part_id": "part-haines",
                        "start": 0,
                        "end": len(text),
                        "text": text,
                    },
                },
            },
        )

    assert response.status_code == 200
    usage = response.json()["page_context_usage"]
    assert usage["role"] == "seed"
    assert usage["role_source"] == "stated"
    assert usage["seed_passage_count"] == 1
    assert usage["passage_role"] == "subject"


def test_unknown_page_is_rejected_as_an_input_error() -> None:
    """A stale page must not broaden the search."""
    client, retriever = _page_context_client(MetadataFilterExtraction(page_context_role="scope"))

    with client:
        response = client.post(
            "/api/completion",
            json={"question": "What was said?", "page_context": {"kind": "speech", "id": "gone"}},
        )

    assert response.status_code == 400
    assert retriever.query is None


def test_forged_passage_is_rejected_as_an_input_error() -> None:
    """Never cite passage text the corpus does not hold."""
    client, _ = _page_context_client(MetadataFilterExtraction())

    with client:
        response = client.post(
            "/api/completion",
            json={
                "question": "Is this accurate?",
                "page_context": {
                    "kind": "speech",
                    "id": "speech-haines",
                    "passage": {"part_id": "part-haines", "start": 0, "end": 6, "text": "Forged"},
                },
            },
        )

    assert response.status_code == 400


def test_page_context_request_validation() -> None:
    """Reject unknown kinds, unsupported roles, and oversized passages."""
    client, _ = _page_context_client(MetadataFilterExtraction())
    long_text = "x" * 2001
    invalid_contexts = [
        {"kind": "debate", "id": "d-1"},
        {"kind": "speech", "id": "speech-haines", "role": "unused"},
        {
            "kind": "speech",
            "id": "speech-haines",
            "passage": {"part_id": "p", "start": 0, "end": 2001, "text": long_text},
        },
    ]

    with client:
        statuses = [
            client.post(
                "/api/completion",
                json={"question": "What was said?", "page_context": page_context},
            ).status_code
            for page_context in invalid_contexts
        ]

    assert statuses == [422, 422, 422]


def test_completion_without_page_context_reports_no_usage() -> None:
    """Existing clients see a null page context usage."""
    client, _ = _page_context_client(MetadataFilterExtraction())

    with client:
        response = client.post("/api/completion", json={"question": "What was discussed?"})

    assert response.status_code == 200
    assert response.json()["page_context_usage"] is None
