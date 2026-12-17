"""Verify attributed stance answers through the completion use-case boundary."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Literal

import sqlite_vec  # type: ignore[import-untyped]
from sqlite_vec import serialize_float32
from torch import Tensor

from ddd_policy_tracer.completion.filtering.metadata_filter_extractor import (
    AbstractMetadataFilterExtractor,
)
from ddd_policy_tracer.completion.filtering.metadata_filters import (
    MetadataFilterContext,
    MetadataFilterExtraction,
)
from ddd_policy_tracer.completion.filtering.resolvers.base_resolver import (
    AbstractBaseResolver,
    ResolutionResult,
)
from ddd_policy_tracer.completion.filtering.resolvers.resolver_manager import ResolverManager
from ddd_policy_tracer.completion.page_context import PageContextPrompt
from ddd_policy_tracer.completion.retrieval.sqlite_retrieval import SQLiteHybridRetriever
from ddd_policy_tracer.completion.service_layer import RagCompletionService
from ddd_policy_tracer.completion.synthesis.answer_synthesizer import AnswerSynthesizer
from ddd_policy_tracer.completion.synthesis.generators.base_generator import AbstractAnswerGenerator
from ddd_policy_tracer.completion.synthesis.models import AnswerClaim, AnswerDraft, EvidenceChunk

_DOCUMENTS = (
    (
        "helen-2020",
        "282335_2020-05-12_hor_main_16_0_0_7_0",
        "Helen Haines",
        "talker-helen",
        "I oppose a net zero target because the transition could cost regional jobs.",
        "2020-05-12",
    ),
    (
        "helen-2024",
        "282335_2024-06-18_hor_main_16_0_0_7_0",
        "Helen Haines",
        "talker-helen",
        "I support a net zero target, provided regional workers receive transition support.",
        "2024-06-18",
    ),
    (
        "other-speaker",
        "282335_2024-07-02_hor_main_16_0_0_7_0",
        "Another Member",
        "talker-other",
        "I strongly support an immediate net zero target.",
        "2024-07-02",
    ),
)


class StubEmptyResolver:
    """Resolve no names, as when a question carries no bill constraint."""

    async def resolve(self, to_resolve: Sequence[str]) -> ResolutionResult:
        """Return an empty resolution without a catalog lookup."""
        return ResolutionResult()


class FixedEmbeddingService:
    """Record the semantic target while supplying a deterministic query vector."""

    def __init__(self) -> None:
        """Prepare to retain the query sent to hybrid retrieval."""
        self.query: str | None = None

    def embed_one(
        self,
        text: str,
        prompt_name: Literal["query", "document"] = "document",
        return_tensor: bool = False,
    ) -> list[float] | Tensor:
        """Return one vector and keep the topic used to search the corpus."""
        self.query = text
        return [0.0, 1.0, 0.0]


class ControlledPlanInterpreter(AbstractMetadataFilterExtractor):
    """Return the exact entity and time constraints for a stance question."""

    def __init__(self, result: MetadataFilterExtraction) -> None:
        """Store the plan interpretation used by the completion scenario."""
        self.result = result

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> MetadataFilterExtraction:
        """Return the prepared interpretation without a provider call."""
        return self.result


class FixedSpeakerResolver(AbstractBaseResolver):
    """Resolve the requested speaker to the matching corpus identity."""

    async def resolve(self, to_resolve: Sequence[str]) -> ResolutionResult:
        """Return Helen's stable identity for a scoped stance question."""
        if to_resolve:
            return ResolutionResult(ids=("talker-helen",))
        return ResolutionResult()


class PreparedAnswerGenerator(AbstractAnswerGenerator):
    """Return a prepared stance answer and record its retrieved evidence."""

    def __init__(self, draft: AnswerDraft) -> None:
        """Keep the structured answer used to exercise citations and abstention."""
        self.draft = draft
        self.evidence: Sequence[EvidenceChunk] = ()

    def generate(self, question: str, evidence: Sequence[EvidenceChunk]) -> AnswerDraft:
        """Return the prepared answer after retaining the evidence supplied to synthesis."""
        self.evidence = evidence
        return self.draft


def _create_corpus(path: Path) -> None:
    """Persist dated speeches with distinct speakers for exact-scope retrieval."""
    connection = sqlite3.connect(path)
    connection.execute(
        """
        CREATE TABLE document_chunks (
            chunk_id TEXT PRIMARY KEY,
            source_id TEXT NOT NULL,
            source_document_id TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            start_char INTEGER NOT NULL,
            end_char INTEGER NOT NULL,
            chunk_text TEXT NOT NULL,
            topics TEXT,
            metadata TEXT,
            published_at TEXT,
            speaker_name TEXT,
            talker_id TEXT,
            party TEXT,
            electorate TEXT,
            house TEXT,
            chamber TEXT,
            bill_ids TEXT,
            debate_category TEXT,
            debate_titles TEXT,
            speech_part_type TEXT,
            speech_id TEXT,
            is_current INTEGER DEFAULT 1
        )
        """,
    )
    connection.enable_load_extension(True)
    try:
        sqlite_vec.load(connection)
    finally:
        connection.enable_load_extension(False)
    connection.execute(
        """
        CREATE VIRTUAL TABLE chunk_embeddings USING vec0(
            chunk_id TEXT PRIMARY KEY,
            embedding float[3]
        )
        """,
    )
    for chunk_id, document_id, speaker, talker_id, text, published_at in _DOCUMENTS:
        connection.execute(
            """
            INSERT INTO document_chunks (
                chunk_id, source_id, source_document_id, chunk_index,
                start_char, end_char, chunk_text, metadata, published_at,
                speaker_name, talker_id, bill_ids, debate_titles
            ) VALUES (?, 'hansard', ?, 0, 0, ?, ?, ?, ?, ?, ?, '[]', '[]')
            """,
            (
                chunk_id,
                document_id,
                len(text),
                text,
                json.dumps({"doc_metadata": {"talker": {"name": speaker}}}),
                published_at,
                speaker,
                talker_id,
            ),
        )
        connection.execute(
            "INSERT INTO chunk_embeddings (chunk_id, embedding) VALUES (?, ?)",
            (chunk_id, serialize_float32([0.0, 1.0, 0.0])),
        )
    connection.commit()
    connection.close()


async def test_supported_stance_uses_entity_and_time_scope_with_attributed_citation(
    tmp_path: Path,
) -> None:
    """Answer an in-scope stance with the source speaker and date visible."""
    database_path = tmp_path / "stance.db"
    _create_corpus(database_path)
    embedding_service = FixedEmbeddingService()
    generator = PreparedAnswerGenerator(
        AnswerDraft(
            claims=(
                AnswerClaim(
                    text=(
                        "In June 2024, Helen Haines supported a net zero target "
                        "subject to transition support for regional workers."
                    ),
                    evidence_chunk_ids=("helen-2024",),
                ),
            ),
        ),
    )
    retriever = SQLiteHybridRetriever(database_path)
    service = RagCompletionService(
        retriever=retriever,
        embedding_service=embedding_service,
        synthesizer=AnswerSynthesizer(generator),
        metadata_filter_extractor=ControlledPlanInterpreter(
            MetadataFilterExtraction(
                date_from=date(2024, 1, 1),
                date_to=date(2024, 12, 31),
                speaker_names=("Helen Haines",),
            ),
        ),
        resolver_manager=ResolverManager(
            {
                "MongoTalkerNameResolver": FixedSpeakerResolver(),
                "MongoBillNameResolver": StubEmptyResolver(),
            },
        ),
    )

    try:
        run = await service.completion(
            "What is Helen Haines's position on a net zero target in 2024?",
        )
    finally:
        retriever.close()

    assert run.answer is not None
    assert not run.answer.abstained
    assert "subject to transition support" in run.answer.text
    assert [citation.chunk_id for citation in run.answer.citations] == ["helen-2024"]
    assert run.answer.citations[0].speaker == "Helen Haines"
    assert run.answer.citations[0].date == "2024-06-18"
    assert {chunk.chunk_id for chunk in generator.evidence} == {"helen-2024"}
    assert embedding_service.query is not None
    assert "net zero target" in embedding_service.query


async def test_time_varying_stances_remain_separate_and_cite_each_source(
    tmp_path: Path,
) -> None:
    """Keep earlier opposition and later qualified support as distinct positions."""
    database_path = tmp_path / "stance.db"
    _create_corpus(database_path)
    generator = PreparedAnswerGenerator(
        AnswerDraft(
            claims=(
                AnswerClaim(
                    text=(
                        "In May 2020, Helen Haines opposed a net zero target, citing "
                        "potential regional job losses."
                    ),
                    evidence_chunk_ids=("helen-2020",),
                ),
                AnswerClaim(
                    text=(
                        "By June 2024, she supported a net zero target if regional "
                        "workers received transition support."
                    ),
                    evidence_chunk_ids=("helen-2024",),
                ),
            ),
        ),
    )
    retriever = SQLiteHybridRetriever(database_path)
    service = RagCompletionService(
        retriever=retriever,
        embedding_service=FixedEmbeddingService(),
        synthesizer=AnswerSynthesizer(generator),
        metadata_filter_extractor=ControlledPlanInterpreter(
            MetadataFilterExtraction(speaker_names=("Helen Haines",)),
        ),
        resolver_manager=ResolverManager(
            {
                "MongoTalkerNameResolver": FixedSpeakerResolver(),
                "MongoBillNameResolver": StubEmptyResolver(),
            },
        ),
    )

    try:
        run = await service.completion(
            "How has Helen Haines's position on a net zero target changed?",
            limit=10,
        )
    finally:
        retriever.close()

    assert run.answer is not None
    assert not run.answer.abstained
    assert "opposed a net zero target" in run.answer.text
    assert "if regional workers received transition support" in run.answer.text
    assert [citation.chunk_id for citation in run.answer.citations] == [
        "helen-2020",
        "helen-2024",
    ]
    assert [citation.date for citation in run.answer.citations] == [
        "2020-05-12",
        "2024-06-18",
    ]
    assert all(citation.speaker == "Helen Haines" for citation in run.answer.citations)
    assert "[1]" in run.answer.text
    assert "[2]" in run.answer.text


async def test_insufficient_evidence_is_reported_as_abstention(tmp_path: Path) -> None:
    """Abstain when retrieved speeches do not establish the requested position."""
    database_path = tmp_path / "stance.db"
    _create_corpus(database_path)
    generator = PreparedAnswerGenerator(
        AnswerDraft(
            abstained=True,
            abstention_reason=(
                "The retrieved passages discuss emissions but do not state a position "
                "on nuclear power."
            ),
        ),
    )
    retriever = SQLiteHybridRetriever(database_path)
    service = RagCompletionService(
        retriever=retriever,
        embedding_service=FixedEmbeddingService(),
        synthesizer=AnswerSynthesizer(generator),
        metadata_filter_extractor=ControlledPlanInterpreter(
            MetadataFilterExtraction(speaker_names=("Helen Haines",)),
        ),
        resolver_manager=ResolverManager(
            {
                "MongoTalkerNameResolver": FixedSpeakerResolver(),
                "MongoBillNameResolver": StubEmptyResolver(),
            },
        ),
    )

    try:
        run = await service.completion(
            "What position does Helen Haines take on nuclear power?",
            limit=10,
        )
    finally:
        retriever.close()

    assert run.answer is not None
    assert run.answer.abstained
    assert run.answer.citations == ()
    assert run.answer.abstention_reason is not None
    assert "do not state a position on nuclear power" in run.answer.abstention_reason
    assert {chunk.chunk_id for chunk in generator.evidence} == {"helen-2020", "helen-2024"}
