"""Verify exact and seed context through the completion use-case boundary."""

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
    EvidenceLaneExtraction,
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
from ddd_policy_tracer.completion.synthesis.models import (
    AnswerClaim,
    AnswerDraft,
    EvidenceChunk,
    LaneEvidenceChunk,
)

_DOCUMENTS = (
    (
        "seed-chunk",
        "seed-speech",
        "talker-bob",
        "Bob",
        "Climate transitions should protect workers.",
        [0.0, 1.0, 0.0],
    ),
    (
        "alice-chunk",
        "alice-speech",
        "talker-alice",
        "Alice",
        "A gradual climate transition protects workers.",
        [0.0, 0.8, 0.2],
    ),
    (
        "other-chunk",
        "other-speech",
        "talker-other",
        "Other Member",
        "The budget funds local roads.",
        [1.0, 0.0, 0.0],
    ),
    (
        "contrary-chunk",
        "contrary-speech",
        "talker-carol",
        "Carol",
        "Climate transition cannot protect workers and will eliminate their jobs.",
        [0.1, 0.9, 0.0],
    ),
)


class StubEmptyResolver:
    """Resolve no names, as when a question carries no bill constraint."""

    async def resolve(self, to_resolve: Sequence[str]) -> ResolutionResult:
        """Return an empty resolution without a catalog lookup."""
        return ResolutionResult()


class FixedEmbeddingService:
    """Return a stable query vector and retain the resolved search target."""

    def __init__(self) -> None:
        """Prepare to record the text used to find candidate evidence."""
        self.text: str | None = None

    def embed_one(
        self,
        text: str,
        prompt_name: Literal["query", "document"] = "document",
        return_tensor: bool = False,
    ) -> list[float] | Tensor:
        """Record the plan's search target and return its deterministic vector."""
        self.text = text
        return [0.0, 1.0, 0.0]


class ControlledPlanInterpreter(AbstractMetadataFilterExtractor):
    """Return one controlled exact-and-seed interpretation for a completion."""

    def __init__(self, result: MetadataFilterExtraction) -> None:
        """Keep the plan interpretation used by the current scenario."""
        self.result = result

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> MetadataFilterExtraction:
        """Return the configured structured interpretation without a model call."""
        return self.result


class FixedSpeakerResolver(AbstractBaseResolver):
    """Resolve the test speaker name to its stable corpus identity."""

    async def resolve(self, to_resolve: Sequence[str]) -> ResolutionResult:
        """Return only the prepared identity for a requested speaker."""
        identities = {"Alice": "talker-alice", "Carol": "talker-carol"}
        return ResolutionResult(
            ids=tuple(identities[name] for name in to_resolve if name in identities),
        )


class CitingRetrievedEvidenceGenerator:
    """Generate one deterministic claim citing every retrieved passage."""

    def generate(self, question: str, evidence: Sequence[EvidenceChunk]) -> AnswerDraft:
        """Preserve the completion citation path while avoiding a live provider."""
        return AnswerDraft(
            claims=(
                AnswerClaim(
                    text="The retrieved speech discusses its stated position.",
                    evidence_chunk_ids=tuple(chunk.chunk_id for chunk in evidence),
                ),
            ),
        )


class SimilarityAssessmentGenerator(AbstractAnswerGenerator):
    """Reject candidate passages that oppose the seed's stated position."""

    def __init__(self) -> None:
        """Prepare to inspect the seed context and selected candidate evidence."""
        self.question = ""
        self.evidence: Sequence[EvidenceChunk] = ()

    def generate(self, question: str, evidence: Sequence[EvidenceChunk]) -> AnswerDraft:
        """Return an evidence-based abstention for the deliberately contrary fixture."""
        self.question = question
        self.evidence = evidence
        return AnswerDraft(
            abstained=True,
            abstention_reason="The candidate expresses an opposing position.",
        )


class ComparisonSpeakerResolver(AbstractBaseResolver):
    """Resolve each comparison subject to its own corpus identity."""

    async def resolve(self, to_resolve: Sequence[str]) -> ResolutionResult:
        """Return the requested subject's stable identity."""
        identities = {"Alice": "talker-alice", "Bob": "talker-bob"}
        return ResolutionResult(
            ids=tuple(identities[name] for name in to_resolve if name in identities),
        )


class LaneAwareAnswerGenerator:
    """Capture lane assignments while producing deterministic cited claims."""

    def __init__(self) -> None:
        """Prepare to observe the evidence passed to synthesis."""
        self.question = ""
        self.evidence: Sequence[EvidenceChunk] = ()

    def generate(self, question: str, evidence: Sequence[EvidenceChunk]) -> AnswerDraft:
        """Return one claim citing every independently retrieved passage."""
        self.question = question
        self.evidence = evidence
        return AnswerDraft(
            claims=(
                AnswerClaim(
                    text="The subjects discuss the climate transition.",
                    evidence_chunk_ids=tuple(chunk.chunk_id for chunk in evidence),
                ),
            ),
        )


def _create_corpus(path: Path) -> None:
    """Persist four speeches with distinct identities and embedding relevance."""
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
    for chunk_id, document_id, talker_id, speaker, text, embedding in _DOCUMENTS:
        debate_title = "Repeated debate" if speaker != "Bob" else "Seed debate"
        connection.execute(
            """
            INSERT INTO document_chunks (
                chunk_id, source_id, source_document_id, chunk_index,
                start_char, end_char, chunk_text, metadata, published_at,
                speaker_name, talker_id, bill_ids, debate_titles
            ) VALUES (?, 'hansard', ?, 0, 0, ?, ?, ?, '2025-02-12', ?, ?, '[]', '[]')
            """,
            (
                chunk_id,
                document_id,
                len(text),
                text,
                json.dumps(
                    {
                        "doc_metadata": {
                            "talker": {"name": speaker},
                            "debate_titles": [debate_title],
                        },
                    },
                ),
                speaker,
                talker_id,
            ),
        )
        connection.execute(
            "INSERT INTO chunk_embeddings (chunk_id, embedding) VALUES (?, ?)",
            (chunk_id, serialize_float32(embedding)),
        )
    connection.commit()
    connection.close()


def _completion_service(
    database_path: Path,
    plan: MetadataFilterExtraction,
    embedding_service: FixedEmbeddingService,
    answer_generator: AbstractAnswerGenerator | None = None,
) -> tuple[RagCompletionService, SQLiteHybridRetriever]:
    """Wire production planning, retrieval, and citation behavior around fakes."""
    retriever = SQLiteHybridRetriever(database_path)
    service = RagCompletionService(
        retriever=retriever,
        embedding_service=embedding_service,
        synthesizer=AnswerSynthesizer(
            answer_generator or CitingRetrievedEvidenceGenerator(),
        ),
        metadata_filter_extractor=ControlledPlanInterpreter(plan),
        resolver_manager=ResolverManager(
            {
                "MongoTalkerNameResolver": FixedSpeakerResolver(),
                "MongoBillNameResolver": StubEmptyResolver(),
            },
        ),
    )
    return service, retriever


async def test_exact_source_document_scope_returns_only_cited_speech(tmp_path: Path) -> None:
    """Keep an exact speech constraint on candidates and preserve source citations."""
    database_path = tmp_path / "completion.db"
    _create_corpus(database_path)
    embedding_service = FixedEmbeddingService()
    service, retriever = _completion_service(
        database_path,
        MetadataFilterExtraction(source_document_references=("alice-speech",)),
        embedding_service,
    )

    try:
        run = await service.completion("What did Alice say in alice-speech?")
    finally:
        retriever.close()

    assert run.answer is not None
    assert [citation.source_document_id for citation in run.answer.citations] == ["alice-speech"]
    assert "[1]" in run.answer.text


async def test_seed_only_discovery_uses_seed_text_without_filtering_to_seed(
    tmp_path: Path,
) -> None:
    """Use seed context for discovery but never return the seed as its own match."""
    database_path = tmp_path / "completion.db"
    _create_corpus(database_path)
    embedding_service = FixedEmbeddingService()
    service, retriever = _completion_service(
        database_path,
        MetadataFilterExtraction(seed_document_references=("seed-speech",)),
        embedding_service,
    )

    try:
        run = await service.completion("Find speeches similar to seed-speech.", limit=5)
    finally:
        retriever.close()

    assert run.answer is not None
    cited_documents = {citation.source_document_id for citation in run.answer.citations}
    assert "alice-speech" in cited_documents
    assert "seed-speech" not in cited_documents
    assert embedding_service.text is not None
    assert "Climate transitions should protect workers." in embedding_service.text


async def test_similar_topic_opposition_is_not_returned_as_a_similar_claim(
    tmp_path: Path,
) -> None:
    """Abstain when a scoped candidate shares the topic but opposes the seed claim."""
    database_path = tmp_path / "completion.db"
    _create_corpus(database_path)
    embedding_service = FixedEmbeddingService()
    generator = SimilarityAssessmentGenerator()
    service, retriever = _completion_service(
        database_path,
        MetadataFilterExtraction(
            speaker_names=("Carol",),
            seed_document_references=("seed-speech",),
        ),
        embedding_service,
        generator,
    )

    try:
        run = await service.completion(
            "Does Carol make a similar climate claim to seed-speech?",
            limit=5,
        )
    finally:
        retriever.close()

    assert run.answer is not None
    assert run.answer.abstained
    assert run.answer.citations == ()
    assert run.answer.abstention_reason is not None
    assert "opposing position" in run.answer.abstention_reason
    assert "Seed reference context" in generator.question
    assert "Climate transitions should protect workers." in generator.question
    assert [chunk.source_document_id for chunk in generator.evidence] == ["contrary-speech"]


async def test_mixed_speaker_scope_and_seed_keep_their_independent_roles(
    tmp_path: Path,
) -> None:
    """Find Alice's evidence using Bob's speech as context, not as candidate scope."""
    database_path = tmp_path / "completion.db"
    _create_corpus(database_path)
    embedding_service = FixedEmbeddingService()
    service, retriever = _completion_service(
        database_path,
        MetadataFilterExtraction(
            speaker_names=("Alice",),
            seed_document_references=("seed-speech",),
        ),
        embedding_service,
    )

    try:
        run = await service.completion(
            "Does Alice discuss a similar issue to seed-speech?",
            limit=5,
        )
    finally:
        retriever.close()

    assert run.answer is not None
    assert [citation.source_document_id for citation in run.answer.citations] == ["alice-speech"]
    assert embedding_service.text is not None
    assert "Climate transitions should protect workers." in embedding_service.text


async def test_comparison_retrieves_and_cites_each_subject_in_its_own_lane(
    tmp_path: Path,
) -> None:
    """Retrieve each comparison subject independently before applying its result limit."""
    database_path = tmp_path / "completion.db"
    _create_corpus(database_path)
    generator = LaneAwareAnswerGenerator()
    retriever = SQLiteHybridRetriever(database_path)
    service = RagCompletionService(
        retriever=retriever,
        embedding_service=FixedEmbeddingService(),
        synthesizer=AnswerSynthesizer(generator),
        metadata_filter_extractor=ControlledPlanInterpreter(
            MetadataFilterExtraction(
                evidence_lanes=(
                    EvidenceLaneExtraction(name="Alice", speaker_names=("Alice",)),
                    EvidenceLaneExtraction(name="Bob", speaker_names=("Bob",)),
                ),
            ),
        ),
        resolver_manager=ResolverManager(
            {
                "MongoTalkerNameResolver": ComparisonSpeakerResolver(),
                "MongoBillNameResolver": StubEmptyResolver(),
            },
        ),
    )

    try:
        run = await service.completion("Compare Alice and Bob on climate policy.", limit=1)
    finally:
        retriever.close()

    assert run.answer is not None
    assert {citation.source_document_id for citation in run.answer.citations} == {
        "alice-speech",
        "seed-speech",
    }
    evidence_lanes = {
        chunk.chunk_id: tuple(lane.name for lane in chunk.lane_contexts)
        for chunk in generator.evidence
        if isinstance(chunk, LaneEvidenceChunk)
    }
    assert evidence_lanes == {
        "alice-chunk": ("Alice",),
        "seed-chunk": ("Bob",),
    }
    assert "lane `Alice`" in run.answer.text
    assert "lane `Bob`" in run.answer.text
    assert "Alice: evidence retrieved" in generator.question
    assert "Bob: evidence retrieved" in generator.question


async def test_chronology_keeps_period_dates_and_sources_with_each_lane(
    tmp_path: Path,
) -> None:
    """Retrieve chronology periods independently and retain each source date."""
    database_path = tmp_path / "completion.db"
    _create_corpus(database_path)
    connection = sqlite3.connect(database_path)
    connection.execute(
        """
        UPDATE document_chunks
        SET source_document_id = 'hansard_2020-03-10_hor_main_0',
            published_at = '2020-03-10'
        WHERE chunk_id = 'seed-chunk'
        """,
    )
    connection.execute(
        """
        UPDATE document_chunks
        SET source_document_id = 'hansard_2025-02-12_hor_main_0',
            published_at = '2025-02-12'
        WHERE chunk_id = 'alice-chunk'
        """,
    )
    connection.execute(
        """
        UPDATE document_chunks
        SET published_at = '2035-02-12'
        WHERE chunk_id IN ('other-chunk', 'contrary-chunk')
        """,
    )
    connection.commit()
    connection.close()

    generator = LaneAwareAnswerGenerator()
    retriever = SQLiteHybridRetriever(database_path)
    service = RagCompletionService(
        retriever=retriever,
        embedding_service=FixedEmbeddingService(),
        synthesizer=AnswerSynthesizer(generator),
        metadata_filter_extractor=ControlledPlanInterpreter(
            MetadataFilterExtraction(
                evidence_lanes=(
                    EvidenceLaneExtraction(
                        name="Earlier period",
                        date_from=date(2020, 1, 1),
                        date_to=date(2020, 12, 31),
                    ),
                    EvidenceLaneExtraction(
                        name="Later period",
                        date_from=date(2025, 1, 1),
                        date_to=date(2025, 12, 31),
                    ),
                ),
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
        run = await service.completion("Trace the climate transition over time.", limit=1)
    finally:
        retriever.close()

    assert run.answer is not None
    citations = {citation.source_document_id: citation for citation in run.answer.citations}
    assert citations["hansard_2020-03-10_hor_main_0"].date == "2020-03-10"
    assert citations["hansard_2025-02-12_hor_main_0"].date == "2025-02-12"
    assert citations["hansard_2020-03-10_hor_main_0"].evidence_lanes[0].name == "Earlier period"
    assert citations["hansard_2025-02-12_hor_main_0"].evidence_lanes[0].name == "Later period"
    assert "lane `Earlier period` (2020-01-01 to 2020-12-31)" in run.answer.text
    assert "lane `Later period` (2025-01-01 to 2025-12-31)" in run.answer.text
    assert "Earlier period: evidence retrieved" in generator.question
    assert "Later period: evidence retrieved" in generator.question


async def test_empty_lane_is_disclosed_without_reusing_another_lanes_evidence(
    tmp_path: Path,
) -> None:
    """Keep a valid but empty period visible instead of borrowing another period's evidence."""
    database_path = tmp_path / "completion.db"
    _create_corpus(database_path)
    generator = LaneAwareAnswerGenerator()
    retriever = SQLiteHybridRetriever(database_path)
    service = RagCompletionService(
        retriever=retriever,
        embedding_service=FixedEmbeddingService(),
        synthesizer=AnswerSynthesizer(generator),
        metadata_filter_extractor=ControlledPlanInterpreter(
            MetadataFilterExtraction(
                evidence_lanes=(
                    EvidenceLaneExtraction(
                        name="Earlier period",
                        date_from=date(2025, 1, 1),
                        date_to=date(2025, 12, 31),
                    ),
                    EvidenceLaneExtraction(
                        name="Later period",
                        date_from=date(2035, 1, 1),
                        date_to=date(2035, 12, 31),
                    ),
                ),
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
        run = await service.completion("Trace the climate transition over time.", limit=1)
    finally:
        retriever.close()

    assert run.answer is not None
    assert "No evidence was retrieved for: Later period." in run.answer.text
    assert "Later period: no evidence retrieved" in generator.question
    assert all(
        lane.name != "Later period"
        for citation in run.answer.citations
        for lane in citation.evidence_lanes
    )
    assert all(
        lane.name == "Earlier period"
        for citation in run.answer.citations
        for lane in citation.evidence_lanes
    )


async def test_ambiguous_source_reference_clarifies_without_searching(
    tmp_path: Path,
) -> None:
    """Ask for more detail when a title maps to multiple indexed source documents."""
    database_path = tmp_path / "completion.db"
    _create_corpus(database_path)
    service, retriever = _completion_service(
        database_path,
        MetadataFilterExtraction(seed_document_references=("Repeated debate",)),
        FixedEmbeddingService(),
    )

    try:
        run = await service.completion("Find evidence similar to Repeated debate.")
    finally:
        retriever.close()

    assert run.answer is None
    assert run.evidence_count == 0
    assert run.clarification_required
    assert "multiple Hansard speeches" in (run.clarification_question or "")


async def test_unknown_source_reference_clarifies_without_broadening(
    tmp_path: Path,
) -> None:
    """Do not search broadly when an exact speech reference is absent from the corpus."""
    database_path = tmp_path / "completion.db"
    _create_corpus(database_path)
    service, retriever = _completion_service(
        database_path,
        MetadataFilterExtraction(source_document_references=("missing-speech",)),
        FixedEmbeddingService(),
    )

    try:
        run = await service.completion("What did the speaker say in missing-speech?")
    finally:
        retriever.close()

    assert run.answer is None
    assert run.evidence_count == 0
    assert run.clarification_required
    assert "couldn't find the Hansard speech" in (run.clarification_question or "")


async def test_interpreter_ambiguity_returns_clarification_before_retrieval(
    tmp_path: Path,
) -> None:
    """Preserve a plan interpreter's ambiguity outcome instead of choosing a role."""
    database_path = tmp_path / "completion.db"
    _create_corpus(database_path)
    service, retriever = _completion_service(
        database_path,
        MetadataFilterExtraction(
            clarification_question="Should this speech be an exact scope or a seed?",
        ),
        FixedEmbeddingService(),
    )

    try:
        run = await service.completion("What is similar to this speech?")
    finally:
        retriever.close()

    assert run.answer is None
    assert run.evidence_count == 0
    assert run.clarification_question == "Should this speech be an exact scope or a seed?"
