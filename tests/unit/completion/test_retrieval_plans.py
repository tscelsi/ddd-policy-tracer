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
from ddd_policy_tracer.completion.filtering.metadata_filters import MetadataFilterExtraction
from ddd_policy_tracer.completion.filtering.resolvers.speaker_name_resolver import (
    AbstractSpeakerNameResolver,
    SpeakerResolution,
)
from ddd_policy_tracer.completion.retrieval.sqlite_retrieval import SQLiteHybridRetriever
from ddd_policy_tracer.completion.service_layer import RagCompletionService
from ddd_policy_tracer.completion.synthesis.answer_synthesizer import AnswerSynthesizer
from ddd_policy_tracer.completion.synthesis.generators.base_generator import AbstractAnswerGenerator
from ddd_policy_tracer.completion.synthesis.models import AnswerClaim, AnswerDraft, EvidenceChunk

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
    ) -> MetadataFilterExtraction:
        """Return the configured structured interpretation without a model call."""
        return self.result


class FixedSpeakerResolver(AbstractSpeakerNameResolver):
    """Resolve the test speaker name to its stable corpus identity."""

    async def resolve(self, speaker_names: Sequence[str]) -> SpeakerResolution:
        """Return only the prepared identity for a requested speaker."""
        identities = {"Alice": "talker-alice", "Carol": "talker-carol"}
        return SpeakerResolution(
            talker_ids=tuple(identities[name] for name in speaker_names if name in identities),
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


class SimilarityAssessmentGenerator:
    """Assess candidate claims against the seed context without using a live model."""

    def __init__(self) -> None:
        """Prepare to record the comparison evidence supplied by the use case."""
        self.question = ""
        self.evidence: Sequence[EvidenceChunk] = ()

    def generate(
        self,
        question: str,
        evidence: Sequence[EvidenceChunk],
    ) -> AnswerDraft:
        """Abstain when topical overlap masks a materially opposing claim."""
        self.question = question
        self.evidence = evidence
        if (
            "Seed reference context" in question
            and "protect workers" in question.lower()
            and any("cannot protect workers" in chunk.chunk_text.lower() for chunk in evidence)
        ):
            return AnswerDraft(
                abstained=True,
                abstention_reason=(
                    "The candidate shares the climate topic but takes an opposing position."
                ),
            )
        return CitingRetrievedEvidenceGenerator().generate(question, evidence)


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
            speech_part_type TEXT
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
        speaker_name_resolver=FixedSpeakerResolver(),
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
