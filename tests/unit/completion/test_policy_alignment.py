"""Verify policy alignment uses separately retrieved, cited evidence lanes."""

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
from ddd_policy_tracer.completion.filtering.resolvers.speaker_name_resolver import (
    AbstractSpeakerNameResolver,
    SpeakerResolution,
)
from ddd_policy_tracer.completion.retrieval.sqlite_retrieval import SQLiteHybridRetriever
from ddd_policy_tracer.completion.service_layer import RagCompletionService
from ddd_policy_tracer.completion.synthesis.answer_synthesizer import AnswerSynthesizer
from ddd_policy_tracer.completion.synthesis.generators.base_generator import AbstractAnswerGenerator
from ddd_policy_tracer.completion.synthesis.models import AnswerClaim, AnswerDraft, EvidenceChunk

_MEMBER_POSITION = "I support a national carbon price to reduce emissions."
_RECOMMENDATIONS = {
    "not-supportive": (
        "Recommendation: fund household solar grants to reduce emissions, "
        "without introducing a national carbon price."
    ),
    "supportive": (
        "Recommendation: introduce a national carbon price to reduce emissions."
    ),
}


class FixedEmbeddingService:
    """Return one deterministic vector while recording each separate search."""

    def __init__(self) -> None:
        """Prepare to retain the query text for both evidence lanes."""
        self.queries: list[str] = []

    def embed_one(
        self,
        text: str,
        prompt_name: Literal["query", "document"] = "document",
        return_tensor: bool = False,
    ) -> list[float] | Tensor:
        """Record a retrieval request and return its stable vector."""
        self.queries.append(text)
        return [0.0, 1.0, 0.0]


class ControlledPlanInterpreter(AbstractMetadataFilterExtractor):
    """Identify the member and organization requested by a policy question."""

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
    ) -> MetadataFilterExtraction:
        """Return the deterministic two-sided evidence plan."""
        return MetadataFilterExtraction(
            speaker_names=("Senator Lee",),
            organization_names=("Australia Institute",),
        )


class FixedSpeakerResolver(AbstractSpeakerNameResolver):
    """Resolve the member to the indexed parliamentary identity."""

    async def resolve(self, speaker_names: Sequence[str]) -> SpeakerResolution:
        """Return the prepared member identity when a speaker was requested."""
        return SpeakerResolution(talker_ids=("talker-lee",) if speaker_names else ())


class PolicyAlignmentGenerator(AbstractAnswerGenerator):
    """Assess recommendation substance and cite evidence from each available side."""

    def __init__(self) -> None:
        """Prepare to capture the evidence and guidance received at completion."""
        self.question = ""
        self.evidence: Sequence[EvidenceChunk] = ()

    def generate(self, question: str, evidence: Sequence[EvidenceChunk]) -> AnswerDraft:
        """Distinguish a shared topic from an action that advances the member's position."""
        self.question = question
        self.evidence = evidence
        member = next(chunk for chunk in evidence if chunk.source_id == "hansard")
        recommendation = next(
            chunk for chunk in evidence if chunk.source_id == "australia_institute"
        )
        advances_position = "introduce a national carbon price" in recommendation.chunk_text
        relationship = (
            "advances" if advances_position else "does not advance"
        )
        return AnswerDraft(
            claims=(
                AnswerClaim(
                    text=(
                        f"The recommendation {relationship} the member's support "
                        "for a national carbon price."
                    ),
                    evidence_chunk_ids=(member.chunk_id, recommendation.chunk_id),
                ),
            ),
        )


class MissingRecommendationGenerator(AbstractAnswerGenerator):
    """Report a missing recommendation while retaining the member-side citation."""

    def __init__(self) -> None:
        """Prepare to retain the evidence-lane context for the missing-data case."""
        self.question = ""
        self.evidence: Sequence[EvidenceChunk] = ()

    def generate(self, question: str, evidence: Sequence[EvidenceChunk]) -> AnswerDraft:
        """State that the member's position is known but alignment cannot be assessed."""
        self.question = question
        self.evidence = evidence
        member = next(chunk for chunk in evidence if chunk.source_id == "hansard")
        return AnswerDraft(
            claims=(
                AnswerClaim(
                    text=(
                        "The member supports a national carbon price, but no indexed "
                        "organization recommendation was retrieved, so alignment cannot "
                        "be assessed."
                    ),
                    evidence_chunk_ids=(member.chunk_id,),
                ),
            ),
        )


def _create_corpus(path: Path, recommendation: str) -> None:
    """Index one member position and recommendation evidence from two publishers."""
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
    documents = (
        ("member-position", "hansard", "lee-speech", _MEMBER_POSITION, "Senator Lee", "talker-lee"),
        (
            "org-recommendation",
            "australia_institute",
            "carbon-recommendations",
            recommendation,
            None,
            None,
        ),
        (
            "other-org-recommendation",
            "lowy_institute",
            "lowy-carbon-recommendations",
            "Recommendation: introduce a national carbon price.",
            None,
            None,
        ),
    )
    for chunk_id, source_id, document_id, text, speaker, talker_id in documents:
        connection.execute(
            """
            INSERT INTO document_chunks (
                chunk_id, source_id, source_document_id, chunk_index,
                start_char, end_char, chunk_text, metadata, published_at,
                speaker_name, talker_id, bill_ids, debate_titles
            ) VALUES (?, ?, ?, 0, 0, ?, ?, ?, '2025-02-12', ?, ?, '[]', '[]')
            """,
            (
                chunk_id,
                source_id,
                document_id,
                len(text),
                text,
                json.dumps(
                    {"doc_metadata": {"talker": {"name": speaker}}}
                    if speaker
                    else {},
                ),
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


def _create_empty_corpus(path: Path) -> None:
    """Create an indexed corpus with no policy evidence."""
    _create_corpus(path, "")
    connection = sqlite3.connect(path)
    connection.execute("DELETE FROM document_chunks")
    connection.commit()
    connection.close()


def _remove_organization_evidence(path: Path) -> None:
    """Keep member evidence indexed while removing all organization publications."""
    connection = sqlite3.connect(path)
    connection.execute("DELETE FROM document_chunks WHERE source_id != 'hansard'")
    connection.commit()
    connection.close()


def _completion_service(
    database_path: Path,
    embedding_service: FixedEmbeddingService,
    generator: AbstractAnswerGenerator,
) -> tuple[RagCompletionService, SQLiteHybridRetriever]:
    """Wire production planning, retrieval, and citation behavior around fakes."""
    retriever = SQLiteHybridRetriever(database_path)
    service = RagCompletionService(
        retriever=retriever,
        embedding_service=embedding_service,
        synthesizer=AnswerSynthesizer(generator),
        metadata_filter_extractor=ControlledPlanInterpreter(),
        speaker_name_resolver=FixedSpeakerResolver(),
    )
    return service, retriever


async def test_missing_organization_recommendation_is_reported_with_member_citation(
    tmp_path: Path,
) -> None:
    """Cite the available member position and disclose the absent indexed recommendation."""
    database_path = tmp_path / "member-only-corpus.db"
    _create_corpus(database_path, _RECOMMENDATIONS["not-supportive"])
    _remove_organization_evidence(database_path)
    generator = MissingRecommendationGenerator()
    service, retriever = _completion_service(
        database_path,
        FixedEmbeddingService(),
        generator,
    )

    try:
        run = await service.completion(
            "Does the Australia Institute recommendation advance Senator Lee's position "
            "on a national carbon price?",
        )
    finally:
        retriever.close()

    assert run.answer is not None
    assert not run.answer.abstained
    assert "no indexed organization recommendation" in run.answer.text.lower()
    assert [citation.source_document_id for citation in run.answer.citations] == ["lee-speech"]
    assert "Missing indexed evidence" in generator.question
    assert "indexed organization-recommendation evidence" in generator.question
    assert {chunk.source_id for chunk in generator.evidence} == {"hansard"}


async def test_relevant_but_non_supportive_recommendation_is_not_called_aligned(
    tmp_path: Path,
) -> None:
    """Cite both lanes while distinguishing shared climate topic from policy support."""
    database_path = tmp_path / "policy-alignment.db"
    _create_corpus(database_path, _RECOMMENDATIONS["not-supportive"])
    embedding_service = FixedEmbeddingService()
    generator = PolicyAlignmentGenerator()
    service, retriever = _completion_service(database_path, embedding_service, generator)

    try:
        run = await service.completion(
            "Does the Australia Institute recommendation advance Senator Lee's position "
            "on a national carbon price?",
        )
    finally:
        retriever.close()

    assert run.answer is not None
    assert not run.answer.abstained
    assert "does not advance" in run.answer.text
    assert {citation.source_document_id for citation in run.answer.citations} == {
        "lee-speech",
        "carbon-recommendations",
    }
    assert {chunk.source_id for chunk in generator.evidence} == {
        "hansard",
        "australia_institute",
    }
    assert "lowy_institute" not in {chunk.source_id for chunk in generator.evidence}
    assert len(embedding_service.queries) == 2
    assert "shared topic words alone are not support" in generator.question.lower()


async def test_recommendation_that_advances_position_is_cited_with_member_position(
    tmp_path: Path,
) -> None:
    """Recognize concrete policy advancement and retain provenance from both sides."""
    database_path = tmp_path / "policy-alignment.db"
    _create_corpus(database_path, _RECOMMENDATIONS["supportive"])
    generator = PolicyAlignmentGenerator()
    service, retriever = _completion_service(
        database_path,
        FixedEmbeddingService(),
        generator,
    )

    try:
        run = await service.completion(
            "Does the Australia Institute recommendation advance Senator Lee's position "
            "on a national carbon price?",
        )
    finally:
        retriever.close()

    assert run.answer is not None
    assert not run.answer.abstained
    assert "recommendation advances" in run.answer.text
    assert {citation.source_document_id for citation in run.answer.citations} == {
        "lee-speech",
        "carbon-recommendations",
    }


async def test_missing_policy_evidence_reports_gap_without_inventing_a_recommendation(
    tmp_path: Path,
) -> None:
    """Report absent indexed evidence rather than synthesizing an unsupported alignment."""
    database_path = tmp_path / "empty-policy-corpus.db"
    _create_empty_corpus(database_path)
    generator = PolicyAlignmentGenerator()
    service, retriever = _completion_service(
        database_path,
        FixedEmbeddingService(),
        generator,
    )

    try:
        run = await service.completion(
            "Does the Australia Institute recommendation advance Senator Lee's position "
            "on a national carbon price?",
        )
    finally:
        retriever.close()

    assert run.answer is not None
    assert run.answer.abstained
    assert run.answer.citations == ()
    assert run.answer.abstention_reason is not None
    assert "member's position" in run.answer.abstention_reason
    assert "recommendation from the organization" in run.answer.abstention_reason
    assert generator.evidence == ()
