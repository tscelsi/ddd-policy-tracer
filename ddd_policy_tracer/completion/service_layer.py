"""Orchestrate filter extraction, parliamentary retrieval, and grounded answers."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from ddd_policy_tracer.completion.filtering.metadata_filter_extractor import (
    AbstractMetadataFilterExtractor,
)
from ddd_policy_tracer.completion.filtering.metadata_filters import (
    AppliedFilterValue,
    AppliedMetadataFilters,
    MetadataFilter,
    MetadataFilterContext,
)
from ddd_policy_tracer.completion.filtering.resolvers.bill_name_resolver import (
    AbstractBillNameResolver,
)
from ddd_policy_tracer.completion.filtering.resolvers.speaker_name_resolver import (
    AbstractSpeakerNameResolver,
)
from ddd_policy_tracer.completion.retrieval.plans import (
    RetrievalPlan,
    SeedDocumentContext,
)
from ddd_policy_tracer.completion.retrieval.service_layer import (
    HybridChunkRetriever,
    QueryEmbedder,
    RetrievedChunk,
    embed_query,
)
from ddd_policy_tracer.completion.synthesis.answer_synthesizer import (
    AnswerSynthesizer,
)
from ddd_policy_tracer.completion.synthesis.models import SynthesizedAnswer
from ddd_policy_tracer.utils.logger import get_logger

logger = get_logger(__name__)

_CANBERRA = ZoneInfo("Australia/Canberra")
_ORGANIZATION_SOURCES = {
    "australia institute": "australia_institute",
    "lowy institute": "lowy_institute",
}


class UnsupportedFilterError(ValueError):
    """Raise when a user-specified filter cannot be applied to the Hansard corpus."""

    pass


class ClarificationRequiredError(ValueError):
    """Raise when a user-specified filter cannot be resolved without clarification."""

    pass


@dataclass(frozen=True)
class CompletionRun:
    """Return a synthesized answer or a clarification with stage timings."""

    answer: SynthesizedAnswer | None
    evidence_count: int
    clarification_question: str | None = None
    applied_filters: AppliedMetadataFilters | None = None

    @property
    def clarification_required(self) -> bool:
        """Report whether metadata constraints require user clarification."""
        return self.clarification_question is not None


@dataclass(frozen=True)
class _CompletionEvidence:
    """Keep retrieved passages with the context and citation rules for synthesis."""

    chunks: Sequence[RetrievedChunk]
    seed_context: str | None = None
    evidence_context: str | None = None
    required_evidence_groups: tuple[frozenset[str], ...] = ()
    no_evidence_reason: str | None = None


class RagCompletionService:
    """Run metadata filtering before hybrid evidence retrieval and synthesis."""

    def __init__(
        self,
        *,
        retriever: HybridChunkRetriever,
        embedding_service: QueryEmbedder,
        synthesizer: AnswerSynthesizer,
        metadata_filter_extractor: AbstractMetadataFilterExtractor,
        speaker_name_resolver: AbstractSpeakerNameResolver,
        bill_name_resolver: AbstractBillNameResolver | None = None,
    ) -> None:
        """Accept reusable ports for extraction, speaker resolution, retrieval, and answers."""
        self._retriever = retriever
        self._embedding_service = embedding_service
        self._synthesizer = synthesizer
        self._metadata_filter_extractor = metadata_filter_extractor
        self._speaker_name_resolver = speaker_name_resolver
        self._bill_name_resolver = bill_name_resolver

    async def retrieve(
        self,
        question: str,
        *,
        limit: int = 10,
    ) -> Sequence[RetrievedChunk]:
        """Return the ranked evidence for a question."""
        evidence = await self._retrieve_with_context(question, limit=limit)
        return evidence.chunks

    async def _retrieve_with_context(
        self,
        question: str,
        *,
        limit: int,
    ) -> _CompletionEvidence:
        """Find candidate evidence and retain relevant seed claims for synthesis."""
        reference_date = datetime.now(_CANBERRA).date()
        # Extract metadata constraints from the question, or raise if clarification is needed.
        logger.info(f"Extracting metadata filters for query '{question}'")
        if context is None:
            extraction = await asyncio.to_thread(
                self._metadata_filter_extractor.extract,
                question,
                reference_date=reference_date,
            )
        else:
            extraction = await asyncio.to_thread(
                self._metadata_filter_extractor.extract,
                question,
                reference_date=reference_date,
                context=context,
            )
        if extraction.clarification_question is not None:
            raise ClarificationRequiredError(extraction.clarification_question)
        if extraction.unsupported_filters:
            unsupported = ", ".join(extraction.unsupported_filters)
            raise UnsupportedFilterError(
                "I cannot safely apply the requested constraint(s) "
                f"{unsupported} to the indexed Hansard evidence. Could you rephrase your request?",
            )
        # Resolve speaker names to talker IDs for filtering, or raise if clarification is needed.
        logger.info(f"Resolving speaker names for query '{question}': {extraction.speaker_names}")
        speaker_resolution = await self._speaker_name_resolver.resolve(
            extraction.speaker_names,
        )
        if speaker_resolution.clarification_question is not None:
            raise ClarificationRequiredError(speaker_resolution.clarification_question)
        if extraction.speaker_names and not speaker_resolution.talker_ids:
            raise RuntimeError(
                "Speaker resolver returned no IDs or clarification for requested names.",
            )
        # Resolve bill names to bill IDs for filtering, or raise if clarification is needed.
        logger.info(f"Resolving bill names for query '{question}': {extraction.bill_names}")
        bill_ids: tuple[str, ...] = ()
        if extraction.bill_names:
            if self._bill_name_resolver is None:
                raise UnsupportedFilterError(
                    "Bill references cannot be resolved by the configured completion service.",
                )
            bill_resolution = await self._bill_name_resolver.resolve(
                extraction.bill_names,
            )
            if bill_resolution.clarification_question is not None:
                raise ClarificationRequiredError(bill_resolution.clarification_question)
            if not bill_resolution.bill_ids:
                raise RuntimeError(
                    "Bill resolver returned no IDs or clarification for requested names.",
                )
            bill_ids = bill_resolution.bill_ids

        document_references = tuple(
            dict.fromkeys(
                (*extraction.source_document_references, *extraction.seed_document_references),
            ),
        )
        document_ids_by_reference: dict[str, tuple[str, ...]] = {}
        if document_references:
            document_ids_by_reference = await asyncio.to_thread(
                self._retriever.resolve_source_document_references,
                document_references,
            )
        for reference in document_references:
            matches = document_ids_by_reference.get(reference, ())
            if not matches:
                raise ClarificationRequiredError(
                    f"I couldn't find the Hansard speech “{reference}”. "
                    "Could you provide a more specific speech identifier?",
                )
            if len(matches) > 1:
                raise ClarificationRequiredError(
                    f"I found multiple Hansard speeches matching “{reference}”. "
                    "Could you provide a date or other identifying detail?",
                )

        source_document_ids = tuple(
            dict.fromkeys(
                source_document_id
                for reference in extraction.source_document_references
                for source_document_id in document_ids_by_reference[reference]
            ),
        )
        seed_source_document_ids = tuple(
            dict.fromkeys(
                document_ids_by_reference[reference][0]
                for reference in extraction.seed_document_references
            ),
        )
        filters = MetadataFilter(
            talker_ids=speaker_resolution.talker_ids,
            date_from=extraction.date_from,
            date_to=extraction.date_to,
            bill_ids=bill_ids,
            source_document_ids=source_document_ids,
        )
        if extraction.organization_names:
            if not extraction.speaker_names:
                raise ClarificationRequiredError(
                    "Which member's position should I compare with the organization's "
                    "recommendation?",
                )
            return await self._retrieve_policy_alignment(
                question=question,
                filters=filters,
                speaker_names=extraction.speaker_names,
                organization_names=extraction.organization_names,
                limit=limit,
            )
        seed_contexts: tuple[SeedDocumentContext, ...] = ()
        if seed_source_document_ids:
            seed_query_embedding = await asyncio.to_thread(
                embed_query,
                question,
                embedding_service=self._embedding_service,
            )
            relevant_seed_evidence = await asyncio.to_thread(
                self._retriever.search_hybrid,
                query=question,
                query_embedding=seed_query_embedding,
                limit=min(limit, 5),
                filters=MetadataFilter(source_document_ids=seed_source_document_ids),
            )
            seed_chunks_by_document: dict[str, list[str]] = {}
            for chunk in relevant_seed_evidence:
                seed_chunks_by_document.setdefault(chunk.source_document_id, []).append(
                    chunk.chunk_text,
                )
            seed_contexts = tuple(
                SeedDocumentContext(
                    source_document_id=source_document_id,
                    text="\n".join(seed_chunks_by_document[source_document_id]),
                )
                for source_document_id in seed_source_document_ids
                if source_document_id in seed_chunks_by_document
            )
        plan = RetrievalPlan(
            question=question,
            exact_match=filters,
            seed_contexts=seed_contexts,
        )
        logger.info(f"Validated retrieval plan for query '{question}': {plan}")
        if seed_source_document_ids and not seed_contexts:
            evidence: Sequence[RetrievedChunk] = ()
        else:
            query_embedding = await asyncio.to_thread(
                embed_query,
                plan.retrieval_query,
                embedding_service=self._embedding_service,
            )
            logger.info("Query embedding generated")
            logger.info(f"Searching hybrid evidence for query '{question}'")
            evidence = await asyncio.to_thread(
                self._retriever.search_hybrid,
                query=plan.retrieval_query,
                query_embedding=query_embedding,
                limit=limit,
                filters=plan.exact_match,
                exclude_source_document_ids=seed_source_document_ids,
            )
        logger.info(f"Retrieved {len(evidence)} evidence passages")
        logger.debug(f"Evidence passages: {evidence}")
        comparison_context = (
            "\n\n".join(
                f"Seed speech {context.source_document_id}:\n{context.text}"
                for context in seed_contexts
            )
            if seed_contexts
            else None
        )
        return _CompletionEvidence(
            chunks=evidence,
            seed_context=comparison_context,
        )

    async def _retrieve_policy_alignment(
        self,
        *,
        question: str,
        filters: MetadataFilter,
        speaker_names: Sequence[str],
        organization_names: Sequence[str],
        limit: int,
    ) -> _CompletionEvidence:
        """Retrieve member positions and indexed organization recommendations separately."""
        member_filter = MetadataFilter(
            talker_ids=filters.talker_ids,
            source_ids=("hansard",),
            date_from=filters.date_from,
            date_to=filters.date_to,
            bill_ids=filters.bill_ids,
            source_document_ids=filters.source_document_ids,
        )
        organization_source_ids = tuple(
            dict.fromkeys(
                source_id
                for name in organization_names
                if (
                    source_id := _ORGANIZATION_SOURCES.get(
                        _normalize_organization_name(name),
                    )
                )
            ),
        )
        member_query = f"{question}\nMember position: {'; '.join(speaker_names)}"
        organization_query = (
            f"{question}\nOrganization recommendation: {'; '.join(organization_names)}"
        )

        member_embedding, organization_embedding = await asyncio.gather(
            asyncio.to_thread(
                embed_query,
                member_query,
                embedding_service=self._embedding_service,
            ),
            asyncio.to_thread(
                embed_query,
                organization_query,
                embedding_service=self._embedding_service,
            ),
        )
        member_evidence, organization_evidence = await asyncio.gather(
            asyncio.to_thread(
                self._retriever.search_hybrid,
                query=member_query,
                query_embedding=member_embedding,
                limit=limit,
                filters=member_filter,
            ),
            asyncio.to_thread(
                self._retriever.search_hybrid,
                query=organization_query,
                query_embedding=organization_embedding,
                limit=limit,
                filters=MetadataFilter(source_ids=organization_source_ids),
            )
            if organization_source_ids
            else asyncio.sleep(0, result=()),
        )
        combined_evidence = (*member_evidence, *organization_evidence)
        missing_lanes: list[str] = []
        if not member_evidence:
            missing_lanes.append("member-position evidence")
        if not organization_evidence:
            missing_lanes.append("indexed organization-recommendation evidence")
        if organization_names and not organization_source_ids:
            missing_lanes.append(
                f"an indexed source for {', '.join(organization_names)}",
            )

        member_chunk_ids = frozenset(chunk.chunk_id for chunk in member_evidence)
        organization_chunk_ids = frozenset(chunk.chunk_id for chunk in organization_evidence)
        required_evidence_groups = (
            (member_chunk_ids, organization_chunk_ids)
            if member_chunk_ids and organization_chunk_ids
            else ()
        )
        evidence_context = (
            "Compare the member-position lane with the organization's "
            "recommendation lane. Shared topic words alone are not support. "
            f"Member-position evidence chunk IDs: {', '.join(sorted(member_chunk_ids)) or 'none'}. "
            "Organization-recommendation evidence chunk IDs: "
            f"{', '.join(sorted(organization_chunk_ids)) or 'none'}. "
            + (
                "Missing indexed evidence: " + "; ".join(missing_lanes) + ". "
                "State the gap; do not infer the missing position or recommendation."
                if missing_lanes
                else "Cite evidence from both lanes when stating the relationship."
            )
        )
        no_evidence_reason = None
        if not combined_evidence:
            no_evidence_reason = (
                "No indexed evidence of the member's position was retrieved and no indexed "
                "recommendation from the organization was available for "
                f"{', '.join(organization_names)}; policy alignment cannot be assessed."
            )
        return _CompletionEvidence(
            chunks=combined_evidence,
            evidence_context=evidence_context,
            required_evidence_groups=required_evidence_groups,
            no_evidence_reason=no_evidence_reason,
        )

    async def completion(
        self,
        question: str,
        *,
        limit: int = 10,
        context: MetadataFilterContext | None = None,
    ) -> CompletionRun:
        """Extract constraints, clarify unresolved intent, and answer from filtered evidence."""
        logger.info(f"Generating completion for query '{question}'")
        try:
            evidence = await self._retrieve_with_context(
                question,
                limit=limit,
            )
        except (ClarificationRequiredError, UnsupportedFilterError) as exc:
            return self._clarification_run(
                str(exc),
            )
        logger.info(f"Retrieved {len(evidence.chunks)} evidence passages for query '{question}'")
        answer = await asyncio.to_thread(
            self._synthesizer.synthesize,
            question=question,
            evidence=evidence.chunks,
            seed_context=evidence.seed_context,
            evidence_context=evidence.evidence_context,
            required_evidence_groups=evidence.required_evidence_groups,
            no_evidence_reason=evidence.no_evidence_reason,
        )
        logger.info(f"Answer generated for query '{question}': {answer}")
        return CompletionRun(
            answer=answer,
            evidence_count=len(evidence.chunks),
        )

    @staticmethod
    def _clarification_run(question: str) -> CompletionRun:
        """Create a clarification result without embedding, retrieval, or generation."""
        return CompletionRun(
            answer=None,
            evidence_count=0,
            clarification_question=question,
        )


def _normalize_organization_name(name: str) -> str:
    """Normalize indexed organization names for exact source allow-list resolution."""
    return " ".join(name.casefold().replace("_", " ").replace("-", " ").split())
