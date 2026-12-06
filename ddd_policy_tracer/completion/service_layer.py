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
class RetrievedCompletion:
    """Pair ranked evidence with the exact resolved constraints used to find it."""

    evidence: Sequence[RetrievedChunk]
    applied_filters: AppliedMetadataFilters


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
        result = await self._retrieve(question, limit=limit)
        return result.evidence

    async def _retrieve(
        self,
        question: str,
        *,
        limit: int = 10,
        context: MetadataFilterContext | None = None,
    ) -> RetrievedCompletion:
        """Resolve constraints, retrieve evidence, and retain the applied filter labels."""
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
        seed_contexts: tuple[SeedDocumentContext, ...] = ()
        if seed_source_document_ids:
            seed_texts = await asyncio.to_thread(
                self._retriever.source_document_texts,
                seed_source_document_ids,
            )
            missing_seed_ids = set(seed_source_document_ids) - seed_texts.keys()
            if missing_seed_ids:
                missing = ", ".join(sorted(missing_seed_ids))
                raise ClarificationRequiredError(
                    f"I couldn't retrieve the requested seed speech {missing}. "
                    "Could you choose another speech?",
                )
            seed_contexts = tuple(
                SeedDocumentContext(
                    source_document_id=source_document_id,
                    text=seed_texts[source_document_id],
                )
                for source_document_id in seed_source_document_ids
            )
        plan = RetrievalPlan(
            question=question,
            exact_match=filters,
            seed_contexts=seed_contexts,
        )
        logger.info(f"Validated retrieval plan for query '{question}': {plan}")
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
        )
        logger.info(f"Retrieved {len(evidence)} evidence passages")
        logger.debug(f"Evidence passages: {evidence}")
        return RetrievedCompletion(evidence=evidence, applied_filters=applied_filters)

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
            retrieved = await self._retrieve(question, limit=limit, context=context)
        except (ClarificationRequiredError, UnsupportedFilterError) as exc:
            return self._clarification_run(
                str(exc),
            )
        evidence = retrieved.evidence
        logger.info(f"Retrieved {len(evidence)} evidence passages for query '{question}'")
        answer = await asyncio.to_thread(
            self._synthesizer.synthesize,
            question=question,
            evidence=evidence,
        )
        logger.info(f"Answer generated for query '{question}': {answer}")
        return CompletionRun(
            answer=answer,
            evidence_count=len(evidence),
            applied_filters=retrieved.applied_filters,
        )

    @staticmethod
    def _clarification_run(question: str) -> CompletionRun:
        """Create a clarification result without embedding, retrieval, or generation."""
        return CompletionRun(
            answer=None,
            evidence_count=0,
            clarification_question=question,
        )
