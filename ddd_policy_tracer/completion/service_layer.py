"""Orchestrate filter extraction, parliamentary retrieval, and grounded answers."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime
from time import perf_counter
from zoneinfo import ZoneInfo

from ddd_policy_tracer.completion.filtering.metadata_filter_extractor import (
    AbstractMetadataFilterExtractor,
)
from ddd_policy_tracer.completion.filtering.metadata_filters import (
    AppliedFilterValue,
    AppliedMetadataFilters,
    EvidenceLaneExtraction,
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
    EvidenceLane,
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
from ddd_policy_tracer.completion.synthesis.models import (
    EvidenceChunk,
    EvidenceLaneContext,
    LaneEvidenceChunk,
    SynthesizedAnswer,
)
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
    stage_timings_ms: tuple[tuple[str, float], ...] = ()

    @property
    def clarification_required(self) -> bool:
        """Report whether metadata constraints require user clarification."""
        return self.clarification_question is not None


@dataclass(frozen=True)
class _CompletionEvidence:
    """Keep retrieved passages with the context and citation rules for synthesis."""

    chunks: Sequence[EvidenceChunk]
    lanes: tuple[EvidenceLane, ...]
    missing_lanes: tuple[str, ...]
    applied_filters: AppliedMetadataFilters
    stage_timings_ms: tuple[tuple[str, float], ...]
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
        evidence = await self._retrieve_with_lanes(question, limit=limit)
        return evidence.chunks

    async def _retrieve_with_lanes(
        self,
        question: str,
        *,
        limit: int = 10,
        context: MetadataFilterContext | None = None,
    ) -> _CompletionEvidence:
        """Return retrieved evidence with its validated plan and applied filter state."""
        stage_timings: dict[str, float] = {
            "metadata_filter": 0.0,
            "embedding": 0.0,
            "hybrid_retrieval": 0.0,
        }
        filter_started = perf_counter()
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
        canonical_bill_names: tuple[str, ...] = ()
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
            canonical_bill_names = bill_resolution.canonical_names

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
        applied_filters = AppliedMetadataFilters(
            date_from=extraction.date_from,
            date_to=extraction.date_to,
            speakers=_applied_filter_values(
                speaker_resolution.talker_ids,
                speaker_resolution.canonical_names,
                extraction.speaker_names,
            ),
            bills=_applied_filter_values(
                bill_ids,
                canonical_bill_names,
                extraction.bill_names,
            ),
        )
        _record_stage_timing(stage_timings, "metadata_filter", filter_started)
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
                applied_filters=applied_filters,
                stage_timings=stage_timings,
            )
        seed_contexts: tuple[SeedDocumentContext, ...] = ()
        if seed_source_document_ids:
            seed_query_embedding = await self._embed_query(
                question,
                stage_timings,
            )
            relevant_seed_evidence = await self._search_hybrid(
                stage_timings,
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
        lanes = await self._resolve_evidence_lanes(extraction.evidence_lanes, filters)
        plan = replace(plan, evidence_lanes=lanes)
        logger.info(f"Validated retrieval plan for query '{question}': {plan}")
        candidate_exclusions = tuple(
            source_document_id
            for source_document_id in seed_source_document_ids
            if source_document_id not in source_document_ids
        )
        if seed_source_document_ids and not seed_contexts:
            missing_lanes = tuple(lane.name for lane in plan.evidence_lanes)
            return _CompletionEvidence(
                chunks=(),
                lanes=plan.evidence_lanes,
                missing_lanes=(*missing_lanes, "seed speech evidence"),
                applied_filters=applied_filters,
                stage_timings_ms=tuple(stage_timings.items()),
                no_evidence_reason=(
                    "The referenced seed speech has no indexed passages, so related "
                    "evidence cannot be assessed."
                ),
            )
        if plan.evidence_lanes:
            evidence, result_lanes, missing_lanes = await self._retrieve_lanes(
                plan,
                limit=limit,
                exclude_source_document_ids=candidate_exclusions,
                stage_timings=stage_timings,
            )
        else:
            query_embedding = await self._embed_query(
                plan.retrieval_query,
                stage_timings,
            )
            logger.info("Query embedding generated")
            logger.info(f"Searching hybrid evidence for query '{question}'")
            evidence = await self._search_hybrid(
                stage_timings,
                query=plan.retrieval_query,
                query_embedding=query_embedding,
                limit=limit,
                filters=plan.exact_match,
                exclude_source_document_ids=candidate_exclusions,
            )
            result_lanes = ()
            missing_lanes = ()
        logger.info(f"Retrieved {len(evidence)} evidence passages")
        logger.debug(f"Evidence passages: {evidence}")
        seed_context = (
            "\n\n".join(
                f"Seed speech {seed.source_document_id}:\n{seed.text}"
                for seed in seed_contexts
            )
            if seed_contexts
            else None
        )
        return _CompletionEvidence(
            chunks=evidence,
            lanes=result_lanes,
            missing_lanes=missing_lanes,
            applied_filters=applied_filters,
            stage_timings_ms=tuple(stage_timings.items()),
            seed_context=seed_context,
        )

    async def _resolve_evidence_lanes(
        self,
        extracted_lanes: Sequence[EvidenceLaneExtraction],
        common_filters: MetadataFilter,
    ) -> tuple[EvidenceLane, ...]:
        """Resolve every lane subject while preserving shared exact constraints."""
        lanes: list[EvidenceLane] = []
        for lane in extracted_lanes:
            resolution = await self._speaker_name_resolver.resolve(lane.speaker_names)
            if resolution.clarification_question is not None:
                raise ClarificationRequiredError(resolution.clarification_question)
            if lane.speaker_names and not resolution.talker_ids:
                raise RuntimeError(
                    "Speaker resolver returned no IDs or clarification for an evidence lane.",
                )
            filters = _lane_filters(
                common_filters,
                lane,
                lane_talker_ids=resolution.talker_ids,
            )
            lanes.append(
                EvidenceLane(
                    name=lane.name,
                    filters=filters,
                    date_from=lane.date_from,
                    date_to=lane.date_to,
                ),
            )
        return tuple(lanes)

    async def _retrieve_lanes(
        self,
        plan: RetrievalPlan,
        *,
        limit: int,
        exclude_source_document_ids: Sequence[str] = (),
        stage_timings: dict[str, float],
    ) -> tuple[Sequence[EvidenceChunk], tuple[EvidenceLane, ...], tuple[str, ...]]:
        """Search each lane with its own filter and result limit before combining evidence."""
        evidence_by_id: dict[str, tuple[RetrievedChunk, list[EvidenceLaneContext]]] = {}
        missing_lanes: list[str] = []
        for lane in plan.evidence_lanes:
            if lane.filters is None:
                missing_lanes.append(lane.name)
                continue
            query = _lane_query(plan.retrieval_query, lane)
            query_embedding = await self._embed_query(
                query,
                stage_timings,
            )
            lane_evidence = await self._search_hybrid(
                stage_timings,
                query=query,
                query_embedding=query_embedding,
                limit=limit,
                filters=lane.filters,
                exclude_source_document_ids=exclude_source_document_ids,
            )
            if not lane_evidence:
                missing_lanes.append(lane.name)
                continue
            context = EvidenceLaneContext(
                name=lane.name,
                date_from=lane.date_from,
                date_to=lane.date_to,
            )
            for chunk in lane_evidence:
                existing = evidence_by_id.get(chunk.chunk_id)
                if existing is None:
                    evidence_by_id[chunk.chunk_id] = (chunk, [context])
                elif context not in existing[1]:
                    existing[1].append(context)

        evidence = tuple(
            LaneEvidenceChunk(chunk, tuple(contexts))
            for chunk, contexts in evidence_by_id.values()
        )
        logger.info(
            "Retrieved %s evidence passages across %s independent lanes",
            len(evidence),
            len(plan.evidence_lanes),
        )
        return evidence, plan.evidence_lanes, tuple(missing_lanes)

    async def _retrieve_policy_alignment(
        self,
        *,
        question: str,
        filters: MetadataFilter,
        speaker_names: Sequence[str],
        organization_names: Sequence[str],
        limit: int,
        applied_filters: AppliedMetadataFilters,
        stage_timings: dict[str, float],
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
            self._embed_query(member_query, stage_timings),
            self._embed_query(organization_query, stage_timings),
        )
        member_evidence, organization_evidence = await asyncio.gather(
            self._search_hybrid(
                stage_timings,
                query=member_query,
                query_embedding=member_embedding,
                limit=limit,
                filters=member_filter,
            ),
            self._search_hybrid(
                stage_timings,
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
            lanes=(),
            missing_lanes=tuple(missing_lanes),
            applied_filters=applied_filters,
            stage_timings_ms=tuple(stage_timings.items()),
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
        completion_started = perf_counter()
        logger.info(f"Generating completion for query '{question}'")
        try:
            evidence = await self._retrieve_with_lanes(
                question,
                limit=limit,
                context=context,
            )
        except (ClarificationRequiredError, UnsupportedFilterError) as exc:
            return self._clarification_run(
                str(exc),
            )
        logger.info(f"Retrieved {len(evidence.chunks)} evidence passages for query '{question}'")
        generation_started = perf_counter()
        answer = await asyncio.to_thread(
            self._synthesizer.synthesize,
            question=_synthesis_question(question, evidence.lanes, evidence.missing_lanes),
            evidence=evidence.chunks,
            seed_context=evidence.seed_context,
            evidence_context=evidence.evidence_context,
            required_evidence_groups=evidence.required_evidence_groups,
            no_evidence_reason=evidence.no_evidence_reason,
        )
        stage_timings = dict(evidence.stage_timings_ms)
        _record_stage_timing(stage_timings, "generation", generation_started)
        _record_stage_timing(stage_timings, "completion", completion_started)
        if evidence.missing_lanes:
            answer = replace(
                answer,
                text=f"{answer.text}\n\nNo evidence was retrieved for: "
                f"{', '.join(evidence.missing_lanes)}.",
            )
        logger.info(f"Answer generated for query '{question}': {answer}")
        return CompletionRun(
            answer=answer,
            evidence_count=len(evidence.chunks),
            applied_filters=evidence.applied_filters,
            stage_timings_ms=tuple(stage_timings.items()),
        )

    async def _embed_query(
        self,
        query: str,
        stage_timings: dict[str, float],
    ) -> list[float]:
        """Embed one retrieval query and record its elapsed time."""
        started = perf_counter()
        try:
            return await asyncio.to_thread(
                embed_query,
                query,
                embedding_service=self._embedding_service,
            )
        finally:
            _record_stage_timing(stage_timings, "embedding", started)

    async def _search_hybrid(
        self,
        stage_timings: dict[str, float],
        *,
        query: str,
        query_embedding: Sequence[float],
        limit: int,
        filters: MetadataFilter | None,
        exclude_source_document_ids: Sequence[str] = (),
    ) -> Sequence[RetrievedChunk]:
        """Search hybrid candidates and record the time spent in retrieval."""
        started = perf_counter()
        try:
            return await asyncio.to_thread(
                self._retriever.search_hybrid,
                query=query,
                query_embedding=query_embedding,
                limit=limit,
                filters=filters,
                exclude_source_document_ids=exclude_source_document_ids,
            )
        finally:
            _record_stage_timing(stage_timings, "hybrid_retrieval", started)

    @staticmethod
    def _clarification_run(question: str) -> CompletionRun:
        """Create a clarification result without embedding, retrieval, or generation."""
        return CompletionRun(
            answer=None,
            evidence_count=0,
            clarification_question=question,
        )


def _lane_filters(
    common: MetadataFilter,
    lane: EvidenceLaneExtraction,
    *,
    lane_talker_ids: tuple[str, ...],
) -> MetadataFilter | None:
    """Combine shared exact constraints with a lane, returning None for contradictions."""
    talker_ids = _intersect_values(common.talker_ids, lane_talker_ids)
    if talker_ids is None:
        return None

    date_from = _later_date(common.date_from, lane.date_from)
    date_to = _earlier_date(common.date_to, lane.date_to)
    if date_from is not None and date_to is not None and date_from > date_to:
        return None
    return MetadataFilter(
        talker_ids=talker_ids,
        source_ids=common.source_ids,
        date_from=date_from,
        date_to=date_to,
        bill_ids=common.bill_ids,
        source_document_ids=common.source_document_ids,
    )


def _applied_filter_values(
    ids: tuple[str, ...],
    canonical_names: Sequence[str],
    requested_names: Sequence[str],
) -> tuple[AppliedFilterValue, ...]:
    """Pair resolved identities with their canonical or requested labels."""
    names = canonical_names or requested_names
    if len(ids) != len(names):
        raise RuntimeError("Resolved metadata identities do not match their requested names.")
    return tuple(
        AppliedFilterValue(id=identity, name=name)
        for identity, name in zip(ids, names, strict=True)
    )


def _normalize_organization_name(name: str) -> str:
    """Normalize organization names for exact source allow-list resolution."""
    return " ".join(name.casefold().replace("_", " ").replace("-", " ").split())


def _record_stage_timing(
    timings: dict[str, float],
    stage: str,
    started: float,
) -> None:
    """Accumulate elapsed milliseconds for one completion stage."""
    timings[stage] = timings.get(stage, 0.0) + (perf_counter() - started) * 1000


def _intersect_values(
    common: tuple[str, ...],
    lane: tuple[str, ...],
) -> tuple[str, ...] | None:
    """Intersect shared and lane identities, distinguishing conflict from no constraint."""
    if not common:
        return lane
    if not lane:
        return common
    matching = tuple(value for value in common if value in lane)
    return matching or None


def _later_date(first: date | None, second: date | None) -> date | None:
    """Return the stricter inclusive lower bound."""
    if first is None:
        return second
    if second is None:
        return first
    return max(first, second)


def _earlier_date(first: date | None, second: date | None) -> date | None:
    """Return the stricter inclusive upper bound."""
    if first is None:
        return second
    if second is None:
        return first
    return min(first, second)


def _lane_query(query: str, lane: EvidenceLane) -> str:
    """Keep the lane's identity and chronology visible to its embedding and retrieval."""
    period = ""
    if lane.date_from is not None or lane.date_to is not None:
        start = lane.date_from.isoformat() if lane.date_from is not None else "beginning"
        end = lane.date_to.isoformat() if lane.date_to is not None else "present"
        period = f" ({start} to {end})"
    return f"{query}\n\nEvidence lane: {lane.name}{period}"


def _synthesis_question(
    question: str,
    lanes: tuple[EvidenceLane, ...],
    missing_lanes: tuple[str, ...],
) -> str:
    """Tell synthesis which lanes exist and which returned no evidence."""
    if not lanes:
        return question
    missing = set(missing_lanes)
    lane_status = "\n".join(
        f"- {lane.name}: "
        f"{'no evidence retrieved' if lane.name in missing else 'evidence retrieved'}"
        for lane in lanes
    )
    return (
        f"{question}\n\nEvidence lanes, kept distinct:\n{lane_status}\n"
        "Do not use evidence from one lane to answer for another."
    )
