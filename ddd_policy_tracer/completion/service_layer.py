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
from ddd_policy_tracer.completion.filtering.resolvers.resolver_manager import (
    ResolverManager,
)
from ddd_policy_tracer.completion.page_context import (
    InvalidPageContextError,
    PageContext,
    PageContextCatalog,
    PageContextNotFoundError,
    PageContextPrompt,
    PageContextRole,
    PageContextUsage,
    PageSubject,
    PassageEvidence,
    PassageRole,
    PassageSource,
    verify_passage,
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
from ddd_policy_tracer.footprint import (
    AbstractImpactEstimator,
    FootprintReport,
    ProfileImpactEstimator,
    collect_model_calls,
)
from ddd_policy_tracer.utils.logger import get_logger

logger = get_logger(__name__)

_CANBERRA = ZoneInfo("Australia/Canberra")
_ORGANIZATION_SOURCES = {
    "australia institute": "australia_institute",
    "lowy institute": "lowy_institute",
}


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
    page_context_usage: PageContextUsage | None = None
    footprint: FootprintReport | None = None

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
    page_context_usage: PageContextUsage | None = None


@dataclass(frozen=True)
class _ResolvedPageContext:
    """A page context checked against the corpus, with its verified passage."""

    request: PageContext
    subject: PageSubject
    passage_source: PassageSource | None

    @property
    def prompt(self) -> PageContextPrompt:
        """Describe the page and passage to the question interpreter."""
        return PageContextPrompt(
            kind=self.subject.kind,
            label=self.subject.label,
            selected_passage=(
                self.request.passage.text if self.request.passage is not None else None
            ),
            stated_role=self.request.role,
        )


@dataclass(frozen=True)
class _PagePlan:
    """How the page and passage shape candidate scope, seeds, and exclusions."""

    role: PageContextRole
    passage_role: PassageRole | None
    speech_ids: tuple[str, ...] = ()
    talker_ids: tuple[str, ...] = ()
    bill_ids: tuple[str, ...] = ()
    exclude_speech_ids: tuple[str, ...] = ()
    exclude_talker_ids: tuple[str, ...] = ()
    seed_filter: MetadataFilter | None = None


@dataclass(frozen=True)
class RetrievalTrace:
    """Ranked evidence together with the scope and lanes that produced it."""

    chunks: Sequence[EvidenceChunk]
    lanes: tuple[EvidenceLane, ...]
    applied_filters: AppliedMetadataFilters
    footprint: FootprintReport | None = None


class UnsupportedFilterError(ValueError):
    """Raise when a user-specified filter cannot be applied to the Hansard corpus."""

    pass


class RagCompletionService:
    """Run metadata filtering before hybrid evidence retrieval and synthesis."""

    def __init__(
        self,
        *,
        retriever: HybridChunkRetriever,
        embedding_service: QueryEmbedder,
        synthesizer: AnswerSynthesizer,
        metadata_filter_extractor: AbstractMetadataFilterExtractor,
        resolver_manager: ResolverManager,
        page_context_catalog: PageContextCatalog | None = None,
        impact_estimator: AbstractImpactEstimator | None = None,
    ) -> None:
        """Accept reusable ports for extraction, resolution, page context, retrieval, answers."""
        self._retriever = retriever
        self._embedding_service = embedding_service
        self._synthesizer = synthesizer
        self._metadata_filter_extractor = metadata_filter_extractor
        self._resolver_manager = resolver_manager
        self._page_context_catalog = page_context_catalog
        self._impact_estimator = impact_estimator or ProfileImpactEstimator()

    async def retrieve(
        self,
        question: str,
        *,
        limit: int = 10,
        reference_date: date | None = None,
    ) -> Sequence[RetrievedChunk]:
        """Return the ranked evidence for a question."""
        evidence = await self._retrieve_with_lanes(
            question,
            limit=limit,
            reference_date=reference_date,
        )
        return evidence.chunks

    async def trace_retrieval(
        self,
        question: str,
        *,
        limit: int = 10,
        reference_date: date | None = None,
    ) -> RetrievalTrace:
        """Return ranked evidence with the scope and evidence lanes the question was given."""
        with collect_model_calls() as model_calls:
            evidence = await self._retrieve_with_lanes(
                question,
                limit=limit,
                reference_date=reference_date,
            )
        return RetrievalTrace(
            chunks=evidence.chunks,
            lanes=evidence.lanes,
            applied_filters=evidence.applied_filters,
            footprint=self._impact_estimator.estimate(model_calls),
        )

    async def _retrieve_with_lanes(
        self,
        question: str,
        *,
        limit: int = 10,
        context: MetadataFilterContext | None = None,
        page_context: PageContext | None = None,
        reference_date: date | None = None,
    ) -> _CompletionEvidence:
        """Return retrieved evidence with its validated plan and applied filter state."""
        page = (
            await asyncio.to_thread(self._resolve_page_context, page_context)
            if page_context is not None
            else None
        )
        stage_timings: dict[str, float] = {
            "metadata_filter": 0.0,
            "embedding": 0.0,
            "hybrid_retrieval": 0.0,
        }
        filter_started = perf_counter()
        if reference_date is None:
            reference_date = datetime.now(_CANBERRA).date()
        # Extract metadata constraints from the question, or raise if clarification is needed.
        logger.info(f"Extracting metadata filters for query '{question}'")
        extraction = await asyncio.to_thread(
            self._metadata_filter_extractor.extract,
            question,
            reference_date=reference_date,
            context=context,
            page_context=page.prompt if page is not None else None,
        )
        if extraction.clarification_question is not None:
            raise ClarificationRequiredError(extraction.clarification_question)
        if extraction.unsupported_filters:
            unsupported = ", ".join(extraction.unsupported_filters)
            raise UnsupportedFilterError(
                "I cannot safely apply the requested constraint(s) "
                f"{unsupported} to the indexed Hansard evidence. Could you rephrase your request?",
            )
        result = await self._resolver_manager.resolve_all(
            ("TalkerNameResolver", extraction.speaker_names),
            ("BillNameResolver", extraction.bill_names),
        )
        # Resolve speaker names to talker IDs for filtering, or raise if clarification is needed.
        logger.info(f"Resolving talker names for query '{question}': {extraction.speaker_names}")
        speaker_resolution = result["TalkerNameResolver"]
        bill_resolution = result["BillNameResolver"]
        if speaker_resolution.clarification_question is not None:
            raise ClarificationRequiredError(speaker_resolution.clarification_question)
        if extraction.speaker_names and not speaker_resolution.ids:
            raise RuntimeError(
                "Talker resolver returned no IDs or clarification for requested names.",
            )
        if bill_resolution.clarification_question is not None:
            raise ClarificationRequiredError(bill_resolution.clarification_question)
        if extraction.bill_names and not bill_resolution.ids:
            raise RuntimeError(
                "Bill resolver returned no IDs or clarification for requested names.",
            )
        bill_ids = bill_resolution.ids
        canonical_bill_names = bill_resolution.canonical_names
        page_plan = (
            _page_plan(
                page,
                extraction.page_context_role,
                extraction.passage_role,
                typed_talker_ids=speaker_resolution.ids,
                typed_bill_ids=bill_ids,
                typed_speaker_names=extraction.speaker_names,
                typed_bill_names=extraction.bill_names,
            )
            if page is not None
            else None
        )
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
            talker_ids=(
                *speaker_resolution.ids,
                *(page_plan.talker_ids if page_plan is not None else ()),
            ),
            date_from=extraction.date_from,
            date_to=extraction.date_to,
            bill_ids=(*bill_ids, *(page_plan.bill_ids if page_plan is not None else ())),
            source_document_ids=source_document_ids,
            speech_ids=page_plan.speech_ids if page_plan is not None else (),
        )
        applied_filters = AppliedMetadataFilters(
            date_from=extraction.date_from,
            date_to=extraction.date_to,
            speakers=_applied_filter_values(
                speaker_resolution.ids,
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
        page_seed_passage_count: int | None = None
        if page is not None and page_plan is not None:
            page_seed_contexts, page_seed_passage_count = await self._page_seed_contexts(
                question,
                page,
                page_plan,
                limit=limit,
                stage_timings=stage_timings,
            )
            seed_contexts = (*seed_contexts, *page_seed_contexts)
        page_usage = (
            PageContextUsage(
                label=page.subject.label,
                role=page_plan.role,
                role_source="stated" if page.request.role is not None else "inferred",
                seed_passage_count=page_seed_passage_count,
                passage_role=page_plan.passage_role,
            )
            if page is not None and page_plan is not None
            else None
        )
        if page_seed_passage_count == 0:
            return _CompletionEvidence(
                chunks=(),
                lanes=(),
                missing_lanes=("page seed evidence",),
                applied_filters=applied_filters,
                stage_timings_ms=tuple(stage_timings.items()),
                no_evidence_reason=(
                    "The referenced seed page has no indexed passages, so related "
                    "evidence cannot be assessed."
                ),
                page_context_usage=page_usage,
            )
        subject_evidence: tuple[EvidenceChunk, ...] = ()
        if (
            page is not None
            and page_plan is not None
            and page_plan.passage_role == "subject"
            and page.passage_source is not None
            and page.request.passage is not None
        ):
            subject_evidence = (PassageEvidence(page.passage_source, page.request.passage),)
        exclude_speech_ids = page_plan.exclude_speech_ids if page_plan is not None else ()
        exclude_talker_ids = page_plan.exclude_talker_ids if page_plan is not None else ()
        plan = RetrievalPlan(
            question=question,
            exact_match=filters,
            seed_contexts=seed_contexts,
        )
        lanes = await self._resolve_evidence_lanes(extraction.evidence_lanes, filters)
        plan = replace(plan, evidence_lanes=lanes)
        logger.info(
            "Validated retrieval plan: exact_match=%s seed_count=%s lanes=%s",
            plan.exact_match,
            len(plan.seed_contexts),
            len(plan.evidence_lanes),
        )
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
                page_context_usage=page_usage,
            )
        if plan.evidence_lanes:
            evidence, result_lanes, missing_lanes = await self._retrieve_lanes(
                plan,
                limit=limit,
                exclude_source_document_ids=candidate_exclusions,
                exclude_speech_ids=exclude_speech_ids,
                exclude_talker_ids=exclude_talker_ids,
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
                exclude_speech_ids=exclude_speech_ids,
                exclude_talker_ids=exclude_talker_ids,
            )
            result_lanes = ()
            missing_lanes = ()
        logger.info(f"Retrieved {len(evidence)} evidence passages")
        logger.debug(f"Evidence passages: {evidence}")
        seed_context = (
            "\n\n".join(f"Seed {seed.source_document_id}:\n{seed.text}" for seed in seed_contexts)
            if seed_contexts
            else None
        )
        return _CompletionEvidence(
            chunks=(*subject_evidence, *evidence),
            lanes=result_lanes,
            missing_lanes=missing_lanes,
            applied_filters=applied_filters,
            stage_timings_ms=tuple(stage_timings.items()),
            seed_context=seed_context,
            page_context_usage=page_usage,
        )

    async def _resolve_evidence_lanes(
        self,
        extracted_lanes: Sequence[EvidenceLaneExtraction],
        common_filters: MetadataFilter,
    ) -> tuple[EvidenceLane, ...]:
        """Resolve every lane subject while preserving shared exact constraints."""
        lanes: list[EvidenceLane] = []
        for lane in extracted_lanes:
            resolution = await self._resolver_manager.resolve_one(
                "TalkerNameResolver",
                lane.speaker_names,
            )
            if resolution.clarification_question is not None:
                raise ClarificationRequiredError(resolution.clarification_question)
            if lane.speaker_names and not resolution.ids:
                raise RuntimeError(
                    "Speaker resolver returned no IDs or clarification for an evidence lane.",
                )
            filters = _lane_filters(
                common_filters,
                lane,
                lane_talker_ids=resolution.ids,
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
        exclude_speech_ids: Sequence[str] = (),
        exclude_talker_ids: Sequence[str] = (),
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
                exclude_speech_ids=exclude_speech_ids,
                exclude_talker_ids=exclude_talker_ids,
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
            LaneEvidenceChunk(chunk, tuple(contexts)) for chunk, contexts in evidence_by_id.values()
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
        """Retrieve member positions and indexed organization recommendations separately.

        NOTE: currently unused, but retained for future reference. I don't think will ever use,
        probably will introduce an orchestrator agent that looks up organisations online instead or
        something.
        """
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
        page_context: PageContext | None = None,
    ) -> CompletionRun:
        """Extract constraints, clarify unresolved intent, and answer from filtered evidence."""
        with collect_model_calls() as model_calls:
            run = await self._completion(
                question,
                limit=limit,
                context=context,
                page_context=page_context,
            )
        return replace(run, footprint=self._impact_estimator.estimate(model_calls))

    async def _completion(
        self,
        question: str,
        *,
        limit: int,
        context: MetadataFilterContext | None,
        page_context: PageContext | None,
    ) -> CompletionRun:
        """Run the completion stages whose model calls the caller is collecting."""
        completion_started = perf_counter()
        logger.info(f"Generating completion for query '{question}'")
        try:
            evidence = await self._retrieve_with_lanes(
                question,
                limit=limit,
                context=context,
                page_context=page_context,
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
            page_context_usage=evidence.page_context_usage,
        )

    def _resolve_page_context(self, page_context: PageContext) -> _ResolvedPageContext:
        """Check the page and any selected passage against the stored corpus."""
        if self._page_context_catalog is None:
            raise PageContextNotFoundError("Page context is not available in this application.")
        subject = self._page_context_catalog.page_subject(page_context.kind, page_context.id)
        if subject is None:
            raise PageContextNotFoundError(
                f"The {page_context.kind} {page_context.id!r} was not found.",
            )
        passage_source = None
        if page_context.passage is not None:
            if page_context.kind != "speech":
                raise InvalidPageContextError("A selected passage must come from a speech page.")
            passage_source = verify_passage(self._page_context_catalog, page_context.passage)
            if passage_source.speech_id != page_context.id:
                raise InvalidPageContextError(
                    "The selected passage does not belong to the speech it was sent with.",
                )
        return _ResolvedPageContext(page_context, subject, passage_source)

    async def _page_seed_contexts(
        self,
        question: str,
        page: _ResolvedPageContext,
        page_plan: _PagePlan,
        *,
        limit: int,
        stage_timings: dict[str, float],
    ) -> tuple[tuple[SeedDocumentContext, ...], int | None]:
        """Collect the page's question-relevant passages and any selected-passage seed."""
        contexts: list[SeedDocumentContext] = []
        passage_count: int | None = None
        if page_plan.seed_filter is not None:
            seed_embedding = await self._embed_query(question, stage_timings)
            seed_chunks = await self._search_hybrid(
                stage_timings,
                query=question,
                query_embedding=seed_embedding,
                limit=min(limit, 5),
                filters=page_plan.seed_filter,
            )
            passage_count = len(seed_chunks)
            if seed_chunks:
                contexts.append(
                    SeedDocumentContext(
                        source_document_id=f"page {page.subject.label}",
                        text="\n".join(chunk.chunk_text for chunk in seed_chunks),
                    ),
                )
        if page_plan.passage_role == "seed" and page.request.passage is not None:
            contexts.append(
                SeedDocumentContext(
                    source_document_id="selected passage",
                    text=page.request.passage.text,
                ),
            )
        return tuple(contexts), passage_count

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
        exclude_speech_ids: Sequence[str] = (),
        exclude_talker_ids: Sequence[str] = (),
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
                exclude_speech_ids=exclude_speech_ids,
                exclude_talker_ids=exclude_talker_ids,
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


def _page_plan(
    page: _ResolvedPageContext,
    inferred_role: PageContextRole | None,
    inferred_passage_role: PassageRole | None,
    *,
    typed_talker_ids: tuple[str, ...],
    typed_bill_ids: tuple[str, ...],
    typed_speaker_names: Sequence[str],
    typed_bill_names: Sequence[str],
) -> _PagePlan:
    """Turn the page's stated or inferred role into scope, seed, and exclusions."""
    role: PageContextRole = page.request.role or inferred_role or "unused"
    passage_role: PassageRole | None = None
    exclude_speech_ids: tuple[str, ...] = ()
    if page.passage_source is not None:
        passage_role = inferred_passage_role or "subject"
        if passage_role == "seed":
            exclude_speech_ids = (page.passage_source.speech_id,)
    subject = page.subject
    if role == "unused":
        return _PagePlan(role, passage_role, exclude_speech_ids=exclude_speech_ids)
    if role == "scope":
        if (
            subject.kind == "speech"
            and typed_talker_ids
            and subject.main_talker_id not in typed_talker_ids
        ):
            raise ClarificationRequiredError(
                f"This page is a speech by someone other than "
                f"{', '.join(typed_speaker_names)}. Should I search this speech, "
                "or that member's speeches?",
            )
        if subject.kind == "speech" and subject.id in exclude_speech_ids:
            exclude_speech_ids = ()
        if subject.kind == "member" and typed_talker_ids and subject.id not in typed_talker_ids:
            raise ClarificationRequiredError(
                f"This page is about {subject.label}, but the question names "
                f"{', '.join(typed_speaker_names)}. Whose speeches should I search?",
            )
        if subject.kind == "bill" and typed_bill_ids and subject.id not in typed_bill_ids:
            raise ClarificationRequiredError(
                f"This page is about {subject.label}, but the question names "
                f"{', '.join(typed_bill_names)}. Which bill should I search?",
            )
        return _PagePlan(
            role,
            passage_role,
            speech_ids=(subject.id,) if subject.kind == "speech" else (),
            talker_ids=(subject.id,) if subject.kind == "member" else (),
            bill_ids=(subject.id,) if subject.kind == "bill" else (),
            exclude_speech_ids=exclude_speech_ids,
        )
    if subject.kind == "speech":
        return _PagePlan(
            role,
            passage_role,
            exclude_speech_ids=(*exclude_speech_ids, subject.id),
            seed_filter=MetadataFilter(speech_ids=(subject.id,)),
        )
    if subject.kind == "member":
        return _PagePlan(
            role,
            passage_role,
            exclude_speech_ids=exclude_speech_ids,
            exclude_talker_ids=() if subject.id in typed_talker_ids else (subject.id,),
            seed_filter=MetadataFilter(talker_ids=(subject.id,)),
        )
    return _PagePlan(
        role,
        passage_role,
        exclude_speech_ids=exclude_speech_ids,
        seed_filter=MetadataFilter(bill_ids=(subject.id,)),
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
