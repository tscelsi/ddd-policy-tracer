"""HTTP adapter for complete parliamentary speech question answering."""

from __future__ import annotations

import logging
import sqlite3
from datetime import date
from time import perf_counter
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from ollama import ResponseError
from openai import APIError as OpenAIError
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ddd_policy_tracer.completion.filtering.metadata_filters import (
    AppliedFilterValue,
    AppliedMetadataFilters,
    ClarificationExchange,
    MetadataFilterContext,
    MetadataFilterExtractionError,
)
from ddd_policy_tracer.completion.page_context import (
    SELECTED_PASSAGE_CHARACTER_LIMIT,
    PageContext,
    PageContextKind,
    PageContextRole,
    PageContextUsage,
    PassageRole,
    RoleSource,
    SelectedPassage,
    StatedPageContextRole,
)
from ddd_policy_tracer.completion.service_layer import CompletionRun, RagCompletionService
from ddd_policy_tracer.footprint import EstimateRange, FootprintReport

logger = logging.getLogger(__name__)


class ClarificationExchangeRequest(BaseModel):
    """Represent one answered clarification in the active search context."""

    question: str = Field(min_length=1, max_length=4000)
    answer: str = Field(min_length=1, max_length=4000)


class AppliedFilterValueResponse(BaseModel):
    """Expose a resolved identity and its canonical human-readable label."""

    model_config = ConfigDict(str_strip_whitespace=True)

    id: str = Field(min_length=1, max_length=256)
    name: str = Field(min_length=1, max_length=1000)


class AppliedFiltersResponse(BaseModel):
    """Expose the exact date, speaker, and bill constraints used for retrieval."""

    date_from: date | None
    date_to: date | None
    speakers: list[AppliedFilterValueResponse]
    bills: list[AppliedFilterValueResponse]

    @classmethod
    def from_applied_filters(cls, filters: AppliedMetadataFilters) -> AppliedFiltersResponse:
        """Convert domain filter identities into the public response contract."""
        return cls(
            date_from=filters.date_from,
            date_to=filters.date_to,
            speakers=[
                AppliedFilterValueResponse(id=speaker.id, name=speaker.name)
                for speaker in filters.speakers
            ],
            bills=[
                AppliedFilterValueResponse(id=bill.id, name=bill.name) for bill in filters.bills
            ],
        )

    def to_domain(self) -> AppliedMetadataFilters:
        """Convert the public filter state into the domain continuation contract."""
        return AppliedMetadataFilters(
            date_from=self.date_from,
            date_to=self.date_to,
            speakers=tuple(
                AppliedFilterValue(id=speaker.id, name=speaker.name) for speaker in self.speakers
            ),
            bills=tuple(AppliedFilterValue(id=bill.id, name=bill.name) for bill in self.bills),
        )


class CompletionContextRequest(BaseModel):
    """Carry applied filter state and only the active clarification/correction exchange."""

    model_config = ConfigDict(str_strip_whitespace=True)

    applied_filters: AppliedFiltersResponse | None = None
    correction: str | None = Field(default=None, min_length=1, max_length=4000)
    clarification_history: list[ClarificationExchangeRequest] = Field(
        default_factory=list,
        max_length=2,
    )

    @model_validator(mode="after")
    def validate_context(self) -> CompletionContextRequest:
        """Reject empty continuation payloads that cannot clarify or revise a search."""
        if self.correction is None and not self.clarification_history:
            raise ValueError("context must include a correction or clarification history")
        if self.correction is not None and self.applied_filters is None:
            raise ValueError("filter corrections must include the previously applied filters")
        return self

    def to_domain(self) -> MetadataFilterContext:
        """Convert the validated continuation into the completion use-case context."""
        return MetadataFilterContext(
            applied_filters=(
                self.applied_filters.to_domain() if self.applied_filters is not None else None
            ),
            correction=self.correction,
            clarification_history=tuple(
                ClarificationExchange(question=turn.question, answer=turn.answer)
                for turn in self.clarification_history
            ),
        )


class SelectedPassageRequest(BaseModel):
    """Locate highlighted text within one stored speech part."""

    part_id: str = Field(min_length=1, max_length=256)
    start: int = Field(ge=0)
    end: int = Field(ge=1)
    text: str = Field(min_length=1, max_length=SELECTED_PASSAGE_CHARACTER_LIMIT)

    @model_validator(mode="after")
    def validate_offsets(self) -> SelectedPassageRequest:
        """Require the offsets to span exactly the selected text."""
        if self.end - self.start != len(self.text):
            raise ValueError("passage offsets must span exactly its text")
        return self


class PageContextRequest(BaseModel):
    """Identify the speech, member, or bill page a question is asked from."""

    model_config = ConfigDict(str_strip_whitespace=True)

    kind: PageContextKind
    id: str = Field(min_length=1, max_length=256)
    passage: SelectedPassageRequest | None = None
    role: StatedPageContextRole | None = None

    def to_domain(self) -> PageContext:
        """Convert the page reference into the completion use-case contract."""
        return PageContext(
            kind=self.kind,
            id=self.id,
            role=self.role,
            passage=(
                SelectedPassage(
                    part_id=self.passage.part_id,
                    start=self.passage.start,
                    end=self.passage.end,
                    text=self.passage.text,
                )
                if self.passage is not None
                else None
            ),
        )


class CompletionRequest(BaseModel):
    """Represent a question, optional continuation and page context, and retrieval limit."""

    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=4000)
    limit: int = Field(default=10, ge=1, le=50)
    context: CompletionContextRequest | None = None
    page_context: PageContextRequest | None = None


class PageContextUsageResponse(BaseModel):
    """Report how an answer used its page context and what any seed contributed."""

    label: str
    role: PageContextRole
    role_source: RoleSource
    seed_passage_count: int | None
    passage_role: PassageRole | None

    @classmethod
    def from_usage(cls, usage: PageContextUsage) -> PageContextUsageResponse:
        """Convert domain page context usage into the public response contract."""
        return cls(
            label=usage.label,
            role=usage.role,
            role_source=usage.role_source,
            seed_passage_count=usage.seed_passage_count,
            passage_role=usage.passage_role,
        )


class CitationResponse(BaseModel):
    """Expose a source passage and its stored parliamentary provenance."""

    number: int
    chunk_id: str
    source_document_id: str
    passage: str
    speaker: str | None
    date: str | None
    house: str | None
    chamber: str | None


class EstimateRangeResponse(BaseModel):
    """Expose a central estimate with its published low and high bounds."""

    low: float
    central: float
    high: float

    @classmethod
    def from_range(cls, estimate: EstimateRange) -> EstimateRangeResponse:
        """Round an estimate for display without losing small values."""
        return cls(
            low=round(estimate.low, 6),
            central=round(estimate.central, 6),
            high=round(estimate.high, 6),
        )


class StageImpactResponse(BaseModel):
    """Expose the energy and water of one completion stage."""

    stage: str
    calls: int
    input_tokens: int
    output_tokens: int
    energy_wh: EstimateRangeResponse
    water_ml: EstimateRangeResponse
    methods: list[str]
    proxy: bool


class ImpactResponse(BaseModel):
    """Expose the estimated energy and water behind one answer, and how it was estimated."""

    energy_wh: EstimateRangeResponse
    water_ml: EstimateRangeResponse
    onsite_water_ml: EstimateRangeResponse
    method_version: str
    proxy: bool
    stages: list[StageImpactResponse]

    @classmethod
    def from_report(cls, report: FootprintReport) -> ImpactResponse:
        """Convert a footprint report into its HTTP representation."""
        return cls(
            energy_wh=EstimateRangeResponse.from_range(report.energy_wh),
            water_ml=EstimateRangeResponse.from_range(report.water_ml),
            onsite_water_ml=EstimateRangeResponse.from_range(report.onsite_water_ml),
            method_version=report.method_version,
            proxy=report.proxy,
            stages=[
                StageImpactResponse(
                    stage=stage.stage,
                    calls=stage.calls,
                    input_tokens=stage.input_tokens,
                    output_tokens=stage.output_tokens,
                    energy_wh=EstimateRangeResponse.from_range(stage.energy_wh),
                    water_ml=EstimateRangeResponse.from_range(stage.water_ml),
                    methods=list(stage.methods),
                    proxy=stage.proxy,
                )
                for stage in report.by_stage()
            ],
        )


class CompletionResponse(BaseModel):
    """Return an answer or clarification, citations, and abstention state."""

    answer: str | None
    citations: list[CitationResponse]
    abstained: bool
    abstention_reason: str | None
    clarification_required: bool = False
    clarification_question: str | None = None
    applied_filters: AppliedFiltersResponse | None = None
    page_context_usage: PageContextUsageResponse | None = None
    impact: ImpactResponse | None = None

    @classmethod
    def from_run(cls, run: CompletionRun) -> CompletionResponse:
        """Convert an answer or clarification result into its HTTP representation."""
        impact = ImpactResponse.from_report(run.footprint) if run.footprint is not None else None
        if run.answer is None:
            if run.clarification_question is None:
                raise ValueError("Completion run must contain an answer or clarification")
            return cls(
                answer=None,
                citations=[],
                abstained=False,
                abstention_reason=None,
                clarification_required=True,
                clarification_question=run.clarification_question,
                applied_filters=None,
                impact=impact,
            )
        if run.applied_filters is None:
            raise ValueError("Completed run must include the filters used for retrieval")
        answer = run.answer
        return cls(
            answer=answer.text,
            citations=[
                CitationResponse(
                    number=citation.number,
                    chunk_id=citation.chunk_id,
                    source_document_id=citation.source_document_id,
                    passage=citation.passage,
                    speaker=citation.speaker,
                    date=citation.date,
                    house=citation.house,
                    chamber=citation.chamber,
                )
                for citation in answer.citations
            ],
            abstained=answer.abstained,
            abstention_reason=answer.abstention_reason,
            clarification_required=False,
            clarification_question=None,
            applied_filters=AppliedFiltersResponse.from_applied_filters(run.applied_filters),
            page_context_usage=(
                PageContextUsageResponse.from_usage(run.page_context_usage)
                if run.page_context_usage is not None
                else None
            ),
            impact=impact,
        )


def get_completion_service(request: Request) -> RagCompletionService:
    """Resolve the reusable RAG completion use case from application lifespan state."""
    service = getattr(request.state, "rag_completion_service", None)
    if not isinstance(service, RagCompletionService):
        raise HTTPException(
            status_code=503,
            detail="Question answering is not configured for this application.",
        )
    return service


router = APIRouter(tags=["completion"])


@router.post("/completion", response_model=CompletionResponse)
async def create_completion(
    payload: CompletionRequest,
    completion_service: Annotated[RagCompletionService, Depends(get_completion_service)],
    response: Response,
) -> CompletionResponse:
    """Retrieve speech evidence and return an answer with source-backed citations."""
    request_started = perf_counter()
    try:
        run = await completion_service.completion(
            payload.question,
            limit=payload.limit,
            context=payload.context.to_domain() if payload.context is not None else None,
            page_context=(
                payload.page_context.to_domain() if payload.page_context is not None else None
            ),
        )
    except MetadataFilterExtractionError as exc:
        logger.exception("Metadata filter extraction returned an invalid response")
        raise HTTPException(
            status_code=502,
            detail="The metadata filter provider returned an invalid response.",
        ) from exc
    except ValueError as exc:
        logger.exception("Answer generation failed due to invalid input")
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc
    except (httpx.HTTPError, OpenAIError, ResponseError, sqlite3.Error) as exc:
        logger.exception("A completion provider or data source is unavailable")
        raise HTTPException(
            status_code=503,
            detail="The answer generation provider is unavailable.",
        ) from exc
    completion_response = CompletionResponse.from_run(run)
    total_ms = (perf_counter() - request_started) * 1000
    timing_values = dict(run.stage_timings_ms)
    timing_values["completion"] = total_ms
    response.headers["Server-Timing"] = ", ".join(
        f"{stage};dur={duration:.2f}" for stage, duration in timing_values.items()
    )
    logger.info(
        "completion_timing",
        extra={
            "completion_ms": total_ms,
            "evidence_count": run.evidence_count,
            "abstained": run.answer.abstained if run.answer is not None else False,
            "clarification_required": run.clarification_required,
            "page_context_kind": (
                payload.page_context.kind if payload.page_context is not None else None
            ),
            "page_context_role": (
                run.page_context_usage.role if run.page_context_usage is not None else None
            ),
            "energy_wh": run.footprint.energy_wh.central if run.footprint is not None else None,
            "water_ml": run.footprint.water_ml.central if run.footprint is not None else None,
        },
    )
    return completion_response
