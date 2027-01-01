"""HTTP adapter for searching claims."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict

from ddd_policy_tracer.completion.claim_search.models import (
    ClaimFilters,
    ClaimSearch,
    ClaimSearchOptions,
    ClaimSort,
    ClaimsUnavailableError,
)
from ddd_policy_tracer.completion.claim_search.service_layer import ClaimSearchService
from ddd_policy_tracer.enrichment.claims.models import ClaimKind, ClaimVoice


class _Response(BaseModel):
    """Read a response from the matching domain object."""

    model_config = ConfigDict(from_attributes=True)


class ClaimFiltersResponse(_Response):
    """Expose the filters a search used."""

    talker_ids: list[str]
    parties: list[str]
    kind: ClaimKind | None
    date_from: date | None
    date_to: date | None
    include_reported: bool


class QuestionReadingResponse(_Response):
    """Expose how a question was understood."""

    topic: str
    filters: ClaimFiltersResponse
    notes: list[str]


class FoundClaimResponse(_Response):
    """Expose one quoted claim and where its words are."""

    claim_id: str
    speech_id: str
    part_id: str
    start_char: int
    end_char: int
    quote: str
    restated: str
    kind: ClaimKind
    voice: ClaimVoice
    reported_holder: str | None
    date: date
    talker_id: str
    speaker_name: str | None
    party: str | None
    house: str
    chamber: str
    debate_title: str | None


class TimelineCountResponse(_Response):
    """Expose one party's matching claims in one quarter."""

    quarter: str
    party: str | None
    claim_count: int


class ClaimSearchResponse(_Response):
    """Expose one page of claims with the reading and counts behind it."""

    question: str
    reading: QuestionReadingResponse
    sort: ClaimSort
    items: list[FoundClaimResponse]
    page: int
    page_size: int
    total: int
    speech_count: int
    timeline: list[TimelineCountResponse]


class FilterChoiceResponse(_Response):
    """Expose one filter value and its label."""

    value: str
    label: str


class ClaimSearchOptionsResponse(_Response):
    """Expose the filter values in use and how much has been read for claims."""

    speakers: list[FilterChoiceResponse]
    parties: list[FilterChoiceResponse]
    claim_count: int
    speeches_read: int
    speeches_saved: int
    first_date: date | None
    latest_date: date | None


def get_claim_search(request: Request) -> ClaimSearchService:
    """Resolve the claim search use case from the application's lifespan state."""
    service = getattr(request.state, "claim_search_service", None)
    if not isinstance(service, ClaimSearchService):
        raise HTTPException(status_code=503, detail="Claim search is not configured.")
    return service


def _run[T](query: Callable[[], T]) -> T:
    """Run a query, reporting a database without indexed claims as unavailable."""
    try:
        return query()
    except ClaimsUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


Search = Annotated[ClaimSearchService, Depends(get_claim_search)]
Values = Annotated[str, Query(max_length=500, description="Values separated by commas")]

router = APIRouter(tags=["claims"])


@router.get("/claims/options", response_model=ClaimSearchOptionsResponse)
def read_claim_options(service: Search) -> ClaimSearchOptions:
    """Return what claims can be filtered by."""
    return _run(service.options)


@router.get("/claims", response_model=ClaimSearchResponse)
def search_claims(
    service: Search,
    question: Annotated[str, Query(max_length=500)] = "",
    filtered: Annotated[
        bool,
        Query(description="Use only the filters given here, not ones read from the question"),
    ] = False,
    speaker: Values = "",
    party: Values = "",
    kind: ClaimKind | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    reported: bool = False,
    sort: ClaimSort | None = None,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
) -> ClaimSearch:
    """Return every claim that fits a question, one page at a time."""
    filters = None
    if filtered:
        try:
            filters = ClaimFilters(
                talker_ids=_split(speaker),
                parties=_split(party),
                kind=kind,
                date_from=date_from,
                date_to=date_to,
                include_reported=reported,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _run(
        lambda: service.search(
            question,
            today=date.today(),
            filters=filters,
            sort=sort,
            page=page,
            page_size=page_size,
        ),
    )


def _split(values: str) -> tuple[str, ...]:
    """Read comma-separated values, ignoring blanks."""
    return tuple(value.strip() for value in values.split(",") if value.strip())
