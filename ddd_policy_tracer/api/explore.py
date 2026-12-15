"""HTTP adapter for browsing persisted chunk and parliamentary metadata."""

from __future__ import annotations

from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict

from ddd_policy_tracer.completion.retrieval.sqlite_explorer import (
    BillPage,
    BillRecord,
    ChunkFilters,
    ChunkPage,
    ChunkRecord,
    CorpusOverview,
    SpeakerPage,
    SpeakerRecord,
    SQLiteChunkExplorer,
)


class ChunkResponse(BaseModel):
    """Expose one stored chunk and its source metadata to the dashboard."""

    model_config = ConfigDict(from_attributes=True)

    chunk_id: str
    source_id: str
    source_document_id: str
    chunk_index: int
    chunk_text: str
    published_at: str | None
    speaker_name: str | None
    talker_id: str | None
    party: str | None
    electorate: str | None
    house: str | None
    chamber: str | None
    bill_ids: list[str]
    debate_category: str | None
    debate_titles: list[str]
    speech_part_type: str | None
    speech_id: str | None


class ChunkPageResponse(BaseModel):
    """Expose a paginated set of chunk records."""

    model_config = ConfigDict(from_attributes=True)

    items: list[ChunkResponse]
    page: int
    page_size: int
    total: int


class SpeakerResponse(BaseModel):
    """Expose a speaker profile and the size of their chunk evidence."""

    model_config = ConfigDict(from_attributes=True)

    talker_id: str
    speaker_name: str
    party: str | None
    electorate: str | None
    house: str | None
    chunk_count: int
    speech_count: int


class SpeakerPageResponse(BaseModel):
    """Expose a paginated set of speakers."""

    model_config = ConfigDict(from_attributes=True)

    items: list[SpeakerResponse]
    page: int
    page_size: int
    total: int


class BillResponse(BaseModel):
    """Expose one bill identifier and the current chunk records tagged with it."""

    model_config = ConfigDict(from_attributes=True)

    bill_id: str
    associated_debate_title: str | None
    chunk_count: int
    source_document_count: int
    speaker_count: int
    latest_date: str | None


class BillPageResponse(BaseModel):
    """Expose a paginated set of bill references."""

    model_config = ConfigDict(from_attributes=True)

    items: list[BillResponse]
    page: int
    page_size: int
    total: int


class PartyCountResponse(BaseModel):
    """Expose the current chunk count for one party."""

    model_config = ConfigDict(from_attributes=True)

    party: str
    chunk_count: int


class CorpusOverviewResponse(BaseModel):
    """Expose counts and date coverage for the current chunk corpus."""

    model_config = ConfigDict(from_attributes=True)

    chunk_count: int
    speaker_count: int
    source_document_count: int
    bill_count: int
    first_date: str | None
    latest_date: str | None
    party_counts: list[PartyCountResponse]


def get_chunk_explorer(request: Request) -> SQLiteChunkExplorer:
    """Resolve the SQLite browse adapter from the application's lifespan state."""
    explorer = getattr(request.state, "chunk_explorer", None)
    if not isinstance(explorer, SQLiteChunkExplorer):
        raise HTTPException(
            status_code=503,
            detail="Chunk browsing is not configured for this application.",
        )
    return explorer


router = APIRouter(tags=["explore"])


@router.get("/explore/filters")
def read_filter_options(
    explorer: Annotated[SQLiteChunkExplorer, Depends(get_chunk_explorer)],
) -> dict[str, list[str]]:
    """Return available source and parliamentary metadata filter values."""
    return explorer.list_filter_options()


@router.get("/explore/overview", response_model=CorpusOverviewResponse)
def read_corpus_overview(
    explorer: Annotated[SQLiteChunkExplorer, Depends(get_chunk_explorer)],
) -> CorpusOverview:
    """Summarize current chunk and metadata counts for the dashboard landing page."""
    return explorer.overview()


@router.get("/explore/chunks", response_model=ChunkPageResponse)
def read_chunks(
    explorer: Annotated[SQLiteChunkExplorer, Depends(get_chunk_explorer)],
    source_id: str | None = None,
    party: str | None = None,
    electorate: str | None = None,
    house: str | None = None,
    category: str | None = None,
    speaker_id: str | None = None,
    bill_id: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    query: Annotated[str | None, Query(max_length=200)] = None,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
) -> ChunkPage:
    """Return current chunks that match the requested browse filters."""
    return explorer.list_chunks(
        ChunkFilters(
            source_id=source_id,
            party=party,
            electorate=electorate,
            house=house,
            category=category,
            speaker_id=speaker_id,
            bill_id=bill_id,
            date_from=date_from.isoformat() if date_from else None,
            date_to=date_to.isoformat() if date_to else None,
            query=query,
        ),
        page=page,
        page_size=page_size,
    )


@router.get("/explore/chunks/{chunk_id}", response_model=ChunkResponse)
def read_chunk(
    chunk_id: str,
    explorer: Annotated[SQLiteChunkExplorer, Depends(get_chunk_explorer)],
) -> ChunkRecord:
    """Return one current stored chunk or an explicit not-found response."""
    chunk = explorer.get_chunk(chunk_id)
    if chunk is None:
        raise HTTPException(status_code=404, detail="Chunk not found.")
    return chunk


@router.get("/explore/speakers", response_model=SpeakerPageResponse)
def read_speakers(
    explorer: Annotated[SQLiteChunkExplorer, Depends(get_chunk_explorer)],
    query: Annotated[str | None, Query(max_length=200)] = None,
    party: str | None = None,
    electorate: str | None = None,
    house: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
) -> SpeakerPage:
    """Return speakers ranked by chunks in the selected current corpus."""
    return explorer.list_speakers(
        query=query,
        party=party,
        electorate=electorate,
        house=house,
        date_from=date_from.isoformat() if date_from else None,
        date_to=date_to.isoformat() if date_to else None,
        page=page,
        page_size=page_size,
    )


@router.get("/explore/speakers/{talker_id}", response_model=SpeakerResponse)
def read_speaker(
    talker_id: str,
    explorer: Annotated[SQLiteChunkExplorer, Depends(get_chunk_explorer)],
) -> SpeakerRecord:
    """Return one speaker's latest stored profile or an explicit not-found response."""
    speaker = explorer.get_speaker(talker_id)
    if speaker is None:
        raise HTTPException(status_code=404, detail="Speaker not found.")
    return speaker


@router.get("/explore/bills", response_model=BillPageResponse)
def read_bills(
    explorer: Annotated[SQLiteChunkExplorer, Depends(get_chunk_explorer)],
    house: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    query: Annotated[str | None, Query(max_length=200)] = None,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
) -> BillPage:
    """Return bill references aggregated from filtered current chunk metadata."""
    return explorer.list_bills(
        ChunkFilters(
            house=house,
            date_from=date_from.isoformat() if date_from else None,
            date_to=date_to.isoformat() if date_to else None,
            query=query,
        ),
        page=page,
        page_size=page_size,
    )


@router.get("/explore/bills/{bill_id}", response_model=BillResponse)
def read_bill(
    bill_id: str,
    explorer: Annotated[SQLiteChunkExplorer, Depends(get_chunk_explorer)],
) -> BillRecord:
    """Return a bill reference summary or an explicit not-found response."""
    bill = explorer.get_bill(bill_id)
    if bill is None:
        raise HTTPException(status_code=404, detail="Bill reference not found.")
    return bill
