"""HTTP adapter for browsing Hansard speeches rebuilt from their stored parts."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from typing import Annotated, TypeVar

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict

from ddd_policy_tracer.completion.retrieval.sqlite_divisions import (
    DebateRecord,
    DivisionFilters,
    DivisionPage,
    DivisionRecord,
    DivisionSort,
    MemberVotingRecord,
)
from ddd_policy_tracer.completion.retrieval.sqlite_explorer import (
    BillDebateSummary,
    BillPage,
    BillRecord,
    BillSort,
    CorpusOverview,
    MemberActivity,
    ProceedingsPage,
    SittingDaySummary,
    SortDirection,
    SpeakerPage,
    SpeakerRecord,
    SpeakerSort,
    SpeakingTimeline,
    SpeechCorpusUnavailableError,
    SpeechFilters,
    SpeechPage,
    SpeechRecord,
    SpeechSort,
    SQLiteSpeechExplorer,
)

T = TypeVar("T")


class SpeechSummaryResponse(BaseModel):
    """Expose one speech in a result list with its speaker and opening words."""

    model_config = ConfigDict(from_attributes=True)

    speech_id: str
    debate_id: str
    date: str
    house: str
    chamber: str
    debate_category: str
    debate_titles: list[str]
    bill_ids: list[str]
    talker_id: str
    speaker_name: str | None
    party: str | None
    electorate: str | None
    opening_text: str
    part_count: int
    interjection_count: int


class SpeechPageResponse(BaseModel):
    """Expose a paginated set of speeches."""

    model_config = ConfigDict(from_attributes=True)

    items: list[SpeechSummaryResponse]
    page: int
    page_size: int
    total: int


class SpeechPartResponse(BaseModel):
    """Expose one ordered part of a speech and who said it."""

    model_config = ConfigDict(from_attributes=True)

    part_id: str
    part_seq: int
    speech_part_type: str
    talker_id: str | None
    speaker_name: str | None
    party: str | None
    electorate: str | None
    content: str


class SpeechResponse(BaseModel):
    """Expose a whole speech with its interjections and continuations in order."""

    model_config = ConfigDict(from_attributes=True)

    speech_id: str
    debate_id: str
    date: str
    house: str
    chamber: str
    debate_category: str
    debate_titles: list[str]
    bill_ids: list[str]
    talker_id: str
    speaker_name: str | None
    party: str | None
    electorate: str | None
    parts: list[SpeechPartResponse]


class SpeakerResponse(BaseModel):
    """Expose a member and how often they spoke or interjected."""

    model_config = ConfigDict(from_attributes=True)

    talker_id: str
    speaker_name: str
    party: str | None
    electorate: str | None
    house: str | None
    speech_count: int
    interjection_count: int
    latest_date: str | None


class SpeakingDayResponse(BaseModel):
    """Expose the speeches one member gave on one sitting day, in one chamber."""

    model_config = ConfigDict(from_attributes=True)

    date: str
    house: str
    chamber: str
    speech_count: int


class SpeakingTimelineResponse(BaseModel):
    """Expose when a member gave their speeches, per sitting day and chamber."""

    model_config = ConfigDict(from_attributes=True)

    talker_id: str
    sittings: list[SpeakingDayResponse]


class SpeakerPageResponse(BaseModel):
    """Expose a paginated set of speakers."""

    model_config = ConfigDict(from_attributes=True)

    items: list[SpeakerResponse]
    page: int
    page_size: int
    total: int


class BillResponse(BaseModel):
    """Expose one bill reference and the speeches given in its debates."""

    model_config = ConfigDict(from_attributes=True)

    bill_id: str
    associated_debate_title: str | None
    speech_count: int
    speaker_count: int
    sitting_day_count: int
    latest_date: str | None


class BillPageResponse(BaseModel):
    """Expose a paginated set of bill references."""

    model_config = ConfigDict(from_attributes=True)

    items: list[BillResponse]
    page: int
    page_size: int
    total: int


class BillSittingResponse(BaseModel):
    """Expose one sitting day, in one chamber, on which a bill was debated."""

    model_config = ConfigDict(from_attributes=True)

    date: str
    house: str
    chamber: str
    speech_count: int
    speaker_count: int


class BillPartyShareResponse(BaseModel):
    """Expose how much one party contributed to a bill's debates."""

    model_config = ConfigDict(from_attributes=True)

    party: str | None
    speech_count: int
    speaker_count: int
    word_count: int


class BillSpeakerResponse(BaseModel):
    """Expose one member's speeches and interruptions in a bill's debates."""

    model_config = ConfigDict(from_attributes=True)

    talker_id: str
    speaker_name: str
    party: str | None
    speech_count: int
    word_count: int
    interjections_made: int
    interjections_received: int
    first_date: str
    latest_date: str


class BillStageResponse(BaseModel):
    """Expose one stage of a bill's debates."""

    model_config = ConfigDict(from_attributes=True)

    title: str
    speech_count: int
    first_date: str
    latest_date: str


class InterjectionFlowResponse(BaseModel):
    """Expose how often one party's members interjected on another party's speeches."""

    model_config = ConfigDict(from_attributes=True)

    from_party: str
    to_party: str
    count: int


class BillDebateSummaryResponse(BaseModel):
    """Expose where, when, and by whom a bill was debated."""

    model_config = ConfigDict(from_attributes=True)

    bill_id: str
    word_count: int
    interjection_count: int
    sittings: list[BillSittingResponse]
    parties: list[BillPartyShareResponse]
    speakers: list[BillSpeakerResponse]
    stages: list[BillStageResponse]
    interjections: list[InterjectionFlowResponse]


class MemberDayResponse(BaseModel):
    """Expose the speeches one member gave on one sitting date."""

    model_config = ConfigDict(from_attributes=True)

    date: str
    speech_count: int


class MemberActivityRecordResponse(BaseModel):
    """Expose what one member did in a period, and their speeches in the period before."""

    model_config = ConfigDict(from_attributes=True)

    talker_id: str
    speaker_name: str
    party: str | None
    electorate: str | None
    speech_count: int
    word_count: int
    sitting_day_count: int
    interjections_made: int
    interjections_received: int
    previous_speech_count: int
    days: list[MemberDayResponse]


class BillVoiceResponse(BaseModel):
    """Expose one member's speeches on a bill within a period."""

    model_config = ConfigDict(from_attributes=True)

    talker_id: str
    speaker_name: str
    party: str | None
    speech_count: int
    word_count: int


class ActiveBillResponse(BaseModel):
    """Expose a bill debated in a period and the members who said most on it."""

    model_config = ConfigDict(from_attributes=True)

    bill_id: str
    title: str | None
    speech_count: int
    speaker_count: int
    word_count: int
    latest_date: str
    voices: list[BillVoiceResponse]


class MemberActivityResponse(BaseModel):
    """Expose which members were most active in a period, and on what."""

    model_config = ConfigDict(from_attributes=True)

    date_from: str | None
    date_to: str | None
    previous_from: str | None
    previous_to: str | None
    sitting_dates: list[str]
    speech_count: int
    speaker_count: int
    word_count: int
    interjection_count: int
    members: list[MemberActivityRecordResponse]
    risers: list[MemberActivityRecordResponse]
    interjectors: list[MemberActivityRecordResponse]
    interrupted: list[MemberActivityRecordResponse]
    bills: list[ActiveBillResponse]
    parties: list[BillPartyShareResponse]


class PartyWordsResponse(BaseModel):
    """Expose the words one party's members said in a debate."""

    model_config = ConfigDict(from_attributes=True)

    party: str | None
    word_count: int


class SittingSpeechResponse(BaseModel):
    """Expose one speech given on a sitting date, with its length and interruptions."""

    model_config = ConfigDict(from_attributes=True)

    speech_id: str
    house: str
    chamber: str
    debate_category: str
    title: str
    talker_id: str
    speaker_name: str
    party: str | None
    word_count: int
    interjection_count: int


class SittingDebateResponse(BaseModel):
    """Expose one item of business taken in one chamber on a sitting date."""

    model_config = ConfigDict(from_attributes=True)

    debate_id: str
    house: str
    chamber: str
    debate_category: str
    title: str
    topics: list[str]
    bill_ids: list[str]
    speech_count: int
    speaker_count: int
    word_count: int
    interjection_count: int
    parties: list[PartyWordsResponse]
    division_count: int


class SittingChamberResponse(BaseModel):
    """Expose one chamber's sitting on a date."""

    model_config = ConfigDict(from_attributes=True)

    house: str
    chamber: str
    debate_count: int
    speech_count: int
    speaker_count: int
    word_count: int
    interjection_count: int


class SittingDaySummaryResponse(BaseModel):
    """Expose what Parliament did on one date, across every house that sat."""

    model_config = ConfigDict(from_attributes=True)

    date: str
    previous_date: str | None
    next_date: str | None
    speech_count: int
    speaker_count: int
    word_count: int
    interjection_count: int
    bill_ids: list[str]
    chambers: list[SittingChamberResponse]
    debates: list[SittingDebateResponse]
    parties: list[BillPartyShareResponse]
    speakers: list[BillSpeakerResponse]
    interjections: list[InterjectionFlowResponse]
    liveliest_speeches: list[SittingSpeechResponse]


class PartyCountResponse(BaseModel):
    """Expose the number of speeches given by one party's members."""

    model_config = ConfigDict(from_attributes=True)

    party: str
    speech_count: int


class CorpusOverviewResponse(BaseModel):
    """Expose counts and date coverage for the stored speeches."""

    model_config = ConfigDict(from_attributes=True)

    speech_count: int
    speaker_count: int
    sitting_day_count: int
    bill_count: int
    first_date: str | None
    latest_date: str | None
    party_counts: list[PartyCountResponse]


class DivisionSummaryResponse(BaseModel):
    """Expose one division in a list: what was voted on, when, and how it went."""

    model_config = ConfigDict(from_attributes=True)

    division_id: str
    debate_id: str
    date: str
    time: str | None
    house: str
    chamber: str
    debate_category: str
    title: str
    stage: str | None
    bill_ids: list[str]
    aye_count: int
    noe_count: int
    pair_count: int
    result: str
    outcome: str
    question: str | None


class DivisionPageResponse(BaseModel):
    """Expose a paginated set of divisions."""

    model_config = ConfigDict(from_attributes=True)

    items: list[DivisionSummaryResponse]
    page: int
    page_size: int
    total: int


class PartyVoteResponse(BaseModel):
    """Expose how one party's members voted in a division."""

    model_config = ConfigDict(from_attributes=True)

    party: str | None
    aye_count: int
    noe_count: int
    pair_count: int


class DivisionVoterResponse(BaseModel):
    """Expose one recorded vote and whether it went against the voter's party."""

    model_config = ConfigDict(from_attributes=True)

    talker_id: str | None
    name: str
    party: str | None
    electorate: str | None
    vote: str
    against_party: bool


class DivisionResponse(BaseModel):
    """Expose one division with each party's line and every recorded vote."""

    model_config = ConfigDict(from_attributes=True)

    division: DivisionSummaryResponse
    parties: list[PartyVoteResponse]
    voters: list[DivisionVoterResponse]
    unmatched_count: int


class MemberVoteResponse(BaseModel):
    """Expose one member's vote in one division."""

    model_config = ConfigDict(from_attributes=True)

    division: DivisionSummaryResponse
    vote: str
    against_party: bool


class MemberVotingRecordResponse(BaseModel):
    """Expose how a member voted across divisions, with one page of their votes."""

    model_config = ConfigDict(from_attributes=True)

    talker_id: str
    division_count: int
    aye_count: int
    noe_count: int
    pair_count: int
    against_party_count: int
    items: list[MemberVoteResponse]
    page: int
    page_size: int
    total: int


class DebateItemResponse(BaseModel):
    """Expose one step of an item of business: a speech or a division, in running order."""

    model_config = ConfigDict(from_attributes=True)

    kind: str
    topic: str | None
    stage: str | None
    speech: SpeechSummaryResponse | None
    division: DivisionResponse | None


class DebateResponse(BaseModel):
    """Expose one item of business with its speeches and divisions in the order taken."""

    model_config = ConfigDict(from_attributes=True)

    debate_id: str
    date: str
    house: str
    chamber: str
    debate_category: str
    title: str
    topics: list[str]
    bill_ids: list[str]
    speech_count: int
    division_count: int
    items: list[DebateItemResponse]


class ProceedingItemResponse(BaseModel):
    """Expose one step of the proceedings: a speech, or a division with its votes."""

    model_config = ConfigDict(from_attributes=True)

    kind: str
    debate_id: str
    topic: str | None
    stage: str | None
    speech: SpeechSummaryResponse | None
    division: DivisionResponse | None


class ProceedingsPageResponse(BaseModel):
    """Expose one page of speeches and divisions in the order they were taken."""

    model_config = ConfigDict(from_attributes=True)

    items: list[ProceedingItemResponse]
    page: int
    page_size: int
    total: int


def get_speech_explorer(request: Request) -> SQLiteSpeechExplorer:
    """Resolve the SQLite speech browse adapter from the application's lifespan state."""
    explorer = getattr(request.state, "speech_explorer", None)
    if not isinstance(explorer, SQLiteSpeechExplorer):
        raise HTTPException(
            status_code=503,
            detail="Speech browsing is not configured for this application.",
        )
    return explorer


def _browse[T](query: Callable[[], T]) -> T:
    """Run a browse query, reporting a database without saved speech parts as unavailable."""
    try:
        return query()
    except SpeechCorpusUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


Explorer = Annotated[SQLiteSpeechExplorer, Depends(get_speech_explorer)]

router = APIRouter(tags=["explore"])


@router.get("/explore/filters")
def read_filter_options(explorer: Explorer) -> dict[str, list[str]]:
    """Return available speaker and debate metadata filter values."""
    return _browse(explorer.list_filter_options)


@router.get("/explore/overview", response_model=CorpusOverviewResponse)
def read_corpus_overview(explorer: Explorer) -> CorpusOverview:
    """Summarize stored speeches for the dashboard landing page."""
    return _browse(explorer.overview)


@router.get("/explore/speeches", response_model=SpeechPageResponse)
def read_speeches(
    explorer: Explorer,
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
    sort: SpeechSort = SpeechSort.DATE,
    direction: SortDirection = SortDirection.DESC,
) -> SpeechPage:
    """Return speeches that match the requested browse filters, in the chosen order."""
    filters = SpeechFilters(
        party=party,
        electorate=electorate,
        house=house,
        category=category,
        speaker_id=speaker_id,
        bill_id=bill_id,
        date_from=date_from.isoformat() if date_from else None,
        date_to=date_to.isoformat() if date_to else None,
        query=query,
    )
    return _browse(
        lambda: explorer.list_speeches(
            filters,
            page=page,
            page_size=page_size,
            sort=sort,
            direction=direction,
        ),
    )


@router.get("/explore/speeches/{speech_id}", response_model=SpeechResponse)
def read_speech(speech_id: str, explorer: Explorer) -> SpeechRecord:
    """Return one whole speech with its interjections, or an explicit not-found response."""
    speech = _browse(lambda: explorer.get_speech(speech_id))
    if speech is None:
        raise HTTPException(status_code=404, detail="Speech not found.")
    return speech


@router.get("/explore/speakers", response_model=SpeakerPageResponse)
def read_speakers(
    explorer: Explorer,
    query: Annotated[str | None, Query(max_length=200)] = None,
    party: str | None = None,
    electorate: str | None = None,
    house: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
    sort: SpeakerSort = SpeakerSort.NAME,
    direction: SortDirection = SortDirection.ASC,
) -> SpeakerPage:
    """Return members who gave speeches matching the selected filters, in the chosen order."""
    return _browse(
        lambda: explorer.list_speakers(
            query=query,
            party=party,
            electorate=electorate,
            house=house,
            date_from=date_from.isoformat() if date_from else None,
            date_to=date_to.isoformat() if date_to else None,
            page=page,
            page_size=page_size,
            sort=sort,
            direction=direction,
        ),
    )


@router.get("/explore/activity", response_model=MemberActivityResponse)
def read_member_activity(
    explorer: Explorer,
    query: Annotated[str | None, Query(max_length=200)] = None,
    party: str | None = None,
    electorate: str | None = None,
    house: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
) -> MemberActivity:
    """Return who was most active in a period (by default the latest 90 days), and on what."""
    return _browse(
        lambda: explorer.get_member_activity(
            query=query,
            party=party,
            electorate=electorate,
            house=house,
            date_from=date_from.isoformat() if date_from else None,
            date_to=date_to.isoformat() if date_to else None,
        ),
    )


@router.get("/explore/speakers/{talker_id}", response_model=SpeakerResponse)
def read_speaker(talker_id: str, explorer: Explorer) -> SpeakerRecord:
    """Return one member's stored profile or an explicit not-found response."""
    speaker = _browse(lambda: explorer.get_speaker(talker_id))
    if speaker is None:
        raise HTTPException(status_code=404, detail="Speaker not found.")
    return speaker


@router.get("/explore/speakers/{talker_id}/timeline", response_model=SpeakingTimelineResponse)
def read_speaking_timeline(talker_id: str, explorer: Explorer) -> SpeakingTimeline:
    """Return when a member gave their speeches; empty for a member who never gave one."""
    return _browse(lambda: explorer.get_speaking_timeline(talker_id))


@router.get("/explore/bills", response_model=BillPageResponse)
def read_bills(
    explorer: Explorer,
    house: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    query: Annotated[str | None, Query(max_length=200)] = None,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
    sort: BillSort = BillSort.SPEECHES,
    direction: SortDirection = SortDirection.DESC,
) -> BillPage:
    """Return bill references aggregated from the speeches in their debates, in the chosen order."""
    filters = SpeechFilters(
        house=house,
        date_from=date_from.isoformat() if date_from else None,
        date_to=date_to.isoformat() if date_to else None,
        query=query,
    )
    return _browse(
        lambda: explorer.list_bills(
            filters,
            page=page,
            page_size=page_size,
            sort=sort,
            direction=direction,
        ),
    )


@router.get("/explore/bills/{bill_id}", response_model=BillResponse)
def read_bill(bill_id: str, explorer: Explorer) -> BillRecord:
    """Return a bill reference summary or an explicit not-found response."""
    bill = _browse(lambda: explorer.get_bill(bill_id))
    if bill is None:
        raise HTTPException(status_code=404, detail="Bill reference not found.")
    return bill


@router.get("/explore/bills/{bill_id}/summary", response_model=BillDebateSummaryResponse)
def read_bill_debate_summary(bill_id: str, explorer: Explorer) -> BillDebateSummary:
    """Return where, when, and by whom a bill was debated, or an explicit not-found response."""
    summary = _browse(lambda: explorer.get_bill_debate_summary(bill_id))
    if summary is None:
        raise HTTPException(status_code=404, detail="Bill reference not found.")
    return summary


@router.get("/explore/sittings/latest", response_model=SittingDaySummaryResponse)
def read_latest_sitting_day(explorer: Explorer) -> SittingDaySummary:
    """Return what Parliament did on the most recent date with saved speeches."""

    def latest() -> SittingDaySummary | None:
        latest_date = explorer.latest_sitting_date()
        return explorer.get_sitting_day_summary(latest_date) if latest_date else None

    summary = _browse(latest)
    if summary is None:
        raise HTTPException(status_code=404, detail="No sitting days are saved yet.")
    return summary


@router.get("/explore/sittings/{sitting_date}", response_model=SittingDaySummaryResponse)
def read_sitting_day(sitting_date: date, explorer: Explorer) -> SittingDaySummary:
    """Return what Parliament did on one date, or an explicit not-found response."""
    summary = _browse(lambda: explorer.get_sitting_day_summary(sitting_date.isoformat()))
    if summary is None:
        raise HTTPException(status_code=404, detail="Parliament did not sit on that date.")
    return summary


@router.get("/explore/divisions", response_model=DivisionPageResponse)
def read_divisions(
    explorer: Explorer,
    house: str | None = None,
    outcome: str | None = None,
    bill_id: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    query: Annotated[str | None, Query(max_length=200)] = None,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
    sort: DivisionSort = DivisionSort.DATE,
    direction: SortDirection = SortDirection.DESC,
) -> DivisionPage:
    """Return divisions matching the selected filters, newest first unless asked otherwise."""
    filters = DivisionFilters(
        house=house,
        outcome=outcome,
        bill_id=bill_id,
        date_from=date_from.isoformat() if date_from else None,
        date_to=date_to.isoformat() if date_to else None,
        query=query,
    )
    return _browse(
        lambda: explorer.list_divisions(
            filters,
            page=page,
            page_size=page_size,
            sort=sort,
            direction=direction,
        ),
    )


@router.get("/explore/divisions/{division_id}", response_model=DivisionResponse)
def read_division(division_id: str, explorer: Explorer) -> DivisionRecord:
    """Return one division with every recorded vote, or an explicit not-found response."""
    division = _browse(lambda: explorer.get_division(division_id))
    if division is None:
        raise HTTPException(status_code=404, detail="Division not found.")
    return division


@router.get("/explore/speakers/{talker_id}/votes", response_model=MemberVotingRecordResponse)
def read_member_votes(
    talker_id: str,
    explorer: Explorer,
    against_party: bool = False,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
) -> MemberVotingRecord:
    """Return how a member voted in divisions; empty for a member with no recorded votes."""
    return _browse(
        lambda: explorer.get_member_votes(
            talker_id,
            page=page,
            page_size=page_size,
            against_party_only=against_party,
        ),
    )


@router.get("/explore/debates/{debate_id}", response_model=DebateResponse)
def read_debate(debate_id: str, explorer: Explorer) -> DebateRecord:
    """Return one item of business with its speeches and divisions in running order."""
    debate = _browse(lambda: explorer.get_debate(debate_id))
    if debate is None:
        raise HTTPException(status_code=404, detail="Debate not found.")
    return debate


@router.get("/explore/proceedings", response_model=ProceedingsPageResponse)
def read_proceedings(
    explorer: Explorer,
    bill_id: Annotated[str | None, Query(max_length=100)] = None,
    debate: Annotated[str | None, Query(max_length=100)] = None,
    date_from: date | None = None,
    date_to: date | None = None,
    query: Annotated[str | None, Query(max_length=200)] = None,
    divisions: bool = True,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 20,
    direction: SortDirection = SortDirection.ASC,
) -> ProceedingsPage:
    """Return the speeches and, unless hidden, the divisions of a bill or one debate, in order."""
    if bill_id is None and debate is None:
        raise HTTPException(status_code=422, detail="Name a bill_id, a debate, or both.")
    filters = SpeechFilters(
        date_from=date_from.isoformat() if date_from else None,
        date_to=date_to.isoformat() if date_to else None,
        query=query,
    )
    return _browse(
        lambda: explorer.list_proceedings(
            filters,
            bill_id=bill_id,
            debate=debate,
            include_divisions=divisions,
            page=page,
            page_size=page_size,
            direction=direction,
        ),
    )
