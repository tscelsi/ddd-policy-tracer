"""Verify claim search end to end on a real database, with a scripted embedding model."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Literal

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ddd_policy_tracer.api.claims import router
from ddd_policy_tracer.completion.claim_search.models import (
    ClaimFilters,
    ClaimSort,
    ClaimsUnavailableError,
)
from ddd_policy_tracer.completion.claim_search.reading import RuleBasedQuestionReader
from ddd_policy_tracer.completion.claim_search.service_layer import ClaimSearchService
from ddd_policy_tracer.completion.claim_search.sqlite_claims import SQLiteClaimIndex
from ddd_policy_tracer.enrichment.claims.indexing import SQLiteClaimIndexWriter, index_claims
from ddd_policy_tracer.enrichment.claims.models import ClaimKind
from ddd_policy_tracer.enrichment.claims.repository import SQLiteClaimRepository
from ddd_policy_tracer.ingestion.hansard.models import (
    ChamberType,
    HouseType,
    PartType,
    SpeechPart,
    SpeechPartType,
    Talker,
)
from ddd_policy_tracer.ingestion.hansard.part_repository import SQLitePartRepository
from ddd_policy_tracer.ingestion.hansard.talker_repository import SQLiteTalkerRepository
from ddd_policy_tracer.utils.db_manager import DbManager

TODAY = date(2026, 12, 31)
TALKERS = [
    Talker(
        id="hogan",
        name="Hogan, Kevin John MP",
        first_name="Kevin",
        last_name="Hogan",
        electorate="Page",
        party="NATS",
    ),
    Talker(
        id="green",
        name="Green, Nita Senator",
        first_name="Nita",
        last_name="Green",
        electorate="Queensland",
        party="ALP",
    ),
]


class FakeEmbedder:
    """Place texts on two axes: climate targets, and everything else."""

    def __init__(self) -> None:
        """Start with nothing embedded."""
        self.embedded: list[str] = []

    def embed_one(
        self,
        text: str,
        prompt_name: Literal["query", "document"] = "document",
        return_tensor: bool = False,
    ) -> list[float]:
        """Return a vector near the climate axis for climate texts."""
        return [1.0, 0.1] if "net zero" in text or "emissions" in text else [0.0, 1.0]

    def embed_many(
        self,
        texts: list[str],
        prompt_name: Literal["query", "document"] = "document",
        return_tensor: bool = False,
    ) -> list[list[float]]:
        """Embed several texts and remember them."""
        self.embedded.extend(texts)
        return [self.embed_one(text) for text in texts]


# claim ID, speaker, party on the day, date, kind, voice, quote, restatement
CLAIMS = [
    ("c1", "hogan", "NATS", "2024-03-27", "position", "own",
     "We want this country to do its job by meeting net zero.", "Australia should meet net zero."),
    ("c2", "hogan", "NATS", "2025-11-05", "argument", "own",
     "This plan is a disaster.", "Labor's plan to cut emissions is an economic disaster."),
    ("c3", "green", "ALP", "2024-05-15", "commitment", "own",
     "We will get there by 2050.", "Labor will reach net zero emissions by 2050."),
    ("c4", "green", "ALP", "2025-08-26", "position", "reported",
     "They want to scrap it.", "The Nationals want to scrap net zero."),
    ("c5", "green", "ALP", "2025-08-26", "commitment", "own",
     "We will build more homes.", "Labor will build more homes."),
]  # fmt: skip


async def _build(path: Path, *, index: bool = True) -> FakeEmbedder:
    """Save the claims, with one saved speech behind the first, and index them."""
    manager = DbManager(str(path))
    embedder = FakeEmbedder()
    connection = await manager.get_db()
    try:
        await SQLiteTalkerRepository(manager).save_talkers(TALKERS)
        await SQLitePartRepository(manager).replace_sitting_day_parts([_part()])
        await SQLiteClaimRepository(manager).prepare()
        await connection.executemany(
            """
            INSERT INTO claims (
                claim_id, talker_id, party, date, kind, voice, quote, restated, speech_id,
                speech_checksum, part_id, part_checksum, start_char, end_char, house, chamber,
                extractor_version, is_current
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, '', 0, 5, 'hor', 'main', 'v1', 1)
            """,
            [(*claim, f"speech-{claim[1]}-{claim[3]}", _part().part_id) for claim in CLAIMS],
        )
        await connection.commit()
        if index:
            await index_claims(index=SQLiteClaimIndexWriter(manager), embedder=embedder)
    finally:
        await connection.close()
    return embedder


def _part() -> SpeechPart:
    """Build a saved speech part."""
    return SpeechPart(
        date=date(2024, 3, 27),
        bill_ids=[],
        house=HouseType.HOR,
        chamber=ChamberType.HOR_MAIN,
        type=PartType.SPEECH,
        debate_category="BILLS",
        debate_seq=1,
        subdebate_1_title="Climate Bill 2024",
        subdebate_1_seq=1,
        speech_seq=0,
        part_seq=0,
        talker_id="hogan",
        speech_content="We want this country to do its job by meeting net zero.",
        speech_part_type=SpeechPartType.SPEECH,
    )


def _service(path: Path) -> ClaimSearchService:
    """Build the search over a database."""
    return ClaimSearchService(
        index=SQLiteClaimIndex(path),
        embedding_service=FakeEmbedder(),
        reader=RuleBasedQuestionReader(TALKERS),
        min_similarity=0.8,
    )


@pytest.fixture
def database(tmp_path: Path) -> Path:
    """Provide a database of indexed claims."""
    path = tmp_path / "hansard.db"
    asyncio.run(_build(path))
    return path


def _found(service: ClaimSearchService, question: str, **filters: object) -> list[str]:
    """Return the claims a search finds, oldest first."""
    chosen = ClaimFilters(**filters) if filters else None  # type: ignore[arg-type]
    result = service.search(question, today=TODAY, filters=chosen, sort=ClaimSort.OLDEST)
    return [claim.claim_id for claim in result.items]


def test_claim_is_found_by_meaning_when_its_words_do_not_name_the_topic(database: Path) -> None:
    """Match the restatement, so "this plan" leads to net zero, and leave out other topics."""
    assert _found(_service(database), "net zero") == ["c1", "c3", "c2"]


def test_claim_is_found_by_keyword_when_its_meaning_is_not_close(database: Path) -> None:
    """Match every word of the topic, allowing for word endings."""
    assert _found(_service(database), "building homes") == ["c5"]


def test_question_sets_the_filters(database: Path) -> None:
    """Search the member and period a question names."""
    result = _service(database).search(
        "What did Kevin Hogan say about net zero in 2025?",
        today=TODAY,
    )

    assert [claim.claim_id for claim in result.items] == ["c2"]
    assert result.reading.filters.talker_ids == ("hogan",)


def test_chosen_filters_replace_the_ones_read_from_the_question(database: Path) -> None:
    """Keep the topic but let the reader widen or change everything else."""
    question = "What did Kevin Hogan say about net zero in 2025?"

    assert _found(_service(database), question, parties=("labor",)) == ["c3"]


def test_reported_views_are_left_out_unless_asked_for(database: Path) -> None:
    """Do not show a view someone described as if they held it."""
    service = _service(database)

    assert "c4" not in _found(service, "net zero")
    assert "c4" in _found(service, "net zero", include_reported=True)


def test_kind_and_party_filters_work_without_a_question(database: Path) -> None:
    """Browse claims with filters alone."""
    service = _service(database)

    assert _found(service, "", kind=ClaimKind.COMMITMENT) == ["c3", "c5"]
    assert _found(service, "", parties=("coalition",)) == ["c1", "c2"]


def test_counts_cover_every_match_and_not_only_the_page(database: Path) -> None:
    """Count claims, speeches and quarters across the whole result."""
    result = _service(database).search("net zero", today=TODAY, page=2, page_size=2)

    assert (len(result.items), result.total, result.speech_count) == (1, 3, 3)
    assert [(count.quarter, count.party, count.claim_count) for count in result.timeline] == [
        ("2024-Q1", "NATS", 1),
        ("2024-Q2", "ALP", 1),
        ("2025-Q4", "NATS", 1),
    ]


def test_options_say_how_much_has_been_read(database: Path) -> None:
    """List only members and parties with claims, and the speeches behind them."""
    options = _service(database).options()

    assert [(speaker.value, speaker.label) for speaker in options.speakers] == [
        ("green", "Nita Green"),
        ("hogan", "Kevin Hogan"),
    ]
    assert [party.value for party in options.parties] == ["labor", "coalition", "nationals"]
    assert (options.claim_count, options.speeches_saved) == (5, 1)


def test_replaced_claims_are_not_found(database: Path) -> None:
    """Search only current claims, even when older ones are still indexed."""
    with sqlite3.connect(database) as connection:
        connection.execute("UPDATE claims SET is_current = 0 WHERE claim_id = 'c1'")

    assert _found(_service(database), "net zero") == ["c3", "c2"]


def test_indexing_again_embeds_only_new_claims(tmp_path: Path) -> None:
    """Carry on where an earlier run stopped."""
    path = tmp_path / "hansard.db"
    assert len(asyncio.run(_build(path)).embedded) == len(CLAIMS)
    with sqlite3.connect(path) as connection:
        connection.execute("DELETE FROM claim_embeddings WHERE claim_id = 'c5'")
        connection.execute("DELETE FROM claims_fts WHERE claim_id = 'c5'")
    embedder = FakeEmbedder()

    async def run() -> int:
        """Index with a fresh connection."""
        manager = DbManager(str(path))
        connection = await manager.get_db()
        try:
            return await index_claims(index=SQLiteClaimIndexWriter(manager), embedder=embedder)
        finally:
            await connection.close()

    assert asyncio.run(run()) == 1
    assert embedder.embedded == ["Labor will build more homes."]


def test_unindexed_claims_are_reported(tmp_path: Path) -> None:
    """Say what to run instead of showing an empty search."""
    path = tmp_path / "hansard.db"
    asyncio.run(_build(path, index=False))

    with pytest.raises(ClaimsUnavailableError, match="claims index"):
        _service(path).options()


def test_http_search_returns_the_reading_and_where_each_quote_is(database: Path) -> None:
    """Expose the reading, the quote's place in its speech, and chosen filters."""

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[dict[str, object], None]:
        """Provide the search to the routes."""
        yield {"claim_search_service": _service(database)}

    app = FastAPI(lifespan=lifespan)
    app.include_router(router, prefix="/api")
    with TestClient(app) as client:
        read = client.get("/api/claims", params={"question": "What did Hogan say on net zero?"})
        chosen = client.get(
            "/api/claims",
            params={"question": "net zero", "filtered": True, "party": "labor,greens"},
        )
        wrong = client.get(
            "/api/claims",
            params={"filtered": True, "date_from": "2025-02-01", "date_to": "2025-01-01"},
        )
        options = client.get("/api/claims/options")

    body = read.json()
    assert body["reading"]["topic"] == "net zero"
    assert body["reading"]["filters"]["talker_ids"] == ["hogan"]
    first = next(item for item in body["items"] if item["claim_id"] == "c1")
    assert (first["start_char"], first["end_char"]) == (0, 5)
    assert (first["speaker_name"], first["debate_title"]) == ("Kevin Hogan", "Climate Bill 2024")
    assert [item["claim_id"] for item in chosen.json()["items"]] == ["c3"]
    assert wrong.status_code == 422
    assert options.json()["claim_count"] == 5
    assert json.dumps(options.json())
