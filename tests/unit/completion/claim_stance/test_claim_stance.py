"""Verify stance labelling on a real database, with scripted models."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pytest

from ddd_policy_tracer.completion.claim_search.models import ClaimFilters
from ddd_policy_tracer.completion.claim_search.reading import RuleBasedQuestionReader
from ddd_policy_tracer.completion.claim_search.service_layer import ClaimSearchService
from ddd_policy_tracer.completion.claim_search.sqlite_claims import SQLiteClaimIndex
from ddd_policy_tracer.completion.claim_stance.evaluation import StanceAnswer, score_stances
from ddd_policy_tracer.completion.claim_stance.labelling import StanceLabeller, render_batch
from ddd_policy_tracer.completion.claim_stance.models import (
    Assessment,
    ClaimToLabel,
    ContextKind,
    Stance,
    StanceBasis,
    StanceStatement,
    StatementProposal,
)
from ddd_policy_tracer.completion.claim_stance.proposing import StatementProposer
from ddd_policy_tracer.completion.claim_stance.repository import SQLiteStanceRepository
from ddd_policy_tracer.completion.claim_stance.service_layer import ClaimStanceService
from ddd_policy_tracer.enrichment.claims.indexing import SQLiteClaimIndexWriter, index_claims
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
from ddd_policy_tracer.utils.hashing import short_hash

TODAY = date(2027, 1, 1)
GOAL = StanceStatement("Australia should reach net zero by 2050", ContextKind.GOAL)
PLAN = StanceStatement("Labor's plan for net zero is good for Australia", ContextKind.HANDLING)
SPEECH = "I have thought about this. We should meet net zero. It matters to farmers."
TALKERS = [
    Talker(
        id=key,
        name=f"{last}, {first} MP",
        first_name=first,
        last_name=last,
        electorate="Page",
        party=party,
    )
    for key, first, last, party in (
        ("hogan", "Kevin", "Hogan", "NATS"),
        ("green", "Nita", "Green", "ALP"),
    )
]


class SameEmbedder:
    """Place every text at the same point, so each claim matches every topic."""

    def embed_one(
        self,
        text: str,
        prompt_name: str = "document",
        return_tensor: bool = False,
    ) -> list[float]:
        """Return the one vector."""
        return [1.0, 0.0]

    def embed_many(
        self,
        texts: list[str],
        prompt_name: str = "document",
        return_tensor: bool = False,
    ) -> list[list[float]]:
        """Return the one vector for each text."""
        return [self.embed_one(text) for text in texts]


class FakeProposer(StatementProposer):
    """Propose the goal and the plan, and remember what was asked."""

    version = "proposer"

    def __init__(self) -> None:
        """Start with nothing asked."""
        self.asked: list[tuple[str, list[StanceStatement], list[str]]] = []

    def propose(
        self,
        question: str,
        *,
        saved: Sequence[StanceStatement],
        claims: Sequence[str],
    ) -> StatementProposal:
        """Return the same two statements every time."""
        self.asked.append((question, list(saved), list(claims)))
        return StatementProposal(statements=(GOAL, PLAN), named=False)


class FakeLabeller(StanceLabeller):
    """Label every claim as support, and remember what was shown."""

    def __init__(self, *, version: str = "labeller", fail: bool = False) -> None:
        """Choose whether the provider works."""
        self._version = version
        self._fail = fail
        self.shown: list[tuple[str, ClaimToLabel]] = []

    @property
    def version(self) -> str:
        """Return the scripted version."""
        return self._version

    def label(
        self,
        statement: StanceStatement,
        claims: Sequence[ClaimToLabel],
    ) -> list[Assessment]:
        """Support everything, or fail."""
        if self._fail:
            raise RuntimeError("no credit")
        self.shown += [(statement.text, claim) for claim in claims]
        return [
            Assessment(claim.claim_id, Stance.SUPPORTS, StanceBasis.STATED, None, "It says so.")
            for claim in claims
        ]


def _part() -> SpeechPart:
    """Build the saved speech behind the first claim."""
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
        speech_content=SPEECH,
        speech_part_type=SpeechPartType.SPEECH,
    )


@pytest.fixture
def database(tmp_path: Path) -> Path:
    """Provide three indexed claims on net zero, one of them with its speech."""
    path = tmp_path / "hansard.db"

    async def build() -> None:
        """Save the speech and claims."""
        manager = DbManager(str(path))
        connection = await manager.get_db()
        quote = "We should meet net zero."
        start = SPEECH.index(quote)
        part_id = _part().part_id
        rows = [
            ("c1", "hogan", "NATS", "2024-03-27", quote, part_id, start, start + len(quote)),
            ("c2", "hogan", "NATS", "2025-11-05", "This net zero plan fails.", "gone", 0, 5),
            ("c3", "green", "ALP", "2024-05-15", "We will reach net zero.", "gone", 0, 5),
        ]
        try:
            await SQLiteTalkerRepository(manager).save_talkers(TALKERS)
            await SQLitePartRepository(manager).replace_sitting_day_parts([_part()])
            await SQLiteClaimRepository(manager).prepare()
            await connection.executemany(
                """
                INSERT INTO claims (
                    claim_id, talker_id, party, date, quote, restated, part_id, start_char,
                    end_char, part_checksum, kind, voice, speech_id, speech_checksum, house,
                    chamber, extractor_version, is_current
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'position', 'own', ?, '', 'hor',
                          'main', 'v1', 1)
                """,
                [
                    (*row[:5], f"Restated {row[0]}", *row[5:], short_hash(SPEECH), f"s-{row[0]}")
                    for row in rows
                ],
            )
            await connection.commit()
            await index_claims(index=SQLiteClaimIndexWriter(manager), embedder=SameEmbedder())
        finally:
            await connection.close()

    asyncio.run(build())
    return path


def _service(
    path: Path,
    *,
    proposer: FakeProposer | None = None,
    labeller: FakeLabeller | None = None,
) -> ClaimStanceService:
    """Build the use case over a database."""
    return ClaimStanceService(
        search=ClaimSearchService(
            index=SQLiteClaimIndex(path),
            embedding_service=SameEmbedder(),
            reader=RuleBasedQuestionReader(TALKERS),
        ),
        repository=SQLiteStanceRepository(path),
        proposer=proposer or FakeProposer(),
        labeller=labeller or FakeLabeller(),
    )


def test_named_statement_is_used_as_given(database: Path) -> None:
    """Judge claims on the reader's own sentence without asking for others."""
    proposer = FakeProposer()

    result = _service(database, proposer=proposer).assess(
        "net zero",
        today=TODAY,
        statement="Net zero should be scrapped",
    )

    assert [judged.statement.text for judged in result.statements] == [
        "Net zero should be scrapped",
    ]
    assert len(result.statements[0].assessments) == 3
    assert proposer.asked == []


def test_bare_topic_gets_statements_chosen_from_its_own_and_everyones_claims(
    database: Path,
) -> None:
    """Judge one member on the same things as the rest, and reuse earlier wording."""
    proposer = FakeProposer()
    service = _service(database, proposer=proposer)

    result = service.assess("What is Hogan's stance on net zero?", today=TODAY)
    service.assess("What is Green's stance on net zero?", today=TODAY)

    assert [judged.statement for judged in result.statements] == [GOAL, PLAN]
    assert {found.claim_id for found in result.search.items} == {"c1", "c2"}
    (_, nothing_saved, sample), (_, saved, _) = proposer.asked
    assert (nothing_saved, saved) == ([], [GOAL, PLAN])
    assert sorted(sample) == ["Restated c1", "Restated c2", "Restated c3"]


def test_asking_again_calls_no_model(database: Path) -> None:
    """Reuse the statements and labels, whatever the case and punctuation."""
    _service(database).assess("What is Hogan's stance on net zero?", today=TODAY)
    proposer, labeller = FakeProposer(), FakeLabeller()

    again = _service(database, proposer=proposer, labeller=labeller).assess(
        "what is Hogan's stance on  net zero",
        today=TODAY,
    )

    assert (proposer.asked, labeller.shown, again.newly_labelled) == ([], [], 0)
    assert [len(judged.assessments) for judged in again.statements] == [2, 2]


def test_wider_search_labels_only_the_new_claims(database: Path) -> None:
    """Pay once for each claim and statement."""
    service_filters = ClaimFilters(talker_ids=("hogan",))
    _service(database).assess(
        "net zero",
        today=TODAY,
        statement=GOAL.text,
        filters=service_filters,
    )
    labeller = FakeLabeller()

    result = _service(database, labeller=labeller).assess(
        "net zero",
        today=TODAY,
        statement=GOAL.text.upper() + ".",
    )

    assert [claim.claim_id for _, claim in labeller.shown] == ["c3"]
    assert result.newly_labelled == 1


def test_new_labeller_version_labels_again(database: Path) -> None:
    """Keep each version's labels apart."""
    _service(database).assess("net zero", today=TODAY, statement=GOAL.text)
    labeller = FakeLabeller(version="labeller-2")

    _service(database, labeller=labeller).assess("net zero", today=TODAY, statement=GOAL.text)

    assert len(labeller.shown) == 3


def test_labeller_sees_the_surroundings_but_not_the_speaker(database: Path) -> None:
    """Show the sentences either side, where the saved speech still matches."""
    labeller = FakeLabeller()
    _service(database, labeller=labeller).assess("net zero", today=TODAY, statement=GOAL.text)

    shown = {claim.claim_id: claim for _, claim in labeller.shown}
    assert (shown["c1"].before, shown["c1"].after) == (
        "I have thought about this.",
        "It matters to farmers.",
    )
    assert shown["c1"].debate_title == "Climate Bill 2024"
    assert (shown["c2"].before, shown["c2"].after) == ("", "")
    text = render_batch(GOAL, list(shown.values()))
    assert not any(word in text for word in ("Hogan", "Green", "NATS", "ALP"))


def test_neighbours_are_dropped_when_the_speech_was_corrected(database: Path) -> None:
    """Do not show words from positions that no longer hold."""
    with sqlite3.connect(database) as connection:
        connection.execute("UPDATE hansard_speech_parts SET speech_content = 'Changed. Text.'")

    assert SQLiteStanceRepository(database).load_neighbours(["c1"]) == {}


def test_speaker_named_beside_a_claim_is_hidden(database: Path) -> None:
    """Remove the label Hansard gives a speaker who resumes after an interruption."""
    text = SPEECH.replace("It matters", "Mr HOGAN: It matters")
    with sqlite3.connect(database) as connection:
        connection.execute("UPDATE hansard_speech_parts SET speech_content = ?", (text,))
        connection.execute("UPDATE claims SET part_checksum = ?", (short_hash(text),))

    assert SQLiteStanceRepository(database).load_neighbours(["c1"])["c1"][1] == (
        "It matters to farmers."
    )


def test_failed_batches_are_reported_and_tried_again(database: Path) -> None:
    """Say what has no label, and label it on the next request."""
    failed = _service(database, labeller=FakeLabeller(fail=True)).assess(
        "net zero",
        today=TODAY,
        statement=GOAL.text,
    )
    retried = _service(database).assess("net zero", today=TODAY, statement=GOAL.text)

    assert failed.failures == ("RuntimeError: no credit",)
    assert failed.statements[0].unlabelled == 3
    assert (retried.newly_labelled, retried.statements[0].unlabelled) == (3, 0)


def test_saved_only_calls_no_model_and_counts_what_is_missing(database: Path) -> None:
    """Show the size of a paid run before it is made."""
    proposer, labeller = FakeProposer(), FakeLabeller()
    service = _service(database, proposer=proposer, labeller=labeller)

    bare = service.assess("net zero", today=TODAY, use_models=False)
    named = service.assess("net zero", today=TODAY, statement=GOAL.text, use_models=False)

    assert bare.statements == ()
    assert named.statements[0].unlabelled == 3
    assert (proposer.asked, labeller.shown) == ([], [])


def test_question_without_a_topic_needs_a_statement(database: Path) -> None:
    """Refuse to choose statements about nothing in particular."""
    with pytest.raises(ValueError, match="topic or a statement"):
        _service(database).assess("What did Hogan say?", today=TODAY)


def test_side_needs_a_basis_and_a_condition_needs_naming() -> None:
    """Refuse labels that leave out what makes them checkable."""
    with pytest.raises(ValueError, match="stated or implied"):
        Assessment("c1", Stance.SUPPORTS, None, None, "")
    with pytest.raises(ValueError, match="condition"):
        Assessment("c1", Stance.CONDITIONAL, StanceBasis.STATED, None, "")


def test_score_balances_sides_and_counts_reversals() -> None:
    """Average F1 over the sides, leave implied answers out of it, and count wrong sides."""

    def answer(stance: Stance, basis: StanceBasis | None) -> StanceAnswer:
        """Build an answer where only the label matters."""
        return StanceAnswer(
            statement="s",
            claim_id="c",
            speaker="x",
            quote="q",
            restated="r",
            stance=stance,
            basis=basis,
        )

    stated, implied = StanceBasis.STATED, StanceBasis.IMPLIED
    score = score_stances(
        [
            answer(Stance.SUPPORTS, stated),
            answer(Stance.SUPPORTS, stated),
            answer(Stance.OPPOSES, stated),
            answer(Stance.OPPOSES, implied),
            answer(Stance.NOT_ABOUT, None),
            answer(Stance.OPPOSES, stated),
        ],
        [
            Stance.SUPPORTS,
            Stance.OPPOSES,
            Stance.OPPOSES,
            Stance.NOT_ABOUT,
            Stance.NOT_ABOUT,
            None,
        ],
    )

    assert (score.answers, score.unlabelled, score.agreed, score.opposite) == (6, 1, 3, 1)
    # Supports and opposes each score 2/3.
    assert score.stated_f1 == pytest.approx(2 / 3)
