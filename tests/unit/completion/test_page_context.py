"""Verify page context through the completion use case against a real indexed store."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal

import pytest
import sqlite_vec  # type: ignore[import-untyped]
from sqlite_vec import serialize_float32
from torch import Tensor

from ddd_policy_tracer.completion.filtering.metadata_filters import (
    MetadataFilterContext,
    MetadataFilterExtraction,
)
from ddd_policy_tracer.completion.filtering.resolvers.base_resolver import ResolutionResult
from ddd_policy_tracer.completion.filtering.resolvers.resolver_manager import ResolverManager
from ddd_policy_tracer.completion.page_context import (
    InvalidPageContextError,
    PageContext,
    PageContextNotFoundError,
    PageContextPrompt,
    SelectedPassage,
)
from ddd_policy_tracer.completion.retrieval.sqlite_explorer import SQLitePageContextCatalog
from ddd_policy_tracer.completion.retrieval.sqlite_retrieval import SQLiteHybridRetriever
from ddd_policy_tracer.completion.service_layer import CompletionRun, RagCompletionService
from ddd_policy_tracer.completion.synthesis.answer_synthesizer import AnswerSynthesizer
from ddd_policy_tracer.completion.synthesis.models import (
    AnswerClaim,
    AnswerDraft,
    EvidenceChunk,
)


@dataclass(frozen=True)
class _Chunk:
    chunk_id: str
    speech_id: str
    talker_id: str
    text: str
    embedding: list[float]
    bill_ids: tuple[str, ...] = ()


_TALKERS = (
    ("talker-bob", "Bob Brown", "Bob", "Brown"),
    ("talker-alice", "Alice Archer", "Alice", "Archer"),
    ("talker-carol", "Carol Cole", "Carol", "Cole"),
    ("talker-other", "Olly Other", "Olly", "Other"),
    ("talker-dan", "Dan Dunn", "Dan", "Dunn"),
)

# (part id, speech id, part seq, talker, part type, text, bill ids)
_PARTS = (
    (
        "part-bob-1",
        "speech-bob-1",
        0,
        "talker-bob",
        "speech",
        "Climate transitions should protect workers.",
        ["bill-1"],
    ),
    (
        "part-carol-interjection",
        "speech-bob-1",
        1,
        "talker-carol",
        "interjection",
        "That transition will cost jobs!",
        ["bill-1"],
    ),
    (
        "part-bob-2",
        "speech-bob-2",
        0,
        "talker-bob",
        "speech",
        "Coal regions need a worker transition plan.",
        [],
    ),
    (
        "part-alice",
        "speech-alice",
        0,
        "talker-alice",
        "speech",
        "A gradual climate transition protects workers.",
        ["bill-1"],
    ),
    (
        "part-other",
        "speech-other",
        0,
        "talker-other",
        "speech",
        "The budget funds local roads.",
        [],
    ),
    (
        "part-dan",
        "speech-dan",
        0,
        "talker-dan",
        "speech",
        "Dan's speech was never indexed.",
        [],
    ),
)

# Only main speakers' words are chunked; interjections and Dan's speech are not indexed.
_CHUNKS = (
    _Chunk(
        "bob-1-chunk",
        "speech-bob-1",
        "talker-bob",
        "Climate transitions should protect workers.",
        [0.0, 1.0, 0.0],
        ("bill-1",),
    ),
    _Chunk(
        "bob-2-chunk",
        "speech-bob-2",
        "talker-bob",
        "Coal regions need a worker transition plan.",
        [0.0, 0.9, 0.1],
    ),
    _Chunk(
        "alice-chunk",
        "speech-alice",
        "talker-alice",
        "A gradual climate transition protects workers.",
        [0.0, 0.8, 0.2],
        ("bill-1",),
    ),
    _Chunk(
        "other-chunk",
        "speech-other",
        "talker-other",
        "The budget funds local roads.",
        [1.0, 0.0, 0.0],
    ),
)

_SPEAKER_NAMES = {talker_id: name for talker_id, name, _, _ in _TALKERS}


def _create_corpus(path: Path) -> None:
    """Persist speech parts, talkers, and main-speaker chunks with embeddings."""
    connection = sqlite3.connect(path)
    connection.execute(
        """
        CREATE TABLE document_chunks (
            chunk_id TEXT PRIMARY KEY, source_id TEXT NOT NULL,
            source_document_id TEXT NOT NULL, chunk_index INTEGER NOT NULL,
            start_char INTEGER NOT NULL, end_char INTEGER NOT NULL,
            chunk_text TEXT NOT NULL, topics TEXT, metadata TEXT, published_at TEXT,
            speaker_name TEXT, talker_id TEXT, party TEXT, electorate TEXT, house TEXT,
            chamber TEXT, bill_ids TEXT, debate_category TEXT, debate_titles TEXT,
            speech_part_type TEXT, speech_id TEXT, is_current INTEGER DEFAULT 1
        )
        """,
    )
    connection.execute(
        """
        CREATE TABLE hansard_speech_parts (
            id TEXT PRIMARY KEY, date TEXT NOT NULL, house TEXT NOT NULL,
            chamber TEXT NOT NULL, type TEXT NOT NULL, debate_category TEXT NOT NULL,
            debate_seq INTEGER NOT NULL, subdebate_1_title TEXT NOT NULL,
            subdebate_1_info TEXT, subdebate_1_seq INTEGER, subdebate_2_title TEXT,
            subdebate_2_info TEXT, subdebate_2_seq INTEGER, speech_id TEXT NOT NULL,
            speech_seq INTEGER NOT NULL, part_seq INTEGER NOT NULL, talker_id TEXT NOT NULL,
            speech_content TEXT NOT NULL, speech_part_type TEXT NOT NULL, bill_ids TEXT
        )
        """,
    )
    connection.execute(
        """
        CREATE TABLE hansard_talkers (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, first_name TEXT NOT NULL,
            last_name TEXT NOT NULL, electorate TEXT, party TEXT
        )
        """,
    )
    connection.executemany(
        "INSERT INTO hansard_talkers (id, name, first_name, last_name) VALUES (?, ?, ?, ?)",
        _TALKERS,
    )
    for part_id, speech_id, part_seq, talker_id, part_type, text, bill_ids in _PARTS:
        connection.execute(
            """
            INSERT INTO hansard_speech_parts (
                id, date, house, chamber, type, debate_category, debate_seq,
                subdebate_1_title, speech_id, speech_seq, part_seq, talker_id,
                speech_content, speech_part_type, bill_ids
            ) VALUES (?, '2025-02-12', 'hor', 'main', 'speech', 'BILLS', 0,
                      'Climate Bill 2025', ?, 0, ?, ?, ?, ?, ?)
            """,
            (part_id, speech_id, part_seq, talker_id, text, part_type, json.dumps(bill_ids)),
        )
    connection.enable_load_extension(True)
    try:
        sqlite_vec.load(connection)
    finally:
        connection.enable_load_extension(False)
    connection.execute(
        "CREATE VIRTUAL TABLE chunk_embeddings USING vec0("
        "chunk_id TEXT PRIMARY KEY, embedding float[3])",
    )
    for chunk in _CHUNKS:
        connection.execute(
            """
            INSERT INTO document_chunks (
                chunk_id, source_id, source_document_id, chunk_index, start_char,
                end_char, chunk_text, metadata, published_at, speaker_name, talker_id,
                bill_ids, debate_titles, speech_id
            ) VALUES (?, 'hansard', 'hansard_2025-02-12_hor_main', 0, 0, ?, ?, ?,
                      '2025-02-12', ?, ?, ?, '[]', ?)
            """,
            (
                chunk.chunk_id,
                len(chunk.text),
                chunk.text,
                json.dumps(
                    {"doc_metadata": {"talker": {"name": _SPEAKER_NAMES[chunk.talker_id]}}},
                ),
                _SPEAKER_NAMES[chunk.talker_id],
                chunk.talker_id,
                json.dumps(list(chunk.bill_ids)),
                chunk.speech_id,
            ),
        )
        connection.execute(
            "INSERT INTO chunk_embeddings (chunk_id, embedding) VALUES (?, ?)",
            (chunk.chunk_id, serialize_float32(chunk.embedding)),
        )
    connection.commit()
    connection.close()


class RecordingEmbedder:
    """Return a stable climate-leaning vector and remember every search target."""

    def __init__(self) -> None:
        """Start with no recorded search targets."""
        self.texts: list[str] = []

    def embed_one(
        self,
        text: str,
        prompt_name: Literal["query", "document"] = "document",
        return_tensor: bool = False,
    ) -> list[float] | Tensor:
        """Record the target and return a deterministic vector."""
        self.texts.append(text)
        return [0.0, 1.0, 0.0]


@dataclass
class ControlledInterpreter:
    """Return a configured interpretation and record the page it was shown."""

    result: MetadataFilterExtraction
    seen_page: PageContextPrompt | None = None
    calls: int = 0

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> MetadataFilterExtraction:
        """Return the configured interpretation without a model call."""
        self.calls += 1
        self.seen_page = page_context
        return self.result


class FixedSpeakerResolver:
    """Resolve the test speaker names to their stable identities."""

    async def resolve(self, to_resolve: Sequence[str]) -> ResolutionResult:
        """Return the prepared identity for each known name."""
        identities = {"Alice": ("talker-alice", "Alice Archer"), "Bob": ("talker-bob", "Bob Brown")}
        known = [identities[name] for name in to_resolve if name in identities]
        return ResolutionResult(
            ids=tuple(identity for identity, _ in known),
            canonical_names=tuple(name for _, name in known),
        )


class EmptyResolver:
    """Resolve no names."""

    async def resolve(self, to_resolve: Sequence[str]) -> ResolutionResult:
        """Return an empty resolution."""
        return ResolutionResult()


@dataclass
class CitingGenerator:
    """Cite every passage it is given and remember them."""

    evidence: list[EvidenceChunk] = field(default_factory=list)
    question: str = ""

    def generate(self, question: str, evidence: Sequence[EvidenceChunk]) -> AnswerDraft:
        """Return one claim citing all evidence."""
        self.question = question
        self.evidence = list(evidence)
        return AnswerDraft(
            claims=(
                AnswerClaim(
                    text="The evidence discusses the transition.",
                    evidence_chunk_ids=tuple(chunk.chunk_id for chunk in evidence),
                ),
            ),
        )


@dataclass
class Harness:
    """Hold the wired service and the fakes a scenario inspects."""

    service: RagCompletionService
    interpreter: ControlledInterpreter
    embedder: RecordingEmbedder
    generator: CitingGenerator
    retriever: SQLiteHybridRetriever

    async def ask(
        self,
        question: str,
        page_context: PageContext | None,
        *,
        limit: int = 10,
    ) -> CompletionRun:
        """Run one completion and release the lexical index afterwards."""
        try:
            return await self.service.completion(
                question,
                limit=limit,
                page_context=page_context,
            )
        finally:
            self.retriever.close()


def _harness(tmp_path: Path, interpretation: MetadataFilterExtraction) -> Harness:
    """Wire the production completion service over a real temporary index."""
    database_path = tmp_path / "completion.db"
    _create_corpus(database_path)
    retriever = SQLiteHybridRetriever(database_path)
    interpreter = ControlledInterpreter(interpretation)
    embedder = RecordingEmbedder()
    generator = CitingGenerator()
    service = RagCompletionService(
        retriever=retriever,
        embedding_service=embedder,
        synthesizer=AnswerSynthesizer(generator),
        metadata_filter_extractor=interpreter,
        resolver_manager=ResolverManager(
            {
                "MongoTalkerNameResolver": FixedSpeakerResolver(),
                "MongoBillNameResolver": EmptyResolver(),
            },
        ),
        page_context_catalog=SQLitePageContextCatalog(database_path),
    )
    return Harness(service, interpreter, embedder, generator, retriever)


def _cited_chunks(run: CompletionRun) -> set[str]:
    """Return the chunk IDs an answer cites."""
    assert run.answer is not None
    return {citation.chunk_id for citation in run.answer.citations}


async def test_speech_scope_cites_only_that_speech_and_reports_the_inferred_role(
    tmp_path: Path,
) -> None:
    """Limit evidence to the page's speech when the wording scopes to it."""
    harness = _harness(tmp_path, MetadataFilterExtraction(page_context_role="scope"))

    run = await harness.ask(
        "What did they say in this speech?",
        PageContext(kind="speech", id="speech-bob-1"),
    )

    assert _cited_chunks(run) == {"bob-1-chunk"}
    assert run.page_context_usage is not None
    assert run.page_context_usage.role == "scope"
    assert run.page_context_usage.role_source == "inferred"
    assert "Bob Brown" in run.page_context_usage.label
    assert harness.interpreter.seen_page is not None
    assert harness.interpreter.seen_page.kind == "speech"
    assert "Bob Brown" in harness.interpreter.seen_page.label


async def test_member_scope_cites_only_that_members_speeches(tmp_path: Path) -> None:
    """Limit evidence to the page's member without a typed name."""
    harness = _harness(tmp_path, MetadataFilterExtraction(page_context_role="scope"))

    run = await harness.ask(
        "What has this member said about the transition?",
        PageContext(kind="member", id="talker-bob"),
    )

    assert _cited_chunks(run) == {"bob-1-chunk", "bob-2-chunk"}
    assert run.page_context_usage is not None
    assert run.page_context_usage.label == "Bob Brown"


async def test_bill_scope_cites_only_speeches_on_that_bill(tmp_path: Path) -> None:
    """Limit evidence to speeches tagged with the page's bill."""
    harness = _harness(tmp_path, MetadataFilterExtraction(page_context_role="scope"))

    run = await harness.ask(
        "What was argued on this bill?",
        PageContext(kind="bill", id="bill-1"),
    )

    assert _cited_chunks(run) == {"bob-1-chunk", "alice-chunk"}


async def test_speech_seed_finds_related_speeches_but_not_itself(tmp_path: Path) -> None:
    """Use the speech's relevant passages as the target and exclude the speech."""
    harness = _harness(tmp_path, MetadataFilterExtraction(page_context_role="seed"))

    run = await harness.ask(
        "Find speeches like this one.",
        PageContext(kind="speech", id="speech-bob-1"),
    )

    cited = _cited_chunks(run)
    assert "bob-1-chunk" not in cited
    assert {"alice-chunk", "bob-2-chunk"} <= cited
    assert any("Climate transitions should protect workers." in t for t in harness.embedder.texts)
    assert run.page_context_usage is not None
    assert run.page_context_usage.role == "seed"
    assert run.page_context_usage.seed_passage_count == 1


async def test_member_seed_excludes_that_members_own_speeches(tmp_path: Path) -> None:
    """Find other people who argue like the page's member."""
    harness = _harness(tmp_path, MetadataFilterExtraction(page_context_role="seed"))

    run = await harness.ask(
        "Who argues like this member on the transition?",
        PageContext(kind="member", id="talker-bob"),
    )

    cited = _cited_chunks(run)
    assert cited.isdisjoint({"bob-1-chunk", "bob-2-chunk"})
    assert "alice-chunk" in cited
    assert run.page_context_usage is not None
    assert run.page_context_usage.seed_passage_count == 2


async def test_member_seed_keeps_the_member_when_also_typed_as_scope(tmp_path: Path) -> None:
    """Do not exclude a member the question explicitly scopes to."""
    harness = _harness(
        tmp_path,
        MetadataFilterExtraction(page_context_role="seed", speaker_names=("Bob",)),
    )

    run = await harness.ask(
        "Has Bob said other things like this?",
        PageContext(kind="member", id="talker-bob"),
    )

    assert _cited_chunks(run) == {"bob-1-chunk", "bob-2-chunk"}


async def test_bill_seed_still_allows_speeches_on_that_bill(tmp_path: Path) -> None:
    """Steer toward the bill's arguments without hiding its own debate."""
    harness = _harness(tmp_path, MetadataFilterExtraction(page_context_role="seed"))

    run = await harness.ask(
        "What else resembles the arguments on this bill?",
        PageContext(kind="bill", id="bill-1"),
    )

    assert {"bob-1-chunk", "alice-chunk"} <= _cited_chunks(run)


async def test_unused_page_leaves_the_search_unscoped(tmp_path: Path) -> None:
    """Ignore the page when the question is about something else."""
    harness = _harness(tmp_path, MetadataFilterExtraction(page_context_role="unused"))

    run = await harness.ask(
        "What was said about local roads?",
        PageContext(kind="speech", id="speech-bob-1"),
    )

    assert _cited_chunks(run) == {"bob-1-chunk", "bob-2-chunk", "alice-chunk", "other-chunk"}
    assert harness.embedder.texts == ["What was said about local roads?"]
    assert run.page_context_usage is not None
    assert run.page_context_usage.role == "unused"


async def test_stated_role_overrides_the_inferred_role(tmp_path: Path) -> None:
    """A role swap reruns with the role the user chose."""
    harness = _harness(tmp_path, MetadataFilterExtraction(page_context_role="scope"))

    run = await harness.ask(
        "What did they say in this speech?",
        PageContext(kind="speech", id="speech-bob-1", role="seed"),
    )

    assert "bob-1-chunk" not in _cited_chunks(run)
    assert run.page_context_usage is not None
    assert run.page_context_usage.role == "seed"
    assert run.page_context_usage.role_source == "stated"


async def test_typed_member_conflicting_with_member_scope_asks_for_clarification(
    tmp_path: Path,
) -> None:
    """Ask instead of returning an empty search for two different members."""
    harness = _harness(
        tmp_path,
        MetadataFilterExtraction(page_context_role="scope", speaker_names=("Alice",)),
    )

    run = await harness.ask(
        "What did Alice say?",
        PageContext(kind="member", id="talker-bob"),
    )

    assert run.clarification_required
    assert run.clarification_question is not None
    assert "Bob Brown" in run.clarification_question
    assert run.page_context_usage is None
    assert harness.embedder.texts == []


async def test_selected_passage_as_subject_is_quoted_and_cited_with_its_talker(
    tmp_path: Path,
) -> None:
    """Cite an interjection the user highlighted, attributed to the interjector."""
    harness = _harness(
        tmp_path,
        MetadataFilterExtraction(page_context_role="unused", passage_role="subject"),
    )
    text = "That transition will cost jobs!"

    run = await harness.ask(
        "Is this claim accurate?",
        PageContext(
            kind="speech",
            id="speech-bob-1",
            passage=SelectedPassage(
                part_id="part-carol-interjection",
                start=0,
                end=len(text),
                text=text,
            ),
        ),
    )

    assert run.answer is not None
    passage_citations = [c for c in run.answer.citations if c.passage == text]
    assert len(passage_citations) == 1
    assert passage_citations[0].speaker == "Carol Cole"
    assert passage_citations[0].date == "2025-02-12"
    assert passage_citations[0].house == "House of Representatives"
    assert passage_citations[0].chamber == "Main chamber"
    assert run.page_context_usage is not None
    assert run.page_context_usage.passage_role == "subject"


async def test_selected_passage_as_seed_targets_its_text_and_excludes_its_speech(
    tmp_path: Path,
) -> None:
    """Search for similar arguments elsewhere, not in the passage's own speech."""
    harness = _harness(
        tmp_path,
        MetadataFilterExtraction(page_context_role="unused", passage_role="seed"),
    )
    text = "Climate transitions"

    run = await harness.ask(
        "Who else argued this?",
        PageContext(
            kind="speech",
            id="speech-bob-1",
            passage=SelectedPassage(part_id="part-bob-1", start=0, end=len(text), text=text),
        ),
    )

    cited = _cited_chunks(run)
    assert "bob-1-chunk" not in cited
    assert "alice-chunk" in cited
    assert all(c.passage != text for c in run.answer.citations if run.answer is not None)
    assert any("Climate transitions" in t for t in harness.embedder.texts[:1])


async def test_passage_that_does_not_match_its_stored_part_is_rejected(tmp_path: Path) -> None:
    """Never cite text the corpus does not hold at those offsets."""
    harness = _harness(tmp_path, MetadataFilterExtraction(page_context_role="unused"))

    with pytest.raises(InvalidPageContextError):
        await harness.ask(
            "Is this accurate?",
            PageContext(
                kind="speech",
                id="speech-bob-1",
                passage=SelectedPassage(part_id="part-bob-1", start=0, end=7, text="Forged!"),
            ),
        )
    assert harness.interpreter.calls == 0


async def test_unknown_page_is_rejected_without_interpretation(tmp_path: Path) -> None:
    """A stale page must not silently broaden the search."""
    harness = _harness(tmp_path, MetadataFilterExtraction(page_context_role="scope"))

    with pytest.raises(PageContextNotFoundError):
        await harness.ask("What did they say?", PageContext(kind="speech", id="missing"))
    assert harness.interpreter.calls == 0


async def test_seed_without_indexed_passages_abstains_and_reports_zero(tmp_path: Path) -> None:
    """Disclose that the seed contributed nothing instead of searching blindly."""
    harness = _harness(tmp_path, MetadataFilterExtraction(page_context_role="seed"))

    run = await harness.ask(
        "Who argues like this member?",
        PageContext(kind="member", id="talker-dan"),
    )

    assert run.answer is not None
    assert run.answer.abstained
    assert run.page_context_usage is not None
    assert run.page_context_usage.seed_passage_count == 0


async def test_no_page_context_reports_no_usage(tmp_path: Path) -> None:
    """Existing questions without a page keep their behaviour."""
    harness = _harness(tmp_path, MetadataFilterExtraction())

    run = await harness.ask("What was said about the transition?", None)

    assert run.page_context_usage is None
    assert harness.interpreter.seen_page is None


async def test_typed_speaker_conflicting_with_speech_scope_asks_for_clarification(
    tmp_path: Path,
) -> None:
    """A speech scope and a different named speaker would silently find nothing."""
    harness = _harness(
        tmp_path,
        MetadataFilterExtraction(page_context_role="scope", speaker_names=("Alice",)),
    )

    run = await harness.ask(
        "What did Alice say in this speech?",
        PageContext(kind="speech", id="speech-bob-1"),
    )

    assert run.clarification_required
    assert harness.embedder.texts == []


async def test_passage_seed_from_the_scoped_speech_keeps_that_speech(tmp_path: Path) -> None:
    """Do not exclude the speech the question explicitly scopes to."""
    harness = _harness(
        tmp_path,
        MetadataFilterExtraction(page_context_role="scope", passage_role="seed"),
    )
    text = "Climate transitions"

    run = await harness.ask(
        "Where else in this speech is this argued?",
        PageContext(
            kind="speech",
            id="speech-bob-1",
            passage=SelectedPassage(part_id="part-bob-1", start=0, end=len(text), text=text),
        ),
    )

    assert _cited_chunks(run) == {"bob-1-chunk"}


async def test_passage_from_another_speech_is_rejected(tmp_path: Path) -> None:
    """A selected passage must come from the speech page it is sent with."""
    harness = _harness(tmp_path, MetadataFilterExtraction(page_context_role="unused"))
    text = "A gradual"

    with pytest.raises(InvalidPageContextError):
        await harness.ask(
            "Is this accurate?",
            PageContext(
                kind="speech",
                id="speech-bob-1",
                passage=SelectedPassage(part_id="part-alice", start=0, end=len(text), text=text),
            ),
        )


async def test_passage_on_a_member_page_is_rejected(tmp_path: Path) -> None:
    """Passages are only selected on speech pages."""
    harness = _harness(tmp_path, MetadataFilterExtraction(page_context_role="unused"))
    text = "A gradual"

    with pytest.raises(InvalidPageContextError):
        await harness.ask(
            "Is this accurate?",
            PageContext(
                kind="member",
                id="talker-alice",
                passage=SelectedPassage(part_id="part-alice", start=0, end=len(text), text=text),
            ),
        )


async def test_stated_role_is_told_to_the_interpreter(tmp_path: Path) -> None:
    """The interpreter must not re-decide or question a role the user stated."""
    harness = _harness(tmp_path, MetadataFilterExtraction(page_context_role="scope"))

    await harness.ask(
        "What did they say in this speech?",
        PageContext(kind="speech", id="speech-bob-1", role="seed"),
    )

    assert harness.interpreter.seen_page is not None
    assert harness.interpreter.seen_page.stated_role == "seed"
