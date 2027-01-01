"""Verify the extract-claims use case against saved speech parts in a real SQLite database."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

import pytest

from ddd_policy_tracer.enrichment.chunking.adapters import SQLiteDocumentChunkRepository
from ddd_policy_tracer.enrichment.chunking.models import DocumentChunk
from ddd_policy_tracer.enrichment.claims.models import (
    ClaimDraft,
    ClaimKind,
    ClaimVoice,
    ExtractionReport,
    SpeechSection,
)
from ddd_policy_tracer.enrichment.claims.repository import SQLiteClaimRepository
from ddd_policy_tracer.enrichment.claims.service_layer import extract_claims
from ddd_policy_tracer.enrichment.claims.speech_source import (
    SpeechSelection,
    SQLiteSpeechSource,
)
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

HOGAN = "218019"
BOWEN = "DZS"
SPEECH = "We oppose net zero. It costs too much. Families are paying for it."


class FakeExtractor:
    """Return scripted drafts and remember every section it was asked to read."""

    def __init__(
        self,
        respond: Callable[[SpeechSection], Sequence[ClaimDraft]],
        version: str = "fake-1",
    ) -> None:
        """Script the drafts returned for each section."""
        self.version = version
        self.sections: list[SpeechSection] = []
        self._respond = respond

    def extract(self, section: SpeechSection) -> list[ClaimDraft]:
        """Return the scripted drafts for one section."""
        self.sections.append(section)
        return list(self._respond(section))


class Archive:
    """A temporary Hansard database with the operations the scenarios need."""

    def __init__(self, path: Path) -> None:
        """Open an empty database."""
        self.path = path
        self.manager = DbManager(str(path))

    async def save(self, *parts: SpeechPart) -> None:
        """Replace the stored parts of the sitting days the given parts cover."""
        await SQLitePartRepository(self.manager).replace_sitting_day_parts(list(parts))

    async def extract(
        self,
        extractor: FakeExtractor,
        selection: SpeechSelection | None = None,
        concurrency: int = 1,
    ) -> ExtractionReport:
        """Run the use case over the selected speeches."""
        return await extract_claims(
            speeches=SQLiteSpeechSource(self.manager),
            claims=SQLiteClaimRepository(self.manager),
            extractor=extractor,
            selection=selection or SpeechSelection(),
            concurrency=concurrency,
        )

    def rows(self, sql: str) -> list[dict[str, object]]:
        """Read stored rows through an independent connection."""
        with sqlite3.connect(self.path) as connection:
            connection.row_factory = sqlite3.Row
            return [dict(row) for row in connection.execute(sql)]

    def current(self) -> list[dict[str, object]]:
        """Read the claims that are current, in speech order."""
        return self.rows("SELECT * FROM claims WHERE is_current = 1 ORDER BY speech_id, start_char")


@pytest.fixture
async def archive(tmp_path: Path) -> Archive:
    """Provide a database that knows two members."""
    archive = Archive(tmp_path / "hansard.db")
    await SQLiteTalkerRepository(archive.manager).save_talkers(
        [
            Talker(
                id=HOGAN,
                name="Hogan, Kevin John MP",
                first_name="Kevin",
                last_name="Hogan",
                electorate="Page",
                party="NATS",
            ),
            Talker(
                id=BOWEN,
                name="Bowen, Chris Eyles MP",
                first_name="Chris",
                last_name="Bowen",
                electorate="McMahon",
                party="ALP",
            ),
        ],
    )
    return archive


def part(
    content: str,
    *,
    talker_id: str = HOGAN,
    speech_seq: int = 0,
    part_seq: int = 0,
    part_type: SpeechPartType = SpeechPartType.SPEECH,
    category: str = "BILLS",
    day: date = date(2025, 11, 3),
) -> SpeechPart:
    """Build one saved speech part."""
    return SpeechPart(
        date=day,
        bill_ids=["r7349"],
        house=HouseType.HOR,
        chamber=ChamberType.HOR_MAIN,
        type=PartType.SPEECH,
        debate_category=category,
        debate_seq=1,
        subdebate_1_title="Repeal Net Zero Bill 2025",
        subdebate_1_seq=1,
        subdebate_2_title="Second Reading",
        speech_seq=speech_seq,
        part_seq=part_seq,
        talker_id=talker_id,
        speech_content=content,
        speech_part_type=part_type,
    )


def draft(
    first: int,
    last: int | None = None,
    *,
    restated: str = "Australia should not pursue net zero.",
    subjects: Sequence[str] = ("net zero",),
    voice: ClaimVoice = ClaimVoice.OWN,
    holder: str | None = None,
) -> ClaimDraft:
    """Build one extractor draft pointing at numbered sentences."""
    return ClaimDraft(
        first_sentence=first,
        last_sentence=last or first,
        restated=restated,
        kind=ClaimKind.POSITION,
        voice=voice,
        reported_holder=holder,
        subjects=list(subjects),
    )


async def test_claim_is_quoted_from_the_speech_with_its_provenance(archive: Archive) -> None:
    """Cut the quote from the saved part and copy in who said it, when and where."""
    await archive.save(part(SPEECH))

    report = await archive.extract(FakeExtractor(lambda _: [draft(2, 3)]))

    [claim] = archive.current()
    assert claim["quote"] == "It costs too much. Families are paying for it."
    start, end = claim["start_char"], claim["end_char"]
    assert isinstance(start, int)
    assert isinstance(end, int)
    assert SPEECH[start:end] == claim["quote"]
    assert claim["restated"] == "Australia should not pursue net zero."
    assert (claim["kind"], claim["voice"]) == ("position", "own")
    assert (claim["talker_id"], claim["party"]) == (HOGAN, "NATS")
    assert (claim["date"], claim["house"], claim["chamber"]) == ("2025-11-03", "hor", "main")
    assert claim["bill_ids"] == '["r7349"]'
    assert claim["extractor_version"] == "fake-1"
    assert (report.extracted_speeches, report.saved_claims) == (1, 1)


async def test_extractor_is_told_who_speaks_and_in_which_debate(archive: Archive) -> None:
    """Supply the context needed to resolve words such as "we" and "this bill"."""
    await archive.save(part(SPEECH))
    extractor = FakeExtractor(lambda _: [])

    await archive.extract(extractor)

    [section] = extractor.sections
    assert section.speaker == "Hogan, Kevin John MP"
    assert section.party == "NATS"
    assert section.date == date(2025, 11, 3)
    assert section.debate == "BILLS > Repeal Net Zero Bill 2025 > Second Reading"


async def test_party_is_the_one_held_on_the_day(archive: Archive) -> None:
    """Prefer the party recorded near the speech over the member's latest party."""
    chunks = SQLiteDocumentChunkRepository(archive.manager)
    await chunks.init()
    for chunk_id, day, party in (("a", "2024-05-01", "LP"), ("b", "2026-05-01", "NATS")):
        await chunks.save(
            DocumentChunk(
                chunk_id=chunk_id,
                source_id="hansard",
                source_document_id=chunk_id,
                document_checksum="checksum",
                chunk_index=0,
                start_char=0,
                end_char=4,
                chunk_text="text",
                published_at=day,
                talker_id=HOGAN,
                party=party,
            ),
        )
    await archive.save(part(SPEECH, day=date(2024, 5, 2)))

    await archive.extract(FakeExtractor(lambda _: [draft(1)]))

    assert archive.current()[0]["party"] == "LP"


async def test_interjections_are_context_but_never_a_source_of_claims(archive: Archive) -> None:
    """Number only the main speaker's sentences, across an interruption."""
    await archive.save(
        part("We oppose net zero."),
        part(
            "You supported it!",
            talker_id=BOWEN,
            part_seq=1,
            part_type=SpeechPartType.INTERJECTION,
        ),
        part("It costs too much.", part_seq=2, part_type=SpeechPartType.CONTINUATION),
    )
    extractor = FakeExtractor(lambda _: [draft(2), draft(3)])

    report = await archive.extract(extractor)

    [section] = extractor.sections
    assert [(line.number, line.text) for line in section.lines] == [
        (1, "We oppose net zero."),
        (None, "You supported it!"),
        (2, "It costs too much."),
    ]
    assert [claim["quote"] for claim in archive.current()] == ["It costs too much."]
    assert report.rejected_claims == 1


async def test_drafts_that_cannot_be_quoted_are_rejected_and_counted(archive: Archive) -> None:
    """Refuse unknown, reversed, part-crossing and overlong sentence ranges."""
    await archive.save(
        part("One is here. Two is here. Three is here. Four is here. Five is here. Six is here."),
        part("Seven is here.", part_seq=1, part_type=SpeechPartType.CONTINUATION),
    )
    drafts = [
        draft(0),
        draft(8),
        draft(3, 2),
        draft(6, 7),
        draft(1, 6),
        draft(1, restated="  "),
        draft(1, 5),
    ]

    report = await archive.extract(FakeExtractor(lambda _: drafts))

    assert (report.saved_claims, report.rejected_claims) == (1, 6)
    [run] = archive.rows("SELECT * FROM claim_extraction_runs")
    assert (run["status"], run["claim_count"], run["rejected_count"]) == ("completed", 1, 6)


async def test_two_claims_may_share_a_sentence_and_duplicates_collapse(archive: Archive) -> None:
    """Keep different claims from one sentence but not the same claim twice."""
    await archive.save(part(SPEECH))
    drafts = [draft(1), draft(1), draft(1, restated="The Nationals oppose net zero.")]

    report = await archive.extract(FakeExtractor(lambda _: drafts))

    assert len(archive.current()) == report.saved_claims == 2


async def test_reported_views_keep_their_holder_and_own_views_have_none(archive: Archive) -> None:
    """Name whose view was reported, and never attach a holder to the speaker's own view."""
    await archive.save(part(SPEECH))
    drafts = [
        draft(1, voice=ClaimVoice.REPORTED, holder="Labor"),
        draft(2, voice=ClaimVoice.OWN, holder="Labor"),
    ]

    await archive.extract(FakeExtractor(lambda _: drafts))

    assert [(c["voice"], c["reported_holder"]) for c in archive.current()] == [
        ("reported", "Labor"),
        ("own", None),
    ]


async def test_claims_share_subjects_written_differently(archive: Archive) -> None:
    """Connect claims through one subject whatever its case and spacing."""
    await archive.save(part(SPEECH))
    drafts = [draft(1, subjects=["Net Zero", "net  zero"]), draft(2, subjects=[" net zero", ""])]

    await archive.extract(FakeExtractor(lambda _: drafts))

    [subject] = archive.rows("SELECT * FROM claim_subjects")
    assert subject["name"] == "Net Zero"
    assert len(archive.rows("SELECT * FROM claim_subject_links")) == 2


async def test_long_speech_is_read_in_sections_with_running_numbers(archive: Archive) -> None:
    """Split at paragraph breaks and carry the closing words over as context."""
    paragraphs = [
        f"Paragraph {n} opens here. Then {'word ' * 1000}ends." for n in range(3)
    ]
    await archive.save(part("\n\n".join(paragraphs)))
    extractor = FakeExtractor(
        lambda section: [draft(next(line.number for line in section.lines if line.number))],
    )

    await archive.extract(extractor)

    first, second = extractor.sections
    assert [line.number for line in first.lines] == [1, 2, 3, 4]
    assert [line.number for line in second.lines] == [None, None, 5, 6]
    assert second.lines[1].text == first.lines[-1].text
    assert [claim["quote"] for claim in archive.current()] == [
        "Paragraph 0 opens here.",
        "Paragraph 2 opens here.",
    ]


async def test_procedure_and_speakerless_speeches_are_not_read(archive: Archive) -> None:
    """Leave out notices, visitor welcomes and speeches with no recorded speaker."""
    await archive.save(
        part(SPEECH, category="NOTICES"),
        part(SPEECH, category="Distinguished Visitors", speech_seq=1),
        part(SPEECH, talker_id="", speech_seq=2),
    )
    extractor = FakeExtractor(lambda _: [])

    report = await archive.extract(extractor)

    assert extractor.sections == []
    assert report.selected_speeches == 0


async def test_selection_matches_the_speakers_words_not_interjections(archive: Archive) -> None:
    """Choose speeches by any phrase the speaker used, treating wildcards as text."""
    await archive.save(
        part("We oppose Net Zero."),
        part("The net-zero plan fails.", speech_seq=1),
        part("Roads matter.", speech_seq=2),
        part(
            "What about net zero?",
            talker_id=BOWEN,
            speech_seq=2,
            part_seq=1,
            part_type=SpeechPartType.INTERJECTION,
        ),
    )
    extractor = FakeExtractor(lambda _: [])

    await archive.extract(extractor, SpeechSelection(phrases=("net zero", "net-zero", "%")))

    assert [section.lines[0].text for section in extractor.sections] == [
        "We oppose Net Zero.",
        "The net-zero plan fails.",
    ]


async def test_second_run_resumes_after_the_limit_and_skips_finished_work(
    archive: Archive,
) -> None:
    """Apply the limit to unfinished speeches so repeated runs make progress."""
    await archive.save(*(part(SPEECH, speech_seq=n) for n in range(3)))
    extractor = FakeExtractor(lambda _: [draft(1)])

    first = await archive.extract(extractor, SpeechSelection(limit=2))
    second = await archive.extract(extractor, SpeechSelection(limit=2))
    third = await archive.extract(extractor, SpeechSelection(limit=2))

    assert [r.extracted_speeches for r in (first, second, third)] == [2, 1, 0]
    assert third.skipped_speeches == 3
    assert len(extractor.sections) == 3
    assert len(archive.current()) == 3


async def test_corrected_speech_replaces_current_claims_and_keeps_history(
    archive: Archive,
) -> None:
    """Re-read changed text, retire its old claims, and restore them if it changes back."""
    extractor = FakeExtractor(lambda _: [draft(1)])
    await archive.save(part("We oppose net zero."))
    await archive.extract(extractor)
    await archive.save(part("We support net zero."))
    await archive.extract(extractor)

    assert [claim["quote"] for claim in archive.current()] == ["We support net zero."]
    assert len(archive.rows("SELECT * FROM claims")) == 2

    await archive.save(part("We oppose net zero."))
    await archive.extract(extractor)

    assert [claim["quote"] for claim in archive.current()] == ["We oppose net zero."]
    assert len(extractor.sections) == 2


async def test_new_extractor_version_replaces_the_old_one(archive: Archive) -> None:
    """Make the latest extractor's claims current, even when it finds none."""
    await archive.save(part(SPEECH))
    await archive.extract(FakeExtractor(lambda _: [draft(1)], version="v1"))
    await archive.extract(FakeExtractor(lambda _: [draft(2)], version="v2"))

    assert [claim["extractor_version"] for claim in archive.current()] == ["v2"]

    await archive.extract(FakeExtractor(lambda _: [], version="v3"))

    assert archive.current() == []


async def test_claims_of_a_removed_speech_stop_being_current(archive: Archive) -> None:
    """Retire claims whose speech is no longer in the record."""
    extractor = FakeExtractor(lambda _: [draft(1)])
    await archive.save(part(SPEECH), part(SPEECH, speech_seq=1))
    await archive.extract(extractor)
    await archive.save(part(SPEECH))

    await archive.extract(extractor)

    assert len(archive.current()) == 1


async def test_failed_speech_is_recorded_keeps_old_claims_and_is_retried(
    archive: Archive,
) -> None:
    """Save nothing from a speech that failed part way, and try it again next time."""
    await archive.save(part(SPEECH), part("Bad speech.", speech_seq=1))
    await archive.extract(FakeExtractor(lambda _: [draft(1)], version="v1"))

    def fail_on_bad(section: SpeechSection) -> list[ClaimDraft]:
        """Fail on the second speech only."""
        if section.lines[0].text == "Bad speech.":
            raise ValueError("provider returned nonsense")
        return [draft(2)]

    report = await archive.extract(FakeExtractor(fail_on_bad, version="v2"))

    assert (report.extracted_speeches, len(report.failures)) == (1, 1)
    assert "provider returned nonsense" in report.failures[0]
    assert [claim["extractor_version"] for claim in archive.current()] == ["v2", "v1"]

    retry = await archive.extract(FakeExtractor(lambda _: [draft(1)], version="v2"))

    assert (retry.extracted_speeches, retry.skipped_speeches) == (1, 1)
    assert [claim["extractor_version"] for claim in archive.current()] == ["v2", "v2"]
    runs = archive.rows("SELECT * FROM claim_extraction_runs WHERE extractor_version = 'v2'")
    assert [(run["status"], run["error"]) for run in runs] == [("completed", None)] * 2


async def test_run_stops_when_the_provider_keeps_failing(archive: Archive) -> None:
    """Give up after ten failures in a row instead of failing the whole corpus."""
    await archive.save(*(part(SPEECH, speech_seq=n) for n in range(15)))

    def refuse(_: SpeechSection) -> list[ClaimDraft]:
        """Fail every request, as a wrong API key would."""
        raise RuntimeError("invalid key")

    report = await archive.extract(FakeExtractor(refuse))

    assert report.stopped_early
    assert len(report.failures) == 10


async def test_speeches_in_progress_together_save_every_claim(archive: Archive) -> None:
    """Store complete results when several speeches are extracted at once."""
    await archive.save(*(part(SPEECH, speech_seq=n) for n in range(12)))

    report = await archive.extract(
        FakeExtractor(lambda _: [draft(1), draft(2)]),
        concurrency=4,
    )

    assert report.saved_claims == len(archive.current()) == 24
