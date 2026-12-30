"""Domain models for claims and for the speeches they are extracted from."""

from __future__ import annotations

import datetime
import enum
from dataclasses import dataclass
from typing import Self

from pydantic import BaseModel, ConfigDict

from ddd_policy_tracer.ingestion.hansard.models import SpeechPart
from ddd_policy_tracer.utils.hashing import short_hash


class ClaimKind(enum.StrEnum):
    """What sort of claim a speaker made."""

    COMMITMENT = "commitment"
    POSITION = "position"
    JUDGEMENT = "judgement"
    FACT = "fact"


class ClaimVoice(enum.StrEnum):
    """Whether a claim is the speaker's own view or one they reported."""

    OWN = "own"
    REPORTED = "reported"


class ClaimDraft(BaseModel):
    """A claim as an extractor proposes it, located by sentence number and not yet checked."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    first_sentence: int
    last_sentence: int
    restated: str
    kind: ClaimKind
    voice: ClaimVoice
    reported_holder: str | None
    subjects: list[str]


@dataclass(frozen=True)
class SectionLine:
    """One line shown to an extractor; only numbered lines can be a source of claims."""

    number: int | None
    text: str
    interjection: bool = False


@dataclass(frozen=True)
class SpeechSection:
    """A stretch of one speech small enough to read at once, with who spoke and where."""

    speaker: str
    party: str | None
    date: datetime.date
    debate: str
    lines: tuple[SectionLine, ...]


@dataclass(frozen=True)
class SpeechToRead:
    """A saved speech with the speaker's name and the party they belonged to that day."""

    speech_id: str
    parts: tuple[SpeechPart, ...]
    speaker: str
    party: str | None

    @property
    def talker_id(self) -> str:
        """The main speaker, who opens the speech."""
        return self.parts[0].talker_id

    @property
    def debate(self) -> str:
        """The debate and its headings, from broadest to narrowest."""
        first = self.parts[0]
        titles = (first.debate_category, first.subdebate_1_title, first.subdebate_2_title)
        return " > ".join(title for title in titles if title)

    @property
    def checksum(self) -> str:
        """Identify the exact text and speakers, so that a correction is noticed."""
        return short_hash(
            *(
                field
                for part in self.parts
                for field in (
                    part.part_id,
                    part.talker_id,
                    part.speech_part_type.value,
                    part.speech_content,
                )
            ),
        )


@dataclass(frozen=True)
class Claim:
    """A checked claim, quoted exactly from one part of a speech."""

    part: SpeechPart
    start_char: int
    end_char: int
    party: str | None
    restated: str
    kind: ClaimKind
    voice: ClaimVoice
    reported_holder: str | None
    subjects: tuple[str, ...]
    extractor_version: str

    @property
    def quote(self) -> str:
        """The speaker's exact words."""
        return self.part.speech_content[self.start_char : self.end_char]

    @property
    def part_checksum(self) -> str:
        """Identify the text that the quote's positions refer to."""
        return short_hash(self.part.speech_content)

    @property
    def claim_id(self) -> str:
        """A stable ID; one passage can carry several claims with different restatements."""
        return "claim_" + short_hash(
            self.part.part_id,
            self.part_checksum,
            str(self.start_char),
            str(self.end_char),
            self.restated,
            self.extractor_version,
        )


@dataclass(frozen=True)
class ExtractionReport:
    """What one extraction run read, saved, rejected and failed."""

    selected_speeches: int = 0
    extracted_speeches: int = 0
    skipped_speeches: int = 0
    saved_claims: int = 0
    rejected_claims: int = 0
    failures: tuple[str, ...] = ()
    stopped_early: bool = False

    @classmethod
    def combine(cls, selected: int, results: list[Self], *, stopped_early: bool) -> Self:
        """Add up the reports of single speeches."""
        return cls(
            selected_speeches=selected,
            extracted_speeches=sum(r.extracted_speeches for r in results),
            skipped_speeches=sum(r.skipped_speeches for r in results),
            saved_claims=sum(r.saved_claims for r in results),
            rejected_claims=sum(r.rejected_claims for r in results),
            failures=tuple(failure for r in results for failure in r.failures),
            stopped_early=stopped_early,
        )
