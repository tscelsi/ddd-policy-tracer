"""Page context: the speech, member, or bill page a question is asked from."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal, Protocol

PageContextKind = Literal["speech", "member", "bill"]
PageContextRole = Literal["scope", "seed", "unused"]
StatedPageContextRole = Literal["scope", "seed"]
PassageRole = Literal["subject", "seed"]
RoleSource = Literal["inferred", "stated"]

SELECTED_PASSAGE_CHARACTER_LIMIT = 2_000


class PageContextNotFoundError(ValueError):
    """Signal that a page context names a speech, member, bill, or part not in the corpus."""


class InvalidPageContextError(ValueError):
    """Signal that a selected passage does not match its stored speech part."""


@dataclass(frozen=True)
class SelectedPassage:
    """Text a user highlighted within one speech part, located by character offsets."""

    part_id: str
    start: int
    end: int
    text: str

    def __post_init__(self) -> None:
        """Reject empty, oversized, or inconsistently located selections."""
        if not self.part_id.strip():
            raise ValueError("part_id must not be empty")
        if not self.text.strip():
            raise ValueError("selected passage text must not be empty")
        if len(self.text) > SELECTED_PASSAGE_CHARACTER_LIMIT:
            raise ValueError(
                f"selected passage must not exceed {SELECTED_PASSAGE_CHARACTER_LIMIT} characters",
            )
        if self.start < 0 or self.end - self.start != len(self.text):
            raise ValueError("selected passage offsets must span exactly its text")


@dataclass(frozen=True)
class PageContext:
    """The page a question was asked from, an optional selected passage, and a stated role."""

    kind: PageContextKind
    id: str
    passage: SelectedPassage | None = None
    role: StatedPageContextRole | None = None

    def __post_init__(self) -> None:
        """Reject pages without a stable identity."""
        if not self.id.strip():
            raise ValueError("page context id must not be empty")


@dataclass(frozen=True)
class PageSubject:
    """A resolved page: its canonical label and, for a speech, its main speaker."""

    kind: PageContextKind
    id: str
    label: str
    main_talker_id: str | None = None


@dataclass(frozen=True)
class PassageSource:
    """The stored speech part a selected passage was taken from."""

    part_id: str
    speech_id: str
    talker_id: str
    speaker_name: str | None
    date: str
    house: str | None
    chamber: str | None
    content: str


@dataclass(frozen=True)
class PageContextPrompt:
    """What the question interpreter is told about the page and selected passage."""

    kind: PageContextKind
    label: str
    selected_passage: str | None = None
    stated_role: StatedPageContextRole | None = None


@dataclass(frozen=True)
class PageContextUsage:
    """How a completed question used its page context, for display and correction."""

    label: str
    role: PageContextRole
    role_source: RoleSource
    seed_passage_count: int | None = None
    passage_role: PassageRole | None = None


@dataclass(frozen=True)
class PassageEvidence:
    """A selected passage presented to synthesis as citable evidence."""

    source: PassageSource
    passage: SelectedPassage

    @property
    def source_id(self) -> str:
        """Return the Hansard corpus source."""
        return "hansard"

    @property
    def chunk_id(self) -> str:
        """Return a stable identity derived from the speech part and offsets."""
        return f"passage:{self.passage.part_id}:{self.passage.start}-{self.passage.end}"

    @property
    def chunk_text(self) -> str:
        """Return the verified passage text."""
        return self.passage.text

    @property
    def source_document_id(self) -> str:
        """Return the speech part's source document identity."""
        return f"{self.source.talker_id}_{self.source.part_id}"

    @property
    def published_at(self) -> str | None:
        """Return the sitting day of the speech part."""
        return self.source.date

    @property
    def metadata(self) -> str | None:
        """Return stored talker and sitting metadata for citation labels."""
        return json.dumps(
            {
                "doc_metadata": {
                    "talker": {"name": self.source.speaker_name},
                    "house": self.source.house,
                    "chamber": self.source.chamber,
                },
            },
        )


class PageContextCatalog(Protocol):
    """Port for resolving page identities and speech parts from the stored corpus."""

    def page_subject(self, kind: PageContextKind, page_id: str) -> PageSubject | None:
        """Return the page's canonical label, or None when it is not in the corpus."""
        ...

    def passage_source(self, part_id: str) -> PassageSource | None:
        """Return the stored speech part, or None when it is not in the corpus."""
        ...


def verify_passage(catalog: PageContextCatalog, passage: SelectedPassage) -> PassageSource:
    """Return the passage's stored part after checking its text at the given offsets."""
    source = catalog.passage_source(passage.part_id)
    if source is None:
        raise PageContextNotFoundError(f"Speech part {passage.part_id!r} was not found.")
    if source.content[passage.start : passage.end] != passage.text:
        raise InvalidPageContextError(
            "The selected passage does not match the stored speech text.",
        )
    return source
