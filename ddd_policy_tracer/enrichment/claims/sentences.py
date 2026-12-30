"""Number a speech's sentences, group them into sections, and turn drafts into quoted claims."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from ddd_policy_tracer.ingestion.hansard.models import SpeechPart, SpeechPartType

from .models import Claim, ClaimDraft, ClaimVoice, SectionLine, SpeechSection, SpeechToRead

MAX_SECTION_CHARS = 12_000
MAX_CLAIM_SENTENCES = 5
CARRIED_OVER_LINES = 2

_PARAGRAPH = re.compile(r"[^\n]+")
# A sentence ends at its punctuation when a capital, number or dollar amount follows.
_SENTENCE_END = re.compile(
    r"[.!?]+[\"'\u201d\u2019)\]]*(?!(?<=\bNo\.)\s+\d)(?=\s+[\"'\u201c\u2018(\[]*[A-Z0-9$])",
)
# Titles, "e.g." and initials end in a full stop without ending a sentence.
_ABBREVIATION = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Hon|Rev|Sen|Gen|Col|Capt|Lt|Sgt|St|Mt|vs|cf|eg|ie"
    r"|[A-HJ-Z]|[A-Za-z](?:\.[A-Za-z])+)\.$",
)


@dataclass(frozen=True)
class SentenceSpan:
    """Where one sentence sits in its text."""

    start: int
    end: int


@dataclass(frozen=True)
class NumberedSpeech:
    """A speech ready to read, with the source position of every numbered sentence."""

    sections: tuple[SpeechSection, ...]
    sources: dict[int, tuple[SpeechPart, SentenceSpan]]


def split_sentences(text: str) -> list[SentenceSpan]:
    """Find the sentences in Hansard text; a paragraph break always ends one."""
    return [span for paragraph in _paragraphs(text) for span in paragraph]


def number_speech(speech: SpeechToRead) -> NumberedSpeech:
    """Number the main speaker's sentences and split a long speech into sections."""
    sources: dict[int, tuple[SpeechPart, SentenceSpan]] = {}
    sections: list[tuple[SectionLine, ...]] = []
    lines: list[SectionLine] = []
    carried = 0

    for paragraph in _speech_paragraphs(speech, sources):
        size = sum(len(line.text) for line in lines) + sum(len(line.text) for line in paragraph)
        if len(lines) > carried and size > MAX_SECTION_CHARS:
            sections.append(tuple(lines))
            lines = [
                SectionLine(number=None, text=line.text, interjection=line.interjection)
                for line in lines[-CARRIED_OVER_LINES:]
            ]
            carried = len(lines)
        lines.extend(paragraph)
    if len(lines) > carried:
        sections.append(tuple(lines))

    return NumberedSpeech(
        sections=tuple(
            SpeechSection(
                speaker=speech.speaker,
                party=speech.party,
                date=speech.parts[0].date,
                debate=speech.debate,
                lines=section,
            )
            for section in sections
            if any(line.number is not None for line in section)
        ),
        sources=sources,
    )


def quote_claims(
    drafts: Sequence[ClaimDraft],
    *,
    section: SpeechSection,
    numbered: NumberedSpeech,
    party: str | None,
    extractor_version: str,
) -> tuple[list[Claim], int]:
    """Cut each draft's quote from the speech; return the claims and how many were rejected."""
    offered = {line.number for line in section.lines if line.number is not None}
    claims: list[Claim] = []
    rejected = 0
    for draft in drafts:
        first, last = draft.first_sentence, draft.last_sentence
        restated = draft.restated.strip()
        if (
            first not in offered
            or last not in offered
            or not 0 <= last - first < MAX_CLAIM_SENTENCES
            or numbered.sources[first][0] is not numbered.sources[last][0]
            or not restated
        ):
            rejected += 1
            continue
        part, start = numbered.sources[first]
        reported = draft.voice is ClaimVoice.REPORTED
        claims.append(
            Claim(
                part=part,
                start_char=start.start,
                end_char=numbered.sources[last][1].end,
                party=party,
                restated=restated,
                kind=draft.kind,
                voice=draft.voice,
                reported_holder=(draft.reported_holder or "").strip() or None if reported else None,
                subjects=tuple(" ".join(name.split()) for name in draft.subjects if name.strip()),
                extractor_version=extractor_version,
            ),
        )
    return claims, rejected


def _paragraphs(text: str) -> Iterator[list[SentenceSpan]]:
    """Yield each paragraph's sentences, leaving out blank lines."""
    for match in _PARAGRAPH.finditer(text):
        spans: list[SentenceSpan] = []
        start = match.start()
        for end in _SENTENCE_END.finditer(text, match.start(), match.end()):
            if _ABBREVIATION.search(text, start, end.end()):
                continue
            spans.append(_trimmed(text, start, end.end()))
            start = end.end()
        spans.append(_trimmed(text, start, match.end()))
        spans = [span for span in spans if span.start < span.end]
        if spans:
            yield spans


def _trimmed(text: str, start: int, end: int) -> SentenceSpan:
    """Shrink a span to leave out surrounding whitespace."""
    raw = text[start:end]
    left = start + len(raw) - len(raw.lstrip())
    return SentenceSpan(left, max(left, start + len(raw.rstrip())))


def _speech_paragraphs(
    speech: SpeechToRead,
    sources: dict[int, tuple[SpeechPart, SentenceSpan]],
) -> Iterator[list[SectionLine]]:
    """Yield the speech's lines by paragraph, recording where each numbered one came from."""
    for part in speech.parts:
        if (
            part.speech_part_type is SpeechPartType.INTERJECTION
            or part.talker_id != speech.talker_id
        ):
            text = " ".join(part.speech_content.split())
            if text:
                yield [SectionLine(number=None, text=text, interjection=True)]
            continue
        for paragraph in _paragraphs(part.speech_content):
            lines: list[SectionLine] = []
            for span in paragraph:
                number = len(sources) + 1
                sources[number] = (part, span)
                lines.append(
                    SectionLine(number=number, text=part.speech_content[span.start : span.end]),
                )
            yield lines
