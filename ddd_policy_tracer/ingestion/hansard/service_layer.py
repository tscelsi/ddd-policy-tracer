"""Service layer for converting Hansard speech parts and talker info into source documents."""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any

from ddd_policy_tracer.enrichment.chunking.adapters import AbstractChunkRepository
from ddd_policy_tracer.enrichment.chunking.chunking import build_chunk_id, get_chunker
from ddd_policy_tracer.enrichment.chunking.models import DocumentChunk
from ddd_policy_tracer.ingestion.adapters import FilesystemSourceDocumentRepository
from ddd_policy_tracer.ingestion.domain import (
    SourceDocument,
    compute_checksum,
    normalize_source_document_id,
)
from ddd_policy_tracer.ingestion.hansard.bill_repository import AbstractBillRepository
from ddd_policy_tracer.ingestion.hansard.division import parse_name
from ddd_policy_tracer.ingestion.hansard.division_repository import AbstractDivisionRepository
from ddd_policy_tracer.ingestion.hansard.models import (
    Bill,
    DivisionPart,
    HouseType,
    Speech,
    SpeechPart,
    Talker,
)
from ddd_policy_tracer.ingestion.hansard.part_repository import AbstractPartRepository
from ddd_policy_tracer.ingestion.hansard.party_history import with_party_on
from ddd_policy_tracer.ingestion.hansard.talker_repository import (
    AbstractTalkerRepository,
    InMemoryTalkerRepository,
)
from ddd_policy_tracer.ingestion.service_layer import (
    AcquisitionReport,
    get_source_document_versions,
    ingest_source_documents,
)
from ddd_policy_tracer.ingestion.source_strategies import get_source_strategy
from ddd_policy_tracer.utils.time_helpers import utc_now_isoformat

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HansardPipelineReport:
    """Capture acquisition and speech-chunking outcomes for one Hansard run."""

    acquisition: AcquisitionReport
    discovery_pages_scanned: int
    chunked_documents: int
    skipped_documents: int
    chunk_failures: tuple[str, ...]


@dataclass(frozen=True)
class HansardChunkingReport:
    """Capture outcomes when persisted Hansard versions are parsed into chunks."""

    chunked_documents: int
    skipped_documents: int
    chunk_failures: tuple[str, ...]


@dataclass(frozen=True)
class HansardPartsReport:
    """Capture outcomes when persisted Hansard versions are parsed into speech parts."""

    parsed_documents: int
    saved_parts: int
    failures: tuple[str, ...]
    saved_divisions: int = 0


@dataclass(frozen=True)
class ParsedProceedings:
    """The speech parts, divisions, talkers, and bills parsed from one proceedings record."""

    speech_parts: list[SpeechPart]
    talkers: list[Talker]
    bills: list[Bill] = field(default_factory=list)
    divisions: list[DivisionPart] = field(default_factory=list)

    @property
    def sitting_days(self) -> list[tuple[date, HouseType]]:
        """The sitting days (date and house) this proceedings record covers."""
        parts: list[SpeechPart | DivisionPart] = [*self.speech_parts, *self.divisions]
        return sorted({(part.date, part.house) for part in parts})


async def acquire_and_chunk_hansard_documents(
    *,
    fetch: Callable[[str, str], str],
    artifact_dir: Path,
    state_path: Path,
    chunk_repository: AbstractChunkRepository,
    part_repository: AbstractPartRepository | None = None,
    talker_repository: AbstractTalkerRepository | None = None,
    bill_repository: AbstractBillRepository | None = None,
    division_repository: AbstractDivisionRepository | None = None,
    published_since: datetime | None = None,
    limit: int | None = None,
) -> HansardPipelineReport:
    """Acquire listed Hansard proceedings, save their speech parts and retry missing chunks."""
    strategy = get_source_strategy("hansard")
    discovered_documents, pages_scanned = strategy.discover_documents(
        fetch=fetch,
        published_since=published_since,
        limit=limit,
    )
    acquisition_report = ingest_source_documents(
        source_id="hansard",
        artifact_dir=artifact_dir,
        discovered_documents=discovered_documents,
        state_path=state_path,
        repository_backend="filesystem",
    )

    candidate_ids = {
        normalize_source_document_id(document.source_url) for document in discovered_documents
    }
    candidate_versions = [
        version
        for version in get_source_document_versions(state_path=state_path, source_id="hansard")
        if version.source_document_id in candidate_ids
    ]
    chunking_report = await _chunk_latest_versions(
        versions=candidate_versions,
        chunk_repository=chunk_repository,
        part_repository=part_repository,
        talker_repository=talker_repository,
        bill_repository=bill_repository,
        division_repository=division_repository,
    )

    return HansardPipelineReport(
        acquisition=acquisition_report,
        discovery_pages_scanned=pages_scanned,
        chunked_documents=chunking_report.chunked_documents,
        skipped_documents=chunking_report.skipped_documents,
        chunk_failures=chunking_report.chunk_failures,
    )


async def recover_unchunked_hansard_documents(
    *,
    state_path: Path,
    chunk_repository: AbstractChunkRepository,
    part_repository: AbstractPartRepository | None = None,
    talker_repository: AbstractTalkerRepository | None = None,
    bill_repository: AbstractBillRepository | None = None,
    division_repository: AbstractDivisionRepository | None = None,
) -> HansardChunkingReport:
    """Retry chunking the latest persisted Hansard versions not yet saved as chunks."""
    versions = get_source_document_versions(state_path=state_path, source_id="hansard")
    return await _chunk_latest_versions(
        versions=versions,
        chunk_repository=chunk_repository,
        part_repository=part_repository,
        talker_repository=talker_repository,
        bill_repository=bill_repository,
        division_repository=division_repository,
    )


async def save_hansard_speech_parts(
    *,
    state_path: Path,
    part_repository: AbstractPartRepository,
    talker_repository: AbstractTalkerRepository,
    bill_repository: AbstractBillRepository | None = None,
    division_repository: AbstractDivisionRepository | None = None,
) -> HansardPartsReport:
    """Re-parse each latest Hansard version and save its parts, divisions, talkers, and bills.

    Use this to backfill parts for proceedings that were chunked before parts were saved.
    """
    versions = get_source_document_versions(state_path=state_path, source_id="hansard")
    latest_versions = {version.source_document_id: version for version in versions}
    parsed_documents = 0
    saved_parts = 0
    saved_divisions = 0
    failures: list[str] = []
    known_talkers = await _known_talkers(talker_repository)
    for source_document_id, version in latest_versions.items():
        try:
            parsed = await parse_proceedings(version, known_talkers=known_talkers)
            await _save_parsed_proceedings(
                parsed,
                part_repository=part_repository,
                talker_repository=talker_repository,
                bill_repository=bill_repository,
                division_repository=division_repository,
            )
            parsed_documents += 1
            saved_parts += len(parsed.speech_parts)
            saved_divisions += len(parsed.divisions)
        except Exception as exc:
            failures.append(f"{source_document_id}: {exc}")
            logger.exception(
                "Hansard speech part parsing or persistence failed for %s",
                source_document_id,
            )
    return HansardPartsReport(
        parsed_documents=parsed_documents,
        saved_parts=saved_parts,
        failures=tuple(failures),
        saved_divisions=saved_divisions,
    )


async def _chunk_latest_versions(
    *,
    versions: list[SourceDocument],
    chunk_repository: AbstractChunkRepository,
    part_repository: AbstractPartRepository | None,
    talker_repository: AbstractTalkerRepository | None,
    bill_repository: AbstractBillRepository | None = None,
    division_repository: AbstractDivisionRepository | None = None,
) -> HansardChunkingReport:
    """Persist parts, divisions, and chunks for each latest source version not already chunked."""
    await chunk_repository.init()
    known_talkers = await _known_talkers(talker_repository)
    latest_versions = {version.source_document_id: version for version in versions}
    known_chunks = await chunk_repository.list_chunks(
        source_id="hansard",
        include_historical=True,
    )
    chunked_versions = {
        (chunk.source_document_id, chunk.document_checksum) for chunk in known_chunks
    }
    chunked_documents = 0
    skipped_documents = 0
    chunk_failures: list[str] = []
    for source_document_id, version in latest_versions.items():
        if (source_document_id, version.checksum) in chunked_versions:
            continue
        try:
            parsed = await parse_proceedings(version, known_talkers=known_talkers)
            await _save_parsed_proceedings(
                parsed,
                part_repository=part_repository,
                talker_repository=talker_repository,
                bill_repository=bill_repository,
                division_repository=division_repository,
            )
            chunks = build_speech_chunks(version, parsed)
            if not chunks:
                skipped_documents += 1
                continue
            await chunk_repository.save_bulk(chunks=chunks)
            chunked_versions.add((source_document_id, version.checksum))
            chunked_documents += 1
        except Exception as exc:
            chunk_failures.append(f"{source_document_id}: {exc}")
            logger.exception(
                "Hansard speech parsing or chunk persistence failed for %s",
                source_document_id,
            )

    return HansardChunkingReport(
        chunked_documents=chunked_documents,
        skipped_documents=skipped_documents,
        chunk_failures=tuple(chunk_failures),
    )


async def _save_parsed_proceedings(
    parsed: ParsedProceedings,
    *,
    part_repository: AbstractPartRepository | None,
    talker_repository: AbstractTalkerRepository | None,
    bill_repository: AbstractBillRepository | None = None,
    division_repository: AbstractDivisionRepository | None = None,
) -> None:
    """Save a proceedings record's talkers and bills, and replace its day's parts and divisions."""
    if talker_repository is not None and parsed.talkers:
        await talker_repository.save_talkers(parsed.talkers)
    if bill_repository is not None and parsed.bills:
        await bill_repository.save_bills(parsed.bills)
    if part_repository is not None and parsed.speech_parts:
        await part_repository.replace_sitting_day_parts(parsed.speech_parts)
    if division_repository is not None and parsed.sitting_days:
        await division_repository.replace_sitting_day_divisions(
            parsed.sitting_days,
            parsed.divisions,
        )


async def _known_talkers(
    talker_repository: AbstractTalkerRepository | None,
) -> dict[str, Talker]:
    """Load the stored talkers division voter names can be matched against."""
    if talker_repository is None:
        return {}
    return {
        talker.id: talker
        for talker in await talker_repository.list_talkers()
        if talker.id is not None
    }


async def parse_proceedings(
    document: SourceDocument,
    *,
    known_talkers: dict[str, Talker] | None = None,
) -> ParsedProceedings:
    """Parse one persisted proceedings version into its speech parts, divisions, and talkers.

    Division voters are recorded by surname and initials, so they are matched
    against the talkers who spoke that day first and then every known talker.
    The day's talkers are added to ``known_talkers`` so later days can match them.
    """
    from ddd_policy_tracer.ingestion.hansard.parser import Parser

    if document.source_id != "hansard":
        raise ValueError(f"Expected a Hansard source document, got {document.source_id}")
    if document.raw_content_ref is None:
        raise ValueError("Hansard source document has no raw XML artifact reference")
    if document.metadata is None or document.metadata.get("house") is None:
        raise ValueError("Hansard source document metadata has no house")

    try:
        house = HouseType(document.metadata["house"])
    except ValueError as exc:
        raise ValueError(
            f"Unsupported Hansard house value: {document.metadata['house']}",
        ) from exc

    parser = Parser(
        house=house,
        filepath=document.raw_content_ref,
    )
    talkers = [talker for talker in parser.parse_talkers() if talker.id is not None]
    catalog = known_talkers if known_talkers is not None else {}
    catalog.update({talker.id: talker for talker in talkers if talker.id is not None})
    parser.talker_repo = InMemoryTalkerRepository(talkers)
    parser.fallback_talker_repo = InMemoryTalkerRepository(list(catalog.values()))
    await parser.parse()
    return ParsedProceedings(
        speech_parts=[part for part in parser.parts if isinstance(part, SpeechPart)],
        talkers=talkers,
        bills=list({bill.id: bill for bill in parser.parse_bills()}.values()),
        divisions=[part for part in parser.parts if isinstance(part, DivisionPart)],
    )



async def parse_document_to_chunks(document: SourceDocument) -> list[DocumentChunk]:
    """Parse one persisted proceedings version into version-bound speech chunks."""
    return build_speech_chunks(document, await parse_proceedings(document))


def build_speech_chunks(
    document: SourceDocument,
    parsed: ParsedProceedings,
) -> list[DocumentChunk]:
    """Chunk each parsed speech's own words into version-bound retrieval chunks."""
    talker_map = {talker.id: talker for talker in parsed.talkers}
    parts_by_speech_id: dict[str, list[SpeechPart]] = {}
    for part in parsed.speech_parts:
        parts_by_speech_id.setdefault(part.speech_id, []).append(part)

    chunker = get_chunker("hansard")
    chunks: list[DocumentChunk] = []
    for speech_id, parts in parts_by_speech_id.items():
        speech = Speech.from_parts(parts)
        speech_text = speech.to_string().strip()
        if not speech_text:
            logger.warning(
                "Skipping Hansard speech with no text source_document_id=%s speech_id=%s",
                document.source_document_id,
                speech_id,
            )
            continue

        first_part = speech.parts[0]
        talker = talker_map.get(speech.talker_id)
        if talker is not None:
            talker = with_party_on(talker, first_part.date)
        speech_metadata: dict[str, Any] = {
            **(document.metadata or {}),
            "speech_id": speech.id,
            "talker_id": speech.talker_id,
            "house": first_part.house.value,
            "chamber": first_part.chamber.value,
            "bill_ids": first_part.bill_ids,
            "debate_category": first_part.debate_category,
            "debate_titles": [
                title
                for title in (first_part.subdebate_1_title, first_part.subdebate_2_title)
                if title
            ],
        }
        if talker is not None:
            speech_metadata["talker"] = talker.model_dump()

        speech_document = replace(
            document,
            normalized_text=speech_text,
            published_at=datetime.combine(first_part.date, time.min, tzinfo=UTC).isoformat(),
            metadata=speech_metadata,
        )
        speech_chunks = chunker.chunk_document(doc=speech_document)
        for chunk in speech_chunks:
            chunk_index = len(chunks)
            chunks.append(
                replace(
                    chunk,
                    chunk_index=chunk_index,
                    chunk_id=build_chunk_id(
                        source_id=chunk.source_id,
                        source_document_id=chunk.source_document_id,
                        checksum=chunk.document_checksum,
                        chunk_index=chunk_index,
                        start_char=chunk.start_char,
                        end_char=chunk.end_char,
                        speech_id=speech.id,
                    ),
                    speech_id=speech.id,
                    is_current=True,
                ),
            )
    return chunks


async def convert_speeches_to_documents(
    speech_part_repo: AbstractPartRepository,
    talker_repo: AbstractTalkerRepository,
    doc_repo: FilesystemSourceDocumentRepository,
) -> None:
    """Convert speech parts and associated talker info into source documents and persist them."""
    speech_parts = await speech_part_repo.list_all_speech_parts()
    talkers = await talker_repo.list_talkers()
    talker_map = {talker.id: talker for talker in talkers if talker.id is not None}
    processed_documents = 0
    ingested_documents = 0
    failed_documents = 0
    now = utc_now_isoformat()
    for part in speech_parts:
        talker = talker_map.get(part.talker_id)
        if talker is None:
            logger.warning(
                f"Skipping speech part {part.part_id} with missing talker {part.talker_id}",
            )
            continue
        talker = with_party_on(talker, part.date)
        document = SourceDocument(
            source_id="hansard",
            source_document_id=f"{talker.id}_{part.part_id}",
            source_url=None,
            published_at=datetime.combine(part.date, time.min, tzinfo=UTC).isoformat(),
            retrieved_at=now,
            checksum=compute_checksum(part.speech_content.encode("utf-8")),
            normalized_text=part.speech_content,
            raw_content_ref=None,
            content_type="text/plain",
            created_at=now,
            updated_at=now,
            metadata={
                "talker": talker.model_dump(),
                "talker_id": part.talker_id,
                "house": part.house.value,
                "chamber": part.chamber.value,
                "bill_ids": part.bill_ids,
                "debate_category": part.debate_category,
                "debate_titles": [
                    title for title in (part.subdebate_1_title, part.subdebate_2_title) if title
                ],
                "speech_part_type": part.speech_part_type.value,
            },
        )
        processed_documents += 1
        try:
            doc_repo.add_version(document)
            ingested_documents += 1
        except Exception as e:
            logger.error(f"Failed to save document for speech part {part.part_id}: {e}")
            failed_documents += 1
    logger.info(
        f"""Finished converting speeches to documents:
        processed={processed_documents},
        ingested={ingested_documents},
        failed={failed_documents}""",
    )


async def find_talker_from_name(
    name: str,
    talker_repo: AbstractTalkerRepository,
) -> Talker | None:
    """Resolve a division name to its most likely talker when the evidence is unique."""
    parsed_name = parse_name(name)
    if len(parsed_name) < 2:
        return None

    last_name, *initials = parsed_name
    candidates: list[tuple[tuple[bool, int], Talker]] = []
    for talker in await talker_repo.list_talkers():
        if talker.id is None:
            continue
        if " ".join(talker.last_name.casefold().split()) != last_name:
            continue

        given_names = talker.first_name.split()
        given_initials = [given_name[0].casefold() for given_name in given_names if given_name]
        if len(given_initials) < len(initials) or given_initials[: len(initials)] != initials:
            continue

        score = (len(given_initials) == len(initials), -len(given_initials))
        candidates.append((score, talker))

    if not candidates:
        return None

    best_score = max(score for score, _ in candidates)
    best_matches = {talker.id: talker for score, talker in candidates if score == best_score}
    return next(iter(best_matches.values())) if len(best_matches) == 1 else None


async def find_talker_id_from_name(
    name: str,
    talker_repo: AbstractTalkerRepository,
) -> str | None:
    """Resolve a division name to its most likely talker id when the evidence is unique."""
    talker = await find_talker_from_name(name, talker_repo)
    return talker.id if talker else None
