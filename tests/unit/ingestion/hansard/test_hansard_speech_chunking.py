"""Tests for parsing proceedings XML into speech-level document chunks."""

from datetime import UTC, datetime
from pathlib import Path

from ddd_policy_tracer.ingestion.domain import SourceDocument
from ddd_policy_tracer.ingestion.hansard.service_layer import parse_document_to_chunks

_HANSARD_XML = Path(__file__).parent / "_files" / "test_hansard.xml"


async def test_parse_document_to_chunks_preserves_speech_provenance() -> None:
    """Create unique speech chunks from parser output without other-speaker interjections."""
    document = SourceDocument(
        source_id="hansard",
        source_document_id="https://www.aph.gov.au/proceedings/house/2025-11-27",
        source_url="https://www.aph.gov.au/proceedings/house/2025-11-27",
        published_at="2025-11-27T00:00:00+00:00",
        retrieved_at=datetime.now(UTC).isoformat(),
        checksum="source-checksum",
        normalized_text="Full proceedings transcript.",
        raw_content_ref=str(_HANSARD_XML),
        content_type="application/xml",
        created_at=datetime.now(UTC).isoformat(),
        updated_at=datetime.now(UTC).isoformat(),
        metadata={"house": "hor", "sitting_date": "2025-11-27"},
    )

    chunks = await parse_document_to_chunks(document)

    assert chunks
    assert all(chunk.source_document_id == document.source_document_id for chunk in chunks)
    assert all(chunk.document_checksum == document.checksum for chunk in chunks)
    assert all(chunk.speech_id for chunk in chunks)
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.start_char >= 0 and chunk.end_char > chunk.start_char for chunk in chunks)
    assert all(chunk.is_current for chunk in chunks)
    assert all("required to speak to the amendments." not in chunk.chunk_text for chunk in chunks)
    assert any(chunk.talker_id for chunk in chunks)
