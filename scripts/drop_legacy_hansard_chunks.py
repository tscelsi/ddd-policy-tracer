"""Remove duplicated chunks left by the old per-speech Hansard ingestion.

The current ingestion keys each chunk to a sitting-day Hansard URL. An older
ingestion keyed chunks to one speech part (for example
``316660_2025-11-03_hor_main_5_0_none_7_0``) and covered February to November
2025, so most of those speeches are stored twice. The duplicates crowd
retrieval results.

A legacy chunk is removed only when the current ingestion already holds its
text: at least half of its sentences appear in current chunks from the same
date (or, for a chunk without full sentences, its whole text does). Legacy
chunks with no current equivalent are kept, so no speech is lost.

Without ``--apply`` the script only reports what it would delete. Back up the
database before applying: the deletion cannot be undone.
"""

# ruff: noqa: T201

from __future__ import annotations

import argparse
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

import sqlite_vec  # type: ignore[import-untyped]

CURRENT_SOURCE_DOCUMENT_PREFIX = "https://www.aph.gov.au/"
_MIN_SENTENCE_LENGTH = 30
_COVERED_SENTENCE_SHARE = 0.5
_SENTENCE_END = re.compile(r"(?<=[.?!])\s+")
_NON_WORD = re.compile(r"\W+")
_HANSARD_CHUNKS = """
    SELECT chunk_id, substr(published_at, 1, 10), chunk_text,
           source_document_id LIKE ? AS is_current
    FROM document_chunks
    WHERE source_id = 'hansard'
"""


def legacy_chunk_ids(connection: sqlite3.Connection) -> list[str]:
    """Return IDs of legacy Hansard chunks whose text the current ingestion already holds."""
    current_text_by_date: dict[str, list[str]] = defaultdict(list)
    legacy: list[tuple[str, str, str]] = []
    rows = connection.execute(_HANSARD_CHUNKS, (f"{CURRENT_SOURCE_DOCUMENT_PREFIX}%",))
    for chunk_id, sitting_date, text, is_current in rows:
        if is_current:
            current_text_by_date[sitting_date].append(_normalize(text))
        else:
            legacy.append((chunk_id, sitting_date, text))
    current_text = {date: " | ".join(texts) for date, texts in current_text_by_date.items()}
    return [
        chunk_id
        for chunk_id, sitting_date, text in legacy
        if _is_covered(text, current_text.get(sitting_date, ""))
    ]


def _is_covered(text: str, current_text: str) -> bool:
    """Report whether most of a legacy chunk's sentences appear in the current text."""
    sentences = [
        sentence
        for sentence in (_normalize(part) for part in _SENTENCE_END.split(text))
        if len(sentence) > _MIN_SENTENCE_LENGTH
    ]
    if not sentences:
        normalized = _normalize(text)
        return bool(normalized) and normalized in current_text
    covered = sum(sentence in current_text for sentence in sentences)
    return covered / len(sentences) >= _COVERED_SENTENCE_SHARE


def _normalize(text: str) -> str:
    """Lower-case text and collapse punctuation so re-chunked copies compare equal."""
    return _NON_WORD.sub(" ", text).casefold().strip()


def drop_legacy_chunks(connection: sqlite3.Connection, chunk_ids: list[str]) -> tuple[int, int]:
    """Delete legacy chunks and their embeddings in one transaction; return both counts."""
    deleted_embeddings = 0
    deleted_chunks = 0
    with connection:
        for start in range(0, len(chunk_ids), 500):
            batch = chunk_ids[start : start + 500]
            placeholders = ",".join("?" * len(batch))
            deleted_embeddings += connection.execute(
                f"DELETE FROM chunk_embeddings WHERE chunk_id IN ({placeholders})",  # noqa: S608
                batch,
            ).rowcount
            deleted_chunks += connection.execute(
                f"DELETE FROM document_chunks WHERE chunk_id IN ({placeholders})",  # noqa: S608
                batch,
            ).rowcount
    return deleted_chunks, deleted_embeddings


def _connect(database: Path) -> sqlite3.Connection:
    """Open the database with sqlite-vec loaded so embeddings can be deleted."""
    connection = sqlite3.connect(database)
    connection.enable_load_extension(True)
    try:
        sqlite_vec.load(connection)
    finally:
        connection.enable_load_extension(False)
    return connection


def main() -> int:
    """Report, and with --apply delete, legacy per-speech Hansard chunks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path, help="Chunk database, such as data/new4.db")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Delete the legacy chunks; without this flag nothing is changed",
    )
    args = parser.parse_args()
    if not args.database.is_file():
        parser.error(f"Database not found: {args.database}")

    connection = _connect(args.database)
    try:
        chunk_ids = legacy_chunk_ids(connection)
        total = connection.execute("SELECT COUNT(*) FROM document_chunks").fetchone()[0]
        print(
            f"Legacy per-speech Hansard chunks already held by the current ingestion: "
            f"{len(chunk_ids)} of {total} chunks.",
        )
        if not args.apply:
            print("Dry run: nothing deleted. Back up the database, then re-run with --apply.")
            return 0
        deleted_chunks, deleted_embeddings = drop_legacy_chunks(connection, chunk_ids)
        print(f"Deleted {deleted_chunks} chunks and {deleted_embeddings} embeddings.")
        connection.execute("VACUUM")
    finally:
        connection.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
