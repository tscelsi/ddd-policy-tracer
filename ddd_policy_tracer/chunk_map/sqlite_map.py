"""Keep a built chunk map in its own SQLite file, beside the chunk database.

The map is derived data: it can be deleted and rebuilt at any time, and it
never writes to the database that owns the chunks.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from .models import ChunkCluster, ChunkMap, ChunkMapStore, LoadedMap, MappedChunk, ScoredChunk

_SCHEMA = """
    CREATE TABLE map_info (built_at TEXT NOT NULL);
    CREATE TABLE map_points (
        point_id INTEGER PRIMARY KEY,
        chunk_id TEXT NOT NULL UNIQUE,
        x REAL NOT NULL,
        y REAL NOT NULL,
        cluster_id INTEGER NOT NULL
    );
    CREATE TABLE map_clusters (
        cluster_id INTEGER PRIMARY KEY,
        terms TEXT NOT NULL,
        size INTEGER NOT NULL,
        x REAL NOT NULL,
        y REAL NOT NULL
    );
    CREATE VIRTUAL TABLE map_text USING fts5(
        chunk_text, content='', tokenize='porter unicode61'
    );
"""
_SEARCH_TOKEN = re.compile(r'"([^"]+)"|(\w+)', flags=re.UNICODE)


class SQLiteChunkMapStore(ChunkMapStore):
    """Save, load, and search one chunk map file."""

    def __init__(self, map_path: Path, database_path: Path) -> None:
        """Bind a map file to the chunk database it describes."""
        self._map_path = map_path
        self._database_path = database_path

    def exists(self) -> bool:
        """Report whether a finished map has been built; a damaged file does not count."""
        if not self._map_path.is_file():
            return False
        try:
            with closing(sqlite3.connect(self._uri(self._map_path), uri=True)) as connection:
                return connection.execute("SELECT 1 FROM map_info").fetchone() is not None
        except sqlite3.DatabaseError:
            return False

    def save(self, chunk_map: ChunkMap, texts: Sequence[str]) -> None:
        """Replace the map in one step, so a failed build leaves the last one usable."""
        self._map_path.parent.mkdir(parents=True, exist_ok=True)
        building = self._map_path.with_name(f"{self._map_path.name}.building")
        building.unlink(missing_ok=True)
        with closing(sqlite3.connect(building)) as connection, connection:
            connection.executescript(_SCHEMA)
            connection.execute(
                "INSERT INTO map_info (built_at) VALUES (?)",
                (datetime.now(UTC).isoformat(timespec="seconds"),),
            )
            connection.executemany(
                "INSERT INTO map_points VALUES (?, ?, ?, ?, ?)",
                (
                    (index, chunk_id, float(x), float(y), int(cluster_id))
                    for index, (chunk_id, (x, y), cluster_id) in enumerate(
                        zip(
                            chunk_map.chunk_ids,
                            chunk_map.positions,
                            chunk_map.cluster_ids,
                            strict=True,
                        ),
                        start=1,
                    )
                ),
            )
            connection.executemany(
                "INSERT INTO map_clusters VALUES (?, ?, ?, ?, ?)",
                (
                    (item.cluster_id, json.dumps(item.terms), item.size, item.x, item.y)
                    for item in chunk_map.clusters
                ),
            )
            connection.executemany(
                "INSERT INTO map_text (rowid, chunk_text) VALUES (?, ?)",
                enumerate(texts, start=1),
            )
        os.replace(building, self._map_path)

    def load(self) -> LoadedMap:
        """Return mapped chunks with their metadata, dropping any no longer current."""
        with closing(sqlite3.connect(self._uri(self._map_path), uri=True)) as connection:
            connection.execute("ATTACH ? AS source", (self._uri(self._database_path),))
            built_at = connection.execute("SELECT built_at FROM map_info").fetchone()[0]
            chunks = [
                MappedChunk(
                    chunk_id=row[0],
                    x=row[1],
                    y=row[2],
                    cluster_id=row[3],
                    published_at=row[4],
                    speaker_name=row[5],
                    party=row[6],
                    house=row[7],
                    bill_ids=tuple(json.loads(row[8])) if row[8] else (),
                )
                for row in connection.execute(
                    """
                    SELECT p.chunk_id, p.x, p.y, p.cluster_id,
                           c.published_at, c.speaker_name, c.party, c.house, c.bill_ids
                    FROM map_points AS p
                    JOIN source.document_chunks AS c ON c.chunk_id = p.chunk_id
                    WHERE c.source_id != 'hansard' OR c.is_current = 1
                    ORDER BY p.point_id
                    """,
                )
            ]
            clusters = [
                ChunkCluster(row[0], tuple(json.loads(row[1])), row[2], row[3], row[4])
                for row in connection.execute(
                    "SELECT cluster_id, terms, size, x, y FROM map_clusters ORDER BY cluster_id",
                )
            ]
            # vec0 keeps its keys in this ordinary table, readable without the extension.
            unmapped = connection.execute(
                """
                SELECT COUNT(*)
                FROM source.chunk_embeddings_rowids AS e
                JOIN source.document_chunks AS c ON c.chunk_id = e.id
                LEFT JOIN map_points AS p ON p.chunk_id = e.id
                WHERE p.chunk_id IS NULL AND (c.source_id != 'hansard' OR c.is_current = 1)
                """,
            ).fetchone()[0]
            has_bills = connection.execute(
                "SELECT 1 FROM source.sqlite_master WHERE name = 'hansard_bills'",
            ).fetchone()
            bill_titles: dict[str, str] = (
                dict(connection.execute("SELECT id, name FROM source.hansard_bills"))
                if has_bills
                else {}
            )
        return LoadedMap(built_at, chunks, clusters, int(unmapped), bill_titles)

    def search_text(self, query: str, *, limit: int) -> list[ScoredChunk]:
        """Return chunks containing every word, best first; quotes match an exact phrase."""
        expression = _match_expression(query)
        if not expression:
            return []
        with closing(sqlite3.connect(self._uri(self._map_path), uri=True)) as connection:
            rows = connection.execute(
                """
                SELECT p.chunk_id, -bm25(map_text)
                FROM map_text JOIN map_points AS p ON p.point_id = map_text.rowid
                WHERE map_text MATCH ?
                ORDER BY bm25(map_text) LIMIT ?
                """,
                (expression, limit),
            ).fetchall()
        return [ScoredChunk(chunk_id=row[0], score=float(row[1])) for row in rows]

    @staticmethod
    def _uri(path: Path) -> str:
        """Address a database file so that it can only be read."""
        return f"{path.resolve().as_uri()}?mode=ro"


def _match_expression(query: str) -> str:
    """Turn typed words and quoted phrases into a safe FTS5 query that needs all of them."""
    phrases = (phrase or word for phrase, word in _SEARCH_TOKEN.findall(query))
    return " AND ".join(f'"{phrase}"' for phrase in phrases if re.search(r"\w", phrase))
