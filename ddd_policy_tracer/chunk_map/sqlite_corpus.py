"""Read embedded chunks from the pipeline's SQLite database without changing it."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

import numpy as np
import sqlite_vec  # type: ignore[import-untyped]
from sqlite_vec import serialize_float32

from .models import ChunkCorpus, ChunkDetail, EmbeddedCorpus, ScoredChunk

# sqlite-vec refuses nearest-neighbour queries for more rows than this.
MAX_NEIGHBOURS = 4096
_CURRENT = "(c.source_id != 'hansard' OR c.is_current = 1)"


class SQLiteChunkCorpus(ChunkCorpus):
    """Read ``document_chunks`` and ``chunk_embeddings`` over read-only connections."""

    def __init__(self, database_path: Path) -> None:
        """Bind to an existing chunk database."""
        self._database_uri = f"{database_path.resolve(strict=True).as_uri()}?mode=ro"

    def load_embedded(self) -> EmbeddedCorpus:
        """Return every current chunk that has an embedding, with vectors scaled to unit length."""
        with closing(self._connect()) as connection:
            wanted: dict[str, str] = dict(
                connection.execute(
                    f"SELECT c.chunk_id, c.chunk_text FROM document_chunks AS c WHERE {_CURRENT}",  # noqa: S608
                ),
            )
            chunk_ids: list[str] = []
            blobs = bytearray()
            for chunk_id, blob in connection.execute(
                "SELECT chunk_id, embedding FROM chunk_embeddings",
            ):
                if chunk_id in wanted:
                    chunk_ids.append(chunk_id)
                    blobs += blob
        if not chunk_ids:
            return EmbeddedCorpus([], [], np.empty((0, 0), dtype=np.float32))
        vectors = np.frombuffer(blobs, dtype=np.float32).reshape(len(chunk_ids), -1)
        lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors /= np.where(lengths == 0, 1, lengths)
        return EmbeddedCorpus(chunk_ids, [wanted[chunk_id] for chunk_id in chunk_ids], vectors)

    def describe(self, chunk_ids: Sequence[str]) -> list[ChunkDetail]:
        """Return text and context, including the chunks either side in the same speech."""
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT c.chunk_id, c.chunk_text, c.published_at, c.speaker_name, c.party,
                       c.house, c.chamber, c.debate_category, c.debate_titles, c.speech_id,
                       c.source_document_id,
                       before.chunk_id, before.speech_id, after.chunk_id, after.speech_id
                FROM json_each(?) AS wanted
                JOIN document_chunks AS c ON c.chunk_id = wanted.value
                LEFT JOIN document_chunks AS before
                  ON before.source_id = c.source_id
                 AND before.source_document_id = c.source_document_id
                 AND before.document_checksum = c.document_checksum
                 AND before.chunk_index = c.chunk_index - 1
                LEFT JOIN document_chunks AS after
                  ON after.source_id = c.source_id
                 AND after.source_document_id = c.source_document_id
                 AND after.document_checksum = c.document_checksum
                 AND after.chunk_index = c.chunk_index + 1
                ORDER BY wanted.key
                """,
                (json.dumps(list(chunk_ids)),),
            ).fetchall()
        return [
            ChunkDetail(
                chunk_id=row[0],
                text=row[1],
                published_at=row[2],
                speaker_name=row[3],
                party=row[4],
                house=row[5],
                chamber=row[6],
                debate_category=row[7],
                debate_titles=tuple(json.loads(row[8])) if row[8] else (),
                speech_id=row[9],
                # A sitting's chunks run on from one speech to the next, so stop at its edges.
                previous_chunk_id=row[11] if row[12] == row[9] else None,
                next_chunk_id=row[13] if row[14] == row[9] else None,
            )
            for row in rows
        ]

    def similar_to_chunk(self, chunk_id: str, *, limit: int) -> list[ScoredChunk] | None:
        """Return the chunks nearest to a stored embedding, leaving out the chunk itself."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT embedding FROM chunk_embeddings WHERE chunk_id = ?",
                (chunk_id,),
            ).fetchone()
            if row is None:
                return None
            matches = self._nearest(connection, row[0], limit + 1)
        return [match for match in matches if match.chunk_id != chunk_id][:limit]

    def similar_to_vector(self, vector: Sequence[float], *, limit: int) -> list[ScoredChunk]:
        """Return the chunks nearest to a query embedding."""
        with closing(self._connect()) as connection:
            return self._nearest(connection, serialize_float32(list(vector)), limit)

    def _nearest(
        self,
        connection: sqlite3.Connection,
        embedding: bytes,
        limit: int,
    ) -> list[ScoredChunk]:
        """Rank stored embeddings by cosine similarity to one vector.

        The embedding model returns unit vectors, so cosine follows from straight-line distance.
        """
        rows = connection.execute(
            f"""
            SELECT n.chunk_id, 1 - n.distance * n.distance / 2
            FROM (
                SELECT chunk_id, distance FROM chunk_embeddings
                WHERE embedding MATCH ? AND k = ?
            ) AS n
            JOIN document_chunks AS c ON c.chunk_id = n.chunk_id
            WHERE {_CURRENT}
            ORDER BY n.distance
            """,  # noqa: S608
            (embedding, min(limit, MAX_NEIGHBOURS)),
        ).fetchall()
        return [ScoredChunk(chunk_id=row[0], score=float(row[1])) for row in rows]

    def _connect(self) -> sqlite3.Connection:
        """Open the database read-only with vector search available."""
        connection = sqlite3.connect(self._database_uri, uri=True)
        connection.enable_load_extension(True)
        try:
            sqlite_vec.load(connection)
        finally:
            connection.enable_load_extension(False)
        return connection
