"""Use cases for exploring a chunk map: place, read, search, and find similar chunks."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .models import ChunkCorpus, ChunkDetail, ChunkMapStore, QueryEmbedder, ScoredChunk

# Blocs match the front end's partyBloc in frontend/lib/billSummary.ts.
BLOCS = ("Labor", "Coalition", "Greens", "Crossbench", "Not recorded")
_BLOC_BY_PARTY = {
    "ALP": 0,
    "LP": 1,
    "LIB": 1,
    "LNP": 1,
    "NATS": 1,
    "NAT": 1,
    "NP": 1,
    "NPA": 1,
    "CLP": 1,
    "AG": 2,
    "GRN": 2,
}


@dataclass(frozen=True)
class RankedPoints:
    """List map points, best first, with a score for each."""

    points: list[int]
    scores: list[float]


@dataclass(frozen=True)
class PlacedDetail:
    """Pair one chunk's text with its point, and its neighbours in the speech with theirs."""

    point: int
    chunk: ChunkDetail
    previous_point: int | None
    next_point: int | None


class ChunkMapExplorer:
    """Answer the explorer page's questions, naming chunks by their point number."""

    def __init__(
        self,
        store: ChunkMapStore,
        corpus: ChunkCorpus,
        embed_query: QueryEmbedder,
    ) -> None:
        """Number the mapped chunks and keep the sources that describe and search them."""
        chunk_map = store.load()
        self._map = chunk_map
        self._store = store
        self._corpus = corpus
        self._embed_query = embed_query
        self._point_by_chunk = {
            chunk.chunk_id: point for point, chunk in enumerate(chunk_map.chunks)
        }
        chunks = chunk_map.chunks
        self._speakers, speaker_codes = _encode(chunk.speaker_name or "" for chunk in chunks)
        self._houses, house_codes = _encode(chunk.house or "" for chunk in chunks)
        self._months, month_codes = _encode((chunk.published_at or "")[:7] for chunk in chunks)
        # Few combinations of bills occur, so each point carries the number of its combination.
        self._bills, _ = _encode(bill_id for chunk in chunks for bill_id in chunk.bill_ids)
        bill_codes = {bill_id: code for code, bill_id in enumerate(self._bills)}
        bill_sets, bill_set_codes = _encode(chunk.bill_ids for chunk in chunks)
        self._bill_set_members = [[bill_codes[bill] for bill in bills] for bills in bill_sets]
        blocs = [_bloc(chunk.party) for chunk in chunks]
        self._columns = b"".join(
            (
                np.array([chunk.x for chunk in chunks], dtype="<f4").tobytes(),
                np.array([chunk.y for chunk in chunks], dtype="<f4").tobytes(),
                np.array([chunk.cluster_id for chunk in chunks], dtype="<i2").tobytes(),
                np.array(speaker_codes, dtype="<u2").tobytes(),
                np.array(month_codes, dtype="<u2").tobytes(),
                np.array(bill_set_codes, dtype="<u2").tobytes(),
                np.array(blocs, dtype="u1").tobytes(),
                np.array(house_codes, dtype="u1").tobytes(),
            ),
        )

    def summary(self) -> dict[str, Any]:
        """Describe the map, its clusters, and what the numbers in the columns stand for."""
        return {
            "built_at": self._map.built_at,
            "count": len(self._map.chunks),
            "unmapped_count": self._map.unmapped_count,
            "clusters": [
                {
                    "id": cluster.cluster_id,
                    "label": ", ".join(cluster.terms) or f"Cluster {cluster.cluster_id + 1}",
                    "size": cluster.size,
                    "x": cluster.x,
                    "y": cluster.y,
                }
                for cluster in self._map.clusters
            ],
            "speakers": self._speakers,
            "months": self._months,
            "houses": self._houses,
            "blocs": BLOCS,
            "bills": [
                {"id": bill_id, "title": self._map.bill_titles.get(bill_id, "")}
                for bill_id in self._bills
            ],
            "bill_sets": self._bill_set_members,
        }

    def columns(self) -> bytes:
        """Pack every point as arrays: x, y, cluster, speaker, month, bill set, bloc, house."""
        return self._columns

    def read(self, points: Sequence[int]) -> list[PlacedDetail]:
        """Return the text and context of the requested points, in order."""
        chunk_ids = [
            self._map.chunks[point].chunk_id
            for point in points
            if 0 <= point < len(self._map.chunks)
        ]
        return [
            PlacedDetail(
                point=self._point_by_chunk[chunk.chunk_id],
                chunk=chunk,
                previous_point=self._point_by_chunk.get(chunk.previous_chunk_id or ""),
                next_point=self._point_by_chunk.get(chunk.next_chunk_id or ""),
            )
            for chunk in self._corpus.describe(chunk_ids)
        ]

    def find_point(self, chunk_id: str) -> int | None:
        """Return the point for a chunk, or none when it is not on the map."""
        return self._point_by_chunk.get(chunk_id)

    def similar(self, point: int, *, limit: int) -> RankedPoints | None:
        """Return the points closest in meaning to one point, or none if it does not exist."""
        if not 0 <= point < len(self._map.chunks):
            return None
        matches = self._corpus.similar_to_chunk(self._map.chunks[point].chunk_id, limit=limit)
        return None if matches is None else self._rank(matches)

    def search_words(self, query: str) -> RankedPoints:
        """Return every point whose text contains all the words, so filters lose no matches."""
        limit = len(self._map.chunks) + 1
        return self._rank(self._store.search_text(query, limit=limit))

    def search_meaning(self, query: str, *, limit: int) -> RankedPoints:
        """Return the points closest in meaning to the query."""
        return self._rank(self._corpus.similar_to_vector(self._embed_query(query), limit=limit))

    def _rank(self, matches: Iterable[ScoredChunk]) -> RankedPoints:
        """Convert matches to points, leaving out chunks that are not on the map."""
        placed = [
            (self._point_by_chunk[match.chunk_id], round(match.score, 4))
            for match in matches
            if match.chunk_id in self._point_by_chunk
        ]
        return RankedPoints([point for point, _ in placed], [score for _, score in placed])


def _encode[T: (str, tuple[str, ...])](values: Iterable[T]) -> tuple[list[T], list[int]]:
    """Replace repeated values with positions in a sorted list of the distinct ones."""
    listed = list(values)
    distinct = sorted(set(listed))
    codes = {value: code for code, value in enumerate(distinct)}
    return distinct, [codes[value] for value in listed]


def _bloc(party: str | None) -> int:
    """Place a Hansard party code on its side of the chamber."""
    code = (party or "").strip().upper()
    return _BLOC_BY_PARTY.get(code, 3) if code else 4
