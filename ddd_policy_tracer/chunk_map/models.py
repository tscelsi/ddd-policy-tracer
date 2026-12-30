"""Records and ports for laying out and exploring embedded chunks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float32]
IntArray = npt.NDArray[np.int32]

UNCLUSTERED = -1


@dataclass(frozen=True)
class EmbeddedCorpus:
    """Hold the current embedded chunks; row N of ``vectors`` embeds text N."""

    chunk_ids: list[str]
    texts: list[str]
    vectors: FloatArray


@dataclass(frozen=True)
class ChunkCluster:
    """Name one dense region of the map by the words that set its chunks apart."""

    cluster_id: int
    terms: tuple[str, ...]
    size: int
    x: float
    y: float


@dataclass(frozen=True)
class ChunkMap:
    """Place every embedded chunk in two dimensions and group it into a cluster."""

    chunk_ids: list[str]
    positions: FloatArray
    cluster_ids: IntArray
    clusters: list[ChunkCluster]


@dataclass(frozen=True)
class MappedChunk:
    """Describe a placed chunk with the metadata used to colour and filter it."""

    chunk_id: str
    x: float
    y: float
    cluster_id: int
    published_at: str | None
    speaker_name: str | None
    party: str | None
    house: str | None
    bill_ids: tuple[str, ...]


@dataclass(frozen=True)
class ChunkDetail:
    """Hold one chunk's full text and the context a reader needs to place it."""

    chunk_id: str
    text: str
    published_at: str | None
    speaker_name: str | None
    party: str | None
    house: str | None
    chamber: str | None
    debate_category: str | None
    debate_titles: tuple[str, ...]
    speech_id: str | None
    previous_chunk_id: str | None
    next_chunk_id: str | None


@dataclass(frozen=True)
class ScoredChunk:
    """Rank one chunk; higher scores are closer matches."""

    chunk_id: str
    score: float


@dataclass(frozen=True)
class LoadedMap:
    """Hold a saved map joined to the chunks that still exist."""

    built_at: str
    chunks: list[MappedChunk]
    clusters: list[ChunkCluster]
    unmapped_count: int
    bill_titles: dict[str, str]


class ChunkCorpus(Protocol):
    """Read embedded chunks from the database that owns them."""

    def load_embedded(self) -> EmbeddedCorpus:
        """Return every current chunk that has an embedding."""
        ...

    def describe(self, chunk_ids: Sequence[str]) -> list[ChunkDetail]:
        """Return full text and context for the chunks that still exist, in request order."""
        ...

    def similar_to_chunk(self, chunk_id: str, *, limit: int) -> list[ScoredChunk] | None:
        """Return current chunks nearest in meaning to a chunk, or none if it has no embedding."""
        ...

    def similar_to_vector(self, vector: Sequence[float], *, limit: int) -> list[ScoredChunk]:
        """Return current chunks nearest in meaning to a query embedding."""
        ...


class ChunkMapStore(Protocol):
    """Keep one built map, and search the text it was built from."""

    def exists(self) -> bool:
        """Report whether a usable map has been built."""
        ...

    def save(self, chunk_map: ChunkMap, texts: Sequence[str]) -> None:
        """Replace the stored map; ``texts`` follow the order of its chunks."""
        ...

    def load(self) -> LoadedMap:
        """Return the stored map joined to the chunks that still exist."""
        ...

    def search_text(self, query: str, *, limit: int) -> list[ScoredChunk]:
        """Return chunks containing every word of a query, best first."""
        ...


class QueryEmbedder(Protocol):
    """Turn a typed question into a vector comparable with chunk embeddings."""

    def __call__(self, query: str) -> list[float]:
        """Embed one query."""
        ...
