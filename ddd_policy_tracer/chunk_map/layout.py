"""Project chunk embeddings onto a plane, group them, and name each group.

Embeddings are reduced with PCA, laid out with UMAP, and clustered on the
resulting plane so that a cluster is always a region the reader can see.
Chunks between dense regions stay unclustered rather than being forced into one.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import cast

import numpy as np
from sklearn.cluster import HDBSCAN  # type: ignore[import-untyped]
from sklearn.decomposition import PCA  # type: ignore[import-untyped]
from sklearn.feature_extraction.text import (  # type: ignore[import-untyped]
    ENGLISH_STOP_WORDS,
    CountVectorizer,
)

from .models import (
    UNCLUSTERED,
    ChunkCluster,
    ChunkMap,
    EmbeddedCorpus,
    FloatArray,
    IntArray,
)

logger = logging.getLogger(__name__)

_PCA_DIMENSIONS = 50
_NEIGHBOURS = 15
_TERMS_PER_CLUSTER = 4
_MAX_VOCABULARY = 60_000
# Forms of address and procedure appear in every debate, so they never name a topic.
_PARLIAMENTARY_WORDS = frozenset(
    """
    honourable member members senator senators minister ministers speaker president deputy
    acting chair parliament house senate chamber government governments opposition coalition
    labor liberal liberals nationals party bill bills act question questions time today
    australia australian australians people country year years week day say said says just
    like know want need make going think thank thanks really actually point order leave
    motion amendment amendments question mr mrs ms dr thing things lot got does did don
    ve ll re isn doesn didn won wouldn can couldn aren wasn weren let new way
    """.split(),
)


def build_chunk_map(corpus: EmbeddedCorpus, *, min_cluster_size: int | None = None) -> ChunkMap:
    """Lay out and cluster a corpus; cluster size scales with the corpus unless given."""
    count = len(corpus.chunk_ids)
    if count == 0:
        raise ValueError("There are no embedded chunks to map")
    smallest = min_cluster_size or max(5, min(150, count // 100))
    logger.info("Laying out %d chunks (the slow step)", count)
    positions = project(corpus.vectors)
    logger.info("Clustering, with at least %d chunks per cluster", smallest)
    cluster_ids = cluster(positions, min_cluster_size=smallest)
    logger.info("Naming %d clusters", len(np.unique(cluster_ids[cluster_ids >= 0])))
    return ChunkMap(
        chunk_ids=corpus.chunk_ids,
        positions=positions,
        cluster_ids=cluster_ids,
        clusters=describe_clusters(corpus.texts, positions, cluster_ids),
    )


def project(vectors: FloatArray) -> FloatArray:
    """Place similar embeddings near each other on a plane spanning -1 to 1."""
    count = len(vectors)
    if count <= _NEIGHBOURS + 1:
        # Too few chunks for a neighbour graph; the two strongest directions are enough.
        padded = np.zeros((count, 2), dtype=np.float32)
        centred = vectors - vectors.mean(axis=0)
        if count > 1:
            left, scale, _ = np.linalg.svd(centred, full_matrices=False)
            kept = min(2, len(scale))
            padded[:, :kept] = left[:, :kept] * scale[:kept]
        return _fit_to_unit_square(padded)

    import umap  # type: ignore[import-untyped]

    dimensions = min(_PCA_DIMENSIONS, count - 1, vectors.shape[1])
    reduced = PCA(n_components=dimensions, svd_solver="randomized", random_state=0).fit_transform(
        vectors,
    )
    # No fixed UMAP seed: seeding forces a single thread, which is several times slower.
    layout = umap.UMAP(n_neighbors=_NEIGHBOURS, min_dist=0.05, metric="cosine").fit_transform(
        reduced,
    )
    return _fit_to_unit_square(np.asarray(layout, dtype=np.float32))


def cluster(positions: FloatArray, *, min_cluster_size: int) -> IntArray:
    """Group dense regions, numbered from the largest cluster; sparse chunks get -1."""
    if len(positions) < max(2, min_cluster_size):
        return np.full(len(positions), UNCLUSTERED, dtype=np.int32)
    labels = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min(10, min_cluster_size),
        cluster_selection_method="leaf",
        copy=True,
    ).fit_predict(positions.astype(np.float64))
    found, sizes = np.unique(labels[labels >= 0], return_counts=True)
    renumbered = np.full(len(positions), UNCLUSTERED, dtype=np.int32)
    for cluster_id, label in enumerate(found[np.argsort(-sizes, kind="stable")]):
        renumbered[labels == label] = cluster_id
    return renumbered


def describe_clusters(
    texts: Sequence[str],
    positions: FloatArray,
    cluster_ids: IntArray,
) -> list[ChunkCluster]:
    """Name each cluster by the terms far more common in it than across the corpus."""
    count = int(cluster_ids.max(initial=UNCLUSTERED)) + 1
    if count == 0:
        return []
    vectorizer = CountVectorizer(
        stop_words=sorted(ENGLISH_STOP_WORDS | _PARLIAMENTARY_WORDS),
        token_pattern=r"(?u)\b[^\W\d_]{3,}\b",  # noqa: S106
        ngram_range=(1, 2),
        min_df=1 if len(texts) < 1000 else 10,
        max_features=_MAX_VOCABULARY,
        binary=True,
    )
    try:
        occurrences = vectorizer.fit_transform(texts)
    except ValueError:  # Every word was a stop word.
        occurrences = None
    vocabulary = vectorizer.get_feature_names_out() if occurrences is not None else np.array([])
    overall = (
        np.asarray(occurrences.sum(axis=0)).ravel() / len(texts)
        if occurrences is not None
        else np.array([])
    )
    clusters = []
    for cluster_id in range(count):
        members = np.flatnonzero(cluster_ids == cluster_id)
        terms: tuple[str, ...] = ()
        if occurrences is not None:
            share = np.asarray(occurrences[members].sum(axis=0)).ravel() / len(members)
            # Weight how common a term is here by how unusual that is elsewhere.
            scores = share * np.log((share + 1e-9) / (overall + 1e-3)).clip(min=0)
            ranked = [str(vocabulary[i]) for i in np.argsort(-scores)[:40] if scores[i] > 0]
            terms = _distinct_terms(ranked)
        # The median member sits inside the cluster even when it is curved or split.
        centre = np.median(positions[members], axis=0)
        clusters.append(
            ChunkCluster(
                cluster_id=cluster_id,
                terms=terms,
                size=len(members),
                x=float(centre[0]),
                y=float(centre[1]),
            ),
        )
    return clusters


def _distinct_terms(ranked: Sequence[str]) -> tuple[str, ...]:
    """Keep the strongest terms, dropping any that repeat a word already used."""
    kept: list[str] = []
    used: set[str] = set()
    for term in ranked:
        stems = {word.removesuffix("s") for word in term.split()}
        if stems & used:
            continue
        kept.append(term)
        used |= stems
        if len(kept) == _TERMS_PER_CLUSTER:
            break
    return tuple(kept)


def _fit_to_unit_square(layout: FloatArray) -> FloatArray:
    """Centre a layout and scale its longer side to run from -1 to 1."""
    low, high = layout.min(axis=0), layout.max(axis=0)
    span = float((high - low).max()) or 1.0
    return cast(FloatArray, ((layout - (low + high) / 2) * (2 / span)).astype(np.float32))
