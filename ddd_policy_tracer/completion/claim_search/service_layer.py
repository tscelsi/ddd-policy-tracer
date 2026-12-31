"""Use case for finding every claim that fits a question."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from datetime import date
from typing import Protocol

from ddd_policy_tracer.completion.retrieval.service_layer import QueryEmbedder, embed_query

from .models import (
    ClaimFilters,
    ClaimMatch,
    ClaimSearch,
    ClaimSearchOptions,
    ClaimSort,
    FoundClaim,
    TimelineCount,
)
from .reading import QuestionReader, topic_words

# The least cosine similarity between a topic and a restatement that counts as a match.
# In samples of seven topics over 47,936 claims, nearly all claims from 0.45 up were on topic,
# and those from 0.40 to 0.45 were mixed.
MIN_SIMILARITY = 0.45
_RRF_K = 60


class ClaimIndex(Protocol):
    """Port for reading saved claims."""

    def find(
        self,
        filters: ClaimFilters,
        *,
        words: Sequence[str] = (),
        embedding: Sequence[float] | None = None,
        min_similarity: float = 0.0,
    ) -> list[ClaimMatch]:
        """Return current claims within the filters.

        With a topic, keep only claims similar enough to it or containing all its words.
        """
        ...

    def load(self, claim_ids: Sequence[str]) -> list[FoundClaim]:
        """Return the given claims, in the order asked for."""
        ...

    def options(self) -> ClaimSearchOptions:
        """Return the filter values in use and how much has been read."""
        ...


class ClaimSearchService:
    """Read a question, find the claims that fit, and count them."""

    def __init__(
        self,
        *,
        index: ClaimIndex,
        embedding_service: QueryEmbedder,
        reader: QuestionReader,
        min_similarity: float = MIN_SIMILARITY,
    ) -> None:
        """Bind the search to its index, query model and question reader."""
        self._index = index
        self._embedding_service = embedding_service
        self._reader = reader
        self._min_similarity = min_similarity

    def options(self) -> ClaimSearchOptions:
        """Return the filter values in use and how much has been read."""
        return self._index.options()

    def search(
        self,
        question: str,
        *,
        today: date,
        filters: ClaimFilters | None = None,
        sort: ClaimSort | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> ClaimSearch:
        """Return one page of every claim that fits.

        Filters the reader has chosen replace the ones read from the question, but the topic
        still comes from it. With no topic, every claim within the filters fits.
        """
        if page < 1 or page_size < 1:
            raise ValueError("page and page_size must be at least one")
        reading = self._reader.read(question, today=today)
        if filters is not None:
            reading = replace(reading, filters=filters, notes=())
        embedding = (
            embed_query(reading.topic, embedding_service=self._embedding_service)
            if reading.topic
            else None
        )
        matches = self._index.find(
            reading.filters,
            words=topic_words(reading.topic),
            embedding=embedding,
            min_similarity=self._min_similarity,
        )
        order = sort or reading.sort or ClaimSort.RELEVANCE
        if order is ClaimSort.RELEVANCE and not reading.topic:
            order = ClaimSort.NEWEST
        ranked = _ranked(matches, order)
        start = (page - 1) * page_size
        return ClaimSearch(
            question=question,
            reading=reading,
            sort=order,
            items=tuple(
                self._index.load([match.claim_id for match in ranked[start : start + page_size]]),
            ),
            page=page,
            page_size=page_size,
            total=len(matches),
            speech_count=len({match.speech_id for match in matches}),
            timeline=_timeline(matches),
        )


def _ranked(matches: Sequence[ClaimMatch], sort: ClaimSort) -> list[ClaimMatch]:
    """Order claims by date, or by meaning and keyword rank combined."""
    if sort is not ClaimSort.RELEVANCE:
        # Python's sort is stable, so a day's claims keep the order they were spoken in.
        return sorted(
            matches,
            key=lambda match: match.date,
            reverse=sort is ClaimSort.NEWEST,
        )
    by_meaning = sorted(
        (match for match in matches if match.similarity is not None),
        key=lambda match: match.similarity or 0.0,
        reverse=True,
    )
    scores = {
        match.claim_id: 1 / (_RRF_K + rank) for rank, match in enumerate(by_meaning, start=1)
    }
    for match in matches:
        if match.keyword_rank is not None:
            scores[match.claim_id] = scores.get(match.claim_id, 0.0) + 1 / (
                _RRF_K + match.keyword_rank
            )
    return sorted(matches, key=lambda match: scores.get(match.claim_id, 0.0), reverse=True)


def _timeline(matches: Sequence[ClaimMatch]) -> tuple[TimelineCount, ...]:
    """Count claims per quarter and party, oldest first."""
    counts = Counter(
        (f"{match.date.year}-Q{(match.date.month + 2) // 3}", match.party) for match in matches
    )
    return tuple(
        TimelineCount(quarter=quarter, party=party, claim_count=count)
        for (quarter, party), count in sorted(
            counts.items(),
            key=lambda item: (item[0][0], item[0][1] or ""),
        )
    )
