"""Use case for finding claims and labelling their stance on each statement."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextvars import copy_context
from datetime import date

from ddd_policy_tracer.completion.claim_search.models import ClaimFilters, ClaimSort, FoundClaim
from ddd_policy_tracer.completion.claim_search.service_layer import ClaimSearchService

from .labelling import StanceLabeller
from .models import (
    Assessment,
    ClaimToLabel,
    StanceSearch,
    StanceStatement,
    StatementAssessments,
)
from .proposing import StatementProposer
from .repository import StanceRepository

BATCH_SIZE = 20
# Statements are chosen from claims spread over this many of the best matches, because the very
# best ones mostly repeat the topic's own words and leave out the arguments about it.
SAMPLE_POOL = 600
SAMPLE_SIZE = 60
MAX_CONSECUTIVE_FAILURES = 3

logger = logging.getLogger(__name__)


class ClaimStanceService:
    """Label the claims a question finds, paying only for labels not already saved."""

    def __init__(
        self,
        *,
        search: ClaimSearchService,
        repository: StanceRepository,
        proposer: StatementProposer,
        labeller: StanceLabeller,
        concurrency: int = 8,
    ) -> None:
        """Bind the use case to claim search, storage and its two model ports."""
        if concurrency < 1:
            raise ValueError("concurrency must be at least one")
        self._search = search
        self._repository = repository
        self._proposer = proposer
        self._labeller = labeller
        self._concurrency = concurrency

    def assess(
        self,
        question: str,
        *,
        today: date,
        statement: str | None = None,
        filters: ClaimFilters | None = None,
        limit: int = 200,
        use_models: bool = True,
    ) -> StanceSearch:
        """Return the most relevant claims up to the limit with their stance per statement.

        A given statement is used as it stands. Without ``use_models`` nothing is paid for:
        only saved statements and labels are returned, with a count of what is missing.
        """
        found = self._search.search(
            question,
            today=today,
            filters=filters,
            sort=ClaimSort.RELEVANCE,
            page_size=limit,
        )
        if statement is not None:
            statements: tuple[StanceStatement, ...] = (StanceStatement(text=statement),)
        elif found.reading.topic:
            statements = self._statements(
                question,
                topic=found.reading.topic,
                own=found.items,
                today=today,
                use_models=use_models,
            )
        else:
            raise ValueError("Name a topic or a statement to judge claims against.")

        claim_ids = [claim.claim_id for claim in found.items]
        labels = {
            judged.statement_id: self._repository.find_assessments(
                judged,
                labeller_version=self._labeller.version,
                claim_ids=claim_ids,
            )
            for judged in statements
        }
        saved = sum(map(len, labels.values()))
        failures = self._label_missing(statements, found.items, labels) if use_models else ()
        return StanceSearch(
            search=found,
            statements=tuple(
                StatementAssessments(
                    statement=judged,
                    assessments=tuple(
                        labels[judged.statement_id][claim_id]
                        for claim_id in claim_ids
                        if claim_id in labels[judged.statement_id]
                    ),
                    unlabelled=len(claim_ids) - len(labels[judged.statement_id]),
                )
                for judged in statements
            ),
            newly_labelled=sum(map(len, labels.values())) - saved,
            failures=failures,
        )

    def _statements(
        self,
        question: str,
        *,
        topic: str,
        own: Sequence[FoundClaim],
        today: date,
        use_models: bool,
    ) -> tuple[StanceStatement, ...]:
        """Return the question's statements, choosing them the first time it is asked.

        Half the claims shown come from the question's own results, so its speakers' arguments
        are covered, and half from everyone's, so that two members asked about separately are
        judged on the same things.
        """
        version = self._proposer.version
        proposal = self._repository.find_proposal(question, version)
        if proposal is None:
            if not use_models:
                return ()
            sample = self._search.search(
                topic,
                today=today,
                filters=ClaimFilters(),
                sort=ClaimSort.RELEVANCE,
                page_size=SAMPLE_POOL,
            )
            if not sample.items:
                return ()
            shown = {
                claim.claim_id: claim.restated
                for claims in (own, sample.items)
                for claim in _spread(claims, SAMPLE_SIZE // 2)
            }
            proposal = self._proposer.propose(
                question,
                saved=self._repository.find_statements(topic),
                claims=list(shown.values()),
            )
            self._repository.save_proposal(
                question,
                topic=topic,
                proposer_version=version,
                proposal=proposal,
            )
        return proposal.statements

    def _label_missing(
        self,
        statements: Sequence[StanceStatement],
        claims: Sequence[FoundClaim],
        labels: dict[str, dict[str, Assessment]],
    ) -> tuple[str, ...]:
        """Label what has no label yet, saving each batch as it arrives.

        Labels are added to ``labels``. Returns the failures, and gives up when the provider
        keeps failing.
        """
        missing = {
            judged.statement_id: [
                claim for claim in claims if claim.claim_id not in labels[judged.statement_id]
            ]
            for judged in statements
        }
        wanted = {claim.claim_id for waiting in missing.values() for claim in waiting}
        if not wanted:
            return ()
        neighbours = self._repository.load_neighbours(sorted(wanted))
        failures: list[str] = []
        failures_in_a_row = 0
        with ThreadPoolExecutor(max_workers=self._concurrency) as pool:
            running: dict[Future[list[Assessment]], StanceStatement] = {}
            for judged in statements:
                for batch in _batches(missing[judged.statement_id]):
                    shown = [to_label(claim, neighbours) for claim in batch]
                    # Usage is collected through the context, which threads do not inherit.
                    running[
                        pool.submit(copy_context().run, self._labeller.label, judged, shown)
                    ] = judged
            for done in as_completed(running):
                judged = running[done]
                if done.cancelled():
                    continue
                try:
                    assessments = done.result()
                except Exception as exc:
                    # Any provider fault loses this batch only, and it is tried again next time.
                    error = f"{type(exc).__name__}: {exc}"
                    logger.warning("stance_labelling_failed error=%s", error)
                    failures.append(error)
                    failures_in_a_row += 1
                    if failures_in_a_row >= MAX_CONSECUTIVE_FAILURES:
                        for waiting in running:
                            waiting.cancel()
                    continue
                failures_in_a_row = 0
                self._repository.save_assessments(
                    judged,
                    labeller_version=self._labeller.version,
                    assessments=assessments,
                )
                labels[judged.statement_id].update(
                    {assessment.claim_id: assessment for assessment in assessments},
                )
        return tuple(failures)


def _spread(claims: Sequence[FoundClaim], count: int) -> list[FoundClaim]:
    """Take evenly spaced claims, from the best match to the weakest."""
    step = max(len(claims) / count, 1)
    return [claims[int(index * step)] for index in range(min(count, len(claims)))]


def _batches(claims: Sequence[FoundClaim]) -> Iterator[Sequence[FoundClaim]]:
    """Split claims into the numbers a labeller judges at once."""
    for start in range(0, len(claims), BATCH_SIZE):
        yield claims[start : start + BATCH_SIZE]


def to_label(claim: FoundClaim, neighbours: dict[str, tuple[str, str]]) -> ClaimToLabel:
    """Keep only what a labeller may see of a claim."""
    before, after = neighbours.get(claim.claim_id, ("", ""))
    return ClaimToLabel(
        claim_id=claim.claim_id,
        quote=claim.quote,
        restated=claim.restated,
        debate_title=claim.debate_title,
        before=before,
        after=after,
    )
