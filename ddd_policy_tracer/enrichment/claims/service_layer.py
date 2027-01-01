"""Use case that extracts claims from saved speeches and records what was read."""

from __future__ import annotations

import asyncio
import logging

from .extractor import AbstractClaimExtractor
from .models import Claim, ExtractionReport, SpeechToRead
from .repository import AbstractClaimRepository
from .sentences import number_speech, quote_claims
from .speech_source import AbstractSpeechSource, SpeechSelection

MAX_CONSECUTIVE_FAILURES = 10

logger = logging.getLogger(__name__)


async def extract_claims(
    *,
    speeches: AbstractSpeechSource,
    claims: AbstractClaimRepository,
    extractor: AbstractClaimExtractor,
    selection: SpeechSelection,
    concurrency: int = 1,
) -> ExtractionReport:
    """Extract claims from every selected speech this extractor version has not finished.

    Each speech is saved whole or not at all, so a stopped run can be started again. The
    selection's limit counts speeches sent to the extractor, not ones already finished.
    """
    if concurrency < 1:
        raise ValueError("concurrency must be at least one")
    await claims.prepare()
    speech_ids = await speeches.list_speech_ids(selection)
    waiting = iter(speech_ids)
    results: list[ExtractionReport] = []
    started = 0
    failures_in_a_row = 0

    def may_continue() -> bool:
        """Check the limit and whether the provider still seems to work."""
        return failures_in_a_row < MAX_CONSECUTIVE_FAILURES and (
            selection.limit is None or started < selection.limit
        )

    async def work() -> None:
        """Take speeches one at a time until none are left or the run must stop."""
        nonlocal started, failures_in_a_row
        while may_continue() and (speech_id := next(waiting, None)) is not None:
            speech = await speeches.get_speech(speech_id)
            if await claims.reuse_completed(speech, extractor.version):
                results.append(ExtractionReport(skipped_speeches=1))
                continue
            if not may_continue():
                return
            started += 1
            result = await _extract_speech(speech, claims=claims, extractor=extractor)
            failures_in_a_row = failures_in_a_row + 1 if result.failures else 0
            results.append(result)

    async with asyncio.TaskGroup() as group:
        for _ in range(concurrency):
            group.create_task(work())

    return ExtractionReport.combine(
        len(speech_ids),
        results,
        stopped_early=failures_in_a_row >= MAX_CONSECUTIVE_FAILURES,
    )


async def _extract_speech(
    speech: SpeechToRead,
    *,
    claims: AbstractClaimRepository,
    extractor: AbstractClaimExtractor,
) -> ExtractionReport:
    """Read one speech section by section, then save its claims or its failure."""
    numbered = number_speech(speech)
    found: dict[str, Claim] = {}
    rejected = 0
    try:
        for section in numbered.sections:
            drafts = await asyncio.to_thread(extractor.extract, section)
            quoted, refused = quote_claims(
                drafts,
                section=section,
                numbered=numbered,
                party=speech.party,
                extractor_version=extractor.version,
            )
            rejected += refused
            for claim in quoted:
                found.setdefault(claim.claim_id, claim)
    except Exception as exc:
        # Any provider fault fails this speech only; the run stops if they keep coming.
        error = f"{type(exc).__name__}: {exc}"
        logger.warning("claim_extraction_failed speech_id=%s error=%s", speech.speech_id, error)
        await claims.save_failed(speech, extractor.version, error)
        return ExtractionReport(failures=(f"{speech.speech_id}: {error}",))
    await claims.save_completed(speech, extractor.version, list(found.values()), rejected)
    return ExtractionReport(
        extracted_speeches=1,
        saved_claims=len(found),
        rejected_claims=rejected,
    )
