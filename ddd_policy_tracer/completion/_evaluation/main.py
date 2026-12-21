"""Review and evaluate query-to-evidence retrieval cases."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal, TypedDict, cast

from ddd_policy_tracer.completion.filtering.metadata_filters import AppliedMetadataFilters
from ddd_policy_tracer.completion.retrieval.plans import EvidenceLane
from ddd_policy_tracer.completion.retrieval.service_layer import ChunkIdentityIndex
from ddd_policy_tracer.completion.service_layer import RagCompletionService, RetrievalTrace
from ddd_policy_tracer.completion.synthesis.models import LaneEvidenceChunk
from ddd_policy_tracer.footprint import FootprintReport, FootprintSummary

ReviewStatus = Literal["draft", "approved", "rejected"]


class RetrievalCase(TypedDict, total=False):
    """Represent one reviewed query and its conjunctive evidence targets."""

    case_id: str
    question: str
    answerable: bool
    gold_evidence_chunk_ids: list[str]
    review_status: ReviewStatus
    abstention_reason: str


@dataclass(frozen=True)
class RetrievedChunkRecord:
    """Capture one ranked passage and its provenance for evaluation review."""

    rank: int
    chunk_id: str
    chunk_text: str
    source_document_id: str
    metadata: str | None
    lanes: tuple[str, ...] = ()


@dataclass(frozen=True)
class CaseEvaluation:
    """Report one answerable query's plan, target ranks, and corpus validity."""

    case_id: str
    passed: bool
    target_ranks: dict[str, int | None]
    stale_chunk_ids: tuple[str, ...]
    retrieved_chunks: tuple[RetrievedChunkRecord, ...] = ()
    error: str | None = None
    family: str | None = None
    review_status: str = "approved"
    capability_gap: bool = False
    lane_target_ranks: dict[str, dict[str, int | None]] = dataclass_field(default_factory=dict)
    plan_mismatches: tuple[str, ...] = ()
    applied_plan: dict[str, object] = dataclass_field(default_factory=dict)
    footprint: FootprintReport | None = None


@dataclass(frozen=True)
class EvaluationReport:
    """Separate core and capability-gap scores from unanswerable case review."""

    cases: tuple[CaseEvaluation, ...]
    unanswerable_case_ids: tuple[str, ...]

    @property
    def core_cases(self) -> tuple[CaseEvaluation, ...]:
        """Return cases the system is built to answer, whose failures are regressions."""
        return tuple(case for case in self.cases if not case.capability_gap)

    @property
    def gap_cases(self) -> tuple[CaseEvaluation, ...]:
        """Return cases kept on purpose to show capabilities the system lacks."""
        return tuple(case for case in self.cases if case.capability_gap)

    @property
    def footprint(self) -> FootprintSummary:
        """Total the energy and water of every case's model calls in this round."""
        return FootprintSummary.of(
            case.footprint for case in self.cases if case.footprint is not None
        )

    @property
    def core_total(self) -> int:
        """Return the number of core cases evaluated."""
        return len(self.core_cases)

    @property
    def core_passed(self) -> int:
        """Return core cases that passed."""
        return sum(case.passed for case in self.core_cases)

    @property
    def core_failed(self) -> int:
        """Return core cases that failed; only these make an evaluation run fail."""
        return self.core_total - self.core_passed

    @property
    def gap_total(self) -> int:
        """Return the number of capability-gap cases evaluated."""
        return len(self.gap_cases)

    @property
    def gap_passed(self) -> int:
        """Return capability-gap cases that passed."""
        return sum(case.passed for case in self.gap_cases)

    @property
    def answerable_total(self) -> int:
        """Return the number of approved answerable queries evaluated."""
        return len(self.cases)

    @property
    def answerable_passed(self) -> int:
        """Return approved answerable queries with every target in the top ten."""
        return sum(case.passed for case in self.cases)

    @property
    def answerable_failed(self) -> int:
        """Return answerable retrieval failures, including stale annotations."""
        return self.answerable_total - self.answerable_passed


def validate_case(case: Mapping[str, object]) -> None:
    """Validate a query case's status and answerability evidence contract."""
    for field in ("case_id", "question"):
        value = case.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty string")

    answerable = case.get("answerable")
    if type(answerable) is not bool:
        raise ValueError("answerable must be a boolean")

    status = case.get("review_status")
    if status not in ("draft", "approved", "rejected"):
        raise ValueError("review_status must be draft, approved, or rejected")

    evidence_ids = case.get("gold_evidence_chunk_ids")
    if (
        not isinstance(evidence_ids, list)
        or any(not isinstance(chunk_id, str) or not chunk_id.strip() for chunk_id in evidence_ids)
        or len(evidence_ids) != len(set(evidence_ids))
    ):
        raise ValueError("gold_evidence_chunk_ids must contain unique non-empty chunk IDs")

    if answerable and not evidence_ids:
        raise ValueError("answerable cases require at least one gold_evidence_chunk_ids value")
    if not answerable:
        if evidence_ids:
            raise ValueError("unanswerable cases must not have gold_evidence_chunk_ids")
        reason = case.get("abstention_reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("unanswerable cases require a human-reviewed abstention_reason")
        if status == "approved":
            confirmer = case.get("absence_confirmed_by")
            if not isinstance(confirmer, str) or not confirmer.strip():
                raise ValueError("approved unanswerable cases require absence_confirmed_by")

    provenance = case.get("review_provenance")
    if status in ("approved", "rejected"):
        if not isinstance(provenance, Mapping):
            raise ValueError(f"{status} cases require review_provenance")
        if (
            provenance.get("status") != status
            or not isinstance(
                provenance.get("reviewer"),
                str,
            )
            or not str(provenance.get("reviewer")).strip()
        ):
            raise ValueError(f"{status} cases require reviewer and matching review_provenance")
        if status == "rejected":
            note = provenance.get("note")
            if not isinstance(note, str) or not note.strip():
                raise ValueError("rejected cases require a rejection reason in review_provenance")

    generation_provenance = case.get("generation_provenance")
    if generation_provenance is not None:
        if not isinstance(generation_provenance, Mapping) or any(
            not isinstance(generation_provenance.get(field), str)
            or not str(generation_provenance.get(field)).strip()
            for field in ("provider", "model", "prompt_version")
        ):
            raise ValueError("generation_provenance requires provider, model, and prompt_version")


def transition_review_status(
    case: Mapping[str, object],
    *,
    status: ReviewStatus,
    reviewer: str,
    note: str | None = None,
) -> dict[str, object]:
    """Record an explicit human decision while preserving case annotations."""
    validate_case(case)
    if not reviewer.strip():
        raise ValueError("reviewer must not be empty")
    if status == "rejected" and (note is None or not note.strip()):
        raise ValueError("rejected cases require a rejection reason in note")

    updated = dict(case)
    updated["review_status"] = status
    provenance: dict[str, str] = {
        "reviewer": reviewer.strip(),
        "status": status,
        "reviewed_at": datetime.now(UTC).isoformat(),
    }
    if note is not None and note.strip():
        provenance["note"] = note.strip()
    updated["review_provenance"] = provenance
    validate_case(cast(Mapping[str, object], updated))
    return updated


def append_evaluation_log(report: EvaluationReport, log_path: Path) -> None:
    """Append one JSON record per case, including retrieved evidence and errors."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log_file:
        for case in report.cases:
            log_file.write(
                json.dumps(
                    {
                        "case_id": case.case_id,
                        "family": case.family,
                        "review_status": case.review_status,
                        "capability_gap": case.capability_gap,
                        "passed": case.passed,
                        "plan_mismatches": case.plan_mismatches,
                        "target_ranks": case.target_ranks,
                        "lane_target_ranks": case.lane_target_ranks,
                        "stale_chunk_ids": case.stale_chunk_ids,
                        "error": case.error,
                        "applied_plan": case.applied_plan,
                        "footprint": (
                            case.footprint.to_dict() if case.footprint is not None else None
                        ),
                        "retrieved_chunks": [
                            {
                                "rank": chunk.rank,
                                "chunk_id": chunk.chunk_id,
                                "chunk_text": chunk.chunk_text,
                                "source_document_id": chunk.source_document_id,
                                "metadata": chunk.metadata,
                                "lanes": chunk.lanes,
                            }
                            for chunk in case.retrieved_chunks
                        ],
                    },
                    ensure_ascii=False,
                )
                + "\n",
            )


async def evaluate_cases(
    cases: Sequence[Mapping[str, object]],
    *,
    completion_service: RagCompletionService,
    chunk_index: ChunkIdentityIndex,
    include_drafts: bool = False,
) -> EvaluationReport:
    """Evaluate reviewed queries using metadata-filtered RAG evidence and its plan."""
    statuses = ("approved", "draft") if include_drafts else ("approved",)
    selected_answerable: list[Mapping[str, object]] = []
    selected_unanswerable: list[str] = []
    for case in cases:
        validate_case(case)
        if case["review_status"] not in statuses:
            continue
        if case["answerable"]:
            selected_answerable.append(case)
        else:
            selected_unanswerable.append(str(case["case_id"]))

    if not selected_answerable:
        raise ValueError("No approved answerable retrieval cases are available to evaluate")

    annotated_ids = sorted(
        {chunk_id for case in selected_answerable for chunk_id in _all_gold_ids(case)},
    )
    corpus_chunk_ids = chunk_index.existing_chunk_ids(annotated_ids)
    results = [
        await _evaluate_case(case, completion_service, corpus_chunk_ids)
        for case in selected_answerable
    ]
    return EvaluationReport(
        cases=tuple(results),
        unanswerable_case_ids=tuple(selected_unanswerable),
    )


async def _evaluate_case(
    case: Mapping[str, object],
    completion_service: RagCompletionService,
    corpus_chunk_ids: set[str],
) -> CaseEvaluation:
    """Retrieve one case's evidence and score its plan, flat gold, and lane gold."""
    case_id = str(case["case_id"])
    gold_ids = cast(list[str], case["gold_evidence_chunk_ids"])
    gold_by_lane = cast(Mapping[str, list[str]], case.get("gold_evidence_by_lane") or {})
    expected_plan = cast(Mapping[str, object] | None, case.get("expected_plan"))
    stale_ids = tuple(sorted(set(_all_gold_ids(case)) - corpus_chunk_ids))
    family = cast(str | None, case.get("family"))
    review_status = str(case["review_status"])
    capability_gap = bool(case.get("capability_gap", False))
    reference_date = case.get("reference_date")
    try:
        trace: RetrievalTrace = await completion_service.trace_retrieval(
            str(case["question"]),
            limit=10,
            reference_date=(
                date.fromisoformat(reference_date) if isinstance(reference_date, str) else None
            ),
        )
    except Exception as exc:
        return CaseEvaluation(
            case_id=case_id,
            passed=False,
            target_ranks=dict.fromkeys(gold_ids),
            stale_chunk_ids=stale_ids,
            error=f"{type(exc).__name__}: {exc}",
            lane_target_ranks={lane: dict.fromkeys(ids) for lane, ids in gold_by_lane.items()},
            family=family,
            review_status=review_status,
            capability_gap=capability_gap,
        )

    retrieved_chunks = tuple(
        RetrievedChunkRecord(
            rank=rank,
            chunk_id=chunk.chunk_id,
            chunk_text=chunk.chunk_text,
            source_document_id=chunk.source_document_id,
            metadata=chunk.metadata,
            lanes=_chunk_lane_names(chunk),
        )
        for rank, chunk in enumerate(trace.chunks, start=1)
    )
    retrieved_ranks = {chunk.chunk_id: chunk.rank for chunk in retrieved_chunks}
    target_ranks = {chunk_id: retrieved_ranks.get(chunk_id) for chunk_id in gold_ids}

    plan_mismatches: list[str] = []
    matched_lanes: dict[str, EvidenceLane] = {}
    if expected_plan is not None:
        plan_mismatches.extend(_scope_mismatches(expected_plan, trace.applied_filters))
        matched_lanes, lane_mismatches = _match_lanes(expected_plan, trace.lanes)
        plan_mismatches.extend(lane_mismatches)
    lane_target_ranks = {
        lane_name: _lane_ranks(trace, matched_lanes.get(lane_name), lane_gold_ids)
        for lane_name, lane_gold_ids in gold_by_lane.items()
    }
    passed = (
        not stale_ids
        and not plan_mismatches
        and all(rank is not None for rank in target_ranks.values())
        and all(rank is not None for ranks in lane_target_ranks.values() for rank in ranks.values())
    )
    return CaseEvaluation(
        case_id=case_id,
        passed=passed,
        target_ranks=target_ranks,
        stale_chunk_ids=stale_ids,
        retrieved_chunks=retrieved_chunks,
        lane_target_ranks=lane_target_ranks,
        plan_mismatches=tuple(plan_mismatches),
        family=family,
        review_status=review_status,
        capability_gap=capability_gap,
        applied_plan=_describe_plan(trace),
        footprint=trace.footprint,
    )


def _chunk_lane_names(chunk: object) -> tuple[str, ...]:
    """Name the evidence lanes that retrieved a chunk, if any."""
    if isinstance(chunk, LaneEvidenceChunk):
        return tuple(context.name for context in chunk.lane_contexts)
    return ()


def _describe_plan(trace: RetrievalTrace) -> dict[str, object]:
    """Summarise the applied scope and lanes as JSON-ready values for review."""
    applied = trace.applied_filters

    def _iso(value: date | None) -> str | None:
        return value.isoformat() if value is not None else None

    return {
        "speakers": [speaker.name for speaker in applied.speakers],
        "bills": [bill.name for bill in applied.bills],
        "date_from": _iso(applied.date_from),
        "date_to": _iso(applied.date_to),
        "lanes": [
            {
                "name": lane.name,
                "talker_ids": list(lane.filters.talker_ids) if lane.filters else [],
                "date_from": _iso(lane.date_from),
                "date_to": _iso(lane.date_to),
            }
            for lane in trace.lanes
        ],
    }


def _all_gold_ids(case: Mapping[str, object]) -> list[str]:
    """Return every gold chunk ID of a case, flat and per lane."""
    gold_by_lane = cast(Mapping[str, list[str]], case.get("gold_evidence_by_lane") or {})
    return [
        *cast(list[str], case["gold_evidence_chunk_ids"]),
        *(chunk_id for ids in gold_by_lane.values() for chunk_id in ids),
    ]


def _speaker_ids(speakers: object) -> set[str]:
    """Return the talker IDs of expected speakers."""
    return {
        str(speaker["talker_id"]) for speaker in cast(list[Mapping[str, object]], speakers or [])
    }


def _speaker_names(speakers: object) -> str:
    """Name expected speakers for a mismatch message."""
    return ", ".join(
        str(speaker["name"]) for speaker in cast(list[Mapping[str, object]], speakers or [])
    )


def _scope_mismatches(
    expected_plan: Mapping[str, object],
    applied: AppliedMetadataFilters,
) -> list[str]:
    """Compare the expected exact-match scope and ordering with the applied filters.

    With evidence lanes, speakers and dates are compared per lane instead, because a
    shared constraint may be written once for the question or repeated in every lane.
    """
    expected = cast(Mapping[str, object], expected_plan.get("exact_match") or {})
    has_lanes = bool(expected_plan.get("evidence_lanes"))
    mismatches: list[str] = []

    expected_speakers = expected.get("speakers") or []
    applied_speaker_ids = {speaker.id for speaker in applied.speakers}
    if not has_lanes and _speaker_ids(expected_speakers) != applied_speaker_ids:
        mismatches.append(
            f"expected speakers {_speaker_names(expected_speakers) or 'none'}, applied "
            f"{', '.join(speaker.name for speaker in applied.speakers) or 'none'}",
        )

    expected_bills = cast(list[str], expected.get("bills") or [])
    applied_bills = [bill.name for bill in applied.bills]
    if {bill.casefold() for bill in expected_bills} != {bill.casefold() for bill in applied_bills}:
        mismatches.append(
            f"expected bills {', '.join(expected_bills) or 'none'}, applied "
            f"{', '.join(applied_bills) or 'none'}",
        )

    for bound in ("date_from", "date_to"):
        expected_value = expected.get(bound)
        applied_value = getattr(applied, bound)
        applied_text = applied_value.isoformat() if applied_value is not None else None
        if not has_lanes and expected_value != applied_text:
            mismatches.append(
                f"expected {bound} {expected_value or 'none'}, applied {applied_text or 'none'}",
            )

    for unsupported in ("house", "party"):
        if expected.get(unsupported):
            mismatches.append(
                f"expected {unsupported} {expected[unsupported]}, which retrieval cannot apply",
            )
    if expected_plan.get("ordering"):
        mismatches.append(
            f"expected ordering {expected_plan['ordering']}, which retrieval cannot apply",
        )
    return mismatches


def _match_lanes(
    expected_plan: Mapping[str, object],
    lanes: Sequence[EvidenceLane],
) -> tuple[dict[str, EvidenceLane], list[str]]:
    """Match expected lanes to created lanes by speakers and dates, never by name."""
    expected_lanes = cast(list[Mapping[str, object]], expected_plan.get("evidence_lanes") or [])
    shared = cast(Mapping[str, object], expected_plan.get("exact_match") or {})
    unmatched = list(lanes)
    matched: dict[str, EvidenceLane] = {}
    mismatches: list[str] = []
    for expected in expected_lanes:
        name = str(expected["name"])
        lane = next((lane for lane in unmatched if _lane_matches(expected, shared, lane)), None)
        if lane is None:
            mismatches.append(f"expected evidence lane {name} was not created")
            continue
        unmatched.remove(lane)
        matched[name] = lane
    mismatches.extend(f"unexpected evidence lane {lane.name} was created" for lane in unmatched)
    return matched, mismatches


def _lane_matches(
    expected: Mapping[str, object],
    shared: Mapping[str, object],
    lane: EvidenceLane,
) -> bool:
    """Report whether a lane searches the expected speakers and period once shared scope applies."""
    if lane.filters is None:
        return False
    expected_speakers = _speaker_ids(expected.get("speakers")) or _speaker_ids(
        shared.get("speakers"),
    )
    if expected_speakers != set(lane.filters.talker_ids):
        return False
    for bound in ("date_from", "date_to"):
        expected_value = expected.get(bound) or shared.get(bound)
        applied_value = getattr(lane.filters, bound)
        applied_text = applied_value.isoformat() if applied_value is not None else None
        if expected_value != applied_text:
            return False
    return True


def _lane_ranks(
    trace: RetrievalTrace,
    lane: EvidenceLane | None,
    gold_ids: Sequence[str],
) -> dict[str, int | None]:
    """Rank gold chunks among the results retrieved for one lane only."""
    if lane is None:
        return dict.fromkeys(gold_ids)
    lane_chunk_ids = [
        chunk.chunk_id
        for chunk in trace.chunks
        if isinstance(chunk, LaneEvidenceChunk)
        and any(context.name == lane.name for context in chunk.lane_contexts)
    ]
    ranks = {chunk_id: rank for rank, chunk_id in enumerate(lane_chunk_ids, start=1)}
    return {chunk_id: ranks.get(chunk_id) for chunk_id in gold_ids}
