"""Tests for reviewed evidence cases and retrieval evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import pytest

from ddd_policy_tracer.completion._evaluation.main import (
    evaluate_cases,
    transition_review_status,
    validate_case,
)
from ddd_policy_tracer.completion.filtering.metadata_filters import (
    EvidenceLaneExtraction,
    MetadataFilter,
    MetadataFilterContext,
    MetadataFilterExtraction,
)
from ddd_policy_tracer.completion.filtering.resolvers.base_resolver import ResolutionResult
from ddd_policy_tracer.completion.filtering.resolvers.resolver_manager import ResolverManager
from ddd_policy_tracer.completion.page_context import PageContextPrompt
from ddd_policy_tracer.completion.service_layer import (
    RagCompletionService,
    UnsupportedFilterError,
)
from ddd_policy_tracer.completion.synthesis.answer_synthesizer import AnswerSynthesizer
from ddd_policy_tracer.completion.synthesis.models import AnswerDraft, EvidenceChunk


class FakeEmbedder:
    """Provide deterministic query vectors for retrieval evaluation."""

    def embed_one(
        self,
        text: str,
        prompt_name: str = "document",
        return_tensor: bool = False,
    ) -> list[float]:
        """Return a stable vector for the requested query."""
        return [1.0]


class FakeChunk:
    """Represent one result returned by the fake retriever."""

    def __init__(self, chunk_id: str) -> None:
        """Keep the chunk identity used to report target ranks."""
        self.chunk_id = chunk_id
        self.source_id = "hansard"
        self.chunk_text = "evidence"
        self.source_document_id = "speech"
        self.metadata = None
        self.published_at: str | None = None


class FakeRetriever:
    """Return a controlled ranking for each query."""

    def __init__(
        self,
        ranked_ids: Sequence[str],
        corpus_ids: set[str] | None = None,
        ranked_ids_by_talker: dict[str, Sequence[str]] | None = None,
    ) -> None:
        """Store the ranked chunk identities, optionally per speaker filter."""
        self.ranked_ids = ranked_ids
        self.ranked_ids_by_talker = ranked_ids_by_talker or {}
        all_ids = set(ranked_ids).union(*self.ranked_ids_by_talker.values())
        self.corpus_ids = all_ids if corpus_ids is None else corpus_ids

    def resolve_source_document_references(
        self,
        references: Sequence[str],
    ) -> dict[str, tuple[str, ...]]:
        """Resolve only document references present in the fake corpus."""
        return {reference: (reference,) for reference in references if reference in self.corpus_ids}

    def source_document_texts(self, source_document_ids: Sequence[str]) -> dict[str, str]:
        """Return placeholder text for any requested fake seed documents."""
        return {
            source_document_id: "evidence"
            for source_document_id in source_document_ids
            if source_document_id in self.corpus_ids
        }

    def search_hybrid(
        self,
        *,
        query: str,
        query_embedding: Sequence[float],
        limit: int = 10,
        candidate_limit: int | None = None,
        filters: MetadataFilter | None = None,
        exclude_source_document_ids: Sequence[str] = (),
        exclude_speech_ids: Sequence[str] = (),
        exclude_talker_ids: Sequence[str] = (),
    ) -> list[FakeChunk]:
        """Return the configured top-k chunk results for the filtered speaker, if any."""
        ranked_ids = self.ranked_ids
        if filters is not None and len(filters.talker_ids) == 1:
            ranked_ids = self.ranked_ids_by_talker.get(filters.talker_ids[0], ranked_ids)
        return [FakeChunk(chunk_id) for chunk_id in ranked_ids[:limit]]

    def existing_chunk_ids(self, chunk_ids: Sequence[str]) -> set[str]:
        """Return the requested IDs that remain in the fake corpus."""
        return set(chunk_ids) & self.corpus_ids


class FakeMetadataFilterExtractor:
    """Return no filters while tracking metadata extraction calls."""

    def __init__(
        self,
        fail_on_question: str | None = None,
        extractions: dict[str, MetadataFilterExtraction] | None = None,
    ) -> None:
        """Start the extraction count at zero."""
        self.call_count = 0
        self.fail_on_question = fail_on_question
        self.extractions = extractions or {}
        self.reference_dates: list[date] = []

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> MetadataFilterExtraction:
        """Return an empty filter result for deterministic evaluation tests."""
        self.call_count += 1
        self.reference_dates.append(reference_date)
        if question == self.fail_on_question:
            raise UnsupportedFilterError("Unsupported date constraint")
        return self.extractions.get(question, MetadataFilterExtraction())


class FakeResolver:
    """Resolve only the names it was given, to fixed identities."""

    def __init__(self, identities: dict[str, str] | None = None) -> None:
        """Map each known name to the identity it resolves to."""
        self.identities = identities or {}

    async def resolve(self, to_resolve: Sequence[str]) -> ResolutionResult:
        """Return identities and canonical names for the known names requested."""
        known = [name for name in to_resolve if name in self.identities]
        return ResolutionResult(
            ids=tuple(self.identities[name] for name in known),
            canonical_names=tuple(known),
        )


class FakeAnswerGenerator:
    """Provide an unused answer generator required by the completion service."""

    def generate(self, question: str, evidence: Sequence[EvidenceChunk]) -> AnswerDraft:
        """Return an empty draft; evaluation only exercises retrieval."""
        return AnswerDraft()


def build_completion_service(
    retriever: FakeRetriever,
    metadata_filter_extractor: FakeMetadataFilterExtractor | None = None,
    talkers: dict[str, str] | None = None,
    bills: dict[str, str] | None = None,
) -> tuple[RagCompletionService, FakeMetadataFilterExtractor]:
    """Wire fake retrieval and metadata ports through the production completion service."""
    extractor = metadata_filter_extractor or FakeMetadataFilterExtractor()
    return (
        RagCompletionService(
            retriever=retriever,
            embedding_service=FakeEmbedder(),
            synthesizer=AnswerSynthesizer(FakeAnswerGenerator()),
            metadata_filter_extractor=extractor,
            resolver_manager=ResolverManager(
                {
                    "MongoTalkerNameResolver": FakeResolver(talkers),
                    "MongoBillNameResolver": FakeResolver(bills),
                },
            ),
        ),
        extractor,
    )


def answerable_case(**overrides: object) -> dict[str, object]:
    """Build a reviewed answerable retrieval case."""
    case: dict[str, object] = {
        "case_id": "case-one",
        "question": "What does the speaker say?",
        "answerable": True,
        "gold_evidence_chunk_ids": ["chunk-a", "chunk-b"],
        "review_status": "approved",
        "review_provenance": {"reviewer": "analyst", "status": "approved"},
    }
    return case | overrides


def test_case_schema_rejects_answerable_case_without_required_evidence() -> None:
    """Require one or more conjunctive evidence targets for answerable cases."""
    with pytest.raises(ValueError, match="gold_evidence_chunk_ids"):
        validate_case(answerable_case(gold_evidence_chunk_ids=[]))


def test_case_schema_requires_review_provenance_for_approval() -> None:
    """Prevent status edits from bypassing the human review record."""
    with pytest.raises(ValueError, match="review_provenance"):
        validate_case(answerable_case(review_provenance=None))


def test_case_schema_requires_confirmed_absence_reason_for_unanswerable_cases() -> None:
    """Keep unanswerable cases tied to a human-documented corpus absence."""
    with pytest.raises(ValueError, match="abstention_reason"):
        validate_case(
            {
                "case_id": "not-in-corpus",
                "question": "What happened?",
                "answerable": False,
                "gold_evidence_chunk_ids": [],
                "review_status": "approved",
                "review_provenance": {"reviewer": "analyst", "status": "approved"},
            },
        )


def test_review_transition_records_human_decision_without_auto_approval() -> None:
    """Keep generated questions as drafts until a reviewer explicitly approves them."""
    draft = answerable_case(review_status="draft")

    reviewed = transition_review_status(
        draft,
        status="approved",
        reviewer="analyst",
        note="All required passages directly support this query.",
    )

    assert reviewed["review_status"] == "approved"
    provenance = reviewed["review_provenance"]
    assert isinstance(provenance, dict)
    assert provenance["reviewer"] == "analyst"
    assert provenance["status"] == "approved"
    assert provenance["note"] == "All required passages directly support this query."
    assert provenance["reviewed_at"]


def test_rejected_case_requires_reason() -> None:
    """Record why a candidate query was rejected."""
    with pytest.raises(ValueError, match="rejection"):
        transition_review_status(
            answerable_case(review_status="draft"),
            status="rejected",
            reviewer="analyst",
        )


async def test_evaluation_requires_approved_answerable_cases() -> None:
    """Never report an empty evaluation as a successful run."""
    retriever = FakeRetriever([])
    completion_service, _ = build_completion_service(retriever)
    with pytest.raises(ValueError, match="approved answerable"):
        await evaluate_cases(
            [answerable_case(review_status="draft")],
            completion_service=completion_service,
            chunk_index=retriever,
        )


async def test_evaluation_uses_completion_retrieval_and_reports_ranks() -> None:
    """Evaluate the same metadata-filtered ranked chunks used by RAG completion."""
    retriever = FakeRetriever(["extra", "chunk-b", "chunk-a"])
    completion_service, extractor = build_completion_service(retriever)
    result = await evaluate_cases(
        [answerable_case()],
        completion_service=completion_service,
        chunk_index=retriever,
    )

    assert extractor.call_count == 1
    assert result.answerable_passed == 1
    assert result.answerable_total == 1
    assert result.cases[0].target_ranks == {"chunk-a": 3, "chunk-b": 2}
    assert [
        (
            chunk.rank,
            chunk.chunk_id,
            chunk.chunk_text,
            chunk.source_document_id,
            chunk.metadata,
        )
        for chunk in result.cases[0].retrieved_chunks
    ] == [
        (1, "extra", "evidence", "speech", None),
        (2, "chunk-b", "evidence", "speech", None),
        (3, "chunk-a", "evidence", "speech", None),
    ]


async def test_evaluation_records_retrieval_errors_and_continues_to_next_case() -> None:
    """Mark a query failed when retrieval raises and continue evaluating later queries."""
    retriever = FakeRetriever(["chunk-a", "chunk-b"])
    extractor = FakeMetadataFilterExtractor(fail_on_question="Unsupported filter request")
    completion_service, _ = build_completion_service(retriever, extractor)
    cases = [
        answerable_case(
            case_id="unsupported-case",
            question="Unsupported filter request",
            gold_evidence_chunk_ids=["chunk-a"],
        ),
        answerable_case(
            case_id="following-case",
            question="What does the speaker say?",
            gold_evidence_chunk_ids=["chunk-b"],
        ),
    ]

    report = await evaluate_cases(
        cases,
        completion_service=completion_service,
        chunk_index=retriever,
    )

    assert report.answerable_total == 2
    assert report.answerable_failed == 1
    assert report.cases[0].error == "UnsupportedFilterError: Unsupported date constraint"
    assert report.cases[0].target_ranks == {"chunk-a": None}
    assert report.cases[1].passed
    assert report.cases[1].target_ranks == {"chunk-b": 2}


async def test_evaluation_fails_for_stale_gold_ids_without_remapping() -> None:
    """Report annotated IDs absent from the corpus as stale and fail the case."""
    retriever = FakeRetriever(["replacement"], corpus_ids={"chunk-a"})
    completion_service, _ = build_completion_service(retriever)
    result = await evaluate_cases(
        [answerable_case()],
        completion_service=completion_service,
        chunk_index=retriever,
    )

    assert result.answerable_failed == 1
    assert result.cases[0].stale_chunk_ids == ("chunk-b",)
    assert result.cases[0].target_ranks == {"chunk-a": None, "chunk-b": None}


async def test_approved_unanswerable_cases_are_reported_separately() -> None:
    """Report human-confirmed corpus-absence cases without applying a threshold."""
    case: dict[str, object] = {
        "case_id": "not-in-corpus",
        "question": "What happened?",
        "answerable": False,
        "gold_evidence_chunk_ids": [],
        "abstention_reason": "The indexed corpus does not include that date.",
        "absence_confirmed_by": "analyst",
        "review_status": "approved",
        "review_provenance": {"reviewer": "analyst", "status": "approved"},
    }

    retriever = FakeRetriever(["chunk-a", "chunk-b"])
    completion_service, _ = build_completion_service(retriever)
    result = await evaluate_cases(
        [answerable_case(), case],
        completion_service=completion_service,
        chunk_index=retriever,
    )

    assert result.unanswerable_case_ids == ("not-in-corpus",)


LANE_QUESTION = "How do Haines and Wilson differ on the bill?"
LANE_TALKERS = {"Helen Haines": "t-haines", "Rick Wilson": "t-wilson"}


def lane_extraction() -> MetadataFilterExtraction:
    """Interpret the comparison question as one lane per member."""
    return MetadataFilterExtraction(
        evidence_lanes=(
            EvidenceLaneExtraction(name="Helen Haines (opposes)", speaker_names=("Helen Haines",)),
            EvidenceLaneExtraction(name="Rick Wilson", speaker_names=("Rick Wilson",)),
        ),
    )


def lane_case(**overrides: object) -> dict[str, object]:
    """Build a reviewed comparison case whose gold evidence is grouped by lane."""
    return (
        answerable_case(
            case_id="lane-case",
            question=LANE_QUESTION,
            gold_evidence_chunk_ids=["haines-1", "wilson-1"],
            gold_evidence_by_lane={"Haines": ["haines-1"], "Wilson": ["wilson-1"]},
            expected_plan={
                "exact_match": {"speakers": [], "bills": []},
                "evidence_lanes": [
                    {
                        "name": "Haines",
                        "speakers": [{"name": "Helen Haines", "talker_id": "t-haines"}],
                    },
                    {
                        "name": "Wilson",
                        "speakers": [{"name": "Rick Wilson", "talker_id": "t-wilson"}],
                    },
                ],
                "ordering": None,
            },
        )
        | overrides
    )


def lane_service(
    ranked_ids_by_talker: dict[str, Sequence[str]],
    extraction: MetadataFilterExtraction | None = None,
) -> tuple[RagCompletionService, FakeRetriever]:
    """Wire a service whose fake search answers each lane from its own member's speeches."""
    retriever = FakeRetriever([], ranked_ids_by_talker=ranked_ids_by_talker)
    extractor = FakeMetadataFilterExtractor(
        extractions={LANE_QUESTION: extraction or lane_extraction()},
    )
    service, _ = build_completion_service(retriever, extractor, talkers=LANE_TALKERS)
    return service, retriever


async def test_evaluation_interprets_relative_dates_from_the_case_reference_date() -> None:
    """Keep relative dates stable by pinning the date the question is asked on."""
    retriever = FakeRetriever(["chunk-a", "chunk-b"])
    completion_service, extractor = build_completion_service(retriever)

    await evaluate_cases(
        [answerable_case(reference_date="2026-11-27")],
        completion_service=completion_service,
        chunk_index=retriever,
    )

    assert extractor.reference_dates == [date(2026, 11, 27)]


async def test_lane_gold_must_be_retrieved_within_its_own_lane() -> None:
    """Score each lane's gold against that lane's results, matching lanes by speaker."""
    service, retriever = lane_service(
        {"t-haines": ["haines-2", "haines-1"], "t-wilson": ["wilson-1"]},
    )

    report = await evaluate_cases([lane_case()], completion_service=service, chunk_index=retriever)

    result = report.cases[0]
    assert result.passed
    assert result.lane_target_ranks == {"Haines": {"haines-1": 2}, "Wilson": {"wilson-1": 1}}
    assert result.plan_mismatches == ()


async def test_gold_retrieved_only_in_another_lane_fails() -> None:
    """Fail a case whose gold passage came back under the wrong member's lane."""
    service, retriever = lane_service(
        {"t-haines": ["haines-1", "wilson-1"], "t-wilson": ["wilson-2"]},
    )

    report = await evaluate_cases([lane_case()], completion_service=service, chunk_index=retriever)

    result = report.cases[0]
    assert not result.passed
    assert result.target_ranks == {"haines-1": 1, "wilson-1": 2}
    assert result.lane_target_ranks["Wilson"] == {"wilson-1": None}


async def test_missing_expected_lane_is_a_plan_mismatch() -> None:
    """Fail a case when the question is not split into the lanes it requires."""
    service, retriever = lane_service(
        {"t-haines": ["haines-1"], "t-wilson": ["wilson-1"]},
        extraction=MetadataFilterExtraction(
            evidence_lanes=(
                EvidenceLaneExtraction(name="Haines", speaker_names=("Helen Haines",)),
            ),
        ),
    )

    report = await evaluate_cases([lane_case()], completion_service=service, chunk_index=retriever)

    result = report.cases[0]
    assert not result.passed
    assert result.plan_mismatches == ("expected evidence lane Wilson was not created",)
    assert result.lane_target_ranks["Wilson"] == {"wilson-1": None}


async def test_plan_fields_the_system_cannot_apply_are_reported() -> None:
    """Report expected scope, bill, and ordering the interpreted plan did not apply."""
    retriever = FakeRetriever(["chunk-a", "chunk-b"])
    completion_service, _ = build_completion_service(retriever)
    case = answerable_case(
        expected_plan={
            "exact_match": {
                "speakers": [{"name": "Helen Haines", "talker_id": "t-haines"}],
                "bills": ["Repeal Net Zero Bill 2025"],
                "date_from": "2026-08-28",
                "date_to": "2026-11-26",
                "house": "hor",
            },
            "evidence_lanes": [],
            "ordering": "latest",
        },
    )

    report = await evaluate_cases(
        [case],
        completion_service=completion_service,
        chunk_index=retriever,
    )

    assert not report.cases[0].passed
    assert report.cases[0].plan_mismatches == (
        "expected speakers Helen Haines, applied none",
        "expected bills Repeal Net Zero Bill 2025, applied none",
        "expected date_from 2026-08-28, applied none",
        "expected date_to 2026-11-26, applied none",
        "expected house hor, which retrieval cannot apply",
        "expected ordering latest, which retrieval cannot apply",
    )


async def test_matching_plan_scope_passes() -> None:
    """Accept a plan whose speaker, bill, and dates match the expected scope."""
    question = "What has Helen Haines said lately about the bill?"
    retriever = FakeRetriever(["chunk-a", "chunk-b"])
    extractor = FakeMetadataFilterExtractor(
        extractions={
            question: MetadataFilterExtraction(
                speaker_names=("Helen Haines",),
                bill_names=("Repeal Net Zero Bill 2025",),
                date_from=date(2026, 8, 28),
                date_to=date(2026, 11, 26),
            ),
        },
    )
    completion_service, _ = build_completion_service(
        retriever,
        extractor,
        talkers={"Helen Haines": "t-haines"},
        bills={"Repeal Net Zero Bill 2025": "b-rnz"},
    )
    case = answerable_case(
        question=question,
        expected_plan={
            "exact_match": {
                "speakers": [{"name": "Helen Haines", "talker_id": "t-haines"}],
                "bills": ["repeal net zero bill 2025"],
                "date_from": "2026-08-28",
                "date_to": "2026-11-26",
            },
            "evidence_lanes": [],
            "ordering": None,
        },
    )

    report = await evaluate_cases(
        [case],
        completion_service=completion_service,
        chunk_index=retriever,
    )

    assert report.cases[0].plan_mismatches == ()
    assert report.cases[0].passed


async def test_capability_gap_cases_are_reported_apart_from_core_cases() -> None:
    """Keep known gaps out of the core pass rate and the failing exit status."""
    retriever = FakeRetriever(["chunk-a", "chunk-b"])
    completion_service, _ = build_completion_service(retriever)
    cases = [
        answerable_case(case_id="core"),
        answerable_case(
            case_id="gap",
            capability_gap=True,
            gold_evidence_chunk_ids=["missing"],
        ),
    ]
    retriever.corpus_ids.add("missing")

    report = await evaluate_cases(
        cases,
        completion_service=completion_service,
        chunk_index=retriever,
    )

    assert (report.core_passed, report.core_total) == (1, 1)
    assert (report.gap_passed, report.gap_total) == (0, 1)
    assert report.core_failed == 0


async def test_draft_cases_are_evaluated_only_when_requested() -> None:
    """Let reviewers see how drafts score without letting drafts into the default run."""
    retriever = FakeRetriever(["chunk-a", "chunk-b"])
    completion_service, _ = build_completion_service(retriever)
    cases = [answerable_case(), answerable_case(case_id="draft", review_status="draft")]

    default = await evaluate_cases(
        cases,
        completion_service=completion_service,
        chunk_index=retriever,
    )
    with_drafts = await evaluate_cases(
        cases,
        completion_service=completion_service,
        chunk_index=retriever,
        include_drafts=True,
    )

    assert [case.case_id for case in default.cases] == ["case-one"]
    assert [(case.case_id, case.review_status) for case in with_drafts.cases] == [
        ("case-one", "approved"),
        ("draft", "draft"),
    ]


async def test_lane_scope_is_compared_after_shared_constraints_apply() -> None:
    """Accept a shared speaker written once for all lanes or repeated inside each lane."""
    question = "How did Kevin Hogan's approach change between 2024 and 2026?"
    retriever = FakeRetriever([], ranked_ids_by_talker={"t-hogan": ["hogan-1"]})
    extractor = FakeMetadataFilterExtractor(
        extractions={
            question: MetadataFilterExtraction(
                evidence_lanes=(
                    EvidenceLaneExtraction(
                        name="Hogan in 2024",
                        speaker_names=("Kevin Hogan",),
                        date_from=date(2024, 1, 1),
                        date_to=date(2024, 12, 31),
                    ),
                    EvidenceLaneExtraction(
                        name="Hogan in 2026",
                        speaker_names=("Kevin Hogan",),
                        date_from=date(2026, 1, 1),
                        date_to=date(2026, 12, 31),
                    ),
                ),
            ),
        },
    )
    service, _ = build_completion_service(
        retriever,
        extractor,
        talkers={"Kevin Hogan": "t-hogan"},
    )
    hogan = {"name": "Kevin Hogan", "talker_id": "t-hogan"}
    case = answerable_case(
        question=question,
        gold_evidence_chunk_ids=["hogan-1"],
        expected_plan={
            "exact_match": {"speakers": [hogan], "bills": []},
            "evidence_lanes": [
                {
                    "name": "2024",
                    "speakers": [],
                    "date_from": "2024-01-01",
                    "date_to": "2024-12-31",
                },
                {
                    "name": "2026",
                    "speakers": [],
                    "date_from": "2026-01-01",
                    "date_to": "2026-12-31",
                },
            ],
            "ordering": None,
        },
    )

    report = await evaluate_cases([case], completion_service=service, chunk_index=retriever)

    assert report.cases[0].plan_mismatches == ()
    assert report.cases[0].passed
