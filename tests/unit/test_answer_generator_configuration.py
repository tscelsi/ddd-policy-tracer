"""Tests for selecting the application's answer-generation adapter."""

from __future__ import annotations

from datetime import date

import pytest

from ddd_policy_tracer.app import (
    create_answer_generator,
    create_date_strategy,
    create_metadata_filter_extractor,
    create_query_variant_drafter,
)
from ddd_policy_tracer.completion._evaluation.query_variants import (
    OllamaQueryVariantDrafter,
    OpenAIQueryVariantDrafter,
)
from ddd_policy_tracer.completion.filtering.composite_extractor import FirstAnswerStrategy
from ddd_policy_tracer.completion.filtering.followups import FollowUpExtractor
from ddd_policy_tracer.completion.filtering.metadata_filter_extractor import (
    OllamaMetadataFilterExtractor,
)
from ddd_policy_tracer.completion.filtering.rule_based_dates import RuleBasedDateStrategy
from ddd_policy_tracer.completion.synthesis.generators.ollama_generator import OllamaAnswerGenerator
from ddd_policy_tracer.completion.synthesis.generators.openai_generator import OpenAIAnswerGenerator
from ddd_policy_tracer.ingestion.hansard.models import Bill, Talker


def test_ollama_remains_the_default_answer_generator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep existing app deployments on Ollama unless another adapter is selected."""
    monkeypatch.delenv("RAG_ANSWER_GENERATOR", raising=False)

    generator = create_answer_generator()

    assert isinstance(generator, OllamaAnswerGenerator)


def test_openai_answer_generator_can_be_selected_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Build the OpenAI adapter with configured credentials and model selection."""
    monkeypatch.setenv("RAG_ANSWER_GENERATOR", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")

    generator = create_answer_generator()

    assert isinstance(generator, OpenAIAnswerGenerator)
    assert generator.config.model == "test-model"


def test_unknown_answer_generator_configuration_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject unsupported provider names instead of silently choosing a fallback."""
    monkeypatch.setenv("RAG_ANSWER_GENERATOR", "unknown")

    with pytest.raises(ValueError, match="RAG_ANSWER_GENERATOR"):
        create_answer_generator()


def test_query_drafter_uses_the_configured_ollama_answer_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep local query drafting on the application's configured provider and model."""
    monkeypatch.setenv("RAG_ANSWER_GENERATOR", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "review-model")
    monkeypatch.setenv("OLLAMA_HOST", "http://localhost:11434")

    drafter = create_query_variant_drafter()

    assert isinstance(drafter, OllamaQueryVariantDrafter)
    assert drafter.model == "review-model"


def test_query_drafter_uses_the_configured_openai_answer_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use the same OpenAI model selection as answer generation."""
    monkeypatch.setenv("RAG_ANSWER_GENERATOR", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "review-model")

    drafter = create_query_variant_drafter()

    assert isinstance(drafter, OpenAIQueryVariantDrafter)
    assert drafter.model == "review-model"


def _talker() -> Talker:
    return Talker(
        id="1",
        name="Haines, Helen",
        first_name="Helen",
        last_name="Haines",
        electorate=None,
        party=None,
    )


def test_metadata_filters_use_the_catalogs_for_speakers_and_bills(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With catalogs loaded, speakers and bills come from catalog matching, the rest the LLM."""
    monkeypatch.delenv("RAG_ANSWER_GENERATOR", raising=False)
    monkeypatch.delenv("RAG_METADATA_NAMES", raising=False)

    extractor = create_metadata_filter_extractor(
        [_talker()],
        [Bill(id="b1", name="Repeal Net Zero Bill 2025")],
    )

    assert isinstance(extractor, FollowUpExtractor)


def test_metadata_filters_can_run_without_any_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    """RAG_METADATA_FALLBACK=none builds the rule pipeline and never calls a model."""
    monkeypatch.delenv("RAG_ANSWER_GENERATOR", raising=False)
    monkeypatch.setenv("RAG_METADATA_FALLBACK", "none")
    monkeypatch.setenv("RAG_METADATA_DATES", "rules")

    extractor = create_metadata_filter_extractor(
        [_talker()],
        [Bill(id="b1", name="Repeal Net Zero Bill 2025")],
    )
    extraction = extractor.extract(
        "What did Helen Haines say about the Repeal Net Zero Bill 2025 in 2025?",
        reference_date=date(2026, 11, 26),
    )

    assert extraction.speaker_names == ("Helen Haines",)
    assert extraction.bill_names == ("Repeal Net Zero Bill 2025",)
    assert (extraction.date_from, extraction.date_to) == (date(2025, 1, 1), date(2025, 12, 31))

    monkeypatch.setenv("RAG_METADATA_FALLBACK", "sometimes")
    with pytest.raises(ValueError, match="RAG_METADATA_FALLBACK"):
        create_metadata_filter_extractor()


def test_metadata_filters_fall_back_to_the_llm_without_catalogs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With dates and roles on the LLM, no catalog or names on the LLM keeps the LLM alone."""
    monkeypatch.delenv("RAG_ANSWER_GENERATOR", raising=False)
    monkeypatch.delenv("RAG_METADATA_NAMES", raising=False)
    monkeypatch.setenv("RAG_METADATA_DATES", "llm")
    monkeypatch.setenv("RAG_METADATA_ROLES", "llm")
    assert isinstance(create_metadata_filter_extractor(), OllamaMetadataFilterExtractor)

    monkeypatch.setenv("RAG_METADATA_NAMES", "llm")
    extractor = create_metadata_filter_extractor([_talker()], [])
    assert isinstance(extractor, OllamaMetadataFilterExtractor)


def test_dates_default_to_rules_with_the_small_model_behind_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rules answer dates first and hand the questions they defer on to the small model."""
    monkeypatch.delenv("RAG_METADATA_DATES", raising=False)
    monkeypatch.setenv("OLLAMA_DATES_MODEL", "qwen2.5:1.5b")

    strategy = create_date_strategy()

    assert isinstance(strategy, FirstAnswerStrategy)
    assert strategy.name == "rule_based_dates > ollama_dates"


def test_dates_can_use_rules_alone_or_the_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    """RAG_METADATA_DATES selects rules alone, the LLM, and rejects anything else."""
    monkeypatch.setenv("RAG_METADATA_DATES", "rules")
    assert isinstance(create_date_strategy(), RuleBasedDateStrategy)

    monkeypatch.setenv("RAG_METADATA_DATES", "llm")
    assert create_date_strategy() is None

    monkeypatch.setenv("RAG_METADATA_DATES", "gpt")
    with pytest.raises(ValueError, match="RAG_METADATA_DATES"):
        create_date_strategy()
