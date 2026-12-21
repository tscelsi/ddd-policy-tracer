"""Verify energy and water arithmetic for token, timed and measured model calls."""

from __future__ import annotations

from pathlib import Path

import pytest

from ddd_policy_tracer.footprint import (
    EstimateRange,
    FootprintSummary,
    ModelCallUsage,
    ProfileImpactEstimator,
    load_impact_profiles,
)

_PROFILES = """
method_version = "test-1"

[sites.cloud]
pue = 1.25
wue_site_l_per_kwh = 0.4
wue_source_l_per_kwh = 2.0

[sites.desk]
pue = 1.0
wue_site_l_per_kwh = 0.0
wue_source_l_per_kwh = 1.5

[profiles."hosted:big"]
site = "cloud"
method = "token_profile"
wh_per_1k_input = [0.0, 0.1, 0.2]
wh_per_1k_output = [1.0, 2.0, 4.0]

[profiles."hosted:*"]
site = "cloud"
method = "token_profile"
proxy = true
wh_per_1k_output = [1.0, 1.0, 1.0]

[profiles."local:*"]
site = "desk"
method = "device_power"
device_watts = [36.0, 72.0, 144.0]
"""


@pytest.fixture
def estimator(tmp_path: Path) -> ProfileImpactEstimator:
    """Build an estimator from round test constants."""
    path = tmp_path / "profiles.toml"
    path.write_text(_PROFILES, encoding="utf-8")
    return ProfileImpactEstimator(load_impact_profiles(path))


def test_token_profile_adds_input_and_output_energy_then_site_overhead(
    estimator: ProfileImpactEstimator,
) -> None:
    """Charge input and output tokens separately, then apply PUE and both water sources."""
    report = estimator.estimate(
        [ModelCallUsage("answer_synthesis", "hosted", "big", input_tokens=2000, output_tokens=500)],
    )

    call = report.calls[0]
    # IT energy: 2 x 0.1 + 0.5 x 2.0 = 1.2 Wh central; with PUE 1.25 that is 1.5 Wh.
    assert call.energy_wh.central == pytest.approx(1.5)
    assert call.energy_wh.low == pytest.approx(0.625)
    assert call.energy_wh.high == pytest.approx(3.0)
    # On-site water follows IT energy, off-site water follows total energy.
    assert call.onsite_water_ml.central == pytest.approx(1.2 * 0.4)
    assert call.offsite_water_ml.central == pytest.approx(1.5 * 2.0)
    assert call.water_ml.central == pytest.approx(0.48 + 3.0)
    assert call.method == "token_profile"
    assert not call.proxy
    assert report.method_version == "test-1"


def test_unknown_model_falls_back_to_its_provider_profile_and_is_flagged(
    estimator: ProfileImpactEstimator,
) -> None:
    """Borrow the provider's figures for an unbenchmarked model and say so."""
    report = estimator.estimate(
        [ModelCallUsage("metadata_filter", "hosted", "new-model", output_tokens=1000)],
    )

    assert report.calls[0].profile == "hosted:*"
    assert report.calls[0].energy_wh.central == pytest.approx(1.25)
    assert report.proxy


def test_device_power_charges_elapsed_time(estimator: ProfileImpactEstimator) -> None:
    """Estimate local models from how long the machine worked at its rated draw."""
    report = estimator.estimate(
        [ModelCallUsage("query_embedding", "local", "embedder", duration_ms=50_000)],
    )

    # 50 s at 72 W is 1 Wh.
    assert report.energy_wh == EstimateRange(0.5, 1.0, 2.0)
    assert report.calls[0].onsite_water_ml.central == 0.0
    assert report.water_ml.central == pytest.approx(1.5)


def test_measured_energy_replaces_any_estimate(estimator: ProfileImpactEstimator) -> None:
    """Use a meter reading exactly, without an uncertainty band or proxy flag."""
    report = estimator.estimate(
        [
            ModelCallUsage(
                "answer_synthesis",
                "hosted",
                "new-model",
                output_tokens=1000,
                measured_energy_wh=0.8,
            ),
        ],
    )

    call = report.calls[0]
    assert call.method == "measured"
    assert call.energy_wh == EstimateRange.exact(1.0)
    assert not call.proxy


def test_missing_profile_is_an_error_not_a_silent_zero(estimator: ProfileImpactEstimator) -> None:
    """Refuse to report zero energy for a provider nobody profiled."""
    with pytest.raises(KeyError, match="other:model"):
        estimator.estimate([ModelCallUsage("answer_synthesis", "other", "model")])


def test_stages_and_rounds_are_totalled(estimator: ProfileImpactEstimator) -> None:
    """Group a run's calls by stage and summarize several runs for an evaluation round."""
    first = estimator.estimate(
        [
            ModelCallUsage("metadata_filter", "hosted", "big", output_tokens=200),
            ModelCallUsage("query_embedding", "local", "embedder", duration_ms=1000),
            ModelCallUsage("query_embedding", "local", "embedder", duration_ms=1000),
        ],
    )
    second = estimator.estimate(
        [ModelCallUsage("metadata_filter", "hosted", "big", output_tokens=600)],
    )

    stages = {stage.stage: stage for stage in first.by_stage()}
    assert list(stages) == ["metadata_filter", "query_embedding"]
    assert stages["query_embedding"].calls == 2
    assert stages["metadata_filter"].output_tokens == 200

    summary = FootprintSummary.of([first, second])
    assert summary.runs == 2
    assert summary.method_versions == ("test-1",)
    assert summary.total_energy_wh.central == pytest.approx(
        first.energy_wh.central + second.energy_wh.central,
    )
    assert summary.energy_wh_by_stage["metadata_filter"] == pytest.approx(0.5 + 1.5)


def test_shipped_profiles_cover_every_provider_the_application_uses() -> None:
    """Keep production providers estimable with the profiles shipped in the package."""
    report = ProfileImpactEstimator().estimate(
        [
            ModelCallUsage("metadata_filter", "openai", "gpt-6-luna", 1500, 120),
            ModelCallUsage("answer_synthesis", "openai", "some-future-model", 6000, 400),
            ModelCallUsage("answer_synthesis", "ollama", "llama3.1:8b", 6000, 400, 9000),
            ModelCallUsage("query_embedding", "local", "Qwen/Qwen3-Embedding-0.6B", 0, 0, 150),
        ],
    )

    assert report.energy_wh.central > 0
    assert report.water_ml.central > report.onsite_water_ml.central


@pytest.mark.parametrize(
    ("bounds", "message"),
    [((2.0, 1.0, 3.0), "low <= central"), ((-1.0, 0.0, 1.0), "negative")],
)
def test_estimate_ranges_stay_ordered_and_non_negative(
    bounds: tuple[float, float, float],
    message: str,
) -> None:
    """Reject ranges that cannot describe a physical quantity."""
    with pytest.raises(ValueError, match=message):
        EstimateRange(*bounds)
