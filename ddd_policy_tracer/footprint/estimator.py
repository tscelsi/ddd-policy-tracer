"""Turn recorded model-call usage into energy and water estimates from versioned profiles."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, cast

from .models import CallImpact, EstimateRange, FootprintReport, ImpactMethod, ModelCallUsage

DEFAULT_PROFILES_PATH = Path(__file__).with_name("impact_profiles.toml")


class AbstractImpactEstimator(Protocol):
    """Port for converting model calls into a footprint report."""

    @property
    def method_version(self) -> str:
        """Name the constants used, so reports from different methods are not mixed."""
        ...

    def estimate(self, usages: Sequence[ModelCallUsage]) -> FootprintReport:
        """Return the energy and water of each call and their totals."""
        ...


@dataclass(frozen=True)
class SiteProfile:
    """Describe the overhead and water carried by each kWh where a model runs."""

    name: str
    pue: float
    wue_site_l_per_kwh: float
    wue_source_l_per_kwh: float

    def __post_init__(self) -> None:
        """Reject physically impossible site constants."""
        if self.pue < 1:
            raise ValueError(f"site {self.name}: pue must be at least 1")
        if self.wue_site_l_per_kwh < 0 or self.wue_source_l_per_kwh < 0:
            raise ValueError(f"site {self.name}: water intensities must not be negative")


@dataclass(frozen=True)
class ModelProfile:
    """Describe how energy is estimated for one model or provider."""

    key: str
    site: SiteProfile
    method: ImpactMethod
    proxy: bool = False
    wh_per_1k_input: EstimateRange = field(default_factory=EstimateRange.zero)
    wh_per_1k_output: EstimateRange = field(default_factory=EstimateRange.zero)
    device_watts: EstimateRange = field(default_factory=EstimateRange.zero)


@dataclass(frozen=True)
class ImpactProfiles:
    """Hold every site and model profile under one method version."""

    method_version: str
    models: Mapping[str, ModelProfile]

    def for_usage(self, usage: ModelCallUsage) -> ModelProfile:
        """Find a model's own profile, else its provider's, or fail loudly."""
        profile = self.models.get(usage.profile_key) or self.models.get(f"{usage.provider}:*")
        if profile is None:
            raise KeyError(f"No impact profile for {usage.profile_key} or {usage.provider}:*")
        return profile


class ProfileImpactEstimator(AbstractImpactEstimator):
    """Estimate each call from tokens, timed device power, or a measured figure."""

    def __init__(self, profiles: ImpactProfiles | None = None) -> None:
        """Use the given profiles or the ones shipped with the application."""
        self._profiles = profiles or load_impact_profiles()

    @property
    def method_version(self) -> str:
        """Name the constants this estimator applies."""
        return self._profiles.method_version

    def estimate(self, usages: Sequence[ModelCallUsage]) -> FootprintReport:
        """Estimate every call and keep them in the order they ran."""
        return FootprintReport(
            calls=tuple(self._estimate_call(usage) for usage in usages),
            method_version=self.method_version,
        )

    def _estimate_call(self, usage: ModelCallUsage) -> CallImpact:
        """Estimate one call's IT energy, then add site overhead and water."""
        profile = self._profiles.for_usage(usage)
        site = profile.site
        method: ImpactMethod
        if usage.measured_energy_wh is not None:
            method = "measured"
            it_energy = EstimateRange.exact(usage.measured_energy_wh)
        elif profile.method == "token_profile":
            method = "token_profile"
            it_energy = profile.wh_per_1k_input.scaled(
                usage.input_tokens / 1000,
            ) + profile.wh_per_1k_output.scaled(usage.output_tokens / 1000)
        else:
            method = "device_power"
            it_energy = profile.device_watts.scaled(usage.duration_ms / 3_600_000)
        energy = it_energy.scaled(site.pue)
        return CallImpact(
            usage=usage,
            energy_wh=energy,
            onsite_water_ml=it_energy.scaled(site.wue_site_l_per_kwh),
            offsite_water_ml=energy.scaled(site.wue_source_l_per_kwh),
            method=method,
            profile=profile.key,
            proxy=profile.proxy and method != "measured",
        )


def load_impact_profiles(path: Path = DEFAULT_PROFILES_PATH) -> ImpactProfiles:
    """Read and validate a profiles file."""
    with path.open("rb") as profiles_file:
        raw = tomllib.load(profiles_file)
    method_version = raw.get("method_version")
    if not isinstance(method_version, str) or not method_version.strip():
        raise ValueError("impact profiles need a method_version")
    sites = {
        name: SiteProfile(
            name=name,
            pue=float(values["pue"]),
            wue_site_l_per_kwh=float(values["wue_site_l_per_kwh"]),
            wue_source_l_per_kwh=float(values["wue_source_l_per_kwh"]),
        )
        for name, values in cast(dict[str, dict[str, float]], raw.get("sites", {})).items()
    }
    models: dict[str, ModelProfile] = {}
    for key, values in cast(dict[str, dict[str, object]], raw.get("profiles", {})).items():
        site_name = str(values["site"])
        if site_name not in sites:
            raise ValueError(f"profile {key} names unknown site {site_name}")
        method = values.get("method")
        if method not in ("token_profile", "device_power"):
            raise ValueError(f"profile {key}: method must be token_profile or device_power")
        models[key] = ModelProfile(
            key=key,
            site=sites[site_name],
            method=method,
            proxy=bool(values.get("proxy", False)),
            wh_per_1k_input=_range(values, "wh_per_1k_input"),
            wh_per_1k_output=_range(values, "wh_per_1k_output"),
            device_watts=_range(values, "device_watts"),
        )
        if method == "device_power" and models[key].device_watts.high == 0:
            raise ValueError(f"profile {key}: device_power needs device_watts")
        if method == "token_profile" and models[key].wh_per_1k_output.high == 0:
            raise ValueError(f"profile {key}: token_profile needs wh_per_1k_output")
    return ImpactProfiles(method_version=method_version, models=models)


def _range(values: Mapping[str, object], field: str) -> EstimateRange:
    """Read a [low, central, high] triple, or zero when the field is absent."""
    raw = values.get(field)
    if raw is None:
        return EstimateRange.zero()
    bounds = cast(list[float], raw)
    if len(bounds) != 3:
        raise ValueError(f"{field} must be [low, central, high]")
    return EstimateRange(float(bounds[0]), float(bounds[1]), float(bounds[2]))
