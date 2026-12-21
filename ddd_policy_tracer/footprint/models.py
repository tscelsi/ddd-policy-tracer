"""Value objects describing model calls and their estimated energy and water footprint."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from statistics import median
from typing import Literal

ImpactMethod = Literal["token_profile", "device_power", "measured"]


@dataclass(frozen=True)
class ModelCallUsage:
    """Record what one model call consumed, as reported by its provider or our timer."""

    stage: str
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    duration_ms: float = 0.0
    measured_energy_wh: float | None = None

    def __post_init__(self) -> None:
        """Reject usage that no estimate could be built from."""
        if not self.stage.strip():
            raise ValueError("stage must not be empty")
        if not self.provider.strip():
            raise ValueError("provider must not be empty")
        if not self.model.strip():
            raise ValueError("model must not be empty")
        if self.input_tokens < 0 or self.output_tokens < 0:
            raise ValueError("token counts must not be negative")
        if self.duration_ms < 0:
            raise ValueError("duration_ms must not be negative")
        if self.measured_energy_wh is not None and self.measured_energy_wh < 0:
            raise ValueError("measured_energy_wh must not be negative")

    @property
    def profile_key(self) -> str:
        """Name the impact profile looked up for this call."""
        return f"{self.provider}:{self.model}"


@dataclass(frozen=True)
class EstimateRange:
    """Hold a central estimate with the low and high bounds published figures allow."""

    low: float
    central: float
    high: float

    def __post_init__(self) -> None:
        """Keep the bounds ordered and non-negative."""
        if self.low < 0:
            raise ValueError("estimates must not be negative")
        if not self.low <= self.central <= self.high:
            raise ValueError("estimate bounds must satisfy low <= central <= high")

    @classmethod
    def zero(cls) -> EstimateRange:
        """Return an empty estimate, the identity for addition."""
        return cls(0.0, 0.0, 0.0)

    @classmethod
    def exact(cls, value: float) -> EstimateRange:
        """Return a measured value with no uncertainty band."""
        return cls(value, value, value)

    def __add__(self, other: EstimateRange) -> EstimateRange:
        """Sum two estimates bound by bound."""
        return EstimateRange(
            self.low + other.low,
            self.central + other.central,
            self.high + other.high,
        )

    def scaled(self, factor: float) -> EstimateRange:
        """Multiply every bound by a non-negative factor."""
        if factor < 0:
            raise ValueError("factor must not be negative")
        return EstimateRange(self.low * factor, self.central * factor, self.high * factor)

    def to_dict(self) -> dict[str, float]:
        """Serialize the bounds for logs and reports."""
        return {
            "low": round(self.low, 6),
            "central": round(self.central, 6),
            "high": round(self.high, 6),
        }

    @staticmethod
    def total(values: Iterable[EstimateRange]) -> EstimateRange:
        """Sum many estimates."""
        result = EstimateRange.zero()
        for value in values:
            result = result + value
        return result


@dataclass(frozen=True)
class CallImpact:
    """Pair one model call with its estimated energy and water."""

    usage: ModelCallUsage
    energy_wh: EstimateRange
    onsite_water_ml: EstimateRange
    offsite_water_ml: EstimateRange
    method: ImpactMethod
    profile: str
    proxy: bool = False

    @property
    def water_ml(self) -> EstimateRange:
        """Return cooling water at the site plus water consumed generating its electricity."""
        return self.onsite_water_ml + self.offsite_water_ml


@dataclass(frozen=True)
class StageImpact:
    """Sum the calls made by one completion stage."""

    stage: str
    calls: int
    input_tokens: int
    output_tokens: int
    energy_wh: EstimateRange
    water_ml: EstimateRange
    onsite_water_ml: EstimateRange
    methods: tuple[ImpactMethod, ...]
    proxy: bool


@dataclass(frozen=True)
class FootprintReport:
    """Total the energy and water of every model call behind one run."""

    calls: tuple[CallImpact, ...]
    method_version: str

    @classmethod
    def empty(cls, method_version: str) -> FootprintReport:
        """Return a report for a run that made no model calls."""
        return cls(calls=(), method_version=method_version)

    @property
    def energy_wh(self) -> EstimateRange:
        """Return total energy in watt-hours."""
        return EstimateRange.total(call.energy_wh for call in self.calls)

    @property
    def water_ml(self) -> EstimateRange:
        """Return total water in millilitres, on-site and off-site."""
        return EstimateRange.total(call.water_ml for call in self.calls)

    @property
    def onsite_water_ml(self) -> EstimateRange:
        """Return data-centre cooling water only, comparable with on-site-only reports."""
        return EstimateRange.total(call.onsite_water_ml for call in self.calls)

    @property
    def proxy(self) -> bool:
        """Report whether any call borrowed another model's published figures."""
        return any(call.proxy for call in self.calls)

    def by_stage(self) -> tuple[StageImpact, ...]:
        """Group calls by stage, in the order stages first ran."""
        stages: dict[str, list[CallImpact]] = {}
        for call in self.calls:
            stages.setdefault(call.usage.stage, []).append(call)
        return tuple(
            StageImpact(
                stage=stage,
                calls=len(calls),
                input_tokens=sum(call.usage.input_tokens for call in calls),
                output_tokens=sum(call.usage.output_tokens for call in calls),
                energy_wh=EstimateRange.total(call.energy_wh for call in calls),
                water_ml=EstimateRange.total(call.water_ml for call in calls),
                onsite_water_ml=EstimateRange.total(call.onsite_water_ml for call in calls),
                methods=tuple(dict.fromkeys(call.method for call in calls)),
                proxy=any(call.proxy for call in calls),
            )
            for stage, calls in stages.items()
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize totals and per-stage figures for evaluation logs."""
        return {
            "method_version": self.method_version,
            "proxy": self.proxy,
            "energy_wh": self.energy_wh.to_dict(),
            "water_ml": self.water_ml.to_dict(),
            "onsite_water_ml": self.onsite_water_ml.to_dict(),
            "stages": [
                {
                    "stage": stage.stage,
                    "calls": stage.calls,
                    "input_tokens": stage.input_tokens,
                    "output_tokens": stage.output_tokens,
                    "energy_wh": stage.energy_wh.to_dict(),
                    "water_ml": stage.water_ml.to_dict(),
                    "methods": list(stage.methods),
                    "proxy": stage.proxy,
                }
                for stage in self.by_stage()
            ],
        }


@dataclass(frozen=True)
class FootprintSummary:
    """Summarize the footprint of many runs, such as one evaluation round."""

    runs: int
    method_versions: tuple[str, ...]
    total_energy_wh: EstimateRange
    total_water_ml: EstimateRange
    median_energy_wh: float
    median_water_ml: float
    energy_wh_by_stage: dict[str, float]
    water_ml_by_stage: dict[str, float]

    @classmethod
    def of(cls, reports: Iterable[FootprintReport]) -> FootprintSummary:
        """Total many reports, with medians per run and central totals per stage."""
        runs = tuple(reports)
        energy_by_stage: dict[str, float] = {}
        water_by_stage: dict[str, float] = {}
        for report in runs:
            for stage in report.by_stage():
                energy_by_stage[stage.stage] = (
                    energy_by_stage.get(stage.stage, 0.0) + stage.energy_wh.central
                )
                water_by_stage[stage.stage] = (
                    water_by_stage.get(stage.stage, 0.0) + stage.water_ml.central
                )
        return cls(
            runs=len(runs),
            method_versions=tuple(dict.fromkeys(report.method_version for report in runs)),
            total_energy_wh=EstimateRange.total(report.energy_wh for report in runs),
            total_water_ml=EstimateRange.total(report.water_ml for report in runs),
            median_energy_wh=median(r.energy_wh.central for r in runs) if runs else 0.0,
            median_water_ml=median(r.water_ml.central for r in runs) if runs else 0.0,
            energy_wh_by_stage=energy_by_stage,
            water_ml_by_stage=water_by_stage,
        )
