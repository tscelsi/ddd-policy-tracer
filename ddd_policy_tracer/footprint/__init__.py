"""Estimate the energy and water used by model calls behind each answer."""

from .estimator import AbstractImpactEstimator, ProfileImpactEstimator, load_impact_profiles
from .ledger import collect_model_calls, record_model_call
from .models import (
    CallImpact,
    EstimateRange,
    FootprintReport,
    FootprintSummary,
    ModelCallUsage,
    StageImpact,
)

__all__ = [
    "AbstractImpactEstimator",
    "CallImpact",
    "EstimateRange",
    "FootprintReport",
    "FootprintSummary",
    "ModelCallUsage",
    "ProfileImpactEstimator",
    "StageImpact",
    "collect_model_calls",
    "load_impact_profiles",
    "record_model_call",
]
