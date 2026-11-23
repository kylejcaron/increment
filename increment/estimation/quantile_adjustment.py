"""Estimate fixed-horizon marginal quantiles using frozen CDF predictions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate, pairwise
from math import fsum, inf, isfinite, log, nextafter, sqrt
from typing import TYPE_CHECKING, Literal

from increment._prediction_provenance import _admitted_values
from increment.errors import InvalidRequestError, raiser, refusals

if TYPE_CHECKING:
    from datetime import datetime

    from increment._prediction_provenance import FrozenPrediction, PredictionProvenance

_REFUSALS = refusals(
    InvalidRequestError,
    {
        "estimation.adjusted_quantile.invalid_plan": (
            "Supply a finite, strictly increasing threshold grid, error probability and quantile, "
            "and a positive randomization probability for both arms."
        ),
        "estimation.adjusted_quantile.invalid_probability": (
            "Unit {unit_id!r} needs a treatment assignment probability consistent with the plan."
        ),
        "estimation.adjusted_quantile.invalid_outcome": (
            "Unit {unit_id!r} needs a treatment indicator and a complete finite outcome."
        ),
        "estimation.adjusted_quantile.outcome_outside_support": (
            "The outcome for unit {unit_id!r} is outside the declared complete support. "
            "Correct the support or use the threshold grid without declaring complete support."
        ),
        "estimation.adjusted_quantile.invalid_prediction": (
            "Unit {unit_id!r} needs one valid, nondecreasing cumulative probability for each "
            "threshold in each arm."
        ),
        "estimation.adjusted_quantile.numeric_range": (
            "The randomization probabilities or quantile contrast exceed the supported numeric range."
        ),
    },
)
_raise = raiser(_REFUSALS)


@dataclass(frozen=True, slots=True)
class QuantileAdjustmentPlan:
    """Registered thresholds, randomization probability and target quantile."""

    thresholds: tuple[float, ...]
    treatment_probability: float | tuple[float, float]
    quantile: float = 0.5
    complete_support: bool = False
    alpha: float = 0.05


@dataclass(frozen=True, slots=True)
class ArmCDFPrediction:
    """Frozen probabilities of an outcome at or below each threshold under either assignment."""

    control: tuple[float, ...]
    treatment: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class QuantileUnit:
    """Complete outcome and independently scored distribution for one trial unit."""

    unit_id: str
    assigned_at: datetime
    treated: bool
    outcome: float
    prediction: FrozenPrediction[ArmCDFPrediction]
    treatment_probability: float | None = None


_Reason = Literal["threshold_grid_does_not_bracket", "cdf_bands_inconsistent"]


@dataclass(frozen=True, slots=True)
class AdjustedArmQuantile:
    """Estimated arm quantile and independently nullable confidence endpoints."""

    point: float | None
    lower: float | None
    upper: float | None
    interval_unavailable_reason: _Reason | None


@dataclass(frozen=True, slots=True)
class AdjustedQuantileEffect:
    """Treatment minus control quantile, with a simultaneous-band confidence bracket."""

    quantile: float
    alpha: float
    n_units: int
    control: AdjustedArmQuantile
    treatment: AdjustedArmQuantile
    effect: float | None
    lower: float | None
    upper: float | None
    point_unavailable_reason: Literal["threshold_grid_does_not_identify_point"] | None
    interval_unavailable_reason: _Reason | None


def _plan_probabilities(plan: QuantileAdjustmentPlan) -> tuple[float, float]:
    grid = plan.thresholds
    probability = plan.treatment_probability
    if isinstance(probability, tuple) and len(probability) != 2:
        _raise("estimation.adjusted_quantile.invalid_plan")
    lo, hi = probability if isinstance(probability, tuple) else (probability, probability)
    if (
        not grid
        or not all(isfinite(value) for value in grid)
        or any(a >= b for a, b in pairwise(grid))
        or not 0.0 < plan.quantile < 1.0
        or not 0.0 < plan.alpha < 1.0
        or not 0.0 < lo <= hi < 1.0
    ):
        _raise("estimation.adjusted_quantile.invalid_plan")
    if not isfinite(2.0 / min(lo, 1.0 - hi)):
        _raise("estimation.adjusted_quantile.numeric_range")
    return lo, hi


def _valid_cdf(values: tuple[float, ...], size: int, *, complete: bool) -> bool:
    return (
        len(values) == size
        and all(0.0 <= v <= 1.0 for v in values)
        and all(a <= b for a, b in pairwise(values))
        and (not complete or values[-1] == 1.0)
    )


def _assignment_probabilities(
    units: Sequence[QuantileUnit],
    predictions: Sequence[ArmCDFPrediction],
    plan: QuantileAdjustmentPlan,
    boundaries: tuple[float, float],
) -> list[float]:
    lo, hi = boundaries
    support = frozenset(plan.thresholds) if plan.complete_support else None
    probabilities = []
    for row, pred in zip(units, predictions, strict=True):
        if type(row.treated) is not bool or not isfinite(row.outcome):
            _raise("estimation.adjusted_quantile.invalid_outcome", unit_id=row.unit_id)
        if support is not None and row.outcome not in support:
            _raise("estimation.adjusted_quantile.outcome_outside_support", unit_id=row.unit_id)
        if not all(
            _valid_cdf(values, len(plan.thresholds), complete=plan.complete_support)
            for values in (pred.control, pred.treatment)
        ):
            _raise("estimation.adjusted_quantile.invalid_prediction", unit_id=row.unit_id)
        p = row.treatment_probability
        if isinstance(plan.treatment_probability, tuple):
            if p is None or not lo <= p <= hi:
                _raise("estimation.adjusted_quantile.invalid_probability", unit_id=row.unit_id)
        else:
            if p is not None and p != lo:
                _raise("estimation.adjusted_quantile.invalid_probability", unit_id=row.unit_id)
            p = lo
        probabilities.append(p if row.treated else 1.0 - p)
    return probabilities


def _first_crossing(values: Sequence[float], quantile: float) -> int | None:
    return next((i for i, value in enumerate(values) if value >= quantile), None)


def _invert(
    estimates: list[float], radius: float, plan: QuantileAdjustmentPlan
) -> AdjustedArmQuantile:
    grid, q = plan.thresholds, plan.quantile
    if plan.complete_support:
        estimates[-1] = 1.0  # The final threshold is the declared upper support endpoint.
    point_index = _first_crossing(estimates, q) if plan.complete_support else None
    point = grid[point_index] if point_index is not None else None
    low_cdf = list(accumulate((max(0.0, v - radius) for v in estimates), max))
    high_cdf = list(
        reversed(list(accumulate((min(1.0, v + radius) for v in reversed(estimates)), min)))
    )
    if plan.complete_support:
        low_cdf[-1] = high_cdf[-1] = 1.0
    if any(low > high for low, high in zip(low_cdf, high_cdf, strict=True)):
        return AdjustedArmQuantile(point, None, None, "cdf_bands_inconsistent")
    lower_idx, upper_idx = _first_crossing(high_cdf, q), _first_crossing(low_cdf, q)
    upper = grid[upper_idx] if upper_idx is not None else None
    if plan.complete_support:
        lower = grid[lower_idx] if lower_idx is not None else None
    elif lower_idx is None:
        lower = grid[-1]
    else:
        lower = grid[lower_idx - 1] if lower_idx > 0 else None
    reason = "threshold_grid_does_not_bracket" if lower is None or upper is None else None
    return AdjustedArmQuantile(point, lower, upper, reason)


def _estimate_arm(
    units: Sequence[QuantileUnit],
    predictions: Sequence[ArmCDFPrediction],
    probabilities: Sequence[float],
    plan: QuantileAdjustmentPlan,
    *,
    treated: bool,
    minimum_probability: float,
) -> AdjustedArmQuantile:
    n = len(units)
    means = []
    for k, threshold in enumerate(plan.thresholds):
        predicted = tuple(p.treatment[k] if treated else p.control[k] for p in predictions)
        update = fsum(
            ((unit.outcome <= threshold) - score) / n / p
            for unit, score, p in zip(units, predicted, probabilities, strict=True)
            if unit.treated == treated
        )
        means.append(fsum(predicted) / n + update)
    budget = sqrt((log(4 * len(plan.thresholds)) - log(plan.alpha)) / (2 * n))
    radius = nextafter((2.0 / minimum_probability - 1.0) * budget, inf)
    return _invert(means, radius, plan)


def _subtract(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    value = a - b
    if not isfinite(value):
        _raise("estimation.adjusted_quantile.numeric_range")
    return value


def estimate_adjusted_quantile(
    units: Sequence[QuantileUnit], *, model: PredictionProvenance, plan: QuantileAdjustmentPlan
) -> AdjustedQuantileEffect:
    """Estimate a marginal quantile contrast from complete, independent randomized outcomes.

    Args:
        units: Assigned units with outcomes and externally fitted arm-specific CDF predictions.
        model: The frozen bundle and independent training records for those predictions.
        plan: The prespecified grid, quantile, error probability and assignment law.

    Returns:
        AdjustedQuantileEffect: A sampling confidence bracket and, with complete support,
            the estimated point difference. A grid alone does not identify the point.
    """
    lo, hi = _plan_probabilities(plan)
    predictions = _admitted_values(
        ((row.unit_id, row.assigned_at) for row in units), [row.prediction for row in units], model
    )
    probabilities = _assignment_probabilities(units, predictions, plan, (lo, hi))
    control = _estimate_arm(
        units, predictions, probabilities, plan, treated=False, minimum_probability=1.0 - hi
    )
    treatment = _estimate_arm(
        units, predictions, probabilities, plan, treated=True, minimum_probability=lo
    )
    effect = _subtract(treatment.point, control.point)
    lower = _subtract(treatment.lower, control.upper)
    upper = _subtract(treatment.upper, control.lower)
    reason = control.interval_unavailable_reason or treatment.interval_unavailable_reason
    if treatment.interval_unavailable_reason == "cdf_bands_inconsistent":
        reason = treatment.interval_unavailable_reason
    return AdjustedQuantileEffect(
        plan.quantile,
        plan.alpha,
        len(units),
        control,
        treatment,
        effect,
        lower,
        upper,
        None if effect is not None else "threshold_grid_does_not_identify_point",
        reason,
    )
