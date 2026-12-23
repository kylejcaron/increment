"""Mean, spread and omission estimates for independent replications.

``study_interval`` reproduces a readout's Wald interval for one experiment;
``_bounds`` builds the combined and prediction intervals, widened by one ulp
so a bound never rounds onto its point.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import frexp, fsum, hypot, inf, isfinite, ldexp, nextafter, sqrt, ulp
from struct import Struct
from sys import float_info
from typing import Literal

from scipy.special import gammaincc, ndtri

from increment.errors import InvalidRequestError, RefusalSpec, refuse
from increment.estimation._fit_input import INVALID_FIT_INPUT, validate_estimates
from increment.estimation._tails import student_t_isf, two_sided_critical_value, wald_bounds

_Model = Literal["common", "exchangeable"]
_Reference = Literal["normal", "t"]
_NUMERIC_RANGE = RefusalSpec(
    "synthesis.numeric_range",
    InvalidRequestError,
    template="The {component} is outside the supported numeric range.",
)
_NORMAL_975 = -float(ndtri(0.025))
_FLOAT64 = Struct(">d")
_UINT64 = Struct(">Q")
_SUBNORMAL_SHIFT = float_info.mant_dig - float_info.min_exp


@dataclass(frozen=True, slots=True)
class MeanFit:
    estimate: float
    se: float | None
    interval_scale: float | None
    lower: float | None
    upper: float | None
    interval_reason: Literal["numeric_range"] | None
    q: float | None
    q_p_value: float | None
    df: int
    tau2: float | None
    tau: float | None
    heterogeneity_reason: Literal["not_applicable", "numeric_range"] | None
    weights: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class IncludedAverage:
    estimate: float
    se: float
    df: float | None
    lower: float
    upper: float


@dataclass(frozen=True, slots=True)
class StudyInterval:
    lower: float | None
    upper: float | None
    reason: Literal["estimation.tails.unresolvable"] | None


def study_interval(
    y: float,
    se: float,
    *,
    reference: _Reference,
    reference_df: float | None,
    alpha: float,
) -> StudyInterval:
    """One experiment's unadjusted two-sided Wald interval at ``alpha``, from its saved
    estimate and standard error; it matches the experiment's readout only when that readout
    used the same alpha with no multiple-comparison adjustment."""
    what = "experiment interval"
    if not 0.0 < alpha < 1.0:
        refuse(INVALID_FIT_INPUT, reason="alpha must lie strictly between 0 and 1")
    if reference == "t" and reference_df is None:
        refuse(INVALID_FIT_INPUT, reason="a t reference requires its degrees of freedom")
    try:
        if reference_df is not None and reference == "t":
            critical = two_sided_critical_value(student_t_isf, alpha, reference_df, what=what)
        else:
            from scipy.stats import norm

            critical = two_sided_critical_value(norm.isf, alpha, what=what)
        lower, upper = wald_bounds(y, critical, se, what=what)
    except InvalidRequestError as error:
        if error.code != "estimation.tails.unresolvable":
            raise
        return StudyInterval(None, None, "estimation.tails.unresolvable")
    return StudyInterval(lower, upper, None)


def _center(y: Sequence[float]) -> tuple[float, ...]:
    lo, hi = min(y), max(y)
    span = hi - lo
    midpoint = lo + span * 0.5 if isfinite(span) else lo * 0.5 + hi * 0.5
    return tuple(value - midpoint for value in y)


def _precision_center(
    y: Sequence[float],
    se: Sequence[float],
) -> tuple[float, ...]:
    # Center on the most precise estimate so a distant, noisy study cannot
    # round nearby precise effects to the same number before weighting.
    _, origin = min(zip(se, y, strict=True))
    shifted = tuple(value - origin for value in y)
    return shifted if all(map(isfinite, shifted)) else _center(y)


def _average(y: Sequence[float]) -> float:
    try:
        return fsum(y) / len(y)
    except OverflowError:
        # A representable mean can have an overflowing partial sum.
        return float(sum(map(Fraction, y), Fraction(0)) / len(y))


def _common_point(y: Sequence[float], errors: Sequence[float]) -> float:
    # Keep effects in subnormal units and reciprocal SEs on a shared binary
    # grid. Integer products and sums preserve small effects through
    # cancellation without overflowing effects or underflowing weights.
    largest = max(errors)
    top_exponent = frexp(largest)[1]
    numerator = total_weight = magnitude = 0
    for value, error in zip(y, errors, strict=True):
        mantissa, exponent = frexp(error)
        reciprocal = int(ldexp(1.0 / mantissa, float_info.mant_dig - 1))
        weight = reciprocal**2 << (2 * (top_exponent - exponent))
        effect, divisor = float(value).as_integer_ratio()
        contribution = (weight * effect) << (_SUBNORMAL_SHIFT + 1 - divisor.bit_length())
        magnitude += abs(contribution)
        numerator += contribution
        total_weight += weight
    if abs(numerator) << 14 <= magnitude and min(errors) != largest:
        # The integer grid preserves the effects, not the rounded reciprocal
        # weights. Near cancellation, form weights from the exact input SEs.
        weighted_sum = precision = Fraction(0)
        for value, error in zip(y, errors, strict=True):
            weight_exact = 1 / Fraction(error) ** 2
            precision += weight_exact
            weighted_sum += weight_exact * Fraction(value)
        return float(weighted_sum / precision)
    return numerator / (total_weight << _SUBNORMAL_SHIFT)


def _scaled_difference(a: float, b: float, scale: float) -> float:
    gap = a - b
    return gap / scale if isfinite(gap) else a / scale - b / scale


def _weighted(
    shifted: Sequence[float],
    errors: Sequence[float],
) -> tuple[float, float, tuple[float, ...]]:
    smallest = min(errors)
    ratios = tuple(smallest / error for error in errors)
    squares = tuple(ratio * ratio for ratio in ratios)
    total = fsum(squares)
    # Multiply the effect by each ratio first; its squared weight may underflow.
    offset = fsum(
        (value * ratio) * ratio / total for value, ratio in zip(shifted, ratios, strict=True)
    )
    return offset, smallest / sqrt(total), tuple(square / total for square in squares)


def _q(shifted: Sequence[float], errors: Sequence[float], offset: float) -> float:
    length = hypot(
        *(
            _scaled_difference(value, offset, error)
            for value, error in zip(shifted, errors, strict=True)
        )
    )
    return length * length


def _q_at(shifted: Sequence[float], se: Sequence[float], variance: float) -> float:
    tau = sqrt(variance)
    errors = tuple(hypot(error, tau) for error in se)
    offset, _, _ = _weighted(shifted, errors)
    return _q(shifted, errors, offset)


def _variance_upper(
    shifted: Sequence[float], se: Sequence[float], critical: float, q0: float
) -> float:
    # Leave slack in the sign test for rounding in the residuals and the norm.
    threshold = critical * (1.0 - 32.0 * float_info.epsilon)
    if q0 <= threshold:
        return 0.0
    # Unweighted RSS / threshold is an upper bracket because Q(t) <= RSS / t.
    avg = _average(shifted)
    spread = hypot(*(_scaled_difference(value, avg, sqrt(threshold)) for value in shifted))
    upper = min(float_info.max, nextafter(spread * spread, inf))
    if _q_at(shifted, se, upper) > threshold:
        upper = float_info.max
        if _q_at(shifted, se, upper) > threshold:
            refuse(_NUMERIC_RANGE, component="heterogeneity variance")
    # Positive binary64 encodings are ordered as integers. This bisects both
    # near-zero and extreme brackets in at most 63 steps without a scale cutoff.
    low_bits = 0
    high_bits = _UINT64.unpack(_FLOAT64.pack(upper))[0]
    while high_bits - low_bits > 1:
        mid_bits = (low_bits + high_bits) // 2
        midpoint = _FLOAT64.unpack(_UINT64.pack(mid_bits))[0]
        if _q_at(shifted, se, midpoint) <= threshold:
            high_bits = mid_bits
        else:
            low_bits = mid_bits
    return _FLOAT64.unpack(_UINT64.pack(high_bits))[0]


def q_upper(y: Sequence[float], se: Sequence[float], *, critical: float) -> float:
    """Return a nonnegative upper bracket for the crossing of Q in variance units."""
    validate_estimates(y, se)
    if not isfinite(critical) or critical <= 0.0:
        refuse(INVALID_FIT_INPUT, reason="the Q threshold must be finite and positive")
    shifted = _precision_center(y, se)
    offset, _, _ = _weighted(shifted, se)
    return _variance_upper(shifted, se, critical, _q(shifted, se, offset))


@lru_cache(maxsize=64)
def _t_975(df: int) -> float:
    return student_t_isf(0.025, df)


def _bounds(point: float, scale: float, critical: float) -> tuple[float | None, float | None]:
    width = scale * critical
    low, high = point - width, point + width
    if width > 0.0:
        if low == point:
            low = nextafter(point, -inf)
        if high == point:
            high = nextafter(point, inf)
    return (low, high) if isfinite(low) and isfinite(high) and width > 0.0 else (None, None)


def fit_mean(y: Sequence[float], se: Sequence[float], *, model: _Model) -> MeanFit:
    """Fit the requested mean; estimate between-experiment spread separately."""
    validate_estimates(y, se)
    k = len(y)
    df = k - 1
    shifted = _precision_center(y, se)
    weighted_offset, weighted_se, weighted_weights = _weighted(shifted, se)
    q0 = _q(shifted, se, weighted_offset)
    tau2 = None
    if model == "common":
        point = _common_point(y, se)
        mean_se = interval_scale = weighted_se
        weights = weighted_weights
        critical = _NORMAL_975
        heterogeneity_reason = "not_applicable"
    else:
        point = _average(y)
        centered = _center(y)
        offset = _average(centered)
        denominator = sqrt(k) * sqrt(df)
        mean_se = hypot(*(_scaled_difference(value, offset, denominator) for value in centered))
        interval_scale = max(mean_se, hypot(*(value / k for value in se)))
        weights = (1.0 / k,) * k
        critical = _t_975(df)
        heterogeneity_reason = None
        try:
            tau2 = 0.0 if q0 <= df else _variance_upper(shifted, se, df, q0)
            if tau2 == ulp(0.0):
                tau2 = None
                heterogeneity_reason = "numeric_range"
        except InvalidRequestError:
            heterogeneity_reason = "numeric_range"
    lower, upper = _bounds(point, interval_scale, critical)
    return MeanFit(
        estimate=point,
        se=mean_se if isfinite(mean_se) else None,
        interval_scale=interval_scale
        if interval_scale > 0.0 and isfinite(interval_scale)
        else None,
        lower=lower,
        upper=upper,
        interval_reason=None if lower is not None else "numeric_range",
        q=q0 if isfinite(q0) else None,
        q_p_value=float(gammaincc(0.5 * df, 0.5 * q0)) if isfinite(q0) else None,
        df=df,
        tau2=tau2,
        tau=None if tau2 is None else sqrt(tau2),
        heterogeneity_reason=heterogeneity_reason,
        weights=weights,
    )


def average_of_included(
    y: Sequence[float], se: Sequence[float], df: Sequence[float | None]
) -> IncludedAverage:
    """Equal-weight mean of the experiments with a 95% interval for their mean true effect.

    No assumption is made about how effects vary. Student-t degrees of freedom are
    Satterthwaite's ``(sum se^2)^2 / sum(se^4 / df)``; a Normal reference (``None``)
    adds nothing to the denominator, and all-Normal experiments give a Normal interval.
    """
    validate_estimates(y, se)
    if len(df) != len(y) or any(dof is not None and not dof > 0.0 for dof in df):
        refuse(
            INVALID_FIT_INPUT,
            reason="each experiment needs positive degrees of freedom, or None for a Normal reference",
        )
    largest = max(se)
    shares = [(error / largest) ** 2 for error in se]
    spread = fsum(
        share * share / dof for share, dof in zip(shares, df, strict=True) if dof is not None
    )
    dof = fsum(shares) ** 2 / spread if spread else None
    point = _average(y)
    mean_se = hypot(*se) / len(se)
    critical = _NORMAL_975 if dof is None else student_t_isf(0.025, dof)
    lower, upper = wald_bounds(point, critical, mean_se, what="average of included experiments")
    return IncludedAverage(point, mean_se, dof, lower, upper)


def widened(average: IncludedAverage, variance: float) -> IncludedAverage:
    """``average`` with ``variance`` added to its squared standard error, and its 95%
    interval on the same reference."""
    se = sqrt(average.se * average.se + variance)
    critical = _NORMAL_975 if average.df is None else student_t_isf(0.025, average.df)
    lower, upper = wald_bounds(
        average.estimate, critical, se, what="average of included experiments"
    )
    return IncludedAverage(average.estimate, se, average.df, lower, upper)


def leave_one_out(
    y: Sequence[float],
    se: Sequence[float],
    *,
    model: _Model,
) -> tuple[float | None, ...]:
    """Refit only the requested mean with each experiment omitted."""
    validate_estimates(y, se)
    if len(y) == 2:
        return (None, None)
    values = tuple(y)
    errors = tuple(se)
    points: list[float | None] = []
    for index in range(len(y)):
        remaining = values[:index] + values[index + 1 :]
        if model == "exchangeable":
            points.append(_average(remaining))
        else:
            remaining_errors = errors[:index] + errors[index + 1 :]
            points.append(_common_point(remaining, remaining_errors))
    return tuple(points)
