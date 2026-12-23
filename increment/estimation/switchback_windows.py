"""Per-window switchback contrasts, with windows as the independent draws.

Each series is one independent unit, or the one roster-mean series of the shared
variant. Estimators read exact moments from `series_moments`, so a large common
offset cancels exactly before any rounding.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

from increment.errors import InvalidRequestError, raiser, refusals
from increment.estimation.switchback_metrics import (
    Arm,
    Reason,
    SwitchbackMetricFit,
    denominator_guard,
    point_value,
    with_variance,
)

_Value = int | Fraction | Decimal
_Moments = tuple[int, Fraction, Fraction]

_REFUSALS = refusals(
    InvalidRequestError,
    {
        "estimation.switchback.window_alignment": "window arms, outcomes, denominators and forecasts must align one entry per window within each series; observed lengths {lengths}",
        "estimation.switchback.denominators_required": "ratio estimators need denominators in every window",
        "estimation.switchback.denominators_mixed": "partitions must both carry denominators or neither",
    },
)
_raise = raiser(_REFUSALS)


@dataclass(frozen=True, slots=True)
class DenominatorMoments:
    """Mean denominator, its centred M2, and the centred cross moment with the outcome."""

    mean: Fraction
    m2: Fraction
    m2_yd: Fraction


@dataclass(frozen=True, slots=True)
class ArmMoments:
    """One arm of one series: count, mean outcome, centred M2, and denominator moments if given."""

    n: int
    mean_y: Fraction
    m2_yy: Fraction
    den: DenominatorMoments | None = None


@dataclass(frozen=True, slots=True)
class SeriesMoments:
    treated: ArmMoments
    control: ArmMoments


def moments(values: Sequence[_Value]) -> _Moments:
    """Count, mean and centred sum of squares Σ(y − ȳ)² of exact values."""
    exact = [Fraction(v) for v in values]
    n = len(exact)
    if not n:
        return 0, Fraction(0), Fraction(0)
    mean = sum(exact, Fraction(0)) / n
    return n, mean, sum(((v - mean) ** 2 for v in exact), Fraction(0))


def merge_moments(a: _Moments, b: _Moments) -> _Moments:
    """Combine two partitions of one sample exactly."""
    n_a, mean_a, m2_a = a
    n_b, mean_b, m2_b = b
    if not n_a:
        return b
    if not n_b:
        return a
    n = n_a + n_b
    delta = mean_b - mean_a
    return n, mean_a + delta * n_b / n, m2_a + m2_b + delta * delta * n_a * n_b / n


def merge_arm_moments(a: ArmMoments, b: ArmMoments) -> ArmMoments:
    """Combine two partitions of one arm; cross moments take the δ_y·δ_d term."""
    if not a.n:
        return b
    if not b.n:
        return a
    n = a.n + b.n
    dy = b.mean_y - a.mean_y
    mean_y = a.mean_y + dy * b.n / n
    m2_yy = a.m2_yy + b.m2_yy + dy * dy * a.n * b.n / n
    if a.den is None or b.den is None:
        if a.den is not None or b.den is not None:
            _raise("estimation.switchback.denominators_mixed")
        return ArmMoments(n, mean_y, m2_yy)
    dd = b.den.mean - a.den.mean
    den = DenominatorMoments(
        mean=a.den.mean + dd * b.n / n,
        m2=a.den.m2 + b.den.m2 + dd * dd * a.n * b.n / n,
        m2_yd=a.den.m2_yd + b.den.m2_yd + dy * dd * a.n * b.n / n,
    )
    return ArmMoments(n, mean_y, m2_yy, den)


def series_moments(
    arms: Sequence[bool],
    outcomes: Sequence[_Value],
    denominators: Sequence[_Value] | None = None,
) -> SeriesMoments:
    """Exact per-arm moments of one series; `arms[i]` is True for a treated window."""
    counts = [len(arms), len(outcomes)]
    if denominators is not None:
        counts.append(len(denominators))
    if len(set(counts)) != 1:
        _raise("estimation.switchback.window_alignment", lengths=tuple(counts))
    y = [Fraction(v) for v in outcomes]
    d = None if denominators is None else [Fraction(v) for v in denominators]
    treated = [i for i, arm in enumerate(arms) if arm]
    control = [i for i, arm in enumerate(arms) if not arm]
    return SeriesMoments(_arm_moments(y, d, treated), _arm_moments(y, d, control))


def _arm_moments(
    y: Sequence[Fraction], d: Sequence[Fraction] | None, index: Sequence[int]
) -> ArmMoments:
    ys = [y[i] for i in index]
    n, mean_y, m2_yy = moments(ys)
    if d is None:
        return ArmMoments(n, mean_y, m2_yy)
    ds = [d[i] for i in index]
    _, mean_d, m2_dd = moments(ds)
    m2_yd = sum(((a - mean_y) * (b - mean_d) for a, b in zip(ys, ds, strict=True)), Fraction(0))
    return ArmMoments(n, mean_y, m2_yy, DenominatorMoments(mean_d, m2_dd, m2_yd))


def _den(arm: ArmMoments) -> DenominatorMoments:
    if arm.den is None:
        _raise("estimation.switchback.denominators_required")
    return arm.den


def window_arm_spread(
    series: Sequence[SeriesMoments], *, ratio: bool
) -> tuple[tuple[int, Fraction, int, Fraction], ...]:
    """Per series: (n1, s1², n0, s0²), the sample variances of each arm's contributions.

    With `ratio`, a contribution is (Y − r·D)/D̄ for its arm, with r = mean_y/mean_d.
    Its mean is zero, so the sample variance comes straight from the moments.
    """
    return tuple(
        (
            s.treated.n,
            arm_spread(s.treated, ratio=ratio),
            s.control.n,
            arm_spread(s.control, ratio=ratio),
        )
        for s in series
    )


def arm_spread(arm: ArmMoments, *, ratio: bool) -> Fraction:
    """Sample variance of one arm's contributions; see `window_arm_spread`."""
    if not ratio:
        return arm.m2_yy / (arm.n - 1)
    den = _den(arm)
    r = arm.mean_y / den.mean
    return (arm.m2_yy - 2 * r * den.m2_yd + r * r * den.m2) / (den.mean**2 * (arm.n - 1))


def _replicated(series: Sequence[SeriesMoments]) -> bool:
    return bool(series) and all(min(s.treated.n, s.control.n) >= 2 for s in series)


def _weights(series: Sequence[SeriesMoments]) -> list[Fraction]:
    counts = [s.treated.n + s.control.n for s in series]
    total = sum(counts)
    return [Fraction(count, total) for count in counts]


def _rate(arm: ArmMoments, *, ratio: bool) -> Fraction:
    if not ratio:
        return arm.mean_y
    return arm.mean_y / _den(arm).mean


def _center(
    series: Sequence[SeriesMoments], weights: Sequence[Fraction], *, ratio: bool
) -> Fraction:
    return sum(
        (
            w * (_rate(s.treated, ratio=ratio) - _rate(s.control, ratio=ratio))
            for w, s in zip(weights, series, strict=True)
        ),
        Fraction(0),
    )


def _arm_terms(
    weights: Sequence[Fraction], spreads: Sequence[tuple[int, Fraction, int, Fraction]]
) -> list[tuple[Fraction, Fraction, int]]:
    """(weight, variance of the arm's mean, dof) for each arm of each series."""
    terms: list[tuple[Fraction, Fraction, int]] = []
    for w, (n1, s1, n0, s0) in zip(weights, spreads, strict=True):
        terms.append((w, s1 / n1, n1 - 1))
        terms.append((w, s0 / n0, n0 - 1))
    return terms


def _variance(terms: Sequence[tuple[Fraction, Fraction, int]]) -> Fraction:
    return sum((w * w * v for w, v, _ in terms), Fraction(0))


def _dof(terms: Sequence[tuple[Fraction, Fraction, int]]) -> float:
    """Satterthwaite degrees of freedom; requires a positive variance."""
    variance = _variance(terms)
    denominator = sum((w**4 * v * v / df for w, v, df in terms), Fraction(0))
    return float(variance * variance / denominator)


def zero_denominator(series: Sequence[SeriesMoments]) -> SwitchbackMetricFit | None:
    """The first series whose treated or control mean denominator is zero, if any."""
    for s in series:
        if not _den(s.treated).mean:
            return SwitchbackMetricFit(reason="zero_denominator", arm="treatment")
        if not _den(s.control).mean:
            return SwitchbackMetricFit(reason="zero_denominator", arm="control")
    return None


def _relative_variance(arm: ArmMoments) -> Fraction:
    """Squared coefficient of variation of the arm's mean denominator."""
    den = _den(arm)
    return den.m2 / (arm.n * (arm.n - 1) * den.mean**2)


def _denominator_arms(
    series: Sequence[SeriesMoments], weights: Sequence[Fraction]
) -> list[tuple[Arm, Fraction, float]]:
    """Per arm: the squared coefficient of variation combined over series, and its dof.

    Series combine as in the estimator, Σ w²·rel with Satterthwaite dof, so one
    series with few windows counts only by its weight.
    """
    sides: tuple[tuple[Arm, list[ArmMoments]], ...] = (
        ("treatment", [s.treated for s in series]),
        ("control", [s.control for s in series]),
    )
    combined: list[tuple[Arm, Fraction, float]] = []
    for name, arms in sides:
        terms = [
            (w, _relative_variance(arm), arm.n - 1) for w, arm in zip(weights, arms, strict=True)
        ]
        rel_var = _variance(terms)
        if rel_var:
            combined.append((name, rel_var, _dof(terms)))
    return combined


def window_difference(series: Sequence[SeriesMoments]) -> SwitchbackMetricFit:
    """Difference of arm means, weighted by each series' share of retained windows."""
    if not _replicated(series):
        return SwitchbackMetricFit(reason="insufficient_replicates")
    weights = _weights(series)
    center = _center(series, weights, ratio=False)
    point = point_value(center)
    if point is None:
        return SwitchbackMetricFit(reason="numeric_range")
    terms = _arm_terms(weights, window_arm_spread(series, ratio=False))
    variance = _variance(terms)
    if not variance:
        return SwitchbackMetricFit(
            point=point, se=0.0, dof=None, reason="zero_standard_error", center=center
        )
    return with_variance(point, center, variance, _dof(terms))


def window_control_moments(
    series: Sequence[SeriesMoments],
) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    """(μ̂_C, var_a, var_c, cov_ac) of the weighted difference, for percent lift.

    Requires the replicated series that `window_difference` admits: the control level
    is the weighted control mean, and var_c, var_a, cov_ac = −var_c are the moments of the
    difference's arm means at that level.
    """
    weights = _weights(series)
    mean_c = sum((w * s.control.mean_y for w, s in zip(weights, series, strict=True)), Fraction(0))
    spreads = window_arm_spread(series, ratio=False)
    var_c = sum(
        (w * w * s0 / n0 for w, (_, _, n0, s0) in zip(weights, spreads, strict=True)),
        Fraction(0),
    )
    var_a = _variance(_arm_terms(weights, spreads))
    return mean_c, var_a, var_c, -var_c


def window_ratio(series: Sequence[SeriesMoments], *, alpha: float) -> SwitchbackMetricFit:
    """Ratio of retained totals per arm, weighted by each series' share of windows."""
    if not 0 < alpha < 1:
        return SwitchbackMetricFit(reason="invalid_input")
    if not _replicated(series):
        return SwitchbackMetricFit(reason="insufficient_replicates")
    zero = zero_denominator(series)
    if zero is not None:
        return zero
    weights = _weights(series)
    center = _center(series, weights, ratio=True)
    point = point_value(center)
    if point is None:
        return SwitchbackMetricFit(reason="numeric_range")
    guard = denominator_guard(point, _denominator_arms(series, weights), alpha)
    if guard is not None:
        return guard
    terms = _arm_terms(weights, window_arm_spread(series, ratio=True))
    variance = _variance(terms)
    if not variance:
        return SwitchbackMetricFit(point=point, reason="zero_spread", center=center)
    return with_variance(point, center, variance, _dof(terms))


def window_forecast_adjusted(
    arms: Sequence[Sequence[bool]],
    outcomes: Sequence[Sequence[_Value]],
    forecasts: Sequence[Sequence[_Value]],
) -> SwitchbackMetricFit:
    """Forecast-adjusted difference per series, read from raw windows.

    Within each arm, y is regressed on the forecast; each arm's intercept is taken
    at the series' pooled forecast mean. Variance is HC2, and series are weighted
    by their share of retained windows.
    """
    if not (len(arms) == len(outcomes) == len(forecasts)):
        _raise(
            "estimation.switchback.window_alignment",
            lengths=(len(arms), len(outcomes), len(forecasts)),
        )
    rows: list[tuple[list[tuple[Fraction, Fraction]], list[tuple[Fraction, Fraction]]]] = []
    for flags, ys, fs in zip(arms, outcomes, forecasts, strict=True):
        if not (len(flags) == len(ys) == len(fs)):
            _raise(
                "estimation.switchback.window_alignment",
                lengths=(len(flags), len(ys), len(fs)),
            )
        triples = list(zip(flags, ys, fs, strict=True))
        treated = [(Fraction(f), Fraction(y)) for t, y, f in triples if t]
        control = [(Fraction(f), Fraction(y)) for t, y, f in triples if not t]
        rows.append((treated, control))
    if not rows or any(min(len(t), len(c)) < 3 for t, c in rows):
        return SwitchbackMetricFit(reason="insufficient_replicates")

    counts = [len(t) + len(c) for t, c in rows]
    total = sum(counts)
    center = Fraction(0)
    unleveraged = True
    terms: list[tuple[Fraction, Fraction, int]] = []
    for count, (treated, control) in zip(counts, rows, strict=True):
        w = Fraction(count, total)
        pooled = sum((f for f, _ in treated + control), Fraction(0)) / count
        treated_fit = _hc2_intercept(treated, pooled)
        if not isinstance(treated_fit, tuple):
            return SwitchbackMetricFit(reason=treated_fit)
        control_fit = _hc2_intercept(control, pooled)
        if not isinstance(control_fit, tuple):
            return SwitchbackMetricFit(reason=control_fit)
        center += w * (treated_fit[0] - control_fit[0])
        if treated_fit[1] is None or control_fit[1] is None:
            unleveraged = False
            continue
        terms.append((w, treated_fit[1], len(treated) - 2))
        terms.append((w, control_fit[1], len(control) - 2))
    point = point_value(center)
    if point is None:
        return SwitchbackMetricFit(reason="numeric_range")
    if not unleveraged:
        return SwitchbackMetricFit(point=point, reason="high_leverage", center=center)
    variance = _variance(terms)
    if not variance:
        return SwitchbackMetricFit(point=point, reason="zero_spread", center=center)
    return with_variance(point, center, variance, _dof(terms))


def _hc2_intercept(
    pairs: Sequence[tuple[Fraction, Fraction]], center: Fraction
) -> tuple[Fraction, Fraction | None] | Reason:
    """Intercept at `center` of y on the forecast within one arm, with its HC2 variance.

    The variance is None when an observation has leverage 1, where HC2 is undefined.
    """
    n = len(pairs)
    f_mean = sum((f for f, _ in pairs), Fraction(0)) / n
    y_mean = sum((y for _, y in pairs), Fraction(0)) / n
    c = [f - f_mean for f, _ in pairs]
    sxx = sum((x * x for x in c), Fraction(0))
    if not sxx:
        return "rank_deficient"
    beta = (
        sum(
            (x * (y - y_mean) for x, (_, y) in zip(c, pairs, strict=True)),
            Fraction(0),
        )
        / sxx
    )
    intercept = y_mean + beta * (center - f_mean)
    xbar = f_mean - center
    variance = Fraction(0)
    for x, (_, y) in zip(c, pairs, strict=True):
        leverage = Fraction(1, n) + x * x / sxx
        if leverage == 1:
            return intercept, None
        weight = Fraction(1, n) - xbar * x / sxx
        resid = (y - y_mean) - beta * x
        variance += weight * weight * resid * resid / (1 - leverage)
    return intercept, variance
