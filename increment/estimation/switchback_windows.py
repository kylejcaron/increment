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
    SwitchbackMetricFit,
    denominator_guard,
    point_value,
    with_variance,
)

_Value = int | Fraction | Decimal
_Moments = tuple[int, Fraction, Fraction]
_Window = tuple[Fraction, Fraction]  # forecast, outcome
_Term = tuple[Fraction, Fraction, int | Fraction]  # weight, variance, degrees of freedom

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


@dataclass(frozen=True, slots=True)
class RatioLevel:
    """One arm's mean outcome and mean denominator, combined over series by weight."""

    outcome: Fraction
    denominator: Fraction

    @property
    def ratio(self) -> Fraction:
        return self.outcome / self.denominator


def ratio_level(arms: Sequence[ArmMoments], weights: Sequence[Fraction]) -> RatioLevel:
    """Combine one arm's means over its series; the denominator may be zero."""
    return RatioLevel(
        sum((w * arm.mean_y for w, arm in zip(weights, arms, strict=True)), Fraction(0)),
        sum((w * _den(arm).mean for w, arm in zip(weights, arms, strict=True)), Fraction(0)),
    )


def window_arm_spread(
    series: Sequence[SeriesMoments], *, ratio: bool
) -> tuple[tuple[int, Fraction, int, Fraction], ...]:
    """Per series: (n1, s1², n0, s0²), the sample variances of each arm's contributions.

    With `ratio`, a contribution is (Y − R·D)/D̄, with the arm's ratio R and mean
    denominator D̄ combined over all series.
    """
    treated, control = _ratio_levels(series, _weights(series)) if ratio else (None, None)
    return tuple(
        (
            s.treated.n,
            arm_spread(s.treated, treated),
            s.control.n,
            arm_spread(s.control, control),
        )
        for s in series
    )


def arm_spread(arm: ArmMoments, level: RatioLevel | None) -> Fraction:
    """Sample variance of one arm's contributions around their own series mean.

    `level` is the arm's combined ratio level, or None for a plain mean.
    """
    if level is None:
        return arm.m2_yy / (arm.n - 1)
    den = _den(arm)
    r = level.ratio
    return (arm.m2_yy - 2 * r * den.m2_yd + r * r * den.m2) / (level.denominator**2 * (arm.n - 1))


def _replicated(series: Sequence[SeriesMoments]) -> bool:
    return bool(series) and all(min(s.treated.n, s.control.n) >= 2 for s in series)


def _weights(series: Sequence[SeriesMoments]) -> list[Fraction]:
    counts = [s.treated.n + s.control.n for s in series]
    total = sum(counts)
    return [Fraction(count, total) for count in counts]


def _ratio_levels(
    series: Sequence[SeriesMoments], weights: Sequence[Fraction]
) -> tuple[RatioLevel, RatioLevel]:
    """The treated and control ratio levels."""
    return (
        ratio_level([s.treated for s in series], weights),
        ratio_level([s.control for s in series], weights),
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


def _variance(terms: Sequence[_Term]) -> Fraction:
    return sum((w * w * v for w, v, _ in terms), Fraction(0))


def _dof(terms: Sequence[_Term]) -> float:
    """Satterthwaite degrees of freedom; requires a positive variance."""
    variance = _variance(terms)
    denominator = sum((w**4 * v * v / df for w, v, df in terms), Fraction(0))
    return float(variance * variance / denominator)


def zero_denominator(series: Sequence[SeriesMoments]) -> SwitchbackMetricFit | None:
    """The first arm whose mean denominator, combined over all series, is zero, if any."""
    return _zero_level(_ratio_levels(series, _weights(series)))


def _zero_level(levels: tuple[RatioLevel, RatioLevel]) -> SwitchbackMetricFit | None:
    treated, control = levels
    if not treated.denominator:
        return SwitchbackMetricFit(reason="zero_denominator", arm="treatment")
    if not control.denominator:
        return SwitchbackMetricFit(reason="zero_denominator", arm="control")
    return None


def _denominator_arms(
    series: Sequence[SeriesMoments],
    weights: Sequence[Fraction],
    levels: tuple[RatioLevel, RatioLevel],
) -> list[tuple[Arm, Fraction, float]]:
    """Per arm: the squared coefficient of variation of its combined mean denominator, and its dof.

    Series combine as in the estimator, with Satterthwaite dof, so one series with
    few windows counts only by its weight.
    """
    treated, control = levels
    sides: tuple[tuple[Arm, RatioLevel, list[ArmMoments]], ...] = (
        ("treatment", treated, [s.treated for s in series]),
        ("control", control, [s.control for s in series]),
    )
    combined: list[tuple[Arm, Fraction, float]] = []
    for name, level, arms in sides:
        terms = [
            (w, _den(arm).m2 / (arm.n * (arm.n - 1) * level.denominator**2), arm.n - 1)
            for w, arm in zip(weights, arms, strict=True)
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
    center = sum(
        (w * (s.treated.mean_y - s.control.mean_y) for w, s in zip(weights, series, strict=True)),
        Fraction(0),
    )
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
    """Difference of arm ratios, each a ratio of the arm's totals across all series.

    Both totals weight a series' window means by its share of retained windows, so the
    bias of the ratio shrinks with more series as well as with more windows.
    """
    if not 0 < alpha < 1:
        return SwitchbackMetricFit(reason="invalid_input")
    if not _replicated(series):
        return SwitchbackMetricFit(reason="insufficient_replicates")
    weights = _weights(series)
    treated, control = levels = _ratio_levels(series, weights)
    zero = _zero_level(levels)
    if zero is not None:
        return zero
    center = treated.ratio - control.ratio
    point = point_value(center)
    if point is None:
        return SwitchbackMetricFit(reason="numeric_range")
    guard = denominator_guard(point, _denominator_arms(series, weights, levels), alpha)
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
    """Forecast-adjusted difference, with one forecast slope per arm shared by all series.

    Series are weighted by their share of retained windows. A slope of each series' own
    would leave a bias that more series do not shrink.
    """
    if not (len(arms) == len(outcomes) == len(forecasts)):
        _raise(
            "estimation.switchback.window_alignment",
            lengths=(len(arms), len(outcomes), len(forecasts)),
        )
    treated: list[list[_Window]] = []
    control: list[list[_Window]] = []
    for flags, ys, fs in zip(arms, outcomes, forecasts, strict=True):
        if not (len(flags) == len(ys) == len(fs)):
            _raise(
                "estimation.switchback.window_alignment",
                lengths=(len(flags), len(ys), len(fs)),
            )
        rows = [(t, (Fraction(f), Fraction(y))) for t, y, f in zip(flags, ys, fs, strict=True)]
        treated.append([row for t, row in rows if t])
        control.append([row for t, row in rows if not t])
    # Each arm spends one residual dof on its slope, so a lone series needs a third window.
    fewest = 3 if len(arms) == 1 else 2
    if not arms or any(min(len(t), len(c)) < fewest for t, c in zip(treated, control, strict=True)):
        return SwitchbackMetricFit(reason="insufficient_replicates")

    counts = [len(flags) for flags in arms]
    total = sum(counts)
    weights = [Fraction(count, total) for count in counts]
    anchors = [
        sum((f for f, _ in t + c), Fraction(0)) / count
        for t, c, count in zip(treated, control, counts, strict=True)
    ]
    treated_fit = _shared_slope_level(treated, weights, anchors)
    control_fit = _shared_slope_level(control, weights, anchors)
    if treated_fit is None or control_fit is None:
        return SwitchbackMetricFit(reason="rank_deficient")
    center = treated_fit[0] - control_fit[0]
    point = point_value(center)
    if point is None:
        return SwitchbackMetricFit(reason="numeric_range")
    if treated_fit[1] is None or control_fit[1] is None:
        return SwitchbackMetricFit(point=point, reason="high_leverage", center=center)
    terms = treated_fit[1] + control_fit[1]
    variance = _variance(terms)
    if not variance:
        return SwitchbackMetricFit(point=point, reason="zero_spread", center=center)
    return with_variance(point, center, variance, _dof(terms))


def _rounded(value: Fraction) -> Fraction:
    """`value` to 128 significant bits, far below the binary64 resolution of a reported result.

    HC2 terms have unrelated denominators, so their exact sum grows with every window.
    """
    scale = Fraction(2) ** (128 - value.numerator.bit_length() + value.denominator.bit_length())
    return round(value * scale) / scale


def _shared_slope_level(
    series: Sequence[Sequence[_Window]],
    weights: Sequence[Fraction],
    anchors: Sequence[Fraction],
) -> tuple[Fraction, list[_Term] | None] | None:
    """One arm's weighted level at each series' mean forecast, with its HC2 variance terms.

    The fit is y on series intercepts and one forecast slope. Returns None when the forecast
    never varies within a series; the terms are None when a window has leverage 1, where HC2
    is undefined.
    """
    centered: list[tuple[int, list[_Window]]] = []
    level = gap = sxx = sxy = Fraction(0)
    for rows, w, anchor in zip(series, weights, anchors, strict=True):
        n = len(rows)
        f_mean = sum((f for f, _ in rows), Fraction(0)) / n
        y_mean = sum((y for _, y in rows), Fraction(0)) / n
        deviations = [(f - f_mean, y - y_mean) for f, y in rows]
        level += w * y_mean
        gap += w * (f_mean - anchor)
        sxx += sum((x * x for x, _ in deviations), Fraction(0))
        sxy += sum((x * e for x, e in deviations), Fraction(0))
        centered.append((n, deviations))
    if not sxx:
        return None
    slope = sxy / sxx
    level -= slope * gap
    tilt = gap / sxx
    terms: list[_Term] = []
    for (n, deviations), w in zip(centered, weights, strict=True):
        variance = Fraction(0)
        for x, e in deviations:
            slack = 1 - Fraction(1, n) - x * x / sxx
            if not slack:
                return level, None
            influence = (w / n - tilt * x) * (e - slope * x)
            variance += _rounded(influence * influence / slack)
        # The slope's one degree of freedom is shared equally by the series.
        terms.append((Fraction(1), variance, n - 1 - Fraction(1, len(series))))
    return level, terms
