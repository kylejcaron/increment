"""The estimators: one metric and treatment arm of a Panel against control (§2, §3).

Every sum is of exact whole numbers, and an estimate is rounded once, at its end. Floats were
rounded before that: a spread that this explains is none (`Exact.least`).
"""

import math
from collections.abc import Sequence
from dataclasses import replace
from fractions import Fraction
from typing import NamedTuple

import numpy as np

from increment.errors import refuse
from increment.numerics import nearest, root
from increment.switchback.numeric import Exact
from increment.switchback.schedule import kept, unsupported_positions
from increment.switchback.types import Control, Panel, PeriodValues, SwitchbackEstimate

ZERO = Fraction(0)
METHODS = {
    "units": "switchback_unit_t",
    "blocks": "switchback_block_t",
    "windows": "switchback_window_welch_t",
    "ratio": "switchback_ratio_t",
    "forecast": "switchback_forecast_t",
}


def estimate(panel: Panel, measure: PeriodValues, arm: str) -> SwitchbackEstimate:
    """The effect of one arm on one metric, or the reason there is none (§5)."""
    law, adjusts = panel.law, measure.kind == "ratio" or measure.covariate is not None
    known = SwitchbackEstimate(method_of(panel, measure), adjusts=adjusts)
    if not measure.reads(arm, law.control):
        return _without(known, "unobserved_response")
    if law.coin and not kept(panel, arm).any():
        return _without(known, "too_few_windows")
    if not law.coin and len(law.treatments) > 1 and unsupported_positions(panel, arm):
        return _without(known, "missing_position_support")
    in_pair = panel.holds(arm) | panel.holds(law.control)
    if measure.covariate and (measure.unforecast & in_pair).any():
        return _without(known, "missing_forecast")
    try:
        if law.coin:
            return _windows(known, panel, measure, arm)
        top, bottom, unit = _levels(panel, arm, measure.outcome)
        if measure.kind == "ratio":
            below = _levels(panel, arm, measure.denominator)
            return _ratio(
                known, (top, bottom), below, unit, _near(measure.outcome, measure.denominator)
            )
        if measure.covariate:
            forecast = _levels(panel, arm, measure.forecast)
            return _jackknife(known, (top, bottom), forecast[:2], unit, measure.outcome)
        return _difference(known, top, bottom, unit, measure.outcome)
    except OverflowError:
        reason = "a total, an effect or its spread is past what a floating-point number can hold"
        route = f"data with {measure.name!r} divided by a power of ten"
        refuse("not_representable", field="metrics", value=measure.name, route=route, reason=reason)


def method_of(panel: Panel, measure: PeriodValues) -> str:
    """The word for how a metric is estimated under the law."""
    if panel.law.coin:
        return METHODS["windows"]
    if measure.kind == "ratio":
        return METHODS["ratio"]
    if measure.covariate:
        return METHODS["forecast"]
    return METHODS["blocks" if panel.law.shared else "units"]


def _without(
    known: SwitchbackEstimate, reason: str, point: float | None = None
) -> SwitchbackEstimate:
    """No test, and no point either unless one is given."""
    return SwitchbackEstimate(known.method, point, reason=reason, adjusts=known.adjusts)


# Independent units, or blocks of a shared schedule


def _levels(panel: Panel, arm: str, grid: Exact) -> tuple[np.ndarray, np.ndarray, Fraction]:
    """The treated and the control level of each replicate, as whole numbers of one unit (§3)."""
    law, axis = panel.law, 0 if panel.law.shared else 1
    count = grid.values.shape[axis]
    treated, control = (
        np.where(panel.holds(name), grid.values, 0).sum(axis=2) for name in (arm, law.control)
    )
    if not law.paired:
        periods = law.treated_periods[arm]
        unit = grid.unit / (periods * law.controls * count)
        return treated.sum(axis=axis) * law.controls, control.sum(axis=axis) * periods, unit
    # A cycle is weighted by one over twice the chance of its order: n/d is the chance of control
    # first, so over the common unit d / (2n(d - n)) the weights are d - n and n.
    chance = Fraction(law.probability_ct)
    first, second = chance.numerator, chance.denominator - chance.numerator
    weights = np.array([second, first], object)[panel.arms[:, :, 0]]
    unit = grid.unit * chance.denominator / (2 * first * second * count)
    return (treated * weights).sum(axis=axis), (control * weights).sum(axis=axis), unit


class Replicates(NamedTuple):
    """What a pilot shows of one arm against control, one entry per independent unit or block."""

    contrasts: list[Fraction]  # treated level less control level
    weights: list[float]  # mean inverse-probability weight of its orders; 1 for a fixed count
    controls: list[Fraction]  # control level


def replicates(panel: Panel, measure: PeriodValues, arm: str) -> Replicates:
    """The replicates of paired orders or of a fixed count: what sizing plans from (§2.1)."""
    top, bottom, unit = _levels(panel, arm, measure.outcome)
    weights = [1.0] * len(top)
    if panel.law.paired:
        chance, axis = panel.law.probability_ct, 0 if panel.law.shared else 1
        each = np.where(panel.arms[:, :, 0] == 0, 1 / (2 * chance), 1 / (2 * (1 - chance)))
        weights = [math.fsum(row) / len(row) for row in np.moveaxis(each, axis, 1).tolist()]
    return Replicates(
        Exact(top - bottom, unit).fractions(), weights, Exact(bottom, unit).fractions()
    )


def _difference(
    known: SwitchbackEstimate, top: np.ndarray, bottom: np.ndarray, unit: Fraction, held: Exact
) -> SwitchbackEstimate:
    """The mean contrast of the replicates and its Student-t error (§2.1)."""
    contrasts, n = top - bottom, len(top)
    total = int(contrasts.sum())
    spread = n * int((contrasts * contrasts).sum()) - total * total
    centre = unit * Fraction(total, n)
    point = float(centre)
    if n < 2:
        return _without(known, "too_few_repeats", point)
    variance = unit * unit * Fraction(spread, n * n * (n - 1))
    if variance <= held.least(unit**2 * (_square(top) + _square(bottom))) / n:
        variance = ZERO
    se = root(variance) if variance else 0.0
    if se is None:
        raise OverflowError
    reason = None if variance else "zero_variance"
    control = _control(contrasts, bottom, unit, held)
    if not variance:
        control = control._replace(var_effect=ZERO, covariance=ZERO)
    return SwitchbackEstimate(known.method, point, centre, se, float(n - 1), reason, control)


def _near(y: Exact, d: Exact) -> Exact:
    """A ratio's numerators, rounded as the coarser of its columns was."""
    return replace(y, coarse=max(y.coarse, d.coarse))


def _square(values: np.ndarray) -> Fraction:
    """The mean square of whole numbers. Each is rounded in proportion to its own size, so a few
    large ones decide how much rounding leaves."""
    return Fraction(int((values * values).sum()), values.size)


def _control(contrasts: np.ndarray, levels: np.ndarray, unit: Fraction, held: Exact) -> Control:
    """Control's level and its moments with the effect, exact: with two replicates the lift's set
    is singular, and rounding would decide what it reads (§4.5)."""
    n, total, below = len(levels), int(contrasts.sum()), int(levels.sum())
    each = unit * unit / (n * n * (n - 1))
    effect = n * int((contrasts * contrasts).sum()) - total * total
    level = n * int((levels * levels).sum()) - below * below
    both = n * int((contrasts * levels).sum()) - total * below
    if each * level <= held.least(unit**2 * _square(levels)) / n:
        level = both = 0
    return Control(
        unit * Fraction(below, n), float(n - 1), *(each * m for m in (effect, level, both))
    )


Arms = tuple[np.ndarray, np.ndarray]


def _ratio(
    known: SwitchbackEstimate, tops: Arms, bottoms: tuple, unit: Fraction, held: Exact
) -> SwitchbackEstimate:
    """The difference of two ratios of totals, by the linearised error of each replicate (§3.1)."""
    n, scale = len(tops[0]), unit / bottoms[2]
    totals = [
        (int(top.sum()), int(bottom.sum())) for top, bottom in zip(tops, bottoms, strict=False)
    ]
    (y1, d1), (y0, d0) = totals
    if not d1 or not d0:
        return _without(known, "zero_denominator")
    centre = scale * (Fraction(y1, d1) - Fraction(y0, d0))
    point = nearest(centre)
    if point is None:
        return _without(known, "not_representable")
    if n < 2:
        return _without(known, "too_few_repeats", point)
    weak = []
    for name, below, (_, total) in zip(("treatment", "control"), bottoms, totals, strict=False):
        off = n * below - total
        weak.append((name, Fraction(int((off * off).sum()), n * (n - 1) * total**2), float(n - 1)))
    treated = (tops[0] * d1 - y1 * bottoms[0]) * d0**2
    paired = treated - (tops[1] * d0 - y0 * bottoms[1]) * d1**2
    variance = scale**2 * Fraction(n * int((paired * paired).sum()), (n - 1) * (d1 * d0) ** 4)
    # What is left of a numerator and of the rate times its denominator, which is as large.
    size = sum(_square(top) / Fraction(d, n) ** 2 for top, d in zip(tops, (d1, d0), strict=True))
    least = held.least(4 * scale**2 * size) / n
    return _tested(known, centre, variance, float(n - 1), least, denominators=tuple(weak))


def _tested(
    known: SwitchbackEstimate,
    centre: Fraction,
    variance: Fraction,
    df: float,
    least: Fraction,
    control: Control | None = None,
    denominators: tuple = (),
) -> SwitchbackEstimate:
    """A point with its exact variance, none up to `least`; without one, or past the floats, the
    point alone.
    """
    point = nearest(centre)
    if point is None:
        return _without(known, "not_representable")
    if variance <= least:
        variance = ZERO
        control = control and control._replace(var_effect=ZERO, covariance=ZERO)
    se = root(variance) if variance else 0.0
    reason = "not_representable" if se is None else None if se else "zero_variance"
    return SwitchbackEstimate(
        known.method, point, centre, se, df, reason, control, denominators, known.adjusts
    )


def _jackknife(
    known: SwitchbackEstimate, outcomes: Arms, forecasts: Arms, unit: Fraction, held: Exact
) -> SwitchbackEstimate:
    """The intercept of outcome contrasts on forecast contrasts, delete-one jackknife (§3.2), from
    both levels of each.
    """
    outcome, forecast = ((one - other).tolist() for one, other in (outcomes, forecasts))
    n = len(outcome)
    if n < 2:
        return _without(known, "too_few_repeats")
    sx, sy = sum(forecast), sum(outcome)
    sxx, sxy = math.sumprod(forecast, forecast), math.sumprod(forecast, outcome)
    determinant = n * sxx - sx * sx
    if not determinant:
        return _without(known, "constant_covariate")
    centre = unit * Fraction(sxx * sy - sx * sxy, determinant)
    point = nearest(centre)
    if point is None:
        return _without(known, "not_representable")
    if n == 2:
        return _without(known, "too_few_repeats", point)
    deleted, pulls = [], []
    for x, y in zip(forecast, outcome, strict=True):
        without = (n - 1) * (sxx - x * x) - (sx - x) ** 2
        if not without:
            return _without(known, "high_leverage", point)
        deleted.append(Fraction((sxx - x * x) * (sy - y) - (sx - x) * (sxy - x * y), without))
        pulls.append(Fraction(sxx - sx * x, without))  # by how much a unit's own error moves it
    low, span = min(deleted), max(deleted) - min(deleted)
    slope = Fraction(n * sxy - sx * sy, determinant)
    squares, explained = (sum(one * one for one in pair) for pair in (outcomes, forecasts))
    sizes = zip(pulls, squares.tolist(), explained.tolist(), strict=True)
    left = sum((by * by * (y + slope * slope * x) for by, y, x in sizes), ZERO)
    least = held.least(2 * unit * unit * left)
    if not span:
        return _without(known, "zero_variance", point)
    scaled = [float((value - low) / span) for value in deleted]
    mean = math.fsum(scaled) / n
    around = Fraction(math.fsum((value - mean) ** 2 for value in scaled))
    variance = around * Fraction(n - 1, n) * (span * unit) ** 2
    return _tested(known, centre, variance, float(n - 2), least)


# Windows, each with an arm of its own


class Series(NamedTuple):
    """The windows of one kept unit, or of the roster's mean when the schedule is shared."""

    weight: Fraction  # its share of all the pair's windows
    n: tuple[int, int]  # windows of the treatment and of control


def _pair(panel: Panel, arm: str) -> tuple[Arms, list[Series]]:
    """Which windows of each series are treated and which control, and the series' weights."""
    rows = kept(panel, arm)
    if panel.law.shared:
        rows = np.arange(len(rows)) == 0
    marks = panel.holds(arm)[rows, :, 0], panel.holds(panel.law.control)[rows, :, 0]
    sizes = list(zip(*(mark.sum(axis=1).tolist() for mark in marks), strict=True))
    total = sum(map(sum, sizes))
    return marks, [Series(Fraction(sum(n), total), n) for n in sizes]


def _series(panel: Panel, arm: str, grid: Exact) -> Exact:
    """The windows' values by series: a kept unit's own, or the roster's mean."""
    if panel.law.shared:
        mean = grid.values[:, :, 0].sum(axis=0)[None, :]
        return replace(grid, values=mean, unit=grid.unit / len(panel.units))
    return replace(grid, values=grid.values[kept(panel, arm), :, 0])


def _windows(
    known: SwitchbackEstimate, panel: Panel, measure: PeriodValues, arm: str
) -> SwitchbackEstimate:
    """A per-window metric on the windows of one pair (§2.4, §2.5, §3.3, §3.4)."""
    marks, series = _pair(panel, arm)
    outcome = _series(panel, arm, measure.outcome)
    if measure.covariate:
        return _adjusted_windows(
            known, marks, series, outcome, _series(panel, arm, measure.forecast)
        )
    if measure.kind == "ratio":
        below = _series(panel, arm, measure.denominator)
        return _window_ratio(known, marks, series, _near(outcome, below), below)
    return _window_difference(known, marks, series, outcome)


def _sums(marks: np.ndarray, one: np.ndarray, other: np.ndarray | int = 1) -> list[int]:
    """By series, the sum over the marked windows of a column, or of the product of two."""
    return np.where(marks, one * other, 0).sum(axis=1).tolist()


def _spreads(marks: np.ndarray, one: np.ndarray, other: np.ndarray) -> list[int]:
    """By series, n times the centred cross sum of two columns over its n marked windows."""
    parts = _sums(marks, one, other), _sums(marks, one), _sums(marks, other)
    counts = marks.sum(axis=1).tolist()
    return [n * both - a * b for n, both, a, b in zip(counts, *parts, strict=True)]


def _satterthwaite(terms: Sequence[tuple[Fraction, Fraction, Fraction]]) -> tuple[Fraction, float]:
    """The variance of weighted independent means and its degrees of freedom (0 if none)."""
    each = [(w * w * v, dof) for w, v, dof in terms]
    variance = sum((v for v, _ in each), ZERO)
    spent = sum((v * v / dof for v, dof in each), ZERO)
    return variance, float(variance * variance / spent) if variance else 0.0


def _window_difference(
    known: SwitchbackEstimate, marks: Arms, series: list[Series], y: Exact
) -> SwitchbackEstimate:
    """The difference of arm means weighted by windows, with Welch's error (§2.5)."""
    levels, terms, by_arm, least = [], [], [], ZERO
    for side, mark in enumerate(marks):
        least += _least(series, side, mark, y, y.unit)
        sums, spreads = _sums(mark, y.values), _spreads(mark, y.values, y.values)
        levels.append(
            sum(
                (s.weight * Fraction(t, s.n[side]) for s, t in zip(series, sums, strict=True)), ZERO
            )
        )
        by_arm.append(
            [
                (s.weight, Fraction(m2, s.n[side] ** 2 * (s.n[side] - 1)), s.n[side] - 1)
                for s, m2 in zip(series, spreads, strict=True)
            ]
        )
        terms += by_arm[-1]
    variance, df = _satterthwaite(terms)
    square, control_variance = y.unit**2, _satterthwaite(by_arm[1])[0]
    centre = y.unit * (levels[0] - levels[1])
    moments = Control(
        y.unit * levels[1],
        df or None,
        square * variance,
        square * control_variance,
        -square * control_variance,
    )
    return _tested(known, centre, square * variance, df or None, least, moments)


def _least(
    series: Sequence[Series], side: int, mark: np.ndarray, y: Exact, unit: Fraction
) -> Fraction:
    """The variance of an arm's weighted mean of windows that rounding explains."""
    squares = _sums(mark, y.values, y.values)
    parts = [(s.weight * unit / s.n[side], total) for s, total in zip(series, squares, strict=True)]
    return sum((y.least(by * by * total) for by, total in parts), ZERO)


def window_spreads(
    panel: Panel, measure: PeriodValues, arm: str
) -> tuple[list[tuple[int, Fraction]], list[tuple[int, Fraction]]]:
    """By arm, treated first, the windows and their variance in each kept series (§1.4 of sizing).

    A ratio's values are (y - R d) / D, with R and D weighted as the analysis weights them.
    """
    marks, series = _pair(panel, arm)
    y = _series(panel, arm, measure.outcome)
    found = []
    for side, mark in enumerate(marks):
        values, square = y.values, y.unit**2
        if measure.kind == "ratio":
            d = _series(panel, arm, measure.denominator)
            y = _near(y, d)
            level, below = (_level(series, side, _sums(mark, one)) for one in (y.values, d.values))
            if not below:
                arms = (arm, panel.law.control)
                reason, route = f"its mean in {arms[side]!r} is zero", "data where it is not"
                name = measure.name
                refuse("unsupported", field="metric", value=name, route=route, reason=reason)
            rate = level / below
            values = y.values * rate.denominator - rate.numerator * d.values
            square = (y.unit / (d.unit * below * rate.denominator)) ** 2
        spreads = _spreads(mark, values, values)
        # Of a ratio, the values are what is left of two products as large as this.
        squares = _sums(mark, y.values, y.values)
        size = (2 * y.unit / (d.unit * below)) ** 2 if measure.kind == "ratio" else y.unit**2
        spreads = [
            0 if square * Fraction(m2, n - 1) <= y.least(size * total) else m2
            for m2, total, n in zip(spreads, squares, (s.n[side] for s in series), strict=True)
        ]
        found.append(
            [
                (s.n[side], square * Fraction(m2, s.n[side] * (s.n[side] - 1)))
                for s, m2 in zip(series, spreads, strict=True)
            ]
        )
    return found[0], found[1]


def _level(series: list[Series], side: int, sums: list[int]) -> Fraction:
    """The mean of an arm over its series, weighted by their windows."""
    return sum((s.weight * Fraction(t, s.n[side]) for s, t in zip(series, sums, strict=True)), ZERO)


def _window_ratio(
    known: SwitchbackEstimate, marks: Arms, series: list[Series], y: Exact, d: Exact
) -> SwitchbackEstimate:
    """The difference of arm ratios of weighted means (§3.3)."""
    scale, rates, weak, terms, least = y.unit / d.unit, [], [], [], ZERO
    for side, (name, mark) in enumerate(zip(("treatment", "control"), marks, strict=True)):
        level, below = (_level(series, side, _sums(mark, one.values)) for one in (y, d))
        if not below:
            return _without(known, "zero_denominator")
        rate = level / below
        least += _least(series, side, mark, y, 2 * abs(scale / below))
        # By series: n - 1, the variance of its mean denominator and of its mean residual.
        off = y.values * rate.denominator - rate.numerator * d.values
        parts = zip(_spreads(mark, d.values, d.values), _spreads(mark, off, off), strict=True)
        relative = []
        for s, (m_dd, m_rr) in zip(series, parts, strict=True):
            n = s.n[side]
            over = n * n * (n - 1) * below**2
            relative.append((s.weight, m_dd / over, n - 1))
            terms.append((s.weight, m_rr / (over * rate.denominator**2), n - 1))
        rates.append(rate)
        weak.append((name, *_satterthwaite(relative)))
    variance, df = _satterthwaite(terms)
    centre = scale * (rates[0] - rates[1])
    return _tested(known, centre, scale**2 * variance, df or None, least, denominators=tuple(weak))


def _adjusted_windows(
    known: SwitchbackEstimate, marks: Arms, series: list[Series], y: Exact, f: Exact
) -> SwitchbackEstimate:
    """A forecast-adjusted difference: one slope per arm, heteroscedastic errors (§3.4)."""
    if len(series) == 1 and min(series[0].n) < 3:
        return _without(known, "too_few_repeats")  # a lone series needs three windows per arm
    both = [sum(pair) for pair in zip(*(_sums(mark, f.values) for mark in marks), strict=True)]
    anchors = [Fraction(total, sum(s.n)) for s, total in zip(series, both, strict=True)]
    levels, terms, high, least = [], [], False, ZERO
    for side, mark in enumerate(marks):
        fitted = _adjusted_arm(mark, series, side, anchors, y.values, f.values)
        if fitted is None:
            return _without(known, "constant_covariate")
        level, variances = fitted
        levels.append(level)
        # What the forecast explains is about as large as the outcome's own spread, or its level.
        least += _least(series, side, mark, y, 2 * y.unit)
        high = high or variances is None
        terms += variances or []
    centre = y.unit * (levels[0] - levels[1])
    if high:
        point = nearest(centre)
        return _without(known, "not_representable" if point is None else "high_leverage", point)
    variance, df = _satterthwaite(terms)
    return _tested(known, centre, y.unit**2 * variance, df or None, least)


def _adjusted_arm(
    mark: np.ndarray,
    series: list[Series],
    side: int,
    anchors: list[Fraction],
    y: np.ndarray,
    f: np.ndarray,
) -> tuple[Fraction, list[tuple[Fraction, Fraction, Fraction]] | None] | None:
    """One arm's level at each series' mean forecast, and its variance by series.

    None when the forecast never varies within a series; no variances when one window alone fixes
    its own fitted value.
    """
    sizes = [s.n[side] for s in series]
    squares, products = _spreads(mark, f, f), _spreads(mark, f, y)
    sxx = sum(map(Fraction, squares, sizes), ZERO)
    if not sxx:
        return None
    slope = sum(map(Fraction, products, sizes), ZERO) / sxx
    means = [list(map(Fraction, _sums(mark, one), sizes)) for one in (f, y)]
    gap = sum((s.weight * (m - a) for s, m, a in zip(series, means[0], anchors, strict=True)), ZERO)
    level = sum((s.weight * m for s, m in zip(series, means[1], strict=True)), ZERO) - slope * gap
    p, q = slope.numerator, slope.denominator
    found = []
    for row, s, n in zip(range(len(series)), series, sizes, strict=True):
        x, e = (n * one[row][mark[row]] for one in (f, y))
        x, e = x - int(x.sum()) // n, e - int(e.sum()) // n  # n times each centred value
        # The level is a sum of outcomes weighted by w/n - x gap/sxx; each window adds the square
        # of its weight and residual over one minus its leverage 1/n + x²/sxx.
        weight, tilt = s.weight / n, gap / (n * sxx)
        over = math.lcm(weight.denominator, tilt.denominator)
        a, b = int(weight * over), int(tilt * over)
        free = n * (n - 1) * sxx.numerator - sxx.denominator * x * x  # n² sxx (1 - leverage)
        if not free.all():
            return level, None
        top = ((a - b * x) * (q * e - p * x)) ** 2 * sxx.numerator
        total = math.fsum(top / (free * (over * q) ** 2))
        found.append((Fraction(1), Fraction(total), n - 1 - Fraction(1, len(series))))
    return level, found
