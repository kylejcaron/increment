"""The estimators: one control-treatment pair of a Panel and a Procedure give a Fit (§2, §3)."""

import math
from collections.abc import Sequence
from fractions import Fraction

from incr.switchback.numeric import (
    down,
    nearest,
    root,
    root_up,
    split_refusal_bound,
    t_quantile,
    up,
)
from incr.switchback.schedule import kept, unsupported_positions
from incr.switchback.types import Fit, Grid, Measure, Panel, Procedure, refuse

ZERO = Fraction(0)
Series = tuple[list[bool], list[Fraction], list[Fraction] | None, list[Fraction] | None]


def fit(panel: Panel, measure: Measure, arm: str, procedure: Procedure) -> Fit:
    """Estimate one metric for one treatment arm against control."""
    law = panel.law
    several = len(law.treatments) > 1
    lost = {name: gap for name, gap in measure.unobserved.items() if name in (law.control, arm)}
    if lost:
        # The arm named: of several arms the control if unmeasured; else the first key's arm.
        first = min(lost, key=lambda name: lost[name][1])
        named = law.control if several and law.control in lost else first
        slope = 1.0 if several and law.scheme == "fixed_count" else None
        side = "control" if named == law.control else "treatment"
        return Fit(reason="unobserved_response", arm=side, mean_slope=slope)
    if law.scheme == "bernoulli_window":
        return _window(panel, measure, arm, procedure.alpha)
    if several and unsupported_positions(panel, arm):
        return Fit(reason="missing_position_support", mean_slope=1.0)
    if measure.kind == "ratio":
        tops, bottoms = (_levels(panel, arm, g) for g in (measure.outcome, measure.denominator))
        rows = [(yt, dt, yc, dc) for (yt, yc), (dt, dc) in zip(tops, bottoms, strict=True)]
        return _ratio(rows, procedure.alpha)
    if measure.forecast is not None:
        in_pair = (
            cell
            for unit, labels in zip(measure.forecast, panel.labels, strict=True)
            for cycle, names in zip(unit, labels, strict=True)
            for cell, name in zip(cycle, names, strict=True)
            if name in (arm, law.control)
        )
        if any(cell is None for cell in in_pair):
            return Fit(reason="missing_forecast")
        outcome = [t - c for t, c in _levels(panel, arm, measure.outcome)]
        forecast = [t - c for t, c in _levels(panel, arm, measure.forecast)]
        return _jackknife(outcome, forecast)
    if law.scheme == "fixed_count":
        return _fixed(panel, arm, measure)
    if procedure.variance_bound is not None:
        return _envelope(panel, arm, measure, procedure)
    return _paired(panel, arm, measure)[0]


def _overflow(measure: Measure, what: str) -> None:
    refuse(
        "overflow",
        field=measure.name,
        value=what,
        reason=f"{what} of this metric cannot be held as a finite number",
        route="rescale the outcome column",
    )


def _levels(panel: Panel, arm: str, grid: Grid) -> list[tuple[Fraction, Fraction]]:
    """The exact treated and control level of one column for each replicate (§3)."""
    law, units, cycles = panel.law, len(panel.units), panel.cycles
    share = Fraction(1, units if law.shared else cycles)
    if law.scheme == "fixed_count":
        controls = law.periods - sum(law.treated_periods.values())
        fixed = (share / law.treated_periods[arm], share / controls)
    else:
        chance = Fraction(law.probability_ct)
        by_order = (share / (2 * chance), share / (2 * (1 - chance)))
    totals = [[ZERO, ZERO] for _ in range(cycles if law.shared else units)]
    for u, unit in enumerate(panel.labels):
        for c, names in enumerate(unit):
            if law.scheme == "fixed_count":
                treated, control = fixed
            else:
                treated = control = by_order[names[0] != law.control]
            level = totals[c if law.shared else u]
            for name, value in zip(names, grid[u][c], strict=True):
                if name == arm:
                    level[0] += treated * value
                elif name == law.control:
                    level[1] += control * value
    return [(treated, control) for treated, control in totals]


def _centred(values: Sequence[float]) -> tuple[float, float, float]:
    """The first value, the mean offset from it and the centred sum of squares, by fsum."""
    offsets = [value - values[0] for value in values]
    mean = math.fsum(offsets) / len(values)
    return values[0], mean, math.fsum((offset - mean) ** 2 for offset in offsets)


def _control(deltas: Sequence[float], levels: Sequence[Fraction], m2: float) -> tuple | None:
    """Control level and replicate moments for the lift, or None when not representable (§4.5)."""
    n = len(deltas)
    try:
        controls = [float(level) for level in levels]
        first, mean, m2_control = _centred(controls)
        _, mean_delta, _ = _centred(deltas)
        cross = math.fsum(
            (d - deltas[0] - mean_delta) * (c - first - mean)
            for d, c in zip(deltas, controls, strict=True)
        )
        level = math.fsum((first, mean))
    except (OverflowError, ValueError):
        return None
    if not all(map(math.isfinite, (level, m2_control, cross))):
        return None
    pairs = n * (n - 1)
    variances = (Fraction(m2) / pairs, Fraction(m2_control) / pairs, Fraction(cross) / pairs)
    return level, float(n - 1), *variances


def _paired(panel: Panel, arm: str, measure: Measure) -> tuple[Fit, Fraction]:
    """A paired-order mean or conversion (§2.1), with the exact total of the replicates."""
    law = panel.law
    try:
        for unit, labels in zip(measure.outcome, panel.labels, strict=True):
            for (first, second), names in zip(unit, labels, strict=True):
                weight = law.probability_ct if names[0] == law.control else 1 - law.probability_ct
                contrast = (float(second) - float(first)) / (2 * weight)
                if not (law.shared or math.isfinite(contrast)):
                    raise OverflowError
        levels = _levels(panel, arm, measure.outcome)
        deltas = [float(t - c) for t, c in levels]
        first, mean, m2 = _centred(deltas)
        point = math.fsum((first, mean))
    except (OverflowError, ValueError):
        _overflow(measure, "a period total or contrast")
    if not all(map(math.isfinite, (point, m2))):
        _overflow(measure, "the spread of the contrasts")
    n, slope = len(deltas), None
    if not law.shared:
        weights = (1.0 / (2.0 * law.probability_ct), 1.0 / (2.0 * (1.0 - law.probability_ct)))
        slopes = [
            math.fsum(weights[names[0] != law.control] for names in unit) / panel.cycles
            for unit in panel.labels
        ]
        slope = float(sum(map(Fraction, slopes), ZERO) / n)
    se = math.sqrt(m2) / math.sqrt(n - 1) / math.sqrt(n) if n > 1 else None
    made = Fit(
        point=point,
        se=se,
        dof=float(n - 1) if n > 1 else None,
        reason="zero_standard_error" if se == 0.0 else None,
        control=_control(deltas, [c for _, c in levels], m2) if n > 1 else None,
        mean_slope=slope,
    )
    return made, sum((t - c for t, c in levels), ZERO)


def _fixed(panel: Panel, arm: str, measure: Measure) -> Fit:
    """A fixed-count mean or conversion: exact mean and spread, rounded once (§2.1)."""
    levels = _levels(panel, arm, measure.outcome)
    contrasts = [t - c for t, c in levels]
    n = len(contrasts)
    centre = sum(contrasts, ZERO) / n
    spread = sum(((x - centre) ** 2 for x in contrasts), ZERO)
    try:
        point, m2 = float(centre), float(spread)
        deltas = [float(x) for x in contrasts]
    except OverflowError:
        _overflow(measure, "the contrast or its spread")
    if spread and not m2:
        _overflow(measure, "the spread of the contrasts")
    se = math.sqrt(m2) / math.sqrt(n - 1) / math.sqrt(n)
    return Fit(
        point=point,
        centre=centre,
        se=se,
        dof=float(n - 1),
        reason="zero_standard_error" if se == 0.0 else None,
        control=_control(deltas, [c for _, c in levels], m2),
        mean_slope=1.0,
    )


def _envelope(panel: Panel, arm: str, measure: Measure, procedure: Procedure) -> Fit:
    """The variance-envelope reference of an independent-order mean (§4.6)."""
    law, alternative = panel.law, procedure.alternative
    described, total = _paired(panel, arm, measure)
    units, cycles = len(panel.units), len(panel.units) * panel.cycles
    ct = sum(names[0] == law.control for unit in panel.labels for names in unit)
    refusal = split_refusal_bound(cycles, law.probability_ct)
    effective = down(max(ZERO, Fraction(procedure.alpha) - Fraction(refusal)))
    if not effective:
        refuse(
            "reference",
            field="alpha",
            value=procedure.alpha,
            reason="the chance of refusing the realized split uses up the whole level",
            route="use more unit-cycles, a larger alpha or the default reference",
        )
    bound = Fraction(procedure.variance_bound) / units
    squared = bound / Fraction(effective)
    squared = squared * (1 - Fraction(effective)) if alternative != "two-sided" else squared
    chance = Fraction(law.probability_ct)
    slope = (ct / (2 * chance) + (cycles - ct) / (2 * (1 - chance))) / cycles
    centre = total / units
    residual = centre - Fraction(procedure.null_abs) * slope
    favourable = -residual if alternative == "less" else residual
    if residual == 0 or (alternative != "two-sided" and favourable <= 0):
        tail = Fraction(1)
    elif alternative == "two-sided":
        tail = min(Fraction(1), bound / residual**2)
    else:
        tail = bound / (bound + residual**2)
    try:
        cutoff = root_up(squared)
        lower = None if alternative == "less" else down((centre - Fraction(cutoff)) / slope)
        upper = None if alternative == "greater" else up((centre + Fraction(cutoff)) / slope)
        point = float(centre)
    except OverflowError:
        _overflow(measure, "an envelope bound")
    return Fit(
        point=point,
        se=described.se,
        mean_slope=float(slope),
        lb=lower,
        ub=upper,
        p_value=up(min(Fraction(1), tail + Fraction(refusal))),
        side="greater" if residual > 0 else "less" if residual < 0 else "split",
        effective_alpha=effective,
        refusal_probability_upper=refusal,
        residual_cutoff=cutoff,
    )


def _with_variance(
    point: float, centre: Fraction, variance: Fraction, dof: float, control: tuple | None = None
) -> Fit:
    """A fitted point with its exact variance; a zero variance leaves the point only."""
    if not variance:
        return Fit(point=point, centre=centre, reason="zero_spread")
    se = root(variance)
    if se is None:
        return Fit(point=point, reason="numeric_range", control=control)
    return Fit(point=point, centre=centre, se=se, dof=dof, control=control)


def _weak(point: float, arms: Sequence[tuple[str, Fraction, float]], alpha: float) -> Fit | None:
    """The first arm whose mean denominator its own t interval cannot separate from zero."""
    for name, relative, dof in arms:
        if not relative:
            continue
        try:
            quantile = Fraction(t_quantile(alpha / 2, dof))
        except ArithmeticError:
            return Fit(point=point, reason="numeric_range", arm=name)
        if quantile**2 * relative >= 1:
            return Fit(point=point, reason="weak_denominator", arm=name)
    return None


def _ratio(rows: Sequence[tuple[Fraction, ...]], alpha: float) -> Fit:
    """The difference of two ratios of totals over replicate rows (YT, DT, YC, DC) (§3.1)."""
    n = len(rows)
    arms = {}
    for name, top, bottom in (("treatment", 0, 1), ("control", 2, 3)):
        tops, bottoms = [row[top] for row in rows], [row[bottom] for row in rows]
        if not sum(bottoms, ZERO):
            return Fit(reason="zero_denominator", arm=name)
        arms[name] = (tops, bottoms, sum(tops, ZERO) / sum(bottoms, ZERO), sum(bottoms, ZERO))
    centre = arms["treatment"][2] - arms["control"][2]
    point = nearest(centre)
    if point is None:
        return Fit(reason="numeric_range")
    if n == 1:
        return Fit(point=point, reason="insufficient_replicates")
    spreads = [
        (name, sum(((n * d - total) ** 2 for d in bottoms), ZERO) / (n * (n - 1) * total**2), n - 1)
        for name, (_, bottoms, _, total) in arms.items()
    ]
    weak = _weak(point, spreads, alpha)
    if weak:
        return weak
    influence = [
        [(y - rate * d) / (total / n) for y, d in zip(tops, bottoms, strict=True)]
        for tops, bottoms, rate, total in arms.values()
    ]
    paired = [t - c for t, c in zip(*influence, strict=True)]
    variance = sum((v * v for v in paired), ZERO) / (n * (n - 1))
    return _with_variance(point, centre, variance, float(n - 1))


def _whole(values: Sequence[Fraction]) -> tuple[list[int], Fraction]:
    """The values as whole numbers times one common rational unit."""
    scale = math.lcm(*(value.denominator for value in values))
    whole = [int(value * scale) for value in values]
    common = math.gcd(*whole) or 1
    return [value // common for value in whole], Fraction(common, scale)


def _jackknife(outcome: Sequence[Fraction], forecast: Sequence[Fraction]) -> Fit:
    """The intercept of outcome contrasts on forecast contrasts, delete-one jackknife (§3.2)."""
    n = len(outcome)
    if n < 2:
        return Fit(reason="insufficient_replicates")
    (x, _), (y, unit) = _whole(forecast), _whole(outcome)
    sx, sy = sum(x), sum(y)
    sxx, sxy = sum(v * v for v in x), sum(a * b for a, b in zip(x, y, strict=True))
    determinant = n * sxx - sx**2
    if not determinant:
        return Fit(reason="rank_deficient")
    centre = unit * Fraction(sxx * sy - sx * sxy, determinant)
    point = nearest(centre)
    if point is None:
        return Fit(reason="numeric_range")
    if n == 2:
        return Fit(point=point, reason="insufficient_replicates")
    deleted = []
    for xi, yi in zip(x, y, strict=True):
        without = (n - 1) * (sxx - xi * xi) - (sx - xi) ** 2
        if not without:
            return Fit(point=point, reason="high_leverage")
        deleted.append(Fraction((sxx - xi * xi) * (sy - yi) - (sx - xi) * (sxy - xi * yi), without))
    low, span = min(deleted), max(deleted) - min(deleted)
    if not span:
        return Fit(point=point, centre=centre, reason="zero_spread")
    scaled = [float((value - low) / span) for value in deleted]
    mean = math.fsum(scaled) / n
    # Squared by multiplication: pow(x, 2) is not correctly rounded on every platform.
    squares = Fraction(math.fsum(offset * offset for offset in (value - mean for value in scaled)))
    variance = squares * Fraction(n - 1, n) * (span * unit) ** 2
    return _with_variance(point, centre, variance, float(n - 2))


def _window(panel: Panel, measure: Measure, arm: str, alpha: float) -> Fit:
    """A per-window metric on the windows of one pair (§2.4, §2.5, §3.3, §3.4)."""
    law, units = panel.law, len(panel.units)
    names = [[cycle[0] for cycle in unit] for unit in panel.labels]
    keeps = kept(panel, arm)
    if not any(keeps):
        return Fit(reason="insufficient_windows_per_arm")
    grids = (measure.outcome, measure.denominator, measure.forecast)
    in_pair = [[c for c, name in enumerate(row) if name in (arm, law.control)] for row in names]
    if measure.forecast is not None and any(
        measure.forecast[u][c][0] is None for u in range(units) for c in in_pair[u]
    ):
        return Fit(reason="missing_forecast")
    series: list[Series] = []
    for u in range(1) if law.shared else [u for u in range(units) if keeps[u]]:
        columns = []
        for grid in grids:
            if grid is None:
                columns.append(None)
            elif law.shared:
                roster = range(units)
                columns.append(
                    [sum((grid[v][c][0] for v in roster), ZERO) / units for c in in_pair[u]]
                )
            else:
                columns.append([grid[u][c][0] for c in in_pair[u]])
        series.append(([names[u][c] == arm for c in in_pair[u]], *columns))
    if measure.forecast is not None:
        return _window_adjusted(series)
    return _window_ratio(series, alpha) if measure.kind == "ratio" else _window_difference(series)


def _moments(values: Sequence[Fraction]) -> tuple[int, Fraction, Fraction]:
    mean = sum(values, ZERO) / len(values)
    return len(values), mean, sum(((value - mean) ** 2 for value in values), ZERO)


def _weights(series: Sequence[Series]) -> list[Fraction]:
    total = sum(len(flags) for flags, *_ in series)
    return [Fraction(len(flags), total) for flags, *_ in series]


def _arms(flags: Sequence[bool], values: Sequence[Fraction]) -> tuple[list, list]:
    """The values of the treated windows and of the control windows."""
    treated = [value for flag, value in zip(flags, values, strict=True) if flag]
    return treated, [value for flag, value in zip(flags, values, strict=True) if not flag]


def _satterthwaite(terms: Sequence[tuple[Fraction, Fraction, Fraction]]) -> tuple[Fraction, float]:
    """The variance of weighted independent means and its degrees of freedom (0.0 if none)."""
    variance = sum((w * w * v for w, v, _ in terms), ZERO)
    spent = sum((w**4 * v * v / dof for w, v, dof in terms), ZERO)
    return variance, float(variance * variance / spent) if variance else 0.0


def _window_difference(series: Sequence[Series]) -> Fit:
    """The window-share-weighted difference of arm means, Welch variance (§2.5)."""
    centre = control = control_variance = ZERO
    terms = []
    for weight, (flags, values, *_) in zip(_weights(series), series, strict=True):
        (n1, mean1, m1), (n0, mean0, m0) = map(_moments, _arms(flags, values))
        centre += weight * (mean1 - mean0)
        control += weight * mean0
        control_variance += weight * weight * m0 / (n0 - 1) / n0
        terms += [(weight, m1 / (n1 - 1) / n1, n1 - 1), (weight, m0 / (n0 - 1) / n0, n0 - 1)]
    variance, dof = _satterthwaite(terms)
    point = nearest(centre)
    if point is None:
        return Fit(reason="numeric_range")
    moments = (float(control), dof or None, variance, control_variance, -control_variance)
    if not variance:
        return Fit(point, centre, 0.0, reason="zero_standard_error", control=moments)
    return _with_variance(point, centre, variance, dof, moments)


def _window_ratio(series: Sequence[Series], alpha: float) -> Fit:
    """The difference of arm ratios of window-share-weighted totals (§3.3)."""
    weights = _weights(series)
    arms = []  # per arm: (name, mean outcome, mean denominator, per-series moments)
    for index, name in enumerate(("treatment", "control")):
        level = bottom = ZERO
        parts = []
        for weight, (flags, values, bottoms, _) in zip(weights, series, strict=True):
            ys, ds = _arms(flags, values)[index], _arms(flags, bottoms)[index]
            (n, mean_y, m_yy), (_, mean_d, m_dd) = _moments(ys), _moments(ds)
            cross = sum(((y - mean_y) * (d - mean_d) for y, d in zip(ys, ds, strict=True)), ZERO)
            level, bottom = level + weight * mean_y, bottom + weight * mean_d
            parts.append((weight, n, m_yy, m_dd, cross))
        arms.append((name, level, bottom, parts))
    for name, _, bottom, _ in arms:
        if not bottom:
            return Fit(reason="zero_denominator", arm=name)
    centre = arms[0][1] / arms[0][2] - arms[1][1] / arms[1][2]
    point = nearest(centre)
    if point is None:
        return Fit(reason="numeric_range")
    spreads = []
    for name, _, bottom, parts in arms:
        relative, dof = _satterthwaite(
            [(w, m_dd / (n * (n - 1) * bottom**2), n - 1) for w, n, _, m_dd, _ in parts]
        )
        spreads.append((name, relative, dof))
    weak = _weak(point, spreads, alpha)
    if weak:
        return weak
    terms = []
    for _, level, bottom, parts in arms:
        rate = level / bottom
        for w, n, m_yy, m_dd, cross in parts:
            spread = (m_yy - 2 * rate * cross + rate * rate * m_dd) / (bottom**2 * (n - 1))
            terms.append((w, spread / n, n - 1))
    variance, dof = _satterthwaite(terms)
    return _with_variance(point, centre, variance, dof)


def _bits128(value: Fraction) -> Fraction:
    """The value rounded to 128 significant bits, far finer than any float it ends in (§3.4)."""
    scale = Fraction(2) ** (128 - value.numerator.bit_length() + value.denominator.bit_length())
    return round(value * scale) / scale


def _adjusted_arm(
    parts: Sequence[tuple[Fraction, Fraction, list[tuple[Fraction, Fraction]]]], split: Fraction
) -> tuple[Fraction, list[tuple[Fraction, Fraction]] | None] | None:
    """One arm's level at each series' mean forecast, and its variance by series (§3.4).

    A part is a series' weight, its mean forecast over both arms, and this arm's windows as
    (forecast, outcome). One slope serves all series. None when the forecast never varies
    within a series; no variances when a window has leverage one.
    """
    means = [
        (
            sum((f for f, _ in windows), ZERO) / len(windows),
            sum((y for _, y in windows), ZERO) / len(windows),
        )
        for _, _, windows in parts
    ]
    offsets = [
        [(f - mean_f, y - mean_y) for f, y in windows]
        for (_, _, windows), (mean_f, mean_y) in zip(parts, means, strict=True)
    ]
    sxx = sum((x * x for series in offsets for x, _ in series), ZERO)
    if not sxx:
        return None
    slope = sum((x * e for series in offsets for x, e in series), ZERO) / sxx
    gap = sum(
        (w * (mean_f - anchor) for (w, anchor, _), (mean_f, _) in zip(parts, means, strict=True)),
        ZERO,
    )
    level = sum((w * mean_y for (w, _, _), (_, mean_y) in zip(parts, means, strict=True)), ZERO)
    variances = []
    for (w, _, windows), series in zip(parts, offsets, strict=True):
        n, total = len(windows), ZERO
        for x, e in series:
            leverage = Fraction(1, n) + x * x / sxx
            if leverage == 1:
                return level - slope * gap, None
            # The level is a weighted sum of outcomes; this window's weight times its residual.
            influence = (w / n - x * gap / sxx) * (e - slope * x)
            total += _bits128(influence * influence / (1 - leverage))
        variances.append((total, n - 1 - split))  # the slope's one dof is split over the series
    return level - slope * gap, variances


def _window_adjusted(series: Sequence[Series]) -> Fit:
    """A forecast-adjusted window difference: one slope per arm, HC2 variance (§3.4)."""
    flags = series[0][0]
    if len(series) == 1 and min(sum(flags), len(flags) - sum(flags)) < 3:
        return Fit(reason="insufficient_replicates")  # a lone series needs three windows per arm
    weights, fits = _weights(series), []
    for arm in (0, 1):
        parts = [
            (
                w,
                sum(fs, ZERO) / len(fs),
                list(zip(_arms(marks, fs)[arm], _arms(marks, ys)[arm], strict=True)),
            )
            for w, (marks, ys, _, fs) in zip(weights, series, strict=True)
        ]
        fitted = _adjusted_arm(parts, Fraction(1, len(series)))
        if fitted is None:
            return Fit(reason="rank_deficient")
        fits.append(fitted)
    (treated, treated_variances), (control, control_variances) = fits
    centre = treated - control
    point = nearest(centre)
    if point is None:
        return Fit(reason="numeric_range")
    if treated_variances is None or control_variances is None:
        return Fit(point=point, centre=centre, reason="high_leverage")
    terms = [(Fraction(1), v, dof) for v, dof in treated_variances + control_variances]
    variance, dof = _satterthwaite(terms)
    return _with_variance(point, centre, variance, dof)
