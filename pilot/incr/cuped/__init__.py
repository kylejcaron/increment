"""Rows adjusted for what was known of a unit before the experiment: `covariate=` on a metric.

One number is the core's (`compare.py`): sums per arm serve it. Several, a category, and gaps that
are marked are fitted here, all arms in one regression of the units. Section numbers are those of
pilot/features/cuped/method.md.
"""

from collections.abc import Mapping
from dataclasses import replace
from fractions import Fraction
from functools import partial

import numpy as np

from incr import compare
from incr.cells import REASONS, Cell, Key, Needs, Note, Reading, Row, Schema, Slice, Test
from incr.cuped.columns import Unfit, columns, numbered
from incr.cuped.regression import Fit, fit
from incr.errors import OutOfRange, refuse
from incr.metrics import Metric, written
from incr.moments import Moments, exact_mean
from incr.spec import Spec


def check(spec: Spec) -> None:
    """Refuse several covariates, or marked gaps, beside looks or a design other than Randomized."""
    if spec.design.kind == "randomized" and spec.sequential is None:
        return
    for metric in spec.metrics or ():
        if len(metric.covariates) > 1 or metric.covariate_missing == "indicator":
            route = f"{written(metric, 'covariate=<one column of numbers>')} or without covariate="
            reason = "their regression serves one reading of a randomized experiment"
            value = ", ".join(metric.covariates)
            refuse("unsupported", field="covariate", value=value, route=route, reason=reason)


def needs(metric: Metric, spec: Spec, schema: Schema) -> Needs:
    """Sums for one number, and beside them the values of every unit for anything else."""
    category = any(schema.get(name) == "category" for name in metric.covariates)
    several = len(metric.covariates) > 1 or metric.covariate_missing == "indicator"
    return Needs(values=category or several)


def cells(reading: Reading, metric: Metric, spec: Spec) -> list[Cell]:
    """A metric's cells: by day, then segment, then arm, each in the reading's order."""
    summed = (sums.names for key, sums in reading.moments.items() if key.metric == metric.name)
    if metric.covariates[0] in next(summed, ()):
        return compare.cells(reading, metric)
    arms = list(reading.arms.units)
    segments = reading.segments or (None,)
    group = numbered(reading.units.arm, arms)
    if reading.segments:
        group += len(arms) * numbered(reading.units.segment, segments)
    order = np.argsort(group, kind="stable")
    places = np.split(order, np.searchsorted(group[order], range(1, len(arms) * len(segments))))
    found = []
    for date in reading.dates or (None,):
        values = reading.values(metric, date)
        for at, segment in enumerate(segments):
            rows = dict(zip(arms, places[at * len(arms) :], strict=False))
            sums = {
                arm: reading.moments.get(Slice(metric.name, arm, segment, date)) for arm in arms
            }
            keys = [Key(metric.name, arm, segment, date) for arm in arms if arm != reading.control]
            found += _fitted(metric, keys, reading.control, sums, rows, values)
    return found


def _fitted(
    metric: Metric,
    keys: list[Key],
    control: str,
    sums: Mapping[str, Moments | None],
    rows: Mapping[str, np.ndarray],
    values: Mapping[str, np.ndarray],
) -> list[Cell]:
    """The cells of one segment and day, from one regression of the arms that have an estimate."""
    # A conversion is a mean of zeros and ones here: the exact test takes no covariate.
    kind = "ratio" if metric.kind == "ratio" else "mean"
    faults = {key.arm: compare.fault(key, kind, sums[control], sums[key.arm]) for key in keys}
    arms = [control, *(arm for arm, reason in faults.items() if reason is None)]
    if len(arms) == 1:
        return [compare.unavailable(key, faults[key.arm]) for key in keys]
    kept = [rows[arm][~np.isnan(values[metric.outcome][rows[arm]])] for arm in arms]
    order, held = np.concatenate(kept), [sums[arm] for arm in arms]
    covariates = {name: values[name][order] for name in metric.covariates}
    outcomes = [values[name][order] for name in held[0].names]
    about = keys[0]._replace(arm=None)  # one regression, so one note for all arms
    try:
        numbers = np.repeat(range(len(arms)), [len(own) for own in kept])
        used = columns(covariates, numbers, marked=metric.covariate_missing == "indicator")
        model = fit(used, outcomes, held)
        if kind == "ratio" and max(map(compare.denominator_error, held)) > compare.IMPRECISE:
            raise Unfit("unreliable_lift", denominators=[*map(compare.denominator_error, held)])
    except Unfit as unfit:
        lost = [compare.unavailable(key, faults[key.arm] or unfit.reason) for key in keys]
        return _noted(lost, _note(about, unfit.reason, REASONS[unfit.reason], **unfit.details))
    found = []
    for key in keys:
        if faults[key.arm]:
            found.append(compare.unavailable(key, faults[key.arm]))
        else:
            at = arms.index(key.arm)
            found.append(compare.apart(key, partial(_cell, key, metric, model, held, at)))
    if not used.dropped:
        return found
    message = f"{', '.join(map(repr, used.dropped))} adjusts nothing: every unit has the same value"
    return _noted(found, _note(about, "constant_covariate", message, covariates=used.dropped))


def _cell(key: Key, metric: Metric, model: Fit, sums: list[Moments], at: int) -> Cell:
    """An arm against control, the first, from their adjusted means (§3.5, §4.2)."""
    pair, ratio = (0, at), metric.kind == "ratio"
    tops = [model.means[0][a] for a in pair]
    bottoms = [model.means[1][a] if ratio else Fraction(1) for a in pair]
    if min(bottoms) <= 0:
        return compare.unavailable(key, "nonpositive_denominator")
    if ratio and min(tops) <= 0:
        return compare.unavailable(key, "nonpositive_mean")
    values = [top / bottom for top, bottom in zip(tops, bottoms, strict=True)]

    def contrast(point: float, *own: tuple[Fraction, Fraction]) -> compare.Estimate:
        """The error of a point from what an arm's outcome and denominator weigh in its value."""
        weights = [[Fraction(0)] * len(sums) for _ in model.means]
        for weight, control, treatment in zip(weights, *own, strict=False):
            weight[0], weight[at] = -control, treatment
        return model.contrast(point, weights)

    by_arm = list(zip(tops, bottoms, values, strict=True))
    diff = contrast(
        compare.as_float(values[1] - values[0]), *((1 / b, -v / b) for _, b, v in by_arm)
    )
    log, reason = None, "nonpositive_mean"
    if min(tops) > 0:
        point = compare.log_ratio(values[1] / values[0])
        log, reason = contrast(point, *((1 / t, -1 / b) for t, b, _ in by_arm)), None
        if not log.se:
            log, reason = None, "zero_variance"
    if log is None and not diff.se:
        return compare.unavailable(key, "zero_variance")
    raw = [exact_mean(sums[a]) / (exact_mean(sums[a], 1) if ratio else 1) for a in pair]
    counts = sums[0].successes, sums[at].successes
    known = Row(
        key=key,
        method="regression",
        n_control=sums[0].n,
        n_treatment=sums[at].n,
        control=float(raw[0]),
        treatment=float(raw[1]),
        successes=counts if metric.kind == "conversion" else None,
        reason=reason,
        extra={"covariate_columns": model.q.shape[1], "max_leverage": float(model.leverage.max())},
    )
    cell = Cell(key, partial(_row, known, log, diff))
    differs = model.imbalance(0, at)
    if differs is None or differs["p_value"] >= compare.UNBALANCED:
        return cell
    message = "the covariates differ between the arms by more than chance explains"
    numbers = {"covariates": metric.covariates, **differs}
    return _noted([cell], _note(key, "covariate_imbalance", message, **numbers))[0]


def _row(known: Row, log: compare.Estimate | None, diff: compare.Estimate, test: Test) -> Row:
    """The row under a test; a lift that no float holds is withheld and the difference stands."""
    try:
        return compare.unit_row(known, log, diff, test)
    except OutOfRange:
        if log is None:
            raise
        return compare.unit_row(replace(known, reason="not_representable"), None, diff, test)


def _note(key: Key, code: str, message: str, **details: object) -> Note:
    return Note(code, message, key.metric, key.arm, key.segment, key.date, details)


def _noted(cells: list[Cell], note: Note) -> list[Cell]:
    """The cells with a note, which the first of them carries."""
    return [replace(cells[0], notes=(note, *cells[0].notes)), *cells[1:]]
