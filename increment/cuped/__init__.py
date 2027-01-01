"""Rows adjusted for what was known of a unit before the experiment: `covariate=` on a metric.

One number is the core's (`compare.py`): sums per arm serve it. Several, a category, and gaps that
are marked are fitted here, all arms in one regression of the units. Where whole clusters were
assigned, any covariate is fitted here, to the clusters' totals (`clusters.py`). Section numbers are
those of docs/development/methods/cuped.md.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from fractions import Fraction
from functools import partial

import numpy as np

from increment import compare
from increment.cells import (
    REASONS,
    Cell,
    Key,
    Needs,
    Note,
    Reading,
    Row,
    Schema,
    Slice,
    Test,
    note_on,
)
from increment.columns import among
from increment.cuped import clusters
from increment.cuped.columns import Columns, Unfit, columns
from increment.cuped.regression import Regression, fit, imbalance_note
from increment.errors import OutOfRange, refuse
from increment.metrics import Metric, written
from increment.moments import Moments, exact_mean
from increment.spec import Spec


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
    categories = [name for name in metric.covariates if schema.get(name) == "category"]
    if getattr(spec.design, "cluster", None) is not None:
        if categories:
            route = f"{written(metric, 'covariate=<a column of numbers>')} or {written(metric)}"
            route += " without covariate="
            if metric.covariate_missing != "refuse":  # a rule needs a covariate
                route += " and covariate_missing="
            reason = "with whole clusters a covariate is a number, of which each cluster has a mean"
            value = categories[0]
            refuse("unsupported", field="covariate", value=value, route=route, reason=reason)
        return Needs(values=True)
    several = len(metric.covariates) > 1 or metric.covariate_missing == "indicator"
    return Needs(values=bool(categories) or several)


def cells(reading: Reading, metric: Metric, spec: Spec) -> list[Cell]:
    """A metric's cells: by segment, then arm, each in the reading's order."""
    summed = (sums.names for key, sums in reading.moments.items() if key.metric == metric.name)
    # Without rows per unit there are only sums, which may be of no day yet.
    if reading.units is None or metric.covariates[0] in next(summed, ()):
        return compare.cells(reading, metric)
    arms = list(reading.arms.units)
    segments = reading.segments or (None,)
    group = among(reading.units.arm, arms)
    if reading.segments:
        group += len(arms) * among(reading.units.segment, segments)
    order = np.argsort(group, kind="stable")
    places = np.split(order, np.searchsorted(group[order], range(1, len(arms) * len(segments))))
    found, values = [], reading.values(metric, None)
    for at, segment in enumerate(segments):
        rows = dict(zip(arms, places[at * len(arms) :], strict=False))
        sums = {arm: reading.moments.get(Slice(metric.name, arm, segment)) for arm in arms}
        keys = [Key(metric.name, arm, segment) for arm in arms if arm != reading.control]
        if getattr(spec.design, "cluster", None) is None:
            found += _fitted(metric, keys, reading.control, sums, rows, values)
            continue
        for key in keys:
            pair = reading.control, key.arm
            held, own = (sums[pair[0]], sums[pair[1]]), (rows[pair[0]], rows[pair[1]])
            one = partial(clusters.cell, key, metric, held, own, reading.units.cluster, values)
            found.append(compare.apart(key, one))
    return _filled_once(found)


def residuals(
    metric: Metric,
    sums: Sequence[Moments],
    rows: Sequence[np.ndarray],
    values: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, int]:
    """What the covariates leave of the first arm's columns, by column and unit, and how many slopes
    that took; `rows` as in `_fitted`, for the arms of `sums`.
    """
    try:
        _, model = _regression(metric, sums, rows, values)
    except Unfit as unfit:
        route = "another covariate=, or a typed baseline with rho="
        refuse(
            "out_of_range",
            field="covariate",
            value=metric.name,
            route=route,
            reason=_why(unfit, metric),
        )
    return model.residual[:, : int(model.n[0])], model.q.shape[1]


def _fitted(
    metric: Metric,
    keys: list[Key],
    control: str,
    sums: Mapping[str, Moments | None],
    rows: Mapping[str, np.ndarray],
    values: Mapping[str, np.ndarray],
) -> list[Cell]:
    """The cells of one segment, from one regression of the arms that have an estimate."""
    # A conversion is a mean of zeros and ones here: the exact test takes no covariate.
    kind = "ratio" if metric.kind == "ratio" else "mean"
    faults = {key.arm: compare.fault(key, kind, sums[control], sums[key.arm]) for key in keys}
    arms = [control, *(arm for arm, reason in faults.items() if reason is None)]
    if len(arms) == 1:
        return [compare.unavailable(key, faults[key.arm]) for key in keys]
    about = keys[0]._replace(arm=None)  # one regression, so one note for all arms
    held = [sums[arm] for arm in arms]
    try:
        used, model = _regression(metric, held, [rows[arm] for arm in arms], values)
    except Unfit as unfit:
        thin = _unfit_alone(metric, arms, sums, rows, values)
        if thin and len(thin) < len(arms) - 1:
            others = [key for key in keys if key.arm not in thin]
            cells = {c.key: c for c in _fitted(metric, others, control, sums, rows, values)}
            return [cells.get(key) or _left_out(key, metric, thin[key.arm]) for key in keys]
        lost = [compare.unavailable(key, faults[key.arm] or unfit.reason) for key in keys]
        return _noted(lost, note_on(about, unfit.reason, _why(unfit, metric), **unfit.details))
    found = []
    for key in keys:
        if faults[key.arm]:
            found.append(compare.unavailable(key, faults[key.arm]))
        else:
            at = arms.index(key.arm)
            found.append(compare.apart(key, partial(_cell, key, metric, model, held, at)))
    if model.filled:
        segments = [] if about.segment is None else [about.segment]
        found = _noted(found, _filled(about, model.filled, segments))
    if not used.dropped:
        return found
    message = f"{', '.join(map(repr, used.dropped))} adjusts nothing: every unit has the same value"
    return _noted(found, note_on(about, "constant_covariate", message, covariates=used.dropped))


def _filled(about: Key, names: list[str], segments: list[str]) -> Note:
    """What became of gaps that too few units have for an effect of their own."""
    message = (
        f"too few units, of all or of one arm, lack {', '.join(map(repr, names))} for the gap to be "
        "a covariate of its own: they have the average, or a category's most common level"
    )
    return note_on(about, "covariate_gap_filled", message, covariates=names, segments=segments)


def _filled_once(cells: list[Cell]) -> list[Cell]:
    """The cells with one note on such gaps for all segments."""
    notes = [note for cell in cells for note in cell.notes if note.code == "covariate_gap_filled"]
    if len(notes) < 2:
        return cells
    names = list(dict.fromkeys(name for note in notes for name in note.details["covariates"]))
    others = [
        replace(cell, notes=tuple(note for note in cell.notes if note not in notes))
        for cell in cells
    ]
    segments = [note.segment for note in notes]
    return _noted(others, _filled(Key(notes[0].metric, None), names, segments))


def _regression(
    metric: Metric,
    sums: Sequence[Moments],
    rows: Sequence[np.ndarray],
    values: Mapping[str, np.ndarray],
) -> tuple[Columns, Regression]:
    """The covariates' columns and the regression on them of some arms, control first."""
    kept = [own[~np.isnan(values[metric.outcome][own])] for own in rows]
    order, numbers = np.concatenate(kept), np.repeat(range(len(kept)), [len(own) for own in kept])
    covariates = {name: values[name][order] for name in metric.covariates}
    used = columns(covariates, numbers, marked=metric.covariate_missing == "indicator")
    model = fit(used, [values[name][order] for name in sums[0].names], sums)
    errors = [compare.denominator_error(own) for own in sums] if metric.kind == "ratio" else [0.0]
    if max(errors) > compare.IMPRECISE:
        raise Unfit("unreliable_lift", denominators=errors)
    return used, model


def _unfit_alone(
    metric: Metric,
    arms: Sequence[str],
    sums: Mapping[str, Moments | None],
    rows: Mapping[str, np.ndarray],
    values: Mapping[str, np.ndarray],
) -> dict[str, Unfit]:
    """The arms that cannot be adjusted even by themselves beside control, the first, and why."""
    found = {}
    for arm in arms[1:] if len(arms) > 2 else ():
        pair = arms[0], arm
        try:
            _regression(metric, [sums[one] for one in pair], [rows[one] for one in pair], values)
        except Unfit as unfit:
            found[arm] = unfit
    return found


def _left_out(key: Key, metric: Metric, unfit: Unfit) -> Cell:
    """The cell of an arm that would have taken the regression from the others."""
    message = f"{_why(unfit, metric)}; the other arms are adjusted without {key.arm!r}"
    note = note_on(key, unfit.reason, message, **unfit.details)
    return compare.unavailable(key, unfit.reason, (note,))


def _why(unfit: Unfit, metric: Metric) -> str:
    """Why there is no regression, with the covariates at fault."""
    if unfit.reason == "unreliable_lift":
        return "a ratio's denominator is too imprecise to adjust the ratio"
    one, rule = unfit.details.get("covariate"), metric.covariate_missing
    if unfit.reason == "missing_covariate" and rule != "refuse":
        # A category, or nothing to average.
        return (
            f"{one!r} has no {rule} to fill its gaps with: covariate_missing='indicator' keeps them"
        )
    names = unfit.details.get("covariates") or ([one] if one else [])
    return ": ".join(filter(None, [", ".join(map(repr, names)), REASONS[unfit.reason]]))


def _cell(key: Key, metric: Metric, model: Regression, sums: list[Moments], at: int) -> Cell:
    """An arm against control, the first, from their adjusted means (§3.5, §4.2)."""
    pair, ratio = (0, at), metric.kind == "ratio"
    tops = [model.means[0][a] for a in pair]
    bottoms = [model.means[1][a] if ratio else Fraction(1) for a in pair]
    if min(bottoms) <= 0:
        reason = "nonpositive_denominator" if min(bottoms) else "zero_denominator"
        return compare.unavailable(key, reason)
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
    if not (diff.point or diff.se):  # a lift would still have the error of the common mean
        return compare.unavailable(key, "zero_variance")
    log, reason = None, "nonpositive_mean"
    if min(tops) > 0:
        point = compare.log_ratio(values[1] / values[0])
        log, reason = contrast(point, *((1 / t, -1 / b) for t, b, _ in by_arm)), None
        if not log.se:
            log, reason = None, "zero_variance"
        elif log.se >= compare.UNRELIABLE:
            log, reason = None, "unreliable_lift"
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
    note = imbalance_note(key, metric.covariates, model.imbalance(0, at))
    return cell if note is None else replace(cell, notes=(note,))


def _row(known: Row, log: compare.Estimate | None, diff: compare.Estimate, test: Test) -> Row:
    """The row under a test; a lift that no float holds is withheld and the difference stands."""
    try:
        return compare.unit_row(known, log, diff, test)
    except OutOfRange:
        if log is None:
            raise
        return compare.unit_row(replace(known, reason="not_representable"), None, diff, test)


def _noted(cells: list[Cell], note: Note) -> list[Cell]:
    """The cells with a note, which the first of them carries."""
    return [replace(cells[0], notes=(note, *cells[0].notes)), *cells[1:]]
