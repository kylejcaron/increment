"""A baseline read from past units, or from the control arm of an earlier experiment.

`fields_of` gives what `planning.Baseline.from_data` is made of, and `Pilot` what it rests on.
Section numbers are those of pilot/features/planning/method.md.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import NoReturn

import narwhals as nw
import numpy as np
from narwhals.dependencies import is_ibis_table
from scipy import special

from incr import _units
from incr.cells import Note, Slice
from incr.columns import open_table
from incr.compare import slope
from incr.errors import refuse
from incr.metrics import Metric, conversion
from incr.moments import Moments, covariance, mean
from incr.numerics import UNIT
from incr.reading import read, source_of, summary_of
from incr.spec import Spec
from incr.summary import Summary
from incr.table_checks import check_table, known_control
from incr.unit_table import UnitTable

CONFIDENCE = 0.80  # of the upper bound that a pilot's variance is raised to
FEWEST = 10  # units with a value, below which nothing is learned of how units differ
UNSURE = 0.57, 1.3  # the sizes needed over that planned, beyond which a plan says so
MOST_FETCHED = 100_000  # units of a warehouse's table whose values are read to see their skew
MOST_ALIKE = 0.999  # the largest correlation within clusters read from data
ALONE = "(all)"  # the one arm of a table without arms


@dataclass(frozen=True, slots=True)
class Pilot:
    """The units a baseline was read from, and how well they tell the size that is needed."""

    metric: Metric  # what was read from them
    variance: float  # as measured, before it was raised
    units: int  # of control, with a value
    df: float  # as many degrees of freedom of a Normal sample tell a size as well
    clusters: int | None = None


def refuse_other(
    measured: Metric, metric: Metric, *, gains: bool = False, designed: bool = False
) -> None:
    """Refuse a baseline of another measure than the metric it is to size.

    A name, a role or a test changes nothing that was read. A covariate counts only once the
    baseline gains by one; without that the size is larger than needed. `designed`: it was read with a
    `design=`, which the right one needs too.
    """
    read, asked = (_measure(one, covariates=gains) for one in (measured, metric))
    if read.missing == "refuse":  # there was no gap for a rule to fill
        asked = replace(asked, missing="refuse")
    if read == asked:
        return
    right = _measure(metric, covariates=True)
    design = ", design=<the same design>" if designed else ""
    refuse(
        "conflicting_option",
        field="baseline",
        value=measured.name,
        route=f"baseline=incr.Baseline.from_data(<the same past users>, {right!r}{design})",
        reason=f"it was read from {_measure(measured, covariates=gains)!r}, not from {right!r}",
    )


def _measure(metric: Metric, *, covariates: bool) -> Metric:
    """The metric without its name and what only judges it."""
    judged = ("role", "better", "margin_lift", "margin_diff", "method", "prior")
    plain = replace(metric, name="/".join(metric.measured), **dict.fromkeys(judged))
    if covariates:
        return plain
    return replace(plain, columns=metric.measured, covariate_missing="refuse")


def small_pilot(baseline: object) -> tuple[Note, ...]:
    """How far off a plan can be whose baseline rests on so little."""
    pilot = getattr(baseline, "pilot", None)
    if pilot is None:
        return ()
    factor = getattr(baseline, "variance", pilot.variance) / pilot.variance
    # Of ten such pilots, one shows so much of the noise that less is enough, and one so little
    # that more is needed.
    low, high = (pilot.df / float(special.chdtri(pilot.df, p)) / factor for p in (0.1, 0.9))
    if low >= UNSURE[0] and high <= UNSURE[1]:
        return ()
    rests = f"{pilot.units} units" if pilot.clusters is None else f"{pilot.clusters} clusters"
    message = (
        f"the plan rests on {rests}: with about eight such pilots in ten, the size needed is "
        f"{low:.2g} to {high:.2g} times the one planned"
    )
    details = {"units": pilot.units, "clusters": pilot.clusters, "factor": factor}
    return (Note("small_pilot", message, details=details | {"least": low, "most": high}),)


def fields_of(data: object, metric: Metric, spec: Spec) -> dict[str, object]:
    """The fields of a `Baseline`, of the control arm."""
    found = _read(data, metric, spec)
    # As declared: the rows of a log are read with a rule for gaps that is not the metric's.
    return found | {"pilot": replace(found["pilot"], metric=metric)}


def _read(data: object, metric: Metric, spec: Spec) -> dict[str, object]:
    clustered = getattr(spec.design, "cluster", None) is not None
    uptake = getattr(spec.design, "uptake", None)
    if isinstance(data, Summary):
        if clustered or uptake is not None:
            route = "data=<the table with one row per unit>"
            reason = "a summary does not hold how units differ within clusters, nor who took up"
            refuse("unsupported", field="data", value=data, route=route, reason=reason)
        reading = read(data, spec)
        return _of_sums(metric, reading.control, reading.moments, data)
    summary = None
    if source_of(data):
        summary, control = _summed(data, spec)
        if not clustered and uptake is None and summary.arms.units[control] > MOST_FETCHED:
            return _of_sums(metric, control, summary.moments, summary)
    table, control = _pilot_table(data, spec)
    metric = table.metrics[0]  # a warehouse has its own rule for a unit without a value
    known = _values(metric, table, control)
    if clustered:
        found = _clustered(metric, known, table.cluster[known["rows"]])
    else:
        found = _unclustered(metric, control, _by_arm(table.moments([metric], None)))
        pilot = replace(found["pilot"], df=_settled(metric, found["average"], known))
        found["pilot"] = pilot
    found |= _shares(metric, control, found, summary or table)
    return found | ({"uptake": _uptake(table, control)} if uptake is not None else {})


def values_of(data: object, metric: Metric, spec: Spec) -> tuple[np.ndarray, float]:
    """The outcome of every unit of control with a value, and the share of its units they are."""
    summary = _summed(data, spec)[0] if source_of(data) else None
    table, control = _pilot_table(data, spec)
    values = _values(table.metrics[0], table, control)[metric.outcome]
    return values, _eligible(metric, control, len(values), summary or table)


def _of_sums(
    metric: Metric, control: str, sums: Mapping[Slice, Moments], summary: Summary
) -> dict[str, object]:
    found = _unclustered(metric, control, _by_arm(sums))
    return found | _shares(metric, control, found, summary)


def _by_arm(sums: Mapping[Slice, Moments]) -> dict[str, Moments]:
    return {key.arm: held for key, held in sums.items()}


def _summed(data: object, spec: Spec) -> tuple[Summary, str]:
    """The sums of a table or log in a warehouse, taken there, and its control arm."""
    data, spec = _with_arm(data, spec)
    names = spec.names(data.declares if _is_log(data) else None)
    summary = summary_of(data, spec)
    return summary, known_control(names["control"], summary.arms.units, names["arm"])


def _is_log(data: object) -> bool:
    """Whether the data is a log in a warehouse, which names its own columns and its trigger."""
    return source_of(data) is not None and not is_ibis_table(data)


def _with_arm(data: object, spec: Spec) -> tuple[object, Spec]:
    """A table without arms as one arm, which is its own control."""
    uptake = getattr(spec.design, "uptake", None)
    if spec.arm is not None or spec.control is not None or _is_log(data):
        return data, spec
    if uptake is not None or getattr(spec.design, "allocation", None) is not None:
        route = "arm='<the column of each unit's arm>' and control='<the control arm>'"
        reason = "the design tells arms apart, and a baseline is read from the control arm"
        refuse("missing_option", field="arm", value=None, route=route, reason=reason)
    frame = nw.from_native(data) if is_ibis_table(data) else open_table(data)
    column = "(arm)"
    data = frame.with_columns(nw.lit(ALONE).alias(column)).to_native()
    return data, spec.replace(arm=column, control=ALONE)


def _eligible(metric: Metric, control: str, valued: int, source: Summary | UnitTable) -> float:
    """The share of control's units that a trigger picks and that have a value of the metric.

    A new experiment is to count its assigned units, whatever became of the others. A unit whose
    window is not over yet would have a value there.
    """
    if isinstance(source, UnitTable):
        return valued / source.assigned().units[control]
    every = source.arms.units[control]
    picked = every if source.trigger is None else source.trigger.arms.units[control]
    over = picked - source.waiting.get(Slice(metric.name, control), 0)
    return picked / every * (valued / max(over, valued))


def _shares(
    metric: Metric, control: str, found: Mapping[str, object], source: Summary | UnitTable
) -> dict[str, object]:
    """The share of units and of clusters that are analysed, and the size of a cluster assigned."""
    pilot = found["pilot"]
    share = _eligible(metric, control, pilot.units, source)
    if share == 1.0 or pilot.clusters is None:
        return {"eligible": share}
    arms = source.assigned() if isinstance(source, UnitTable) else source.arms
    clusters = pilot.clusters / arms.clusters[control]
    size = found["cluster_size"] * clusters / share
    return {"eligible": share, "clusters_eligible": clusters, "cluster_size": size}


def _pilot_table(data: object, spec: Spec) -> tuple[UnitTable, str]:
    """The checked table, with an uptake column as one more metric, and its control arm."""
    data, spec = _with_arm(data, spec)
    uptake, log = getattr(spec.design, "uptake", None), _is_log(data)
    if stored := source_of(data):
        data, spec = _units.require(stored, "units")(data, spec)
    if uptake is not None:
        spec = spec.replace(metrics=(*spec.metrics, conversion(uptake, name="(uptake)")))
        if log:  # a unit whose days to take up are not over has no value of it yet
            data = nw.from_native(data).drop_nulls(uptake).to_native()
    control = spec.names()["control"]
    table = check_table(data, spec, {}, (), control=control)
    # A boolean column spells its labels in lower case, whatever Python writes.
    return table, control if control in table.arms else control.lower()


def raised(variance: float, df: int) -> float:
    """The upper confidence bound of a variance measured with that many degrees of freedom."""
    return variance * df / float(special.chdtri(df, CONFIDENCE))


def _allowed(metric: Metric, variance: float, df: int) -> float:
    """The variance to plan with: raised, but for a conversion, whose rate alone is read."""
    return variance if metric.kind == "conversion" and not metric.adjusted else raised(variance, df)


def _gained(left: float, n: int) -> float:
    """The correlation that a covariate is believed to have, when this share of the variance is left.

    One slope was fitted, and any column of noise takes away 1 / (n - 1) of it.
    """
    return math.sqrt(max(0.0, 1.0 - left * (n - 1) / (n - 2)))


def _values(metric: Metric, table: UnitTable, control: str) -> dict[str, np.ndarray]:
    """A metric's columns for the units of control with a value, and which `rows` they are."""
    found = table.values(None, metric)
    rows = np.flatnonzero(
        (table.arm == table.arms.index(control)) & ~np.isnan(found[metric.outcome])
    )
    return {name: column[rows] for name, column in found.items()} | {"rows": rows}


def _settled(metric: Metric, average: float, known: Mapping[str, np.ndarray]) -> float:
    """`Pilot.df`, from how much each unit moves the variance over the squared average.

    The size needed goes with that quotient, and its error with the fourth power of the values. Of a
    long tail a sample shows too little for that; units over the squared skewness then tells how
    far sizes were off for simulated pilots of incomes and of few buyers.
    """
    score = known[metric.outcome] - average
    if metric.kind == "ratio":
        below = known[metric.denominator]
        score = (known[metric.outcome] - average * below) / below.mean()
    left = score - score.mean()
    if metric.adjusted:
        x = known[metric.covariates[0]] - known[metric.covariates[0]].mean()
        left = left - x * (left @ x) / (x @ x)
    moves = left * left / np.mean(left * left) - 2.0 * score / average
    found = 2.0 * len(left) / float(moves.var())
    if metric.kind != "conversion":
        skew = float(np.mean(left**3)) / float(np.mean(left * left)) ** 1.5
        found = min(found, len(left) / max(skew * skew, 1e-9))
    return round(found, 6)  # the order of the rows changes the last digits


def _unclustered(metric: Metric, control: str, arms: Mapping[str, Moments]) -> dict[str, object]:
    """A baseline from sums: with a covariate, what it leaves of the variance (§1.3 steps 1-3)."""
    held = arms[control]
    _check_enough(metric, held.n, "units")
    ratio = metric.kind == "ratio"
    top, bottom = Fraction(mean(held)), Fraction(1)
    if ratio:
        bottom = Fraction(_positive_denominator(metric, mean(held, 1)))
    by = top / bottom if ratio else Fraction(0)
    weights = [Fraction(1), -by] if ratio else [Fraction(1)]
    raw = _spread(held, weights)
    average = _positive(metric, float(top / bottom))
    variance = _varying(metric, float(raw / bottom**2))
    if metric.kind == "conversion" and not metric.adjusted:
        variance = average * (1.0 - average)
    # Of a Normal sample; the values say more where they are at hand.
    df = 2.0 * held.n / (2.0 + 4.0 * variance / average**2)
    if metric.kind == "conversion":
        df = 2.0 * held.n * average * (1.0 - average)
    pilot = Pilot(metric, variance, held.n, df)
    found = {"kind": metric.kind, "average": average, "pilot": pilot}
    found["variance"] = _allowed(metric, variance, held.n - 1)
    if metric.adjusted:
        x, every = len(weights), list(arms.values())
        _check_enough(metric, min(one.n for one in every), "units", "every arm", least=2)
        slopes = [slope(every, x, y) for y in range(x)]
        if None in slopes:
            _refuse_pilot(metric, "covariate", "the covariate is the same for every unit")
        shared = sum(weight * Fraction(one) for weight, one in zip(weights, slopes, strict=True))
        left = _spread(held, [*weights, -shared])
        sizes = [
            abs(a * b * _cov(held, i, j))
            for i, a in enumerate(weights)
            for j, b in enumerate(weights)
        ]
        if left <= Fraction((4.0 + math.sqrt(held.n)) * 2.0 * UNIT) * sum(sizes):
            _refuse_pilot(metric, "covariate", "the covariate repeats the outcome")
        found["rho"] = _gained(float(left / raw), held.n)
    return found


def _cov(moments: Moments, one: int, other: int) -> Fraction:
    return Fraction(covariance(moments, one, other))


def _spread(moments: Moments, weights: Sequence[Fraction]) -> Fraction:
    """The variance of a weighted sum of the columns, exact in their covariances."""
    return sum(
        a * b * _cov(moments, i, j) for i, a in enumerate(weights) for j, b in enumerate(weights)
    )


def _clustered(
    metric: Metric, values: Mapping[str, np.ndarray], labels: np.ndarray
) -> dict[str, object]:
    """A baseline from units in clusters, with how alike those of one cluster are (§1.3 step 4)."""
    outcome = values[metric.outcome]
    _, cluster, sizes = np.unique(labels, return_inverse=True, return_counts=True)
    n, count = len(outcome), len(sizes)
    _check_enough(metric, n, "units")
    _check_enough(metric, count, "clusters", least=2)
    if n == count:
        _refuse_pilot(metric, "cluster", "no cluster of control has two units to compare")
    average, bottom = outcome.mean(), 1.0
    if metric.kind == "ratio":
        denominator = values[metric.denominator]
        bottom = _positive_denominator(metric, denominator.mean())
        average /= bottom
        outcome = outcome - average * denominator
    centre = outcome.mean()
    means = np.bincount(cluster, weights=outcome) / sizes
    between = float((sizes * (means - centre) ** 2).sum()) / (count - 1)
    within = float(((outcome - means[cluster]) ** 2).sum()) / (n - count)
    typical = (n - float((sizes**2).sum()) / n) / (count - 1)
    icc = 0.0
    if between > within:
        icc = min((between - within) / (between + (typical - 1.0) * within), MOST_ALIKE)
    variance = _varying(metric, float(outcome.var(ddof=1)) / bottom**2)
    return {
        "kind": metric.kind,
        "average": _positive(metric, float(average)),
        "variance": raised(variance, count - 1),
        "cluster_size": n / count,
        "icc": icc,
        "cluster_size_cv": float(sizes.std() / sizes.mean()),
        "pilot": Pilot(metric, variance, n, count - 1.0, count),
    }


def _uptake(table: UnitTable, control: str) -> float:
    """The share that took up because of the encouragement, the same in every treatment arm."""
    took = table.columns(table.metrics[-1])[table.metrics[-1].outcome]
    totals = np.bincount(table.arm, weights=took, minlength=len(table.arms))
    units = table.count()
    shares = {
        arm: Fraction(int(total), units[arm]) for arm, total in zip(table.arms, totals, strict=True)
    }
    base = shares.pop(control)
    gains = {arm: float(share - base) for arm, share in shares.items()}
    if len(set(shares.values())) != 1:
        reason = "the arms differ in how much they raise uptake"
        route = "data=<the table with control and one treatment arm>"
        value = table.metrics[-1].outcome
        refuse(
            "unsupported", field="uptake", value=value, route=route, reason=reason, details=gains
        )
    return next(iter(gains.values()))


def _check_enough(
    metric: Metric, n: int, what: str, where: str = "control", least: int = FEWEST
) -> None:
    if n < least:
        _refuse_pilot(metric, "data", f"{where} needs {least} or more {what} with a value")


def _varying(metric: Metric, variance: float) -> float:
    if not variance > 0.0:
        _refuse_pilot(metric, "data", "every unit has the same value")
    return variance


def _positive(metric: Metric, average: float) -> float:
    if not average > 0.0:
        _refuse_pilot(metric, "data", "a lift needs an average above 0")
    if metric.kind == "conversion" and average >= 1.0:
        _refuse_pilot(metric, "data", "every unit converted")
    return average


def _positive_denominator(metric: Metric, average: float) -> float:
    if not average > 0.0:
        _refuse_pilot(metric, "data", "a ratio needs a mean denominator above 0")
    return average


def _refuse_pilot(metric: Metric, field: str, reason: str) -> NoReturn:
    """Refuse units that a baseline cannot be read from."""
    route = "a typed baseline, such as incr.Baseline.mean(<mean>, <sd>), or data=<other units>"
    refuse("out_of_range", field=field, value=metric.name, route=route, reason=reason)
