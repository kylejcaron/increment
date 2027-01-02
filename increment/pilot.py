"""A baseline read from past units, or from the control arm of an earlier experiment.

`fields_of` gives what `planning.Baseline.from_data` is made of, and `Pilot` what it rests on.
Section numbers are those of docs/development/methods/planning.md.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import timedelta
from fractions import Fraction
from itertools import product
from types import MappingProxyType
from typing import NoReturn

import narwhals as nw
import numpy as np
from narwhals.dependencies import is_ibis_table
from scipy import special

from increment import _units
from increment.cells import REASONS, Needs, Note, Slice
from increment.columns import numbered, open_table
from increment.compare import slope
from increment.days import read_line
from increment.errors import check_count, refuse
from increment.metrics import Metric, conversion, written
from increment.moments import Moments, mean, spread
from increment.numerics import ALIKE
from increment.reading import read, schema, source_of, summary_of
from increment.spec import Spec
from increment.summary import Summary
from increment.table_checks import (
    check_present,
    check_present_columns,
    check_table,
    check_uptake_days,
    known_control,
)
from increment.unit_table import NO_NEEDS, UnitTable

CONFIDENCE = 0.80  # of the upper bound that a pilot's variance is raised to
FEWEST = 10  # units with a value, below which nothing is learned of how units differ
UNSURE = 0.57, 1.3  # the sizes needed over that planned, beyond which a plan says so
MOST_FETCHED = 100_000  # units of a warehouse's table whose values are fetched; beyond, sums tell
MOST_ALIKE = 0.999  # the largest correlation within clusters read from data
NEAR_ZERO = 1e-6  # an average over its sd, below which no arms that are planned find a lift
Cubes = Mapping[tuple[int, int, int], float]
# by three columns of a `Moments`, in order: the sum over its units of the product of the residuals
NO_CUBES: Mapping[str, Cubes] = {}
ALONE = "(all)"  # the one arm of a table without arms


@dataclass(frozen=True, slots=True)
class Pilot:
    """The units a baseline was read from, and how well they tell the size that is needed."""

    metric: Metric  # what was read from them
    variance: float  # as measured, before it was raised
    units: int  # of control, with a value
    df: float  # as many degrees of freedom of a Normal sample tell a size as well; at least 1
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
        route=f"baseline=incr.Baseline.from_data(<the same past users, read the same way>, {right!r}{design})",
        reason=f"it was read from {_measure(measured, covariates=gains)!r}, not from {right!r}",
    )


def _measure(metric: Metric, *, covariates: bool) -> Metric:
    """The metric without its name and what only judges it."""
    judged = ("role", "better", "margin_lift", "margin_diff", "method", "prior")
    plain = replace(metric, name="/".join(metric.measured), **dict.fromkeys(judged))
    if covariates:  # in any order
        return replace(plain, columns=(*metric.measured, *sorted(metric.covariates)))
    return _without_covariates(plain)


def _without_covariates(metric: Metric) -> Metric:
    return replace(metric, columns=metric.measured, covariate_missing="refuse")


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


def after_weeks(data: object, spec: Spec, weeks: int) -> object:
    """Past data as a run of so many weeks, from its first day, would have left it: users who have
    been in for longer have done more, so a plan rests on a past as long as the run."""
    days = 7 * check_count("weeks", weeks)
    if _is_log(data):
        last = _units.require(source_of(data), "held")(data, spec.metrics[0])
        if last is not None and data.end is not None:
            last = min(last, data.end)  # nobody entered later
        _check_held(0 if last is None else (last - data.start).days + 1, days, weeks)
        stop = data.start + timedelta(days=days - 1)
        return replace(data, end=stop, observed_through=stop, observation_end=None)
    names = {"unit": spec.unit, "date": spec.date, "exposed": spec.exposed}
    if isinstance(data, Summary) or source_of(data) or None in names.values():
        route = "data=<a table of users by day, in memory>, with unit=, date= and exposed="
        reason = "a run of some weeks is read from each user's day of entry"
        refuse("unsupported", field="weeks", value=weeks, route=route, reason=reason)
    frame = open_table(data)
    check_present_columns(frame.columns, names, (), ())
    for role in names:
        check_present(frame, names, role)
    day, entry = (read_line(frame[names[role]], role) for role in ("date", "exposed"))
    if not len(frame) or day.kind != entry.kind:
        return data  # which `check_table` refuses
    start = np.floor(entry.number.min())
    _check_held(int(day.number.max() - start) + 1, days, weeks)
    unit, entered = numbered(frame[spec.unit]), entry.number < start + days
    seen = entered & (day.number < start + days)
    # A user who entered in the run stays, also without a row in it: one of the later rows is put
    # before their entry, where it counts for nothing.
    later = np.flatnonzero(entered & ~np.isin(unit, unit[seen]))
    stand = later[np.unique(unit[later], return_index=True)[1]]
    moved, seen[stand] = day.number.copy(), True
    moved[stand] = np.floor(entry.number[stand]) - 1
    columns = {spec.date: moved, spec.exposed: entry.number}
    new = (nw.new_series(k, v, backend=frame.implementation) for k, v in columns.items())
    return frame.with_columns(*new)[np.flatnonzero(seen)].to_native()


def _check_held(held: int, days: int, weeks: int) -> None:
    """Refuse a run longer than the past."""
    if days > held:
        route = f"weeks={held // 7}" if held >= 7 else "without weeks="
        reason = f"the past data holds {max(held, 0)} days"
        refuse("out_of_range", field="weeks", value=weeks, route=route, reason=reason)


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
    # Several covariates, a category and marked gaps take the values of every unit, as in `analyze`.
    needs = {}
    if metric.adjusted and not clustered:
        asked = _units.require("covariate", "needs")
        needs[metric.name] = asked(metric, spec, schema(data))
    fitted = metric.name in needs and needs[metric.name].values
    summary, waiting = None, {}
    if source_of(data):
        sums = spec.replace(metrics=(_without_covariates(metric),)) if fitted else spec
        enough = not (clustered or fitted or uptake is not None)  # for what is read of the units
        summary, control, cubes, waiting = _summed(data, sums, more=enough or clustered)
        if enough and summary.arms.units[control] > MOST_FETCHED:
            return _of_sums(metric, control, summary.moments, summary, cubes)
    table, control = _pilot_table(data, spec, needs)
    metric = table.metrics[0]  # a warehouse has its own rule for a unit without a value
    known = _values(metric, table, control)
    if clustered:
        found = _clustered(metric, known, table.cluster[known["rows"]])
    else:
        summed = _without_covariates(metric) if fitted else metric
        sums = _by_arm(table.moments([summed], None))
        differ = metric.kind != "ratio" and _differ(known[metric.outcome])
        found = _unclustered(summed, control, sums, differ=differ)
        left = score = _score(metric, found["average"], known)
        if fitted:
            left, slopes = _fitted(metric, control, found["average"], table, sums)
            n, square = len(score), _mean_square(score)
            found["rho"] = _gained(metric, _mean_square(left) / square, n, slopes)
            # Of the values, as beside one covariate: a conversion's own would be of its rate.
            variance = square * n / (n - 1)
            found["variance"] = raised(variance, n - 1)
            found["pilot"] = replace(found["pilot"], variance=variance)
        elif metric.adjusted:
            x = known[metric.covariates[0]]
            shared = float(_slope(metric, list(sums.values()), Fraction(found["average"])))
            bottom = known[metric.denominator].mean() if metric.kind == "ratio" else 1.0
            left = score - _centred(x) * (shared / bottom)
        skewness = None if metric.kind == "conversion" else _skewness(left)
        df = _settled(found["average"], score, left, skewness)
        found |= {"skewness": skewness, "pilot": replace(found["pilot"], df=df)}
    found |= _shares(metric, control, found, summary or table, waiting)
    return found | ({"uptake": _uptake(table, control)} if uptake is not None else {})


def values_of(data: object, metric: Metric, spec: Spec) -> tuple[np.ndarray, float]:
    """The outcome of every unit of control with a value, and the share of its units they are."""
    summary = _summed(data, spec)[0] if source_of(data) else None
    table, control = _pilot_table(data, spec)
    values = _values(table.metrics[0], table, control)[metric.outcome]
    return values, _eligible(metric, control, len(values), summary or table)


def _of_sums(
    metric: Metric,
    control: str,
    sums: Mapping[Slice, Moments],
    summary: Summary,
    cubes: Mapping[str, Cubes] = NO_CUBES,
) -> dict[str, object]:
    arms = _by_arm({key: held for key, held in sums.items() if key.metric == metric.name})
    if math.isnan(arms[control].c2[0][0]):
        _refuse_pilot(metric, "data", REASONS["unknown_spread"])
    found = _unclustered(metric, control, arms)
    skewness = None if metric.kind == "conversion" else _of_cubes(metric, control, arms, cubes)
    if skewness is not None:
        pilot = found["pilot"]
        df = max(min(pilot.df, pilot.units / max(skewness**2, 1e-9)), 1.0)
        found |= {"skewness": skewness, "pilot": replace(pilot, df=df)}
    return found | _shares(metric, control, found, summary)


def _of_cubes(
    metric: Metric, control: str, arms: Mapping[str, Moments], cubes: Mapping[str, Cubes]
) -> float | None:
    """What `_skewness` is of the scores, from the sums of products of three residuals.

    A score is a weighted sum of the columns, whose cube those products give. None: not summed, or
    past what a float holds.
    """
    held, products = arms[control], cubes.get(control)
    span = range(len(held.names))
    if not products or any(one is None or not math.isfinite(one) for one in products.values()):
        return None
    if any(not 1e-190 < held.c2[j][j] / held.n < 1e190 for j in span if held.c2[j][j]):
        return None  # a cube of such values is infinite or 0
    by = Fraction(0)
    if metric.kind == "ratio":
        by = Fraction(mean(held)) / Fraction(mean(held, 1))
    weights = [Fraction(1), -by][: len(metric.measured)]
    weights += [-_slope(metric, list(arms.values()), by)] if metric.adjusted else []
    off = [Fraction(one) / held.n for one in held.c1]  # from the residuals' centre to the mean
    third = Fraction(0)
    for i, j, k in product(span, repeat=3):
        moved = Fraction(products[tuple(sorted((i, j, k)))])
        moved -= sum(
            off[a] * Fraction(held.c2[b][c]) for a, b, c in ((i, j, k), (j, i, k), (k, i, j))
        )
        moved += 2 * held.n * off[i] * off[j] * off[k]
        third += weights[i] * weights[j] * weights[k] * moved
    square = float(spread(held, list(enumerate(weights)))) * (held.n - 1) / held.n
    if not square:
        return None
    return round(float(third / held.n) / square**1.5, 9)


def _by_arm(sums: Mapping[Slice, Moments]) -> dict[str, Moments]:
    return {key.arm: held for key, held in sums.items()}


def _summed(
    data: object, spec: Spec, *, more: bool = False
) -> tuple[Summary, str, Mapping[str, Cubes], Mapping[str, int]]:
    """The sums of a table or log in a warehouse, taken there, and its control arm. With `more`, by
    arm: the sums that tell a skewness, and the clusters without a unit whose window is over.
    """
    data, spec = _with_arm(data, spec)
    names = spec.names(data.declares if _is_log(data) else None)
    if more:
        summary, cubes, waiting = _units.require(source_of(data), "pilot")(data, spec)
    else:
        summary, cubes, waiting = summary_of(data, spec), NO_CUBES, {}
    control = known_control(names["control"], summary.arms.units, names["arm"])
    return summary, control, cubes, waiting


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
        over = source.assigned().units[control] - source.waiting(metric).get(control, 0)
        return valued / max(over, valued, 1)
    every = source.arms.units[control]
    picked = every if source.trigger is None else source.trigger.arms.units[control]
    over = picked - source.waiting.get(Slice(metric.name, control), 0)
    return picked / every * (valued / max(over, valued))


def _shares(
    metric: Metric,
    control: str,
    found: Mapping[str, object],
    source: Summary | UnitTable,
    waiting: Mapping[str, int] = MappingProxyType({}),
) -> dict[str, object]:
    """The share of units and of clusters that are analysed, and the size of a cluster assigned.

    `waiting`: by arm, the clusters that would have a value once their units' windows are over.
    """
    pilot = found["pilot"]
    share = _eligible(metric, control, pilot.units, source)
    if share == 1.0 or pilot.clusters is None:
        return {"eligible": share}
    arms = source.assigned() if isinstance(source, UnitTable) else source.arms
    every = picked = arms.clusters[control]
    if isinstance(source, Summary) and source.trigger is not None:
        picked = source.trigger.arms.clusters[control]
    over = picked - waiting.get(control, 0)
    clusters = picked / every * (pilot.clusters / max(over, pilot.clusters))
    size = found["cluster_size"] * clusters / share
    return {"eligible": share, "clusters_eligible": clusters, "cluster_size": size}


def _pilot_table(
    data: object, spec: Spec, needs: Mapping[str, Needs] = NO_NEEDS
) -> tuple[UnitTable, str]:
    """The checked table, with an uptake column as one more metric, and its control arm."""
    data, spec = _with_arm(data, spec)
    uptake, log = getattr(spec.design, "uptake", None), _is_log(data)
    if stored := source_of(data):
        data, spec = _units.require(stored, "units")(data, spec)
    if uptake is not None:
        check_uptake_days(spec)
        days = spec.design.uptake_days
        spec = spec.replace(metrics=(*spec.metrics, conversion(uptake, name="(uptake)", days=days)))
        if log:  # a unit whose days to take up are not over has no value of it yet
            data = nw.from_native(data).drop_nulls(uptake).to_native()
    control = spec.names()["control"]
    table = check_table(data, spec, needs, (), control=control)
    # A boolean column spells its labels in lower case, whatever Python writes.
    return table, control if control in table.arms else control.lower()


def raised(variance: float, df: int) -> float:
    """The upper confidence bound of a variance measured with that many degrees of freedom."""
    return variance * df / float(special.chdtri(df, CONFIDENCE))


def _allowed(metric: Metric, variance: float, df: int) -> float:
    """The variance to plan with: raised, but for a conversion, whose rate alone is read."""
    return variance if metric.kind == "conversion" and not metric.adjusted else raised(variance, df)


def _gained(metric: Metric, left: float, n: int, slopes: int = 1) -> float:
    """The correlation that covariates are believed to have, when this share of the variance is left.

    Each fitted slope takes away 1 / (n - 1) of it, though its column be noise.
    """
    if left <= 1e-12:
        _refuse_pilot(metric, "covariate", "the covariate repeats the outcome")
    return math.sqrt(max(0.0, 1.0 - left * (n - 1) / (n - 1 - slopes)))


def _values(metric: Metric, table: UnitTable, control: str) -> dict[str, np.ndarray]:
    """A metric's columns for the units of control with a value, and which `rows` they are."""
    found = table.values(None, metric)
    rows = np.flatnonzero(
        (table.arm == table.arms.index(control)) & ~np.isnan(found[metric.outcome])
    )
    return {name: column[rows] for name, column in found.items()} | {"rows": rows}


def _score(metric: Metric, average: float, known: Mapping[str, np.ndarray]) -> np.ndarray:
    """What each unit adds to the average over the others; of a ratio, by the delta method."""
    if metric.kind != "ratio":
        return _centred(known[metric.outcome])
    below = known[metric.denominator]
    return _centred((known[metric.outcome] - average * below) / below.mean())


def _centred(values: np.ndarray) -> np.ndarray:
    """The values about their mean, twice: far from 0 the first mean is off by its rounding."""
    values = values - values.mean()
    return values - values.mean()


def _fitted(
    metric: Metric, control: str, average: float, table: UnitTable, sums: Mapping[str, Moments]
) -> tuple[np.ndarray, int]:
    """What the regression that `analyze` fits over all arms leaves of control's scores, and how many
    slopes that takes.
    """
    arms = [control, *(arm for arm, one in sums.items() if arm != control and one.n > 1)]
    rows = [np.flatnonzero(table.arm == table.arms.index(arm)) for arm in arms]
    residuals = _units.require("covariate", "residuals")
    left, slopes = residuals(metric, [sums[arm] for arm in arms], rows, table.values(None, metric))
    if metric.kind != "ratio":
        return left[0], slopes
    return (left[0] - average * left[1]) / mean(sums[control], 1), slopes


def size_of(values: np.ndarray) -> float:
    """The root mean square, whose squares do not leave the floats."""
    largest = float(np.abs(values).max(initial=0.0))
    return largest * math.sqrt(_mean_square(values / largest)) if largest else 0.0


def _differ(values: np.ndarray, size: float | None = None) -> bool:
    """Whether values differ by more than their rounding, however small they are; `size` is that of
    what they are left of, if not their own.
    """
    largest = float(np.abs(values).max(initial=0.0))
    if not largest:
        return False
    level = abs(float((values / largest).mean())) if size is None else size / largest
    return float(_centred(values / largest).std()) > ALIKE * level


def _mean_square(values: np.ndarray) -> float:
    return float(np.mean(values * values))


def _skewness(left: np.ndarray) -> float:
    left = left / math.sqrt(_mean_square(left))
    return round(float(np.mean(left**3)), 9)  # the order of the rows changes the last digits


def _settled(average: float, score: np.ndarray, left: np.ndarray, skewness: float | None) -> float:
    """`Pilot.df`, from how much each unit moves the variance over the squared average; `left` is what
    the covariates leave of the scores.

    The size needed goes with that quotient, and its error with the fourth power of the values. Of a
    long tail a sample shows too little for that; units over the squared skewness then tells how
    far sizes were off for simulated pilots of incomes and of few buyers.
    """
    left = left / math.sqrt(_mean_square(left))
    spread = float((left * left - 2.0 * score / average).var())
    # Of two values, the one can move the variance as it moves the squared average.
    found = 2.0 * len(left) / max(spread, 1e-9)
    if skewness is not None:
        found = min(found, len(left) / max(skewness * skewness, 1e-9))
    return max(round(found, 6), 1.0)  # the order of the rows changes the last digits


def _unclustered(
    metric: Metric, control: str, arms: Mapping[str, Moments], *, differ: bool = False
) -> dict[str, object]:
    """A baseline from sums: with a covariate, what it leaves of the variance (§1.3 steps 1-3).

    `differ`: the values are known not to be one, though their variance be too small for a float.
    """
    held = arms[control]
    _check_enough(metric, held.n, "units")
    ratio = metric.kind == "ratio"
    top, bottom = Fraction(mean(held)), Fraction(1)
    if ratio:
        bottom = Fraction(_positive_denominator(metric, mean(held, 1)))
    by = top / bottom if ratio else Fraction(0)
    weights = [Fraction(1), -by] if ratio else [Fraction(1)]
    raw = spread(held, list(enumerate(weights)))
    average = _positive(metric, float(top / bottom))
    variance = _varying(metric, float(raw / bottom**2), average, differ=differ or raw > 0)
    if metric.kind == "conversion" and not metric.adjusted:
        variance = average * (1.0 - average)
    # Of a Normal sample; the values say more where they are at hand.
    df = 2.0 * held.n / (2.0 + 4.0 * variance / average**2)
    if metric.kind == "conversion":
        df = 2.0 * held.n * average * (1.0 - average)
    pilot = Pilot(metric, variance, held.n, max(df, 1.0))
    found = {"kind": metric.kind, "average": average, "pilot": pilot}
    found["variance"] = _allowed(metric, variance, held.n - 1)
    if metric.adjusted:
        x, every = len(weights), list(arms.values())
        _check_enough(metric, min(one.n for one in every), "units", "every arm", least=2)
        if any(math.isnan(mean(one, x)) for one in every):
            ways = [f"covariate_missing={way!r}" for way in ("indicator", "mean")]
            route = " or ".join(f"metric={written(metric, way)}" for way in ways)
            value = metric.covariates[0]
            refuse("missing_values", field="covariate", value=value, route=route)
        left = spread(held, list(enumerate([*weights, -_slope(metric, every, by)])))
        found["rho"] = _gained(metric, float(left / raw), held.n)
    return found


def _slope(metric: Metric, arms: Sequence[Moments], by: Fraction) -> Fraction:
    """The covariate's slope over all arms, for a ratio that of its numerator less `by` times its
    denominator.
    """
    x = len(metric.measured)
    slopes = [slope(arms, x, y) for y in range(x)]
    if None in slopes:
        _refuse_pilot(metric, "covariate", "the covariate is the same for every unit")
    return Fraction(slopes[0]) - (by * Fraction(slopes[1]) if x > 1 else 0)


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
    size = size_of(outcome)
    if metric.kind == "ratio":
        denominator = values[metric.denominator]
        bottom = _positive_denominator(metric, denominator.mean())
        average, size = average / bottom, 2.0 * size
        outcome = outcome - average * denominator
    average = _positive(metric, float(average))
    with np.errstate(over="ignore", under="ignore"):
        variance = float(outcome.var(ddof=1)) / bottom**2
    variance = _varying(metric, variance, average, differ=_differ(outcome, size))
    centre = outcome.mean()
    means = np.bincount(cluster, weights=outcome) / sizes
    between = float((sizes * (means - centre) ** 2).sum()) / (count - 1)
    within = float(((outcome - means[cluster]) ** 2).sum()) / (n - count)
    typical = (n - float((sizes**2).sum()) / n) / (count - 1)
    icc = 0.0
    if between > within:
        icc = min((between - within) / (between + (typical - 1.0) * within), MOST_ALIKE)
    return {
        "kind": metric.kind,
        "average": average,
        "variance": raised(variance, count - 1),
        "cluster_size": n / count,
        "icc": icc,
        "cluster_size_cv": float(sizes.std() / sizes.mean()),
        "pilot": Pilot(metric, variance, n, count - 1.0, count),
    }


def _uptake(table: UnitTable, control: str) -> float:
    """The share that took up because of the encouragement, the same in every treatment arm.

    A unit whose window for uptake is not over has no value of it yet, so it is left out.
    """
    metric = table.metrics[-1]
    took = table.columns(metric)[metric.outcome]
    known = ~np.isnan(took)
    totals = np.bincount(table.arm[known], weights=took[known], minlength=len(table.arms))
    counts = np.bincount(table.arm[known], minlength=len(table.arms))
    if not counts.all():
        arm = table.arms[int(np.flatnonzero(counts == 0)[0])]
        reason = f"no unit of {arm} has its uptake window over by the last day"
        route = "a smaller uptake_days=, or data= with days past each unit's first exposure"
        refuse("out_of_range", field="uptake", value=metric.outcome, route=route, reason=reason)
    shares = {
        arm: Fraction(int(total), int(count))
        for arm, total, count in zip(table.arms, totals, counts, strict=True)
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


def _varying(metric: Metric, variance: float, average: float, *, differ: bool) -> float:
    """The variance, refused when it is none, is none that a float holds, or drowns the average."""
    if not differ:
        _refuse_pilot(metric, "data", "every unit has the same value")
    if not 0.0 < variance < math.inf:
        route = "data=<the table with the outcome in units nearer 1>"
        refuse("not_representable", field="data", value=metric.name, route=route)
    if average < math.sqrt(variance) * NEAR_ZERO:
        reason = "the average is so near 0 that no lift of it is found"
        details = {"average": average, "sd": math.sqrt(variance)}
        _refuse_pilot(metric, "data", reason, details)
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


def _refuse_pilot(
    metric: Metric, field: str, reason: str, details: Mapping[str, float] | None = None
) -> NoReturn:
    """Refuse units that a baseline cannot be read from."""
    route = "a typed baseline, such as incr.Baseline.mean(<mean>, <sd>), or data=<other units>"
    value = ", ".join(metric.covariates) if field == "covariate" else metric.name
    refuse("out_of_range", field=field, value=value, route=route, reason=reason, details=details)
