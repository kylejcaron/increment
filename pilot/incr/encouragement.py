"""An encouragement was assigned at random, and units chose for themselves whether to take it up.

Three effects per treatment arm: of assignment on each metric, which is the plain comparison
(`itt`); of assignment on uptake; and of taking up, on the people the encouragement moved to do so
(`late`), the first divided by the second. That last one holds if encouragement works through uptake
alone, which `exclusion=` states, and discourages nobody. Section numbers are those of
pilot/features/encouragement/method.md.
"""

import math
from dataclasses import replace
from fractions import Fraction
from functools import partial
from itertools import product
from typing import NamedTuple

from incr import compare
from incr.cells import (
    SIZE,
    TAKEN,
    UPTAKE,
    Cell,
    Effect,
    Key,
    Needs,
    Note,
    Reading,
    Row,
    Schema,
    Slice,
    Test,
)
from incr.compare import Estimate
from incr.design import Encouragement
from incr.errors import refuse
from incr.metrics import Metric, written
from incr.moments import Moments, exact_mean, mean
from incr.numerics import UNIT, welch_df
from incr.spec import Spec

NEAR = 2.0
# An effect on takers is noted when the z of uptake passes the least one by less than this: 98 in 100
# experiments whose true z is no more than the least are then noted. Today it is 1 (§2.1).
RESOLVED = 3.0  # errors from zero at which a mean of takers has a usable logarithm (§2.3)


def check(spec: Spec) -> None:
    """Refuse what cannot be answered beside an encouragement; one with looks has rules of its own."""
    if spec.sequential is not None:
        return
    design, faults = spec.design, []
    if spec.segment_correction not in (None, "none"):
        reason = "an encouragement's rows by segment are given as they are, none selected"
        route = "segment_correction='none' or without segment_correction="
        faults.append(("segment_correction", spec.segment_correction, route, reason))
    if spec.trend == "completed" and design.uptake_days is None:
        reason = "without uptake_days= the days for taking up are never over"
        route = "design=incr.Encouragement(..., uptake_days=<days>) or trend='cumulative'"
        faults.append(("trend", spec.trend, route, reason))
    if spec.trend == "daily" and design.exclusion is not None:
        reason = "one day's outcomes do not belong to the uptake of all days so far"
        route = "trend='cumulative' or design=incr.Encouragement(...) without exclusion="
        faults.append(("trend", spec.trend, route, reason))
    for metric in spec.metrics or ():
        margin = metric.margin_diff if metric.margin_lift is None else metric.margin_lift
        if metric.band is not None:
            reason = "it leaves out units by a rule of its own, and uptake is counted on them too"
            faults.append(("metrics", metric.name, f"without {written(metric)}", reason))
        elif metric.kind == "ratio" and design.exclusion is not None:
            reason = "the effect on takers divides a difference of means, and a ratio has none"
            route = f"metrics=[incr.mean({metric.outcome!r})] or "
            route += "design=incr.Encouragement(...) without exclusion="
            faults.append(("metrics", metric.name, route, reason))
        if margin is not None and spec.by is not None and spec.trend is None:
            field = "margin_diff" if metric.margin_lift is None else "margin_lift"
            reason = "an encouragement's rows by segment are tested against no effect"
            faults.append((field, margin, "without by=", reason))
    if faults:
        field, value, route, reason = faults[0]
        refuse("unsupported", field=field, value=value, route=route, reason=reason)


def needs(metric: Metric, spec: Spec, schema: Schema) -> Needs:
    """Uptake beside the metric, and the outcome of takers where their two means are shown.

    They are summed without `exclusion=` too, so that a summary still serves who declares it later.
    """
    for name in metric.covariates:
        if schema.get(name) == "category":
            route = f"{written(metric, 'covariate=<a column of numbers>')} or without covariate="
            reason = "beside an encouragement a covariate is one number per unit"
            refuse("unsupported", field="covariate", value=name, route=route, reason=reason)
    if metric.kind == "ratio":
        return Needs()
    plain = spec.design.cluster is None and not metric.adjusted
    return Needs(columns=(UPTAKE, TAKEN) if plain else (UPTAKE,))


def cells(reading: Reading, metric: Metric | None, spec: Spec) -> list[Cell]:
    """The cells of a metric, or without one those of uptake: by day, segment and arm."""
    found, design = [], spec.design
    arms = [arm for arm in reading.arms.units if arm != reading.control]
    for date, segment, arm in product(reading.dates or (None,), reading.segments or (None,), arms):
        name = metric and metric.name
        pair = tuple(
            reading.moments.get(Slice(name, one, segment, date)) for one in (reading.control, arm)
        )
        key = Key(name, arm, segment, date, "itt")
        if metric is None:
            found.append(_uptake(key._replace(estimand="uptake"), *pair, design))
            continue
        covariate = next(iter(metric.covariates), None)
        given = {"exact": metric.method == "exact", "covariate": covariate}
        found.append(compare.compare(key, metric.kind, *pair, **given))
        if design.exclusion is not None and metric.kind != "ratio":
            late = key._replace(estimand="late")
            cell = _late(late, *pair, design, covariate)
            found.append(replace(cell, family="follows", leader="itt"))
    if metric is None:
        found[0] = replace(found[0], notes=(*_about_uptake(spec), *found[0].notes))
    return found


def _about_uptake(spec: Spec) -> list[Note]:
    """What to know of the whole call."""
    notes = []
    if spec.design.exclusion is None:
        message = "the effect on takers is left out: it needs your word that encouragement works "
        message += "through uptake alone. Add exclusion='<why>' to incr.Encouragement(...)"
        notes.append(Note("late_needs_exclusion", message))
    if spec.trend is not None and spec.design.uptake_days is None:
        message = "without uptake_days= the takers of later days are other people than the first"
        notes.append(Note("uptake_unwindowed", message))
    return notes


# Uptake: the first stage (§2.1, §2.2)


class Stage(NamedTuple):
    """What assignment did to uptake in one arm."""

    rates: tuple[Fraction, Fraction]  # the shares of units that took up: control, treatment
    gain: Fraction  # their difference
    estimate: Estimate  # the same with its error; df None: Normal

    @property
    def z(self) -> float:
        """The gain over its error, infinite when it has none."""
        point, se, _ = self.estimate
        return point / se if se else math.copysign(math.inf, point) if point else 0.0


def _stage(control: Moments, treatment: Moments) -> Stage:
    pair = control, treatment
    rates = tuple(_per_unit(arm, _at(arm, UPTAKE)) for arm in pair)
    errors = [_error(arm, _share(arm, _at(arm, UPTAKE), Fraction(1))) for arm in pair]
    gain = rates[1] - rates[0]
    return Stage(rates, gain, _estimate(gain, errors, pair))


def _uptake(
    key: Key, control: Moments | None, treatment: Moments | None, design: Encouragement
) -> Cell:
    """The difference in uptake, and its lift where control took up too: always the whole level."""
    if reason := compare.fault(key, "mean", control, treatment):
        return replace(compare.unavailable(key, reason), family="apart")
    stage = _stage(control, treatment)
    if design.one_sided and stage.rates[0]:
        route = "design=incr.Encouragement(...) without one_sided="
        route += " or data=<the table without the uptake of control>"
        value, details = design.uptake, {"arm": key.arm, "share": float(stage.rates[0])}
        refuse("control_took_up", field="one_sided", value=value, route=route, details=details)
    shares = dict(zip(("control", "treatment"), map(float, stage.rates), strict=True))
    known = Row(key=key, method="wald", **_counts(control, treatment), **shares)
    if control.units is None:
        lift = compare.compare(key, "mean", control, treatment).cut
    else:
        known, lift = replace(known, reason="unsupported_construction"), None

    def cut(test: Test) -> Row:
        test = replace(test, scale="diff")
        row = lift and lift(test)
        if row and row.lift:
            return replace(row, **_counts(control, treatment), **shares)
        # Today the difference is Normal where there is no lift, and Welch's t beside one (§2.2).
        base = replace(known, reason=row.reason) if row else known
        return compare.unit_row(base, None, stage.estimate, test)

    notes = ()
    if not stage.rates[0] and not design.one_sided:
        message = "nobody took up without encouragement, so the effect on takers is that on "
        message += "everyone who took up"
        notes = (_note(key, "no_uptake_in_control", message),)
    return Cell(key, cut, family="apart", notes=notes)


# The effect on takers (§2.3, §2.4)


def _late(
    key: Key,
    control: Moments | None,
    treatment: Moments | None,
    design: Encouragement,
    covariate: str | None,
) -> Cell:
    """The effect of taking up on those the encouragement moved: one difference over another.

    With a covariate the difference in outcome is the adjusted one, and uptake stays as it is.
    """
    if reason := compare.fault(key, "mean", control, treatment):
        return compare.unavailable(key, reason)
    pair, x, theta = (control, treatment), None, None
    if covariate is not None:
        x = _at(control, covariate)
        if any(math.isnan(mean(arm, x)) for arm in pair):
            return compare.unavailable(key, "missing_covariate")
        slope = compare.slope(pair, x)
        if slope is None:
            return compare.unavailable(key, "constant_covariate")
        if not math.isfinite(slope):
            return compare.unavailable(key, "not_representable")
        theta = Fraction(slope)
    stage, least = _stage(*pair), design.min_first_stage_z
    first = {"first_stage": stage.estimate.point, "first_stage_se": stage.estimate.se}
    first["first_stage_z"] = stage.z if math.isfinite(stage.z) else None
    known = Row(key=key, method="wald", scale="diff", extra=first, **_counts(*pair))
    if stage.z < least:
        reason = "negative_first_stage" if stage.z <= -least else "weak_first_stage"
        return Cell(key, lambda _: replace(known, reason=reason))
    diff = _wald(pair, stage, x, theta)
    notes, log = _late_notes(key, stage, design, diff, theta and _wald(pair, stage)), None
    known = replace(known, reason="unsupported_construction")
    if TAKEN in control.names:
        means, log = _takers(pair, stage)
        shown = dict(zip(("control", "treatment"), map(compare.as_float, means), strict=True))
        known = replace(known, reason=log if isinstance(log, str) else None, **shown)
    log = log if isinstance(log, Estimate) else None
    return Cell(key, partial(_late_row, known, log, diff), notes=notes)


def _wald(
    pair: tuple[Moments, Moments], stage: Stage, x: int | None = None, theta: Fraction | None = None
) -> Estimate:
    """The effect on takers, with the error of what each unit's outcome is beyond its uptake's."""
    one, other = (_per_unit(arm, 0) for arm in pair)
    if theta is not None:
        one, other = (exact_mean(arm) - theta * exact_mean(arm, x) for arm in pair)
    effect = (other - one) / stage.gain
    errors = []
    for arm in pair:
        weights = _share(arm, 0, 1 / stage.gain)
        weights += _share(arm, _at(arm, UPTAKE), -effect / stage.gain)
        weights += [] if theta is None else [(x, -theta / stage.gain)]
        errors.append(_error(arm, weights))
    return _estimate(effect, errors, pair)


def _takers(
    pair: tuple[Moments, Moments], stage: Stage
) -> tuple[tuple[Fraction, Fraction], Estimate | str]:
    """The mean outcome of the people moved, without and with taking up, and the log of their
    ratio, or why there is none.

    Who did not take up is, in control, the people moved and those nobody moves; in treatment only
    the latter. So the difference between the arms is the people moved, times how many they are.
    """
    y, taken = 0, _at(pair[0], TAKEN)
    left = [exact_mean(arm, y) - exact_mean(arm, taken) for arm in pair]
    without = left[0] - left[1]
    beside = exact_mean(pair[1], taken) - exact_mean(pair[0], taken)
    means = without / stage.gain, beside / stage.gain
    one = Fraction(1)
    for total, weights in ((without, [(y, one), (taken, -one)]), (beside, [(taken, one)])):
        if total <= 0:
            return means, "nonpositive_mean"
        if float(total) < RESOLVED * math.hypot(*(_error(arm, weights) for arm in pair)):
            return means, "unreliable_lift"
    weights = [(y, 1 / without), (taken, 1 / beside - 1 / without)]
    se = math.hypot(*(_error(arm, weights) for arm in pair))
    if not se:
        return means, "zero_variance"
    return means, Estimate(compare.log_ratio(beside / without), se, None)


def _late_row(known: Row, log: Estimate | None, diff: Estimate, test: Test) -> Row:
    """The row under a test: both scales have the ends the test asks of the scale that is shown."""
    row = compare.unit_row(known, log, diff, replace(test, scale="diff", use="alone"))
    if not (test.opens and diff.se):
        return row
    confidence = 1.0 - test.spent(clustered=known.clusters is not None)

    def opened(effect: Effect) -> Effect:
        lower, upper = test.shown(effect.lower, effect.upper)
        return replace(effect, lower=lower, upper=upper, confidence=confidence)

    return replace(
        row, lift=row.lift and opened(row.lift), diff=opened(row.diff), reason="one_sided"
    )


def _late_notes(
    key: Key, stage: Stage, design: Encouragement, diff: Estimate, plain: Estimate | None
) -> tuple[Note, ...]:
    """What makes an effect on takers doubtful; `plain` is the one without the covariate."""
    notes, least = (), design.min_first_stage_z
    if stage.z < least + NEAR:
        message = (
            "uptake passed min_first_stage_z only narrowly. If it truly moves this little, the "
        )
        message += (
            "effect on takers and its interval lean toward the plain difference between takers "
        )
        message += "and others, and a 95% interval can hold the truth in fewer than 80 of 100 "
        message += "experiments: decide on the effect of assignment, 'itt'"
        details = {"first_stage_z": stage.z, "min_first_stage_z": least}
        notes += (_note(key, "near_weak_first_stage", message, **details),)
    if plain and diff.se > plain.se:
        message = "the covariate widened this interval: it says more of uptake than of the outcome"
        notes += (_note(key, "covariate_widens", message, se=diff.se, se_without=plain.se),)
    return notes


# Sums per arm, of units or of whole clusters


def _at(arm: Moments, name: str) -> int:
    return arm.names.index(name)


def _per_unit(arm: Moments, column: int) -> Fraction:
    """The mean of a column over the units, inside clusters too."""
    of = exact_mean(arm, column)
    return of if arm.units is None else of / exact_mean(arm, _at(arm, SIZE))


def _share(arm: Moments, column: int, weight: Fraction) -> list[tuple[int, Fraction]]:
    """What the columns weigh in `weight` times `_per_unit`, to first order."""
    if arm.units is None:
        return [(column, weight)]
    size = _at(arm, SIZE)
    weight /= exact_mean(arm, size)
    return [(column, weight), (size, -weight * _per_unit(arm, column))]


def _error(arm: Moments, weights: list[tuple[int, Fraction]]) -> float:
    """The standard error of a weighted sum; one that rounding explains is none (§2.3)."""
    return compare.error_of(arm, weights, (4.0 + math.sqrt(arm.n)) * 2.0 * UNIT)


def _estimate(point: Fraction, errors: list[float], pair: tuple[Moments, Moments]) -> Estimate:
    """An estimate from both arms' errors: Normal over units, Welch's t over clusters."""
    df = None
    if pair[0].units is not None and any(errors):
        df = welch_df(errors[0], pair[0].n - 1, errors[1], pair[1].n - 1)
    return Estimate(compare.as_float(point), math.hypot(*errors), df)


def _counts(control: Moments, treatment: Moments) -> dict[str, object]:
    """A row's units, and its clusters if whole ones were assigned."""
    if control.units is None:
        return {"n_control": control.n, "n_treatment": treatment.n}
    units = {"n_control": control.units, "n_treatment": treatment.units}
    return units | {"clusters": (control.n, treatment.n)}


def _note(key: Key, code: str, message: str, **details: object) -> Note:
    return Note(code, message, key.metric, key.arm, key.segment, key.date, details)
