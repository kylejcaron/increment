"""Before an experiment: the size that tells two segments apart, and the power of `test`.

`Pair` is a baseline that `incr.sample_size`, `incr.power` and `incr.mde` take like any other; they
call `solve` for it. Section numbers are those of docs/development/methods/heterogeneity.md.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import ClassVar

import numpy as np
from scipy import special

from increment.closed_form import (
    MOST_LIFT,
    MOST_UNITS,
    NoEffect,
    PlannedTest,
    SizedPlan,
    chance,
    first_float,
    first_whole,
)
from increment.compare import DENSE
from increment.errors import check_alpha, check_fraction, check_number, keep, refuse
from increment.numerics import LOG_LARGEST, welch_df
from increment.pilot import Pilot, refuse_other
from increment.planning import Baseline, Plan, Request, arm_sizes, plan_for, refuse_effect


@dataclass(frozen=True, slots=True)
class Pair:
    """Two segments whose lifts are to be told apart: a baseline for `incr.sample_size`, `incr.power`
    and `incr.mde`.

    `lift` there is the first segment's change over the second's: with "us" first, us +10% and eu
    0% is `lift=0.10`; us +10% and eu +5% is 1.10 / 1.05 - 1 = 0.048, not 0.05. The sizes are those
    of the whole experiment, and `shares` says which part of it each segment is, such as
    {"us": 0.4, "eu": 0.3}. `baseline` is one for both segments, or one by segment.
    """

    baseline: Baseline | Mapping[str, Baseline]
    shares: Mapping[str, float]
    kind: ClassVar = "segment_pair"

    def __post_init__(self) -> None:
        """Refuse anything but two segments, their shares and their baselines."""
        shares, given = self.shares, self.baseline
        if not isinstance(shares, Mapping) or len(shares) != 2:
            route = "shares={'<a segment>': 0.4, '<the other>': 0.3}"
            refuse("invalid_option", field="shares", value=shares, route=route)
        shares = {name: check_fraction("shares", one, 0.3) for name, one in shares.items()}
        if (total := sum(shares.values())) > 1.0 + 1e-9:
            route, reason = "shares=<two that add up to 1 or less>", "they are parts of one whole"
            refuse("out_of_range", field="shares", value=total, route=route, reason=reason)
        by_segment = given if isinstance(given, Mapping) else dict.fromkeys(shares, given)
        if by_segment.keys() != shares.keys() or not all(
            isinstance(one, Baseline) for one in by_segment.values()
        ):
            route = "baseline=incr.Baseline.mean(<mean>, <sd>), or one for each segment of shares="
            refuse("invalid_option", field="baseline", value=given, route=route)
        for one in by_segment.values():
            for name in ("uptake", "eligible"):
                if (value := getattr(one, name)) != 1.0:
                    route = f"a baseline without {name}="
                    reason = "segments are compared on all the units assigned"
                    refuse("unsupported", field=name, value=value, route=route, reason=reason)
        keep(self, shares=shares, baseline={name: by_segment[name] for name in shares})

    @property
    def _least(self) -> Baseline | None:
        """The segment's baseline that says the least of its size; None where neither was read."""
        read = [one for one in self.baseline.values() if one.pilot is not None]
        return min(read, key=lambda one: one.pilot.df, default=None)

    @property
    def pilot(self) -> Pilot | None:
        """The units that a plan rests on: of the two baselines', those that say the least."""
        return None if self._least is None else self._least.pilot

    @property
    def variance(self) -> float | None:
        """Of the baseline read from those units."""
        return None if self._least is None else self._least.variance


def solve(request: Request) -> Plan:
    """The size, the power or the smallest effect of a comparison of two segments (§7.3)."""
    _check(request)
    pair, test, target = request.baseline, request.test, request.power or 0.8
    share = request.share
    model = PlannedTest(
        average=1.0, variance=1.0, rate=False, test=test, target=target, share=share
    )

    def power(arms: SizedPlan, lift: float) -> float | None:
        """None where a cell is too small to be analysed."""
        found = _variance(pair, arms, test.tail)
        return None if found is None else _power(math.log1p(lift), *found, request)

    if request.question == "size":
        lift = _check_lift(request)

        def enough(n_treatment: int) -> bool:
            found = power(SizedPlan(model, model.control_beside(n_treatment), n_treatment), lift)
            return found is not None and found >= target

        most = math.floor(MOST_UNITS * min(share, 1.0 - share))
        start = _first_guess(request, math.log1p(lift), target)
        found = first_whole(enough, min(max(start, 2), most), 2, most)
        if found is None:
            route, reason = "lift=<one further from 0>", "no arms that can be counted find it"
            refuse("out_of_range", field="lift", value=lift, route=route, reason=reason)
        arms = SizedPlan(model, model.control_beside(found), found)
        return plan_for(request, arms, lift, power(arms, lift))
    arms = SizedPlan(model, *arm_sizes(model, request))
    if _variance(pair, arms, test.tail) is None:
        route = "larger n_control= and n_treatment="
        reason = "a segment has too few units or clusters in an arm to be analysed"
        value = min(arms.n_control, arms.n_treatment)
        refuse("out_of_range", field="n_control", value=value, route=route, reason=reason)
    if request.question == "power":
        return plan_for(request, arms, request.lift, power(arms, request.lift))
    if (at_null := power(arms, 0.0)) >= target:
        refuse_effect(request, NoEffect("at_or_below_null_power", reached=at_null))
    farthest = MOST_LIFT if test.side != "less" else math.nextafter(-1.0, 0.0)
    if power(arms, farthest) < target:
        refuse_effect(request, NoEffect("unattainable"))
    lift = first_float(0.0, farthest, lambda one: power(arms, one) >= target)
    return plan_for(request, arms, lift, power(arms, lift))


def _check(request: Request) -> None:
    """What a comparison of segments cannot be combined with."""
    spec, metric = request.spec, request.metric
    reason = "two segments are compared once, on their lifts, with units assigned at random"
    faults = []
    if request.diff is not None:
        faults.append(("diff", request.diff, "lift=<a fraction> without diff="))
    if spec.design.kind != "randomized":
        faults.append(("design", spec.design.kind, "design=incr.Randomized(...)"))
    if spec.sequential is not None:
        faults.append(("sequential", spec.sequential.kind, "without sequential="))
    if request.test.null:
        faults.append(("margin", request.test.null, "a metric without a margin"))
    if metric is not None and (metric.kind == "quantile" or metric.method == "exact"):
        route = "a mean, a ratio, or a conversion without method='exact'"
        faults.append(("metric", metric.name, route))
    for field, value, route in faults[:1]:
        refuse("unsupported", field=field, value=value, route=route, reason=reason)
    for one in request.baseline.baseline.values():
        if metric is not None and one.pilot is not None:
            clustered = one.pilot.clusters is not None
            refuse_other(one.pilot.metric, metric, gains=bool(one.rho), designed=clustered)


def _check_lift(request: Request) -> float:
    """The lift asked about, which must lie where the test looks."""
    lift, side = request.lift, request.test.side
    looked_for = {"greater": lift > 0.0, "less": lift < 0.0}.get(side, lift != 0.0)
    if not looked_for:
        first, second = request.baseline.shares
        where = {"greater": "above", "less": "below"}.get(side, "other than")
        route = f"lift=<a number {where} 0>"
        reason = f"the test asks whether the lift in {first!r} is {where} that in {second!r}"
        refuse("conflicting_option", field="lift", value=lift, route=route, reason=reason)
    return lift


def _power(distance: float, variance: float, df: float, request: Request) -> float:
    """The chance to tell the segments apart at a log distance, by Student's t at `df`."""
    if not distance:
        return request.test.level
    size = math.log(abs(distance)) - math.log(variance) / 2.0
    away = math.exp(size) if size < LOG_LARGEST else math.inf
    return chance(math.copysign(away, distance), request.test, df)


def _unit_variance(baseline: Baseline) -> float:
    """What one unit adds to the variance of a log mean; both arms are taken to be like control."""
    found = baseline.effective_variance / baseline.average / baseline.average
    if not 0.0 < found < math.inf:
        route = "the mean and the sd divided by the same power of ten"
        value = baseline.average
        refuse("not_representable", field="baseline", value=value, route=route)
    return found


def _variance(pair: Pair, arms: SizedPlan, tail: float) -> tuple[float, float] | None:
    """The variance of the log ratio of the two changes and its Welch-Satterthwaite degrees of
    freedom over the four cells; None where a cell is too small (§7.2).
    """
    cells = zip(
        *(_divided(n, pair.shares) for n in (arms.n_control, arms.n_treatment)), strict=True
    )
    total, df = 0.0, math.inf
    for baseline, (control, treatment) in zip(pair.baseline.values(), cells, strict=True):
        size, least = baseline.cluster_size, 2
        adjusted = baseline.rho or baseline.absorbed or size is not None
        if baseline.kind == "conversion" and not adjusted:
            # So that neither segment is left to the exact test, whose rows have no error.
            z = -float(special.ndtri(tail))
            least = 2 * max(DENSE[0], math.ceil(DENSE[1] * z**4))
        few = min(control, treatment)
        if few < least or (size is not None and math.ceil(few / size) < 2):
            return None
        unit = _unit_variance(baseline)
        for n in (treatment, control):
            # Its error rests on as many independent values as the cell has units or clusters.
            count = n if size is None else math.ceil(n / size)
            variance = unit / n
            df = welch_df(math.sqrt(total), df, math.sqrt(variance), count - 1)
            total += variance
    return total, df


def _divided(n: int, shares: Mapping[str, float]) -> list[int]:
    """An arm's units in each segment, whole, by Jefferson's highest averages (§7.2)."""
    parts = list(map(Fraction, shares.values()))
    parts.append(max(Fraction(0), 1 - sum(parts)))
    counts = [math.floor(n * part / sum(parts)) for part in parts]
    for _ in range(n - sum(counts)):
        gains = [part / (count + 1) for part, count in zip(parts, counts, strict=True)]
        counts[gains.index(max(gains))] += 1
    return counts[:2]


def _first_guess(request: Request, distance: float, target: float) -> int:
    """Treatment's units by formula, before cells are whole. The search starts here, and where it
    ends can depend on that by a few units (§7.3).
    """
    if chance(0.0, request.test, None) >= target:
        return 2
    reach = first_float(0.0, 100.0, lambda away: _reached(away, request) >= target)
    pair, share = request.baseline, request.share
    per_unit = sum(
        _unit_variance(one) / part
        for one, part in zip(pair.baseline.values(), pair.shares.values(), strict=True)
    )
    log_size = math.log(1.0 + share / (1.0 - share)) + math.log(per_unit)
    log_size += 2.0 * (math.log(reach) - math.log(abs(distance)))
    return math.ceil(math.exp(min(log_size, LOG_LARGEST)))


def _reached(away: float, request: Request) -> float:
    return chance(-away if request.test.side == "less" else away, request.test, None)


# The power of Cochran's test (§7.1)


def test_power(
    errors: Sequence[float],
    *,
    lifts: Sequence[float] | None = None,
    diffs: Sequence[float] | None = None,
    spread: float | None = None,
    alpha: float = 0.05,
) -> float:
    """The chance that `test` finds a difference between segments.

    It plans the test with each error taken as known, while `test` allows for errors measured on few
    units: below about 50 units an arm the chance is too high.

    `errors` are the standard errors the segments' effects would have: a result by segment of an
    earlier experiment has them as `log_lift_se`, of log(1 + lift), and `diff_se`. Say what is true of
    the segments in one of three ways: their `lifts`; their `diffs`; or the `spread` of their
    effects, a standard deviation on the scale of the errors, that of a lift being of its logarithm.
    With a `spread` and unequal errors the chance is approximate, and too high where the spread
    exceeds the errors.
    """
    alpha = check_alpha(alpha)
    given = {"lifts": lifts, "diffs": diffs, "spread": spread}
    named = [name for name, value in given.items() if value is not None]
    if len(named) != 1:
        code = "conflicting_option" if named else "missing_option"
        route = "lifts=[...] or diffs=[...] or spread=<a number>, one of them"
        refuse(code, field="lifts", value=lifts, route=route)
    se = np.array(_numbers("errors", errors, above=0.0))
    df = len(se) - 1
    if df < 1:
        refuse("out_of_range", field="errors", value=len(se), route="errors=<two or more>")
    beyond = float(special.chdtri(df, alpha))
    if spread is not None:
        spread = check_number("spread", spread)
        if spread < 0.0:
            refuse("out_of_range", field="spread", value=spread, route="spread=<at least 0>")
        variance = se * se
        if np.ptp(variance) < 1e-12 * variance.max():
            return float(special.chdtrc(df, beyond / (1.0 + (spread / se[0]) ** 2)))
        w = 1.0 / variance
        return _beyond(beyond, df, float(spread * spread * (w.sum() - (w * w).sum() / w.sum())))
    if lifts is not None:
        effects = [math.log1p(one) for one in _numbers("lifts", lifts, above=-1.0)]
    else:
        effects = _numbers("diffs", diffs)
    if len(effects) != len(se):
        route = f"{named[0]}=<one for each of errors=>"
        refuse("conflicting_option", field=named[0], value=len(effects), route=route)
    with np.errstate(over="ignore", invalid="ignore"):
        weights = (se.min() / se) ** 2
        centre = float((weights * effects).sum() / weights.sum())
        distance = math.hypot(*((np.array(effects) - centre) / se))
    return _beyond(beyond, df, distance * distance)


def _numbers(field: str, given: object, above: float = -math.inf) -> list[float]:
    """One number for each segment."""
    try:
        listed = list(given)
    except TypeError:
        route = f"{field}=[<a number for each segment>, ...]"
        refuse("invalid_option", field=field, value=given, route=route)
    return [check_number(field, one, above=above) for one in listed]


def _beyond(value: float, df: int, centre: float) -> float:
    """The upper tail of a chi-square moved by `centre`; SciPy has no number for a large one."""
    if not math.isfinite(centre) or math.sqrt(centre) >= math.sqrt(value) + 40.0:
        return 1.0
    if not centre:
        return float(special.chdtrc(df, value))
    from scipy import stats  # here, as it loads slowly and only sizing needs it

    return float(stats.ncx2.sf(value, df, centre))
