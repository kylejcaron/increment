"""Arms compared at a quantile of the outcome, such as the 0.9 quantile of latency, and its sizing.

The quantile of an arm lies between two of its values in order, whose ranks follow from the binomial
distribution whatever the outcome's own is. The lift takes both arms' brackets on the log scale.
Section numbers are those of docs/development/methods/quantile.md, or planning.md where it says so.
"""

import math
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache, cached_property, partial
from typing import ClassVar, NamedTuple, NoReturn

import numpy as np
from scipy import special

from increment.cells import (
    REASONS,
    Cell,
    Effect,
    Key,
    Needs,
    Note,
    Reading,
    Row,
    Schema,
    Test,
    note_on,
)
from increment.closed_form import Effects, NoEffect, PlannedTest, Shift, SizedPlan
from increment.compare import UNRELIABLE, log_ratio, verdict
from increment.errors import OutOfRange, refuse
from increment.metrics import Metric, written
from increment.numerics import ALIKE, critical, lift_interval
from increment.pilot import Pilot, values_of
from increment.planning import (
    Plan,
    Request,
    arm_sizes,
    check_side,
    plan_for,
    refuse_effect,
)
from increment.spec import Spec
from increment.summary import Summary

RESOLVED = 12  # repeated values within the ranks from which ties no longer move the quantile (§3.3)
LEAST_P, MOST_P = 1e-300, math.nextafter(1.0, 0.0)  # where the search for a p-value ends (§4.3)
WIDENED = 1.05  # how much wider than without its ties an interval is noted from
FEWEST = 20  # analysed units an arm is planned with (planning §2.1)
LARGEST = 2**40  # analysed units per arm at which the search for a size ends (planning §3.4)


def check(spec: Spec) -> None:
    """Refuse what no quantile's row can be given for (§7)."""
    quantiles = [metric for metric in spec.metrics if metric.kind == "quantile"]
    # A guard takes its side from its margin, so only one without asks the spec's alternative.
    plain = next((metric for metric in quantiles if metric.margin_lift is None), None)
    metric = plain or quantiles[0]
    left_out = f"without {written(metric)}"
    by_segment = "without by=, in one call per segment: data=<its rows>"
    by_day = "without trend=, in one call per day: data=<the rows up to it>"
    faults = [
        ("by", spec.by, by_segment, "a percentile by segment is not built yet"),
        ("trend", spec.trend, by_day, "a percentile by day is not built yet"),
        (
            "sequential",
            spec.sequential,
            "without sequential=",
            "a quantile is read once, at the end",
        ),
    ]
    if spec.alternative != "two-sided" and plain is not None:
        reason = "a quantile's interval is two-sided"
        faults += [("alternative", spec.alternative, "alternative='two-sided'", reason)]
    if spec.design.kind != "randomized":
        reason = "a quantile compares units assigned at random, one by one"
        faults += [("design", spec.design.kind, "design=incr.Randomized()", reason)]
    for field, value, route, reason in faults:
        if value is not None:
            route = f"{route} or {left_out}"
            refuse("unsupported", field=field, value=value, route=route, reason=reason)


def needs(metric: Metric, spec: Spec, schema: Schema) -> Needs:
    """Every unit's value: no sum holds a quantile."""
    return Needs(moments=False, values=True)


def cells(reading: Reading, metric: Metric, spec: Spec) -> list[Cell]:
    """One cell per treatment arm, each arm's values put in order once."""
    values = reading.values(metric, None)[metric.outcome]
    kept = ~np.isnan(values)
    samples = {
        arm: SortedValues(values[kept & (reading.units.arm == arm)], metric.q) if units else None
        for arm, units in reading.arms.units.items()
    }
    control = samples.pop(reading.control)
    return [_cell(Key(metric.name, arm), control, sample) for arm, sample in samples.items()]


def remarks(rows: Iterable[Row]) -> list[Note]:
    """A note on each row whose interval ties made clearly wider (§3.4)."""
    notes = []
    for row in rows:
        if row.method != "order_statistic" or row.lift is None:
            continue
        usual = row.extra["classical_se"]
        by = row.lift.se / usual if usual else None
        if by is None or by >= WIDENED:
            wide = "has a width only" if by is None else f"is {by:.2g} times as wide as usual"
            text = f"its interval {wide} because many units share the values around the percentile"
            notes.append(note_on(row.key, "tied_values", text, times=by))
    return notes


# One arm


def ranks(n: int, q: float, level: float) -> tuple[int, int] | None:
    """The ranks, from 1, that n units' quantile lies between but for half the level on each side.

    None for an arm too small to have them (§3.2).
    """

    def at_most(k: int) -> float:
        """The chance that at most k units lie below the quantile."""
        return special.betaincc(k + 1, n - k, q)

    def all_but(k: int) -> float:
        """The chance that all but at most k lie below: read with q, as 1 - q would be rounded."""
        return special.betainc(n - k, k + 1, q)

    low = bisect_right(range(n), level / 2.0, key=at_most)
    high = n + 1 - bisect_right(range(n), level / 2.0, key=all_but)
    return (low, high) if low >= 1 and high <= n else None


def fewest(q: float, level: float) -> int | None:
    """The fewest units that have ranks; None when they are more than any plan counts."""
    n = math.log(level / 2.0) / math.log1p(-min(q, 1.0 - q))
    if n > LARGEST:
        return None
    n = max(1, math.ceil(n) - 1)
    while ranks(n, q, level) is None:
        n += 1
    return n


class Grain(NamedTuple):
    """How finely the outcome was recorded around the quantile (§3.3)."""

    gap: float  # from the quantile to the nearest other value, on the log scale
    step: float  # between repeated values, times the share of units whose value is repeated
    repeated: int
    # how many repeated values lie within the ranks of level 0.05, whatever the test's


class Width(NamedTuple):
    """Half the width of an arm's interval on the log scale, at one level."""

    half: float
    classical: float  # without the allowance for ties: Woodruff's interval
    reason: str | None = None  # why there is none, a word of REASONS


class SortedValues:
    """One arm's values in order, and their quantile."""

    def __init__(self, values: np.ndarray, q: float) -> None:
        self.q, self.n, self.values = q, len(values), np.sort(values)
        self.point = float(np.quantile(self.values, q)) if self.n else math.nan

    @cached_property
    def grain(self) -> Grain:
        """Needed only where values are tied."""
        point = self.point
        distinct, counts = np.unique(self.values, return_counts=True)
        beside = [*distinct[distinct < point][-1:], *distinct[distinct > point][:1]]
        gaps = [abs(math.log(value) - math.log(point)) for value in beside if min(value, point) > 0]
        again = distinct[counts > 1]
        below, above = np.searchsorted(again, point, "right"), np.searchsorted(again, point)
        near = again[max(below - 2, 0) : above + 2]  # one beyond those next to the quantile
        step = float(np.diff(near).min()) if len(near) > 1 else 0.0
        repeated, within = 0, self.within(0.05)
        if within is not None:
            repeated = int(np.count_nonzero((again >= within[0]) & (again <= within[-1])))
        share = int(counts[counts > 1].sum()) / self.n
        return Grain(min(gaps, default=0.0), share * step, repeated)

    def within(self, level: float) -> np.ndarray | None:
        """The values from one rank to the other; None without ranks."""
        found = ranks(self.n, self.q, level)
        return None if found is None else self.values[found[0] - 1 : found[1]]

    def width(self, level: float) -> Width:
        """The interval's width at a level, or why there is none (§3.4)."""
        within = self.within(level)
        if within is None:
            return Width(math.nan, math.nan, "too_few_for_quantile")
        if min(self.point, within[0]) <= 0.0:
            return Width(math.nan, math.nan, "nonpositive_quantile")
        half = classical = float(half_width(self.point, within[0], within[-1]))
        if _tied(within):
            half = float(half_width(self.point, within[0], within[-1], self.grain))
            if math.isnan(half):
                return Width(math.nan, math.nan, "nonpositive_quantile")
        return Width(half, classical, None if half > ALIKE else "zero_variance")


def _tied(values: np.ndarray) -> bool:
    return bool((values[1:] == values[:-1]).any())


def half_width(
    point: np.ndarray, low: np.ndarray, high: np.ndarray, grain: Grain | None = None
) -> np.ndarray:
    """Half the log width between two ends; NaN where an end is not above zero.

    `grain` is given where values between the ends are tied. The quantile of rounded data can sit
    off the middle of its ranks, so the interval then reaches a little past both ends, on each side
    of the quantile alike (§3.4, §12).
    """
    if grain is None or grain.repeated >= RESOLVED:
        return (_log(high) - _log(low)) / 2.0
    beyond, centre = np.minimum(grain.step, high - low) / 4.0, _log(point)
    reach = np.maximum(centre - _log(low - beyond), _log(high + beyond) - centre)
    return np.maximum(reach, grain.gap)


def _log(value: np.ndarray) -> np.ndarray:
    return np.log(np.where(np.greater(value, 0.0), value, math.nan))


# Two arms


def _cell(key: Key, control: SortedValues | None, treatment: SortedValues | None) -> Cell:
    """The comparison of one treatment arm; None for an arm without units."""
    both = (control, treatment)
    known = Row(key=key, method="order_statistic")
    counted = None
    if None in both:
        counted = "no_units"
    elif not control.n or not treatment.n:
        counted = "no_values"
    if counted:
        return Cell(key, lambda _: replace(known, reason=counted), reason=counted)
    known = replace(
        known,
        n_control=control.n,
        n_treatment=treatment.n,
        control=control.point,
        treatment=treatment.point,
    )
    # A p-value is of no level, so one search per side and null serves every cut.
    return Cell(key, partial(_row, known, control, treatment, cache(partial(_p_value, *both))))


def _row(
    known: Row,
    control: SortedValues,
    treatment: SortedValues,
    p_value: Callable[[str, float], float],
    test: Test,
) -> Row:
    """The lift at a test's level, against its null on its side."""
    # Each end of the interval is a test at the tail, so one side reads it at twice its level.
    level, z = 2.0 * test.tail, critical(test.tail, None)
    one, other = control.width(level), treatment.width(level)
    if reason := one.reason or other.reason:
        needed = {}
        if reason == "too_few_for_quantile":
            needed = {"least_units": fewest(control.q, level)}
        return replace(known, reason=reason, extra=needed)
    se = math.hypot(other.half / z, one.half / z)
    if se >= UNRELIABLE:
        return replace(known, reason="unreliable_lift")
    log = log_ratio(Fraction(treatment.point) / Fraction(control.point))
    try:
        lift, lower, upper = lift_interval(log, se, None, test.tail)
    except OutOfRange:  # one bad arm must not take the other metrics with it
        return replace(known, reason="not_representable")
    ends = test.shown(lower, upper)
    rejected, direction = verdict((ends,), test.null, test.side)
    return replace(
        known,
        lift=Effect(lift, se, None, *ends, test.confidence(*ends, test.spent())),
        p_value=p_value(test.side, test.null),
        rejected=rejected,
        direction=direction,
        reason="one_sided" if test.opens else known.reason,
        extra={"classical_se": math.hypot(other.classical / z, one.classical / z)},
    )


def _p_value(control: SortedValues, treatment: SortedValues, side: str, null: float) -> float:
    """The smallest level of a test of the lift against `null` at which it is rejected (§4.3).

    One side takes half of the two-sided level, or the rest of it. Halving the logarithm of the
    level ends at twice a binomial tail or just above it. So a p-value that ties exactly with a
    family's cut is not selected.
    """
    ratio = Fraction(treatment.point) / (Fraction(control.point) * (1 + Fraction(null)))
    estimate = log_ratio(ratio)

    def left_out(level: float) -> bool:
        half = math.hypot(control.width(level).half, treatment.width(level).half)
        return abs(estimate) > half

    low, high, log_low, log_high = LEAST_P, MOST_P, math.log(LEAST_P), math.log(MOST_P)
    if left_out(LEAST_P):
        high = LEAST_P
    elif not left_out(MOST_P):
        high = 1.0
    else:
        for _ in range(60):
            log_middle = (log_low + log_high) / 2.0
            middle = math.exp(log_middle)
            if not low < middle < high:
                break
            if left_out(middle):
                high, log_high = middle, log_middle
            else:
                low, log_low = middle, log_middle
    if side == "two-sided":
        return high
    tested = estimate > 0.0 if side == "greater" else estimate < 0.0
    return high / 2.0 if tested else 1.0 - high / 2.0


# Sizing (planning §3.4)


@dataclass(frozen=True, slots=True, eq=False)
class QuantileBaseline:
    """A quantile before the experiment: every value of control, as no average and spread serve it.

    `incr.Baseline.from_data(<table>, incr.quantile(...))` makes it.
    """

    q: float
    values: np.ndarray
    eligible: float = 1.0  # the share of assigned units that are analysed
    pilot: Pilot | None = None  # what the values tell of the size needed

    kind: ClassVar[str] = "quantile"


def baseline(data: object, metric: Metric, spec: Spec) -> QuantileBaseline:
    """The values of the control arm, or of every unit of a table without arms."""
    if isinstance(data, Summary):
        route, reason = "data=<the table with one row per unit>", "no sum holds a quantile"
        refuse("unsupported", field="data", value=data, route=route, reason=reason)
    values, eligible = values_of(data, metric, spec)
    if len(values) < 2:
        _refuse_pilot(metric.name, "control needs two or more units with a value")
    if reason := SortedValues(values, metric.q).width(0.05).reason:
        _refuse_pilot(metric.name, REASONS[reason])
    low, high = ranks(len(values), metric.q, 0.05)
    # The width is a sum of high - low gaps between values, and the size needed goes with its square:
    # it is as unsure as a Normal variance with half as many degrees of freedom.
    rests = Pilot(metric=metric, variance=1.0, units=len(values), df=(high - low) / 2.0)
    return QuantileBaseline(metric.q, values, eligible, rests)


def solve(request: Request) -> Plan:
    """The size, power or smallest effect of a test of a quantile."""
    pilot = _pilot(request)
    model = PlannedTest(
        average=pilot.sample.point,
        variance=math.nan,  # never read: the error at each size comes from the pilot's values
        rate=False,
        eligible=request.baseline.eligible,
        fewest=FEWEST,
        guarded=True,
        rising=True,
        test=request.test,
        target=request.power or 0.8,
        share=request.share,
    )
    if request.question == "size":
        arms, shift, set_by = _smallest(model, pilot, request)
        return replace(plan_for(request, arms, request.lift, arms.power(shift)), set_by=set_by)
    arms = QuantileArms(model, *arm_sizes(model, request), pilot)
    _check_sizes(arms)
    if request.question == "power":
        return plan_for(request, arms, request.lift, arms.power(model.shift(request.lift)))
    try:
        lift, found = Effects(arms).smallest()
    except NoEffect as lost:
        refuse_effect(request, lost)
    return plan_for(request, arms, lift, found)


def _pilot(request: Request) -> "QuantileSpread":
    """The baseline at the level of the test, once what is asked fits it."""
    given, test, metric = request.baseline, request.test, request.metric
    if getattr(given, "q", None) is None:
        route = "baseline=incr.Baseline.from_data(<past units>, incr.quantile(...))"
        reason = "a quantile is sized from the values of past units, and this one keeps none"
        refuse("conflicting_option", field="baseline", value=given, route=route, reason=reason)
    if test.side != "two-sided" and not test.null:
        route, reason = "alternative='two-sided'", "a quantile's interval is two-sided"
        refuse("unsupported", field="alternative", value=test.side, route=route, reason=reason)
    if request.diff is not None:
        route = "lift=<a fraction of control's quantile>"
        reason = "a quantile is compared by its lift"
        refuse("unsupported", field="diff", value=request.diff, route=route, reason=reason)
    sample, level = SortedValues(given.values, given.q), 2.0 * test.tail
    if reason := sample.width(level).reason:
        _refuse_pilot(None if metric is None else metric.name, REASONS[reason])
    return QuantileSpread(sample, level)


def _refuse_pilot(name: str | None, reason: str) -> NoReturn:
    route = "data=<a table with more units, or of an outcome above zero>"
    refuse("out_of_range", field="data", value=name, route=route, reason=reason)


class QuantileSpread:
    """How far arms of any size would spread, read from the values of one."""

    def __init__(self, sample: SortedValues, level: float) -> None:
        self.sample, self.level = sample, level
        self.z = critical(level / 2.0, None)
        self.tied = _tied(sample.within(level))
        self.half = sample.width(level).half
        self.errors: dict[int, float] = {}

    @cached_property
    def settled(self) -> tuple[float, float]:
        """The gap and step of an arm without end: every value recorded in it is recorded again."""
        step = SortedValues(np.repeat(self.sample.values, 2), self.sample.q).grain.step
        return math.log1p(step / self.sample.point), step

    @cached_property
    def changes(self) -> np.ndarray:
        """The shares of the units at which a read of the values, in order, gives the next one."""
        values = self.sample.values
        return (np.flatnonzero(values[1:] != values[:-1]) + 1.5) / len(values)

    def error(self, n: int) -> float:
        """The standard error of the log quantile of n units; NaN when they give no interval."""
        if n not in self.errors:
            self.errors[n] = (self._half(n) or math.nan) / self.z
        return self.errors[n]

    def _half(self, n: int) -> float:
        sample, m = self.sample, self.sample.n
        found = ranks(n, sample.q, self.level)
        if found is None:
            return math.nan
        if not self.tied:
            return math.sqrt(m / n) * self.half
        if n == m:
            return self.half
        low, high = found
        spread = math.sqrt(sample.q * (1.0 - sample.q) * abs(1.0 / m - 1.0 / n))
        # How far a sample of one size can lie from one of the other that shares its units.
        ends = (low - 0.5) / m - low / n, (m - n + high + 0.5) / m - high / n
        if n > m:
            ends = (high - n + m - 0.5) / m - high / n, (low + 0.5) / m - low / n
        return self._averaged(self.grain(n), (low / n, high / n), spread, ends)

    def grain(self, n: int) -> Grain:
        """The grain of n units, on its way from the pilot's to that of an arm without end."""
        now, m, (last_gap, last_step) = self.sample.grain, self.sample.n, self.settled
        way = max(0.0, 1.0 - m / n)
        repeated = math.floor(1.0 + (now.repeated - 1) * math.sqrt(m / n)) if now.repeated else 0
        return Grain(
            now.gap + (last_gap - now.gap) * way, now.step + (last_step - now.step) * way, repeated
        )

    def _averaged(
        self, grain: Grain, ends: tuple[float, float], spread: float, limits: tuple[float, float]
    ) -> float:
        """The half-width averaged over a Normal shift of where the pilot's values are read.

        It is constant between the shifts at which one of three reads changes value, so the average
        is a sum over those pieces.
        """
        least, most = max(limits[0], -8.0 * spread), min(limits[1], 8.0 * spread)
        reads = (self.sample.q, *ends)
        cuts = []
        for at in reads:
            first, last = np.searchsorted(self.changes, (least + at, most + at), "right")
            cuts.append(self.changes[first:last] - at)
        cuts = np.unique(np.concatenate(cuts))
        cuts = cuts[cuts < most]
        bounds = np.concatenate([[-math.inf], cuts, [math.inf]]) / spread
        below, above = bounds[:-1], bounds[1:]
        mass = np.where(
            below >= 0.0,
            special.ndtr(-below) - special.ndtr(-above),
            special.ndtr(above) - special.ndtr(below),
        )
        middles = (np.concatenate([[least], cuts]) + np.concatenate([cuts, [most]])) / 2.0
        return float(np.sum(mass * half_width(*(self._read(at + middles) for at in reads), grain)))

    def _read(self, share: np.ndarray) -> np.ndarray:
        """The pilot's values at these shares of its units."""
        m = self.sample.n
        return self.sample.values[np.clip(np.floor(m * share + 0.5), 1, m).astype(np.int64) - 1]


@dataclass(frozen=True, slots=True)
class QuantileArms(SizedPlan):
    """A plan of a quantile at its sizes: only the error is its own."""

    pilot: QuantileSpread

    @property
    def whole(self) -> tuple[int, int]:
        """The units analysed in control and in treatment, as whole numbers."""
        control, treatment = self.analysed
        return round(control), round(treatment)

    def error(self, shift: Shift | None = None) -> float:
        """The error of the log ratio, whatever the lift is."""
        control, treatment = map(self.pilot.error, self.whole)
        return math.hypot(treatment, control)

    def log_variance(self, log_ratio: float) -> float:
        """The logarithm of the variance of the log ratio, whatever the lift is."""
        return 2.0 * math.log(self.error())


def _check_sizes(arms: QuantileArms) -> None:
    """Refuse arms that give no interval."""
    model, pilot = arms.model, arms.pilot
    least = fewest(pilot.sample.q, pilot.level)
    if min(arms.whole) < least:
        name = "n_control" if arms.whole[0] < least else "n_treatment"
        route = f"{name}=<at least {math.ceil(least / model.eligible)}>"
        value, reason = getattr(arms, name), REASONS["too_few_for_quantile"]
        refuse("out_of_range", field=name, value=value, route=route, reason=reason)
    if math.isnan(arms.error()):
        route = "larger n_control= and n_treatment="
        value, reason = arms.n_control, REASONS["nonpositive_quantile"]
        refuse("out_of_range", field="n_control", value=value, route=route, reason=reason)


def _smallest(
    model: PlannedTest, pilot: QuantileSpread, request: Request
) -> tuple[QuantileArms, Shift, str | None]:
    """Arms with the power asked for and a lift that the analysis reports; and `Plan.set_by`.

    The power of a quantile is not monotone in the size: ranks are whole numbers. So sizes are tried
    on a grid, four to a doubling, and the first that will do is refined. Another grid can give
    another answer: this one is that of 0.1.
    """
    lift, q, m = request.lift, pilot.sample.q, pilot.sample.n
    shift = model.shift(lift)
    check_side(model.test, shift.distance, request.lift)

    @cache
    def arms(n: int) -> QuantileArms:
        return QuantileArms(model, model.control_beside(n), n, pilot)

    def powerful(n: int) -> bool:
        return not math.isnan(arms(n).error()) and arms(n).power(shift) >= model.target

    def fine(n: int) -> bool:
        return powerful(n) and arms(n).reported(shift)

    least = max(FEWEST, fewest(q, pilot.level))
    last = math.ceil(LARGEST / model.eligible)
    first = _first(model.least, last, lambda n: min(arms(n).whole) >= least)
    tried = {first, math.floor(m / model.eligible), math.ceil(m / model.eligible), last}
    tried |= {math.ceil(first * 2.0 ** (k / 4)) for k in range(4 * last.bit_length())}
    if pilot.tied:
        # Beside the last size at which enough values repeat for the classical interval.
        for arm in (0, 1):
            coarse = _first(
                first, last, lambda n, arm=arm: pilot.grain(arms(n).whole[arm]).repeated < RESOLVED
            )
            tried |= {coarse - 1, coarse}
    grid = sorted(n for n in tried if first <= n <= last)
    before = first - 1
    for n in grid:
        if fine(n):
            found = _refined(arms, fine, _first(before + 1, n, fine), first, q)
            by_error = found > first and powerful(found - 1)
            return arms(found), shift, "error" if by_error else None
        before = n
    _refuse_lift(request, pilot, shift, [arms(n) for n in grid if not math.isnan(arms(n).error())])


def _refined(
    arms: Callable[[int], QuantileArms],
    fine: Callable[[int], bool],
    found: int,
    first: int,
    q: float,
) -> int:
    """The smallest size below one that will do, looking until enough in a row do not."""

    def run(n: int) -> int:
        """The first size with the same units analysed."""
        return _first(first, n, lambda k: arms(k).whole == arms(n).whole)

    model = arms(found).model
    turn = min(q, 1.0 - q) * min(1.0, (1.0 - model.share) / model.share) * model.eligible
    best = n = run(found)
    while n > first and best - n < math.ceil(1.0 / turn):
        n = run(n - 1)
        if fine(n):
            best = n
    return best


def _first(least: int, most: int, ok: Callable[[int], bool]) -> int:
    """The first whole number that passes, when all after it do; `most` when none before it does."""
    return least + bisect_left(range(least, most), True, key=ok)


def _refuse_lift(
    request: Request, pilot: QuantileSpread, shift: Shift, tried: list[QuantileArms]
) -> NoReturn:
    """Say why no size will do, with the most power any has."""
    route = "lift=<one further from the null> or power=<a lower one>"
    if not tried:
        _refuse_pilot(None, REASONS["nonpositive_quantile"])
    powers = [arms.power(shift) for arms in tried]
    most = max(powers)
    details = {"most_power": most}
    if most >= request.power:
        reason = REASONS["unreliable_lift"]
        errors = [
            a.error() for a, power in zip(tried, powers, strict=True) if power >= request.power
        ]
        details = {"least_error": min(errors), "error_limit": UNRELIABLE}
    else:
        reason = "no arms that can be counted find it"
        if pilot.tied:
            reason = "for values recorded this coarsely the plan cannot tell what size would do"
            if request.test.null:  # a guard: its lift was not the user's to move
                route = written(request.metric, "margin_lift=<a larger one>") + " in the spec"
    refuse(
        "out_of_range",
        field="lift",
        value=request.lift,
        route=route,
        reason=reason,
        details=details,
    )
