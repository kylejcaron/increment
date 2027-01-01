"""Sizing an experiment before launch: the sample size, the power, or the smallest effect found.

A `Baseline` says what a metric looks like before the experiment, typed or read from past units, and
a `Spec` which test it will get. `pilot.py` reads past units, `closed_form.py` has the formulas and `exact_power.py` the
conversions decided from counts; a design or a metric with its own arithmetic is served by its unit.
Section numbers are those of docs/development/methods/planning.md.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from decimal import ROUND_FLOOR, Context
from fractions import Fraction
from numbers import Integral
from typing import Any, NoReturn, TypedDict, Unpack

from increment import _units, exact_power
from increment.cells import Note, Test
from increment.closed_form import (
    MOST_LIFT,
    MOST_UNITS,
    NO_EFFECT,
    Effects,
    NoEffect,
    PlannedTest,
    Shift,
    SizedPlan,
    lift_of,
    smallest_size,
)
from increment.days import wait_of, windowed
from increment.design import Randomized, Sequential
from increment.errors import (
    IncrementError,
    OutOfRange,
    check_count,
    check_fraction,
    check_number,
    keep,
    one_of,
    percent,
    refuse,
    removed,
)
from increment.metrics import Kinded, Metric, has_kind, written
from increment.numerics import UNIT
from increment.pilot import (
    MOST_WEEKS,
    Entries,
    Pilot,
    entry_cut,
    fields_of,
    held_weeks,
    late_start,
    refuse_other,
    small_pilot,
    week_of,
)
from increment.pilot import week as read_week
from increment.plan import planned_test
from increment.spec import Spec
from increment.tables import as_call
from increment.traffic import Traffic, days_for, units_in

# The words this module serves; any other names a unit with a `solve` and a `baseline`.
SERVED = ("randomized", "encouragement", "mean", "ratio", "conversion")
KINDS = ("mean", "ratio", "conversion")
ARM_SIZES = ("n_control", "n_treatment")
TRIGGER_DELAY = (
    "if the trigger can fire days after assignment, those days are not counted: run the experiment "
    "longer by the longest delay you expect"
)
NO_WINDOW = (
    "the days count no window of a metric; if each user is measured for k days from entry, type "
    "the baseline and give a spec whose metric has days=k"
)


class Others(TypedDict, total=False):
    """The keywords that every typed baseline takes, each left out when it does not apply."""

    rho: float  # the covariate's correlation with the metric, strictly between -1 and 1
    uptake: float  # the share of units that take up an encouragement because of it
    eligible: float  # the share of assigned units that are analysed, such as those triggered
    absorbed: float  # the share of the variance between the levels of a factor taken out of it
    cluster_size: float  # mean assigned units in a cluster, when whole clusters are assigned
    icc: float  # the correlation of two units of a cluster; it goes with `cluster_size`
    cluster_size_cv: float  # the standard deviation of the cluster sizes over their mean
    skewness: float  # of the units' values, for looks at arms of unequal size


@dataclass(frozen=True, slots=True, repr=False)
class Baseline:
    """A metric before the experiment, in control: its average and how much its units differ.

    Made by `mean`, `ratio`, `conversion` or `from_data`.
    """

    kind: str  # one of KINDS
    average: float
    variance: float  # per unit, not of the average
    rho: float = 0.0
    uptake: float = 1.0
    eligible: float = 1.0
    absorbed: float = 0.0
    cluster_size: float | None = None
    icc: float | None = None
    cluster_size_cv: float = 0.0
    clusters_eligible: float | None = None  # of the clusters, those with an eligible unit
    skewness: float | None = None
    # of what a unit adds to the average, after the covariates; None: not known
    pilot: Pilot | None = None  # the units it was read from; None: typed
    # the weeks of a past table of days; None: it has none. `from_data` sets them, and `replace`
    # drops them: a week's own numbers would take the place of those changed
    entries: Entries | None = field(default=None, init=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        """Refuse numbers that no metric has, in the order of the fields (§1.4)."""
        if self.kind == "conversion":
            keep(self, average=check_fraction("rate", self.average, 0.1))
        else:
            keep(self, average=check_number("mean", self.average, above=0.0))
        keep(self, variance=check_number("variance", self.variance, above=0.0))
        self._share("rho", above=-1.0, below=1.0)
        self._share("uptake", above=0.0)
        self._share("eligible", above=0.0)
        self._share("absorbed", below=1.0)
        self._check_clusters()
        self._check_skewness()

    def _share(self, name: str, *, above: float | None = None, below: float | None = None) -> None:
        """Keep a share as a float, refused outside its range: from 0 to 1 but for open ends."""
        low = "at least 0" if above is None else f"above {above:g}"
        high = "at most 1" if below is None else f"below {below:g}"
        allowed = f"a number {low} and {high}"
        route = f"{name}=<{allowed}>"
        value = check_number(name, getattr(self, name), route=route)
        inside = (value >= 0.0 if above is None else value > above) and (
            value <= 1.0 if below is None else value < below
        )
        if not inside:
            refuse("out_of_range", field=name, value=value, allowed=allowed, route=route)
        keep(self, **{name: value})

    def _check_clusters(self) -> None:
        """The cluster keywords together, and the mean size after eligibility (§1.4)."""
        unset = {
            "cluster_size": None,
            "icc": None,
            "cluster_size_cv": 0.0,
            "clusters_eligible": None,
        }
        given = [name for name, none in unset.items() if getattr(self, name) != none]
        if not given:
            return
        for name in ("cluster_size", "icc"):
            if name not in given:
                route = f"{name}=<a number> or without {', '.join(f'{one}=' for one in given)}"
                reason = "clusters are described by cluster_size= and icc= together"
                refuse("missing_option", field=name, value=None, route=route, reason=reason)
        if self.rho:
            route = "without rho= or without cluster_size= and icc="
            reason = "a covariate has no estimate when whole clusters were assigned"
            refuse("unsupported", field="rho", value=self.rho, route=route, reason=reason)
        route = "cluster_size=<a number above 1> or without cluster_size= and icc="
        size = check_number("cluster_size", self.cluster_size, above=1.0, route=route)
        keep(self, cluster_size=size)
        self._share("icc", below=1.0)
        cv = check_number("cluster_size_cv", self.cluster_size_cv)
        if cv < 0.0:
            route = "cluster_size_cv=<a number of at least 0>"
            refuse("out_of_range", field="cluster_size_cv", value=cv, route=route)
        keep(self, cluster_size_cv=cv)
        if self.clusters_eligible is not None:
            self._share("clusters_eligible", above=0.0)
        elif self.eligible < 1.0:
            route = "incr.Baseline.from_data(<units with their clusters>, ...) or without eligible="
            reason = "how many clusters have an eligible unit does not follow from its share"
            refuse("unsupported", field="eligible", value=self.eligible, route=route, reason=reason)
        if self.eligible == 1.0 and self.clusters_eligible not in (None, 1.0):
            route = "eligible=<a share below 1> or without clusters_eligible="
            value = self.clusters_eligible
            refuse("conflicting_option", field="clusters_eligible", value=value, route=route)
        least = self.analysed_size
        if least < 1.0 or (self.icc > 0.0 and least == 1.0):
            reason = f"{least:g} eligible units in a cluster that has any is too few"
            route = "clusters_eligible=<a smaller share> or eligible=<a larger share>"
            value = self.clusters_eligible
            refuse(
                "out_of_range", field="clusters_eligible", value=value, route=route, reason=reason
            )

    def _check_skewness(self) -> None:
        """Any number, where a plan can use it: not for a rate, nor for whole clusters."""
        if self.skewness is None:
            return
        reasons = {
            "the skewness of a conversion follows from its rate": self.kind == "conversion",
            "looks take no whole clusters, and nothing else needs it": self.cluster_size
            is not None,
        }
        for reason in (reason for reason, holds in reasons.items() if holds):
            value, route = self.skewness, "without skewness="
            refuse("conflicting_option", field="skewness", value=value, route=route, reason=reason)
        keep(self, skewness=check_number("skewness", self.skewness))

    def __repr__(self) -> str:
        """What describes the metric, in the words it can be typed with, and what else applies."""
        word = {"conversion": "rate"}.get(self.kind, self.kind)
        texts = [f"{word}={self.average:.6g}"]
        # A rate's own spread goes without saying; one read from data is raised above it.
        if self.kind != "conversion" or self.variance != self.average * (1.0 - self.average):
            texts.append(f"sd={math.sqrt(self.variance):.6g}")
            if self.pilot is not None:  # it was raised for how few they are
                texts[-1] += f" ({math.sqrt(self.pilot.variance):.6g} measured)"
        for one in fields(self)[3:-2]:
            if (value := getattr(self, one.name)) != one.default:
                texts.append(f"{one.name}={value:.6g}")
        texts += [f"{name}={count}" for name, count in _rests_on(self.pilot).items()]
        if self.entries is not None:  # the last week that a plan can rest on
            names, waits = self.pilot.metric.measured, dict(self.pilot.waits or ())
            wait = max(wait_of(self.pilot.metric), *(waits.get(name, 0) for name in names))
            texts.append(f"weeks={max(held_weeks(self.entries, wait).stop - 1, 0)}")
        return as_call("Baseline", texts)

    @property
    def analysed_size(self) -> float:
        """The mean number of analysed units in a cluster that has any; 1 without clusters."""
        if self.cluster_size is None:
            return 1.0
        size = self.cluster_size * self.eligible / (self.clusters_eligible or 1.0)
        return 1.0 if abs(size - 1.0) <= 8.0 * UNIT else size

    @property
    def effective_variance(self) -> float:
        """The variance per unit after the covariate, the factor and the clusters (§1.5)."""
        found = self.variance * (1.0 - self.rho**2) * (1.0 - self.absorbed)
        if not self.icc:
            return found
        # Kish: units of a cluster repeat each other, more so in clusters of unequal sizes.
        repeated = (1.0 + self.cluster_size_cv**2) * self.analysed_size - 1.0
        return found * (1.0 + repeated * self.icc)

    @classmethod
    def mean(cls, mean: float, sd: float, **others: Unpack[Others]) -> "Baseline":
        """A mean per unit, and the standard deviation of the units."""
        return _typed("mean", mean, _square("sd", sd), others)

    @classmethod
    def conversion(cls, rate: float, **others: Unpack[Others]) -> "Baseline":
        """The share of units that convert, whose spread follows from it."""
        rate = check_fraction("rate", rate, 0.1)
        return _typed("conversion", rate, rate * (1.0 - rate), others)

    @classmethod
    def ratio(
        cls,
        *,
        numerator_mean: float,
        denominator_mean: float,
        numerator_sd: float,
        denominator_sd: float,
        correlation: float,
        **others: Unpack[Others],
    ) -> "Baseline":
        """A ratio of two means per unit, their standard deviations, and how the two correlate."""
        top = check_number("numerator_mean", numerator_mean, above=0.0)
        bottom = check_number("denominator_mean", denominator_mean, above=0.0)
        spreads = {"numerator_sd": numerator_sd, "denominator_sd": denominator_sd}
        for name, value in spreads.items():
            if check_number(name, value) < 0.0:
                refuse("out_of_range", field=name, value=value, route=f"{name}=<at least 0>")
        alike = check_number("correlation", correlation)
        if abs(alike) > 1.0:
            route = "correlation=<a number from -1 to 1>"
            refuse("out_of_range", field="correlation", value=alike, route=route)
        ratio = top / bottom
        # The square is completed, so that rounding cannot make the variance negative.
        across = numerator_sd - alike * ratio * denominator_sd
        within = ratio * denominator_sd * math.sqrt((1.0 - alike) * (1.0 + alike))
        spread = math.hypot(across, within) / bottom
        if not spread:
            reason = "the ratio would be the same for every unit"
            route = "correlation=<a number below 1>"
            refuse("out_of_range", field="correlation", value=alike, route=route, reason=reason)
        return _typed("ratio", ratio, _square("numerator_sd", spread), others)

    @classmethod
    def from_data(
        cls,
        data: object,
        metric: Metric,
        *,
        arm: str | None = None,
        control: str | float | None = None,
        unit: str | None = None,
        design: Kinded | None = None,
        date: str | None = None,
        exposed: str | None = None,
    ) -> "Baseline":
        """The baseline of past units, or of the control arm of an earlier experiment.

        `data` is a table with one row per unit, in memory or in a warehouse, a `Summary`, or an
        `Exposures` with `control`; without `arm` every unit of a table counts. With a trigger,
        sizes count the assigned units and `eligible` is the share of them that it picks.
        The measured variance is raised, to allow for the number of units or clusters it comes from:
        by 6% for 400 and by half for 13. That of a switchback with paired orders or a fixed count
        is taken as measured.
        A design with a `cluster` or an `uptake` column gives the clusters or the uptake too.
        `date` and `exposed` read a table with a row per unit and day, as in `incr.Spec`.
        """
        if not isinstance(metric, Metric):
            route = "metric=incr.mean('<column>')"
            refuse("invalid_option", field="metric", value=metric, route=route)
        spec = Spec(
            metrics=(metric,),
            arm=arm,
            control=control,
            unit=unit,
            design=design,
            date=date,
            exposed=exposed,
        )
        found = _unit((spec.design.kind, metric.kind), "baseline")
        return found(data, metric, spec) if found else _read_from(fields_of(data, metric, spec))


def _read_from(found: Mapping[str, object]) -> Baseline:
    """A baseline of the fields `fields_of` gives, with the weeks of its past table."""
    baseline = Baseline(**{name: value for name, value in found.items() if name != "entries"})
    keep(baseline, entries=found.get("entries"))
    return baseline


def _rests_on(pilot: Pilot | None) -> dict[str, int]:
    """What a pilot counts by, in the words that a baseline and a plan print."""
    if pilot is None:
        return {}
    if pilot.clusters is None:
        return {"pilot_units": pilot.units}
    return {"pilot_clusters": pilot.clusters}


def _typed(kind: str, average: object, variance: float, others: Mapping[str, object]) -> Baseline:
    """A baseline of numbers the user knows, refused when a keyword is none of `Others`."""
    allowed = tuple(Others.__annotations__)
    for name, value in others.items():
        if name not in allowed:
            route = f"without {name}="
            refuse("invalid_option", field=name, value=value, allowed=allowed, route=route)
    return Baseline(kind, average, variance, **others)


def _square(name: str, sd: object) -> float:
    """A standard deviation as a variance, refused when no float holds it."""
    sd = check_number(name, sd, above=0.0)
    square = sd * sd  # `**` would raise where this is infinite
    if not 0.0 < square < math.inf:
        route = "the mean and the sd divided by the same power of ten"
        refuse("not_representable", field=name, value=sd, route=route)
    return square


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class Plan:
    """An experiment's sizes, the lift it is for, and the chance that its test finds that lift."""

    n_control: int  # units assigned
    n_treatment: int
    arm: str | None = None  # with several treatment arms, the smallest, which `n_treatment` counts
    other_arms: Mapping[str, int] = field(default_factory=dict, hash=False)  # the others' units
    lift: float
    diff: float | None = None  # the lift in the metric's units, for a test on the difference
    margin_lift: float | None = None  # the margin that the metric is tested against
    margin_diff: float | None = None  # the same, in the metric's units
    power: float
    alpha: float  # the level of this metric's test, after sharing with others
    alternative: str
    clusters_control: int | None = None  # None: units are assigned
    clusters_treatment: int | None = None
    eligible_control: int | None = None  # units expected in the analysis; None: all of them
    eligible_treatment: int | None = None
    sequential: Sequential | None = None  # for a plan of looks, the `Sequential` to declare
    n_expected: int | None = None
    # with looks, the units enrolled on average when the experiment stops
    days: int | None = None  # with traffic=: from the first day of entry to the day it is read
    # of `days`, the first ones, on which units enter; it may stop sooner, once those planned are in
    entry_days: int | None = None
    days_expected: int | None = None  # with looks, the days on average when the experiment stops
    # the week of the past table that a plan with traffic= rests on, and its baseline
    _week: tuple[int, Baseline] | None = field(default=None, compare=False, repr=False)
    set_by: str | None = None
    # of a size: "error" when fewer units have the power but would give a lift too noisy to report;
    # "counts" when a conversion so rare is analysed only once all its counts are large; None: the
    # power asked for
    pilot_units: int | None = None  # what the baseline was read from; None: typed
    pilot_clusters: int | None = None
    notes: tuple[Note, ...] = field(default=(), hash=False)  # cautions about a plan that stands

    @property
    def n_total(self) -> int:
        """The units of the whole experiment, every arm of it."""
        return self.n_control + self.n_treatment + sum(self.other_arms.values())

    def __repr__(self) -> str:
        """The units of the whole experiment, then those of its arms and whatever else there is."""
        names = ["n_total", "n_expected", "n_control", "n_treatment", "arm", "other_arms", "lift"]
        names += ["diff", "margin_lift", "margin_diff", "power", "alpha", "alternative"]
        names += [
            "days",
            "days_expected",
            "clusters_control",
            "clusters_treatment",
            "eligible_control",
        ]
        names += ["eligible_treatment", "sequential", "set_by", "pilot_units", "pilot_clusters"]
        held = {name: getattr(self, name) for name in names}
        texts = {
            name: f"{name}={_text(value)}"
            for name, value in held.items()
            if value not in (None, {})
        }
        no_effect = (self.margin_lift, self.margin_diff) != (None, None) and not self.lift
        # A 5 typed for 5% is seen at once.
        texts["lift"] += f" ({'no true effect' if no_effect else percent(self.lift)})"
        if self.n_expected is not None:  # an experiment with looks can stop before its last unit
            texts["n_total"] += " at most"
            texts["n_expected"] += " on average"
        if self.days is not None:
            waits = self.days - self.entry_days
            texts["days"] += " at most" if self.n_expected is not None else ""
            parts = [f"{self.entry_days} to enter, {waits} for the last window"] if waits else []
            if self._week is not None:
                number, baseline = self._week
                parts.append(f"baseline of week {number}: {_in_brief(baseline)}")
            if parts:
                texts["days"] += f" ({'; '.join(parts)})"
        if self.days_expected is not None:
            texts["days_expected"] += " on average"
        if self.notes:
            texts["notes"] = f"notes={[note.code for note in self.notes]}"
        return as_call("Plan", [*texts.values()])


def _in_brief(baseline: Baseline) -> str:
    """The numbers that describe a metric, to three figures."""
    if baseline.kind == "conversion":
        text = f"rate {baseline.average:.3g}"
    else:
        text = f"mean {baseline.average:.3g}, sd {math.sqrt(baseline.variance):.3g}"
    return text + (f", rho {baseline.rho:.3g}" if baseline.rho else "")


def _text(value: object) -> str:
    """Four decimals, or three digits where those would hide the value."""
    if not isinstance(value, float):
        return repr(value)
    return f"{value:.3g}" if 0.0 < abs(value) < 0.0005 else repr(round(value, 4))


@dataclass(frozen=True, slots=True, kw_only=True)
class Request:
    """One question to a solver, as this module and a unit's `solve` are asked it."""

    question: str  # "size", "power" or "effect"
    baseline: object  # a `Baseline`, or a unit's value with its own `kind`
    test: Test  # its level, side and null
    share: float = 0.5  # treatment's, of the two arms
    arm: str | None = None  # of several treatment arms, the one that is sized
    others: Mapping[str, float] = field(default_factory=dict)  # the others' shares, over its own
    n_control: int | None = None  # one or both for "power" and "effect", None for "size"
    n_treatment: int | None = None
    units: object = None  # for a switchback, as given: its unit checks both
    cycles: object = None
    lift: float | None = None  # also where a difference was asked about; None for "effect"
    diff: float | Mapping[str, float] | None = None  # as asked; by arm for a switchback only
    power: float | None = None  # the power asked for; None for "power"
    metric: Metric | None = None  # None when asked without a spec
    spec: Spec


# The three questions


def sample_size(  # noqa: PLR0913
    baseline: Baseline,
    spec: Spec | None = None,
    *,
    metric: str | None = None,
    lift: float | None = None,
    diff: float | Mapping[str, float] | None = None,
    power: float = 0.8,
    alpha: float | None = None,
    alternative: str | None = None,
    allocation: Mapping[Any, float] | None = None,
    units: int | None = None,
    cycles: int | None = None,
    traffic: Traffic | None = None,
    weeks: int | None = None,
) -> Plan:
    """The units needed to find a lift with the power asked for.

    With a `spec`, the metric is sized for its role there: its share of `alpha`, its side and margin.
    For one with a margin `lift` may be left out: it is then sized to be shown no worse when there
    is no effect.
    `allocation` is {"control": 0.3, "treatment": 0.7}; equal shares when left out. In place of
    `lift`, `diff` gives the effect in the metric's units; the plan shows the lift it is.
    For a switchback, `cycles=20` finds the units and `units=10` finds the cycles, and `diff` may
    differ by treatment arm.
    With `traffic`, the plan also says how many days the experiment takes.
    """
    asked = _asked(baseline, spec, metric, alpha, alternative, allocation)
    if weeks is not None and _undated(asked) is None:
        _refuse_weeks(weeks)
    _check_traffic(asked, traffic, weeks)  # a plan without days is told to drop both
    power = check_fraction("power", power, 0.8)
    sizes = _periods(baseline, allocation, units=units, cycles=cycles)
    effect = _effect(baseline, lift, diff, margin=bool(asked["test"].null))
    request = Request(question="size", power=power, **asked, **sizes, **effect)
    entries = getattr(baseline, "entries", None)
    if traffic is None or entries is None:
        return _dated(request, _answer(request), traffic)
    wait, _ = _wait(baseline, request.spec, request.metric)
    request, plan, week, reason = _scanned(request, traffic, wait)
    plan = _dated(request, plan, traffic)
    asked = week_of(plan.days)
    if week is not None and week > asked:  # only a week that cannot be read is passed by
        reason = read_week(entries, baseline.pilot.metric, asked, wait)
    return _rested(plan, entries, traffic, week, asked, reason, wait)


def power(  # noqa: PLR0913
    baseline: Baseline,
    spec: Spec | None = None,
    *,
    metric: str | None = None,
    lift: float | None = None,
    diff: float | Mapping[str, float] | None = None,
    n_control: int | None = None,
    n_treatment: int | None = None,
    n_total: int | None = None,
    alpha: float | None = None,
    alternative: str | None = None,
    allocation: Mapping[Any, float] | None = None,
    units: int | None = None,
    cycles: int | None = None,
    traffic: Traffic | None = None,
    weeks: int | None = None,
) -> Plan:
    """The chance that arms of these sizes find a lift; the arm not given follows `allocation`.

    `n_total`, the units of the whole experiment, is divided among all its arms. In place of `lift`, `diff` gives the effect in the metric's units; the plan shows the lift it is.
    For a metric with a margin both may be left out, and there is then no effect.
    `units`, `cycles` and a `diff` by treatment arm are for a switchback.
    With `traffic`, the plan also says how many days the experiment takes.
    `weeks` is the whole length of the experiment, with the wait for the last window; the units that
    enter in it are divided as `n_total` is. `Plan.days` can be fewer than those weeks when nobody
    new comes in the last of them.
    """
    asked = _asked(baseline, spec, metric, alpha, alternative, allocation)
    arms = {"n_control": n_control, "n_treatment": n_treatment, "n_total": n_total}
    _check_traffic(asked, traffic, weeks, arms)
    if weeks is not None:
        arms["n_total"] = _entered_in(asked, traffic, weeks)
    sizes = _periods(baseline, allocation, **arms, units=units, cycles=cycles)
    sizes = sizes or _sizes(asked, allocation, **arms)
    effect = _effect(baseline, lift, diff, margin=bool(asked["test"].null))
    request = Request(question="power", **asked, **sizes, **effect)
    return _planned(request, traffic, weeks)


def _of_the_module(name: str) -> Callable[..., NoReturn]:
    """A function of 0.1's module `increment.power`, whose name is now the function above."""
    return lambda *_, **__: removed("increment.power")(name)


for _name in ("required_sample_size", "achieved_power", "minimum_detectable_effect"):
    setattr(power, _name, _of_the_module(_name))


def mde(  # noqa: PLR0913
    baseline: Baseline,
    spec: Spec | None = None,
    *,
    metric: str | None = None,
    n_control: int | None = None,
    n_treatment: int | None = None,
    n_total: int | None = None,
    power: float = 0.8,
    alpha: float | None = None,
    alternative: str | None = None,
    allocation: Mapping[Any, float] | None = None,
    units: int | None = None,
    cycles: int | None = None,
    traffic: Traffic | None = None,
    weeks: int | None = None,
) -> Plan:
    """The smallest lift that arms of these sizes find with the power asked for.

    Give `n_control`, or `n_total` for all arms together, which `allocation` or the spec's design
    divides. The lift is an increase, unless the test looks for a decrease; for a metric with a margin
    it is the true effect from which on it is shown no worse. `units` and `cycles` are for a
    switchback. With `traffic`, the plan also says how many days the experiment takes.
    `weeks` is the whole length of the experiment, with the wait for the last window; the units that
    enter in it are divided as `n_total` is. `Plan.days` can be fewer than those weeks when nobody
    new comes in the last of them.
    """
    asked = _asked(baseline, spec, metric, alpha, alternative, allocation)
    power = check_fraction("power", power, 0.8)
    arms = {"n_control": n_control, "n_treatment": n_treatment, "n_total": n_total}
    _check_traffic(asked, traffic, weeks, arms)
    if weeks is not None:
        arms["n_total"] = _entered_in(asked, traffic, weeks)
    sizes = _periods(baseline, allocation, **arms, units=units, cycles=cycles)
    sizes = sizes or _sizes(asked, allocation, **arms)
    request = Request(question="effect", power=power, **asked, **sizes)
    return _planned(request, traffic, weeks)


def _asked(
    baseline: object,
    spec: Spec | None,
    name: str | None,
    alpha: float | None,
    alternative: str | None,
    allocation: Mapping[Any, float] | None,
) -> dict[str, object]:
    """The parts that all three questions share, checked."""
    if not has_kind(baseline):
        route = "baseline=incr.Baseline.mean(<mean>, <sd>)"
        refuse("invalid_option", field="baseline", value=baseline, route=route)
    if spec is not None and not isinstance(spec, Spec):
        route = "spec=incr.Spec(...) or without spec="
        refuse("invalid_option", field="spec", value=spec, route=route)
    metric = None if spec is None and name is None else _metric(spec, name)
    pilot = getattr(baseline, "pilot", None)
    # No size is planned for a long-term metric; a typed pair of segments sizes a lift alone.
    if metric and metric.index and (isinstance(baseline, Baseline) or pilot is not None):
        _units.require(metric.kind, "baseline")(baseline, metric, spec)
    if metric is not None and pilot is not None:
        designed = pilot.clusters is not None or getattr(baseline, "uptake", 1.0) != 1.0
        gains = bool(getattr(baseline, "rho", 0.0))
        refuse_other(pilot.metric, metric, gains=gains, designed=designed)
    spec = (spec or Spec()).adding(alpha=alpha, alternative=alternative)
    for option in ("by", "trend"):
        if getattr(spec, option) is not None:
            route, reason = f"spec.replace({option}=None)", "sizes are planned for the whole arms"
            if option == "by" and spec.sequential is not None:  # its segments go with `by`
                route = "spec.replace(by=None, sequential=<the same without segments=>)"
            value = getattr(spec, option)
            refuse("unsupported", field=option, value=value, route=route, reason=reason)
    treatments = _treatments(baseline)
    if treatments:
        shares, arms = {}, len(treatments)
    else:
        shares = _shares_of_treatment(spec, allocation)
        arms = 1 + len(shares.get("others", ()))
    test = Test(spec.alpha, spec.alternative)
    if metric is not None:
        test = planned_test(metric, spec, arms)
        if test.side != "two-sided" and test.level >= 0.5:
            route, reason = "fdr=0.1", "a one-sided test needs a level below one half"
            refuse("out_of_range", field="fdr", value=spec.fdr, route=route, reason=reason)
    return shares | {"baseline": baseline, "test": test, "metric": metric, "spec": spec}


def _metric(spec: Spec | None, name: str | None) -> Metric:
    """The metric of a spec by its name, which a spec with one metric need not be told."""
    metrics = {metric.name: metric for metric in (spec and spec.metrics) or ()}
    if name is None and len(metrics) == 1:
        return next(iter(metrics.values()))
    if name in metrics:
        return metrics[name]
    code = "missing_option" if name is None or not metrics else "unknown_metric"
    route = one_of("metric", metrics)
    if not metrics:
        route = "spec=incr.Spec(metrics=[...]) or without metric= and spec="
    refuse(code, field="metric", value=name, allowed=tuple(metrics), route=route)


def _shares_of_treatment(spec: Spec, allocation: object) -> dict[str, object]:
    """Treatment's share of its comparison with control, and with other treatment arms its name
    and theirs, each with its share over treatment's.

    Of several treatment arms the smallest is sized: the others have at least its power.
    """
    planned = getattr(spec.design, "allocation", None)
    if planned is not None and allocation is not None:
        reason = "the spec's design already sets it"
        value, route = allocation, "without allocation="
        refuse("conflicting_option", field="allocation", value=value, route=route, reason=reason)
    if planned is None:
        if allocation is None:
            return {}
        planned, control = Randomized(allocation=allocation).allocation, "control"
        if planned.keys() != {"control", "treatment"}:
            route = "allocation={'control': 0.5, 'treatment': 0.5}"
            reason = "without data these two words name the arms"
            refuse(
                "invalid_option", field="allocation", value=allocation, route=route, reason=reason
            )
    elif (control := spec.control) is None:
        route, reason = "control='<the control arm>'", "the allocation does not say which arm it is"
        refuse("missing_option", field="control", value=None, route=route, reason=reason)
    others = {arm: share for arm, share in planned.items() if arm != control}
    if not others:
        route = "allocation={..., '<a treatment arm>': 0.5}"
        refuse("invalid_option", field="allocation", value=planned, route=route)
    arm = min(others, key=others.get)
    least = others.pop(arm)
    share = least / (planned[control] + least)
    if not 0.0 < share < 1.0:
        route = "allocation=<shares nearer each other>"
        refuse("out_of_range", field="allocation", value=planned, route=route)
    if not others:
        return {"share": share}
    return {
        "share": share,
        "arm": arm,
        "others": {name: one / least for name, one in others.items()},
    }


def _treatments(baseline: object) -> tuple[str, ...]:
    """The treatment arms that a baseline names itself: a switchback's, whose schedule has them."""
    return getattr(baseline, "treatments", ())


def _periods(baseline: object, allocation: object, **given: object) -> dict[str, object]:
    """A switchback's sizes, as given; none for arms of units, and neither kind takes the other's."""
    layout = {name: given.pop(name) for name in ("units", "cycles")}
    given["allocation"] = allocation
    scheduled = bool(_treatments(baseline))
    route, reason = "units=<a number>, cycles=<a number>", "a switchback is sized by its schedule"
    if not scheduled:
        route = "n_control=<units in control> or incr.Baseline.from_data(..., design=<a schedule>)"
        reason = "it is for a switchback, and this baseline is of units in arms"
    for name, value in (given if scheduled else layout).items():
        if value is not None:
            route = f"without {name}= or {route}"
            refuse("unsupported", field=name, value=value, route=route, reason=reason)
    return layout if scheduled else {}


def _effect(
    baseline: object,
    lift: float | None,
    diff: float | Mapping[str, float] | None,
    *,
    margin: bool,
) -> dict[str, object]:
    """The effect asked about, on one scale; none at all where a margin is tested and it is not said."""
    if margin and lift is None and diff is None:
        return {"lift": 0.0}
    given = {name: one for name, one in (("lift", lift), ("diff", diff)) if one is not None}
    if len(given) != 1:
        code = "conflicting_option" if given else "missing_option"
        route = "lift=<a fraction of control's average>"
        refuse(code, field="lift", value=lift, route=route + (" without diff=" if given else ""))
    if diff is not None:
        if _treatments(baseline) and isinstance(diff, Mapping):
            return {"diff": diff}
        diff = check_number("diff", diff)
        if not isinstance(baseline, Baseline):
            return {"diff": diff}
        if not -1.0 < diff / baseline.average < math.inf:
            route = f"diff=<a number above {-baseline.average:g}>"
            reason = "it is added to control's average, which has to stay above 0"
            refuse("out_of_range", field="diff", value=diff, route=route, reason=reason)
        return {"lift": lift_of(diff, baseline.average), "diff": diff}
    lift = check_number("lift", lift, above=-1.0)
    if lift > MOST_LIFT:
        refuse("out_of_range", field="lift", value=lift, route=f"lift=<at most {MOST_LIFT:g}>")
    return {"lift": lift}


def _sizes(
    asked: Mapping[str, object],
    allocation: object,
    *,
    n_control: object,
    n_treatment: object,
    n_total: object,
) -> dict[str, int]:
    """The arm sizes given; one left out follows from the shares."""
    given = {"n_control": n_control, "n_treatment": n_treatment}
    given = {name: check_count(name, n) for name, n in given.items() if n is not None}
    if n_total is not None:
        if given:
            route = f"without n_total= or without {'= and '.join(given)}="
            reason = "the shares divide the total among the arms"
            refuse("conflicting_option", field="n_total", value=n_total, route=route, reason=reason)
        return _divided(asked, check_count("n_total", n_total, _fewest_total(asked)))
    if not given:
        route = "n_control=<units in control> or n_total=<units in all arms>"
        refuse("missing_option", field="n_control", value=None, route=route)
    if len(given) == 2 and allocation is not None:
        route = "without allocation= or without n_treatment="
        reason = "both sizes are given"
        refuse(
            "conflicting_option", field="allocation", value=allocation, route=route, reason=reason
        )
    _check_most(given)
    return given


def _fewest_total(asked: Mapping[str, object]) -> int:
    """The fewest units of a whole experiment: two an arm."""
    return 2 * (2 + len(asked.get("others", ())))


def _divided(asked: Mapping[str, object], total: int) -> dict[str, int]:
    """Control's and treatment's part of a whole experiment, with every unit in some arm."""
    _check_most({"n_total": total})
    share, others = asked.get("share", 0.5), asked.get("others", {})
    parts = 1.0 + (1.0 - share) / share + sum(others.values())  # over treatment's own
    n_treatment = max(math.floor(round(total / parts, 6)), 1)
    n_others = sum(_beside(n_treatment, one) for one in others.values())
    return {"n_control": max(total - n_treatment - n_others, 1), "n_treatment": n_treatment}


def _beside(n_treatment: int, share: float) -> int:
    """The units of another treatment arm, rounded first: a share of 0.3 over 0.1 is three times as
    many and not one more.
    """
    return math.ceil(round(n_treatment * share, 6))


def _check_most(given: Mapping[str, int]) -> None:
    for name, n in given.items():
        if n > MOST_UNITS:
            refuse("out_of_range", field=name, value=n, route=f"{name}=<at most {MOST_UNITS}>")


def _refuse_weeks(weeks: object) -> NoReturn:
    """A size is what says how long, so `sample_size` takes no length."""
    whole = isinstance(weeks, Integral) and weeks >= 1
    length = weeks if whole else "<a whole number>"  # the named call would refuse any other
    route = f"incr.mde(..., weeks={length}) for the smallest effect, or "
    route += f"incr.power(..., weeks={length})"
    reason = "a size is what says how long an experiment takes"
    refuse("unsupported", field="weeks", value=weeks, route=route, reason=reason)


def _check_traffic(
    asked: Mapping[str, object],
    traffic: object,
    weeks: object = None,
    sizes: Mapping[str, object] | None = None,
) -> None:
    """Refuse what is no traffic or no length, and a plan that has no days."""
    if traffic is None and weeks is None:
        return
    # First of all, as giving what is missing would not get such a plan its days.
    if reason := _undated(asked):
        given = [name for name, one in (("traffic", traffic), ("weeks", weeks)) if one is not None]
        route = f"without {'= and '.join(given)}="
        value = weeks if traffic is None else traffic
        refuse("unsupported", field=given[0], value=value, route=route, reason=reason)
    route = "traffic=incr.Traffic.weekly(<units new to the experiment a week>) or "
    route += "traffic=incr.Traffic.from_data(<the entry events>, unit=<a column>, date=<a column>)"
    if weeks is not None:
        if traffic is None:
            refuse("missing_option", field="traffic", value=None, route=route)
        if not isinstance(weeks, Integral):  # the route of a count would ask about one week
            whole = "weeks=<a whole number>"
            refuse("invalid_option", field="weeks", value=weeks, route=whole)
        check_count("weeks", weeks)
        if given := [name for name, n in (sizes or {}).items() if n is not None]:
            reason = "weeks= gives the units of the whole experiment"
            without = f"without weeks= or without {'= and '.join(given)}="
            refuse("conflicting_option", field="weeks", value=weeks, route=without, reason=reason)
    if not isinstance(traffic, Traffic):
        refuse("invalid_option", field="traffic", value=traffic, route=route)


def _undated(asked: Mapping[str, object]) -> str | None:
    """Why a plan has no days; None for one that has."""
    baseline, spec, metric = asked["baseline"], asked["spec"], asked["metric"]
    clusters = getattr(baseline, "cluster_size", None), getattr(spec.design, "cluster", None)
    if clusters != (None, None):
        return "more days bring more units to each cluster, not more clusters"
    for word in (baseline.kind, spec.design.kind, metric and metric.kind):
        if word in _units.UNDATED:
            return _units.UNDATED[word]
    return None


def _entered_in(asked: Mapping[str, object], traffic: Traffic, weeks: int) -> int:
    """The units of a whole experiment `weeks` long."""
    wait, _ = _wait(asked["baseline"], asked["spec"], asked["metric"])
    units = units_in(traffic, weeks, wait, _fewest_total(asked))
    if units > MOST_UNITS:
        entered = "1 week are" if weeks == 1 else f"{weeks} weeks are"
        reason = f"the units that enter in {entered} more than the {MOST_UNITS} a plan holds"
        refuse("out_of_range", field="weeks", value=weeks, route="weeks=<fewer>", reason=reason)
    return units


def _wait(baseline: object, spec: Spec, metric: Metric | None) -> tuple[int, bool]:
    """The longest wait for a window of the metrics that the experiment is read for, and whether any
    window was given: without one the users may still be measured over days. Read once, a secondary
    is not waited for. A look leaves out a user who misses any metric or uptake, so it waits for all.
    """
    pilot = getattr(baseline, "pilot", None)
    read_as = [metric, pilot and pilot.metric]
    given = [one for one in [*(spec.metrics or ()), *read_as] if one is not None]
    logged = None if pilot is None else pilot.waits
    looked = spec.sequential is not None
    roles = ("primary", "guardrail")
    decides = [one for one in spec.metrics or () if looked or one.role in roles]
    decides = [one for one in [*decides, *read_as] if one is not None]
    waits = [wait_of(one) for one in decides]
    measures = dict(logged or ())  # whose windows are the log's, not the metric's
    waits += [measures.get(name, 0) for one in decides for name in one.measured]
    if spec.design.kind == "encouragement":
        waits.append(_uptake_wait(spec, logged=logged is not None, looked=looked))
    # Weeks are read only where the data shows what each metric waits for, no window too.
    shown = logged is not None or getattr(baseline, "entries", None) is not None
    return max(waits, default=0), shown or any(map(windowed, given))


def _uptake_wait(spec: Spec, *, logged: bool, looked: bool) -> int:
    """The wait for a user's days to take up. A log counts them from the moment of assignment and
    leaves the user out until all are over; a table of days knows a day sooner, and waits in looks
    alone. A baseline that is neither may be for a log.
    """
    days = spec.design.uptake_days
    if days is None:
        return 0
    if not logged and spec.date is not None:
        return days - 1 if looked else 0
    return days


def _dated(request: Request, plan: Plan, traffic: Traffic | None) -> Plan:
    """The plan with the days it takes, which change none of its sizes."""
    if traffic is None:
        return plan
    wait, counted = _wait(request.baseline, request.spec, request.metric)
    stops = None
    if plan.sequential is not None:
        stops = _units.require("sequential", "stops")(request, plan)
    notes = plan.notes
    if not counted:
        notes += (Note("window_not_counted", NO_WINDOW),)
    pilot = getattr(request.baseline, "pilot", None)
    if pilot is not None and pilot.triggered:
        notes += (Note("trigger_delay_not_counted", TRIGGER_DELAY),)
    return replace(plan, **days_for(traffic, plan.n_total, wait, stops), notes=notes)


def _planned(request: Request, traffic: Traffic | None, weeks: int | None) -> Plan:
    """The plan for sizes given, on the week of the past table that it runs, where there is one."""
    plan = _answer_for(request, weeks)
    entries = getattr(request.baseline, "entries", None)
    if traffic is None or entries is None:
        return _dated(request, plan, traffic)
    request, plan, week, reason = _on_a_week(request, plan, traffic, weeks)
    plan = _dated(request, plan, traffic)
    wait, _ = _wait(request.baseline, request.spec, request.metric)
    return _rested(plan, entries, traffic, week, weeks or week_of(plan.days), reason, wait)


def _on_a_week(
    request: Request, plan: Plan, traffic: Traffic, weeks: int | None
) -> tuple[Request, Plan, int | None, str | None]:
    """The question solved on the week asked, or the nearest that can be read: the request, its
    plan, the week, and why it is not the week asked. No week read: those of the whole table.
    """
    baseline = request.baseline
    entries, metric = baseline.entries, baseline.pilot.metric
    wait, _ = _wait(baseline, request.spec, request.metric)
    asked = weeks or week_of(days_for(traffic, plan.n_total, wait, None)["days"])
    number, found, reason = asked, read_week(entries, metric, asked, wait), None
    if isinstance(found, str):
        reason = found
        nearest = sorted(held_weeks(entries, wait), key=lambda one: (abs(one - asked), -one))
        for number in nearest:
            found = read_week(entries, metric, number, wait)
            if not isinstance(found, str):
                break
        else:
            return request, plan, None, reason
    request = _on_the_week(request, found)
    plan = _answer_for(request, weeks)
    return request, replace(plan, _week=(number, request.baseline)), number, reason


def _on_the_week(request: Request, found: Mapping[str, object]) -> Request:
    """The question asked of the baseline of a week, whose fields these are."""
    read = found["pilot"]
    # What the whole table's says of its source holds for a week of it: its windows and its trigger.
    pilot = replace(request.baseline.pilot, variance=read.variance, units=read.units, df=read.df)
    rested = _read_from(found | {"pilot": pilot, "entries": request.baseline.entries})
    request = replace(request, baseline=rested)
    if request.diff is not None:  # its lift is of the week's average
        request = replace(request, **_effect(rested, None, request.diff, margin=False))
    return request


def _scanned(
    request: Request, traffic: Traffic, wait: int
) -> tuple[Request, Plan, int | None, str | None]:
    """The size on the first week, counted up, whose own units have the power asked and hold the
    size, and on the last week read when none does: the request, its plan, the week, and why no week
    was read. A size that an earlier week's units would hold, where that week failed, is raised past
    them: the run would end there.
    """
    entries, metric = request.baseline.entries, request.baseline.pilot.metric
    chosen, plan, failed, reason = None, None, 0, None
    for number in held_weeks(entries, wait):
        cut = entry_cut(number, wait)
        if traffic.days is not None and cut > traffic.days:
            reason = f"the traffic read holds {traffic.days} days, fewer than the {cut} of week "
            reason += str(number)
            break
        found = read_week(entries, metric, number, wait)
        if isinstance(found, str):
            reason = found
            continue
        chosen = number, _on_the_week(request, found), failed
        units = traffic.units_by(cut)
        if _holds(chosen[1], units):
            plan = _answer(chosen[1])
            if plan.n_total <= units:
                break
            plan = None
        failed = units
    if chosen is None:
        # No week at all: the first one says why.
        reason = reason or read_week(entries, metric, week_of(wait + 1), wait)
        return request, _answer(request), None, reason
    number, request, short = chosen
    plan = plan or _answer(request)
    if plan.n_total <= short:
        plan = _of_more_than(request, short)
    return request, replace(plan, _week=(number, request.baseline)), number, None


def _of_more_than(request: Request, units: int) -> Plan:
    """The plan of the fewest units above `units` that have the power asked."""
    asked = {"share": request.share, "others": request.others}
    total = max(units + 1, _fewest_total(asked))
    while True:  # the power of a test by counts can dip as units grow
        sizes = _divided(asked, total)
        plan = _answer(replace(request, question="power", power=None, **sizes))
        if plan.power >= request.power:
            return plan
        total += 1


def _holds(request: Request, units: int) -> bool:
    """Whether an experiment of `units` units in all has the power that a size is asked for."""
    asked = {"share": request.share, "others": request.others}
    if units < _fewest_total(asked):
        return False
    sizes = _divided(asked, min(units, MOST_UNITS))
    try:
        plan = _answer(replace(request, question="power", power=None, **sizes))
    except OutOfRange:  # too few units for the test: the size has to say what else is wrong
        return False
    return plan.power >= request.power


def _weeks(count: int) -> str:
    return f"{count} week{'' if count == 1 else 's'}"


def _longer(entries: Entries, wait: int, asked: int) -> str:
    """What past table would hold the weeks asked, as far as a baseline holds them."""
    route = f"read a past table whose users enter over {_weeks(min(asked, MOST_WEEKS))}"
    if asked <= MOST_WEEKS:
        return route
    longer = f"a baseline holds at most {MOST_WEEKS} weeks"
    return f"{longer}: {route}" if held_weeks(entries, wait).stop <= MOST_WEEKS else longer


def _rested(
    plan: Plan,
    entries: Entries,
    traffic: Traffic,
    week: int | None,
    asked: int,
    reason: str | None,
    wait: int,
) -> Plan:
    """The dated plan with notes on a week other than the one it runs, and on traffic counted from
    another day than the baseline.
    """
    notes = []
    if reason is not None or week != asked:
        if reason is None:
            message = (
                f"the baseline covers {week} of the plan's {_weeks(asked)}, so its power may "
                f"differ: {_longer(entries, wait, asked)}"
            )
        else:
            used = "the whole past table" if week is None else f"week {week}"
            message = (
                f"week {asked} of the baseline could not be read: {reason}; {used} is used, so its "
                "power may differ"
            )
            if held_weeks(entries, wait).stop <= min(asked, MOST_WEEKS):  # the past is too short
                message += f": {_longer(entries, wait, asked)}"
        notes.append(Note("baseline_span", message, details={"week": asked, "used": week}))
    first, start = traffic._first, entries.first
    if first is not None and start is not None and first != start:
        message = (
            f"the traffic is counted from {first} and the baseline from {start}, so each week pairs "
            "users of other days; this is expected for an earlier experiment's control, and a "
            "mistake if one table was filtered to another day"
        )
        notes.append(
            Note("different_start", message, details={"traffic": first, "baseline": start})
        )
    return replace(plan, notes=(*plan.notes, *notes)) if notes else plan


def _unit(words: Sequence[str], function: str) -> object:
    """The function of the first word that is not this module's to serve; None when all are."""
    word = next((word for word in words if word not in SERVED), None)
    return None if word is None else _units.require(word, function)


def _answer(request: Request) -> Plan:
    """The plan, from the unit that serves the request or from this module."""
    words = [request.baseline.kind, request.spec.design.kind]
    if request.metric is not None:
        words += [request.metric.kind]
    words += [request.spec.sequential.kind] if request.spec.sequential is not None else []
    solve = _unit(words, "solve")
    return solve(request) if solve else answer(request, model_for(request))


def _answer_for(request: Request, weeks: int | None) -> Plan:
    """The plan, where a refusal of the arms' sizes names what gave them: with weeks=, no size can
    be typed.
    """
    try:
        return _answer(request)
    except IncrementError as error:
        if weeks is None or not any(f"{name}=" in (error.route or "") for name in ARM_SIZES):
            raise
        refused = error
    # What else the route offers, such as a lower power, stays.
    _, mark, other = refused.route.partition(" or power=")
    route = "weeks=<more weeks> or traffic=<more units a week>" + mark + other
    field, value = refused.field, refused.value
    if field in ARM_SIZES:
        field, value = "weeks", weeks
    reason = (
        refused.reason or "the units that enter in those weeks give arms too small for the test"
    )
    allowed = refused.allowed if field == refused.field else None  # it describes that field
    said = {"reason": reason, "details": refused.details, "allowed": allowed}
    refuse(refused.code, field=field, value=value, route=route, **said)


# What this module serves: means, ratios and conversions


def answer(request: Request, model: PlannedTest) -> Plan:
    """The plan for a model: that of `model_for`, or one that a unit made of it."""
    if request.question == "size":
        shift = _shift(model, request)
        arms, found, set_by = _size(model, request, shift)
        plan = replace(plan_for(request, arms, request.lift, found), set_by=set_by)
        fewer = arms.n_treatment - 1
        if model.guarded and fewer >= model.least:
            if SizedPlan(model, model.control_beside(fewer), fewer).power(shift) >= model.target:
                return replace(plan, set_by="error")
        return plan
    arms = _given_arms(model, request)
    if request.question == "power":
        shift = _shift(model, request)
        found = exact_power.power(arms, shift) if model.counted else arms.power(shift)
        return plan_for(request, arms, request.lift, found)
    margin = request.metric and request.metric.margin_diff
    if margin and not model.rate and margin > model.average:
        # Treatment's spread then moves with the effect in a way that the search does not follow.
        route = "incr.power with the same baseline, spec and arm sizes and no lift="
        reason = "an average this small against the margin does not say how the spread moves"
        refuse("unsupported", field="margin_diff", value=margin, route=route, reason=reason)
    try:
        lift, found = (
            exact_power.smallest_effect(arms) if model.counted else Effects(arms).smallest()
        )
    except NoEffect as lost:
        refuse_effect(request, lost)
    return plan_for(request, arms, lift, found)


def model_for(request: Request) -> PlannedTest:
    """The planned test as numbers, once what is declared fits together (§3.3, §4.2)."""
    metric, spec, test = request.metric, request.spec, request.test
    baseline = request.baseline
    if metric is not None:
        baseline = replace(baseline, kind=metric.kind)
        _check_fit(baseline, metric, spec)
    on_difference = test.scale == "diff"
    rate, adjusted = baseline.kind == "conversion", bool(baseline.rho)
    prior = method = None
    if metric is not None:
        adjusted, prior, method = adjusted or metric.adjusted, metric.prior, metric.method
    clustered = baseline.cluster_size is not None
    by_counts = rate and not (clustered or adjusted or baseline.absorbed)
    if on_difference:
        _check_difference(baseline, metric)
    if method == "exact" and (prior is not None or not by_counts):
        route = f"{written(metric)} without method="
        reason = "the exact test takes no prior and no absorbed factor"
        refuse("unsupported", field="method", value=method, route=route, reason=reason)
    by_design = spec.design.kind == "randomized" and baseline.uptake == 1.0
    model = PlannedTest(
        average=baseline.average,
        variance=baseline.effective_variance,
        rate=rate,
        uptake=baseline.uptake,
        eligible=baseline.eligible,
        cluster_size=baseline.cluster_size or 1.0,
        taking_part=baseline.clusters_eligible or 1.0,
        # A margin on the difference has its verdict also where the lift is withheld.
        guarded=by_design and not (clustered or baseline.absorbed or by_counts or on_difference),
        counted=(method or "auto") if by_counts and prior is None else None,
        test=test,
        target=request.power or 0.8,
        share=request.share,
        moves=not (rate or on_difference),
        welch=baseline.cluster_size is None,
        # On the difference a decrease keeps the spread of a mean or a ratio. A rate's null lies
        # within 0 and 1, where a larger rate is always further from it in standard errors.
        rising=on_difference,
    )
    null_rate = model.treated_rate(0.0, model.null_lift) if rate else 0
    if not 0 <= null_rate <= 1:
        reason = "the margin allows a rate above 1"
        rate_written = model.treated_rate(0.0)  # control's, in decimals as typed
        if not on_difference:
            field, most = "margin_lift", 1 / rate_written - 1
        elif null_rate > 1:
            field, most = "margin_diff", 1 - rate_written
        else:
            field, most = "margin_diff", rate_written
            reason = f"a rate of {model.average:g} cannot fall by {metric.margin_diff:g}, "
            reason += "so nothing could fail this margin"
        route = written(metric, f"{field}=<at most {_rounded_down(most)}>")
        value = getattr(metric, field)
        refuse("out_of_range", field=field, value=value, route=route, reason=reason)
    return model


def _rounded_down(limit: Fraction) -> str:
    """A limit in six digits, never past it: the number that a route names has to be accepted."""
    down = Context(prec=6, rounding=ROUND_FLOOR)
    return f"{float(down.divide(limit.numerator, limit.denominator)):.6g}"


def _check_difference(baseline: Baseline, metric: Metric) -> None:
    """Refuse the margins on the difference that cannot be sized."""
    if metric.prior is not None:
        route = f"{written(metric)} without prior="
        reason = "a margin on the difference is not sized for a posterior"
        refuse("unsupported", field="prior", value=metric.prior, route=route, reason=reason)
    if baseline.uptake < 1.0:
        route = "a baseline without uptake="
        reason = "a margin on the difference is not sized for an encouragement"
        refuse("unsupported", field="uptake", value=baseline.uptake, route=route, reason=reason)
    if not math.isfinite(metric.margin_diff / baseline.average):
        route = written(metric, "margin_diff=<a smaller loss in its units>")
        value = metric.margin_diff
        refuse("not_representable", field="margin_diff", value=value, route=route)


def _check_fit(baseline: Baseline, metric: Metric, spec: Spec) -> None:
    """Refuse a baseline that describes another analysis than the one declared."""
    for name in ("rho", "absorbed"):
        if (value := getattr(baseline, name)) and not metric.adjusted:
            route = f"{written(metric, "covariate='<column>'")} or a baseline without {name}="
            reason = f"{metric.name!r} is analysed without a covariate, so it gains nothing by one"
            refuse("conflicting_option", field=name, value=value, route=route, reason=reason)
    column = getattr(spec.design, "cluster", None)
    if column is not None and baseline.cluster_size is None:
        route = "a baseline with cluster_size= and icc="
        reason = f"the design assigns whole clusters of {column!r}"
        refuse("missing_option", field="cluster_size", value=None, route=route, reason=reason)
    if column is None and baseline.cluster_size is not None:
        route = "design=incr.Randomized(cluster='<column>') or a baseline without cluster_size="
        reason = "the design assigns units one by one"
        value = baseline.cluster_size
        refuse("conflicting_option", field="cluster_size", value=value, route=route, reason=reason)


def _shift(model: PlannedTest, request: Request) -> Shift:
    """Where the lift puts treatment, refused when it takes a rate above 1."""
    lift = request.lift
    shift = model.shift(lift)
    if shift is None:
        most = (1.0 / model.average - 1.0) / model.uptake
        route, reason = f"lift=<at most {most:.6g}>", "the rate would be above 1"
        refuse("out_of_range", field="lift", value=lift, route=route, reason=reason)
    return shift


def _size(
    model: PlannedTest, request: Request, shift: Shift
) -> tuple[SizedPlan, object, str | None]:
    """The smallest arms with the power, that power, and `Plan.set_by` (§2.2)."""
    lift = request.lift
    toward = {"greater": 1.0, "less": -1.0}.get(model.test.side, shift.distance)
    if not shift.distance * toward > 0.0:
        field, value = ("lift", lift) if request.diff is None else ("diff", request.diff)
        null = model.null_lift * (model.average if field == "diff" else 1.0)
        word = "difference" if field == "diff" else "lift"
        reason = f"the test asks whether the {word} is away from {null:g}, and this one is not"
        route = f"{field}=<a number other than {null:g}>"
        if model.test.side != "two-sided":
            way = "above" if model.test.side == "greater" else "below"
            reason = f"the test looks for a {word} {way} {null:g}"
            route = f"{field}=<a number {way} {null:g}>"
        refuse("conflicting_option", field=field, value=value, route=route, reason=reason)
    if model.counted and model.average * (1.0 + lift * model.uptake) <= 0.0:
        found = None
    elif model.counted:
        found = exact_power.smallest_size(model, lift, shift)
    else:
        arms = smallest_size(model, shift)
        found = None if arms is None else (arms, arms.power(shift), None)
    if found is None or _largest_other(request, found[0].n_treatment) > MOST_UNITS:
        route = "lift=<one further from the null> or power=<a lower one>"
        reason = f"no arms of up to {MOST_UNITS:.0e} units find it"
        refuse("out_of_range", field="lift", value=lift, route=route, reason=reason)
    return found


def arm_sizes(model: PlannedTest, request: Request) -> tuple[int, int]:
    """Control's and treatment's units as asked about, one left out taken from the shares."""
    n_control, n_treatment = request.n_control, request.n_treatment
    for name, n in (("n_control", n_control), ("n_treatment", n_treatment)):
        if n is not None:
            check_count(name, n, model.least)
    if n_control is None:
        n_control = model.control_beside(n_treatment)
    elif n_treatment is None:
        n_treatment = model.treatment_beside(n_control)
    _check_derived(request, n_control, n_treatment)
    return n_control, n_treatment


def _check_derived(request: Request, n_control: int, n_treatment: int) -> None:
    """Refuse a size from which the shares give an arm past the limit of one that is typed."""
    largest = max(n_control, n_treatment, _largest_other(request, n_treatment))
    if largest <= MOST_UNITS:
        return
    name = "n_control" if request.n_treatment is None else "n_treatment"  # which the others follow
    n = getattr(request, name)
    route = f"{name}=<at most {n * MOST_UNITS // largest}>"
    reason = f"the shares then give an arm {largest} units, and one has at most {MOST_UNITS}"
    refuse("out_of_range", field=name, value=n, route=route, reason=reason)


def _largest_other(request: Request, n_treatment: int) -> int:
    return max((_beside(n_treatment, one) for one in request.others.values()), default=0)


def _given_arms(model: PlannedTest, request: Request) -> SizedPlan:
    """The arms asked about, refused when they hold too few clusters to test."""
    arms = SizedPlan(model, *arm_sizes(model, request))
    if arms.df is not None and arms.df < 1:
        route = "n_control=<units in more clusters>"
        reason = "each arm needs two clusters with an analysed unit"
        value = min(arms.clusters)
        refuse("too_few_clusters", field="n_control", value=value, route=route, reason=reason)
    return arms


def plan_for(
    request: Request, arms: SizedPlan, lift: float, found: float | exact_power.Power
) -> Plan:
    """The answer with the counts a user can act on."""
    baseline, test = request.baseline, request.test
    clusters = arms.clusters or (None, None)
    some = arms.model.eligible < 1.0
    eligible = map(round, arms.analysed) if some else (None, None)
    eligible_control, eligible_treatment = eligible
    pilot = getattr(baseline, "pilot", None)
    return Plan(
        n_control=arms.n_control,
        n_treatment=arms.n_treatment,
        arm=request.arm,
        other_arms={arm: _beside(arms.n_treatment, one) for arm, one in request.others.items()},
        lift=lift,
        diff=lift * arms.model.average if test.scale == "diff" else None,
        **{f"margin_{test.scale}": abs(test.null) or None},
        power=found.power if isinstance(found, exact_power.Power) else found,
        alpha=test.level,
        alternative=test.side,
        clusters_control=clusters[0],
        clusters_treatment=clusters[1],
        eligible_control=eligible_control,
        eligible_treatment=eligible_treatment,
        **_rests_on(pilot),
        notes=(*late_start(baseline), *small_pilot(baseline)),
    )


def refuse_effect(request: Request, lost: NoEffect) -> NoReturn:
    """Say why arms of these sizes have no smallest effect (§6)."""
    route = "larger n_control= and n_treatment= or power=<a lower one>"
    if lost.reason in ("at_or_below_null_power", "at_or_below_margin_power"):
        route = f"power=<above {lost.details['reached']:.4g}>"
    details = {"reason": lost.reason, **lost.details}
    refuse(
        "out_of_range",
        field="power",
        value=request.power,
        route=route,
        reason=NO_EFFECT[lost.reason],
        details=details,
    )
