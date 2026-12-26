"""Sizing an experiment before launch: the sample size, the power, or the smallest effect found.

A `Baseline` says what a metric looks like before the experiment, typed or read from past units, and
a `Spec` which test it will get. `closed_form.py` has the formulas and `exact_power.py` the
conversions decided from counts; a design or a metric with its own arithmetic is served by its unit.
Section numbers are those of pilot/features/planning/method.md.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from fractions import Fraction
from typing import NoReturn, TypedDict, Unpack

import narwhals as nw
import numpy as np
from narwhals.dependencies import is_ibis_table
from scipy import special

from incr import _units, exact_power
from incr.cells import Note, Slice, Test
from incr.closed_form import (
    NO_EFFECT,
    Arms,
    Effects,
    Model,
    NoEffect,
    Shift,
    lift_of,
    smallest_size,
)
from incr.columns import open_table
from incr.compare import slope
from incr.design import Randomized
from incr.errors import check_count, check_fraction, check_number, percent, refuse
from incr.metrics import Metric, conversion, has_kind, written
from incr.moments import Moments, covariance, mean
from incr.numerics import UNIT
from incr.plan import planned_test
from incr.reading import read, source_of, summary_of
from incr.spec import Spec
from incr.summary import Summary
from incr.table_checks import check_table, known_control
from incr.unit_table import Table

# The words this module serves; any other names a unit with a `solve` and a `baseline`.
SERVED = ("randomized", "encouragement", "mean", "ratio", "conversion")
KINDS = ("mean", "ratio", "conversion")
CONFIDENCE = 0.80  # of the upper bound that a pilot's variance is raised to
FEW_CLUSTERS = 30  # of a pilot, below which a plan is typically a quarter larger than needed
MOST_ALIKE = 0.999  # the largest correlation within clusters read from data
ALONE = "(all)"  # the one arm of a table without arms
MOST_UNITS = 10**300  # that a float can still count in shares


class Others(TypedDict, total=False):
    """The keywords that every typed baseline takes, each left out when it does not apply."""

    rho: float  # the covariate's correlation with the metric, strictly between -1 and 1
    uptake: float  # the share of units that take up an encouragement because of it
    eligible: float  # the share of assigned units that are analysed, such as those triggered
    absorbed: float  # the share of the variance between the levels of a factor taken out of it
    cluster_size: float  # mean assigned units in a cluster, when whole clusters are assigned
    icc: float  # the correlation of two units of a cluster; it goes with `cluster_size`
    cluster_size_cv: float  # the standard deviation of the cluster sizes over their mean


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
    pilot_clusters: int | None = None  # that the variance was measured on, and raised for

    def __post_init__(self) -> None:
        """Refuse numbers that no metric has, in the order of the fields (§1.4)."""
        if self.kind == "conversion":
            self._set("average", check_fraction("rate", self.average, 0.1))
        else:
            self._set("average", check_number("mean", self.average, above=0.0))
        self._set("variance", check_number("variance", self.variance, above=0.0))
        self._share("rho", above=-1.0, below=1.0)
        self._share("uptake", above=0.0)
        self._share("eligible", above=0.0)
        self._share("absorbed", below=1.0)
        self._check_clusters()

    def _set(self, name: str, value: float) -> None:
        object.__setattr__(self, name, value)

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
        self._set(name, value)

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
        self._set("cluster_size", size)
        self._share("icc", below=1.0)
        cv = check_number("cluster_size_cv", self.cluster_size_cv)
        if cv < 0.0:
            route = "cluster_size_cv=<a number of at least 0>"
            refuse("out_of_range", field="cluster_size_cv", value=cv, route=route)
        self._set("cluster_size_cv", cv)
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

    def __repr__(self) -> str:
        """What describes the metric, in the words it can be typed with, and what else applies."""
        word = {"conversion": "rate"}.get(self.kind, self.kind)
        texts = [f"{word}={self.average:.6g}"]
        # A rate's own spread goes without saying; one read from data is raised above it.
        if self.kind != "conversion" or self.variance != self.average * (1.0 - self.average):
            texts.append(f"sd={math.sqrt(self.variance):.6g}")
        if self.pilot_clusters is not None:
            measured = self.variance / raised(1.0, self.pilot_clusters - 1)
            texts[-1] += f" ({math.sqrt(measured):.6g} measured)"
        for one in fields(self)[3:]:
            if (value := getattr(self, one.name)) != one.default:
                texts.append(f"{one.name}={value:.6g}")
        return f"Baseline({', '.join(texts)})"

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
        control: object = None,
        unit: str | None = None,
        design: object = None,
    ) -> "Baseline":
        """The baseline of past units, or of the control arm of an earlier experiment.

        `data` is a table with one row per unit, in memory or in a warehouse, a `Summary`, or an
        `Exposures` with `control`; without `arm` every unit of a table counts. With a trigger,
        sizes count the assigned units and `eligible` is the share of them that it picks.
        The measured variance is raised, to allow for the number of units or clusters it comes from:
        by 6% for 400 and by half for 13. That of a switchback with paired orders or a fixed count
        is taken as measured.
        A design with a `cluster` or an `uptake` column gives the clusters or the uptake too.
        """
        if not isinstance(metric, Metric):
            route = "metric=incr.mean('<column>')"
            refuse("invalid_option", field="metric", value=metric, route=route)
        spec = Spec(metrics=(metric,), arm=arm, control=control, unit=unit, design=design)
        found = _unit((spec.design.kind, metric.kind), "baseline")
        if found is None and len(metric.covariates) > 1:
            found = _units.require("covariate", "baseline")
        return found(data, metric, spec) if found else cls(**_from_units(data, metric, spec))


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
    square = check_number(name, sd, above=0.0) ** 2
    if not 0.0 < square < math.inf:
        route = "the mean and the sd divided by the same power of ten"
        refuse("not_representable", field=name, value=sd, route=route)
    return square


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class Plan:
    """An experiment's sizes, the lift it is for, and the chance that its test finds that lift."""

    n_control: int  # units assigned
    n_treatment: int  # with several treatment arms, in the smallest
    other_arms: tuple[int, ...] = ()  # units in each of the other treatment arms, in declared order
    lift: float
    power: float
    alpha: float  # the level of this metric's test, after sharing with others
    alternative: str
    basis: str = "asymptotic"
    # how the power was found: "asymptotic" by formula; "exact" by summing over a conversion's
    # counts; "lower_bound" when some counts were left out, so the power is at least this
    power_upper: float | None = (
        None  # what it is at most, given the counts left out; None by formula
    )
    clusters_control: int | None = None  # None: units are assigned
    clusters_treatment: int | None = None
    eligible_control: int | None = None  # units expected in the analysis; None: all of them
    eligible_treatment: int | None = None
    sequential: object = None  # for a plan of looks, the `Sequential` to declare
    n_expected: int | None = None
    # with looks, the units enrolled on average when the experiment stops
    set_by: str | None = None
    # of a size: "error" when fewer units have the power but would give a lift too noisy to report;
    # None: the power asked for
    notes: tuple[Note, ...] = field(default=(), hash=False)  # cautions about a plan that stands

    @property
    def n_total(self) -> int:
        """The units of the whole experiment, every arm of it."""
        return self.n_control + self.n_treatment + sum(self.other_arms)

    def __repr__(self) -> str:
        """The plan, with the other arms, the clusters and whatever else there is."""
        names = ["n_control", "n_treatment", "n_total", "n_expected", "lift", "power", "alpha"]
        names += ["alternative", "other_arms", "clusters_control", "clusters_treatment"]
        names += ["eligible_control", "eligible_treatment", "sequential", "set_by"]
        held = {name: getattr(self, name) for name in names}
        texts = {
            name: f"{name}={_text(value)}"
            for name, value in held.items()
            if value not in (None, ())
        }
        texts["lift"] += f" ({percent(self.lift)})"  # a 5 typed for 5% is seen at once
        if self.n_expected is not None:  # an experiment with looks can stop before its last unit
            texts["n_total"] += " at most"
            texts["n_expected"] += " on average"
        if self.notes:
            texts["notes"] = f"notes={[note.code for note in self.notes]}"
        return f"Plan({', '.join(texts.values())})"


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
    others: tuple[float, ...] = ()  # the other treatment arms' shares, over this one's
    n_control: int | None = None  # one or both for "power" and "effect", None for "size"
    n_treatment: int | None = None
    units: object = None  # for a switchback, as given: its unit checks both
    cycles: object = None
    lift: float | None = None  # at most one of the two, and none for "effect"
    diff: float | Mapping[str, float] | None = None  # by treatment arm for a switchback only
    power: float | None = None  # the power asked for; None for "power"
    metric: Metric | None = None  # None when asked without a spec
    spec: Spec


# The three questions


def sample_size(
    baseline: Baseline,
    spec: Spec | None = None,
    *,
    metric: str | None = None,
    lift: float | None = None,
    diff: float | Mapping[str, float] | None = None,
    power: float = 0.8,
    alpha: float | None = None,
    alternative: str | None = None,
    allocation: Mapping[str, float] | None = None,
    units: object = None,
    cycles: object = None,
) -> Plan:
    """The units needed to find a lift with the power asked for.

    With a `spec`, the metric is sized for its role there: its share of `alpha`, its side and margin.
    `allocation` is {"control": 0.3, "treatment": 0.7}; equal shares when left out. In place of
    `lift`, `diff` gives the effect in the metric's units; the plan shows the lift it is.
    For a switchback, `cycles=20` finds the units and `units=10` finds the cycles, and `diff` may
    differ by treatment arm.
    """
    asked = _asked(baseline, spec, metric, alpha, alternative, allocation)
    power = check_fraction("power", power, 0.8)
    sizes = _periods(baseline, allocation, units=units, cycles=cycles)
    effect = _effect(baseline, lift, diff)
    return _answer(Request(question="size", power=power, **asked, **sizes, **effect))


def power(
    baseline: Baseline,
    spec: Spec | None = None,
    *,
    metric: str | None = None,
    lift: float | None = None,
    diff: float | Mapping[str, float] | None = None,
    n_control: int | None = None,
    n_treatment: int | None = None,
    alpha: float | None = None,
    alternative: str | None = None,
    allocation: Mapping[str, float] | None = None,
    units: object = None,
    cycles: object = None,
) -> Plan:
    """The chance that arms of these sizes find a lift; the arm not given follows `allocation`.

    In place of `lift`, `diff` gives the effect in the metric's units; the plan shows the lift it is.
    `units`, `cycles` and a `diff` by treatment arm are for a switchback.
    """
    asked = _asked(baseline, spec, metric, alpha, alternative, allocation)
    arms = {"n_control": n_control, "n_treatment": n_treatment}
    sizes = _periods(baseline, allocation, **arms, units=units, cycles=cycles)
    sizes = sizes or _sizes(n_control, n_treatment, allocation)
    return _answer(Request(question="power", **asked, **sizes, **_effect(baseline, lift, diff)))


def mde(
    baseline: Baseline,
    spec: Spec | None = None,
    *,
    metric: str | None = None,
    n_control: int | None = None,
    n_treatment: int | None = None,
    power: float = 0.8,
    alpha: float | None = None,
    alternative: str | None = None,
    allocation: Mapping[str, float] | None = None,
    units: object = None,
    cycles: object = None,
) -> Plan:
    """The smallest lift that arms of these sizes find with the power asked for.

    It is an increase, unless the test looks for a decrease. `units` and `cycles` are for a
    switchback.
    """
    asked = _asked(baseline, spec, metric, alpha, alternative, allocation)
    power = check_fraction("power", power, 0.8)
    arms = {"n_control": n_control, "n_treatment": n_treatment}
    sizes = _periods(baseline, allocation, **arms, units=units, cycles=cycles)
    sizes = sizes or _sizes(n_control, n_treatment, allocation)
    return _answer(Request(question="effect", power=power, **asked, **sizes))


def _asked(
    baseline: object,
    spec: Spec | None,
    name: str | None,
    alpha: float | None,
    alternative: str | None,
    allocation: Mapping[str, float] | None,
) -> dict[str, object]:
    """The parts that all three questions share, checked."""
    if not has_kind(baseline):
        route = "baseline=incr.Baseline.mean(<mean>, <sd>)"
        refuse("invalid_option", field="baseline", value=baseline, route=route)
    if spec is not None and not isinstance(spec, Spec):
        route = "spec=incr.Spec(...) or without spec="
        refuse("invalid_option", field="spec", value=spec, route=route)
    metric = None if spec is None and name is None else _metric(spec, name)
    spec = (spec or Spec()).adding(alpha=alpha, alternative=alternative)
    for option in ("by", "trend"):
        if getattr(spec, option) is not None:
            route, reason = f"spec.replace({option}=None)", "sizes are planned for the whole arms"
            if option == "by" and spec.sequential is not None:  # its segments go with `by`
                route = "spec.replace(by=None, sequential=<the same without segments=>)"
            value = getattr(spec, option)
            refuse("unsupported", field=option, value=value, route=route, reason=reason)
    treatments, others = _treatments(baseline), ()
    if treatments:
        share, arms = 0.5, len(treatments)
    else:
        share, others = _shares_of_treatment(spec, allocation)
        arms = 1 + len(others)
    test = Test(spec.alpha, spec.alternative)
    if metric is not None:
        test = planned_test(metric, spec, arms)
        if test.side != "two-sided" and test.level >= 0.5:
            route, reason = "fdr=0.1", "a one-sided test needs a level below one half"
            refuse("out_of_range", field="fdr", value=spec.fdr, route=route, reason=reason)
    asked = {"baseline": baseline, "test": test, "share": share, "others": others}
    return asked | {"metric": metric, "spec": spec}


def _metric(spec: Spec | None, name: str | None) -> Metric:
    """The metric of a spec by its name, which a spec with one metric need not be told."""
    metrics = {metric.name: metric for metric in (spec and spec.metrics) or ()}
    if name is None and len(metrics) == 1:
        return next(iter(metrics.values()))
    if name in metrics:
        return metrics[name]
    code = "missing_option" if name is None or not metrics else "unknown_metric"
    route = f"metric=<one of {', '.join(map(repr, metrics))}>"
    if not metrics:
        route = "spec=incr.Spec(metrics=[...]) or without metric= and spec="
    refuse(code, field="metric", value=name, allowed=tuple(metrics), route=route)


def _shares_of_treatment(spec: Spec, allocation: object) -> tuple[float, tuple[float, ...]]:
    """Treatment's share of its comparison with control, and the other treatment arms' over it.

    Of several treatment arms the smallest is sized: the others have at least its power.
    """
    planned = getattr(spec.design, "allocation", None)
    if planned is not None and allocation is not None:
        reason = "the spec's design already sets it"
        value, route = allocation, "without allocation="
        refuse("conflicting_option", field="allocation", value=value, route=route, reason=reason)
    if planned is None:
        if allocation is None:
            return 0.5, ()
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
    others = [share for arm, share in planned.items() if arm != control]
    if not others:
        route = "allocation={..., '<a treatment arm>': 0.5}"
        refuse("invalid_option", field="allocation", value=planned, route=route)
    least = min(others)
    share = least / (planned[control] + least)
    if not 0.0 < share < 1.0:
        route = "allocation=<shares nearer each other>"
        refuse("out_of_range", field="allocation", value=planned, route=route)
    others.remove(least)
    return share, tuple(other / least for other in others)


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
    baseline: object, lift: float | None, diff: float | Mapping[str, float] | None
) -> dict[str, object]:
    """The effect asked about, on one scale."""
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
        return {"lift": lift_of(diff, baseline.average)}
    return {"lift": check_number("lift", lift, above=-1.0)}


def _sizes(n_control: object, n_treatment: object, allocation: object) -> dict[str, int]:
    """The arm sizes given; one left out follows from the shares."""
    given = {"n_control": n_control, "n_treatment": n_treatment}
    given = {name: check_count(name, n) for name, n in given.items() if n is not None}
    if not given:
        refuse(
            "missing_option", field="n_control", value=None, route="n_control=<units in control>"
        )
    if len(given) == 2 and allocation is not None:
        route = "without allocation= or without n_treatment="
        reason = "both sizes are given"
        refuse(
            "conflicting_option", field="allocation", value=allocation, route=route, reason=reason
        )
    for name, n in given.items():
        if n > MOST_UNITS:
            refuse("out_of_range", field=name, value=n, route=f"{name}=<a smaller number>")
    return given


def _unit(words: Sequence[str], function: str) -> object:
    """The function of the first word that is not this module's to serve; None when all are."""
    word = next((word for word in words if word not in SERVED), None)
    return None if word is None else _units.require(word, function)


def _answer(request: Request) -> Plan:
    """The plan, from the unit that serves the request or from this module."""
    words = [request.baseline.kind, request.spec.design.kind]
    if request.metric is not None:
        words += [
            request.metric.kind,
            *(["covariate"] if len(request.metric.covariates) > 1 else []),
        ]
    words += [request.spec.sequential.kind] if request.spec.sequential is not None else []
    solve = _unit(words, "solve")
    return solve(request) if solve else answer(request, model_for(request))


# What this module serves: means, ratios and conversions


def answer(request: Request, model: Model) -> Plan:
    """The plan for a model: that of `model_for`, or one that a unit made of it."""
    if request.question == "size":
        shift = _shift(model, request)
        arms, found = _size(model, request, shift)
        plan = plan_for(request, arms, request.lift, found)
        fewer = arms.n_treatment - 1
        if model.guarded and fewer >= model.least:
            if Arms(model, model.control_beside(fewer), fewer).power(shift) >= model.target:
                return replace(plan, set_by="error")
        return plan
    arms = _given_arms(model, request)
    if request.question == "power":
        shift = _shift(model, request)
        found = exact_power.power(arms, shift) if model.counted else arms.power(shift)
        return plan_for(request, arms, request.lift, found)
    effects = Effects(arms)
    try:
        if model.counted:
            effect, found = exact_power.smallest_effect(arms)
        else:
            effect, found = effects.smallest()
    except NoEffect as lost:
        refuse_effect(request, lost)
    return plan_for(request, arms, effects.lift(effect), found)


def model_for(request: Request) -> Model:
    """The planned test as numbers, once what is declared fits together (§3.3, §4.2)."""
    metric, spec, test = request.metric, request.spec, request.test
    baseline = request.baseline
    if metric is not None:
        baseline = replace(baseline, kind=metric.kind)
        _check_fit(baseline, metric, spec)
    if test.scale == "diff":
        margin = metric.margin_diff
        route = written(metric, f"margin_lift={margin / baseline.average:.6g}")
        reason = (
            "the analysis tests this margin whatever the size, but it cannot be sized yet; as a "
        )
        reason += (
            "share of control's average it can, which is another test: it may need half or twice "
        )
        reason += "the units"
        refuse("unsupported", field="margin_diff", value=margin, route=route, reason=reason)
    rate, adjusted = baseline.kind == "conversion", bool(baseline.rho)
    prior = method = None
    if metric is not None:
        adjusted, prior, method = adjusted or metric.adjusted, metric.prior, metric.method
    clustered = baseline.cluster_size is not None
    by_counts = rate and not (clustered or adjusted or baseline.absorbed)
    if method == "exact" and (prior is not None or not by_counts):
        route = f"{written(metric)} without method="
        reason = "the exact test takes no prior and no absorbed factor"
        refuse("unsupported", field="method", value=method, route=route, reason=reason)
    by_design = spec.design.kind == "randomized" and baseline.uptake == 1.0
    model = Model(
        average=baseline.average,
        variance=baseline.effective_variance,
        rate=rate,
        uptake=baseline.uptake,
        eligible=baseline.eligible,
        cluster_size=baseline.cluster_size or 1.0,
        taking_part=baseline.clusters_eligible or 1.0,
        guarded=by_design and not (clustered or baseline.absorbed or by_counts),
        counted=(method or "auto") if by_counts and prior is None else None,
        test=test,
        target=request.power or 0.8,
        share=request.share,
    )
    if rate and model.treated_rate(0.0, test.null) > 1:
        route = written(metric, f"margin_lift=<at most {1.0 / model.average - 1.0:.6g}>")
        reason = "the margin allows a rate above 1"
        value = metric.margin_lift
        refuse("out_of_range", field="margin_lift", value=value, route=route, reason=reason)
    return model


def _check_fit(baseline: Baseline, metric: Metric, spec: Spec) -> None:
    """Refuse a baseline that describes another analysis than the one declared."""
    if baseline.rho and not metric.adjusted:
        route = f"{written(metric, "covariate='<column>'")} or a baseline without rho="
        reason = f"{metric.name!r} is analysed without a covariate, so it gains nothing from one"
        refuse("conflicting_option", field="rho", value=baseline.rho, route=route, reason=reason)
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


def _shift(model: Model, request: Request) -> Shift:
    """Where the lift puts treatment, refused when it takes a rate above 1."""
    lift = request.lift
    shift = model.shift(lift)
    if shift is None:
        most = (1.0 / model.average - 1.0) / model.uptake
        route, reason = f"lift=<at most {most:.6g}>", "the rate would be above 1"
        refuse("out_of_range", field="lift", value=lift, route=route, reason=reason)
    return shift


def _size(model: Model, request: Request, shift: Shift) -> tuple[Arms, object]:
    """The smallest arms with the power, and that power (§2.2)."""
    lift = request.lift
    toward = {"greater": 1.0, "less": -1.0}.get(model.test.side, shift.distance)
    if not shift.distance * toward > 0.0:
        null = f"{model.test.null:g}"
        reason = f"the test asks whether the lift is away from {null}, and this one is not"
        route = f"lift=<a number other than {null}>"
        if model.test.side != "two-sided":
            way = "above" if model.test.side == "greater" else "below"
            reason = f"the test looks for a lift {way} {null}"
            route = f"lift=<a number {way} {null}>"
        refuse("conflicting_option", field="lift", value=lift, route=route, reason=reason)
    if model.counted and model.average * (1.0 + lift * model.uptake) <= 0.0:
        found = None
    elif model.counted:
        found = exact_power.smallest_size(model, lift, shift)
    else:
        arms = smallest_size(model, lift, shift)
        found = None if arms is None else (arms, arms.power(shift))
    if found is None:
        route = "lift=<one further from the null> or power=<a lower one>"
        reason = "no arms that can be counted find it"
        refuse("out_of_range", field="lift", value=lift, route=route, reason=reason)
    return found


def arm_sizes(model: Model, request: Request) -> tuple[int, int]:
    """Control's and treatment's units as asked about, one left out taken from the shares."""
    n_control, n_treatment = request.n_control, request.n_treatment
    for name, n in (("n_control", n_control), ("n_treatment", n_treatment)):
        if n is not None:
            check_count(name, n, model.least)
    if n_control is None:
        n_control = model.control_beside(n_treatment)
    elif n_treatment is None:
        n_treatment = model.treatment_beside(n_control)
    return n_control, n_treatment


def _given_arms(model: Model, request: Request) -> Arms:
    """The arms asked about, refused when they hold too few clusters to test."""
    arms = Arms(model, *arm_sizes(model, request))
    if arms.df is not None and arms.df < 1:
        route = "n_control=<units in more clusters>"
        reason = "each arm needs two clusters with an analysed unit"
        value = min(arms.clusters)
        refuse("too_few_clusters", field="n_control", value=value, route=route, reason=reason)
    return arms


def plan_for(request: Request, arms: Arms, lift: float, found: float | exact_power.Power) -> Plan:
    """The answer with the counts a user can act on."""
    basis, upper = "asymptotic", None
    if isinstance(found, exact_power.Power):
        basis, upper = found.basis, None if found.basis == "asymptotic" else found.upper
        found = found.power
    clusters = arms.clusters or (None, None)
    some = arms.model.eligible < 1.0
    eligible = map(round, arms.analysed) if some else (None, None)
    eligible_control, eligible_treatment = eligible
    return Plan(
        n_control=arms.n_control,
        n_treatment=arms.n_treatment,
        # Rounded first, so that a share of 0.3 over 0.1 is three times as many and not one more.
        other_arms=tuple(math.ceil(round(arms.n_treatment * one, 6)) for one in request.others),
        lift=lift,
        power=found,
        alpha=request.test.level,
        alternative=request.test.side,
        basis=basis,
        power_upper=upper,
        clusters_control=clusters[0],
        clusters_treatment=clusters[1],
        eligible_control=eligible_control,
        eligible_treatment=eligible_treatment,
        notes=_small_pilot(getattr(request.baseline, "pilot_clusters", None)),
    )


def _small_pilot(clusters: int | None) -> tuple[Note, ...]:
    """How far off a plan can be whose noise was measured on few clusters."""
    if clusters is None or clusters >= FEW_CLUSTERS:
        return ()
    df = clusters - 1
    factor = raised(1.0, df)
    # Of ten such pilots, one shows so much of the noise that less is enough, and one so little
    # that more is needed.
    low, high = (df / float(special.chdtri(df, tail)) / factor for tail in (0.1, 0.9))
    message = (
        f"the noise was measured on {clusters} clusters, and its variance is planned as "
        f"{factor:.2g} times that: with eight such pilots in ten, the size needed is {low:.2g} to "
        f"{high:.2g} times the one planned"
    )
    details = {"clusters": clusters, "factor": factor, "least": low, "most": high}
    return (Note("small_pilot", message, details=details),)


def refuse_effect(request: Request, lost: NoEffect) -> NoReturn:
    """Say why arms of these sizes have no smallest effect (§6)."""
    route = "larger n_control= and n_treatment= or power=<a lower one>"
    if lost.reason == "at_or_below_null_power":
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


# A baseline from data (§1.3)


def _from_units(data: object, metric: Metric, spec: Spec) -> dict[str, object]:
    """The fields of a baseline read from the control arm."""
    clustered = getattr(spec.design, "cluster", None) is not None
    uptake = getattr(spec.design, "uptake", None)
    by_unit = clustered or uptake is not None
    if isinstance(data, Summary):
        if by_unit:
            route = "data=<the table with one row per unit>"
            reason = "a summary does not hold how units differ within clusters, nor who took up"
            refuse("unsupported", field="data", value=data, route=route, reason=reason)
        reading = read(data, spec)
        found = _of_sums(metric, reading.control, reading.moments)
        return found | taking_part(data, spec, reading.control)
    if source_of(data) and not by_unit:
        summary, control = _pilot_sums(data, spec)
        found = _of_sums(metric, control, summary.moments)
        return found | taking_part(summary, spec, control)
    table, control = pilot_table(data, spec)
    metric = table.metrics[0]  # a warehouse has its own rule for a unit without a value
    if clustered:
        found = _clustered(metric, table, control)
    else:
        found = _of_sums(metric, control, table.moments([metric], None))
    found |= taking_part(data, spec, control)
    return found | ({"uptake": _uptake(table, control)} if uptake is not None else {})


def _of_sums(metric: Metric, control: str, sums: Mapping[Slice, Moments]) -> dict[str, object]:
    return _unclustered(metric, control, {key.arm: held for key, held in sums.items()})


def _pilot_sums(data: object, spec: Spec) -> tuple[Summary, str]:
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


def taking_part(data: object, spec: Spec, control: str) -> dict[str, float]:
    """The share of control's units, and of its clusters, that the trigger of a source picked."""
    if not (isinstance(data, Summary) or _is_log(data)) or data.trigger is None:
        return {}
    summary = data if isinstance(data, Summary) else summary_of(data, spec)
    every, picked = summary.arms, summary.trigger.arms
    found = {"eligible": picked.units[control] / every.units[control]}
    if every.clusters is not None:
        found["cluster_size"] = every.units[control] / every.clusters[control]
        found["clusters_eligible"] = picked.clusters[control] / every.clusters[control]
    return found


def pilot_table(data: object, spec: Spec) -> tuple[Table, str]:
    """The checked table, with an uptake column as one more metric, and its control arm."""
    data, spec = _with_arm(data, spec)
    if word := source_of(data):
        data, spec = _units.require(word, "units")(data, spec)
    uptake = getattr(spec.design, "uptake", None)
    if uptake is not None:
        spec = spec.replace(metrics=(*spec.metrics, conversion(uptake, name="(uptake)")))
    control = spec.names()["control"]
    table = check_table(data, spec, {}, (), control=control)
    # A boolean column spells its labels in lower case, whatever Python writes.
    return table, control if control in table.arms else control.lower()


def raised(variance: float, df: int) -> float:
    """The upper confidence bound of a variance measured with that many degrees of freedom."""
    return variance * df / float(special.chdtri(df, CONFIDENCE))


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
    found = {"kind": metric.kind, "average": _positive(metric, float(top / bottom))}
    found["variance"] = raised(_varying(metric, float(raw / bottom**2)), held.n - 1)
    if metric.adjusted:
        x, every = len(weights), list(arms.values())
        _check_enough(metric, min(one.n for one in every), "units", "every arm")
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
        found["rho"] = math.sqrt(max(0.0, 1.0 - float(left / raw)))
    return found


def _cov(moments: Moments, one: int, other: int) -> Fraction:
    return Fraction(covariance(moments, one, other))


def _spread(moments: Moments, weights: Sequence[Fraction]) -> Fraction:
    """The variance of a weighted sum of the columns, exact in their covariances."""
    return sum(
        a * b * _cov(moments, i, j) for i, a in enumerate(weights) for j, b in enumerate(weights)
    )


def _clustered(metric: Metric, table: Table, control: str) -> dict[str, object]:
    """A baseline from units in clusters, with how alike those of one cluster are (§1.3 step 4)."""
    values = table.values(None, metric)
    kept = (table.arm == table.arms.index(control)) & ~np.isnan(values[metric.outcome])
    outcome = values[metric.outcome][kept]
    _, cluster, sizes = np.unique(table.cluster[kept], return_inverse=True, return_counts=True)
    n, count = len(outcome), len(sizes)
    _check_enough(metric, count, "clusters")
    if n == count:
        _refuse_pilot(metric, "cluster", "no cluster of control has two units to compare")
    average, bottom = outcome.mean(), 1.0
    if metric.kind == "ratio":
        denominator = values[metric.denominator][kept]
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
        "pilot_clusters": count,
    }


def _uptake(table: Table, control: str) -> float:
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


def _check_enough(metric: Metric, n: int, what: str, where: str = "control") -> None:
    if n < 2:
        _refuse_pilot(metric, "data", f"{where} needs two or more {what} with a value")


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
