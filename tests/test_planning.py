"""Sizing: values from R, what a size and a smallest lift promise, pilots, and refusals."""

import bisect
import math
import pickle
import re
import sys
import warnings
from dataclasses import replace
from datetime import datetime, timedelta
from functools import cache, partial
from types import ModuleType, SimpleNamespace

import ibis
import numpy as np
import polars as pl
import pytest
from scipy import optimize, special, stats

import increment as incr
from increment import _units, cells, exact_power
from increment import compare as compare_module
from increment import pilot as pilot_module
from increment.cells import Key, Test
from increment.compare import compare
from increment.errors import IncrementError, InvalidArgument, InvalidData, OutOfRange, Unsupported
from increment.moments import bernoulli
from increment.planning import Baseline, Plan

from .warehouse_support import connect

SPEND = Baseline.mean(20.0, 20.0)
CLUSTERS = Baseline.mean(20.0, 20.0, cluster_size=10, icc=0.1, cluster_size_cv=0.5)
RATIO = Baseline.ratio(
    numerator_mean=10.0, denominator_mean=4.0, numerator_sd=3.0, denominator_sd=1.0, correlation=0.5
)


def welch_by_hand(gap, treatment, control, u_t, u_c, tail):
    """The chance that Welch's one-sided test at `tail` rejects when the truth lies `gap` beyond the
    null; `treatment` and `control` are the two terms of the estimate's variance. With 30 or more
    in both arms, Student's t moved by the distance; below, a sum over what a small arm's sample
    variance can be."""

    def welch(x, y):
        return (treatment * x + control * y) ** 2 / (
            (treatment * x) ** 2 / (u_t - 1) + (control * y) ** 2 / (u_c - 1)
        )

    whole = treatment + control
    if min(u_t, u_c) >= 30:
        df = welch(1.0, 1.0)
        return stats.nct.sf(stats.t.isf(tail, df), df, gap / math.sqrt(whole))

    def variance(u):  # a sample variance over its truth: its values and their chances
        if u >= 30:
            return np.ones(1), np.ones(1)
        nodes, weights = special.roots_genlaguerre(60, (u - 1) / 2 - 1)
        return 2 * nodes / (u - 1), weights / weights.sum()

    (x, w_x), (y, w_y) = variance(u_t), variance(u_c)
    x, y = x[:, None], y[None, :]
    seen = stats.t.isf(tail, welch(x, y)) * np.sqrt(treatment * x + control * y)
    return float(
        (w_x[:, None] * w_y[None, :] * special.ndtr((gap - seen) / math.sqrt(whole))).sum()
    )


def by_hand(baseline, lift, n_control, n_treatment, alpha=0.05, alternative="two-sided"):
    """The power of Welch's t on the log ratio against a change that multiplies the values, or
    lowers each by as much.

    The test rejects once the effect seen is `beyond` of its own errors; that error is the one at
    the means seen there, where an effect smaller than the truth comes with a noisier small arm.
    """
    sides = 2 if alternative == "two-sided" else 1
    tail, full = alpha / sides, abs(math.log1p(lift))
    unit = baseline.variance / baseline.average**2
    treatment = unit / n_treatment / min(1.0 + lift, 1.0) ** 2
    control, sign = unit / n_control, 1.0 if lift > 0 else -1.0
    whole = treatment + control
    df = whole**2 / (treatment**2 / (n_treatment - 1) + control**2 / (n_control - 1))
    beyond = stats.t.isf(tail, df)

    def left(short):
        seen = treatment * math.exp(2.0 * sign * short * treatment / whole)
        seen += control * math.exp(-2.0 * sign * short * control / whole)
        return full - short - beyond * math.sqrt(seen)

    gap = full
    if left(0.0) > 0.0:
        gap = min(full, beyond * math.sqrt(whole) + optimize.brentq(left, 0.0, full, xtol=1e-15))
    arms = treatment, control, n_treatment, n_control, tail
    return welch_by_hand(gap, *arms) + (sides - 1) * welch_by_hand(-gap, *arms)


def by_the_verdicts(test, rate, lift, n, m):
    """The chance of the counts that `compare` finds an effect in, by the edges in every row."""
    found, treated = 0.0, stats.binom(m, rate * (1.0 + lift))
    likely = range(int(treated.ppf(1e-7)), int(treated.isf(1e-7)) + 2)
    for i in np.flatnonzero(stats.binom.pmf(np.arange(n + 1), n, rate) > 1e-8).tolist():

        @cache
        def verdict(j, i=i):
            arms = bernoulli("y", n, i), bernoulli("y", m, j)
            return compare(Key("y", "t"), "conversion", *arms).cut(test).direction

        above = bisect.bisect_left(likely, True, key=lambda j: j > m or verdict(j) == "higher")
        below = bisect.bisect_left(likely, True, key=lambda j: j > m or verdict(j) != "lower")
        found += stats.binom.pmf(i, n, rate) * treated.sf(likely.start + above - 1)
        found += stats.binom.pmf(i, n, rate) * treated.cdf(likely.start + below - 1) if below else 0
    return found


@pytest.mark.parametrize(
    ("baseline", "options"),
    [
        (Baseline.mean(1.0, math.sqrt(2.0)), {"lift": 0.2}),
        (RATIO, {"lift": 0.1}),
        (SPEND, {"lift": -0.05}),
        (SPEND, {"lift": 0.05, "alternative": "greater"}),
        (SPEND, {"lift": -0.05, "alternative": "less"}),
        (SPEND, {"lift": 0.05, "alpha": 0.01}),
        (SPEND, {"lift": 0.3, "allocation": {"control": 9, "treatment": 1}}),
        (SPEND, {"lift": 0.3, "allocation": {"control": 1, "treatment": 9}}),
        (  # a small treatment arm and one side: 12 against 3
            Baseline.mean(1.0, 0.1),
            {"lift": -0.2559, "alternative": "less", "allocation": {"control": 4, "treatment": 1}},
        ),
        (Baseline.mean(1.0, 0.5), {"lift": 0.446}),  # 30 an arm, and 29 is scored by the sum
    ],
)
def test_the_size_the_power_and_the_smallest_lift_of_a_mean(baseline, options):
    plan = incr.sample_size(baseline, **options)
    given = {name: options[name] for name in ("alpha", "alternative") if name in options}
    sizes = {"n_control": plan.n_control, "n_treatment": plan.n_treatment}
    assert plan.power == pytest.approx(by_hand(baseline, plan.lift, **sizes, **given), abs=1e-9)
    fewer = incr.power(baseline, **options, n_treatment=plan.n_treatment - 1)
    assert plan.power >= 0.8 > fewer.power
    if options.get("alternative") == "less" or plan.lift > 0:
        smallest = incr.mde(baseline, **sizes, power=plan.power, **given)
        assert smallest.lift == pytest.approx(plan.lift, rel=1e-6)


# The rate's from SciPy: Welch's t on the log ratio, with treatment's term (1 - 0.315) / (0.315 n)
# and control's (1 - 0.3) / (0.3 n)
@pytest.mark.parametrize(
    ("baseline", "options", "power"),
    [
        (Baseline.conversion(0.3), {"lift": 0.05, "n_control": 20_000}, 0.9014349988446453),
        # extreme baselines: their variances lie beyond float range; the power is the chance when
        # the effect is far beyond the noise (1), and the level when it is lost in it (0.05)
        (Baseline.mean(1e300, 1e-150), {"lift": 0.1, "n_control": 400}, 1.0),
        (Baseline.mean(1e-200, 1e100), {"lift": 0.1, "n_control": 400}, 0.05),
    ],
)
def test_powers(baseline, options, power):
    plan = incr.power(baseline, **options)
    assert plan.power == pytest.approx(power, rel=1e-9)
    assert plan.n_total == plan.n_control + plan.n_treatment


START = datetime(2025, 3, 3).date()


WEEK = incr.Traffic.weekly(35_000)  # 5,000 new users a day
HALVES = {"control": 0.5, "treatment": 0.5}
CURVE = (10_000, 8_000, 6_000, 4_000, 2_000, 1_000, 500, 400, 300, 200)
BENT = incr.Traffic(new=CURVE)  # 31,500 in by day 7, 32,400 by day 10, the last day read
SPENT = incr.mean("spent", days=7, role="primary", better="higher")  # waits 6 days
ACTIVE = incr.retention("active", 7, role="primary", better="higher")  # day 7 or later: waits 7
LATE = incr.retention("active", (21, 28), role="primary", better="higher")  # waits 27, not 7
GUARD = incr.retention(
    "active", (7, 14), role="guardrail", better="higher", margin_diff=0.02
)  # waits 13
FORTNIGHT = incr.mean("spent", days=14)  # waits 13 days
TEN = incr.Traffic.weekly(10)
LOOKED = incr.Spec(
    metrics=[incr.mean("y")],
    sequential=incr.Sequential(method="asymptotic", looks=4),
    control="control",
    design=incr.Randomized(allocation={"control": 1, "treatment": 1}),
    arm="variant",
    unit="user",
    exposed="on",
)
WEEKLONG = incr.Spec(metrics=[incr.mean("y", days=7)])
THREE = incr.Randomized(allocation={"control": 1, "a": 1, "b": 1})


@pytest.mark.parametrize(
    ("traffic", "metrics", "design", "n_total", "days", "to_enter"),
    [
        (WEEK, [], None, 35_000, 7, 7),  # 35,000 in on day 7 exactly: that day counts
        (WEEK, [], None, 35_001, 14, 14),  # one more is a day later, and so a week
        (WEEK, [SPENT], None, 45_000, 21, 15),  # in by day 9, and 6 more: 15
        (WEEK, [ACTIVE], None, 40_000, 21, 14),  # in by day 8, and 7 more: 15
        (WEEK, [LATE], None, 40_000, 35, 8),  # in by day 8, and 27 more: 35
        (WEEK, [SPENT, GUARD], None, 40_000, 21, 8),  # the guardrail's 13 count: 21
        (WEEK, [incr.mean("spent")], THREE, 45_000, 14, 14),  # every arm: in by day 9
        (incr.Traffic.weekly(35_000, enrolled=0.2), [], None, 40_000, 42, 42),  # 1,000 a day
        (incr.Traffic.weekly(70_000, enrolled=0.5), [], None, 30_000, 7, 7),  # 5,000 a day: day 6
        # 500 a day, and 4,500 more from day 8: 500 e + 4,500 (e - 7) is 38,500 on day 14
        (incr.Traffic.weekly(70_000, enrolled={1: 0.05, 8: 0.5}), [], None, 38_501, 21, 21),
        (incr.Traffic.weekly(70_000, enrolled={1: 0.05, 8: 0.5}), [], None, 3_000, 7, 7),  # day 6
        # next to nobody until day 8, then 5,000 a day: 35,000 in on day 14
        (incr.Traffic.weekly(35_000, enrolled={1: 1e-320, 8: 1.0}), [], None, 35_000, 14, 14),
        (BENT, [], None, 31_501, 14, 14),  # 31,500 by day 7: day 8
        # half of the 31,500 by day 7, and half of the 30,000 that two days fewer bring: 30,750
        (incr.Traffic(new=CURVE, enrolled={1: 0.5, 3: 1.0}), [], None, 30_751, 14, 14),
        (BENT, [], None, 32_400, 14, 14),  # day 10, the last read; its week runs past the table
    ],
)
def test_a_plan_says_how_many_days_it_takes(traffic, metrics, design, n_total, days, to_enter):
    spec = incr.Spec(metrics=metrics, control="control", design=design) if metrics else None
    sized = metrics[0] if metrics else None
    baseline = Baseline.conversion(0.3) if sized and sized.kind == "conversion" else SPEND
    asked = {"metric": sized and sized.name, "lift": 0.05, "n_total": n_total, "traffic": traffic}
    plan = incr.power(baseline, spec, **asked)
    assert (plan.days, plan.entry_days, plan.days_expected) == (days, to_enter, None)
    # A typed baseline and no metric in view with a window: the plan says it counted no wait.
    assert ("window_not_counted" in [note.code for note in plan.notes]) == (days == to_enter)


@pytest.mark.parametrize(
    "metrics",
    [[incr.mean("y", days=1)], [incr.mean("y"), incr.mean("later", days=7, role="secondary")]],
    ids=["a window that waits 0 days", "a secondary's window"],
)
def test_a_plan_shown_a_window_it_need_not_wait_for_says_nothing(metrics):
    plan = incr.power(
        SPEND, incr.Spec(metrics=metrics), metric="y", lift=0.05, n_total=40_000, traffic=WEEK
    )
    assert "window_not_counted" not in [note.code for note in plan.notes]
    assert plan.days == plan.entry_days == 14


def test_traffic_changes_no_size():
    plain, dated = (
        incr.sample_size(SPEND, lift=0.03, **given) for given in ({}, {"traffic": WEEK})
    )
    assert (dated.n_total, dated.power) == (plain.n_total, plain.power)
    assert dated.days == 14  # any size from 35,001 to 40,000 is in by day 8
    assert incr.mde(SPEND, n_total=40_000, traffic=WEEK).days == 14
    # A unit that plans for itself: its plan gets its days too.
    middle = Baseline.from_data(
        pl.DataFrame({"y": [float(i) for i in range(1, 201)]}), incr.quantile("y", 0.5)
    )
    assert incr.power(middle, lift=0.05, n_total=40_000, traffic=WEEK).days == 14


def test_weeks_are_the_whole_length_of_the_experiment():
    windowed = incr.Spec(metrics=[incr.mean("y", days=7)])
    found = incr.power(SPEND, windowed, lift=0.05, traffic=WEEK, weeks=2)
    same = incr.power(SPEND, windowed, lift=0.05, n_total=40_000)  # 14 - 6 = 8 days of 5,000
    assert (found.n_total, found.days, found.entry_days) == (40_000, 14, 8)
    assert found.power == same.power
    smallest = incr.mde(SPEND, traffic=WEEK, weeks=2)  # no window: 14 days of 5,000
    assert (smallest.n_total, smallest.days) == (70_000, 14)
    assert smallest.lift == incr.mde(SPEND, n_total=70_000).lift
    assert incr.power(SPEND, lift=0.05, traffic=BENT, weeks=1).n_total == 31_500


NEW_USERS = [80, 60, 50, 40, 35, 30, 25, 22, 20, 18, 16, 15, 14, 13, 13, 13] + [12] * 33


def days_log(new=NEW_USERS):
    """A row for every unit on every day from its entry to the last of `new`'s days."""
    entered = np.repeat(np.arange(len(new)), new)
    unit = np.arange(len(entered))
    units = pl.DataFrame(
        {"user_id": unit, "entered": entered, "variant": np.where(unit % 2, "treatment", "control")}
    )
    table = units.join(pl.DataFrame({"after": range(len(new))}), how="cross")
    table = table.filter(pl.col("entered") + pl.col("after") < len(new))
    rng = np.random.default_rng(1)
    return table.with_columns(
        exposed_on=pl.lit(START) + pl.duration(days=pl.col("entered")),
        day=pl.lit(START) + pl.duration(days=pl.col("entered") + pl.col("after")),
        spent=pl.Series(rng.gamma(2.0, 5.0, len(table))),
        active=pl.Series(rng.random(len(table)) < 0.3),
    ).drop("entered", "after")


def counted(table, spec, days):
    """The units the analysis reads for the metric on a table cut after its first `days` days."""
    kept = table.filter(pl.col("day") < START + timedelta(days=days))
    frame = incr.analyze(kept, spec).to_frame(detail="full")
    return int(frame["n_control"][0] + frame["n_treatment"][0])


LOGGED = {
    "arm": "variant",
    "control": "control",
    "unit": "user_id",
    "date": "day",
    "exposed": "exposed_on",
}


@pytest.mark.parametrize(
    ("metric", "baseline", "lift"),
    [
        (SPENT, Baseline.mean(10.0, 10.0), 0.3),
        (ACTIVE, Baseline.conversion(0.3), 0.45),
        (LATE, Baseline.conversion(0.3), 0.45),
    ],
    ids=["days=7", "band=7", "band=(21, 28)"],
)
def test_the_analysis_reads_the_units_planned_on_the_plans_last_day(metric, baseline, lift):
    table = days_log()
    spec = incr.Spec(metrics=[metric], **LOGGED)
    traffic = incr.Traffic.from_data(table, unit="user_id", date="day")
    plan = incr.sample_size(baseline, spec, lift=lift, traffic=traffic)
    # The days of entry are the fewest whole weeks with the wait that bring the units planned.
    assert counted(table, spec, plan.days) >= plan.n_total > counted(table, spec, plan.days - 7)


def test_under_looks_the_last_look_reads_the_units_planned_and_a_day_earlier_fewer():
    table = days_log()
    looked = incr.Spec(
        metrics=[SPENT],
        sequential=incr.Sequential(method="asymptotic", looks=14),
        design=incr.Randomized(allocation={"control": 0.5, "treatment": 0.5}),
        **LOGGED,
    )
    traffic = incr.Traffic.from_data(table, unit="user_id", date="day")
    plan = incr.sample_size(Baseline.mean(10.0, 10.0), looked, lift=0.45, traffic=traffic)
    spec = looked.replace(sequential=plan.sequential)
    assert counted(table, spec, plan.days) >= plan.n_total > counted(table, spec, plan.days - 1)


def test_each_look_and_the_last_day_read_their_units_though_a_secondary_waits_longer():
    table = days_log()
    late = incr.retention("active", (21, 28), role="secondary")
    looked = incr.Spec(
        metrics=[SPENT, late],
        sequential=incr.Sequential(method="asymptotic", looks=4),
        design=incr.Randomized(allocation={"control": 0.5, "treatment": 0.5}),
        **LOGGED,
    )
    traffic = incr.Traffic.from_data(table, unit="user_id", date="day")
    plan = incr.sample_size(
        Baseline.mean(10.0, 10.0), looked, metric="spent", lift=0.45, traffic=traffic
    )
    spec = looked.replace(sequential=plan.sequential)
    entered = np.cumsum(NEW_USERS)
    for look in (1, 2, 3, 4):
        units = look / 4 * plan.n_total
        day = int(np.argmax(entered >= units)) + 1 + 27  # in, and the secondary's window over
        assert counted(table, spec, day) >= units > counted(table, spec, day - 7)
    assert plan.days == day


TAKES = incr.Encouragement(uptake="took", uptake_days=21, allocation=HALVES)


@pytest.mark.parametrize(
    ("design", "looks", "date", "days"),
    [
        (None, None, None, 14),  # read once, a secondary is not waited for: 8 + 6, in whole weeks
        (None, 4, None, 35),  # a look leaves out a user who misses any metric: 8 + 27
        # A typed baseline may be for a log, which leaves a user out for 21 whole days: 8 + 21,
        (TAKES, 4, None, 29),
        (TAKES, None, None, 35),  # read once too
        (TAKES, 4, "day", 28),  # a table of days knows it a day sooner,
        (TAKES, None, "day", 14),  # and read once it waits for none
    ],
)
def test_a_plan_waits_for_everything_its_reading_needs(design, looks, date, days):
    later = incr.retention("active", (21, 28), role="secondary")
    if design is not None:  # an encouragement reads no retention
        later = incr.mean("active", days=1, role="secondary")
    spec = incr.Spec(
        metrics=[SPENT, later],
        design=design or incr.Randomized(allocation=HALVES),
        sequential=incr.Sequential(method="asymptotic", looks=looks) if looks else None,
        control="control",
        arm="variant",
        unit="user",
        exposed="on",
        date=date,
    )
    baseline = Baseline.mean(20.0, 20.0, **({} if design is None else {"uptake": 0.3}))
    plan = incr.power(baseline, spec, metric="spent", lift=0.05, n_total=40_000, traffic=WEEK)
    assert plan.days == days


@pytest.mark.parametrize(
    ("baseline", "field", "route"),
    [(SPEND, "weeks", "incr.mde("), (CLUSTERS, "traffic", "without traffic= and weeks=")],
    ids=["days", "clusters"],
)
def test_a_size_takes_no_weeks_and_says_what_does(baseline, field, route):
    with pytest.raises(IncrementError) as refused:
        incr.sample_size(baseline, lift=0.05, traffic=WEEK, weeks=2.5)
    assert "2.5" not in refused.value.route  # which the named call would refuse in turn
    with pytest.raises(IncrementError) as refused:
        incr.sample_size(baseline, lift=0.05, traffic=WEEK, weeks=3)
    assert (refused.value.field, route in refused.value.route) == (field, True)
    assert incr.mde(SPEND, traffic=WEEK, weeks=3).n_total
    assert incr.sample_size(baseline, lift=0.05).n_total


@pytest.mark.integration
@pytest.mark.parametrize("looks", [None, 4], ids=["read once", "looks"])
def test_a_log_has_the_planned_units_once_their_days_to_take_up_are_over(looks):
    entered = np.repeat(np.arange(len(NEW_USERS)), NEW_USERS)
    unit, begin = np.arange(len(entered)), datetime(2025, 3, 3)
    at = [begin + timedelta(days=int(day), hours=9) for day in entered]
    users = pl.DataFrame({"id": unit, "arm": np.where(unit % 2, "treatment", "control"), "at": at})
    amount = pl.Series(np.random.default_rng(2).gamma(2.0, 5.0, len(unit)))
    sales = users.select("id", amount=amount, ts=pl.col("at") + timedelta(hours=2))
    # The events are complete well past the last day that a plan asks for.
    last = sales[-1:].with_columns(ts=begin + timedelta(days=len(NEW_USERS) + 30))
    taps = users.filter(
        (pl.col("id") % 10 < 1) | ((pl.col("id") % 2 == 1) & (pl.col("id") % 10 < 7))
    )
    taps = pl.concat(
        [taps.select("id", ts=pl.col("at") + timedelta(hours=1)), last.select("id", "ts")]
    )
    con = connect()
    log = con.create_table("users", users.to_arrow())
    events = incr.measure.Events(
        con.create_table("sales", pl.concat([sales, last]).to_arrow()), time="ts"
    )
    tapped = incr.measure.Events(con.create_table("taps", taps.to_arrow()), time="ts")
    data = incr.Exposures(
        log,
        unit="id",
        arm="arm",
        exposed="at",
        start=begin.date(),
        observed_through=begin.date() + timedelta(days=len(NEW_USERS) - 1),
        measures={
            "spent": incr.measure.total(events, "amount", days=7),
            "took": incr.measure.occurred(tapped),
        },
    )
    design = incr.Encouragement(uptake="took", uptake_days=14, allocation=HALVES)
    spec = incr.Spec(
        metrics=[incr.mean("spent")],
        control="control",
        design=design,
        sequential=incr.Sequential(method="asymptotic", looks=looks) if looks else None,
    )
    traffic = incr.Traffic.from_data(log, unit="id", date="at")
    read = Baseline.from_data(data, incr.mean("spent"), control="control", design=design)
    entered_by = np.cumsum(NEW_USERS)
    for baseline, noted in ((read, False), (Baseline.mean(10.0, 7.0, uptake=0.6), True)):
        plan = incr.sample_size(baseline, spec, lift=0.6, traffic=traffic)
        assert ("window_not_counted" in [note.code for note in plan.notes]) == noted
        planned = spec.replace(sequential=plan.sequential)

        def counted_there(days, planned=planned):
            seen = replace(data, observed_through=begin.date() + timedelta(days=days - 1))
            frame = incr.analyze(seen, planned).to_frame(detail="full")
            frame = frame.filter(pl.col("estimand") == "itt")
            return int(frame["n_control"][0] + frame["n_treatment"][0])

        assert counted_there(plan.days) >= plan.n_total
        for look in range(1, (looks or 0) + 1):
            units = look / looks * plan.n_total
            day = int(np.argmax(entered_by >= units)) + 1 + 14  # in, and 14 whole days over
            assert counted_there(day) >= units > counted_there(day - 1)
        assert plan.days - plan.entry_days >= 14


@pytest.mark.integration
def test_a_measure_with_days_in_a_warehouse_counts_its_wait():
    entered = np.repeat(np.arange(len(NEW_USERS)), NEW_USERS)
    unit, begin = np.arange(len(entered)), datetime(2025, 3, 3)
    at = [begin + timedelta(days=int(day), hours=9) for day in entered]
    users = pl.DataFrame({"id": unit, "arm": np.where(unit % 2, "treatment", "control"), "at": at})
    amount = pl.Series(np.random.default_rng(2).gamma(2.0, 5.0, len(unit)))
    sales = users.select("id", amount=amount, ts=pl.col("at") + timedelta(days=2))
    # The events table is read to a day past the log's last.
    last = sales[-1:].with_columns(ts=begin + timedelta(days=len(NEW_USERS) + 5))
    con = connect()
    log = con.create_table("users", users.to_arrow())
    events = incr.measure.Events(
        con.create_table("sales", pl.concat([sales, last]).to_arrow()), time="ts"
    )
    data = incr.Exposures(
        log,
        unit="id",
        arm="arm",
        exposed="at",
        start=begin.date(),
        observed_through=begin.date() + timedelta(days=len(NEW_USERS) - 1),
        measures={
            "spent": incr.measure.total(events, "amount", days=7),
            "ever": incr.measure.total(events, "amount"),  # no window
        },
    )
    traffic = incr.Traffic.from_data(log, unit="id", date="at")

    def planned(one, **asked):
        baseline = Baseline.from_data(data, one, control="control")
        plan = incr.sample_size(baseline, lift=0.3, traffic=traffic, **asked)
        # The log says what its measures wait for, also when that is nothing.
        assert "window_not_counted" not in [note.code for note in plan.notes]
        return plan

    def counted_there(days):
        seen = replace(data, observed_through=begin.date() + timedelta(days=days - 1))
        frame = incr.analyze(seen, metrics=[incr.mean("spent")], control="control")
        frame = frame.to_frame(detail="full")
        return int(frame["n_control"][0] + frame["n_treatment"][0])

    plan = planned(incr.mean("spent"))
    assert counted_there(plan.days) >= plan.n_total > counted_there(plan.days - 7)
    # A guardrail's measure waits too, whichever metric the baseline was read for.
    ever = incr.mean("ever", role="primary", better="higher")
    guard = incr.mean("spent", role="guardrail", better="higher", margin_lift=0.1)
    guarded = incr.Spec(metrics=[ever, guard])
    middle, free = planned(incr.quantile("spent", 0.5)), planned(ever)
    held = planned(ever, spec=guarded, metric="ever")
    assert [plan.days - plan.entry_days for plan in (middle, free, held)] == [6, 0, 6]


def test_a_baseline_read_with_a_window_counts_its_wait_without_a_spec():
    table, spent = days_log(), incr.mean("spent", days=7)
    summed = incr.summarize(table, incr.Spec(metrics=[spent], **LOGGED))
    baseline = Baseline.from_data(summed, spent, arm="variant", control="control")
    traffic = incr.Traffic.from_data(table, unit="user_id", date="day")
    plan = incr.sample_size(baseline, lift=0.3, traffic=traffic)
    assert plan.days - plan.entry_days == 6
    assert "window_not_counted" not in [note.code for note in plan.notes]


def test_a_refusal_under_weeks_keeps_what_it_says_by_machine():
    said = []
    for given in ({"n_total": 10}, {"traffic": TEN, "weeks": 1}):
        with pytest.raises(OutOfRange) as refused:
            incr.mde(SPEND, **given)
        said.append(refused.value.details)
    assert said[1] == said[0] != {}


def ask(baseline=SPEND, spec=None, lift=0.05, **given):
    solve = incr.mde if lift is None else partial(incr.power, lift=lift)
    return solve(baseline, spec, **given)


WAYS = "incr.Traffic.weekly("
WHOLE = {"n_total": 9_000, "traffic": WEEK}
FULL = incr.Traffic(new=(*CURVE, 100, 100, 100, 100))
FEW, MORE = (incr.Traffic(new=(2,) + (10,) * days) for days in (6, 7))
VAST = incr.Traffic.weekly(1e12)
LONG = incr.Spec(metrics=[FORTNIGHT])


@pytest.mark.parametrize(
    ("given", "error", "field", "route", "mended"),
    [
        ({"n_total": 9_000, "traffic": 9}, InvalidArgument, "traffic", WAYS, {"traffic": WEEK}),
        ({"weeks": 2}, InvalidArgument, "traffic", WAYS, {"traffic": WEEK}),
        (WHOLE | {"baseline": CLUSTERS}, Unsupported, "traffic", "without", {"traffic": None}),
        (WHOLE | {"weeks": 2}, InvalidArgument, "weeks", "without weeks=", {"weeks": None}),
        ({"traffic": WEEK, "weeks": 0}, OutOfRange, "weeks", "weeks=1", {"weeks": 1}),
        ({"traffic": WEEK, "weeks": 2.5}, InvalidArgument, "weeks", "a whole", {"weeks": 2}),
        ({"traffic": VAST, "weeks": 52}, OutOfRange, "weeks", "fewer", {"weeks": 1}),
        ({"traffic": WEEK, "weeks": 1, "spec": LONG}, OutOfRange, "weeks", "=2", {"weeks": 2}),
        # Past the days read: a size, the weeks, and the fewest weeks that hold the wait.
        ({"n_total": 32_401, "traffic": BENT}, OutOfRange, "traffic", "10 days", {"traffic": FULL}),
        ({"weeks": 2, "traffic": BENT}, OutOfRange, "traffic", "10 days", {"traffic": FULL}),
        ({"weeks": 2, "traffic": BENT}, OutOfRange, "traffic", WAYS, {"traffic": WEEK}),
        (
            {"spec": WEEKLONG, "weeks": 1, "traffic": FEW},
            OutOfRange,
            "traffic",
            "7 days",
            {"weeks": 2, "traffic": MORE},
        ),
        # Too short for the arms of a plan with looks, and for any smallest lift.
        ({"spec": LOOKED, "traffic": TEN, "weeks": 1}, OutOfRange, "weeks", "=<more", {"weeks": 5}),
        ({"lift": None, "traffic": TEN, "weeks": 1}, OutOfRange, "power", "=<more", {"weeks": 40}),
    ],
)
def test_a_refusal_of_days_names_its_field_and_a_route_that_answers(
    given, error, field, route, mended
):
    with pytest.raises(error) as raised:
        ask(**given)
    assert (raised.value.field, route in raised.value.route) == (field, True)
    assert ask(**given | mended).n_total


def test_a_small_plan_has_the_power_of_welchs_test():
    """Of Welch's t on the log ratio in 200,000 simulated experiments of Normal values each, standard
    errors 0.0008 and 0.0011. The Normal planned 3 an arm at 0.894 for the first and promised 0.800
    for the second."""
    equal = incr.sample_size(Baseline.mean(20.0, 2.0), lift=0.3)
    uneven = incr.power(Baseline.mean(1.0, 0.1), lift=0.2033, n_control=12, n_treatment=3)
    assert equal.n_treatment == 4
    assert (equal.power, uneven.power) == pytest.approx((0.8297, 0.5402), abs=0.005)


def test_a_conversions_smallest_lift_and_the_size_it_is_planned_with():
    rate = Baseline.conversion(0.3)
    lift = incr.mde(rate, n_control=20_000).lift
    assert lift == pytest.approx(0.04306154677612521, rel=1e-6)
    assert incr.sample_size(Baseline.conversion(0.1), lift=0.05).n_treatment == 57_781


@pytest.mark.parametrize(
    ("baseline", "options"),
    [
        (SPEND, {"lift": 0.05}),
        (SPEND, {"lift": -0.07, "allocation": {"control": 0.3, "treatment": 0.7}}),
        (CLUSTERS, {"lift": 0.05, "alternative": "greater"}),
        (replace(SPEND, uptake=0.4, eligible=0.5), {"lift": 0.2}),
        (replace(CLUSTERS, eligible=0.4, clusters_eligible=0.8), {"lift": 0.1}),
        (Baseline.conversion(0.2, rho=0.5), {"lift": 0.1}),
    ],
)
def test_one_unit_fewer_is_not_enough(baseline, options):
    plan = incr.sample_size(baseline, **options, power=0.9)
    fewer = incr.power(baseline, **options, n_treatment=plan.n_treatment - 1)
    assert plan.power >= 0.9 > fewer.power
    shares = options.get("allocation", {"control": 1, "treatment": 1})
    assert plan.n_control == pytest.approx(
        plan.n_treatment * shares["control"] / shares["treatment"], abs=1.0
    )


def test_uptake_dilutes_the_lift_and_only_eligible_units_count():
    whole = incr.sample_size(SPEND, lift=0.05)
    assert incr.sample_size(replace(SPEND, uptake=0.5), lift=0.1) == replace(whole, lift=0.1)
    some = incr.sample_size(replace(SPEND, eligible=0.25), lift=0.05)
    assert abs(some.n_treatment - 4 * whole.n_treatment) <= 4
    assert (some.eligible_control, some.eligible_treatment) == (whole.n_control,) * 2
    clusters = incr.sample_size(CLUSTERS, lift=0.05)
    spread = replace(CLUSTERS, eligible=0.5, clusters_eligible=0.5)  # as large where any are
    assert abs(incr.sample_size(spread, lift=0.05).n_treatment - 2 * clusters.n_treatment) <= 20


def test_units_that_repeat_each_other_count_for_less():
    # Kish: 1 + ((1 + 0.5^2) 10 - 1) 0.1 = 2.15 times the variance of 400
    assert CLUSTERS.effective_variance == pytest.approx(860.0)
    needed = incr.sample_size(CLUSTERS, lift=0.05).n_treatment
    assert needed == pytest.approx(2.15 * incr.sample_size(SPEND, lift=0.05).n_treatment, rel=2e-3)


def test_a_size_says_when_the_error_set_it():
    noisy = Baseline.mean(1.0, 10.0)
    plan = incr.sample_size(noisy, lift=4.0)
    assert plan.set_by == "error"
    assert plan.n_control == 801  # the first with an error below one half: 100 (2 / n) < 0.25
    assert incr.power(noisy, lift=4.0, n_control=800).power > 0.8
    assert incr.sample_size(noisy, lift=0.4).set_by is None
    # Only some take it up: the analysis then reports the effect of the assignment, however noisy.
    assert incr.sample_size(replace(noisy, uptake=0.99), lift=4.0).set_by is None


def test_the_arm_left_out_is_rounded_up():
    shares = {"control": 0.3, "treatment": 0.7}
    one = incr.power(SPEND, lift=0.1, n_treatment=100, allocation=shares)
    other = incr.power(SPEND, lift=0.1, n_control=100, allocation=shares)
    assert (one.n_control, other.n_treatment) == (43, 234)
    shares = {"control": 0.5, "treatment": 0.2}  # 1000 (0.2 / 0.7) / (0.5 / 0.7) is 400, not 401
    assert incr.power(SPEND, lift=0.1, n_control=1000, allocation=shares).n_treatment == 400
    clusters = incr.power(CLUSTERS, lift=0.1, n_control=41, n_treatment=44)
    assert (clusters.clusters_control, clusters.clusters_treatment) == (5, 5)


def test_a_smallest_lift_beside_a_margin_is_from_control():
    spec = incr.Spec(metrics=[incr.mean("y", better="higher", margin_lift=0.2)])
    baseline = replace(SPEND, uptake=0.5)
    plan = incr.mde(baseline, spec, n_control=5000)
    assert -0.4 < plan.lift < 0.0  # the margin is 0.4 among the half that take up
    at, nearer = (
        incr.power(baseline, spec, lift=lift, n_control=5000)
        for lift in (plan.lift, plan.lift - 1e-9)
    )
    assert at.power == plan.power >= 0.8 > nearer.power


@pytest.mark.parametrize(
    ("baseline", "side"),
    [
        (SPEND, "two-sided"),
        (SPEND, "less"),
        (CLUSTERS, "greater"),
        (RATIO, "less"),
        (Baseline.conversion(0.2, rho=0.5), "two-sided"),
    ],
)
def test_a_smallest_lift_has_the_power_and_a_smaller_one_has_not(baseline, side):
    given = {"n_control": 900, "n_treatment": 600, "alternative": side}
    plan = incr.mde(baseline, power=0.7, **given)
    nearer = incr.power(baseline, lift=plan.lift * (1 - 1e-9), **given)
    assert incr.power(baseline, lift=plan.lift, **given).power == plan.power
    assert plan.power >= 0.7 > nearer.power
    assert (plan.lift < 0) == (side == "less")


def test_a_decrease_in_tiny_arms_is_found_where_its_power_peaks_not_at_the_farthest():
    """Welch's t peaks near a lift of -0.578 here, at power 0.8038: not where the decrease is farthest."""
    baseline = Baseline.mean(1, 0.1, rho=0.6)
    given = {"n_control": 3, "n_treatment": 3, "alternative": "less", "alpha": 0.01}
    plan = incr.mde(baseline, power=0.8, **given)
    assert plan.power >= 0.8 and -0.6 < plan.lift < 0
    with pytest.raises(OutOfRange) as refused:
        incr.mde(baseline, power=0.804, **given)  # above the peak: no decrease is found this often
    assert refused.value.field == "power"


@pytest.mark.parametrize(
    ("clusters", "alpha", "lift"), [(2, 0.05, 0.4), (2, 1e-6, 8.0), (3, 0.001, 0.9)]
)
def test_few_clusters_use_the_t_distribution(clusters, alpha, lift):
    baseline = Baseline.mean(10.0, 1.0, cluster_size=5, icc=0.0)
    baseline = replace(baseline, kind="conversion", average=0.1, variance=0.09)
    df, n = clusters - 1, clusters * 5
    plan = incr.power(baseline, lift=lift, n_control=n, alpha=alpha, alternative="greater")
    treated = 0.1 * (1.0 + lift)
    error = math.sqrt((0.9 / 0.1 + (1.0 - treated) / treated) / n)
    t, away = stats.t.isf(alpha, df), math.log1p(lift) / error
    if df == 1:  # by Owen's function
        across = away / math.hypot(1.0, t)
        expected = special.ndtr(across) - 2.0 * special.owens_t(across, t)
    else:
        part = t / math.sqrt(2.0 + t * t)
        expected = special.ndtr(away) - part * math.exp(-(away**2) / (2 + t * t)) * special.ndtr(
            away * part
        )
    assert plan.power == pytest.approx(expected, rel=1e-8)
    assert (plan.clusters_control, plan.clusters_treatment) == (clusters, clusters)


# Conversions decided from their counts


@pytest.mark.parametrize(
    ("side", "scale", "margin", "lift", "n_control", "n_treatment"),
    [
        ("two-sided", "lift", None, 1.6, 10, 11),
        ("two-sided", "lift", None, -0.8, 14, 8),
        ("less", "lift", 0.3, -0.8, 9, 14),
        ("greater", "lift", None, 1.6, 9, 13),
        ("greater", "diff", 0.15, 0.4, 12, 12),
        ("less", "diff", 0.15, -0.3, 15, 20),  # the rates of the two arms differ near the edge
        pytest.param("two-sided", "lift", None, 1.4, 15, 16, marks=pytest.mark.slow),
        pytest.param("two-sided", "lift", None, -0.7, 25, 24, marks=pytest.mark.slow),
        pytest.param("two-sided", "lift", None, 1.2, 45, 9, marks=pytest.mark.slow),
        pytest.param("less", "diff", 0.10, 0.0, 30, 24, marks=pytest.mark.slow),
    ],
)
def test_a_conversions_power_is_the_chance_that_the_analysis_rejects(
    side, scale, margin, lift, n_control, n_treatment
):
    better = "higher" if side == "greater" else "lower"
    role = {} if margin is None else {f"margin_{scale}": margin, "better": better}
    spec = incr.Spec(
        metrics=[incr.conversion("y", **role)], alternative=side if margin is None else "two-sided"
    )
    null = 0.0 if margin is None else (-margin if side == "greater" else margin)
    test = cells.Test(0.05, side, null, scale)
    sizes = {"n_control": n_control, "n_treatment": n_treatment}
    plan = incr.power(Baseline.conversion(0.35), spec, lift=lift, **sizes)
    expected = 0.0
    for x_c in range(n_control + 1):
        for x_t in range(n_treatment + 1):
            chance = stats.binom.pmf(x_c, n_control, 0.35)
            chance *= stats.binom.pmf(x_t, n_treatment, 0.35 * (1 + lift))
            if chance < 1e-10:  # all such tables together add less than the tolerance
                continue
            arms = bernoulli("y", n_control, x_c), bernoulli("y", n_treatment, x_t)
            if compare(cells.Key("y", "t"), "conversion", *arms).cut(test).rejected:
                expected += chance
    assert plan.power == pytest.approx(expected, abs=1e-5)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("margin", "test", "lift"),
    [
        ({}, Test(0.05), 0.6),
        ({"margin_diff": 0.2, "better": "higher"}, Test(0.05, "greater", -0.2, "diff"), 0.0),
    ],
)
def test_a_power_joins_both_tests_where_only_some_counts_are_large(monkeypatch, margin, test, lift):
    """With counts large from 15 on, about half of these tables are; there the usual test decides."""
    for module in (compare_module, exact_power):
        monkeypatch.setattr(module, "DENSE", (12, 1.0))
    n_control, n_treatment = 32, 35
    expected, methods = 0.0, set()
    for x_c in range(n_control + 1):
        for x_t in range(n_treatment + 1):
            arms = bernoulli("y", n_control, x_c), bernoulli("y", n_treatment, x_t)
            row = compare(cells.Key("y", "t"), "conversion", *arms).cut(test)
            methods.add(row.method)
            if row.rejected:
                chance = stats.binom.pmf(x_c, n_control, 0.45)
                expected += chance * stats.binom.pmf(x_t, n_treatment, 0.45 * (1 + lift))
    spec = incr.Spec(metrics=[incr.conversion("y", **margin)])
    plan = incr.power(
        Baseline.conversion(0.45), spec, lift=lift, n_control=n_control, n_treatment=n_treatment
    )
    assert methods == {"welch", "exact"} and plan.power == pytest.approx(expected, abs=1e-4)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("better", "margin", "side", "null"),
    [
        ("lower", 0.17, "less", 0.17),  # 101 an arm: only the tables near the edge are ranked
        ("higher", 0.35, "greater", -0.35),  # all of control's rate, so the null rate is 0
    ],
)
def test_a_counted_conversion_with_a_margin_on_the_difference_is_sized_by_its_tables(
    better, margin, side, null
):
    guard = incr.conversion("y", role="guardrail", better=better, margin_diff=margin)
    spec, rate = incr.Spec(metrics=[guard]), Baseline.conversion(0.35)
    plan = incr.sample_size(rate, spec)
    sizes = {"n_control": plan.n_control, "n_treatment": plan.n_treatment}
    test = cells.Test(0.05, side, null, "diff")
    expected = by_the_verdicts(test, 0.35, 0.0, *sizes.values())
    assert plan.power == pytest.approx(expected, abs=1e-5)
    fewer = incr.power(rate, spec, n_treatment=plan.n_treatment - 1)
    assert plan.power >= 0.8 > fewer.power
    assert incr.mde(rate, spec, **sizes, power=plan.power).lift == pytest.approx(0.0, abs=1e-6)


def test_a_conversion_is_sized_for_the_test_its_counts_will_get():
    rate = Baseline.conversion(0.1)
    plan = incr.sample_size(rate, lift=0.25)
    assert plan.n_treatment == 2_506
    small = incr.sample_size(rate, lift=1.0)
    some = incr.sample_size(replace(rate, eligible=0.335), lift=1.0)
    assert some.eligible_treatment == pytest.approx(small.n_treatment, abs=3)
    fewer = incr.power(rate, lift=1.0, n_control=small.n_control - 1)
    assert small.power >= 0.8 > fewer.power


@pytest.mark.parametrize(
    ("rate", "n", "side"),
    [
        (0.06, 12_600, "two-sided"),
        (0.5, 3000, "two-sided"),
        (0.001, 2000, "greater"),
        (0.02, 180, "less"),
        (0.3, 1_000_000, "two-sided"),
    ],
)
def test_a_smallest_lift_is_found_wherever_a_power_is(rate, n, side):
    """Some counts are left out of a power here, and which ones changes with the lift."""
    given = {"n_control": n, "alternative": side}
    baseline = Baseline.conversion(rate)
    if side == "less":  # so few convert that not even none at all would be told apart
        assert incr.power(baseline, lift=-0.999999, **given).power < 0.99
        with pytest.raises(OutOfRange) as refused:
            incr.mde(baseline, power=0.99, **given)
        assert refused.value.field == "power"
        given["power"] = 0.5
    plan = incr.mde(baseline, **given)
    target, sizes = given.pop("power", 0.8), given
    assert incr.power(baseline, lift=plan.lift, **sizes).power >= target
    nearer = plan.lift - math.copysign(1e-5 * (1 + abs(plan.lift)), plan.lift)
    assert incr.power(baseline, lift=nearer, **sizes).power < target


@pytest.mark.slow
@pytest.mark.parametrize("rate", [0.001, 0.005, 0.01, 0.05, 0.06, 0.1, 0.2, 0.5])
def test_a_smallest_lift_is_found_at_every_size(rate):
    baseline = Baseline.conversion(rate)
    for n in (100, 300, 1000, 3000, 5000, 10_000, 12_600, 15_000, 40_000, 80_000, 300_000):
        lift = incr.mde(baseline, n_control=n).lift
        assert incr.power(baseline, lift=lift, n_control=n).power >= 0.8, n


def test_a_total_is_divided_among_all_arms():
    pair = incr.mde(SPEND, n_total=25_201)
    assert (pair.n_control, pair.n_treatment, pair.n_total) == (12_601, 12_600, 25_201)
    assert incr.mde(SPEND, n_control=12_601, n_treatment=12_600) == pair
    design = incr.Randomized(allocation={"c": 0.5, "s": 0.2, "t": 0.3})
    spec = incr.Spec(control="c", design=design, metrics=[incr.mean("y", role="primary")])
    plan = incr.power(SPEND, spec, lift=0.1, n_total=10_001)
    assert (plan.n_control, plan.n_treatment, plan.other_arms) == (5001, 2000, {"t": 3000})
    assert plan.n_total == 10_001
    shares = {"control": 0.9, "treatment": 0.1}
    assert incr.power(SPEND, lift=0.1, n_total=1000, allocation=shares).n_treatment == 100


def test_a_conversions_smallest_lift_has_the_power():
    rate = Baseline.conversion(0.3)
    plan = incr.mde(rate, n_control=150)
    assert incr.power(rate, lift=plan.lift, n_control=150).power >= 0.8
    nearer = incr.power(rate, lift=plan.lift - 1e-6, n_control=150)
    assert nearer.power < 0.8


def test_a_very_rare_conversion_is_sized_by_its_counts():
    """Beyond a thousand million units the exact test has no answer: all counts must be large."""
    plan = incr.sample_size(Baseline.conversion(1e-7), lift=0.2)
    assert plan.set_by == "counts" and plan.n_control > 10**9
    assert incr.sample_size(Baseline.conversion(0.02), lift=1.0).set_by is None


@pytest.mark.parametrize(
    ("rate", "lift", "most"),
    [(1e-6, 0.1, {"most_units": 10**9}), (0.5, 3e-4, {"most_tables": 10**7})],
)
def test_exact_arms_that_are_too_large_are_refused_for_what_they_are(rate, lift, most):
    """The sizes exist, and a mean finds them: it is the exact test that does not go so far."""
    spec = incr.Spec(metrics=[incr.conversion("y", method="exact")])
    with pytest.raises(incr.OutOfRange) as refused:
        incr.sample_size(Baseline.conversion(rate), spec, lift=lift)
    error = refused.value
    assert (error.code, error.field, error.details) == ("out_of_range", "units", most)
    assert "incr.mean" in error.route


@pytest.mark.parametrize("method", [None, "exact"])
@pytest.mark.parametrize("shares", [(0.5, 0.5), (0.2, 0.8)])
def test_a_size_right_below_the_largest_arms_is_found_or_refused_at_once(
    shares, method, monkeypatch
):
    """The sizes past the last with an answer do not lack the power: nothing is known of them."""
    spec = incr.Spec(metrics=[incr.conversion("y", method=method)])
    call = {"allocation": dict(zip(("control", "treatment"), shares, strict=True)), "lift": 1.0}
    rate, tried = Baseline.conversion(0.1), []
    free = incr.sample_size(rate, spec, **call)
    larger = max(free.n_control, free.n_treatment)
    plan_of = exact_power._CountedPlan

    def counted(arms):
        tried.append(arms.n_treatment)
        assert len(tried) < 120, "the search steps on, one size at a time"
        return plan_of(arms)

    monkeypatch.setattr(exact_power, "_CountedPlan", counted)
    # Begun at the answer itself, as the formula's guess can be, the search has only to look on.
    monkeypatch.setattr(exact_power, "_start", lambda *_: free.n_treatment)
    for most in (larger - 3, larger, larger + 5):
        monkeypatch.setattr(exact_power.exact, "MOST_UNITS", most)
        tried.clear()
        try:
            plan = incr.sample_size(rate, spec, **call)
        except incr.OutOfRange as error:
            assert method == "exact" and error.field == "units"
            continue
        assert plan.power >= 0.8
        if most >= larger:
            assert (plan.n_treatment, plan.set_by) == (free.n_treatment, None)


def test_a_count_that_can_be_small_is_not_planned_by_formula():
    """One in 30,000 such experiments has a count too small for the usual test, and in every other the
    sum over the counts is a little below the formula's.
    """
    n, rate, lift = 46_500, 0.05, 0.05
    plan = incr.power(Baseline.conversion(rate), lift=lift, n_control=n)
    assert plan.power == pytest.approx(
        0.4085347, abs=1e-6
    )  # the sum over the verdicts of `compare`
    spread = math.sqrt(((1 - rate) / rate + (1 - 1.05 * rate) / (1.05 * rate)) / n)
    away, beyond = math.log1p(lift) / spread, stats.norm.isf(0.025)
    formula = stats.norm.cdf(away - beyond) + stats.norm.cdf(-away - beyond)
    assert 3e-5 < formula - plan.power < 1e-3


@pytest.mark.parametrize(
    ("rate", "n", "m", "lift", "options"),
    [
        (0.01, 60, 600, 5.0, {"alpha": 0.01}),
        (0.05, 30, 30, 5.0, {}),
        *(
            pytest.param(rate, n, m, lift, {"alternative": side}, marks=pytest.mark.slow)
            for rate, n, m, lift in (
                (0.03, 60, 60, 3.0),
                (0.01, 100, 100, 7.0),
                (0.01, 60, 600, 5.0),
            )
            for side in ("two-sided", "greater", "less")
        ),
    ],
)
def test_the_power_is_the_chance_of_a_finding(rate, n, m, lift, options):
    """Also where control may convert no one: it is then tested on the difference, which ranks the
    counts a little differently.
    """
    lift = -0.6 if options.get("alternative") == "less" else lift
    shares = {"control": n / (n + m), "treatment": m / (n + m)}
    plan = incr.power(
        Baseline.conversion(rate), lift=lift, n_control=n, allocation=shares, **options
    )
    assert plan.n_treatment == m
    test = Test(options.get("alpha", 0.05), options.get("alternative", "two-sided"))
    assert plan.power == pytest.approx(by_the_verdicts(test, rate, lift, n, m), abs=1e-5)


# With a spec


def test_a_metric_is_sized_for_its_role():
    spec = incr.Spec(
        control="c",
        design=incr.Randomized(allocation={"c": 0.5, "s": 0.2, "t": 0.3}),
        metrics=[
            incr.mean("a", role="primary", better="higher"),
            incr.mean("b", role="guardrail", better="higher", margin_lift=0.05),
            incr.mean("d", role="secondary"),
            incr.mean("e", role="secondary"),
            incr.mean("f"),
        ],
    )
    pair = {"control": 0.5, "treatment": 0.2}  # the smaller treatment arm
    for name, alpha in (("a", 0.025), ("d", 0.025), ("f", 0.05)):
        plan = incr.sample_size(SPEND, spec, metric=name, lift=0.04)
        alone = incr.sample_size(SPEND, lift=0.04, alpha=alpha, allocation=pair)
        rest = {"t": math.ceil(1.5 * alone.n_treatment)}
        assert plan == replace(alone, arm="s", other_arms=rest)
        assert plan.n_total == plan.n_control + plan.n_treatment + rest["t"]
        assert f"arm='s', other_arms={rest}" in repr(plan)
    guard = incr.sample_size(SPEND, spec, metric="b", lift=0.0)
    assert (guard.alpha, guard.alternative, guard.margin_lift) == (0.05, "greater", 0.05)
    assert "margin_lift=0.05" in repr(guard)
    # From -5% to 0 is as far as a lift of 1 / 0.95 - 1 from no margin, but for control's variance.
    z = special.ndtri(0.95) + special.ndtri(0.8)
    expected = (z / math.log(1 / 0.95)) ** 2 * (1 + 0.2 / 0.5)
    # A small treatment arm that falls short is noisier still, which costs another one per cent.
    assert expected < guard.n_treatment < 1.02 * expected
    assert incr.mde(SPEND, spec, metric="b", n_control=2000).lift > -0.05


def test_a_unit_answers_for_its_own_baseline(monkeypatch):
    unit = ModuleType("unit_of_a_test")

    def solve(request):
        asked = request.diff, request.cycles, request.test.level
        return request.question, *asked, *request.baseline.answer

    def baseline(data, metric, spec):
        answer = data, metric.name, spec.design.kind
        return SimpleNamespace(kind="staggered", answer=answer, treatments=("s", "t"))

    unit.solve, unit.baseline = solve, baseline
    monkeypatch.setitem(sys.modules, "unit_of_a_test", unit)
    monkeypatch.setitem(_units.UNITS, "staggered", "unit_of_a_test")
    design = SimpleNamespace(kind="staggered")
    found = Baseline.from_data("table", incr.mean("y"), design=design)
    diffs, own = {"s": 1.0, "t": 2.0}, ("table", "y", "staggered")
    assert incr.sample_size(found, diff=diffs, cycles=[4, 8]) == ("size", diffs, [4, 8], 0.05, *own)
    spec = incr.Spec(metrics=[incr.mean("y", role="primary")])
    assert incr.power(found, spec, diff=2.0) == ("power", 2.0, None, 0.025, *own)
    with pytest.raises(Unsupported) as refused:
        incr.mde(found, n_control=10)
    assert refused.value.field == "n_control" and "units=" in refused.value.route


# From data


REVENUE = incr.mean("y", role="primary", better="higher")


@pytest.mark.parametrize(
    ("read", "used"),
    [
        (incr.mean("y", cap=9), REVENUE),
        (incr.mean("y"), incr.mean("y", cap=9)),
        (incr.mean("y", floor=6), REVENUE),
        (incr.mean("x", name="y"), REVENUE),
        (incr.ratio("y", "w", name="y"), REVENUE),
        (incr.ratio("y", "w"), incr.ratio("y", "x")),
        (incr.conversion("won"), incr.mean("won")),
        (incr.mean("y", missing="zero"), incr.mean("y", missing="skip")),
        (incr.mean("y", covariate="x"), incr.mean("y", covariate="w")),
        (incr.mean("y", covariate="x"), REVENUE),
        (incr.quantile("y", 0.5), REVENUE),
        (incr.quantile("y", 0.5), incr.quantile("y", 0.9)),
    ],
)
def test_a_baseline_sizes_only_the_metric_it_was_read_from(read, used, pilot):
    baseline = Baseline.from_data(pilot, read)
    spec = incr.Spec(metrics=[used])
    for ask in (incr.sample_size, incr.power):
        sizes = {} if ask is incr.sample_size else {"n_control": 500}
        with pytest.raises(InvalidArgument) as refused:
            ask(baseline, spec, lift=0.04, **sizes)
        assert (refused.value.code, refused.value.field) == ("conflicting_option", "baseline")
        columns = [repr(column) for column in (*read.measured, *used.measured)]
        assert all(column in str(refused.value) for column in columns)
    assert "from_data(" in refused.value.route
    right = Baseline.from_data(pilot, used)  # what the route says
    assert incr.power(right, spec, lift=0.04, n_control=500).power > 0.0


@pytest.mark.parametrize(
    ("design", "given"),
    [
        (incr.Randomized(cluster="store"), {}),
        (incr.Encouragement(uptake="took"), {"arm": "arm", "control": "control"}),
        (None, {}),
    ],
)
def test_the_call_that_reads_the_right_metric_keeps_the_design(design, given, pilot):
    """Without it the plan is refused again, for the clusters, or sized as if all took it up."""
    table = pilot.filter(pl.col("arm") != "b").with_columns(
        took=(pl.col("arm") == "a") & pl.col("won")
    )
    baseline = Baseline.from_data(table, incr.mean("w"), design=design, **given)
    spec = incr.Spec(metrics=[incr.mean("y")], design=design)
    with pytest.raises(InvalidArgument) as refused:
        incr.power(baseline, spec, lift=0.1, n_control=500)
    assert ("design=" in refused.value.route) == (design is not None)


@pytest.mark.parametrize(
    ("read", "used"),
    [
        (incr.mean("y"), incr.mean("y", name="spend", role="secondary", better="lower")),
        (incr.mean("y"), incr.mean("y", role="guardrail", better="higher", margin_lift=0.1)),
        (incr.mean("y"), incr.mean("y", missing="skip")),  # the pilot had no gaps to fill
        (incr.mean("y"), incr.mean("y", covariate="x")),  # a larger size than is needed
        (incr.conversion("won"), incr.conversion("won", method="exact")),
    ],
)
def test_a_role_a_name_or_a_rule_without_effect_is_no_other_metric(read, used, pilot):
    stored = connect().create_table("pilot", pilot.to_arrow())
    spec, lift = incr.Spec(metrics=[used]), 0.04 if used.better != "lower" else -0.04
    plans = [
        incr.power(Baseline.from_data(data, read), spec, lift=lift, n_control=500)
        for data in (pilot, stored)
    ]
    assert plans[0].power == pytest.approx(plans[1].power, rel=1e-9)
    typed = Baseline.conversion(0.3) if read.kind == "conversion" else SPEND
    assert incr.power(typed, spec, lift=lift, n_control=500).power > 0.0


@pytest.fixture(scope="module")
def pilot():
    rng = np.random.default_rng(5)
    n = 400
    before = rng.normal(5.0, 2.0, n)
    store = np.sort(rng.integers(0, 40, n))
    return pl.DataFrame(
        {
            "arm": np.where(store % 2, "control", np.where(store % 4, "a", "b")),
            "y": before + rng.normal(4.0, 2.0, n) + rng.normal(0.0, 1.0, 40)[store],
            "w": rng.integers(1, 5, n),
            "x": before,
            "won": rng.random(n) < 0.3,
            "store": store,
        }
    )


def raised(variance, df):
    return variance * df / stats.chi2.isf(0.8, df)


def test_a_baseline_from_past_units(pilot):
    y, x, w = (pilot[name].to_numpy() for name in "yxw")
    found = Baseline.from_data(pilot, incr.mean("y", covariate="x"))
    assert found.average == pytest.approx(y.mean())
    assert found.variance == pytest.approx(raised(y.var(ddof=1), 399))
    assert found.rho**2 == pytest.approx(1 - (1 - np.corrcoef(y, x)[0, 1] ** 2) * 399 / 398)
    ratio = Baseline.from_data(pilot, incr.ratio("y", "w"))
    residual = (y - y.mean() / w.mean() * w) / w.mean()
    assert ratio.average == pytest.approx(y.mean() / w.mean())
    assert ratio.variance == pytest.approx(raised(residual.var(ddof=1), 399))
    assert Baseline.from_data(pilot, incr.conversion("won")).kind == "conversion"


def test_a_baseline_from_an_experiment_is_its_control_arm(pilot):
    metric = incr.mean("y", covariate="x")
    arms = {"arm": "arm", "control": "control"}
    found = Baseline.from_data(pilot, metric, **arms)
    held = {arm: pilot.filter(pl.col("arm") == arm) for arm in ("control", "a", "b")}
    top = sum(np.cov(one["y"], one["x"])[0, 1] / len(one) for one in held.values())
    slope = top / sum(one["x"].var() / len(one) for one in held.values())  # of every arm
    y, x = held["control"]["y"].to_numpy(), held["control"]["x"].to_numpy()
    left = (y - slope * x).var(ddof=1) / y.var(ddof=1)
    assert found.average == pytest.approx(y.mean())
    n = len(y)
    assert found.rho == pytest.approx(math.sqrt(1 - left * (n - 1) / (n - 2)))
    summary = incr.summarize(pilot, metrics=[metric], **arms)
    tables = [pilot.sample(fraction=1.0, shuffle=True, seed=3), pilot.to_pandas(), pilot.to_arrow()]
    for data in tables:
        assert Baseline.from_data(data, metric, **arms) == found
    from_sums = Baseline.from_data(summary, metric, **arms)  # which do not say how skewed units are
    assert from_sums.skewness is None
    assert replace(from_sums, pilot=None) == replace(found, pilot=None, skewness=None)
    every = [metric, incr.mean("x", name="another")]  # whose sums the summary holds beside its own
    both = incr.summarize(pilot, metrics=every, **arms)
    assert Baseline.from_data(both, metric, **arms) == from_sums


def test_a_baseline_from_your_own_totals_needs_the_spread_of_control():
    table = {"metric": ["y"] * 2, "arm": ["c", "t"], "n": [50] * 2, "mean": [4.0, 5.0]}
    table = pl.DataFrame(table | {"sd": [2.0, None]})
    held = incr.Summary.from_stats(table, metrics=[incr.mean("y")])
    assert Baseline.from_data(held, incr.mean("y"), control="c").average == 4.0
    with pytest.raises(IncrementError) as caught:
        Baseline.from_data(held, incr.mean("y"), control="t")
    assert (caught.value.code, caught.value.field) == ("out_of_range", "data")


@pytest.mark.parametrize(
    ("metric", "options"),
    [
        (incr.mean("y"), {}),
        (incr.mean("y", covariate="x"), {"arm": "arm", "control": "control"}),
        (incr.ratio("y", "w"), {"arm": "arm", "control": "a"}),
        (incr.conversion("won"), {}),
        (incr.quantile("y", 0.5), {"arm": "arm", "control": "b"}),
        (incr.quantile("y", 0.5), {}),
        (incr.mean("y"), {"design": incr.Randomized(cluster="store")}),
        (
            incr.mean("y"),
            {"arm": "two", "control": "no", "design": incr.Encouragement(uptake="took")},
        ),
    ],
)
def test_a_table_in_a_warehouse_gives_the_baseline_of_its_rows(metric, options, pilot):
    row = pl.int_range(pl.len())
    pilot = pilot.with_columns(
        two=pl.when(row % 2 == 0).then(pl.lit("yes")).otherwise(pl.lit("no")), took=row % 4 != 1
    )
    stored = connect().create_table("pilot", pilot.to_arrow())
    found = Baseline.from_data(stored, metric, **options)
    expected = Baseline.from_data(pilot, metric, **options)
    lift = {"n_control": 5000}
    assert incr.mde(found, **lift).lift == pytest.approx(incr.mde(expected, **lift).lift, rel=1e-9)
    assert found.eligible == expected.eligible == 1.0


def test_a_log_with_a_trigger_gives_the_baseline_of_the_units_it_picks(pilot):
    """Sizes count assigned units; what is measured is those whose trigger fired."""
    units = pilot.with_columns(
        id=pl.int_range(pl.len()),
        shop=pl.format("{}{}", "arm", "store"),
        seen=pl.int_range(pl.len()) % 5 < 2,
        at=datetime(2025, 3, 1),
    )
    some = units.filter("seen")
    con = connect()
    log = con.create_table("log", units.select("id", "arm", "shop", "at").to_arrow())
    other = pl.DataFrame({"id": [-1], "y": [0.0], "ts": [datetime(2025, 3, 9)]})  # the last day
    shown = pl.concat([some.select("id", ts=datetime(2025, 3, 2)), other.drop("y")])
    paid = pl.concat([some.select("id", "y", ts=datetime(2025, 3, 3)), other])
    shown = con.create_table("shown", shown.to_arrow())
    paid = con.create_table("paid", paid.to_arrow())
    data = incr.Exposures(
        log,
        unit="id",
        arm="arm",
        exposed="at",
        start="2025-03-01",
        observed_through="2025-03-09",
        measures={"y": incr.measure.total(incr.measure.Events(paid, time="ts"), "y")},
        trigger=incr.measure.occurred(incr.measure.Events(shown, time="ts")),
    )
    mean, median, by_shop = incr.mean("y"), incr.quantile("y", 0.5), incr.Randomized(cluster="shop")
    control, picked = (one.filter(arm="control") for one in (units, some))
    share = len(picked) / len(control)
    for metric, design in ((mean, None), (median, None), (mean, by_shop)):
        found = Baseline.from_data(data, metric, control="control", design=design)
        alone = Baseline.from_data(some, metric, arm="arm", control="control", design=design)
        assert found.eligible == pytest.approx(share)
        assigned, analysed = (incr.sample_size(one, lift=0.5).n_control for one in (found, alone))
        assert assigned * share == pytest.approx(analysed, abs=2)
    shops, picked_in = control["shop"].n_unique(), picked["shop"].n_unique()
    assert (found.cluster_size, found.clusters_eligible) == pytest.approx(
        (len(control) / shops, picked_in / shops)
    )
    given = {"control": "control"}
    summary = incr.summarize(data, metrics=[mean], **given)
    from_sums, from_log = (Baseline.from_data(one, mean, **given) for one in (summary, data))
    assert from_sums.eligible == pytest.approx(share)
    assert from_sums.variance == pytest.approx(from_log.variance)

    def noted(base, **given):
        notes = incr.sample_size(base, lift=0.5, **given).notes
        return "trigger_delay_not_counted" in [note.code for note in notes]

    traffic = incr.Traffic.weekly(7_000)
    for base in (from_log, from_sums, Baseline.from_data(data, median, control="control")):
        assert noted(base, traffic=traffic)
    assert not noted(from_log)  # a plan without days has none to miss
    for base in (Baseline.from_data(some, mean, arm="arm", control="control"), SPEND):
        assert not noted(base, traffic=traffic)


def test_a_log_tells_units_still_waiting_from_those_without_a_value(tmp_path):
    """Four units of ten buy, and half of the units have not had five days to do so."""
    n, start = 1000, datetime(2025, 3, 1)
    unit = np.arange(n)
    at = [start if early else datetime(2025, 3, 8) for early in unit // 10 % 2 == 0]
    users = pl.DataFrame({"id": unit, "arm": np.where(unit % 4 < 2, "c", "t"), "at": at})
    buyers = unit % 10 < 4
    bought = [one + timedelta(hours=30) for one in users.filter(buyers)["at"]]
    sales = pl.DataFrame({"id": unit[buyers], "paid": 5.0 + unit[buyers] % 7, "ts": bought})
    took = users.filter((unit % 5 == 0) | ((unit % 4 >= 2) & (unit % 5 < 4)))
    con = connect()
    events = incr.measure.Events(con.create_table("sales", sales.to_arrow()), time="ts")
    opened = con.create_table("opened", took.select("id", ts=pl.col("at").dt.offset_by("1h")))
    data = incr.Exposures(
        con.create_table("users", users.to_arrow()),
        unit="id",
        arm="arm",
        exposed="at",
        start="2025-03-01",
        observed_through="2025-03-09",
        measures={
            "order": incr.measure.average(events, "paid", days=5),
            "spend": incr.measure.total(events, "paid", days=5),
            "opened": incr.measure.occurred(incr.measure.Events(opened, time="ts")),
        },
    )
    order = incr.mean("order")
    found = Baseline.from_data(data, order, control="c")
    # Control's units in time are 300 of 500, those that end in 0, 1, 4, 5, 8 or 9: a third buy.
    assert (found.eligible, found.pilot.units) == (pytest.approx(1 / 3), 100)
    assert Baseline.from_data(data, incr.mean("spend"), control="c").eligible == 1.0
    incr.summarize(data, metrics=[order], control="c").save(tmp_path / "s.json")
    saved = Baseline.from_data(incr.load(tmp_path / "s.json"), order, control="c")
    assert replace(saved, pilot=None).eligible == found.eligible
    for days in (2, 6):  # shorter than the days of the outcome, and longer
        design = incr.Encouragement(uptake="opened", uptake_days=days)
        encouraged = Baseline.from_data(data, incr.mean("spend"), control="c", design=design)
        assert encouraged.uptake == pytest.approx(1.0 - 1 / 3)  # of control 0 and 5, and all
        assert encouraged.eligible == 1.0


DAY = datetime(2025, 3, 3)
# 12 users enter on 3 March and spend their number then, and 10 more 3 days later: outside a window
# of 3 days. 2 enter on 8 March, whose window ends after the table's last day, 9 March.
DAILY = pl.DataFrame(
    [(u, 0, 0, float(u)) for u in range(1, 13)]
    + [(u, 3, 0, 10.0) for u in range(1, 7)]
    + [(u, 5, 5, 100.0) for u in (13, 14)]
    + [(13, 6, 5, 0.0)],
    schema=["user_id", "after", "entry", "spent"],
    orient="row",
).select(
    "user_id",
    "spent",
    day=pl.lit(DAY.date()) + pl.duration(days="after"),
    entered=pl.lit(DAY.date()) + pl.duration(days="entry"),
)
DAYS = {"unit": "user_id", "date": "day", "exposed": "entered"}


def test_a_table_of_days_gives_the_baseline_of_the_users_whose_window_is_over():
    """Users 1 to 12, whose values are 1 to 12: mean 6.5, variance 13, raised for 11 degrees of
    freedom at 80% (method note, §1.2). The two whose window is not over would have a value."""
    found = Baseline.from_data(DAILY, incr.mean("spent", days=3), **DAYS)
    assert (found.average, found.pilot.units, found.eligible) == (6.5, 12, 1.0)
    assert found.pilot.variance == pytest.approx(13.0, rel=1e-12)
    assert found.variance == pytest.approx(13.0 * 11 / stats.chi2.ppf(0.2, 11), rel=1e-12)


def test_a_summary_of_a_table_of_days_keeps_who_is_still_waiting(tmp_path):
    """The same baseline as the table's, from the summary and from its file."""
    metric = incr.mean("spent", days=3)
    others = DAILY.with_columns(pl.col("user_id") + 100)  # a baseline needs an arm beside control's
    users = pl.concat([DAILY.with_columns(arm=pl.lit("c")), others.with_columns(arm=pl.lit("t"))])
    incr.summarize(users, metrics=[metric], arm="arm", control="c", **DAYS).save(tmp_path / "s")
    found = Baseline.from_data(incr.load(tmp_path / "s"), metric)
    assert (found.average, found.pilot.units, found.eligible) == (6.5, 12, 1.0)


# Day 0 is 3 March. Each user of the pattern is a copy of 3, so that 12 units of each arm have a value.
# Control: 2 of 4 users whose window is over took up within 3 days; the taker after its window and
# the entrant on 8 March, whose window is not over, do not count. Treatment: 3 of 4 did.
UPTAKE_PATTERN = [
    ("c", 0, [(0, 1, 10.0)]),  # takes up on the day of entry
    ("c", 0, [(0, 0, 4.0), (2, 1, 6.0)]),  # takes up on day 2
    ("c", 0, [(0, 0, 2.0), (4, 1, 3.0)]),  # takes up on day 4, after the window
    ("c", 0, [(0, 0, 5.0)]),  # never takes up
    ("c", 5, [(5, 0, 1.0), (6, 0, 0.0)]),  # enters on 8 March, its window ends after 9 March
    ("t", 0, [(0, 0, 3.0), (1, 1, 2.0)]),  # takes up on day 1
    ("t", 0, [(0, 1, 9.0)]),  # takes up on the day of entry
    ("t", 0, [(0, 0, 1.0), (3, 1, 7.0)]),  # takes up on day 3, after the window
    ("t", 0, [(0, 0, 2.0), (2, 1, 2.0)]),  # takes up on day 2
    ("t", 5, [(5, 1, 4.0)]),  # enters on 8 March and has taken up, but its window is not over
]
UPTAKE_ROWS = [
    (100 * copy + number, arm, entry, day, took, spent)
    for copy in range(3)
    for number, (arm, entry, shown) in enumerate(UPTAKE_PATTERN)
    for day, took, spent in shown
]
UPTAKE_DAILY = pl.DataFrame(
    UPTAKE_ROWS, schema=["user_id", "arm", "entry", "after", "took", "spent"], orient="row"
).select(
    "user_id",
    "arm",
    "took",
    "spent",
    day=pl.lit(DAY.date()) + pl.duration(days="after"),
    entered=pl.lit(DAY.date()) + pl.duration(days="entry"),
)
# Treatment enters on 3 March; control's 2 users enter on 10 March, after the table's last day, 9
# March, so no control unit has entered by then.
NO_CONTROL_YET = pl.DataFrame(
    [(u, "t", 0, 0, float(u)) for u in range(1, 13)] + [(u, "c", 7, 6, 1.0) for u in (13, 14)],
    schema=["user_id", "arm", "entry", "after", "spent"],
    orient="row",
).select(
    "user_id",
    "arm",
    "spent",
    day=pl.lit(DAY.date()) + pl.duration(days="after"),
    entered=pl.lit(DAY.date()) + pl.duration(days="entry"),
)


def test_uptake_from_a_table_of_days_counts_takers_within_their_days():
    """Control 2 of 4 and treatment 3 of 4 took up in their window: 3/4 - 2/4 = 0.25."""
    design = incr.Encouragement(uptake="took", uptake_days=3)
    found = Baseline.from_data(
        UPTAKE_DAILY, incr.mean("spent", days=3), arm="arm", control="c", design=design, **DAYS
    )
    assert found.uptake == pytest.approx(3 / 4 - 2 / 4, rel=1e-12)


def test_uptake_with_no_unit_whose_window_is_over_is_refused_not_divided():
    """Every row is on 3 March, so a 7-day uptake window is over for no unit: the share is refused."""
    first_day = UPTAKE_DAILY.filter(pl.col("day") == DAY.date())
    design = incr.Encouragement(uptake="took", uptake_days=7)
    with pytest.raises(OutOfRange) as refused:
        Baseline.from_data(
            first_day, incr.mean("spent", days=1), arm="arm", control="c", design=design, **DAYS
        )
    assert refused.value.field == "uptake"


@pytest.mark.integration
def test_a_table_of_days_and_the_same_users_in_a_warehouse_give_one_baseline():
    con = connect()
    users = DAILY.group_by("user_id").agg(pl.col("entered").first(), arm=pl.lit("all"))
    paid = DAILY.select(
        "user_id", "spent", ts=pl.col("day").cast(pl.Datetime) + timedelta(hours=12)
    )
    data = incr.Exposures(
        con.create_table("users", users.to_arrow()),
        unit="user_id",
        arm="arm",
        exposed="entered",
        start="2025-03-03",
        observed_through="2025-03-09",
        measures={
            "spent": incr.measure.total(
                incr.measure.Events(con.create_table("paid", paid.to_arrow()), time="ts"),
                "spent",
                days=3,
            )
        },
    )
    stored = Baseline.from_data(data, incr.mean("spent"), control="all")
    found = Baseline.from_data(DAILY, incr.mean("spent", days=3), **DAYS)
    there = (stored.average, stored.eligible, stored.pilot.units)
    assert (found.average, found.eligible, found.pilot.units) == there
    assert found.variance == pytest.approx(stored.variance, rel=1e-12)
    with pytest.raises(Unsupported) as refused:
        Baseline.from_data(
            con.create_table("daily", DAILY.to_arrow()), incr.mean("spent", days=3), **DAYS
        )
    assert refused.value.field == "date" and ".to_polars()" in refused.value.route


def spent_log(new=(30, 20, 15, 12, 10, 10, 10, 9, 9, 9, 8, 8, 8, 8) * 3, seed=4):
    """A row on each unit's day of entry and on three later days, for 42 days."""
    rng = np.random.default_rng(seed)
    entered = np.repeat(np.arange(len(new)), new)
    unit = np.arange(len(entered))
    users = np.concatenate([unit, np.repeat(unit, 3)])
    after = np.concatenate(
        [np.zeros(len(unit), dtype=np.int64), rng.integers(1, 20, 3 * len(unit))]
    )
    kept = pl.DataFrame({"user_id": users, "after": after}).is_unique().to_numpy()  # a day once
    users, after = users[kept], after[kept]
    rows = len(users)
    table = pl.DataFrame(
        {
            "user_id": users,
            "after": after,
            "before": rng.gamma(2.0, 3.0, len(unit))[users],  # one value a unit: a covariate
            "x": rng.gamma(2.0, 1.0, rows),
            "spent": rng.gamma(2.0, 5.0, rows),
            "active": rng.random(rows) < 0.3,
            "entered": entered[users],
        }
    ).with_columns(exposed_on=pl.lit(START) + pl.duration(days="entered"))
    table = table.with_columns(day=pl.col("exposed_on") + pl.duration(days="after"))
    return table.filter(pl.col("day") < START + timedelta(days=len(new))).drop("entered", "after")


DAILY_PLAN = {"unit": "user_id", "date": "day", "exposed": "exposed_on"}


@pytest.mark.parametrize(
    ("metric", "wait"),
    [
        (incr.mean("spent", days=7), 6),
        (incr.mean("spent", days=7, covariate="before"), 6),
        (incr.mean("spent"), 0),  # summed through each week's own last day
        (incr.retention("active", 7), 7),  # week 1 holds no day of entry
        (incr.ratio("spent", "x", days=7), 6),
        (incr.retention("active", (7, 14)), 13),  # a band that ends
    ],
)
def test_a_week_plans_as_the_table_cut_at_its_last_day(metric, wait):
    table = spent_log()
    whole = Baseline.from_data(table, metric, **DAILY_PLAN)
    for week in range(math.ceil((wait + 1) / 7), 7):
        cut = table.filter(pl.col("day") < START + timedelta(days=7 * week))
        today = Baseline.from_data(cut, metric, **DAILY_PLAN)
        # A lift small enough that no power is 1, where two baselines could not be told apart.
        found = incr.power(whole, lift=0.01, traffic=WEEK, weeks=week)
        same = incr.power(today, lift=0.01, n_total=found.n_total)
        assert (found.power, found.pilot_units) == (
            pytest.approx(same.power, rel=1e-9),
            same.pilot_units,
        )
        assert {"baseline_span", "window_not_counted"}.isdisjoint(n.code for n in found.notes)


def test_a_week_of_an_earlier_experiment_fits_the_covariates_slope_over_every_arm():
    """As the table cut at the week's end does; control's slope is far from treatment's here."""
    treated = pl.col("user_id") % 2 == 1
    table = spent_log().with_columns(
        variant=pl.when(treated).then(pl.lit("treatment")).otherwise(pl.lit("control")),
        spent=pl.when(treated).then("spent").otherwise(pl.col("spent") + 3 * pl.col("before")),
    )
    metric = incr.mean("spent", days=7, covariate="before")
    read_as = DAILY_PLAN | {"arm": "variant", "control": "control"}
    whole = Baseline.from_data(table, metric, **read_as)
    cut = table.filter(pl.col("day") < START + timedelta(days=21))
    today = Baseline.from_data(cut, metric, **read_as)
    found = incr.power(whole, lift=0.01, traffic=WEEK, weeks=3)
    same = incr.power(today, lift=0.01, n_total=found.n_total)
    assert (found.power, found.pilot_units) == (
        pytest.approx(same.power, rel=1e-9),
        same.pilot_units,
    )


def bought_log(first=20, buyers=(10,) + (5,) * 7 + (3,) * 7 + (2,) * 13, to_day=28):
    """20 users enter on each of 28 days, `first` on day 1; a row on each one's day of entry.
    With `to_day` past 28, user 0 has a row of nothing on that day, so the rows run on."""
    rows = []
    for day, bought in enumerate(buyers):
        users = first if day == 0 else 20
        rows += [(len(rows) + i, day, 0, float(i < bought)) for i in range(users)]
    if to_day > len(buyers):
        rows.append((0, to_day - 1, 0, 0.0))
    frame = pl.DataFrame(rows, schema=["user_id", "day", "entry", "bought"], orient="row")
    first_day = frame.group_by("user_id").agg(pl.col("day").min().alias("entry"))
    frame = frame.drop("entry").join(first_day, on="user_id")
    return frame.with_columns(
        exposed_on=pl.lit(START) + pl.duration(days="entry"),
        day=pl.lit(START) + pl.duration(days="day"),
    ).drop("entry")


BOUGHT = incr.conversion("bought", days=7)
QUICK = incr.Traffic.weekly(17_500)


def spans(plan):
    return [(n.details["week"], n.details["used"]) for n in plan.notes if n.code == "baseline_span"]


def test_a_week_that_cannot_be_read_gives_the_nearest():
    """Week 1 holds the 5 users of day 1, fewer than 10: week 2 holds 5 + 7 × 20 = 145."""
    baseline = Baseline.from_data(bought_log(first=5), BOUGHT, **DAILY_PLAN)
    asked = incr.mde(baseline, traffic=QUICK, weeks=1)
    by_size = incr.power(baseline, lift=0.06, traffic=QUICK, n_total=2_000)  # in on day 1
    for plan in (asked, by_size):
        assert (plan.pilot_units, spans(plan)) == (145, [(1, 2)])
    beyond = incr.power(baseline, lift=0.06, traffic=QUICK, weeks=8)  # the table holds 4 weeks
    assert (beyond.pilot_units, spans(beyond)) == (5 + 21 * 20, [(8, 4)])


def test_a_difference_is_a_lift_of_the_average_of_the_week_planned_on():
    """Week 2 holds the 160 users of days 1 to 8, of whom 10 + 7 × 5 = 45 bought."""
    baseline = Baseline.from_data(bought_log(), BOUGHT, **DAILY_PLAN)
    plan = incr.power(baseline, diff=0.05, traffic=QUICK, weeks=2)
    assert (plan.pilot_units, plan.lift) == (160, pytest.approx(0.05 / (45 / 160)))


def test_rows_that_run_on_after_entry_stopped_make_no_more_weeks():
    """28 days of entry, rows to day 56: 8 weeks observed, users of 28 days. Week 4 holds 22 days
    of entry; week 5 would need 29."""
    baseline = Baseline.from_data(bought_log(to_day=56), BOUGHT, **DAILY_PLAN)
    plan = incr.power(baseline, lift=0.06, traffic=QUICK, weeks=8)
    assert (plan.pilot_units, spans(plan)) == (22 * 20, [(8, 4)])


def test_a_covariate_filled_with_its_mean_plans_on_the_whole_table():
    """The fill is the mean over every unit, those of later weeks too, so no week is read."""
    table = spent_log().with_columns(
        before=pl.when(pl.col("user_id") % 5 == 0).then(None).otherwise("before")
    )
    metric = incr.mean("spent", days=7, covariate="before", covariate_missing="mean")
    whole = Baseline.from_data(table, metric, **DAILY_PLAN)
    found = incr.power(whole, lift=0.1, traffic=WEEK, weeks=2)
    alone = incr.power(whole, lift=0.1, n_total=found.n_total)
    assert (found.power, found.pilot_units) == (
        pytest.approx(alone.power, rel=1e-12),
        alone.pilot_units,
    )


@pytest.mark.parametrize(
    ("column", "metric"),
    [
        ("spent", incr.mean("spent", days=7, missing="zero")),
        ("active", incr.retention("active", 7, missing="zero")),
    ],
)
def test_a_week_past_the_last_day_a_column_is_recorded_is_not_read(column, metric):
    """The column is 3 days late: 39 of the 42 days record it, which hold 5 whole weeks."""
    recorded = pl.col("day") < START + timedelta(days=39)
    table = spent_log().with_columns(pl.when(recorded).then(column).alias(column))
    whole = Baseline.from_data(table, metric, **DAILY_PLAN)
    cut = table.filter(pl.col("day") < START + timedelta(days=35))
    today = Baseline.from_data(cut, metric, **DAILY_PLAN)
    found = incr.power(whole, lift=0.01, traffic=WEEK, weeks=6)
    same = incr.power(today, lift=0.01, n_total=found.n_total)
    assert (found.power, found.pilot_units, spans(found)) == (
        pytest.approx(same.power, rel=1e-9),
        same.pilot_units,
        [(6, 5)],
    )


WITH_GUARD = incr.Spec(
    metrics=[
        incr.conversion("bought", days=7, role="primary", better="higher"),
        incr.conversion(
            "bought", days=14, role="guardrail", better="higher", margin_lift=0.5, name="late"
        ),
    ]
)
# Days 9 to 15 bring no buyer, so week 3's rate falls below what its units can show.
DIPPING = (10,) + (3,) * 6 + (4,) + (0,) * 7 + (1,) * 6 + (0,) + (2,) * 6


@pytest.mark.parametrize(
    ("buyers", "spec", "traffic", "units", "days", "rate"),
    [
        (None, None, QUICK, 300, 21, 66 / 300),  # 15 days of entry
        (None, WITH_GUARD, QUICK, 300, 28, 66 / 300),  # the plan waits 13: 15 days of entry again
        (DIPPING, None, incr.Traffic.weekly(32_900), 160, 14, 32 / 160),  # week 2, not week 4
    ],
)
def test_a_size_is_found_on_the_first_week_counted_up_that_holds_it(
    buyers, spec, traffic, units, days, rate
):
    table = bought_log(**({"buyers": buyers} if buyers else {}))
    baseline = Baseline.from_data(table, BOUGHT, **DAILY_PLAN)
    asked = {} if spec is None else {"spec": spec, "metric": "bought"}
    found = incr.sample_size(baseline, lift=0.06, traffic=traffic, **asked)
    alone = incr.sample_size(Baseline.conversion(rate), lift=0.06, **asked)
    assert (found.pilot_units, found.days, found.n_total) == (units, days, alone.n_total)
    assert spans(found) == []


def test_a_pilot_shorter_than_the_plan_and_traffic_from_another_day_are_said():
    short = bought_log().filter(pl.col("day") < START + timedelta(days=14))  # weeks 1 and 2
    plan = incr.sample_size(
        Baseline.from_data(short, BOUGHT, **DAILY_PLAN), lift=0.06, traffic=QUICK
    )
    assert (plan.pilot_units, plan.days, spans(plan)) == (160, 21, [(3, 2)])  # E = 10: 3 weeks
    entries = pl.DataFrame(  # 2,500 new users a day for 84 days, as QUICK
        {"user_id": np.arange(2_500 * 84), "day": np.repeat(np.arange(84), 2_500)}
    ).with_columns(day=pl.lit(START) + pl.duration(days="day"))
    earlier = entries.with_columns(pl.col("day") - timedelta(days=7))
    baseline = Baseline.from_data(bought_log(), BOUGHT, **DAILY_PLAN)
    aligned, shifted = (
        incr.sample_size(
            baseline,
            lift=0.06,
            traffic=incr.Traffic.from_data(one, unit="user_id", date="day"),
        )
        for one in (entries, earlier)
    )
    same = (aligned.n_total, aligned.days, aligned.pilot_units)
    assert (shifted.n_total, shifted.days, shifted.pilot_units) == same
    codes = [[note.code for note in one.notes] for one in (aligned, shifted)]
    assert ("different_start" in codes[0], "different_start" in codes[1]) == (False, True)


def test_one_table_of_midnights_in_a_zone_begins_on_one_day_as_traffic_and_as_baseline():
    midnight = pl.col("day", "exposed_on").cast(pl.Datetime).dt.replace_time_zone("Europe/Berlin")
    table = bought_log().with_columns(midnight)
    plan = incr.power(
        Baseline.from_data(table, BOUGHT, **DAILY_PLAN),
        lift=0.06,
        traffic=incr.Traffic.from_data(table, unit="user_id", date="day"),
        weeks=2,
    )
    assert "different_start" not in [note.code for note in plan.notes]


def entrants(days, known=300_000, new=800):
    """Users who enter within `days` days of a site that knows `known` and meets `new` a day, and
    their 7-day rate: those who come often enter first."""

    def lasting(s):
        return (1 + s / 6) ** -0.3

    came = known * (1 - lasting(days)) + new * days
    rate = known * ((1 - lasting(days)) - 0.92 * (lasting(0.56) - lasting(days + 0.56)))
    return came, (rate + new * days * (1 - 0.92 * lasting(0.56))) / came if days else 0.0


@cache
def closed_form_log():
    """A user a row on its day of entry, the counts and buyers of each day those of `entrants`."""
    counts = [round(entrants(d)[0]) for d in range(71)]
    buyers = [round(entrants(d)[0] * entrants(d)[1]) for d in range(71)]
    day = np.repeat(np.arange(70), np.diff(counts))
    bought = np.concatenate(
        [np.arange(m) < b for m, b in zip(np.diff(counts), np.diff(buyers), strict=True)]
    )
    table = pl.DataFrame({"user_id": np.arange(len(day)), "bought": bought.astype(float)})
    table = table.with_columns(day=pl.lit(START) + pl.duration(days=pl.Series(day)))
    table = table.with_columns(exposed_on=pl.col("day"))
    return table, counts, Baseline.from_data(table, BOUGHT, **DAILY_PLAN)


def normal_power(rate, lift, units):
    """The Normal's power on the log ratio of two rates, `units` split in halves, at alpha 0.05."""
    treated, z = rate * (1 + lift), stats.norm.isf(0.025)
    error = math.sqrt(((1 - rate) / rate + (1 - treated) / treated) / (units / 2))
    shift = math.log1p(lift) / error
    return special.ndtr(shift - z) + special.ndtr(-z - shift)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("lift", "share", "weeks"), [(0.06, 1.0, 2), (0.06, 0.33, 10), (0.05, 0.5, 8)]
)
def test_the_plans_of_a_closed_form_have_their_weeks_and_their_power(lift, share, weeks):
    table, counts, baseline = closed_form_log()
    traffic = incr.Traffic.from_data(table, unit="user_id", date="day", enrolled=share)
    plan = incr.sample_size(baseline, lift=lift, traffic=traffic)
    # The first week whose own users, in 6 days before its end, reach the power at their rate.
    held = (
        w
        for w in range(1, 11)
        if normal_power(entrants(7 * w - 6)[1], lift, share * counts[7 * w - 6]) >= 0.8
    )
    assert weeks == next(held)
    assert (plan.days, plan.pilot_units) == (7 * weeks, counts[7 * weeks - 6])
    entered = next(d for d in range(1, 71) if share * counts[d] >= plan.n_total)
    assert 0.78 <= normal_power(entrants(entered)[1], lift, plan.n_total) <= 0.83


@pytest.mark.parametrize(
    ("sequential", "wait"),
    [(None, 6), (incr.Sequential(method="asymptotic", looks=14), 9)],
    ids=["read once: the metric's window", "looks: also the days to take up, of a table"],
)
def test_a_table_of_days_with_weeks_is_still_a_table_for_the_days_to_take_up(sequential, wait):
    spec = incr.Spec(
        metrics=[incr.conversion("bought", days=7)],
        design=incr.Encouragement(
            uptake="took", uptake_days=10, allocation={"control": 0.5, "treatment": 0.5}
        ),
        sequential=sequential,
        control="control",
        arm="variant",
        unit="user_id",
        date="day",
        exposed="exposed_on",
    )
    baseline = Baseline.from_data(bought_log(), BOUGHT, **DAILY_PLAN)
    plan = incr.sample_size(baseline, spec, lift=0.3, traffic=QUICK)
    assert plan.days - plan.entry_days == wait


@pytest.mark.parametrize("changed", [{"eligible": 0.5}, {"average": 0.1}, {"variance": 0.5}])
def test_a_baseline_whose_numbers_were_changed_plans_on_them_with_traffic_too(changed):
    baseline = replace(Baseline.from_data(bought_log(), BOUGHT, **DAILY_PLAN), **changed)
    alone = incr.sample_size(baseline, lift=0.06)
    dated = incr.sample_size(baseline, lift=0.06, traffic=QUICK)
    assert (dated.n_total, spans(dated)) == (alone.n_total, [])


@pytest.mark.parametrize("read_as", ["table", "summary", "quantile"])
def test_a_past_that_starts_in_the_middle_of_entry_says_so_and_reads_no_week(read_as):
    """Who entered in the first 7 days has no row for them in a table that begins on day 8."""
    table = spent_log().filter(pl.col("day") >= START + timedelta(days=7))
    metric, read = incr.mean("spent", days=7), DAILY_PLAN
    if read_as == "quantile":
        metric = incr.quantile("spent", 0.5)
    if read_as == "summary":
        arms = pl.when(pl.col("user_id") % 2 == 0).then(pl.lit("control")).otherwise(pl.lit("t"))
        read = {"arm": "variant", "control": "control"}
        spec = incr.Spec(metrics=[metric], **read, **DAILY_PLAN)
        table = incr.summarize(table.with_columns(variant=arms), spec)
    baseline = Baseline.from_data(table, metric, **read)
    alone = incr.sample_size(baseline, lift=0.1)
    dated = incr.sample_size(baseline, lift=0.1, traffic=WEEK)
    assert dated.n_total == alone.n_total
    for plan in (alone, dated):
        codes = [note.code for note in plan.notes]
        assert "table_starts_late" in codes and "baseline_span" not in codes


def test_an_earlier_week_that_cannot_be_read_is_not_said_to_lack_power():
    """Week 1 holds the 5 users of day 1; the size is in on day 1, and rests on week 2."""
    baseline = Baseline.from_data(bought_log(first=5), BOUGHT, **DAILY_PLAN)
    plan = incr.sample_size(baseline, lift=0.06, traffic=incr.Traffic.weekly(700_000))
    (note,) = [note for note in plan.notes if note.code == "baseline_span"]
    assert (plan.days, note.details) == (7, {"week": 1, "used": 2})
    assert "could not be read" in note.message and "10 or more units" in note.message


def test_a_past_too_short_names_what_would_hold_the_weeks_asked():
    everyone = bought_log(to_day=56).filter(pl.col("exposed_on") == START)  # all in on one day
    entry = Baseline.from_data(everyone, BOUGHT, **DAILY_PLAN)
    eight = Baseline.from_data(spent_log(), incr.mean("spent", days=7), **DAILY_PLAN)
    asked = [
        (entry, 4, "users enter over 4 weeks"),
        (eight, 20, "at most 12 weeks"),
        (eight, 20, "users enter over 12 weeks"),
    ]
    for baseline, weeks, route in asked:
        plan = incr.power(baseline, lift=0.1, traffic=QUICK, weeks=weeks)
        (note,) = [note for note in plan.notes if note.code == "baseline_span"]
        assert route in note.message and "1 days" not in note.message
    assert "weeks=1)" in repr(entry)  # of 8 weeks observed, the one a plan can use


THREE = incr.Spec(
    metrics=[incr.conversion("bought", days=7)],
    design=incr.Randomized(allocation={"control": 0.5, "a": 0.25, "b": 0.25}),
    control="control",
)
LOOKED = incr.Spec(
    metrics=[incr.conversion("bought", days=7)],
    sequential=incr.Sequential(method="asymptotic", looks=14),
    design=incr.Randomized(allocation={"control": 0.5, "treatment": 0.5}),
    control="control",
)


@pytest.mark.parametrize(
    ("spec", "units", "pilot"),
    [
        (None, 14_001, 160),
        (LOOKED, 14_001, 160),
        (THREE, 14_001, 160),
        (WITH_GUARD, 14_001, 160),  # waits 13: week 3 here is the first with 8 days of entry
    ],
    ids=["read once", "looks", "three arms", "guardrail"],
)
def test_a_size_is_not_one_that_an_earlier_week_which_failed_brings(spec, units, pilot):
    """A tenth buy on day 1 and seven in ten after it: week 2's size is in on day 1, when the run
    would end in week 1, whose units cannot find the lift. One unit more brings in day 2."""
    table = bought_log(buyers=(2,) + (14,) * 27)
    baseline = Baseline.from_data(table, BOUGHT, **DAILY_PLAN)
    asked = {} if spec is None else {"spec": spec, "metric": "bought"}
    traffic = incr.Traffic.weekly(98_000)  # 14,000 new users a day
    found = incr.sample_size(baseline, lift=0.06, traffic=traffic, **asked)
    assert (found.n_total, found.pilot_units, spans(found)) == (units, pilot, [])
    for read in (
        incr.power(baseline, lift=0.06, traffic=traffic, n_total=found.n_total, **asked),
        incr.power(baseline, lift=0.06, traffic=traffic, weeks=math.ceil(found.days / 7), **asked),
    ):
        assert read.power >= 0.8 and spans(read) == []


def test_a_week_is_passed_over_when_its_size_does_not_fit_it():
    """So large a lift is found by fewer users than give it without noise: week 2's 70 users have
    the power, but its size is 96."""
    first = (pl.col("user_id") % 20 == 0) & (pl.col("day") < START + timedelta(days=8))
    table = bought_log(buyers=(0,) * 28).with_columns(
        y=pl.when(first)
        .then(30.0)
        .when(pl.col("day") < START + timedelta(days=8))
        .then(1.0)
        .otherwise(1.0 + pl.col("user_id") % 2)
    )
    metric = incr.mean("y")
    baseline = Baseline.from_data(table, metric, **DAILY_PLAN)
    cut = table.filter(pl.col("day") < START + timedelta(days=21))
    today = Baseline.from_data(cut, metric, **DAILY_PLAN)
    found = incr.sample_size(baseline, lift=8, traffic=incr.Traffic.weekly(35))
    alone = incr.sample_size(today, lift=8)
    assert (found.pilot_units, found.n_total, spans(found)) == (420, alone.n_total, [])


def spent_log_in_a_warehouse(table, measures, recorded=42, **columns):
    """The rows of `table` as a log whose events are those of the first `recorded` days."""
    held = [pl.col("exposed_on").first(), *(pl.col(name).first() for name in columns)]
    users = table.group_by("user_id").agg(*held, arm=pl.lit("all")).with_columns(**columns)
    con = connect()
    noon = pl.col("day").cast(pl.Datetime) + timedelta(hours=12)
    kept = table.filter(pl.col("day") < START + timedelta(days=recorded))
    rows = kept.select("user_id", "spent", "x", "active", ts=noon)
    paid = con.create_table("paid", rows.to_arrow())
    events = incr.measure.Events(paid, time="ts")
    return incr.Exposures(
        con.create_table("users", users.to_arrow()),
        unit="user_id",
        arm="arm",
        exposed="exposed_on",
        start=START,
        observed_through=START + timedelta(days=recorded - 1),
        measures=measures(events, paid),
    )


def totals(window):
    return lambda events, paid: {"spent": incr.measure.total(events, "spent", days=window)}


def came_back(**window):
    def measures(events, paid):
        on = incr.measure.Events(paid.filter(paid.active), time="ts")
        return {"active": incr.measure.occurred(on, **window)}

    return measures


def per_x(events, paid):
    return {
        "spent": incr.measure.total(events, "spent", days=7),
        "x": incr.measure.total(events, "x", days=7),
    }


@pytest.mark.integration
@pytest.mark.parametrize("recorded", [42, 39])  # the events table ends three days early
@pytest.mark.parametrize(
    ("measures", "logged", "held", "covariate"),
    [
        (totals(7), incr.mean("spent"), incr.mean("spent", days=7, missing="zero"), None),
        (
            totals(7),
            incr.mean("spent", covariate="before"),
            incr.mean("spent", days=7, missing="zero", covariate="before"),
            "before",
        ),
        (totals(None), incr.mean("spent"), incr.mean("spent", missing="zero"), None),
        (
            came_back(band=(7, None)),
            incr.conversion("active"),
            incr.retention("active", 7, missing="zero"),
            None,
        ),
        (
            per_x,
            incr.ratio("spent", "x"),
            incr.ratio("spent", "x", days=7, missing="zero"),
            None,
        ),
        (
            came_back(days=7),
            incr.conversion("active"),
            incr.conversion("active", days=7, missing="zero"),
            None,
        ),
        (
            came_back(band=(7, 14)),
            incr.conversion("active"),
            incr.retention("active", (7, 14), missing="zero"),
            None,
        ),
    ],
    ids=["window", "covariate", "no window", "retention", "ratio", "conversion", "band"],
)
def test_the_weeks_of_a_warehouse_log_are_those_of_the_same_rows_in_memory(
    measures, logged, held, covariate, recorded
):
    table = spent_log()
    paid_at_all = table.with_columns(
        pl.when(pl.col("day") < START + timedelta(days=recorded)).then(name).alias(name)
        for name in ("spent", "x", "active")
    )
    if held.days is None and held.band is None:  # a log holds nothing past the days it covers
        paid_at_all = table.filter(pl.col("day") < START + timedelta(days=recorded))
    columns = {"before": pl.col("before")} if covariate else {}
    data = spent_log_in_a_warehouse(table, measures, recorded, **columns)
    stored = Baseline.from_data(data, logged, control="all")
    here = Baseline.from_data(paid_at_all, held, **DAILY_PLAN)
    for weeks in (2, 4, 6):  # a band from day 7 has no week 1
        there, found = (
            incr.power(one, lift=0.01, traffic=WEEK, weeks=weeks) for one in (stored, here)
        )
        assert (there.pilot_units, spans(there)) == (found.pilot_units, spans(found))
        assert there.power == pytest.approx(found.power, rel=1e-9)
        small = [
            [(n.details["least"], n.details["most"]) for n in one.notes if n.code == "small_pilot"]
            for one in (there, found)
        ]
        assert small[0] == [pytest.approx(one, rel=1e-9) for one in small[1]]


@pytest.mark.integration
def test_a_week_of_very_skewed_values_says_the_same_from_a_log_as_from_the_same_rows():
    """Week 2 holds 170 users of values skewed enough for their cubes, summed by day of entry, to
    say how little they tell."""
    table = spent_log().with_columns(pl.col("spent") ** 4)
    data = spent_log_in_a_warehouse(table, totals(7))
    stored = Baseline.from_data(data, incr.mean("spent"), control="all")
    here = Baseline.from_data(table, incr.mean("spent", days=7), **DAILY_PLAN)
    there, found = (incr.power(one, lift=0.1, traffic=WEEK, weeks=2) for one in (stored, here))
    small = [
        [(n.details["least"], n.details["most"]) for n in one.notes if n.code == "small_pilot"]
        for one in (there, found)
    ]
    assert small[1] and small[0] == [pytest.approx(one, rel=1e-9) for one in small[1]]


@pytest.mark.integration
def test_a_log_covariate_filled_with_its_mean_plans_on_the_whole_log():
    """As `test_a_covariate_filled_with_its_mean_plans_on_the_whole_table`, from a log."""
    before = pl.when(pl.col("user_id") % 5 == 0).then(None).otherwise("before")
    data = spent_log_in_a_warehouse(spent_log(), totals(7), before=before)
    metric = incr.mean("spent", covariate="before", covariate_missing="mean")
    whole = Baseline.from_data(data, metric, control="all")
    found = incr.power(whole, lift=0.1, traffic=WEEK, weeks=2)
    alone = incr.power(whole, lift=0.1, n_total=found.n_total)
    assert (found.power, found.pilot_units) == (
        pytest.approx(alone.power, rel=1e-12),
        alone.pilot_units,
    )


@pytest.mark.integration
def test_a_log_whose_entry_ends_before_its_rows_reads_no_week_past_it():
    """As `test_rows_that_run_on_after_entry_stopped_make_no_more_weeks`, with `end=`."""
    table = bought_log()
    users = table.select("user_id", "exposed_on", arm=pl.lit("all"))
    noon = pl.col("day").cast(pl.Datetime) + timedelta(hours=1)
    bought = table.filter(pl.col("bought") == 1).select("user_id", ts=noon)
    later = datetime.combine(START + timedelta(days=56), datetime.min.time())
    late = pl.DataFrame({"user_id": [-1], "ts": [later]})
    con = connect()
    rows = pl.concat([bought, late.cast(bought.schema)])
    events = incr.measure.Events(con.create_table("bought", rows.to_arrow()), time="ts")
    data = incr.Exposures(
        con.create_table("users", users.to_arrow()),
        unit="user_id",
        arm="arm",
        exposed="exposed_on",
        start=START,
        end=START + timedelta(days=27),
        observed_through=START + timedelta(days=55),
        measures={"bought": incr.measure.occurred(events, days=7)},
    )
    baseline = Baseline.from_data(data, incr.conversion("bought"), control="all")
    plan = incr.power(baseline, lift=0.06, traffic=QUICK, weeks=8)
    assert (plan.pilot_units, spans(plan)) == (22 * 20, [(8, 4)])


@pytest.mark.integration
def test_a_weeks_eligible_share_counts_the_triggers_that_fired_by_its_end():
    """20 users enter a day; ids of one parity are seen that day, the others 10 days later. By the
    end of week 2, of the 160 of days 1 to 8, 80 are seen and measured, and 40 more are seen but
    still waiting: 120 of 160 are picked."""
    unit = np.arange(20 * 28)
    users = pl.DataFrame({"user_id": unit, "entered": unit // 20}).with_columns(
        exposed_on=pl.lit(START) + pl.duration(days="entered"), arm=pl.lit("all")
    )
    seen = users.with_columns(
        ts=pl.col("exposed_on").cast(pl.Datetime)
        + pl.duration(days=10 * (pl.col("user_id") % 2), hours=12)
    ).select("user_id", "ts")
    paid = seen.with_columns(spent=1.0 + pl.col("user_id") % 5)
    con = connect()
    data = incr.Exposures(
        con.create_table("users", users.drop("entered").to_arrow()),
        unit="user_id",
        arm="arm",
        exposed="exposed_on",
        start=START,
        observed_through=START + timedelta(days=41),
        trigger=incr.measure.occurred(
            incr.measure.Events(con.create_table("seen", seen.to_arrow()), time="ts")
        ),
        measures={
            "spent": incr.measure.total(
                incr.measure.Events(con.create_table("paid", paid.to_arrow()), time="ts"),
                "spent",
                days=7,
            )
        },
    )
    baseline = Baseline.from_data(data, incr.mean("spent"), control="all")
    plan = incr.power(baseline, lift=0.1, traffic=WEEK, weeks=2)
    assert (plan.pilot_units, plan.eligible_control) == (80, round(0.75 * plan.n_control))
    assert "trigger_delay_not_counted" in [note.code for note in plan.notes]
    # A trigger's table that stops on day 20 is complete through day 19: week 3 is not read.
    seen = con.create_table(
        "seen_early", seen.filter(pl.col("ts") < START + timedelta(days=20)).to_arrow()
    )
    early = replace(data, trigger=incr.measure.occurred(incr.measure.Events(seen, time="ts")))
    plan = incr.power(
        Baseline.from_data(early, incr.mean("spent"), control="all"),
        lift=0.1,
        traffic=WEEK,
        weeks=4,
    )
    assert (plan.pilot_units, spans(plan)) == (80, [(4, 2)])


@pytest.mark.integration
def test_the_weeks_of_a_log_count_from_its_first_user_not_its_start():
    """`start` 30 days before the first user: week 3 still holds the users of 15 days of entry,
    and traffic of the same users begins on the same day."""
    table = bought_log()
    users = table.group_by("user_id").agg(pl.col("exposed_on").first(), arm=pl.lit("all"))
    bought = table.filter(pl.col("bought") == 1)
    bought = bought.select("user_id", ts=pl.col("day").cast(pl.Datetime) + timedelta(hours=1))
    con = connect()
    events = incr.measure.Events(con.create_table("bought", bought.to_arrow()), time="ts")
    data = incr.Exposures(
        con.create_table("users", users.to_arrow()),
        unit="user_id",
        arm="arm",
        exposed="exposed_on",
        start=START - timedelta(days=30),
        observed_through=START + timedelta(days=41),
        measures={"bought": incr.measure.occurred(events, days=7)},
    )
    baseline = Baseline.from_data(data, incr.conversion("bought"), control="all")
    traffic = incr.Traffic.from_data(users, unit="user_id", date="exposed_on")
    plan = incr.power(baseline, lift=0.06, traffic=traffic, weeks=3)
    told = [note.code for note in plan.notes if note.code in ("baseline_span", "different_start")]
    assert (plan.pilot_units, told) == (15 * 20, [])


def joining_log(kind):
    """20 users enter on each of 56 days, with a row that day and, six in ten, one 30 days later.
    Weeks 1 to 4 hold one value for every user: 9.99 paid, 3 spent per x, or all active."""
    unit = np.arange(20 * 56)
    again = unit % 10 < 6
    entry = np.concatenate([unit // 20, unit[again] // 20])
    rows = np.concatenate([unit, unit[again]])
    later = np.arange(len(rows)) >= len(unit)
    x = 1.0 + rows % 7
    paid = {"mean": np.full(len(rows), 9.99), "ratio": x * np.where(later, 1000.0, 3.0)}
    table = pl.DataFrame(
        {
            "user_id": rows,
            "spent": paid.get(kind, paid["mean"]),
            "x": x,
            "active": (rows // 20 < 28) | (rows % 2 == 0),
            "entered": entry,
            "after": np.where(later, 30, 0),
        }
    ).with_columns(exposed_on=pl.lit(START) + pl.duration(days="entered"))
    table = table.with_columns(day=pl.col("exposed_on") + pl.duration(days="after"))
    return table.filter(pl.col("day") < START + timedelta(days=70)).drop("entered", "after")


def spent_per_x(events, paid):
    return {"spent": incr.measure.total(events, "spent"), "x": incr.measure.total(events, "x")}


@pytest.mark.integration
@pytest.mark.parametrize(
    ("kind", "measures", "logged", "held"),
    [
        ("mean", totals(None), incr.mean("spent"), incr.mean("spent", missing="zero")),
        ("ratio", spent_per_x, incr.ratio("spent", "x"), incr.ratio("spent", "x", missing="zero")),
        (
            "conversion",
            came_back(days=7),
            incr.conversion("active"),
            incr.conversion("active", days=7, missing="zero"),
        ),
    ],
)
def test_a_week_in_which_every_user_has_one_value_is_without_spread(kind, measures, logged, held):
    table = joining_log(kind)
    stored = Baseline.from_data(
        spent_log_in_a_warehouse(table, measures, recorded=70), logged, control="all"
    )
    here = Baseline.from_data(table, held, **DAILY_PLAN)
    traffic = incr.Traffic.weekly(140)
    there, found = (incr.power(one, lift=-0.01, traffic=traffic, weeks=2) for one in (stored, here))
    assert (there.pilot_units, spans(there)) == (found.pilot_units, spans(found))
    assert spans(found)[0][1] > 4 and there.power == pytest.approx(found.power, rel=1e-9)


def test_a_baseline_of_a_table_that_starts_late_can_be_hashed():
    table = spent_log().filter(pl.col("day") >= START + timedelta(days=7))
    assert hash(Baseline.from_data(table, incr.mean("spent", days=7), **DAILY_PLAN))


@pytest.mark.integration
@pytest.mark.parametrize("picked", [1.0, 0.5])
def test_clusters_still_waiting_are_not_clusters_without_a_value(picked):
    """Of 80 shops of 40 users, half of whom are triggered, the last 30 started too late."""
    unit = np.arange(80 * 40)
    shop = unit // 40
    users = pl.DataFrame({"id": unit, "shop": shop, "arm": np.where(shop % 2 == 0, "c", "t")})
    late = pl.when(pl.col("shop") >= 50).then(datetime(2025, 3, 8)).otherwise(datetime(2025, 3, 1))
    users = users.with_columns(at=late)
    seen = users.filter((pl.col("id") % 2 == 0) & (pl.col("shop") % 20 < 20 * picked))
    paid = users.with_columns(y=20.0 + pl.col("shop") % 7 + pl.col("id") % 5)
    con = connect()

    def events(name, rows, *columns, after):
        rows = rows.select("id", *columns, ts=pl.col("at").dt.offset_by(after))
        last = rows.head(1).with_columns(id=pl.lit(-1, pl.Int64), ts=datetime(2025, 3, 9))
        rows = pl.concat([rows, last.cast(rows.schema)])  # the table is there up to that day
        return incr.measure.Events(con.create_table(name, rows.to_arrow()), time="ts")

    data = incr.Exposures(
        con.create_table("users", users.to_arrow()),
        unit="id",
        arm="arm",
        exposed="at",
        start="2025-03-01",
        observed_through="2025-03-09",
        measures={"y": incr.measure.total(events("paid", paid, "y", after="2h"), "y", days=5)},
        trigger=incr.measure.occurred(events("seen", seen, after="1h")),
    )
    design = incr.Randomized(cluster="shop")
    found = Baseline.from_data(data, incr.mean("y"), control="c", design=design)
    assert found.eligible == pytest.approx(picked / 2)
    assert found.clusters_eligible == pytest.approx(picked)
    assert found.analysed_size == pytest.approx(20.0)


def test_a_baseline_from_clusters(pilot):
    design = incr.Randomized(cluster="store")
    found = Baseline.from_data(pilot, incr.mean("y"), design=design)
    groups = [one["y"].to_numpy() for _, one in pilot.group_by("store")]
    sizes, k = np.array([len(one) for one in groups]), len(groups)
    f = stats.f_oneway(*groups).statistic  # the two mean squares, one over the other
    typical = (400 - (sizes**2).sum() / 400) / (k - 1)
    assert found.icc == pytest.approx((f - 1) / (f - 1 + typical))
    assert found.cluster_size == pytest.approx(sizes.mean())
    assert found.cluster_size_cv == pytest.approx(sizes.std() / sizes.mean())
    assert found.variance == pytest.approx(raised(pilot["y"].var(), k - 1))
    far = pilot.with_columns(y=pl.col("y") + 1e8)
    moved = Baseline.from_data(far, incr.mean("y"), design=design)
    assert (moved.icc, moved.variance) == pytest.approx((found.icc, found.variance), rel=1e-6)


@pytest.mark.parametrize(("stores", "codes"), [(13, ["small_pilot"]), (30, [])])
def test_a_plan_from_few_clusters_says_how_far_off_it_can_be(stores, codes):
    rng = np.random.default_rng(4)
    store = np.repeat(np.arange(stores), 40)
    y = 20.0 + rng.normal(0.0, 3.0, stores)[store] + rng.normal(0.0, 8.0, len(store))
    pilot = pl.DataFrame({"store": store, "y": y})
    found = Baseline.from_data(pilot, incr.mean("y"), design=incr.Randomized(cluster="store"))
    assert f"sd={math.sqrt(found.variance):.6g} ({y.std(ddof=1):.6g} measured)" in repr(found)
    plan = incr.sample_size(found, lift=0.1)
    assert [note.code for note in plan.notes] == codes
    if codes:  # the variance is planned as its upper bound at 80%
        details, at = plan.notes[0].details, stats.chi2(stores - 1).ppf
        ends = at(0.2) / at(0.9), at(0.2) / at(0.1)
        assert (details["least"], details["most"]) == pytest.approx(ends)


@pytest.mark.integration
def test_units_without_a_value_are_assigned_all_the_same():
    """A store of ten lacks half of its values, another all of them."""
    rng = np.random.default_rng(8)
    store = np.repeat(np.arange(40), 10)
    y = np.where((store % 2 == 0) & (np.arange(400) % 2 == 0), np.nan, rng.normal(20, 5, 400))
    y[store < 8] = np.nan
    pilot = pl.DataFrame({"store": store, "y": y}).with_columns(pl.col("y").fill_nan(None))
    metric, known = incr.mean("y", missing="skip"), np.isfinite(y)
    by_unit = Baseline.from_data(pilot, metric)
    assert by_unit.eligible == pytest.approx(known.mean())
    plan = incr.sample_size(by_unit, lift=0.1)
    assert plan.eligible_control == pytest.approx(plan.n_control * known.mean(), abs=1)
    assert Baseline.from_data(pilot.filter(known), incr.mean("y")).eligible == 1.0
    found = Baseline.from_data(pilot, metric, design=incr.Randomized(cluster="store"))
    assert (found.eligible, found.clusters_eligible) == pytest.approx((known.mean(), 32 / 40))
    assert found.cluster_size == pytest.approx(10.0)
    stored = connect().create_table("pilot", pilot.to_arrow())
    assert Baseline.from_data(stored, metric).eligible == pytest.approx(known.mean())


def test_a_ratio_of_clusters_is_as_alike_as_its_scores(pilot):
    """The numerator differs between stores by their size alone, which the ratio takes out."""
    rng = np.random.default_rng(9)
    store = np.repeat(np.arange(40), 25)
    w = 1.0 + store % 5
    table = pl.DataFrame({"store": store, "w": w, "y": 3.0 * w + rng.normal(0.0, 1.0, len(w))})
    design = incr.Randomized(cluster="store")
    assert Baseline.from_data(table, incr.mean("y"), design=design).icc > 0.5
    assert Baseline.from_data(table, incr.ratio("y", "w"), design=design).icc < 0.05


@pytest.mark.parametrize(
    ("draw", "n", "noted"),
    [
        (lambda rng, n: rng.normal(20.0, 5.0, n), 20, True),
        (lambda rng, n: rng.normal(20.0, 5.0, n), 400, False),
        (lambda rng, n: np.exp(special.ndtri((np.arange(n) + 0.5) / n)), 100, True),
        (lambda rng, n: (rng.random(n) < 0.05) * rng.lognormal(0.0, 1.0, n), 1000, True),
        (lambda rng, n: (rng.random(n) < 0.05) * rng.lognormal(0.0, 1.0, n), 60_000, False),
    ],
)
def test_a_plan_says_what_it_rests_on_and_when_that_is_too_little(draw, n, noted):
    """Few units, or a thousand of whom few spend anything, tell the size badly."""
    past = pl.DataFrame({"y": draw(np.random.default_rng(6), n)})
    plan = incr.sample_size(Baseline.from_data(past, incr.mean("y")), lift=0.1)
    assert plan.pilot_units == n and f"pilot_units={n}" in repr(plan)
    assert [note.code for note in plan.notes] == ["small_pilot"] * noted
    if noted:
        assert plan.notes[0].details["least"] < 1.0 < plan.notes[0].details["most"]


def test_a_rate_is_known_as_well_as_its_events_are_many():
    codes = {}
    for n in (200, 20_000):
        past = pl.DataFrame({"won": np.arange(n) % 33 == 0})
        plan = incr.sample_size(Baseline.from_data(past, incr.conversion("won")), lift=0.2)
        codes[n] = [note.code for note in plan.notes]
    assert codes == {200: ["small_pilot"], 20_000: []}


def _known_before(n=600):
    """An outcome that two numbers, a category and the lack of a number each explain a part of."""
    rng = np.random.default_rng(21)
    one, two = rng.normal(size=(2, n))
    kind, gone = rng.integers(0, 3, n), rng.random(n) < 0.2
    y = 30.0 + 2.0 * one + 3.0 * two + np.array([0.0, 2.0, 5.0])[kind] + 4.0 * gone
    return pl.DataFrame(
        {
            "arm": np.where(np.arange(n) % 2 == 0, "c", "t"),
            "y": y + rng.normal(0.0, 2.0, n),
            "w": 1.0 + rng.integers(0, 3, n),
            "one": one,
            "two": two,
            "kind": np.array(["a", "b", "d"])[kind],
            "gappy": pl.Series(np.where(gone, np.nan, one)).fill_nan(None),
        }
    )


@pytest.mark.parametrize("arms", [{}, {"arm": "arm", "control": "c"}], ids=["alone", "in arms"])
@pytest.mark.parametrize(
    "options",
    [
        {"covariate": ["one", "two"]},
        {"covariate": "kind"},
        {"covariate": ["one", "kind"]},
        {"covariate": "gappy", "covariate_missing": "indicator"},
    ],
    ids=lambda options: str(options["covariate"]),
)
def test_a_baseline_gains_what_the_regression_of_an_analysis_does(options, arms):
    past = _known_before()
    columns = {name: past[name].to_numpy() for name in ("one", "two")}
    levels = [(past["kind"] == level).to_numpy() * 1.0 for level in ("b", "d")]
    gone = past["gappy"].is_null().to_numpy()
    held = np.where(gone, np.nanmean(past["gappy"].fill_null(np.nan).to_numpy()), columns["one"])
    x = {
        "['one', 'two']": list(columns.values()),
        "kind": levels,
        "['one', 'kind']": [columns["one"], *levels],
        "gappy": [held, gone * 1.0],
    }[str(options["covariate"])]
    treated = (past["arm"] == "t").to_numpy() * 1.0
    design = np.column_stack([np.ones(len(past)), *([treated] if arms else []), *x])
    y = past["y"].to_numpy()
    mine = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    if arms:
        y, mine = y[treated == 0], mine[treated == 0]
    n, slopes = len(y), len(x)
    left = mine.var() / y.var() * (n - 1) / (n - 1 - slopes)
    metric = incr.mean("y", **options)
    found = Baseline.from_data(past, metric, **arms)
    assert found.rho**2 == pytest.approx(1.0 - left, abs=1e-3)  # arms are weighed otherwise there
    # At several hundred units an arm, the unit or two that Welch's t adds is below 2%.
    plan = incr.sample_size(found, incr.Spec(metrics=[metric]), lift=0.02)
    plain = incr.sample_size(Baseline.from_data(past, incr.mean("y"), **arms), lift=0.02)
    assert plan.n_control == pytest.approx(plain.n_control * left, rel=0.02)
    ratio = incr.ratio("y", "w", **options)
    assert (
        incr.power(
            Baseline.from_data(past, ratio, **arms),
            incr.Spec(metrics=[ratio]),
            lift=0.1,
            n_control=99,
        ).power
        > 0.0
    )


@pytest.mark.integration
@pytest.mark.parametrize("metric", [incr.mean, partial(incr.ratio, "y", "w", name="y")])
def test_several_covariates_in_a_warehouse_are_read_as_from_the_table(metric):
    past = _known_before()
    stored = connect().create_table("past", past.to_arrow())
    make = metric if isinstance(metric, partial) else partial(metric, "y")
    for options in (
        {"covariate": ["one", "kind"]},
        {"covariate": "kind"},
        {"covariate": "gappy", "covariate_missing": "indicator"},
    ):
        read, expected = (Baseline.from_data(one, make(**options)) for one in (stored, past))
        assert read.rho == pytest.approx(expected.rho) and read.rho > 0.0
        assert read.pilot.df == pytest.approx(expected.pilot.df)


@pytest.mark.parametrize("given", [{"rho": 0.6}, {"absorbed": 0.36}])
def test_a_typed_gain_sizes_a_plan_with_any_covariates(given):
    baseline = Baseline.mean(20.0, 20.0, **given)
    one = incr.Spec(metrics=[incr.mean("y", covariate="x")])
    whole = incr.sample_size(baseline, one, lift=0.05)
    for options in (
        {"covariate": ["x", "z"]},
        {"covariate": "x", "covariate_missing": "indicator"},
    ):
        spec = incr.Spec(metrics=[incr.mean("y", **options)])
        assert incr.sample_size(baseline, spec, lift=0.05) == whole
        assert incr.power(baseline, spec, lift=0.05, n_control=900).power > 0.0
        assert incr.mde(baseline, spec, n_control=900).lift > 0.0


def test_a_covariate_that_control_shares_gains_nothing_and_says_so_in_numbers():
    rng = np.random.default_rng(2)
    past = pl.DataFrame({"arm": ["c", "t"] * 20, "y": rng.normal(20.0, 5.0, 40)})
    past = past.with_columns(x=pl.when(pl.col("arm") == "c").then(0.1).otherwise(pl.col("y")))
    metric = incr.mean("y", covariate="x")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = Baseline.from_data(past, metric, arm="arm", control="c")
        (note,) = incr.sample_size(found, lift=0.1).notes
    plain = Baseline.from_data(past, incr.mean("y"), arm="arm", control="c")
    assert found.rho == 0.0 and found.pilot.df == plain.pilot.df
    assert all(math.isfinite(note.details[name]) for name in ("factor", "least", "most"))


@pytest.mark.parametrize("make", [incr.mean, incr.conversion, partial(incr.ratio, "y", "w")])
def test_a_covariate_that_fits_control_alone_is_judged_by_the_slope_of_every_arm(make):
    """Of control it would leave nothing; the slope that an analysis takes leaves nearly all."""
    x = np.tile([0.0, 1.0, 1.0, 0.0, 1.0], 20)
    past = pl.DataFrame(
        {"arm": ["c"] * 100 + ["t"] * 100, "x": [*x, *x], "y": [*x, *(1.0 - x)], "w": [1.0] * 200}
    )
    make = make if isinstance(make, partial) else partial(make, "y")
    metric = make(covariate="x")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = Baseline.from_data(past, metric, arm="arm", control="c")
        plan = incr.sample_size(found, incr.Spec(metrics=[metric]), lift=0.05)
    assert found.rho == 0.0 and math.isfinite(found.pilot.df)
    assert all(math.isfinite(note.details["most"]) for note in plan.notes)
    if found.skewness is not None:
        assert found.skewness == pytest.approx(stats.skew(x), abs=1e-6)


@pytest.mark.integration
def test_a_gap_in_a_warehouse_is_refused_with_the_rules_that_a_baseline_takes_there():
    past = pl.DataFrame({"x": [None, *range(1, 100)], "y": [float(i % 7) for i in range(100)]})
    table = ibis.duckdb.connect().create_table("past", past)
    with pytest.raises(incr.InvalidData) as raised_:
        Baseline.from_data(table, incr.mean("y", covariate="x"))
    ways = re.findall(r"covariate_missing='(\w+)'", raised_.value.route)
    assert ways == ["indicator", "mean"]
    for way in ways:
        Baseline.from_data(table, incr.mean("y", covariate="x", covariate_missing=way))


@pytest.mark.parametrize("arms", [{}, {"arm": "arm", "control": "c"}], ids=["alone", "in arms"])
@pytest.mark.parametrize("make", [incr.mean, incr.conversion, partial(incr.ratio, "y", "w")])
def test_a_rule_for_gaps_changes_nothing_where_there_is_none(make, arms):
    rng = np.random.default_rng(4)
    x = rng.normal(size=100)
    past = pl.DataFrame({"arm": ["c", "t"] * 50, "x": x, "w": 1.0 + rng.integers(0, 3, 100)})
    past = past.with_columns(y=(x + rng.normal(size=100) > 0.0) * 1.0)
    make = make if isinstance(make, partial) else partial(make, "y")
    read = {
        rule: Baseline.from_data(past, make(covariate="x", covariate_missing=rule), **arms)
        for rule in ("refuse", "mean", "zero", "indicator")
    }
    for one in read.values():
        assert one.variance == pytest.approx(read["refuse"].variance)
        assert one.pilot.variance == pytest.approx(read["refuse"].pilot.variance)
        assert one.rho == pytest.approx(read["refuse"].rho, abs=0.02)  # arms are weighed otherwise


def test_a_size_that_no_unit_moves_is_known_by_its_skewness():
    """With 1 for 75 units and 3 for 25, more of either moves the variance as the squared mean."""
    found = Baseline.from_data(pl.DataFrame({"y": [1.0] * 75 + [3.0] * 25}), incr.mean("y"))
    assert found.pilot.df == pytest.approx(100 / 1.1547005**2, rel=1e-6)
    assert incr.sample_size(found, lift=0.1).power >= 0.8


@pytest.mark.parametrize("size", [1e200, 1e-200])
@pytest.mark.parametrize("design", [None, incr.Randomized(cluster="g")])
@pytest.mark.parametrize("metric", [incr.mean("y"), incr.ratio("y", "w")])
def test_values_whose_variance_no_float_holds_are_refused_as_such(metric, design, size):
    past = pl.DataFrame({"y": size * (1.0 + np.arange(20) % 7), "w": [1.0, 2.0] * 10})
    past = past.with_columns(g=np.arange(20) // 4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(OutOfRange) as refused:
            Baseline.from_data(past, metric, design=design)
    assert refused.value.code == "not_representable"


def test_an_average_that_the_noise_drowns_is_refused():
    values = np.random.default_rng(1).normal(size=200)
    values = values - values.mean() + 1e-9
    with pytest.raises(OutOfRange) as refused:
        Baseline.from_data(pl.DataFrame({"y": values}), incr.mean("y"))
    details = refused.value.details
    assert details == pytest.approx({"average": 1e-9, "sd": values.std(ddof=1)}, rel=1e-6)
    skewed = pl.DataFrame({"y": [0.0] * 999 + [1.0] * 1}).with_columns(y=pl.col("y") * 1e3)
    (note,) = incr.sample_size(Baseline.from_data(skewed, incr.mean("y")), lift=1.0).notes
    assert math.isfinite(note.details["most"])


def _odd_pilots(n=120):
    """Outcomes of every awkward kind beside columns known before of every awkward kind."""
    rng, at = np.random.default_rng(3), np.arange(n)
    base = rng.gamma(4.0, 2.0, n)
    outcomes = {
        "ordinary": base + rng.gamma(4.0, 1.0, n),
        "two values": np.where(at % 8 < 6, 1.0, 3.0),
        "zeros and ones": (at % 3 == 0) * 1.0,
        "one value": np.full(n, 4.0),
        "zeros": np.zeros(n),
        "one buyer": (at == 4) * 9.0,
        "few buyers": np.where(at % 40 < 2, base, 0.0),
        "gaps": np.where(at % 3 == 1, np.nan, base),
        "one known": np.where(at == 4, 9.0, np.nan),
        "around zero": base - base.mean(),
        "one value in control": np.where(at % 2 == 0, 2.0, base),
    }
    known = {
        "x": base,
        "same": np.ones(n),
        "same in control": np.where(at % 2 == 0, 5.0, base),
        "gappy": np.where(at % 5 == 1, np.nan, base),
        "level": np.array(["a", "b", "d"])[at % 3],
        "each its own": np.array([f"u{one}" for one in at]),
    }
    beside = {"arm": np.where(at % 2 == 0, "c", "t"), "w": 1.0 * (at % 5), **known}
    for name, y in outcomes.items():
        fits = np.where(at % 2 == 0, y, 20.0 - y)
        table = pl.DataFrame({"y": y, "fits control": fits, **beside})
        yield name, table.with_columns(pl.col("y", "gappy", "fits control").fill_nan(None))


def _every_option():
    known = [{}, *({"covariate": one} for one in ("x", "same", "level", "each its own"))]
    known += [{"covariate": one} for one in ("same in control", "fits control", ["x", "level"])]
    gaps = ("refuse", "zero", "mean", "indicator")
    known += [{"covariate": "gappy", "covariate_missing": one} for one in gaps]
    for missing in ("refuse", "zero", "skip"):
        for one in known:
            yield incr.mean("y", missing=missing, **one)
            yield incr.ratio("y", "w", missing=missing, **one)
            yield incr.conversion("y", missing=missing, **one)
        yield incr.mean("y", missing=missing, cap=8.0)
        yield incr.mean("y", missing=missing, floor=2.0)
        yield incr.conversion("y", missing=missing, method="exact")
        yield incr.quantile("y", 0.9, missing=missing)
    yield incr.retention("y", band=(1, 7))
    yield incr.custom("y", lambda treatment, control: {"estimate": 0.0})


@pytest.mark.parametrize(
    ("name", "past"), [*_odd_pilots()], ids=lambda one: one if isinstance(one, str) else ""
)
def test_every_metric_of_every_pilot_is_planned_or_refused_in_words(name, past):
    """No other exception, no warning, no number that is none, and no summary where there is none."""
    asks = (
        partial(incr.sample_size, lift=0.1),
        partial(incr.power, lift=0.1, n_control=400),
        partial(incr.mde, n_control=400),
    )
    planned = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for metric in _every_option():
            for given in ({}, {"arm": "arm", "control": "c"}):
                try:
                    baseline = Baseline.from_data(past, metric, **given)
                except IncrementError as refused:
                    assert not re.search(r"\bnan\b|a summary holds", str(refused)), metric
                    continue
                for ask in asks[len(given) and 1 : len(given) or 3]:  # in arms, the power alone
                    try:
                        plan = ask(baseline, incr.Spec(metrics=[metric]))
                    except IncrementError as refused:
                        assert not re.search(r"\bnan\b", str(refused)), metric
                    else:
                        told = f"{baseline} {plan} {[note.details for note in plan.notes]}"
                        assert not re.search(r"\b(nan|inf)\b", told), metric
                        planned += 1
    assert planned or name in ("one value", "zeros", "one known", "around zero")


def test_a_baseline_knows_how_skewed_its_values_are():
    rng = np.random.default_rng(8)
    x, noise = rng.normal(size=4000), rng.exponential(size=4000)
    past = pl.DataFrame({"y": 20.0 + 5.0 * x + noise, "w": np.ones(4000), "x": x})
    plain, gained = (Baseline.from_data(past, incr.mean("y", covariate=one)) for one in (None, "x"))
    assert plain.skewness == pytest.approx(stats.skew(past["y"].to_numpy()), abs=1e-6)
    slope, start = np.polyfit(x, past["y"].to_numpy(), 1)
    assert gained.skewness == pytest.approx(
        stats.skew(past["y"].to_numpy() - start - slope * x), abs=1e-6
    )
    ratio = Baseline.from_data(past, incr.ratio("y", "w"))
    assert ratio.skewness == pytest.approx(plain.skewness)
    assert replace(SPEND, skewness=2) == Baseline.mean(20.0, 20.0, skewness=2.0)


@pytest.mark.integration
@pytest.mark.parametrize("given", [{}, {"arm": "arm", "control": "c"}], ids=["alone", "in arms"])
@pytest.mark.parametrize("covariate", [None, "x", "gappy"])
@pytest.mark.parametrize(
    "make",
    [
        partial(incr.mean, "y"),
        partial(incr.mean, "y", cap=1e5 + 4.0),
        partial(incr.ratio, "y", "w"),
    ],
)
def test_a_large_pilot_in_a_warehouse_tells_how_skewed_it_is(make, covariate, given, monkeypatch):
    """Its values stay there; the sums say it, also where all values lie far from 0."""
    rng = np.random.default_rng(12)
    x, noise = rng.normal(size=600), rng.exponential(3.0, 600)
    past = pl.DataFrame(
        {
            "arm": ["c", "t", "c"] * 200,
            "x": 1e6 + x,
            "gappy": pl.Series([None if at % 7 == 0 else one for at, one in enumerate(x)]),
            "w": 1.0 + rng.integers(0, 3, 600),
            "y": np.where(np.arange(600) % 9 == 0, 0.0, 1e5 + 2.0 * x + noise),
        }
    )
    filled = {"covariate_missing": "mean"} if covariate == "gappy" else {}
    metric = make(covariate=covariate, **filled)
    expected = Baseline.from_data(past, metric, **given)
    stored = connect().create_table("past", past.to_arrow())
    with monkeypatch.context() as patch:
        patch.setattr(pilot_module, "MOST_FETCHED", 20)
        patch.setattr(pilot_module, "_pilot_table", None)  # no value is fetched
        read = Baseline.from_data(stored, metric, **given)
    assert read.skewness == pytest.approx(expected.skewness, abs=1e-9, rel=1e-9)
    assert read.rho == pytest.approx(expected.rho)


@pytest.mark.integration
@pytest.mark.parametrize("size", [1e120, 1e-120])
def test_a_skewness_that_no_float_holds_is_not_known(size, monkeypatch):
    past = pl.DataFrame({"y": size * (1.0 + np.arange(50) % 7)})
    monkeypatch.setattr(pilot_module, "MOST_FETCHED", 20)
    stored = connect().create_table("past", past.to_arrow())
    assert Baseline.from_data(stored, incr.mean("y")).skewness is None


@pytest.mark.integration
def test_looks_at_unequal_arms_are_planned_alike_from_a_large_table(monkeypatch):
    values = np.random.default_rng(5).lognormal(3.0, 1.2, 400)
    past = pl.DataFrame({"y": values})
    stored = connect().create_table("past", past.to_arrow())
    spec = incr.Spec(
        control="control",
        metrics=[incr.mean("y")],
        sequential=incr.Sequential(method="asymptotic", looks=4),
        design=incr.Randomized(allocation={"control": 0.9, "treatment": 0.1}),
    )
    fetched = incr.sample_size(Baseline.from_data(stored, incr.mean("y")), spec, lift=0.1)
    monkeypatch.setattr(pilot_module, "MOST_FETCHED", 20)
    summed = incr.sample_size(Baseline.from_data(stored, incr.mean("y")), spec, lift=0.1)
    assert summed.n_total == fetched.n_total
    assert "skewness_unknown" not in [note.code for note in summed.notes]


@pytest.mark.parametrize("baseline", [SPEND, Baseline.conversion(0.1)], ids=["mean", "rate"])
def test_an_arm_that_the_shares_give_has_the_limit_of_one_that_is_typed(baseline):
    most = 10**12
    shares = {"control": 0.01, "treatment": 0.99}
    turned = {"control": 0.99, "treatment": 0.01}
    metric = incr.conversion("y") if baseline.kind == "conversion" else incr.mean("y")
    design = incr.Randomized(allocation={"control": 0.2, "a": 0.2, "b": 0.6})
    three = incr.Spec(metrics=[metric], control="control", design=design)
    beyond = [
        ({"n_control": most}, {"allocation": shares}, "n_control"),
        ({"n_treatment": most}, {"allocation": turned}, "n_treatment"),
        ({"n_control": most // 2}, {"spec": three}, "n_control"),
        ({"n_control": most // 9, "n_treatment": most // 2}, {"spec": three}, "n_treatment"),
    ]
    for sizes, options, field in beyond:
        for ask in (partial(incr.power, lift=1e-6), incr.mde):
            with pytest.raises(OutOfRange) as refused:
                ask(baseline, **sizes, **options)
            assert (refused.value.code, refused.value.field) == ("out_of_range", field)
            within = int(re.search(r"\d+", refused.value.route)[0])
            served = ask(baseline, **{**sizes, field: within}, **options)
            assert served.n_total > most
    assert incr.power(baseline, lift=1e-6, n_control=most).n_treatment == most
    # A size keeps to it in every arm.
    lift = incr.mde(baseline, three, n_control=most // 3, power=0.8).lift * 0.9
    with pytest.raises(OutOfRange):
        incr.sample_size(baseline, three, lift=lift)


def test_a_power_is_the_same_however_few_chances_are_held_at_once(monkeypatch):
    spec = incr.Spec(metrics=[incr.conversion("y", method="exact")])
    ask = partial(incr.power, Baseline.conversion(0.1), spec, lift=0.2, n_control=3000)
    whole = ask().power
    monkeypatch.setattr(exact_power, "AT_ONCE", 1)
    assert ask().power == pytest.approx(whole, rel=1e-12)


def test_values_far_from_zero_are_as_skewed_as_near_it():
    near = np.random.default_rng(6).integers(0, 200, 301) ** 2 / 2.0**20  # exact where it is moved
    both = [
        Baseline.from_data(pl.DataFrame({"y": near + away}), incr.mean("y")).skewness
        for away in (1.0, 2.0**24)
    ]
    assert both[0] == pytest.approx(both[1], abs=1e-9)


def test_a_skewness_that_is_not_known_or_not_used_is_none_or_refused():
    past = pl.DataFrame({"y": [0.0, 1.0] * 30, "g": np.arange(60) // 4})
    assert SPEND.skewness is None
    assert Baseline.from_data(past, incr.conversion("y")).skewness is None
    clusters = incr.Randomized(cluster="g")
    assert Baseline.from_data(past, incr.mean("y"), design=clusters).skewness is None
    for typed in (
        lambda: Baseline.conversion(0.1, skewness=2.0),
        lambda: Baseline.mean(20.0, 20.0, cluster_size=5.0, icc=0.1, skewness=2.0),
        lambda: Baseline.mean(20.0, 20.0, skewness=math.nan),
    ):
        with pytest.raises(IncrementError) as refused:
            typed()
        assert refused.value.field == "skewness"


def test_covariates_in_another_order_are_the_same_metric():
    past = _known_before()
    baseline = Baseline.from_data(past, incr.mean("y", covariate=["one", "two"]))
    spec = incr.Spec(metrics=[incr.mean("y", covariate=["two", "one"])])
    assert incr.sample_size(baseline, spec, lift=0.05).n_control > 0


def test_a_covariate_of_noise_gains_nothing():
    rng = np.random.default_rng(12)
    gains = []
    for _ in range(200):
        table = pl.DataFrame({"y": rng.normal(20.0, 5.0, 12), "x": rng.normal(size=12)})
        gains.append(Baseline.from_data(table, incr.mean("y", covariate="x")).rho ** 2)
    assert np.median(gains) == 0.0 and np.mean(gains) < 0.08


def test_uptake_is_what_the_encouragement_adds():
    table = pl.DataFrame(
        {
            "arm": ["c"] * 10 + ["t"] * 20,
            "took": [1] * 2 + [0] * 8 + [1] * 14 + [0] * 6,
            "y": [1.0, 2.0] * 15,
        }
    )
    design = incr.Encouragement(uptake="took")
    found = Baseline.from_data(table, incr.mean("y"), arm="arm", control="c", design=design)
    assert found.uptake == pytest.approx(0.5)


# Refusals

RATE = Baseline.conversion(0.8)
LATER = incr.long_term(incr.surrogate.scored("y", outcome="later"))
FITTED = {"outcome": "y", "short_term": ["g"]}
TABLE = pl.DataFrame(
    {
        "y": [1.0, 2.0, 4.0] * 4,
        "same": [1.0] * 12,
        "g": range(12),
        "x": [2.0, 4.0, 8.0] * 4,
    }
)
SPEC = incr.Spec(
    metrics=[
        incr.mean("y"),
        incr.mean("z", margin_diff=1.0, better="higher"),
        incr.mean("p", margin_diff=25.0, better="higher", prior=incr.bayes.Normal(0, 0.05)),
    ]
)
STORES = incr.Randomized(cluster="g")


def ratio(**given):
    names = ("numerator_mean", "denominator_mean", "numerator_sd", "denominator_sd")
    return Baseline.ratio(**dict.fromkeys(names, 1.0) | {"correlation": 0.0} | given)


def size(baseline=SPEND, *spec, lift=0.05, **options):
    return incr.sample_size(baseline, *spec, lift=lift, **options)


@pytest.mark.parametrize(
    ("call", "error", "field", "route"),
    [
        (lambda: Baseline.mean(-1.0, 1.0), OutOfRange, "mean", "mean="),
        (lambda: Baseline.mean(1.0, 0.0), OutOfRange, "sd", "sd="),
        (lambda: Baseline.conversion(1.0), OutOfRange, "rate", "rate="),
        (lambda: ratio(denominator_mean=0.0), OutOfRange, "denominator_mean", "="),
        (lambda: ratio(correlation=1.0), OutOfRange, "correlation", "below 1"),
        (lambda: Baseline.mean(1.0, 1.0, rho=1.0), OutOfRange, "rho", "below 1"),
        (lambda: Baseline.mean(1.0, 1.0, uptake=0.0), OutOfRange, "uptake", "above 0"),
        (lambda: Baseline.mean(1.0, 1.0, icc=0.1), InvalidArgument, "cluster_size", "without icc="),
        (lambda: replace(CLUSTERS, rho=0.5), Unsupported, "rho", "without rho="),
        (lambda: replace(CLUSTERS, eligible=0.5), Unsupported, "eligible", "from_data"),
        (lambda: Baseline.mean(1.0, 1.0, sigma=2.0), InvalidArgument, "sigma", "without sigma="),
        (lambda: size(lift=-1.0), OutOfRange, "lift", "above -1"),
        (lambda: size(lift=0.0), InvalidArgument, "lift", "other than 0"),
        (lambda: size(alternative="less"), InvalidArgument, "lift", "below 0"),
        (lambda: size(RATE, lift=0.2500001), OutOfRange, "lift", "at most 0.25"),
        (lambda: size(lift=None), InvalidArgument, "lift", "lift="),
        (lambda: size(diff=2.0), InvalidArgument, "lift", "without diff="),
        (lambda: size(lift=None, diff=-20.0), OutOfRange, "diff", "above -20"),
        (lambda: size(allocation={"a": 1, "b": 1}), InvalidArgument, "allocation", "'control'"),
        (lambda: size(SPEND, SPEC), InvalidArgument, "metric", "'y'"),
        (lambda: size(SPEND, SPEC, metric="q"), InvalidArgument, "metric", "'y'"),
        (
            lambda: size(SPEND, SPEC, metric="z", lift=None, diff=-2.0),
            InvalidArgument,
            "diff",
            "above -1",
        ),
        # Its margin is above the average too, and `incr.power` would refuse the prior.
        (lambda: incr.mde(SPEND, SPEC, metric="p", n_total=80), Unsupported, "prior", "without"),
        (
            lambda: size(replace(SPEND, uptake=0.5), SPEC, metric="z"),
            Unsupported,
            "uptake",
            "without uptake=",
        ),
        (
            lambda: size(
                Baseline.mean(1e-5, 1.0),
                incr.Spec(metrics=[incr.mean("y", better="higher", margin_diff=1e305)]),
            ),
            OutOfRange,
            "margin_diff",
            "smaller loss",
        ),
        (lambda: size(replace(SPEND, rho=0.5), SPEC, metric="y"), InvalidArgument, "rho", "covar"),
        (lambda: size(CLUSTERS, SPEC, metric="y"), InvalidArgument, "cluster_size", "Randomized"),
        (lambda: size(SPEND, SPEC.replace(by="k"), metric="y"), Unsupported, "by", "replace(by="),
        (lambda: size(cycles=4), Unsupported, "cycles", "n_control="),
        (lambda: incr.power(SPEND, lift=0.1), InvalidArgument, "n_control", "n_total="),
        (lambda: incr.mde(SPEND, n_total=3), OutOfRange, "n_total", "n_total="),
        (lambda: incr.mde(SPEND, n_total=90, n_control=9), InvalidArgument, "n_total", "without"),
        (lambda: incr.power(SPEND, lift=0.1, n_control=1), OutOfRange, "n_control", "n_control=2"),
        (
            lambda: Baseline.from_data(
                pl.DataFrame({"y": [1.0, 2.0]}),
                incr.mean("y"),
                design=incr.Randomized(allocation={"a": 1, "b": 1}),
            ),
            InvalidArgument,
            "arm",
            "and control=",
        ),
        (lambda: incr.power(CLUSTERS, lift=0.1, n_control=9), InvalidData, "n_control", "clusters"),
        (  # a row for each user, which does not say on which day they took up
            lambda: Baseline.from_data(
                UPTAKE_DAILY.unique("user_id"),
                incr.mean("spent"),
                arm="arm",
                control="c",
                design=incr.Encouragement(uptake="took", uptake_days=3),
            ),
            InvalidArgument,
            "date",
            "without uptake_days=",
        ),
        (
            lambda: Baseline.from_data(
                NO_CONTROL_YET, incr.quantile("spent", 0.5), arm="arm", control="c", **DAYS
            ),
            OutOfRange,
            "data",
            "data=",
        ),
        (
            lambda: incr.sample_size(
                Baseline.from_data(DAILY.unique("user_id"), incr.mean("spent"), unit="user_id"),
                incr.Spec(
                    metrics=[incr.mean("spent", days=3)],
                    arm="arm",
                    control="all",
                    unit="user_id",
                    date="day",
                    exposed="entered",
                ),
                lift=0.1,
            ),
            InvalidArgument,
            "baseline",
            "date=",
        ),
        (lambda: incr.mde(RATE, n_control=8), OutOfRange, "power", "larger n_control="),
        (lambda: incr.mde(SPEND, n_control=50, power=0.05), OutOfRange, "power", "above 0.05"),
        (lambda: Baseline.from_data(TABLE, incr.mean("same")), OutOfRange, "data", "incr.Basel"),
        (lambda: Baseline.from_data(TABLE[:9], incr.mean("y")), OutOfRange, "data", "incr.Basel"),
        (lambda: Baseline.mean(1e200, 1e200), OutOfRange, "sd", "power of ten"),
        (lambda: size(lift=2e6), OutOfRange, "lift", "at most"),
        (lambda: size(lift=1e-9), OutOfRange, "lift", "further"),
        (
            lambda: size(replace(SPEND, absorbed=0.5), SPEC, metric="y"),
            InvalidArgument,
            "absorbed",
            "without absorbed=",
        ),
        (
            lambda: Baseline.from_data(TABLE, incr.mean("y", covariate="same")),
            OutOfRange,
            "covariate",
            "typed",
        ),
        (
            lambda: Baseline.from_data(TABLE, incr.mean("y", covariate="x")),
            OutOfRange,
            "covariate",
            "typed",
        ),
        (
            lambda: Baseline.from_data(TABLE, incr.mean("y"), design=STORES),
            OutOfRange,
            "cluster",
            "typed",
        ),
        (
            lambda: Baseline.from_data(TABLE, incr.long_term(incr.surrogate.fit(TABLE, **FITTED))),
            Unsupported,
            "feature",
            "incr.mean('g')",
        ),
        # A column scored elsewhere is the prediction itself, which is no short-term metric.
        (
            lambda: Baseline.from_data(TABLE, LATER),
            Unsupported,
            "feature",
            "incr.mean('<a short-term column>')",
        ),
        (
            lambda: size(Baseline.from_data(TABLE, incr.mean("y")), incr.Spec(metrics=[LATER])),
            Unsupported,
            "feature",
            "incr.mean('<a short-term column>')",
        ),
    ],
)
def test_refusals_name_the_field_and_a_way_on(call, error, field, route):
    with pytest.raises(error) as raised_:
        call()
    copy = pickle.loads(pickle.dumps(raised_.value))
    assert (type(copy), copy.field, copy.route) == (error, field, raised_.value.route)
    assert route in copy.route


@pytest.mark.parametrize(
    ("rate", "better", "field", "most"),
    [
        (0.0123456789, "higher", "margin_diff", 0.0123456),  # the rate, as none falls below 0
        (0.8123454321, "lower", "margin_diff", 0.187654),  # 1 less the rate, as none is above 1
        (0.8000001, "lower", "margin_lift", 0.249999),  # 1 over the rate, less 1
    ],
)
def test_the_margin_that_a_refusal_names_for_a_rate_is_accepted(rate, better, field, most):
    def plan(margin):
        metric = incr.conversion("y", covariate="x", better=better, **{field: margin})
        return incr.sample_size(Baseline.conversion(rate, rho=0.5), incr.Spec(metrics=[metric]))

    with pytest.raises(OutOfRange) as raised_:
        plan(0.5)
    assert raised_.value.field == field and f"{field}=<at most {most}>" in raised_.value.route
    assert getattr(plan(most), field) == most


def test_a_metric_with_a_margin_is_planned_for_no_effect_unless_one_is_given():
    guard = incr.mean("a", better="higher", margin_lift=0.05)
    spec, sizes = incr.Spec(metrics=[guard, incr.mean("b")]), {"n_control": 900}
    for solve, given in ((incr.sample_size, {}), (incr.power, sizes)):
        plan = solve(SPEND, spec, metric="a", **given)
        assert plan == solve(SPEND, spec, metric="a", lift=0.0, **given)
        assert "lift=0.0 (no true effect), margin_lift=0.05" in repr(plan)
        with pytest.raises(incr.InvalidArgument) as raised_:
            solve(SPEND, spec, metric="b", **given)
        assert (raised_.value.code, raised_.value.field) == ("missing_option", "lift")


COST = incr.mean("cost", role="guardrail", better="lower", margin_diff=5.0)
KEPT = incr.mean("cost", role="guardrail", better="higher", margin_diff=5.0)
ADJUSTED = incr.mean("cost", covariate="before", role="guardrail", better="lower", margin_diff=5.0)
PER_ORDER = incr.ratio(
    "paid", "orders", name="cost", role="guardrail", better="lower", margin_diff=0.5
)
SHARE = incr.conversion(
    "cost", covariate="before", role="guardrail", better="lower", margin_diff=0.02
)


@pytest.mark.parametrize(
    ("baseline", "metric", "options", "diff", "spread"),
    [
        (Baseline.mean(20, 20), COST, {}, 0.0, 1.0),
        (Baseline.mean(20, 20), COST, {"allocation": {"control": 9, "treatment": 1}}, 0.0, 1.0),
        (Baseline.mean(20, 20), COST, {"diff": 2.5}, 2.5, 22.5 / 20),  # an increase multiplies
        (Baseline.mean(20, 20), KEPT, {"diff": -2.5}, -2.5, 1.0),  # a decrease keeps the spread
        (Baseline.mean(20, 20, rho=0.6), ADJUSTED, {}, 0.0, 1.0),
        (Baseline.mean(20, 2), COST, {}, 0.0, 1.0),  # a few units an arm
        (Baseline.mean(20, 20, eligible=0.5), COST, {}, 0.0, 1.0),
        (RATIO, PER_ORDER, {}, 0.0, 1.0),
        # Whole clusters: Welch's degrees of freedom are over them.
        (Baseline.mean(20, 20, cluster_size=50, icc=0.05), COST, {}, 0.0, 1.0),
        # A rate planned by its estimate: treatment's spread is that of its own rate, 0.21.
        (
            Baseline.conversion(0.2, rho=0.5),
            SHARE,
            {"diff": 0.01},
            0.01,
            math.sqrt(0.21 * 0.79 / (0.2 * 0.8)),
        ),
    ],
)
def test_a_margin_on_the_difference_is_sized_for_the_test_of_the_difference(
    baseline, metric, options, diff, spread
):
    design = incr.Randomized(cluster="store" if baseline.cluster_size else None)
    plan_of = incr.Spec(control="control", arm="variant", design=design, metrics=[metric])
    asked = {"metric": "cost", **options}
    plan = incr.sample_size(baseline, plan_of, **asked)
    clusters = baseline.cluster_size and (plan.clusters_treatment, plan.clusters_control)
    margin, v = metric.margin_diff, baseline.effective_variance
    counted = [n * baseline.eligible for n in (plan.n_treatment, plan.n_control)]
    gap = margin + (diff if metric.better == "higher" else -diff)
    terms = v * spread**2 / counted[0], v / counted[1]
    expected = welch_by_hand(gap, *terms, *(clusters or counted), 0.05)
    assert plan.power == pytest.approx(expected, abs=1e-6)
    assert (plan.margin_diff, plan.margin_lift) == (margin, None)
    assert plan.diff == pytest.approx(diff, abs=1e-12)
    fewer = incr.power(baseline, plan_of, **asked, n_treatment=plan.n_treatment - 1)
    assert plan.power >= 0.8 > fewer.power
    sizes = {"n_control": plan.n_control, "n_treatment": plan.n_treatment}
    smallest = incr.mde(baseline, plan_of, metric="cost", **sizes, power=plan.power)
    assert smallest.lift == pytest.approx(plan.lift, abs=1e-6)


@pytest.mark.parametrize(
    ("baseline", "metric"),
    [
        (SPEND, replace(COST, margin_diff=25.0)),
        (SPEND, replace(KEPT, margin_diff=25.0)),
        (RATIO, replace(PER_ORDER, better="higher", margin_diff=3.0)),
    ],
)
def test_a_margin_above_the_average_has_a_power_and_no_smallest_effect(baseline, metric):
    plan_of = incr.Spec(control="control", arm="variant", metrics=[metric])
    with pytest.raises(Unsupported) as refused:
        incr.mde(baseline, plan_of, n_control=40)
    assert refused.value.field == "margin_diff"
    term = baseline.effective_variance / 40
    expected = welch_by_hand(metric.margin_diff, term, term, 40, 40, 0.05)
    assert incr.power(baseline, plan_of, n_control=40).power == pytest.approx(expected, abs=1e-6)


def test_three_units_an_arm_are_planned_as_welchs_test_does():
    """4,000,000 simulated tests rejected in 0.7436. One Student's t says 0.805, the Normal 0.922."""
    plan_of = incr.Spec(control="control", arm="variant", metrics=[COST])
    plan = incr.power(Baseline.mean(20, 2), plan_of, metric="cost", n_control=3, n_treatment=3)
    assert plan.power == pytest.approx(0.7436, abs=0.002)


def test_a_plan_prints_its_units_first_and_no_line_too_long_to_read():
    shares = {f"a treatment arm with a long name {at}": 1 for at in range(4)}
    spec = incr.Spec(
        control="c",
        design=incr.Randomized(allocation={"c": 1, **shares}),
        metrics=[incr.mean("a", role="primary")],
    )
    plan = incr.sample_size(SPEND, spec, lift=0.05)
    lines = repr(plan).splitlines()
    assert lines[0].startswith(f"Plan(n_total={plan.n_total}, n_control={plan.n_control}")
    assert max(map(len, lines)) <= 100 and len(lines) > 2
    said = " ".join(line.strip() for line in lines)
    assert f"other_arms={plan.other_arms}" in said and said.endswith("alternative='two-sided')")


def test_a_rate_may_reach_one_and_a_plan_prints_what_it_is_for():
    assert size(RATE, lift=0.25).power >= 0.8
    text = repr(incr.power(SPEND, lift=0.02, n_control=25_000))
    assert text == (
        "Plan(n_total=50000, n_control=25000, n_treatment=25000, lift=0.02 (+2%), power=0.6003, alpha=0.05,\n"
        "     alternative='two-sided')"
    )
    assert "lift=5.0 (+500%)" in repr(size(lift=5))  # typed for 5%
    assert isinstance(size(), Plan)


def test_an_effect_can_be_given_in_the_metrics_units():
    assert incr.sample_size(SPEND, diff=-1.0) == incr.sample_size(SPEND, lift=-0.05)
    assert incr.power(SPEND, diff=0.5, n_control=900) == incr.power(
        SPEND, lift=0.025, n_control=900
    )
    for percent in range(1, 100):  # up to a rate of 1 exactly, however the quotient rounds
        rate = Baseline.conversion(percent / 100)
        assert incr.power(rate, diff=(100 - percent) / 100, n_control=30).power <= 1.0


def test_a_baseline_prints_what_a_user_would_type():
    assert repr(Baseline.mean(16.692, 16.97, rho=0.5)) == "Baseline(mean=16.692, sd=16.97, rho=0.5)"
    assert repr(Baseline.conversion(0.0012)) == "Baseline(rate=0.0012)"
    assert "icc=0.1, cluster_size_cv=0.5" in repr(CLUSTERS)
    past = Baseline.from_data(pl.DataFrame({"won": [0, 1, 0, 0] * 5}), incr.conversion("won"))
    assert repr(past) == "Baseline(rate=0.25, pilot_units=20)"  # a rate is planned as it is
