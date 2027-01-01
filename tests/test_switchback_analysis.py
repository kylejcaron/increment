"""Switchbacks through ``incr.analyze``: each rule against a plain computation, and what must not
matter: the order of the rows, the library or the warehouse they come from, a common offset."""

import copy
import datetime as datetime_module
import functools
import itertools
import math
import pickle
import subprocess
import sys
import warnings
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import ibis
import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy import stats

import increment as incr
from increment.cells import Key, Test
from increment.switchback import Coin, FixedCount, Paired, Schedule, check, draw, redraw
from increment.switchback.api import panel_of
from increment.switchback.estimate import estimate
from increment.switchback.row import cut

from .warehouse_support import connect


def plain(law, arms=("b",)):
    """A law as the enumerator reads it: its arms in name order, shared, the chance of control
    first, the periods each arm holds."""
    paired = isinstance(law, Paired)
    return {
        "arms": list(arms),
        "shared": law.shared,
        "probability": law.probability if paired else None,
        "treated": None if paired else dict(law.treated),
    }


def _options(law, row, code):
    """One draw's choices for the pair of `code` and control, with their exact chances."""
    if law["probability"] is not None:
        p = Fraction(str(law["probability"]))  # the chance as typed: 0.2 is 1/5
        return [((0, code), p), ((code, 0), 1 - p)]
    pair = [k for k, c in enumerate(row) if c in (0, code)]
    made = []
    for picked in itertools.combinations(pair, law["treated"][law["arms"][code - 1]]):
        new = np.array(row)
        new[pair] = 0
        new[list(picked)] = code
        made.append(tuple(new))
    return [(one, Fraction(1, len(made))) for one in made]


def _admitted(law, rows, code):
    """`rows` (schedules, draws, periods): which the law admits (method note §2.2)."""
    if law["probability"] is not None:
        first, n, p = (rows[..., 0] == 0).sum(-1), rows.shape[1], law["probability"]
        fine = np.array([stats.binomtest(k, n, p).pvalue >= 1e-6 for k in range(n + 1)])
        return fine[first] & (((first > 0) & (first < n)) if law["shared"] else True)
    treated, control, n = (rows == code).sum(1), (rows == 0).sum(1), rows.shape[1]
    single = [(k == 0) | (k == n) for k in (treated, control)]
    return ~((treated + control > 0) & (single[0] | single[1])).any(-1)


def every_schedule(law, seen, arm, draws=None, seed=0):
    """Every schedule of the pair, admitted, with its chance; or `draws` drawn, admitted."""
    code = law["arms"].index(arm) + 1
    held = seen[:1] if law["shared"] else seen
    per = [_options(law, row, code) for row in held.reshape(-1, seen.shape[-1])]
    if draws is None:
        combos = list(itertools.product(*per))
        rows = np.array([[one for one, _ in combo] for combo in combos])
        chance = np.array([math.prod(c for _, c in combo) for combo in combos], object)
    else:
        rng = np.random.default_rng(seed)
        picks = np.stack([rng.choice(len(o), draws, p=[float(c) for _, c in o]) for o in per], 1)
        rows = np.stack(
            [np.array([one for one, _ in o])[picks[:, d]] for d, o in enumerate(per)], 1
        )
        chance = np.ones(draws)
    keep = _admitted(law, rows, code)
    rows, chance = rows[keep], chance[keep]
    shaped = np.broadcast_to(rows.reshape(-1, *held.shape), (len(rows), *seen.shape))
    return shaped, chance / chance.sum()


def statistic(law, arms, seen, arm, y, tau, f=None):
    """The row's t at an effect tau on schedules `arms` (..., units, cycles, periods) of values
    `y` seen under `seen`: each period under control if the effect is tau, then the effect where
    the schedule treats (method note §2). With forecasts `f`, which no schedule moves, the t of
    the intercept of outcome on forecast contrasts and its jackknife error (§3.2)."""
    code = law["arms"].index(arm) + 1
    treated, control = arms == code, arms == 0

    def replicates(ys):
        if law["probability"] is not None:
            p = law["probability"]
            w = np.where(arms[..., 0] == 0, 1 / (2 * p), 1 / (2 * (1 - p)))
            d = w * ((ys * treated).sum(-1) - (ys * control).sum(-1))
        else:
            d = (ys * treated).sum(-1) / treated.sum(-1) - (ys * control).sum(-1) / control.sum(-1)
        return d.mean(-2) if law["shared"] else d.mean(-1)

    x = replicates(y - tau * (seen == code) + tau * (arms == code))
    off, se = x.mean(-1) - tau, x.std(-1, ddof=1) / math.sqrt(x.shape[-1])
    if f is not None:
        g, n = replicates(np.broadcast_to(f, arms.shape)), x.shape[-1]
        left = np.stack([_intercept(np.delete(x, i, -1), np.delete(g, i, -1)) for i in range(n)])
        off = _intercept(x, g) - tau
        se = np.sqrt((n - 1) / n * ((left - left.mean(0)) ** 2).sum(0))
    flat = se <= 1e-12 * np.maximum(1.0, np.abs(x).max(-1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(flat, np.where(np.abs(off) > 1e-9, np.sign(off) * np.inf, 0.0), off / se)


def _intercept(x, g):
    """The intercept of x on g with a slope, over the last axis."""
    gm, xm = g.mean(-1, keepdims=True), x.mean(-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):  # alike forecasts leave no intercept
        slope = ((g - gm) * (x - xm)).sum(-1) / ((g - gm) ** 2).sum(-1)
    return xm[..., 0] - slope * gm[..., 0]


def p_of(law, seen, arm, y, tau, side="two-sided", draws=None, f=None):
    """The chance, over the schedules, of a t at least as far out as the observed one."""
    t = float(statistic(law, seen[None], seen, arm, y, tau, f)[0])
    arms, chance = every_schedule(law, seen, arm, draws)
    other = statistic(law, arms, seen, arm, y, tau, f)
    if side == "two-sided":
        other, t = np.abs(other), abs(t)
    if side == "less":
        other, t = -other, -t
    # Ties within 1e-9 of t, and of 0 however small t is: rounding leaves a t of 1e-16. A forecast
    # fit without an intercept has no t, and counts as far out.
    far = other >= t if math.isinf(t) else other >= t - 1e-9 * max(1.0, abs(t))
    far |= np.isnan(other)
    return float(sum(chance[far]))  # exact where the schedules are listed: 1/20 reads 0.05


def both(law, seen, arm, y, tau, side="two-sided", draws=None, f=None):
    """The row's p-value: the larger of the schedules' and Student's t's of the replicates."""
    t = float(statistic(law, seen[None], seen, arm, y, tau, f)[0])
    df = seen.shape[1 if law["shared"] else 0] - (1 if f is None else 2)
    tails = {"two-sided": 2 * stats.t.sf(abs(t), df), "greater": stats.t.sf(t, df)}
    student = tails.get(side, stats.t.cdf(t, df))
    return max(p_of(law, seen, arm, y, tau, side, draws, f), student)


def coded(table, schedule):
    """The panel's kept period totals of `y`, and their arms as codes: (units, cycles, periods)."""
    law, totals = schedule.law, by_period(table, schedule.law, ["y"])
    names = ["a", *sorted(set(totals["arm"]) - {"a"})]
    totals = totals.sort("unit", "cycle", "period")
    shape = (len(schedule.units), totals["cycle"].max() + 1, law.periods)
    codes = np.array([names.index(one) for one in totals["arm"]]).reshape(shape)
    return totals["y"].to_numpy().reshape(shape), codes


ONE = {"washout": 0, "observe": 1}
WIDE = {"washout": 1, "observe": 3, "carryover": 1, "burnout": 1}
KEPT = {5: (2, 3)}  # by the steps of a period, the ones that count; where not named, all do
LAWS = {
    "paired": Paired(treatment="b", probability=0.6, shared=False, **WIDE),
    "paired shared": Paired(treatment="b", probability=0.5, shared=True, **WIDE),
    "fixed": FixedCount(periods=4, treated={"b": 1}, shared=False, **WIDE),
    "fixed shared": FixedCount(periods=3, treated={"b": 2}, shared=True, **WIDE),
    "fixed, two arms": FixedCount(periods=4, treated={"b": 1, "c": 2}, shared=False, **WIDE),
    "coin": Coin(probability={"b": 0.4}, shared=False, **WIDE),
    "coin shared": Coin(probability={"b": 0.5}, shared=True, **WIDE),
    "coin, two arms": Coin(probability={"b": 0.3, "c": 0.3}, shared=False, **WIDE),
}
METRICS = [
    incr.mean("y"),
    incr.conversion("event"),
    incr.ratio("y", "w"),
    incr.mean("y", covariate="forecast", name="adjusted"),
]
CLOCKS = {"forecast_at": date(2025, 1, 1), "assigned_at": date(2025, 1, 2)}


def scheduled(law, cycles=30, units=("n", "s", "e", "w")):
    return draw(law, units=list(units), cycles=cycles, seed=3, control="a")


def panel(schedule):
    """A row per unit, cycle, period and step; steps that must not count hold wild values."""
    law, rng = schedule.law, np.random.default_rng(5)
    steps = pl.DataFrame({"step": range(law.steps)}, schema={"step": pl.Int64})
    table = schedule.to_frame("polars")
    table = table.with_columns(forecast=pl.Series(rng.normal(10, 2, len(table)).round(3)))
    table = table.join(steps, how="cross")
    n, counts = len(table), pl.col("step").is_in(KEPT.get(law.steps, tuple(range(law.steps))))
    treated = pl.col("arm").ne("a").cast(pl.Float64)
    noise = pl.Series(rng.normal(0, 1, n).round(3))
    return table.with_columns(
        y=pl.when(counts).then(pl.col("forecast") + treated + noise).otherwise(1e6).round(3),
        w=pl.when(counts).then(pl.Series(rng.integers(2, 9, n))).otherwise(-1),
        event=pl.Series(rng.random(n) < 0.2) | ~counts,
        **{name: pl.lit(day) for name, day in CLOCKS.items()},
    )


def by_period(table, law, values):
    """Kept totals of each period, as plain floats."""
    kept = table.filter(pl.col("step").is_in(KEPT.get(law.steps, tuple(range(law.steps)))))
    keys = ["unit", "cycle", "period", "arm"]
    return kept.group_by(keys, maintain_order=True).agg(pl.col(values).sum())


def levels(table, schedule, value, arm):
    """Each unit's, or each block's, treated and control level: the estimators' raw material."""
    law, grain = schedule.law, "cycle" if schedule.law.shared else "unit"
    rows = []
    for _, one in by_period(table, law, [value]).group_by(grain, maintain_order=True):
        weights = dict.fromkeys(("a", arm), 1.0 / one.filter(arm="a").height)
        weights[arm] = 1.0 / one.filter(arm=arm).height
        if law.name == "paired":  # weighted by the inverse chance of the order of its cycle
            first = one.filter(period=0).select("unit", "cycle", first=pl.col("arm"))
            one = one.join(first, on=["unit", "cycle"])
            p, cycles = law.probability, len(first)
            weight = pl.when(first="a").then(1 / (2 * p)).otherwise(1 / (2 * (1 - p))) / cycles
            one = one.with_columns(pl.col(value) * weight)
            weights = {"a": 1.0, arm: 1.0}
        rows.append([one.filter(arm=label)[value].sum() * weights[label] for label in (arm, "a")])
    return np.array(rows).T


def paired(firsts, values, probability=0.5):
    """A table of paired cycles, control first where `firsts` says so, by unit or by unit and
    cycle; and its schedule."""
    firsts = np.reshape(firsts, (len(firsts), -1)).astype(int)
    rows = [
        (f"u{u}", c, p, ("ba", "ab")[first][p])
        for (u, c), first in np.ndenumerate(firsts)
        for p in (0, 1)
    ]
    log = pl.DataFrame(rows, schema=["unit", "cycle", "period", "arm"], orient="row")
    units, cycles = firsts.shape
    law = Paired(probability=probability, shared=False, **ONE)
    design = Schedule(law, log, units=[f"u{u}" for u in range(units)], cycles=cycles, control="a")
    return design, log.with_columns(step=0, y=pl.Series(values, dtype=pl.Float64))


def four_by_two(values, probability=0.5):
    return paired(np.ones((4, 2)), values, probability)


SMALL = {  # laws of at most 4,096 schedules: (law, units, cycles)
    "paired": (LAWS["paired"], "nsew", 3),
    "paired shared": (LAWS["paired shared"], "nse", 12),
    "fixed": (LAWS["fixed"], "nse", 2),
    "fixed shared": (LAWS["fixed shared"], "nse", 7),
    "fixed, two arms": (LAWS["fixed, two arms"], "nse", 2),
    "fixed, three arms": (
        FixedCount(periods=4, treated={"b": 1, "c": 1, "d": 1}, shared=False, **WIDE),
        "nse",
        3,
    ),
    "paired, uneven, one cycle": (
        Paired(treatment="b", probability=0.8, shared=False, **WIDE),
        "abcdefgh",
        1,
    ),
}


@pytest.mark.parametrize("name", SMALL)
def test_units_or_blocks_are_compared_with_every_schedule_their_law_can_draw(name):
    law, units, cycles = SMALL[name]
    schedule = scheduled(law, cycles=cycles, units=units)
    table = panel(schedule)
    y, seen = coded(table, schedule)
    arms = sorted(getattr(law, "treated", {"b": 1}))
    for row in incr.analyze(table, design=schedule, metrics=METRICS[:1]).rows:
        want = plain(law, arms)
        assert row.p_value == pytest.approx(both(want, seen, row.arm, y, 0.0), rel=1e-9)
        assert row.method == f"switchback_{'block' if law.shared else 'unit'}_schedule"
        if (name, row.arm) in NO_END:
            assert (row.diff_lower, row.diff_upper, row.reason) == (None, None, "too_few_schedules")
            continue
        for end, outward in ((row.diff_lower, -1), (row.diff_upper, 1)):
            step = 1e-6 * row.se
            assert both(want, seen, row.arm, y, end - outward * step) >= 0.05
            assert both(want, seen, row.arm, y, end + outward * step) < 0.05
        code = arms.index(row.arm) + 1
        pair = (seen == 0) | (seen == code)
        mean_all, share = y[pair].mean(), (seen == code)[pair].mean()

        def level(effect, mean_all=mean_all, share=share):
            return mean_all - effect * share

        assert row.control == pytest.approx(level(row.diff), rel=1e-12)
        assert row.lift == pytest.approx(row.diff / level(row.diff), rel=1e-12)
        assert row.lift_lower == pytest.approx(row.diff_lower / level(row.diff_lower), rel=1e-12)
        assert row.lift_upper == pytest.approx(row.diff_upper / level(row.diff_upper), rel=1e-12)


NO_END = {("fixed, two arms", "b")}  # 24 admitted schedules, each tied with its mirror: 2/24


@pytest.mark.parametrize(("name", "margin"), [("paired", None), ("fixed", None), ("paired", 0.5)])
def test_a_forecast_is_compared_with_every_schedule_its_law_can_draw(name, margin):
    """The forecasts are fixed by the schedule that ran; a redraw moves the outcome's treated
    windows and which windows each contrast compares."""
    law, units, cycles = SMALL[name]
    schedule = scheduled(law, cycles=cycles, units=units)
    table = panel(schedule)
    (y, seen), f = (
        coded(table, schedule),
        coded(table.with_columns(y=pl.col("forecast")), schedule)[0],
    )
    metric, null, side = METRICS[3], 0.0, "two-sided"
    if margin:
        metric = incr.mean(
            "y", covariate="forecast", role="guardrail", better="higher", margin_diff=margin
        )
        null, side = -margin, "greater"
    row = incr.analyze(table, design=schedule, metrics=[metric]).rows[0]
    assert row.p_value == pytest.approx(both(plain(law), seen, "b", y, null, side, f=f), rel=1e-9)
    if margin is None:
        for end, outward in ((row.diff_lower, -1), (row.diff_upper, 1)):
            step = 1e-6 * row.se
            assert both(plain(law), seen, "b", y, end - outward * step, f=f) >= 0.05
            assert both(plain(law), seen, "b", y, end + outward * step, f=f) < 0.05


def test_a_forecast_guardrail_of_eight_units_at_four_fifths_is_not_passed_on_the_t_alone():
    """Found by search: Student's t reads p = 0.015 at the margin, but the schedule that ran, seven
    units of eight control first, is one of the likeliest: the schedules give 0.8**7."""
    firsts = [1, 1, 1, 1, 1, 1, 0, 1]
    f = [12, 7, 11, 13, 13, 6, 14, 12, 11, 6, 14, 8, 14, 7, 5, 13]
    design, table = paired(firsts, [12, 7, 13, 16, 11, 8, 16, 14, 12, 7, 14, 8, 13, 6, 6, 16], 0.8)
    table = table.with_columns(forecast=pl.Series(f, dtype=pl.Float64), **CLOCKS)
    guard = incr.mean("y", covariate="forecast", role="guardrail", better="higher", margin_diff=0.5)
    row = incr.analyze(table, design=design, metrics=[guard]).rows[0]
    (y, seen), forecast = (
        coded(table, design),
        coded(table.with_columns(y=pl.col("forecast")), design)[0],
    )
    want = both(plain(design.law), seen, "b", y, -0.5, "greater", f=forecast)
    assert want == pytest.approx(0.8**7, rel=1e-12)
    assert (row.p_value, row.finding) == (pytest.approx(want, rel=1e-9), "inconclusive")


@pytest.mark.parametrize("better", ["lower", "higher"])
def test_a_redrawn_forecast_fit_without_an_intercept_is_as_far_out_as_any(better):
    """A store level plus one curve over the periods: every store's forecasts differ by the same 3
    between its periods, so a redraw with all 8 stores, or all but one, in one order leaves the
    forecast contrasts alike, and its fit no intercept. Those 2 + 16 of 256 schedules count on
    either side, so no p-value falls below 18/256, however far out the effect."""
    firsts = [1, 0, 1, 0, 1, 1, 0, 0]
    forecast = np.repeat(np.arange(8.0), 2) + np.tile([0.0, 3.0], 8)
    treated = np.array([("ba", "ab")[k][p] == "b" for k in firsts for p in (0, 1)])
    effect = -20.0 if better == "lower" else 20.0  # far out on the side the guardrail tests
    design, table = paired(firsts, forecast + 10 + effect * treated + NOISE)
    table = table.with_columns(forecast=pl.Series(forecast), **CLOCKS)
    guard = incr.mean("y", covariate="forecast", role="guardrail", better=better, margin_diff=1.0)
    row = incr.analyze(table, design=design, metrics=[guard]).rows[0]
    assert row.p_value >= 18 / 256
    assert (row.diff_upper if better == "lower" else row.diff_lower) is None  # at any effect


def test_the_interval_of_a_forecast_counts_the_fits_without_an_intercept():
    """9 stores as above: 2 + 18 of 512 schedules leave no intercept, fewer than the level, so a
    one-sided interval has its end, and it counts them on its side."""
    firsts = np.arange(9) % 2
    forecast = np.repeat(np.arange(9.0), 2) + np.tile([0.0, 3.0], 9)
    treated = np.array([("ba", "ab")[k][p] == "b" for k in firsts for p in (0, 1)])
    noise = np.random.default_rng(3).normal(size=18)
    design, table = paired(firsts, forecast + 10 + 2.0 * treated + noise)
    table = table.with_columns(forecast=pl.Series(forecast), **CLOCKS)
    metric = incr.mean("y", covariate="forecast")
    row = incr.analyze(table, design=design, metrics=[metric], alternative="greater").rows[0]
    (y, seen), f = coded(table, design), coded(table.with_columns(y=pl.col("forecast")), design)[0]
    law, step = plain(design.law), 1e-6 * row.se
    assert row.p_value == pytest.approx(both(law, seen, "b", y, 0.0, "greater", f=f), rel=1e-9)
    assert both(law, seen, "b", y, row.diff_lower + step, "greater", f=f) >= 0.05
    assert both(law, seen, "b", y, row.diff_lower - step, "greater", f=f) < 0.05


def at_any_null(panels, measure):
    """The estimate of arm b, and its row under a test of any null."""
    law, size = panels.law, (None if panels.law.shared else len(panels.units), panels.cycles)
    draws = None if law.coin else functools.cache(functools.partial(redraw.draw, panels, "b"))
    found = estimate(panels, measure, "b", draws)
    return found, lambda test: cut(Key(measure.name, "b"), found, None, {}, law, size, test)


@pytest.mark.parametrize("name", ["fixed", "fixed shared", "paired shared"])
def test_a_null_at_the_estimate_reads_p_one(name):
    """A sum of 1,560 float chances passes 1, and a saved result then cannot be read; a t of 1e-16
    must tie with its like. The p-value is exact, then rounded once."""
    law, units, cycles = SMALL[name]
    schedule = scheduled(law, cycles=cycles, units=units)
    panels = panel_of(panel(schedule), schedule, METRICS[:1])
    found, row = at_any_null(panels, panels.measures[0])
    for z in (-1e-9, 0.0, 1e-9):
        test = Test(0.05, "two-sided", found.point + z * found.se, "diff", "alone")
        assert row(test).p_value == 1.0


def test_a_p_value_of_one_twentieth_does_not_reject_at_one_twentieth():
    """78 of 1,560 schedules: a sum of float chances reads 0.04999999999999999, below the level."""
    law, units, cycles = SMALL["fixed"]
    schedule = scheduled(law, cycles=cycles, units=units)
    table = panel(schedule)
    y, seen = coded(table, schedule)
    null = 12.396  # inside the stretch where the enumerator gives exactly 1/20
    assert p_of(plain(law), seen, "b", y, null) == 0.05
    panels = panel_of(table, schedule, METRICS[:1])
    row = at_any_null(panels, panels.measures[0])[1](Test(0.05, "two-sided", null, "diff", "alone"))
    assert (row.p_value, row.rejected) == (0.05, False)


def test_one_rare_event_leaves_the_t_interval_and_passes_no_guardrail():
    """One event in 72 windows, a treated one: removing any effect from the treated windows breaks
    the ties of the 71 zeros in line with the schedule that ran, so the schedules alone rule out
    every effect just below 0. Student's t of the six stores' contrasts still holds them."""
    firsts = np.arange(36).reshape(6, 6) % 2
    values = np.zeros(72)
    values[0 if firsts[0, 0] == 0 else 1] = 1.0  # the treated window of store 0's first cycle
    design, table = paired(firsts, values)
    guard = incr.mean("y", role="guardrail", better="higher", margin_diff=0.001, name="guard")
    rows = incr.analyze(table, design=design, metrics=[incr.mean("y"), guard]).rows
    contrasts = np.array([1.0, 0, 0, 0, 0, 0]) / 6  # store 0 has the event in one of six cycles
    se = contrasts.std(ddof=1) / math.sqrt(6)
    half = stats.t.ppf(0.975, 5) * se
    assert rows[0].diff_lower == pytest.approx(contrasts.mean() - half, rel=1e-9)
    assert rows[0].diff_upper >= contrasts.mean() + half * (1 - 1e-9)
    want = stats.t.sf((contrasts.mean() + 0.001) / se, 5)
    assert rows[1].p_value >= want * (1 - 1e-9)
    assert rows[1].finding == "inconclusive"


@pytest.mark.slow
def test_rare_events_with_an_effect_are_held_by_their_intervals():
    """6 stores of 6 cycles, 3% of windows with an event under control and 2% under treatment: the
    schedules alone held the truth in 79% of runs (method note §5), Student's t in 99.5%."""
    rng, held, runs = np.random.default_rng(3), 0, 0
    for _ in range(100):
        firsts = rng.integers(0, 2, (6, 6))
        arms = np.array([("ba", "ab")[f] for f in firsts.ravel()])
        treated = np.array([[one[p] == "b" for p in (0, 1)] for one in arms]).ravel()
        values = (rng.random(72) < np.where(treated, 0.02, 0.03)).astype(float)
        design, table = paired(firsts, values)
        row = incr.analyze(table, design=design, metrics=[incr.mean("y")]).rows[0]
        if row.diff_lower is None:
            continue
        runs += 1
        held += row.diff_lower <= -0.01 <= row.diff_upper
    assert runs > 70 and held / runs >= 0.95


@pytest.mark.parametrize(
    ("law", "units", "cycles", "arms"),
    [
        (FixedCount(periods=4, treated={"b": 1}, shared=False, **ONE), "ns", 2, "b"),
        (FixedCount(periods=4, treated={"b": 2}, shared=False, **ONE), "ns", 2, "b"),  # mirrors
        (FixedCount(periods=3, treated={"b": 2}, shared=False, **ONE), "ns", 2, "b"),
        (FixedCount(periods=3, treated={"b": 1}, shared=True, **ONE), "ns", 4, "b"),
        (FixedCount(periods=4, treated={"b": 1, "c": 2}, shared=False, **ONE), "ns", 2, "bc"),
    ],
)
def test_the_smallest_p_value_is_that_of_the_schedules_the_law_admits(law, units, cycles, arms):
    """Every admitted schedule is as likely as any other, and the most extreme data tie only the
    observed schedule with its mirror (the arm and control swapped), where the two hold as many
    periods: so the smallest p-value is 1 or 2 over the count the enumerator admits."""
    schedule = scheduled(law, cycles=cycles, units=units)
    seen = coded(panel(schedule), schedule)[1]
    panels = panel_of(panel(schedule), schedule, METRICS[:1])
    for arm in arms:
        count = len(every_schedule(plain(law, list(arms)), seen, arm)[1])
        mirror = law.periods - sum(law.treated.values()) == law.treated[arm]
        least = redraw.least(panels, arm)
        for side in ("two-sided", "greater", "less"):
            want = (2 if mirror and side == "two-sided" else 1) / count
            assert least[side] == pytest.approx(want, rel=1e-12)
            if len(arms) == 1:
                size = (None if law.shared else len(units), cycles)
                one = redraw.smallest_p(panels.law, arm, *size, side)
                assert one == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize("scale", [1e-200, 1e80])
def test_a_metric_of_any_size_is_tested_beside_any_other(scale):
    """No float holds every metric's own unit, so the pieces are taken over their largest term: a
    scale changes no t, a zero metric is not tested, and one cell of 1e-300 changes nothing."""
    law, units, cycles = SMALL["paired"]
    schedule = scheduled(law, cycles=cycles, units=units)
    first = (pl.col("unit") == "n") & (pl.col("cycle") == 0) & (pl.col("period") == 0)
    table = panel(schedule).with_columns(
        sized=pl.col("y") * scale,
        zeros=pl.lit(0.0),
        tiny=pl.when(first & (pl.col("step") == 2)).then(1e-300).otherwise(pl.col("y")),
    )
    metrics = [incr.mean("sized"), incr.mean("zeros"), incr.mean("tiny")]
    rows = incr.analyze(table, design=schedule, metrics=metrics).rows
    y, seen = coded(table, schedule)
    tiny, _ = coded(table.with_columns(y=pl.col("tiny")), schedule)
    assert rows[0].p_value == pytest.approx(both(plain(law), seen, "b", y, 0.0), rel=1e-9)
    assert (rows[1].reason, rows[1].p_value) == ("zero_variance", None)
    assert rows[2].p_value == pytest.approx(both(plain(law), seen, "b", tiny, 0.0), rel=1e-9)


def test_a_cycle_of_more_than_64_periods_keeps_the_t():
    """Control and the arm hold 70 periods a cycle, past a 64-bit mask: the row keeps Student's t of
    the unit means, as a ratio does, and draws no schedule. Expected values are the closed form."""
    law = FixedCount(periods=70, treated={"b": 3}, shared=False, **ONE)
    schedule = scheduled(law, cycles=30)
    table = panel(schedule)
    sums = {
        (unit, arm): total
        for unit, arm, total in table.group_by("unit", "arm").agg(pl.col("y").sum()).iter_rows()
    }
    units = sorted({unit for unit, _ in sums})
    effect = np.array([sums[u, "b"] / (3 * 30) - sums[u, "a"] / (67 * 30) for u in units])
    point, spread = effect.mean(), effect.std(ddof=1) / math.sqrt(len(units))
    p_value = 2 * stats.t.sf(abs(point / spread), len(units) - 1)
    half = stats.t.ppf(0.975, len(units) - 1) * spread
    row = incr.analyze(table, design=schedule, metrics=[incr.mean("y")]).rows[0]
    assert row.diff == pytest.approx(point, rel=1e-9)
    assert (row.p_value, row.diff_lower, row.diff_upper) == pytest.approx(
        (p_value, point - half, point + half), rel=1e-9
    )
    assert (row.finding, row.method) == ("higher", "switchback_unit_t")


def test_a_cycle_of_64_periods_treats_every_position_in_some_schedule():
    """A mask holds 64 bits, so each of the 64 periods is treated in some drawn schedule, the last
    one too: the bit of position 63 is not dropped."""
    law = FixedCount(periods=64, treated={"b": 32}, shared=False, **ONE)
    schedule = scheduled(law, cycles=3)
    data = panel_of(panel(schedule), schedule, METRICS[:1])
    draws = redraw.draw(data, "b")
    assert (np.bitwise_or.reduce(draws.picks) == 2**64 - 1).all()
    # Read back as the exact recheck reads a schedule, the last position is treated too.
    last = [redraw._schedule(data.law, "b", draws, i)[:, 63] for i in range(20)]
    assert (np.array(last) != 0).any(axis=0).all()


def test_a_schedule_counts_once_where_two_of_its_points_of_change_meet():
    """One event in 4 units of 2 cycles, 2 of 4 periods treated. The schedules rule out every effect
    above 0.222 (the enumerator), so the upper end is Student's t's, 0.0625 (1 + t), and not 0.5."""
    law = FixedCount(periods=4, treated={"b": 2}, shared=False, **ONE)
    schedule = scheduled(law, cycles=2)
    table = schedule.to_frame("polars").with_columns(step=0)
    table = table.with_columns(y=pl.Series([float(i == 3) for i in range(len(table))]))
    values, seen = coded(table, schedule)
    assert all(p_of(plain(law), seen, "b", values, tau) < 0.05 for tau in (0.23, 0.4, 0.4999))
    row = incr.analyze(table, design=schedule, metrics=[incr.mean("y")]).rows[0]
    assert row.diff_upper == pytest.approx(0.0625 * (1 + stats.t.isf(0.025, 3)), rel=1e-9)


def test_rare_events_of_one_window_an_arm_a_store_are_a_caution():
    """One cycle of 1 treated period in 4: no store has two treated windows, and the rare events of
    all of them count."""
    law = FixedCount(periods=4, treated={"b": 1}, shared=False, **ONE)
    schedule = scheduled(law, cycles=1, units=[f"u{i:02d}" for i in range(20)])
    table = schedule.to_frame("polars").with_columns(step=0)
    table = table.with_columns(event=pl.Series([i % 13 == 0 for i in range(len(table))]))
    result = incr.analyze(table, design=schedule, metrics=[incr.conversion("event")])
    (note,) = [one for one in result.notes if one.code == "few_events"]
    events = table.filter(arm="b")["event"].sum()
    assert note.details == {"arm": "b", "windows": min(events, 20 - events)}


def test_a_null_ruled_out_inside_the_interval_settles_no_direction():
    """Found by search with the enumerator: p = 10/256 at 0, yet at -1 it is at least 1/20, so the
    interval holds 0. The row keeps its p-value, finds no direction, and says why."""
    control, treated = [6, 3, 6, 8, 8, 4, 0, 7], [8, 2, 8, 7, 7, 8, 6, 3]
    design, table = four_by_two([v for pair in zip(control, treated, strict=True) for v in pair])
    result = incr.analyze(table, design=design, metrics=[incr.mean("y")])
    row = result.rows[0]
    assert (row.p_value, row.finding) == (10 / 256, "inconclusive")
    assert row.diff_lower <= 0.0 <= row.diff_upper
    notes = [note.details for note in result.notes if note.code == "direction_not_settled"]
    assert notes == [{"metrics": "y", "null": 0.0}]


@pytest.mark.parametrize(
    ("probability", "values", "p_value"),
    [
        # Some redraws have no contrast at all, and rounding leaves their mean a hair from 0: read
        # as infinitely far out, they would give 11/32.
        (0.5, "1001010100000101", 7 / 32),
        # Read as a float, 0.8 is a hair above 4/5, and p is 0.8400000000000001.
        (0.8, "0000100100000001", 21 / 25),
    ],
)
def test_sparse_conversions_have_the_exact_p_value(probability, values, p_value):
    """Found by search with the enumerator."""
    design, table = four_by_two(list(map(float, values)), probability)
    row = incr.analyze(table, design=design, metrics=[incr.conversion("y")]).rows[0]
    y, seen = coded(table, design)
    assert row.p_value == p_value == p_of(plain(design.law), seen, "b", y, 0.0)


@pytest.mark.parametrize(("scale", "margin"), [(1e-300, 1e20), (1.0, 1e300)])
def test_a_margin_far_beyond_the_values_gives_the_limit_without_an_overflow(scale, margin):
    """The null is past every float from the estimate, or its square is: only the schedule that was
    run is as far out."""
    base = [3.0, 4, 0, 4, 2, 2, 3, 1, 8, 4, 1, 6, 5, 4, 3, 1]
    design, table = four_by_two([v * scale for v in base])
    metric = incr.mean("y", margin_diff=margin, better="higher")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        row = incr.analyze(table, design=design, metrics=[metric]).rows[0]
    assert row.p_value == 1 / 256


@pytest.mark.parametrize(
    ("law", "cycles"),
    [
        (LAWS["paired"], 30),
        (LAWS["fixed shared"], 30),
        # A draw has 6,435 arrangements, too many to list: each subset is drawn as it is.
        (FixedCount(periods=15, treated={"b": 7}, shared=False, **ONE), 2),
    ],
)
def test_drawn_schedules_give_the_p_value_of_all_within_its_error(law, cycles):
    schedule = scheduled(law, cycles=cycles)
    table = panel(schedule)
    y, seen = coded(table, schedule)
    row = incr.analyze(table, design=schedule, metrics=METRICS[:1]).rows[0]
    want = p_of(plain(law), seen, "b", y, 0.0, draws=20_000)
    error = math.sqrt(want * (1 - want) * (1 / 9999 + 1 / 20_000))
    panels = panel_of(table, schedule, METRICS[:1])
    found = at_any_null(panels, panels.measures[0])[0]
    drawn = redraw.p_value(found.pieces, found.se, found.centre, "two-sided")
    assert abs(drawn - want) <= 4 * error
    if row.p_value > drawn:  # Student's t is the larger: its p-value has no error of draws
        assert row.p_se is None
        return
    se = math.sqrt(row.p_value * (1 - row.p_value) / 9999)
    assert row.p_se == pytest.approx(se, rel=1e-12)
    near, far = (
        incr.analyze(table, design=schedule, metrics=METRICS[:1], alpha=row.p_value + k * se)
        for k in (1, 3)
    )
    codes = [[note.code for note in one.notes] for one in (near, far)]
    assert "draws_near_level" in codes[0] and "draws_near_level" not in codes[1]


@pytest.mark.parametrize("offset", [0.0, 1e8])
def test_four_units_of_one_cycle_have_three_p_values_and_no_interval(offset):
    for bits in itertools.product([0, 1], repeat=4):
        # Tenths: 0.1 * k + 6.0 rounds, so the stored contrasts are 1e-16 apart, and the
        # two-to-two splits read a t of 1e-16. Those are ties, or p falls from 1 to 0.75.
        values = [offset + 0.1 * unit + 6.0 * period for unit in (1, 2, 3, 4) for period in (0, 1)]
        design, table = paired(bits, values)
        result = incr.analyze(table, design=design, metrics=[incr.mean("y")])
        row = result.rows[0]
        split = max(sum(bits), 4 - sum(bits))
        if split == 4:  # every contrast is 6: no spread, so no test, as before
            assert (row.p_value, row.reason) == (None, "zero_variance")
            continue
        assert row.p_value == {3: 0.625, 2: 1.0}[split]
        assert (row.diff_lower, row.reason) == (None, "too_few_schedules")
        (note,) = [one for one in result.notes if one.code == "too_few_schedules"]
        assert note.details == {"metrics": "y", "probability": None, "units": None, "cycles": 2}
        assert (row.next_units, row.next_cycles) == (None, 2)  # 4 x 2 at 0.5: 1/128


@pytest.mark.parametrize(
    ("firsts", "reason"),
    [((1, 1, 1, 1), "common_schedule"), ((1, 0, 0, 0), None)],
)
def test_an_uneven_order_says_when_its_schedule_was_too_likely(firsts, reason):
    design, table = paired(firsts, 6.0 * np.tile([0, 1], 4) + NOISE[:8], 0.8)
    result = incr.analyze(table, design=design, metrics=[incr.mean("y")])
    assert result.rows[0].reason == reason
    advice = [note.details for note in result.notes if note.code == "common_schedule"]
    expected = [{"metrics": "y", "probability": 0.5, "units": None, "cycles": 2}]
    assert advice == (expected if reason else [])
    assert (result.rows[0].diff_lower is None) == (reason is not None)


@pytest.mark.parametrize(
    ("probability", "firsts", "values", "p_value"),
    [  # expected p-values: the enumerator above, over the 2**6 orders
        (0.5, [[0, 1, 1], [1, 0, 0]], [9, 4, 5, 13, 8, 10, 6, 13, 11, 5, 4, 4], 0.125),
        (0.8, [[1, 0, 1], [1, 0, 1]], [5, 4, 3, 3, 0, 1, 5, 4, 9, 2, 8, 2], 0.84),
    ],
)
def test_two_units_need_a_third_at_every_law(probability, firsts, values, p_value):
    """Two units cannot reach the level at any law here, so the row says it needs a third unit,
    whatever the probability of the order."""
    design, table = paired(firsts, values, probability)
    result = incr.analyze(table, design=design, metrics=[incr.mean("y")])
    assert result.rows[0].p_value == pytest.approx(p_value, rel=1e-12)
    assert (result.rows[0].reason, result.rows[0].diff_lower) == ("too_few_schedules", None)
    (note,) = result.notes
    assert note.details == {"metrics": "y", "probability": None, "units": 3, "cycles": None}


def test_an_uneven_order_that_is_too_likely_advises_probability_one_half():
    """Control first in every unit is too likely at probability 0.8. The even order reaches the
    level at six units with one cycle (closed form: 2 / 2 ** 6, below 0.05), so the advice is
    probability 0.5 and no more cycles. Followed, it gives an interval at both ends."""
    values = 6.0 * np.tile([0, 1], 6) + np.cos(np.arange(12))
    design, table = paired([1] * 6, values, 0.8)
    result = incr.analyze(table, design=design, metrics=[incr.mean("y")])
    assert result.rows[0].reason == "common_schedule"
    advice = [note.details for note in result.notes if note.code == "common_schedule"]
    assert advice == [{"metrics": "y", "probability": 0.5, "units": None, "cycles": None}]
    design, table = paired([1, 0] * 3, values)
    followed = incr.analyze(table, design=design, metrics=[incr.mean("y")]).rows[0]
    assert followed.reason is None
    assert followed.diff_lower is not None and followed.diff_upper is not None


def test_the_refusal_names_the_alpha_that_every_metric_needs():
    """A guardrail listed first keeps all of alpha, the two primaries behind it half each: the
    route must clear the smallest of the levels, 0.00021, and sizing says the same. The refusal
    comes before data is read, and the alpha it names runs."""
    design, table = four_by_two(np.arange(16.0) ** 2)
    metrics = [
        incr.mean("y", name="guard", role="guardrail", better="higher", margin_diff=0.5),
        incr.mean("y", role="primary"),
        incr.mean("y", name="again", role="primary"),
    ]
    spec = incr.Spec(metrics=metrics, alpha=1e-4)
    base = incr.switchback.Baseline.orders(Paired(shared=False, **ONE), 4.0, cycles=6)
    asks = [
        lambda: incr.analyze(pl.DataFrame(), design=design, metrics=metrics, alpha=1e-4),
        lambda: incr.power(base, spec, metric="guard", diff=1.0, units=9, cycles=6),
    ]
    for ask in asks:
        with pytest.raises(incr.OutOfRange) as caught:
            ask()
        assert "0.00021" in caught.value.route
    result = incr.analyze(table, design=design, metrics=metrics, alpha=0.00021)
    assert all(row.p_value is not None for row in result.rows)


@pytest.mark.parametrize(
    ("law", "units", "cycles", "starts", "says"),
    [
        (Paired(shared=True, **ONE), 1, 5, "to get an interval for y", "run 6 shared blocks"),
        (
            FixedCount(periods=3, treated={"b": 1}, shared=True, **ONE),
            1,
            3,
            "to get an interval for y",
            "run at least 4 shared blocks",
        ),
        (Paired(shared=False, **ONE), 2, 1, "two units", "3 units and 2 cycles for each unit"),
    ],
)
def test_advice_names_what_is_drawn_and_admits_what_it_cannot_promise(
    law, units, cycles, starts, says
):
    """Blocks of a shared schedule are blocks, not cycles for each unit; the fewest blocks of a
    fixed count need not be enough; and two units are said to be too few."""
    design = draw(law, units=["n", "s"][:units], cycles=cycles, seed=1, control="a")
    frame = design.to_frame("polars").with_columns(step=0).drop("arm")
    y = pl.Series(np.random.default_rng(1).normal(size=len(frame)))
    result = incr.analyze(frame.with_columns(y=y), design=design, metrics=[incr.mean("y")])
    (note,) = [one for one in result.notes if one.code == "too_few_schedules"]
    assert note.message.startswith(starts) and says in note.message


def test_a_redraw_without_any_difference_is_none_though_its_own_size_is_as_small():
    """Found against the enumerator: flat redraws whose mean and size are both rounding. The exact
    p-value of arm b is 19/37."""
    law = FixedCount(periods=3, treated={"b": 1, "c": 1}, shared=False, **ONE)
    arms = "cab abc cab cba bca abc acb bac".split()
    values = "001 010 000 100 000 001 000 000".split()
    rows = [
        (f"u{i // 2}", i % 2, p, arm, int(value))
        for i, (order, cell) in enumerate(zip(arms, values, strict=True))
        for p, (arm, value) in enumerate(zip(order, cell, strict=True))
    ]
    frame = pl.DataFrame(rows, schema=["unit", "cycle", "period", "arm", "y"], orient="row")
    log = frame.select("unit", "cycle", "period", "arm")
    design = Schedule(law, log, units=[f"u{i}" for i in range(4)], cycles=2, control="a")
    result = incr.analyze(frame.with_columns(step=0), design=design, metrics=[incr.conversion("y")])
    (row,) = [one for one in result.rows if one.arm == "b"]
    assert row.p_value == pytest.approx(19 / 37, abs=1e-12)


def _ratio_rows(units, cycles, alpha):
    law = Paired(shared=False, **ONE)
    names = [f"u{i}" for i in range(units)]
    design = draw(law, units=names, cycles=cycles, seed=1, control="control")
    frame = design.to_frame("polars").with_columns(step=0).drop("arm")
    rng = np.random.default_rng(1)
    # A steady denominator, so that even a very low level does not call it weak.
    y, w = rng.normal(5.0, 1.0, len(frame)), rng.normal(5.0, 0.01, len(frame))
    table = frame.with_columns(y=pl.Series(y), w=pl.Series(w))
    return incr.analyze(table, design=design, metrics=[incr.ratio("y", "w")], alpha=alpha)


def test_a_t_row_at_a_level_below_any_redraw_is_judged_by_its_schedules_own_smallest_p():
    """A ratio keeps Student's t, which no number of redraws bounds. 8 units of 14 cycles have
    schedules of chance 2**-111, far below alpha 5e-5: its p-value is that of any other alpha. 4
    units of 2 cycles have 2 / 2**8, and 4 cycles are the fewest with 2 / 2**16 below 5e-5."""
    (low,), (usual,) = (_ratio_rows(8, 14, alpha).rows for alpha in (5e-5, 0.05))
    assert (low.reason, low.p_value) == (usual.reason, usual.p_value)
    assert low.diff_lower < usual.diff_lower < usual.diff_upper < low.diff_upper
    short = _ratio_rows(4, 2, 5e-5)
    assert short.rows[0].reason == "too_few_schedules"
    (note,) = [one for one in short.notes if one.code == "too_few_schedules"]
    assert (note.details["units"], note.details["cycles"]) == (None, 4)


def test_a_ratio_where_the_law_cannot_reach_the_level_has_no_interval():
    design, table = paired([1, 0, 1, 0], 6.0 * np.tile([0, 1], 4) + NOISE[:8] + 10)
    table = table.with_columns(w=pl.lit(2.0))
    result = incr.analyze(table, design=design, metrics=[incr.ratio("y", "w")])
    row = result.rows[0]
    assert (row.reason, row.p_value, row.finding) == ("too_few_schedules", None, "unavailable")
    advice = [note.details for note in result.notes if note.code == "too_few_schedules"]
    assert advice == [{"metrics": "y/w", "probability": None, "units": None, "cycles": 2}]
    assert not [note for note in result.notes if note.code == "approximate_t"]  # nothing tested


def test_the_lowest_level_admitted_has_an_interval():
    law = Paired(shared=False, **ONE)
    schedule = scheduled(law, cycles=6, units=[f"u{i:02d}" for i in range(20)])
    table = panel(schedule).with_columns(y=pl.col("y") + 50.0 * (pl.col("arm") != "a"))
    row = incr.analyze(table, design=schedule, metrics=METRICS[:1], alpha=1.5e-4).rows[0]
    assert row.diff_lower is not None and row.p_value == 1e-4  # none of 9,999 drawn as far


@pytest.mark.parametrize("name", ["paired", "fixed shared"])
def test_a_ratio_and_a_forecast_are_compared_over_the_same_replicates(name):
    schedule = scheduled(LAWS[name])
    table = panel(schedule)
    result = incr.analyze(table, design=schedule, metrics=METRICS[2:])
    (yt, yc), (wt, wc) = (levels(table, schedule, value, "b") for value in ("y", "w"))
    rates = yt.sum() / wt.sum(), yc.sum() / wc.sum()
    spread = (yt - rates[0] * wt) / wt.mean() - (yc - rates[1] * wc) / wc.mean()
    row, n = result.row(metric="y/w"), len(yt)
    assert row.diff == pytest.approx(rates[0] - rates[1], rel=1e-10)
    assert row.se == pytest.approx(spread.std(ddof=0) / np.sqrt(n - 1), rel=1e-9)
    # A forecast is one number per period; the sum over its two kept steps is twice that.
    ft, fc = levels(table, schedule, "forecast", "b") / 2
    x, y, everyone = ft - fc, yt - yc, np.arange(n)
    left_out = [np.polyfit(x[everyone != i], y[everyone != i], 1)[1] for i in everyone]
    row = result.row(metric="adjusted")
    assert row.diff == pytest.approx(np.polyfit(x, y, 1)[1], rel=1e-8)
    assert row.se == pytest.approx(np.std(left_out) * np.sqrt(n - 1), rel=1e-7)
    assert (row.df, row.reason, row.control) == (n - 2, "unsupported_construction", None)


def test_windows_are_compared_within_each_unit_by_welch():
    schedule = scheduled(LAWS["coin"])
    table = panel(schedule)
    windows = by_period(table, schedule.law, ["y"])
    parts, spent, level_variance, total = [], 0.0, 0.0, len(windows)
    for _, one in windows.group_by("unit", maintain_order=True):
        treated, control = (one.filter(arm=arm)["y"].to_numpy() for arm in "ba")
        errors = [
            (len(one) / total) ** 2 * arm.var(ddof=1) / len(arm) for arm in (treated, control)
        ]
        level_variance += errors[1]
        spent += sum(e**2 / (len(a) - 1) for e, a in zip(errors, (treated, control), strict=True))
        parts.append((len(one) / total * (treated.mean() - control.mean()), sum(errors)))
    diff, variance = np.sum(parts, axis=0)
    result = incr.analyze(table, design=schedule, metrics=METRICS[:1])
    (row,) = result.rows
    assert (row.diff, row.se) == pytest.approx((diff, np.sqrt(variance)), rel=1e-9)
    assert row.df == pytest.approx(variance**2 / spent, rel=1e-9)
    for lift in (row.lift_lower, row.lift_upper):  # a t test of a - (1 + lift) b just rejects it
        gap = row.diff - lift * row.control
        spread = variance + (lift**2 + 2 * lift) * level_variance
        assert abs(gap) / np.sqrt(spread) == pytest.approx(stats.t.isf(0.025, row.df), rel=1e-6)
    assert result.sample_ratio.finding == "consistent"
    assert sum(result.sample_ratio.counts.values()) == total


def test_a_forecast_adjusts_windows_by_a_slope_for_each_arm():
    """One shared series: the arms' regressions at the mean forecast, with HC2 errors."""
    schedule = scheduled(LAWS["coin shared"], cycles=40)
    table = panel(schedule)
    windows = by_period(table, schedule.law, ["y", "forecast"]).group_by("cycle", "arm")
    windows = windows.agg(pl.col("y").mean(), pl.col("forecast").mean() / 2)
    centre, found = windows["forecast"].mean(), {}
    for arm in "ab":
        one = windows.filter(arm=arm)
        x = np.column_stack([np.ones(len(one)), one["forecast"].to_numpy() - centre])
        inverse = np.linalg.inv(x.T @ x)
        fit = inverse @ x.T @ one["y"].to_numpy()
        residual = one["y"].to_numpy() - x @ fit
        leverage = np.einsum("ij,jk,ik->i", x, inverse, x)
        meat = (x.T * (residual**2 / (1 - leverage))) @ x
        found[arm] = fit[0], (inverse @ meat @ inverse)[0, 0]
    result = incr.analyze(table, design=schedule, metrics=METRICS[3:])
    row, sizes = result.rows[0], result.sample_ratio.counts
    variances = {arm: found[arm][1] for arm in "ab"}
    spent = sum(variances[arm] ** 2 / (sizes[arm] - 2) for arm in "ab")
    assert row.diff == pytest.approx(found["b"][0] - found["a"][0], rel=1e-8)
    assert row.se == pytest.approx(np.sqrt(sum(variances.values())), rel=1e-7)
    assert row.df == pytest.approx(sum(variances.values()) ** 2 / spent, rel=1e-7)
    assert sum(sizes.values()) == 40  # one draw a window, however many units share it


def test_a_ratio_of_windows_is_weighted_as_the_units_are():
    """Denominators so uneven that one unit alone could not bear them, and all together can."""
    schedule = scheduled(LAWS["coin"], cycles=40)
    table = panel(schedule)
    bursts = 1 + 60 * pl.Series(np.random.default_rng(2).random(len(table)) < 0.2).cast(int)
    windows = by_period(table.with_columns(w=bursts), schedule.law, ["y", "w"])
    weight, levels = {}, {}
    for (unit, arm), one in windows.group_by("unit", "arm"):
        weight[unit] = weight.get(unit, 0) + len(one) / len(windows)
        levels[unit, arm] = one["y"].mean(), one["w"].mean()
    tops, below = (
        {arm: sum(weight[u] * levels[u, arm][i] for u in weight) for arm in "ab"} for i in (0, 1)
    )
    variance = 0.0
    for (unit, arm), one in windows.group_by("unit", "arm"):
        left = (one["y"] - tops[arm] / below[arm] * one["w"]) / below[arm]
        variance += weight[unit] ** 2 * left.var() / len(one)
    table = table.with_columns(w=bursts)
    row = incr.analyze(table, design=schedule, metrics=METRICS[2:3]).rows[0]
    assert row.diff == pytest.approx(tops["b"] / below["b"] - tops["a"] / below["a"], rel=1e-9)
    assert row.se == pytest.approx(np.sqrt(variance), rel=1e-9) and row.p_value is not None


def test_a_one_sided_test_and_a_margin():
    law, units, cycles = SMALL["paired"]
    schedule = scheduled(law, cycles=cycles, units=units)
    table = panel(schedule)
    y, seen = coded(table, schedule)
    one = incr.analyze(table, design=schedule, metrics=METRICS[:1], alternative="greater").rows[0]
    assert one.p_value == pytest.approx(both(plain(law), seen, "b", y, 0.0, "greater"), rel=1e-9)
    guard = incr.mean("y", role="guardrail", better="higher", margin_diff=0.5)
    row = incr.analyze(table, design=schedule, metrics=[guard]).rows[0]
    want = both(plain(law), seen, "b", y, -0.5, "greater")
    assert row.p_value == pytest.approx(want, rel=1e-9)
    assert row.finding == ("no_worse" if want < 0.05 else "inconclusive")


def test_a_margin_under_an_uneven_order_of_one_cycle_shows_its_own_end():
    """The end a one-sided test shows is gated by its own limit: here the observed schedule alone,
    0.8**5 * 0.2**3 = 0.0026 (five units control first, three not)."""
    law, units, cycles = SMALL["paired, uneven, one cycle"]
    schedule = scheduled(law, cycles=cycles, units=units)
    table = panel(schedule)
    y, seen = coded(table, schedule)
    guard = incr.mean("y", role="guardrail", better="higher", margin_diff=0.5)
    row = incr.analyze(table, design=schedule, metrics=[guard]).rows[0]
    assert row.p_value == pytest.approx(p_of(plain(law), seen, "b", y, -0.5, "greater"), rel=1e-9)
    step = 1e-6 * row.se  # the enumerator puts the end at -8.4915
    assert p_of(plain(law), seen, "b", y, row.diff_lower + step, "greater") >= 0.05
    assert p_of(plain(law), seen, "b", y, row.diff_lower - step, "greater") < 0.05


@pytest.mark.parametrize("name", LAWS)
def test_every_kind_of_test_shows_the_end_that_decides(name):
    """The p-value, the finding and the interval agree, by nulls from far below to far above."""
    schedule = scheduled(LAWS[name])
    panels = panel_of(panel(schedule), schedule, METRICS)
    for measure in panels.measures:
        found, row_of = at_any_null(panels, measure)
        assert found.reason is None
        for side in ("two-sided", "greater", "less"):
            for use in ("alone", "member", "selected"):
                seen = set()
                for z in np.arange(-6.0, 6.1, 0.5):
                    test = Test(0.05, side, found.point - z * found.se, "diff", use)
                    row = row_of(test)
                    above = side != "less" and row.diff.lower > test.null
                    below = side != "greater" and row.diff.upper < test.null
                    # A randomization test's p-value need not fall steadily away from the estimate,
                    # so the interval holds every null not ruled out, and may hold some that are.
                    assert row.rejected == (row.p_value < 0.05), (side, use, z)
                    assert row.rejected or not (above or below), (side, use, z)
                    seen.add(row.rejected)
                assert seen == {True, False}


def test_primaries_share_the_level_with_the_arms():
    schedule = scheduled(LAWS["fixed, two arms"])
    metrics = [incr.mean("y", role="primary", better="higher"), incr.mean("w")]
    result = incr.analyze(panel(schedule), design=schedule, metrics=metrics)
    assert [row.confidence for row in result.rows] == pytest.approx([0.975, 0.975, 0.95, 0.95])
    assert "treatment" not in result.to_frame().columns  # a switchback never has that number
    assert result.sample_ratio.reason == "fixed_by_design"


# What must not matter


def numbers(result):
    names = ("diff", "diff_lower", "diff_upper", "p_value", "control", "lift", "lift_lower")
    return [[getattr(row, name) for name in names] + [row.reason] for row in result.rows]


def same(one, other):
    for left, right in zip(numbers(one), numbers(other), strict=True):
        assert [x is None for x in left] == [x is None for x in right] and left[-1] == right[-1]
        found, want = ([x for x in row[:-1] if x is not None] for row in (left, right))
        assert found == pytest.approx(want, rel=1e-9)


@pytest.fixture(scope="module")
def con():
    return connect()


@pytest.mark.parametrize(
    "name",
    [pytest.param("paired", marks=pytest.mark.cloud), "fixed shared", "coin, two arms"],
)
def test_neither_order_nor_library_nor_warehouse_matters(name, con):
    schedule = scheduled(LAWS[name])
    table = panel(schedule)
    want = incr.analyze(table, design=schedule, metrics=METRICS)
    assert all(row.diff is not None for row in want.rows)
    rows = table.sample(fraction=1.0, shuffle=True, seed=1)
    assert numbers(incr.analyze(rows, design=schedule, metrics=METRICS)) == numbers(want)
    log = schedule.to_frame().sample(fraction=1.0, shuffle=True, seed=2)
    about = {"units": ["w", "s", "n", "e"], "cycles": 30, "control": "a"}
    supplied = Schedule(schedule.law, log.to_pandas(), **about)
    unlogged = Schedule(schedule.law, control="a")  # the arms stand in the table itself
    for library, design in ((rows.to_pandas(), supplied), (rows.to_arrow(), unlogged)):
        assert numbers(incr.analyze(library, design=design, metrics=METRICS)) == numbers(want)
    exact = [pl.col(name).cast(pl.Decimal(12, 3)) for name in ("y", "forecast")]
    stored = con.create_table("steps", rows.with_columns(exact), overwrite=True)
    tables = {"log": con.create_table("log", log, overwrite=True)}
    units = con.create_table("units", pl.DataFrame({"unit": about["units"]}), overwrite=True)
    remote = Schedule(schedule.law, tables["log"], **about | {"units": units})
    for design in (schedule, remote):
        found = incr.analyze(stored, design=design, metrics=METRICS)
        same(found, want)
        assert found.sample_ratio == want.sample_ratio and found.notes == want.notes
    assert check(stored, design=remote) == check(table, design=schedule)
    assert found.provenance["source"] == f"{stored.get_name()} ({len(table)} rows)"
    floating = con.create_table("floating", rows, overwrite=True)  # a sum of one row is that row
    assert numbers(incr.analyze(floating, design=remote, metrics=METRICS)) == numbers(want)


def test_whole_numbers_past_the_floats_are_exact():
    """Counts near 2**60 whose differences a float cannot hold."""
    schedule = scheduled(Paired(shared=False, **ONE), cycles=4)
    table = panel(schedule).with_columns(y=pl.col("w"), far=pl.col("w") + 2**60)
    near, far = incr.analyze(
        table, design=schedule, metrics=[incr.mean("y"), incr.mean("far")]
    ).rows
    assert (far.diff, far.se, far.p_value) == (near.diff, near.se, near.p_value)
    moved = table.with_columns(far=pl.col("w") - 2**60 * pl.col("arm").ne("a").cast(pl.Int64))
    guard = incr.mean("far", role="guardrail", better="higher", margin_diff=2.0**60)
    held = incr.analyze(moved, design=schedule, metrics=[guard]).rows[0]
    one = incr.analyze(table, design=schedule, metrics=[incr.mean("y")], alternative="greater")
    assert held.p_value == one.rows[0].p_value  # the margin leaves before anything is rounded


# Timed events, and what is not there

START = datetime(2025, 3, 8, 20, tzinfo=UTC)  # clocks change in Los Angeles within the first day


def timed(*, shared=False):
    law = Paired(
        shared=shared, washout=1, observe=2, first_step=START, step_length=timedelta(hours=2)
    )
    return draw(law, units=["n", "s", "e"], cycles=6, seed=1, control="a", time="at")


def events(schedule):
    """Two events in every step, at its first and its last microsecond, except in one period, and some
    outside the schedule."""
    rows = []
    for row in schedule.to_frame("polars").iter_rows(named=True):
        for step in (0, 1, 2):
            for part in (0, 1):
                at = row["period_start"] + timedelta(hours=2 * (step + part), microseconds=-part)
                if (row["unit"], row["cycle"]) != ("n", 2):
                    value = 1.5 + (row["arm"] != "a") + row["cycle"] % 3
                    rows.append((row["unit"], at, value if step else 1e6))
    end = START + timedelta(hours=2 * 3 * 2 * 6)
    rows += [("n", START - timedelta(microseconds=1), 1e9)] * 2 + [("s", end, 1e9)]
    return pl.DataFrame(rows, schema=["unit", "at", "y"], orient="row")


@pytest.mark.parametrize(
    "zone", ["America/New_York", "America/Port-au-Prince", "Etc/GMT+5", "Europe/Berlin"]
)
def test_events_in_pandas_fall_in_the_same_step_whatever_their_zone(zone):
    """Those of the log of the schedule too."""
    schedule = timed()
    table = events(schedule).with_columns(pl.col("at").dt.convert_time_zone(zone))
    there = table.to_pandas()
    assert str(there["at"].dt.tz) == zone
    log = schedule.to_frame("polars")
    log = log.with_columns(pl.col("period_start").dt.convert_time_zone(zone)).to_pandas()
    about = {"units": schedule.units, "cycles": 6, "control": "a", "time": "at"}
    logged = Schedule(schedule.law, log, **about)
    metrics = [incr.mean("y", missing="zero")]
    wanted = incr.analyze(events(schedule), design=schedule, metrics=metrics)
    for data, design in ((table, schedule), (there, schedule), (there, logged)):
        found = incr.analyze(data, design=design, metrics=metrics)
        assert (found.rows, found.notes) == (wanted.rows, wanted.notes)


@pytest.mark.parametrize(
    "zone",
    [
        pytest.param("UTC", marks=pytest.mark.cloud),
        "America/Los_Angeles",
        pytest.param(None, marks=pytest.mark.cloud),
    ],
)
def test_events_fall_in_the_step_they_happen_in(zone, con):
    schedule = timed()
    table = events(schedule)
    log = schedule.to_frame("polars")
    forecast = pl.Series(np.random.default_rng(3).normal(size=len(log)))
    log = log.with_columns(forecast=forecast, **{name: pl.lit(day) for name, day in CLOCKS.items()})
    about = {"units": schedule.units, "cycles": 6, "control": "a", "time": "at"}
    schedule = Schedule(schedule.law, log, **about)  # a forecast is known without an event
    at = pl.col("at").dt.convert_time_zone(zone or "UTC")
    part = pl.int_range(pl.len())
    table = table.with_columns(
        at=at if zone else at.dt.replace_time_zone(None),
        sold=pl.Series(np.random.default_rng(4).choice([3, -3, 0, 0], len(table))),
        w=pl.when(part != 9).then(part),
    )
    stored = con.create_table(
        "events", table.with_columns(pl.col("y").cast(pl.Decimal(12, 1))), overwrite=True
    )
    metrics = [
        incr.mean("y", missing="zero"),
        incr.mean("y", name="strict"),
        incr.conversion("sold", missing="zero"),
        incr.ratio("y", "w"),
        incr.mean("y", missing="zero", covariate="forecast", name="adjusted"),
    ]
    result = incr.analyze(table, design=schedule, metrics=metrics)
    filled, strict, sold, ratio, adjusted = result.rows
    assert ratio.reason == "unobserved_response" and None not in (sold.p_value, adjusted.p_value)
    empty = sum(
        row["arm"] != "a"
        for row in schedule.to_frame("polars").rows(named=True)
        if row["unit"] == "n" and row["cycle"] == 2
    )
    assert empty == 1 and filled.diff == pytest.approx(4.0 * 17 / 18)  # four events, one cycle bare
    assert (strict.diff, strict.reason) == (None, "unobserved_response")
    (gap,) = (
        note for note in result.notes if (note.metric, note.details.get("arm")) == ("strict", "a")
    )
    assert (gap.details["steps"], gap.details["cycle"], gap.details["step"]) == (2, 2, 1)
    assert "'n' in cycle 2" in gap.message  # units are places, and named
    assert "missing='zero'" in gap.message
    found = incr.analyze(stored, design=schedule, metrics=metrics)
    same(found, result)
    assert found.notes == result.notes
    seen = check(stored, design=schedule)
    assert seen == check(table, design=schedule) and (seen.events_before, seen.events_after) == (
        2,
        1,
    )


def test_missing_data_leaves_the_other_metrics_and_arms_standing():
    schedule = scheduled(LAWS["fixed, two arms"])
    table = panel(schedule)
    first = table.with_row_index().filter(arm="c", step=2)["index"][0]
    hole = pl.when(pl.int_range(pl.len()) == first).then(None)
    table = table.with_columns(
        w=hole.otherwise("w"),
        forecast=pl.when(pl.col("arm") == "c", cycle=0).then(None).otherwise("forecast"),
    )
    result = incr.analyze(table, design=schedule, metrics=[*METRICS, incr.mean("w")])
    reasons = {(row.metric, row.arm): row.reason for row in result.rows if row.diff is None}
    assert reasons == {
        ("y/w", "c"): "unobserved_response",
        ("w", "c"): "unobserved_response",
        ("adjusted", "c"): "missing_forecast",
    }


@pytest.mark.parametrize(
    ("change", "metric", "reason"),
    [
        ({"w": pl.lit(0)}, METRICS[2], "zero_denominator"),
        ({"w": pl.col("cycle") % 2 * 20 - 6.4}, METRICS[2], "weak_denominator"),
        ({"y": pl.lit(3.0)}, METRICS[0], "zero_variance"),
        ({"forecast": pl.lit(1.0)}, METRICS[3], "constant_covariate"),
        # Each block's two arms differ by 0.7 in their forecasts, and by rounding.
        (
            {"forecast": pl.col("cycle") * 11.1 + 0.7 * pl.col("arm").ne("a").cast(pl.Float64)},
            METRICS[3],
            "constant_covariate",
        ),
        # The same but for the first block, without which no slope is left.
        (
            {
                "forecast": pl.col("cycle") * 11.1
                + pl.when(cycle=0).then(2.9).otherwise(0.7) * pl.col("arm").ne("a").cast(pl.Float64)
            },
            METRICS[3],
            "high_leverage",
        ),
    ],
)
def test_a_row_says_why_a_number_is_missing(change, metric, reason):
    schedule = scheduled(LAWS["fixed shared"])
    table = panel(schedule).with_columns(**change)
    row = incr.analyze(table, design=schedule, metrics=[metric]).rows[0]
    assert (row.reason, row.finding, row.p_value) == (reason, "unavailable", None)
    if reason == "weak_denominator":  # at this level; a laxer one bears it
        row = incr.analyze(table, design=schedule, metrics=[metric], alpha=0.1).rows[0]
        assert row.p_value is not None


@pytest.mark.parametrize(
    ("change", "reason"),
    [(-pl.col("y"), "nonpositive_mean"), (pl.col("y") - 9.8, "disconnected_interval")],
)
def test_a_sound_row_says_in_full_detail_only_why_its_lift_lacks_a_number(change, reason):
    schedule = scheduled(LAWS["fixed shared"])
    table = panel(schedule).with_columns(y=change)
    result = incr.analyze(table, design=schedule, metrics=METRICS[:1])
    (row,) = result.rows
    assert (row.reason, row.lift_reason) == (None, reason) and row.p_value is not None
    assert reason not in repr(result) and reason in result.to_frame(detail="full")["lift_reason"]
    if reason == "disconnected_interval":
        y, seen = coded(table, schedule)
        mean_all, share = y.mean(), (seen == 1).mean()
        assert min(mean_all - share * row.diff_lower, mean_all - share * row.diff_upper) <= 0


def test_a_lift_with_a_negative_mean_keeps_its_point_between_its_bounds():
    schedule = scheduled(LAWS["paired"])
    treated = pl.col("arm").ne("a").cast(pl.Float64)
    table = panel(schedule).with_columns(
        y=pl.when(pl.col("y") < 1e5)
        .then(1.0 - 4.0 * treated + (pl.col("y") - pl.col("forecast") - treated))
        .otherwise(pl.col("y"))
    )
    (row,) = incr.analyze(table, design=schedule, metrics=METRICS[:1]).rows
    assert row.lift_reason is None
    assert row.lift_lower <= row.lift <= row.lift_upper


NOISE = np.random.default_rng(7).normal(size=16)


def test_an_arm_without_support_keeps_its_reason_and_the_other_is_tested():
    law = FixedCount(periods=3, treated={"b": 1, "c": 1}, shared=False, **ONE)
    orders = {0: "abc", 1: "bac"}
    log = pl.DataFrame(
        [(u, c, p, orders[c][p]) for u in "ns" for c in (0, 1) for p in range(3)],
        schema=["unit", "cycle", "period", "arm"],
        orient="row",
    )
    design = Schedule(law, log, units=["n", "s"], cycles=2, control="a")
    table = log.with_columns(step=0, y=pl.Series(NOISE[:12] + 10.0))
    rows = {
        row.arm: row for row in incr.analyze(table, design=design, metrics=[incr.mean("y")]).rows
    }
    assert (rows["b"].reason, rows["c"].reason) == ("too_few_schedules", "missing_position_support")


def test_cautions_come_with_the_result():
    thin = Coin(probability=0.2, shared=False, **ONE)
    schedule = scheduled(thin, cycles=9)
    result = incr.analyze(panel(schedule), design=schedule, metrics=METRICS[:1])
    codes = [note.code for note in result.notes]
    assert codes == ["approximate_t", "few_windows", "units_left_out"]
    left = result.rows[0].units_left_out
    assert result.rows[0].units + left == 4 and f"{left} unit" in repr(schedule)
    rests = check(panel(schedule), design=schedule).arms["treatment"]
    assert rests["units"] == result.rows[0].units
    few = scheduled(Paired(shared=False, **ONE))
    result = incr.analyze(panel(few), design=few, metrics=METRICS[:1])
    assert "approximate_t" not in [note.code for note in result.notes]
    both = incr.analyze(panel(few), design=few, metrics=[METRICS[0], METRICS[2]])
    assert [n.details["metrics"] for n in both.notes if n.code == "approximate_t"] == ["y/w"]
    many = scheduled(Paired(shared=True, **ONE), cycles=30)
    assert "too narrow" not in repr(incr.analyze(panel(many), design=many, metrics=METRICS[:1]))


@pytest.mark.parametrize("cycles", [18, 24])
def test_few_windows_are_fewer_than_forty(cycles):
    schedule = scheduled(Coin(probability=0.5, shared=False, **ONE), cycles=cycles)
    result = incr.analyze(panel(schedule), design=schedule, metrics=METRICS[:1])
    least = min(result.sample_ratio.counts.values())
    assert 30 <= least < 50 and any(n.code == "few_windows" for n in result.notes) == (least < 40)


@pytest.mark.parametrize(
    ("chance", "rate", "few"), [(0.2, 0.05, 1), (0.2, 0.95, 1), (0.2, 0.4, 0), (0.5, 0.05, 0)]
)
def test_few_events_in_the_rarer_arm_of_a_coin_are_a_caution(chance, rate, few):
    units = [f"u{i:02d}" for i in range(20)]
    law = Coin(probability=chance, shared=False, **ONE)
    schedule = scheduled(law, cycles=20, units=units)
    table = panel(schedule)
    draws = np.random.default_rng(8).random(len(table))
    table = table.with_columns(event=pl.Series(draws < rate))
    result = incr.analyze(table, design=schedule, metrics=[incr.conversion("event")])
    cautions = [note for note in result.notes if note.code == "few_events"]
    assert len(cautions) == few
    if few:
        events = table.filter(arm="treatment")["event"].sum()
        wanted = min(events, len(table.filter(arm="treatment")) - events)
        assert cautions[0].details == {"arm": "treatment", "windows": wanted}


@pytest.mark.parametrize("name", ["coin", "coin shared", "coin, two arms"])
def test_a_schedule_is_counted_as_its_table_is(name):
    schedule = scheduled(LAWS[name], cycles=5 if name == "coin" else 7)
    if name == "coin, two arms":  # the same for one draw that every unit shares
        shared = Coin(probability=schedule.law.probability, shared=True, **WIDE)
        schedule = scheduled(shared, cycles=24)
    assert name != "coin" or "too few windows" in repr(schedule)
    held = schedule.to_frame("polars").group_by("unit").agg(pl.col("arm"))["arm"].to_list()
    series = held[:1] if schedule.law.shared else held
    for arm, found in check(panel(schedule), design=schedule).arms.items():
        kept = [one for one in series if min(list(one).count(a) for a in (arm, "a")) >= 2]
        each = {"treatment": arm, "control": "a"}.items()
        for side, label in each:
            assert found[f"windows_{side}"] == sum(list(one).count(label) for one in kept)
            assert found[f"assigned_{side}"] == sum(list(one).count(label) for one in series)
        if schedule.law.shared:
            pair = found["windows_treatment"] + found["windows_control"]
            assert found["blocks"] == pair and (found["units"], found["units_left_out"]) == (4, 0)
        else:
            assert found["units_left_out"] == 4 - len(kept) and found["units"] == len(kept)


# Schedules


def test_the_published_draw_gives_these_schedules():
    """The draw is a published procedure: these arms were drawn by increment 0.1."""
    drawn = {
        name: "".join(scheduled(LAWS[name], cycles=12).to_frame("polars")["arm"])[:24]
        for name in ("paired", "fixed shared", "fixed, two arms", "coin", "coin, two arms")
    }
    assert drawn == {
        "paired": "ababbababaabababbababaab",
        "fixed shared": "bbabababbbbaabbabbbababb",
        "fixed, two arms": "acbcccabaccbccbaacbcacbc",
        "coin": "baabbbababaaabbbaabbabbb",
        "coin, two arms": "bcbcbacaccbaacbaaacbbaac",
    }


def test_a_schedule_is_a_table_in_every_library():
    schedule = timed()
    table = schedule.to_frame("polars")
    assert table.columns == ["unit", "cycle", "period", "arm", "period_start", "period_end"]
    assert table["period_end"][0] - table["period_start"][0] == timedelta(hours=6)
    assert table["period_start"][0] == START and len(table) == 3 * 6 * 2
    for backend in ("pandas", "pyarrow"):
        assert pl.DataFrame(schedule.to_frame(backend)).equals(table)
    assert (
        draw(schedule.law, units=["s", "e", "n"], cycles=6, seed=1, control="a", time="at")
        == schedule
    )
    assert timed() != draw(
        schedule.law, units=["s", "e", "n"], cycles=6, seed=2, control="a", time="at"
    )


def test_a_law_and_a_schedule_print_what_was_chosen():
    for law in (*LAWS.values(), timed().law):
        text = repr(law)
        assert eval(text, {**vars(incr.switchback), "datetime": datetime_module}) == law
        assert "None" not in text
    text = repr(scheduled(LAWS["paired"]))
    assert text.startswith(f"Schedule({LAWS['paired']!r}, ")
    assert all(one in text for one in ("4 units", "30 cycles", "control='a'", "seed=3"))
    assert not any(one in text for one in ("None", "unit=", "attempts"))
    assert "unit='store'" in repr(Schedule(LAW, control="a", unit="store"))


def test_a_schedule_and_a_result_are_read_in_a_new_process(tmp_path, con):
    for name, schedule in {"timed": timed(), "arms": scheduled(LAWS["fixed, two arms"])}.items():
        spec = incr.Spec(design=schedule, metrics=[*METRICS[:2], METRICS[3]])
        spec.save(tmp_path / f"{name}.spec")
        loaded = incr.load(tmp_path / f"{name}.spec")
        assert loaded == spec and loaded.design.seed == schedule.seed is not None
        assert copy.deepcopy(schedule) == pickle.loads(pickle.dumps(schedule)) == schedule
    table = panel(schedule)
    result = incr.analyze(table, spec)
    result.save(tmp_path / "result")
    table.write_parquet(tmp_path / "table")
    code = (
        "import increment as incr, polars as pl; saved = incr.load('result'); "
        "again = incr.analyze(pl.read_parquet('table'), incr.load('arms.spec')); "
        "assert saved == again; print(repr(again))"  # a loaded one has a line on its plan
    )
    path = str(Path(__file__).parents[1])
    ran = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env={"PYTHONPATH": path},
        capture_output=True,
        text=True,
        check=False,
    )
    assert ran.stdout.strip() == repr(result), ran.stderr
    # A law that leaves its arm unnamed takes the name from the log, here a warehouse's.
    log = scheduled(LAWS["paired"]).to_frame()
    law = Paired(probability=0.6, shared=False, **WIDE)
    stored = con.create_table("saved_log", log, overwrite=True)
    remote = Schedule(law, stored, units=["n", "s", "e", "w"], cycles=30, control="a")
    incr.Spec(design=remote, metrics=METRICS[:1]).save(tmp_path / "remote.spec")
    loaded = incr.load(tmp_path / "remote.spec").design
    assert loaded == remote and pl.DataFrame(loaded.to_frame()).equals(log)


def test_a_result_saved_with_the_words_of_the_t_loads(tmp_path):
    schedule = scheduled(LAWS["paired"])
    incr.analyze(panel(schedule), design=schedule, metrics=METRICS[:1]).save(tmp_path / "now")
    text = (tmp_path / "now").read_text().replace("switchback_unit_schedule", "switchback_unit_t")
    (tmp_path / "then").write_text(text)
    assert incr.load(tmp_path / "then").rows[0].method == "switchback_unit_t"


def test_labels_may_be_whole_numbers(con):
    """Stores 1 to 12, whose order as text is another one, in whatever holds them."""
    ids = list(range(1, 13))
    law = FixedCount(periods=3, treated={1: 1}, shared=False, washout=0, observe=1)
    schedule = draw(law, units=ids, cycles=8, seed=3, control=0)
    for given in (np.array(ids), pl.Series(ids), pd.Series(ids), [str(one) for one in ids]):
        again = draw(law, units=given, cycles=8, seed=3, control="0")
        assert (again.arms == schedule.arms).all()
    log = schedule.to_frame("polars")
    assert schedule.units[:4] == (1, 10, 11, 12)  # the order that notes count units in
    assert log.schema["unit"] == pl.Int64 and sorted(log["unit"].unique()) == ids
    log = log.with_columns(pl.col("arm").cast(int))
    supplied = Schedule(law, log, units=log.select("unit").unique(), cycles=8, control=0)
    table = log.with_columns(step=0, y=pl.Series(np.random.default_rng(1).normal(size=len(log))))
    want = incr.analyze(table, design=schedule, metrics=METRICS[:1])
    stored = con.create_table("numbered", table, overwrite=True)
    for data, design in ((table, supplied), (table, Schedule(law, control=0)), (stored, schedule)):
        assert numbers(incr.analyze(data, design=design, metrics=METRICS[:1])) == numbers(want)


@pytest.mark.parametrize("given", [list, iter])
def test_labels_that_look_like_numbers_stay_text(given):
    schedule = draw(LAWS["paired"], units=given(["2", "10"]), cycles=4, seed=1, control="a")
    assert schedule.units == ("10", "2")


@pytest.mark.parametrize("unit", ["ms", "us", "ns"])
def test_an_event_before_a_first_step_between_two_ticks_is_outside(unit):
    start = START + timedelta(microseconds=500)
    law = Paired(shared=False, first_step=start, step_length=timedelta(hours=1), **ONE)
    schedule = draw(law, units=["n", "s"], cycles=4, seed=1, control="a", time="at")
    at = [START, START + timedelta(milliseconds=1), START + timedelta(hours=8)]
    at += [START + timedelta(hours=8, milliseconds=1)]
    table = pl.DataFrame({"unit": ["n"] * 4, "at": pl.Series(at).dt.cast_time_unit(unit)})
    seen = check(table, design=schedule)
    assert (seen.events_before, seen.events_after) == (1, 1)


def test_a_forecast_needs_three_windows_of_each_arm_in_a_lone_series():
    log = pl.DataFrame({"unit": "n", "cycle": range(8), "period": 0, "arm": list("bbaaaaaa")})
    law = Coin(probability={"b": 0.3}, shared=True, **ONE)
    design = Schedule(law, log, units=["n"], cycles=8, control="a")
    table = panel(design)
    row = incr.analyze(table, design=design, metrics=METRICS[3:]).rows[0]
    assert (row.reason, row.p_value) == ("too_few_repeats", None)


# Refusals

LAW = Paired(shared=False, **ONE)
HOURLY = {"first_step": START, "step_length": timedelta(hours=1)}


def analyzed(change=None, metric=None, law=LAW, *, log=False, **given):
    """A small analysis with one thing wrong."""
    schedule = scheduled(law, cycles=4)
    table = panel(schedule)
    table = table if change is None else change(table)
    design = schedule if log else Schedule(law, control="a")
    return incr.analyze(table, design=design, metrics=[metric or incr.mean("y")], **given)


def supplied(change=lambda log: log, **given):
    about = {"units": ["n", "s", "e", "w"], "cycles": 4, "control": "a"} | given
    return Schedule(LAW, change(scheduled(LAW, cycles=4).to_frame("polars")), **about)


def put(**columns):
    return lambda table: table.with_columns(**columns)


FIRST = pl.int_range(pl.len()) == 0
LATER = datetime(2025, 1, 1)
REFUSED = [
    ("out_of_range", "alpha", lambda: analyzed(alpha=1e-4)),
    ("out_of_range", "alpha", lambda: analyzed(metric=incr.mean("y", role="primary"), alpha=1e-4)),
    ("out_of_range", "alpha", lambda: analyzed(metric=METRICS[3], alpha=1e-4)),
    # The law and the schedule
    (
        "out_of_range",
        "periods",
        lambda: FixedCount(periods=2, treated={"b": 1}, shared=False, **ONE),
    ),
    (
        "out_of_range",
        "treated",
        lambda: FixedCount(periods=3, treated={"b": 3}, shared=False, **ONE),
    ),
    ("invalid_option", "treated", lambda: FixedCount(periods=3, treated=1, shared=False, **ONE)),
    ("out_of_range", "probability", lambda: Coin(probability=1.0, shared=False, **ONE)),
    (
        "out_of_range",
        "probability",
        lambda: Coin(probability={"b": 0.5, "c": 0.5}, shared=False, **ONE),
    ),
    ("out_of_range", "carryover", lambda: Paired(shared=False, carryover=1, **ONE)),
    ("invalid_option", "shared", lambda: Paired(shared="unit", **ONE)),
    ("missing_option", "step_length", lambda: Paired(shared=False, first_step=START, **ONE)),
    (
        "invalid_option",
        "first_step",
        lambda: Paired(shared=False, **ONE, **HOURLY | {"first_step": LATER}),
    ),
    (
        "invalid_option",
        "step_length",
        lambda: Paired(shared=False, **ONE, **HOURLY | {"step_length": 60}),
    ),
    ("invalid_option", "law", lambda: Schedule("paired", control="a")),
    (
        "conflicting_option",
        "control",
        lambda: Schedule(Paired(shared=False, treatment="a", **ONE), control="a"),
    ),
    (
        "missing_option",
        "time",
        lambda: Schedule(Paired(shared=False, **ONE, **HOURLY), control="a"),
    ),
    ("conflicting_option", "time", lambda: Schedule(LAW, control="a", time="at")),
    (
        "missing_option",
        "log",
        lambda: Schedule(Paired(shared=False, **ONE, **HOURLY), control="a", time="at"),
    ),
    ("conflicting_option", "unit", lambda: Schedule(LAW, control="a", cycle="unit")),
    ("conflicting_option", "cycles", lambda: Schedule(LAW, control="a", cycles=4)),
    ("missing_option", "units", lambda: supplied(units=None)),
    ("invalid_option", "units", lambda: supplied(units=["n", "n"])),
    ("missing_assignment", "log", lambda: supplied(lambda log: log[1:])),
    ("missing_assignment", "log", lambda: supplied(put(arm=pl.when(~FIRST).then("arm")))),
    ("invalid_schedule", "log", lambda: supplied(units=["n", "s"])),
    ("invalid_schedule", "log", lambda: supplied(lambda log: pl.concat([log, log[:1]]))),
    (
        "invalid_schedule",
        "arm",
        lambda: supplied(put(arm=pl.when(FIRST).then(pl.lit("z")).otherwise("arm"))),
    ),
    ("invalid_schedule", "arm", lambda: supplied(put(arm=pl.lit("treatment")))),
    ("unknown_column", "log", lambda: supplied(lambda log: log.drop("cycle"))),
    ("out_of_range", "seed", lambda: draw(LAW, units=["n"], cycles=1, seed=-1, control="a")),
    ("too_few_units", "units", lambda: draw(LAW, units=["n"], cycles=20, seed=1, control="a")),
    ("invalid_option", "units", lambda: draw(LAW, units="north", cycles=2, seed=1, control="a")),
    (
        "too_many_orders",
        "periods",
        lambda: scheduled(FixedCount(periods=70, treated={"b": 35}, shared=False, **ONE)),
    ),
    ("unsupported_schedule", "seed", lambda: scheduled(Paired(shared=True, **ONE), cycles=1)),
    # The metrics and the plan
    ("unsupported", "metrics", lambda: analyzed(metric=incr.quantile("y", 0.5))),
    ("unsupported", "band", lambda: analyzed(metric=incr.mean("y", band=(1, 4)))),
    ("unsupported", "cap", lambda: analyzed(metric=incr.mean("y", cap=9.0))),
    ("unsupported", "role", lambda: analyzed(metric=incr.mean("y", role="secondary"))),
    (
        "unsupported",
        "margin_lift",
        lambda: analyzed(metric=incr.mean("y", better="higher", margin_lift=0.1)),
    ),
    (
        "unsupported",
        "covariate",
        lambda: analyzed(metric=incr.conversion("event", covariate="forecast")),
    ),
    ("unsupported", "missing", lambda: analyzed(metric=incr.mean("y", missing="zero"))),
    ("unsupported", "by", lambda: analyzed(by="unit")),
    ("conflicting_option", "arm", lambda: analyzed(arm="arm")),
    ("conflicting_option", "metrics", lambda: analyzed(metric=incr.mean("step"))),
    # The data
    ("unknown_column", "data", lambda: analyzed(lambda table: table.drop("step"))),
    ("invalid_steps", "cycle", lambda: analyzed(put(cycle=pl.col("cycle") + 1))),
    ("invalid_steps", "step", lambda: analyzed(put(step=pl.lit(0.5)))),
    ("invalid_schedule", "data", lambda: analyzed(lambda table: table[1:])),
    ("invalid_labels", "unit", lambda: analyzed(put(unit=pl.when(~FIRST).then("unit")))),
    ("invalid_labels", "unit", lambda: analyzed(put(unit=pl.lit("")))),
    ("unmatched_rows", "cycle", lambda: analyzed(put(cycle=pl.col("cycle") + 9), log=True)),
    ("unmatched_rows", "cycle", lambda: analyzed(put(cycle=pl.lit(2**64 - 1)), log=True)),
    ("unmatched_rows", "step", lambda: analyzed(put(step=pl.col("step") - 1), log=True)),
    (
        "unmatched_rows",
        "data",
        lambda: analyzed(lambda table: pl.concat([table, table[:1]]), log=True),
    ),
    ("unmatched_rows", "arm", lambda: analyzed(put(arm=pl.lit("a")), log=True)),
    ("missing_values", "metrics", lambda: analyzed(put(y=pl.when(~FIRST).then("y")))),
    (
        "missing_values",
        "metrics",
        lambda: analyzed(put(y=pl.when(FIRST).then(np.inf).otherwise("y"))),
    ),
    ("not_numeric", "metrics", lambda: analyzed(put(y=pl.lit("high")))),
    ("not_binary", "metrics", lambda: analyzed(metric=incr.conversion("w"))),
    (
        "invalid_forecast",
        "covariate",
        lambda: analyzed(put(forecast_at=pl.col("assigned_at")), METRICS[3]),
    ),
    (
        "invalid_forecast",
        "covariate",
        lambda: analyzed(
            put(forecast=pl.col("y") + pl.int_range(pl.len())),
            METRICS[3],
            law=Paired(shared=False, washout=0, observe=2),
        ),
    ),
    (
        "invalid_forecast",  # none on one row of its period
        "covariate",
        lambda: analyzed(
            put(forecast=pl.when(~FIRST).then(0.0)),
            METRICS[3],
            law=Paired(shared=False, washout=0, observe=2),
        ),
    ),
    (
        "invalid_forecast",  # a day late, in clocks that count in milliseconds and microseconds
        "covariate",
        lambda: analyzed(
            put(
                forecast_at=pl.lit(datetime(2025, 1, 3)).dt.cast_time_unit("ms"),
                assigned_at=pl.lit(datetime(2025, 1, 2)),
            ),
            METRICS[3],
        ),
    ),
    ("implausible_split", "design", lambda: _split()),
    ("invalid_schedule", "design", lambda: _unshared()),
    ("too_few_units", "units", lambda: analyzed(lambda table: table.filter(unit="n"))),
    (
        "too_few_units",
        "units",
        lambda: check(panel(scheduled(LAW)).filter(unit="n"), design=Schedule(LAW, control="a")),
    ),
    (
        "not_representable",
        "metrics",
        lambda: analyzed(put(y=pl.when(arm="a").then(-1.7e308).otherwise(1.7e308))),
    ),
]


def _split():
    """Orders that a probability of 0.999 does not give."""
    log = scheduled(LAW, cycles=30).to_frame("polars")
    law = Paired(probability=0.999, shared=False, **ONE)
    design = Schedule(law, log, units=["n", "s", "e", "w"], cycles=30, control="a")
    return incr.analyze(log.with_columns(step=0, y=1), design=design, metrics=[incr.mean("y")])


def _unshared():
    """Orders of units each on their own, under a law that says they share one."""
    log = scheduled(LAW, cycles=30).to_frame("polars")
    design = Schedule(Paired(shared=True, **ONE), log, units=list("nsew"), cycles=30, control="a")
    return incr.analyze(log.with_columns(step=0, y=1), design=design, metrics=[incr.mean("y")])


@pytest.mark.parametrize(
    ("code", "field", "call"), REFUSED, ids=lambda one: one if isinstance(one, str) else ""
)
def test_a_refusal_names_the_fault_and_the_way_on(code, field, call):
    with pytest.raises(incr.IncrementError) as raised:
        call()
    error = raised.value
    assert (error.code, error.field) == (code, field) and error.route
    assert str(pickle.loads(pickle.dumps(error))) == str(copy.deepcopy(error)) == str(error)


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (put(y=pl.lit("high")), "not_numeric"),
        (put(arm=pl.when(~FIRST).then("arm")), "invalid_labels"),
        (put(forecast=pl.lit(float("inf"))), "missing_values"),
        (put(unit=pl.lit("nowhere")), "unmatched_rows"),
        (put(step=pl.col("step") + 9), "unmatched_rows"),
        (put(cycle=pl.when(~FIRST).then("cycle")), "invalid_steps"),
        (lambda table: pl.concat([table, put(arm=pl.lit("a"))(table)]), "unmatched_rows"),
        (lambda table: pl.concat([table, put(arm=pl.lit("z"))(table)]), "unmatched_rows"),
        (put(forecast_at=pl.col("assigned_at")), "invalid_forecast"),
    ],
)
def test_a_warehouse_table_is_checked_like_any_other(change, code, con):
    schedule = scheduled(LAW, cycles=4)
    table = panel(schedule).with_columns(y=pl.col("y").cast(pl.Decimal(12, 3)))
    stored = con.create_table("faulty", change(table), overwrite=True)
    with pytest.raises(incr.InvalidData) as raised:
        incr.analyze(stored, design=schedule, metrics=[METRICS[0], METRICS[3]])
    assert raised.value.code == code


ODD = pl.int_range(pl.len()) % 2 == 1


@pytest.mark.parametrize(
    "change",
    [
        {"forecast": ODD.cast(pl.Int64)},
        {"forecast_at": pl.when(ODD).then(date(2025, 1, 3)).otherwise("forecast_at")},
        {"forecast_at": pl.when(~ODD).then("forecast_at")},
        {"assigned_at": pl.when(ODD).then(date(2024, 1, 1)).otherwise("assigned_at")},
    ],
)
def test_a_fault_of_one_event_is_found_where_a_warehouse_sums_its_step(change, con):
    schedule = timed()
    clocks = {name: pl.lit(day) for name, day in CLOCKS.items()}
    table = events(schedule).with_columns(forecast=1.0, **clocks).with_columns(**change)
    metric = incr.mean("y", missing="zero", covariate="forecast")
    for data in (table, con.create_table("forecast_twice", table, overwrite=True)):
        with pytest.raises(incr.InvalidData) as raised:
            incr.analyze(data, design=schedule, metrics=[metric])
        assert raised.value.code == "invalid_forecast"


def test_a_wrong_unit_or_arm_is_named_beside_what_the_schedule_has(con):
    units = [f"Store-{i}" for i in range(1, 13)]
    schedule = scheduled(LAW, cycles=4, units=units)
    table, log = panel(schedule), schedule.to_frame("polars")
    typo = pl.when(unit="Store-7").then(pl.lit("Store-7 ")).otherwise("unit")
    others = pl.col("unit").str.replace("Store", "Shop")
    wrong = pl.when(unit="Store-7", cycle=2).then(pl.lit("b")).otherwise("arm")
    was = log.filter(unit="Store-7", cycle=2)["arm"][0]
    cases = [
        ({"unit": typo}, ["'Store-7 '", "'Store-7'"]),
        ({"unit": others}, ["'Shop-1'", "'Shop-11'"]),
        ({"arm": wrong}, ["'b'", "'Store-7'", repr(was), " 2", " 0"]),  # its cycle and period
    ]
    for number, (change, said) in enumerate(cases):
        faulty = table.with_columns(**change)
        for data in (faulty, con.create_table(f"named{number}", faulty, overwrite=True)):
            with pytest.raises(incr.InvalidData) as raised:
                incr.analyze(data, design=schedule, metrics=METRICS[:1])
            assert raised.value.code == "unmatched_rows"
            assert all(one in str(raised.value) for one in said)
    with pytest.raises(incr.InvalidData, match="'Store-7'"):
        Schedule(LAW, log.with_columns(unit=typo), units=units, cycles=4, control="a")


def test_an_absent_row_is_zero_in_both_columns_of_a_ratio(con):
    schedule = scheduled(LAWS["paired"])
    table, gone = panel(schedule), pl.col("w") == 4
    filled = table.with_columns(pl.when(~gone).then(name).otherwise(0).alias(name) for name in "yw")
    want = incr.analyze(filled, design=schedule, metrics=METRICS[2:3])
    sparse, metric = table.filter(~gone), incr.ratio("y", "w", missing="zero")
    assert len(sparse) < len(table) and want.rows[0].p_value is not None
    for data in (sparse, con.create_table("sparse", sparse, overwrite=True)):
        assert numbers(incr.analyze(data, design=schedule, metrics=[metric])) == numbers(want)


def test_a_log_of_another_warehouse_is_read_and_a_table_in_memory_is_not_one(con):
    schedule = scheduled(LAW, cycles=4)
    table = panel(schedule).with_columns(y=pl.col("y").cast(pl.Decimal(12, 3)))
    stored = con.create_table("apart", table, overwrite=True)
    elsewhere = connect().create_table("log", schedule.to_frame())
    about = {"units": schedule.units, "cycles": 4, "control": "a"}
    apart = Schedule(schedule.law, elsewhere, **about)
    found = [incr.analyze(stored, design=d, metrics=METRICS[:1]) for d in (apart, schedule)]
    assert numbers(found[0]) == numbers(found[1])
    with pytest.raises(incr.Unsupported) as raised:
        incr.analyze(ibis.memtable(table), design=schedule, metrics=METRICS[:1])
    assert (raised.value.code, raised.value.field) == ("unsupported", "data")
    assert raised.value.route


def test_a_column_of_the_user_is_never_replaced(con):
    """A value column named like the numbers a calendar computes."""
    schedule = timed()
    table = events(schedule).with_columns(pl.col("y").cast(pl.Decimal(12, 1)), Cycle=Decimal(7))
    stored = con.create_table("clash", table, overwrite=True)
    metric = incr.mean("Cycle", missing="zero")
    found = incr.analyze(stored, design=schedule, metrics=[metric])
    same(found, incr.analyze(table, design=schedule, metrics=[metric]))
    assert found.rows[0].control > 7
