"""The simulated figures of switchback intervals and plans: docs/guides/switchbacks.md and
repeats."""

import math
from collections.abc import Callable
from dataclasses import replace
from typing import cast

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, Measured, Section, average, held, share, study

GUIDE = "docs/guides/switchbacks.md"
LIMITS = "docs/limitations.md"
DIFFERENCES = "docs/differences.md"
LATER = "docs/development/later.md"
METHOD = "docs/development/methods/switchback.md"
SIZING = "docs/development/methods/sbplan.md"


def _drawn(
    law, names: list[str], cycles: int, seed: int
) -> tuple[incr.switchback.Schedule, pl.DataFrame]:
    """A newly drawn schedule and a row for each of its steps, in unit, cycle, period order."""
    schedule = incr.switchback.draw(law, units=names, cycles=cycles, seed=seed, control="control")
    steps = pl.DataFrame({"step": range(law.steps)})
    return schedule, schedule.to_frame("polars").join(
        steps, how="cross", maintain_order="left_right"
    )


def _row(table: pl.DataFrame, y: np.ndarray, schedule: incr.switchback.Schedule):
    """What `analyze` says of these values, one for each row of the table."""
    table = table.with_columns(y=pl.Series(y))
    return incr.analyze(table, design=schedule, metrics=[incr.mean("y")]).row()


def _fixed(periods: int, treated: int, *, shared: bool):
    return incr.switchback.FixedCount(
        periods=periods, treated={"t": treated}, shared=shared, washout=0, observe=1
    )


def _pairs(probability: float = 0.5, *, shared: bool = False):
    return incr.switchback.Paired(probability=probability, shared=shared, washout=0, observe=1)


def _coin(probability: float):
    return incr.switchback.Coin(probability=probability, shared=False, washout=0, observe=1)


def _names(units: int) -> list[str]:
    return [f"u{i:02}" for i in range(units)]


def _compared(
    law,
    units: int,
    cycles: int,
    rng: np.random.Generator,
    value: Callable[[np.ndarray], np.ndarray],
    *metrics,
):
    """The rows of a newly drawn schedule, whose values `value` makes of who was treated."""
    schedule, table = _drawn(law, _names(units), cycles, int(rng.integers(2**32)))
    treated = (table["arm"] != "control").to_numpy()
    table = table.with_columns(y=pl.Series(value(treated)))
    return incr.analyze(table, design=schedule, metrics=list(metrics)).rows


def _found(law, units, cycles, runs, rng, value, metric, alpha=0.05) -> Measured:
    found = 0
    for _ in range(runs):
        (row,) = _compared(law, units, cycles, rng, value, metric)
        found += row.p_value is not None and row.p_value < alpha
    return share(found, runs)


@study(
    runs=4_000,
    figures={
        "held": Figure(
            GUIDE,
            "coin at 0.2, event in 1 of 20 windows, interval holds the truth, "
            "where there is an interval",
            "92% of the 95% intervals",
            tried="An event in 1 of 20 windows: how often does the interval hold the truth?",
            right="95%",
            verdict="a little low",
            value=0.92,
            rounding=0.005,
        ),
        "lower": Figure(
            GUIDE,
            "coin at 0.2, rare event, interval says lower",
            "7.9%",
            tried="An event in 1 of 20 windows: how often is 'lower' reported?",
            right="2.5%",
            verdict="too high",
        ),
        "higher": Figure(
            GUIDE,
            "coin at 0.2, rare event, interval says higher",
            "0.4%",
            tried="An event in 1 of 20 windows: how often is 'higher' reported?",
            right="2.5%",
            verdict="too low",
        ),
        "limits": Figure(
            LIMITS,
            "coin at 0.2, rare event, interval holds the truth, where there is an interval",
            "92%",
            near="a coin at 0.2 with an event",
            also=((DIFFERENCES, "with 4 events"),),
        ),
        "zeros": Figure(
            GUIDE,
            "coin at 0.2, 90% zeros, interval holds the truth, where there is an interval",
            "mostly zero (92%)",
            value=0.92,
            rounding=0.005,
            tried="9 values in 10 zero: how often does the interval hold the truth?",
            right="95%",
            verdict="a little low",
        ),
        # The values of the two "side" figures are a reading of the words: nearly every miss on
        # one side.
        "zeros side": Figure(
            GUIDE,
            "coin at 0.2, 90% zeros, share of the misses that say lower",
            "miss the same way",
            kind="at least",
            value=0.9,
            tried="9 values in 10 zero: of the intervals that miss, how many say 'lower'?",
            right="50%",
            verdict="nearly one-sided",
        ),
        "skewed": Figure(
            GUIDE,
            "coin at 0.2, lognormal values, interval holds the truth, where there is an interval",
            "strongly skewed (94%)",
            value=0.94,
            rounding=0.005,
            tried="Skewed values: how often does the interval hold the truth?",
            right="95%",
            verdict="a little low",
        ),
        "skewed side": Figure(
            GUIDE,
            "coin at 0.2, lognormal values, share of the misses that say lower",
            "miss the same way",
            kind="at least",
            value=0.9,
            tried="Skewed values: of the intervals that miss, how many say 'lower'?",
            right="50%",
            verdict="nearly one-sided",
        ),
        # The words deny both halves of the problem, so two readings: coverage at the promised
        # 95%, and misses split evenly between the sides.
        "even": Figure(
            GUIDE,
            "coin at 0.5, rare event, interval holds the truth, where there is an interval",
            "has no such problem",
            value=0.95,
            rounding=0.005,
            tried="Coin at one half, an event in 1 of 20 windows: how often does the interval hold "
            "the truth?",
            right="95%",
            verdict="right",
        ),
        "even side": Figure(
            GUIDE,
            "coin at 0.5, rare event, share of the misses that say lower",
            "has no such problem",
            value=0.5,
            rounding=0.05,
            tried="Coin at one half, the same events: of the intervals that miss, how many say "
            "'lower'?",
            right="50%",
            verdict="right",
        ),
    },
)
def rare_events(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """20 stores, 20 windows of one step each, no effect."""
    uneven, even = (
        incr.switchback.Coin(probability=p, shared=False, washout=0, observe=1) for p in (0.2, 0.5)
    )
    stores = [f"u{i:02}" for i in range(20)]
    metrics = [incr.conversion("event"), incr.mean("zeros"), incr.mean("skewed")]
    found: dict[str, list] = {name: [] for name in ("event", "zeros", "skewed", "even")}
    for _ in range(runs):
        schedule, table = _drawn(uneven, stores, 20, int(rng.integers(2**32)))
        n = len(table)
        table = table.with_columns(
            event=pl.Series(rng.random(n) < 0.05),
            zeros=pl.Series(np.where(rng.random(n) < 0.1, rng.exponential(10, n), 0.0)),
            skewed=pl.Series(rng.lognormal(size=n)),
        )
        rows = incr.analyze(table, design=schedule, metrics=metrics).rows
        schedule, table = _drawn(even, stores, 20, int(rng.integers(2**32)))
        table = table.with_columns(event=pl.Series(rng.random(len(table)) < 0.05))
        rows = (*rows, *incr.analyze(table, design=schedule, metrics=metrics[:1]).rows)
        for got, row in zip(found.values(), rows, strict=True):  # rows come as the metrics do
            if row.diff_lower is not None and row.diff_upper is not None:
                got.append(row)
    lower = {name: sum(row.diff_upper < 0 for row in got) for name, got in found.items()}
    higher = {name: sum(row.diff_lower > 0 for row in got) for name, got in found.items()}
    # A short run can miss nothing: no share then, and NaN reads `moved`.
    side = {name: share(lower[name], lower[name] + higher[name]) for name in found}
    coverage = {name: held(got, "diff") for name, got in found.items()}
    return {
        "held": coverage["event"],
        "lower": share(lower["event"], len(found["event"])),
        "higher": share(higher["event"], len(found["event"])),
        "limits": coverage["event"],
        "zeros": coverage["zeros"],
        "skewed": coverage["skewed"],
        "zeros side": side["zeros"],
        "skewed side": side["skewed"],
        "even": coverage["even"],
        "even side": side["even"],
    }


PAIRS = "from a small pilot of pairs"
FEW_PILOT = "small pilot of paired orders"  # of docs/development/later.md, like the next two
FEW = "coin per window and few windows"
ZEROS = "most windows are zero"


def _size(baseline: object, *, diff: float, cycles: int) -> tuple[int, float, float]:
    """The units a switchback needs, their power and the level of the test."""
    # `sample_size` is typed for arms of units; a switchback's baseline gives its own plan.
    answer = incr.sample_size(cast(incr.Baseline, baseline), diff=diff, cycles=cycles)
    plan = cast(incr.switchback.SwitchbackPlan, answer)
    return cast(int, plan.units), cast(float, plan.power), plan.alpha


@study(
    runs=1_000,
    figures={
        "says 4": Figure(
            GUIDE,
            "pilot of pairs, 4 stores, power the plan says",
            "0.82",
            near=PAIRS,
        ),
        "has 4": Figure(
            GUIDE,
            "pilot of pairs, 4 stores, true power",
            "0.67",
            near=PAIRS,
            tried="Pilot of 4 stores: how often would the planned switchback find the effect?",
            right="80% or more",
            verdict="too low",
        ),
        "says 5": Figure(
            LATER,
            "pilot of pairs, 5 units, power the plan says",
            "0.82",
            near=FEW_PILOT,
        ),
        "has 5": Figure(
            LATER,
            "pilot of pairs, 5 units, true power",
            "0.69",
            near=FEW_PILOT,
            tried="Pilot of 5 stores: how often would the planned switchback find the effect?",
            right="80% or more",
            verdict="too low",
        ),
        "has 12": Figure(
            GUIDE,
            "pilot of pairs, 12 stores, true power",
            "0.75",
            near=PAIRS,
            tried="Pilot of 12 stores: how often would the planned switchback find the effect?",
            right="80% or more",
            verdict="a little low",
        ),
        "has 20": Figure(
            GUIDE,
            "pilot of pairs, 20 stores, true power",
            "0.79",
            near=PAIRS,
            tried="Pilot of 20 stores: how often would the planned switchback find the effect?",
            right="80% or more",
            verdict="about right",
        ),
    },
)
def small_pilots(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """Pilots of 6 cycles of normal values; the plan they give for an effect of 1.5, and whether an
    experiment of that size, analysed, finds it."""
    law = incr.switchback.Paired(shared=False, washout=0, observe=1)
    effect, noise, cycles = 1.5, 4.0, 6
    result = {}
    for units in (4, 5, 12, 20):
        names = [f"u{i:03}" for i in range(units)]  # a draw depends on the names
        says, has = [], []
        for _ in range(runs):
            schedule, table = _drawn(law, names, cycles, int(rng.integers(2**60)))
            shape = (units, cycles, law.periods)
            treated = (table["arm"] != "control").to_numpy().reshape(shape)
            y = (
                rng.normal(0, noise, shape)
                + 30
                + rng.normal(0, 3, (units, 1, 1))
                + effect * treated
            )
            table = table.with_columns(y=pl.Series(y.ravel().round(4)))
            pilot = incr.Baseline.from_data(table, incr.mean("y"), design=schedule)
            needed, said, alpha = _size(pilot, diff=effect, cycles=cycles)
            says.append(said)

            def value(treated, needed=needed):
                level = rng.normal(0, 3, needed).repeat(cycles * law.periods)
                return level + 30 + effect * treated + rng.normal(0, noise, len(treated))

            found = _found(law, needed, cycles, 1, rng, value, incr.mean("y"), alpha)
            has.append(found.value)
        if units < 12:
            result[f"says {units}"] = average(says)
        result[f"has {units}"] = average(has)
    return result


COIN = incr.switchback.Coin(probability=0.3, shared=False, washout=0, observe=1)


def _coin_plan(windows: int, effect: float) -> tuple[int, float, float]:
    """The size for a coin at 0.3 and windows of standard deviation 2."""
    baseline = incr.switchback.Baseline.windows(COIN, 2.0)
    return _size(baseline, diff=effect, cycles=windows)


@study(
    runs=1,
    figures={
        "20": Figure(
            GUIDE,
            "coin at 0.3, 20 windows, power the plan says",
            "0.815",
            near="for a coin when a store",
            also=((LATER, FEW), (DIFFERENCES, "by simulated studies")),
        ),
        "80": Figure(
            LATER,
            "coin at 0.3, 80 windows, power the plan says",
            "0.824",
            near=FEW,
        ),
    },
)
def coin_windows_claimed(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """What the formula promises; nothing is drawn."""
    return {
        "20": Measured(_coin_plan(20, 1.0)[1]),
        "80": Measured(_coin_plan(80, 0.5)[1]),
    }


@study(
    runs=2_000,
    figures={
        "20": Figure(
            GUIDE,
            "coin at 0.3, 20 windows, power of the planned size",
            "0.754",
            near="for a coin when a store",
            also=((LATER, FEW), (DIFFERENCES, "by simulated studies")),
            tried="20 windows a store: how often does the planned switchback find the effect?",
            right="80% or more",
            verdict="a little low",
        ),
        "80": Figure(
            LATER,
            "coin at 0.3, 80 windows, power of the planned size",
            "0.807",
            near=FEW,
            tried="80 windows a store: how often does the planned switchback find the effect?",
            right="80% or more",
            verdict="right",
        ),
        # A reading of the words: the power found less the power the plan says.
        "200": Figure(
            LATER,
            "coin at 0.3, 200 windows, power found less power said",
            "right at 200",
            value=0.0,
            rounding=0.005,
            tried="200 windows a store: how far is the plan's claimed chance from the true one?",
            right="0%",
            verdict="right",
        ),
    },
)
def coin_windows_found(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """Experiments of the planned size, each unit at a level of its own."""
    result = {}
    for windows, effect in ((20, 1.0), (80, 0.5), (200, 0.32)):
        units, _, alpha = _coin_plan(windows, effect)
        level = 50 + 3 * np.sin(np.arange(units)).repeat(windows * COIN.periods)
        names = [f"u{i:04}" for i in range(units)]
        found = 0
        for _ in range(runs):
            schedule, table = _drawn(COIN, names, windows, int(rng.integers(2**60)))
            treated = (table["arm"] != "control").to_numpy()
            y = level + 2.0 * rng.normal(size=len(table)) + effect * treated
            row = _row(table, y, schedule)
            found += row.p_value is not None and row.p_value < alpha
        result[str(windows)] = share(found, runs)
    hits = result["200"]
    result["200"] = Measured(hits.value - _coin_plan(200, 0.32)[1], hits.error)
    return result


def _zeros(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """9 values in 10 are zero, the rest lognormal times 3."""
    return np.where(rng.random(shape) < 0.1, 3 * np.exp(rng.normal(size=shape)), 0.0)


def _zeros_case(*, shared: bool):
    """4 of 5 periods treated; the pilot's size, the planned size and the effect planned for."""
    law = incr.switchback.FixedCount(
        periods=5, treated={"t": 4}, shared=shared, washout=0, observe=1
    )
    pilot, (units, cycles) = ((3, 30), (3, 60)) if shared else ((12, 6), (25, 6))
    # Of one value of `_zeros`.
    variance = 9 * (0.1 * math.e**2 - 0.01 * math.e)
    # 2.95 standard errors of the difference, for a power near 0.8.
    effect = 2.95 * math.sqrt(variance * (1 / 4 + 1) / (units * cycles))
    return law, pilot, (units, cycles), effect


ZERO_CLAIM = Figure(
    GUIDE,
    "90% zeros, 4 of 5 treated, power the plan says, own schedules",
    "0.86",
    near="90% zeros and 4 of 5",
    also=((LATER, ZEROS),),
)


@study(
    runs=10_000,
    figures={
        "own": ZERO_CLAIM,
        "shared": replace(
            ZERO_CLAIM,
            claim="90% zeros, 4 of 5 treated, power the plan says, one schedule",
        ),
    },
)
def mostly_zero_claimed(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """One plan from each pilot, at the planned size; the figure is the pilots' mean."""
    result = {}
    for name, shared in (("own", False), ("shared", True)):
        law, (units, cycles), (planned_units, planned_cycles), effect = _zeros_case(shared=shared)
        names = [f"u{i:03}" for i in range(units)]
        says = []
        for _ in range(runs):
            schedule, table = _drawn(law, names, cycles, int(rng.integers(2**32)))
            y = _zeros(rng, (units, cycles, law.periods)).ravel().round(3)
            pilot = incr.Baseline.from_data(
                table.with_columns(y=pl.Series(y)), incr.mean("y"), design=schedule
            )
            plan = incr.power(pilot, diff=effect, units=planned_units, cycles=planned_cycles)
            says.append(plan.power)
        result[name] = average(says)
    return result


@study(
    runs=2_000,
    figures={
        "own": Figure(
            GUIDE,
            "90% zeros, 4 of 5 treated, power of the planned size",
            "0.73",
            near="90% zeros and 4 of 5",
            also=((LATER, ZEROS),),
            tried="25 stores, each on its own schedule, plan claims 86%: how often is the effect "
            "found?",
            right="86%",
            verdict="too low",
        ),
    },
)
def mostly_zero_power(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """Experiments of the planned size with the effect planned for, each store's own schedules."""
    law, _, (units, cycles), effect = _zeros_case(shared=False)
    names = [f"u{i:03}" for i in range(units)]
    found = 0
    for _ in range(runs):
        schedule, table = _drawn(law, names, cycles, int(rng.integers(2**32)))
        treated = (table["arm"] != "control").to_numpy()
        y = _zeros(rng, (len(table),)) + effect * treated
        row = _row(table, y, schedule)
        found += row.p_value is not None and row.p_value < 0.05
    return {"own": share(found, runs)}


# Rare events and uneven shares, and the values a switchback's tests miss on


def _passes(
    law,
    units: int,
    cycles: int,
    runs: int,
    rng: np.random.Generator,
    value: Callable[[np.ndarray], np.ndarray],
    metric,
    truth: float,
) -> tuple[Measured, Measured]:
    """How often the interval holds the true effect, and how often a guardrail passes whose margin
    is that effect: it should in 5% of runs at most."""
    guard = replace(
        metric,
        name="guard",
        role="guardrail",
        better="higher" if truth < 0 else "lower",
        margin_diff=abs(truth),
    )
    rows, passed = [], 0
    for _ in range(runs):
        plain, guarded = _compared(law, units, cycles, rng, value, metric, guard)
        rows.append(plain)
        passed += guarded.finding == "no_worse"  # a row beyond its margin is tested the other way
    return held(rows, "diff", truth), share(passed, runs)


def _events(rng: np.random.Generator, control: float, treatment: float):
    return lambda treated: rng.random(len(treated)) < np.where(treated, treatment, control)


@study(
    runs=1_000,
    figures={
        "held": Figure(
            LIMITS,
            "fixed count 1 of 4, rare events, interval holds the truth",
            "94.2%",
            near="with the arm in 1 of 4 periods",
            also=(
                (METHOD, "conversion 2% → 3%, fixed count 1 of 4"),
                (GUIDE, "with the arm in 1 of 4 periods"),
            ),
            tried="1 period in 4 treated, 6 cycles, events in 2% of windows against 3%: how often does the interval hold the truth?",
            right="95%",
            verdict="a little low",
        ),
        "passed": Figure(
            LIMITS,
            "fixed count 1 of 4, rare events, guardrail at the true effect passes",
            "26.0%",
            near="With few windows that have an event",
            also=(
                (METHOD, "conversion 2% → 3%, fixed count 1 of 4"),
                (GUIDE, "with the arm in 1 of 4 periods"),
            ),
            tried="The same, the guardrail's margin being the true change: how often does it pass?",
            right="5% or less",
            verdict="far too high",
        ),
        "shared": Figure(
            LIMITS,
            "fixed count 2 of 3 shared, rare events, interval holds the truth",
            "88.5%",
            near="a fixed count shared by 6 stores",
            also=((METHOD, "shared fixed count 2 of 3"),),
            tried="One schedule for all 6, 2 periods in 3 treated, 12 cycles, 3% against 2%: how often does the interval hold the truth?",
            right="95%",
            verdict="too low",
        ),
    },
)
def fixed_count_rare_events(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """6 stores; 6 cycles of their own with 2% of windows an event against 3%, or 12 shared blocks
    with 3% against 2%."""
    metric = incr.conversion("y")
    value = _events(rng, 0.02, 0.03)
    covered, passed = _passes(_fixed(4, 1, shared=False), 6, 6, runs, rng, value, metric, 0.01)
    value = _events(rng, 0.03, 0.02)
    shared, _ = _passes(_fixed(3, 2, shared=True), 6, 12, runs, rng, value, metric, -0.01)
    return {"held": covered, "passed": passed, "shared": shared}


@study(
    runs=1_000,
    figures={
        "0.5": Figure(
            LIMITS,
            "spend with a long tail, pairs at 0.5, interval holds the truth",
            "82.8%",
            near="with a long tail",
            also=((METHOD, "with a long tail"),),
            tried="Spend with a long tail, 6 cycles of pairs: how often does the interval hold the truth?",
            right="95%",
            verdict="far too low",
        ),
        "0.8": Figure(
            LIMITS,
            "spend with a long tail, pairs at 0.8, interval holds the truth",
            "80.1%",
            near="with a long tail",
            also=((METHOD, "with a long tail"),),
        ),
        "passed": Figure(
            LIMITS,
            "spend with a long tail, guardrail at the true effect passes",
            "25%",
            near="With few windows that have an event",
            kind="at most",
            tried="Spend with a long tail, the margin being the true change: how often does the guardrail pass?",
            right="5% or less",
            verdict="far too high",
        ),
    },
)
def long_tailed_spend(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """Spend in 5% of control windows and 3% of treated ones, lognormal with a log-sd of 1.5; 6
    stores of 6 cycles."""

    def spend(treated: np.ndarray) -> np.ndarray:
        bought = rng.random(len(treated)) < np.where(treated, 0.03, 0.05)
        return np.where(bought, np.round(rng.lognormal(0.0, 1.5, len(treated)), 4), 0.0)

    truth = -0.02 * math.exp(1.5**2 / 2)
    result, passed = {}, []
    for name in ("0.5", "0.8"):
        law = _pairs(float(name))
        result[name], guard = _passes(law, 6, 6, runs, rng, spend, incr.mean("y"), truth)
        passed.append(guard)
    return result | {"passed": max(passed)}


@study(
    runs=2_000,
    figures={
        "rare 0.2": Figure(
            LIMITS,
            "coin at 0.2, rare events rising in the rarer arm, interval holds the truth",
            "73.4%",
            near="rarer arm's events rise",
            also=((GUIDE, "the rarer arm's events rise"),),
            tried="8 stores of 12 windows, events rising from 2% of windows to 5%: how often does the interval hold the truth?",
            right="95%",
            verdict="far too low",
        ),
        "rare 0.5": Figure(
            GUIDE,
            "coin at 0.5, the same events, interval holds the truth",
            "95.6%",
            near="the rarer arm's events rise",
            kind="at least",
            tried="Coin at one half, the same 8 stores: how often does the interval hold the truth?",
            right="95%",
            verdict="right",
        ),
        "skewed 0.2": Figure(
            LIMITS,
            "coin at 0.2, lognormal values in 4 stores, interval holds the truth",
            "92.7%",
            near="a skewed mean under a coin",
            also=((GUIDE, "skewed values under a coin"),),
            tried="4 stores of 40 windows, skewed values: how often does the interval hold the truth?",
            right="95%",
            verdict="a little low",
        ),
        "skewed 0.5": Figure(
            GUIDE,
            "coin at 0.5, lognormal values in 4 stores, interval holds the truth",
            "95.5%",
            near="skewed values under a coin",
            kind="at least",
        ),
    },
)
def coins_missed(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """8 stores of 12 windows with 2% of control windows an event against 5%; and 4 stores of 40
    windows of lognormal values without an effect. Rows without an interval are left out."""
    result = {}
    rare = _events(rng, 0.02, 0.05)
    for name in ("0.2", "0.5"):
        law = _coin(float(name))
        rows = [_compared(law, 8, 12, rng, rare, incr.conversion("y"))[0] for _ in range(runs)]
        result[f"rare {name}"] = held(rows, "diff", 0.03)
        rows = [
            _compared(law, 4, 40, rng, lambda t: rng.lognormal(size=len(t)), incr.mean("y"))[0]
            for _ in range(runs)
        ]
        result[f"skewed {name}"] = held(rows, "diff")
    return result


@study(
    runs=2_000,
    figures={
        "held": Figure(
            LIMITS,
            "ratio, 8 stores of one cycle drawn at 0.8, interval holds the truth",
            "91.4%",
            near="a ratio in a switchback",
            tried="A ratio, one order drawn 8 times in 10: how often does the interval hold the truth?",
            right="95%",
            verdict="a little low",
        ),
    },
)
def ratio_few_stores(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """Orders' value over orders, a store's own level in both, no effect."""
    law, metric = _pairs(0.8), incr.ratio("y", "w")
    rows = []
    for _ in range(runs):
        schedule, table = _drawn(law, _names(8), 1, int(rng.integers(2**32)))
        store = np.repeat(rng.lognormal(0, 0.3, 8), law.periods * law.steps)
        orders = 1 + rng.poisson(5 * store)
        value = orders * 10 * rng.lognormal(0, 0.3, len(table))
        table = table.with_columns(w=pl.Series(orders), y=pl.Series(value.round(4)))
        rows.append(incr.analyze(table, design=schedule, metrics=[metric]).row())
    return {"held": held(rows, "diff")}


# Plans against what their size finds


def _plan_row(
    claim: str,
    near: str,
    shown: str,
    *also: tuple[str, str],
    tried: str | None = None,
    right: str | None = None,
    verdict: str | None = None,
) -> Figure:
    return Figure(
        GUIDE, claim, shown, near=near, also=also, tried=tried, right=right, verdict=verdict
    )


TEN = (SIZING, "pairs 10 × 1")


@study(
    runs=1_000,
    figures={
        "pairs 6": _plan_row(
            "plan of 60%, pairs at 0.5, 6 stores x 1, found",
            "pairs at 0.5: 6",
            "0.54",
            tried="6 stores, each running both once, plan says 60%: how often is the effect found?",
            right="60%",
            verdict="a little low",
        ),
        "pairs 8": _plan_row(
            "plan of 60%, pairs at 0.5, 8 stores x 4, found",
            "pairs at 0.5: 8",
            "0.59",
            tried="8 stores of 4 cycles, plan says 60%: how often is the effect found?",
            right="60%",
            verdict="right",
        ),
        "uneven": _plan_row(
            "plan of 60%, pairs at 0.8, 6 stores x 1, found",
            "pairs at 0.8: 6",
            "0.21",
            tried="6 stores, one order drawn 8 times in 10, plan says 60%: how often is the effect found?",
            right="60%",
            verdict="far too low",
        ),
        "shared": _plan_row(
            "plan of 60%, shared at 0.5, 6 blocks, found",
            "shared order at 0.5: 6",
            "0.51",
            tried="3 stores sharing 6 cycles, plan says 60%: how often is the effect found?",
            right="60%",
            verdict="too low",
        ),
        "shared uneven": _plan_row("shared at 0.8, 6 blocks, found", "shared order at 0.8", "0.31"),
    },
)
def plans_found(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """A plan for 60% power from the true spread, and experiments of that size with that effect:
    normal values with a level for every unit and cycle."""
    designs = {
        "pairs 6": (_pairs(), 6, 1),
        "pairs 8": (_pairs(), 8, 4),
        "uneven": (_pairs(0.8), 6, 1),
        "shared": (_pairs(shared=True), 3, 6),
        "shared uneven": (_pairs(0.8, shared=True), 3, 6),
    }
    result = {}
    for name, (law, units, cycles) in designs.items():
        # Of one cycle's treated less control: averaged over the units of a shared schedule, which
        # has no cycles or units of its own to give.
        sd = math.sqrt(2 / (units if law.shared else cycles))
        own = (None, None) if law.shared else (cycles, units)
        base = cast(incr.Baseline, incr.switchback.Baseline.orders(law, sd, cycles=own[0]))
        plan = cast(
            incr.switchback.SwitchbackPlan,
            # An uneven shared order of 6 blocks has 60% power at no effect: 3 is planned for.
            incr.power(base, diff=3.0, cycles=cycles)
            if name == "shared uneven"
            else incr.mde(base, power=0.6, units=own[1], cycles=cycles),
        )
        effect, usable = cast(float, plan.diff), 1.0 - cast(float, plan.unusable)
        level = rng.normal(size=units).repeat(cycles * law.periods)
        turn = np.tile(np.arange(cycles).repeat(law.periods), units)

        def value(treated, level=level, turn=turn, effect=effect):
            return level + turn + effect * treated + rng.normal(size=len(treated))

        found = _found(law, units, cycles, runs, rng, value, incr.mean("y"))
        if law.shared:  # a plan counts a schedule that cannot be analysed as not found
            found = Measured(found.value * usable, cast(float, found.error) * usable)
        result[name] = found
    return result


RARE = ((10, 1, 0.2, 0.8), (12, 4, 0.01, 0.11))


@study(
    runs=1,
    figures={
        "10": _plan_row(
            "conversion 20% to 80%, 10 stores, power said", "20% raised to 80%", "0.84", TEN
        ),
        "12": _plan_row("conversion 1% to 11%, 12 stores, power said", "1% raised to 11%", "0.49"),
        "shared": _plan_row(
            "shared at 0.8, 6 blocks, effect 3, power said", "shared order at 0.8", "0.51"
        ),
    },
)
def plans_said(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """What the formula promises; nothing is drawn."""
    result = {}
    for units, cycles, control, treatment in RARE:
        base = incr.switchback.Baseline.conversion(_pairs(), control)
        plan = incr.power(
            cast(incr.Baseline, base), diff=treatment - control, units=units, cycles=cycles
        )
        result[str(units)] = Measured(plan.power)
    base = incr.switchback.Baseline.orders(_pairs(0.8, shared=True), math.sqrt(2 / 3))
    plan = incr.power(cast(incr.Baseline, base), diff=3.0, cycles=6)
    result["shared"] = Measured(plan.power)
    return result


@study(
    runs=1_000,
    figures={
        "has 10": _plan_row(
            "conversion 20% to 80%, 10 stores, power found",
            "20% raised to 80%",
            "0.55",
            TEN,
            tried="10 stores, once each, a rate from 20% to 80%, plan says 84%: how often is it found?",
            right="84%",
            verdict="far too low",
        ),
        "has 12": _plan_row(
            "conversion 1% to 11%, 12 stores, power found",
            "1% raised to 11%",
            "0.30",
            tried="12 stores of 4 cycles, a rate from 1% to 11%, plan says 49%: how often is it found?",
            right="49%",
            verdict="far too low",
        ),
    },
)
def plans_of_rare_conversions(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """Pairs at 0.5: what experiments of the sizes above find."""
    result = {}
    for units, cycles, control, treatment in RARE:
        value = _events(rng, control, treatment)
        result[f"has {units}"] = _found(
            _pairs(), units, cycles, runs, rng, value, incr.conversion("y")
        )
    return result


SECTIONS = (
    Section(
        "Switchbacks: with only a few stores, can the interval be trusted?",
        "In a switchback each store takes turns between treatment and control. We made up "
        "{runs} switchbacks with 8 stores, each running both once. Nothing truly changed, and "
        "the result was a ratio: revenue over orders.",
        (ratio_few_stores,),
        "A mean or a conversion is tested over the schedules that could have been drawn. With 4 "
        "stores that each run both once its row usually shows no interval, and says how many "
        "cycles would do.",
    ),
    Section(
        "Switchbacks: with rare events or lopsided values, can the interval be trusted?",
        "A window is one period of one store. We made up {runs} switchbacks in which a coin "
        "picked each window's arm, treating 1 in 5 unless a row says one half. Unless a row "
        "says otherwise there were 20 stores of 20 windows each and no real effect.",
        (rare_events, coins_missed),
        "A note appears when too few windows have an event, or too few have none. No note "
        "appears for mostly zero or skewed values. A coin at one half avoids the rare-event "
        "problem.",
    ),
    Section(
        "Switchbacks: with rare purchases, can the interval and a guardrail be trusted?",
        "We made up {runs} switchbacks of 6 stores in which purchases were rare and did differ "
        "between the arms. A guardrail whose margin is that true difference should pass in at "
        "most 5% of them.",
        (fixed_count_rare_events, long_tailed_spend),
        "Where the arms hold unequal shares of the periods, a conversion's row carries a note "
        "when one has few events. Spend carries none. Student's t alone does no better.",
    ),
    Section(
        "Switchbacks: can a plan from a small pilot be trusted?",
        "Each store ran both arms 6 times, in random order. From each of {runs} made-up "
        "pilots we asked how many stores would find the true effect 80% of the time, then "
        "made up one experiment of that size.",
        (small_pilots,),
        "The plans from 4 and 5 stores claimed a chance of {says 4} and {says 5}. Below 10 "
        "stores the plan carries a note that says how far off the size can be.",
    ),
    Section(
        "Switchbacks: with few periods or rare conversions, can a plan be trusted?",
        "The spread was given to the plan as it truly is. We asked for the chance it gives to "
        "find an effect, then made up {runs} experiments of the planned size.",
        (plans_found, plans_said, plans_of_rare_conversions),
        "The plans that fell short carry a note that the test can find less than they say.",
    ),
    Section(
        "Switchbacks: with a coin per window, can a plan be trusted?",
        "A coin treated 30% of windows. We asked for plans with an 80% chance to find the "
        "effect, then made up {runs} experiments of each planned size, every store at its "
        "own level.",
        (coin_windows_claimed, coin_windows_found),
        "With few windows a store the plan claims more than it delivers, and carries a note.",
    ),
    Section(
        "Switchbacks: when most windows are zero, can a plan be trusted?",
        "9 windows in 10 were zero and 4 of 5 periods were treated. From each of {runs} "
        "made-up pilots we asked how often an experiment of a set size finds the effect, "
        "then made up experiments of that size.",
        (mostly_zero_claimed, mostly_zero_power),
        "No note warns that the plan claims too much.",
    ),
)
