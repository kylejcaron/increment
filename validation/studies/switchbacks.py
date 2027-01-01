"""The simulated figures of switchback intervals and plans: docs/guides/switchbacks.md and
repeats."""

import math
from dataclasses import replace
from typing import cast

import numpy as np
import polars as pl
from scipy import stats

import increment as incr
from validation._report import Figure, Measured, Section, average, held, share, study

GUIDE = "docs/guides/switchbacks.md"
SMALL = "docs/guides/small-samples.md"
LIMITS = "docs/limitations.md"
DIFFERENCES = "docs/differences.md"
LATER = "docs/development/later.md"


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


@study(
    runs=1_000,
    figures={
        "mean": Figure(
            GUIDE,
            "eight stores, mean, 95% interval holds the truth",
            "96%",
            tried="8 stores, a mean, the two orders equally likely: how often does the interval hold "
            "the truth?",
            right="95%",
            verdict="right",
            near="With eight stores",
        ),
        "ratio": Figure(
            LIMITS,
            "four stores, ratio, 95% interval holds the truth",
            "87%",
            tried="4 stores, a ratio, the two orders equally likely: how often does the interval "
            "hold the truth?",
            right="95%",
            verdict="too low",
            near="a ratio in a switchback of four",
            also=(
                (SMALL, "A ratio in a switchback of four"),
                (LATER, "87% instead of 95%"),
            ),
        ),
        "ratio at 0.8": Figure(
            LIMITS,
            "eight stores, ratio, order drawn at 0.8, interval holds the truth",
            "80%",
            tried="8 stores, a ratio, one order drawn 8 times in 10: how often does the interval "
            "hold the truth?",
            right="95%",
            verdict="far too low",
            near="with the order drawn at 0.8",
            also=((LATER, "80% with eight"),),
        ),
    },
)
def few_stores(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """One cycle per store; a period effect, and noise in treated steps only."""
    mean, ratio = incr.mean("y"), incr.ratio("y", "one")
    result = {}
    for name, stores, chance, metric in (
        ("mean", 8, 0.5, mean),
        ("ratio", 4, 0.5, ratio),
        ("ratio at 0.8", 8, 0.8, ratio),
    ):
        law = incr.switchback.Paired(shared=False, washout=1, observe=3, probability=chance)
        rows = []
        for _ in range(runs):
            names = [f"u{i:02}" for i in range(stores)]
            schedule, table = _drawn(law, names, 1, int(rng.integers(2**32)))
            treated = (table["arm"] != "control").to_numpy()
            y = 2.0 + 2.0 * table["period"].to_numpy() + treated * rng.normal(size=len(table))
            table = table.with_columns(y=pl.Series(y), one=pl.lit(1.0))
            rows.append(incr.analyze(table, design=schedule, metrics=[metric]).row())
        result[name] = held(rows, "diff")
    return result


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
    runs=400,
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
    """Pilots of 6 cycles of normal values; the plan they give for an effect of 1.5.

    The true power is exact: a t test on one contrast a unit, of known spread.
    """
    law = incr.switchback.Paired(shared=False, washout=0, observe=1)
    effect, noise, cycles = 1.5, 4.0, 6
    spread = noise * math.sqrt(2 / cycles)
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
            df, center = needed - 1, effect / spread * math.sqrt(needed)
            cut = stats.t.isf(alpha / 2, df)
            says.append(said)
            has.append(float(stats.nct.sf(cut, df, center) + stats.nct.cdf(-cut, df, center)))
        if units < 12:
            result[f"says {units}"] = average(says)
        result[f"has {units}"] = average(has)
    return result


STEPS = "p-values come in large steps"


@study(
    runs=2_000,
    figures={
        "says 6": Figure(GUIDE, "six stores of one cycle, power the plan says", "0.69", near=STEPS),
        "has 6": Figure(
            GUIDE,
            "six stores of one cycle, power found",
            "0.60",
            near=STEPS,
            tried="6 stores of one cycle, plan claims 69%: how often is the effect found?",
            right="69%",
            verdict="a little low",
        ),
        "says 8": Figure(
            GUIDE, "eight stores of one cycle, power the plan says", "0.92", near=STEPS
        ),
        "has 8": Figure(
            GUIDE,
            "eight stores of one cycle, power found",
            "0.91",
            near=STEPS,
            tried="8 stores of one cycle, plan claims 92%: how often is the effect found?",
            right="92%",
            verdict="right",
        ),
    },
)
def one_cycle(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """A mean of sd 1 a window and an effect of 2, from a baseline that is right."""
    law = incr.switchback.Paired(shared=False, washout=0, observe=1)
    baseline = incr.switchback.Baseline.orders(law, math.sqrt(2.0), cycles=1)
    result = {}
    for stores in (6, 8):
        names, found = [f"u{i}" for i in range(stores)], 0
        for _ in range(runs):
            schedule, table = _drawn(law, names, 1, int(rng.integers(2**32)))
            treated = (table["arm"] != "control").to_numpy()
            row = _row(table, 10.0 + 2.0 * treated + rng.normal(size=len(table)), schedule)
            found += row.finding in ("higher", "lower")
        plan = incr.power(cast(incr.Baseline, baseline), diff=2.0, units=stores, cycles=1)
        result[f"says {stores}"] = Measured(plan.power)
        result[f"has {stores}"] = share(found, runs)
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
    # Of one value of `_zeros`. Exact, where the first measurement simulated it: true power
    # 0.799 for 0.802.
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


ZERO_POWER = Figure(
    GUIDE,
    "90% zeros, 4 of 5 treated, power of the planned size, own schedules",
    "0.77",
    near="90% zeros and 4 of 5",
    also=((LATER, ZEROS),),
    tried="25 stores, each on its own schedule, plan claims 86%: how often is the effect found?",
    right="86%",
    verdict="a little low",
)


@study(
    runs=2_000,
    figures={
        "own": ZERO_POWER,
        "shared": replace(
            ZERO_POWER,
            claim="90% zeros, 4 of 5 treated, power of the planned size, one schedule",
            tried="3 stores sharing one schedule, plan claims 86%: how often is the effect found?",
        ),
    },
)
def mostly_zero_power(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """Experiments of the planned size with the effect planned for."""
    result = {}
    for name, shared in (("own", False), ("shared", True)):
        law, _, (units, cycles), effect = _zeros_case(shared=shared)
        names = [f"u{i:03}" for i in range(units)]
        found = 0
        for _ in range(runs):
            schedule, table = _drawn(law, names, cycles, int(rng.integers(2**32)))
            treated = (table["arm"] != "control").to_numpy()
            y = _zeros(rng, (len(table),)) + effect * treated
            row = _row(table, y, schedule)
            found += row.p_value is not None and row.p_value < 0.05
        result[name] = share(found, runs)
    return result


SECTIONS = (
    Section(
        "Switchbacks: with only a few stores, can the interval be trusted?",
        "In a switchback each store takes turns between treatment and control. We made up "
        "{runs} switchbacks with 4 or 8 stores, each running both once, in random order. Nothing "
        "truly changed; results drifted over time and were noisy only under treatment.",
        (few_stores,),
        "A mean is tested over the orders the stores could have had; with 4 stores those are too "
        "few, and it shows no interval. A ratio is not tested so yet, and carries a note below 20 "
        "stores. Way out: more stores, an order drawn at one half, or a coin toss for each store "
        "and period (incr.switchback.Coin).",
    ),
    Section(
        "Switchbacks: with rare events or lopsided values, can the interval be trusted?",
        "We made up {runs} switchbacks of 20 stores with no real effect. A window is one "
        "period of one store, and each store had 20. A coin picked each window's arm, "
        "treating 1 in 5 unless a row says one half.",
        (rare_events,),
        "A note appears when too few windows have an event, or too few have none. No note "
        "appears for mostly zero or skewed values. A coin at one half avoids the rare-event "
        "problem.",
    ),
    Section(
        "Switchbacks: can a plan from a small pilot be trusted?",
        "Each store ran both arms 6 times, in random order. From each of {runs} made-up "
        "pilots we asked how many stores would find the true effect 80% of the time; the "
        "true chance of each answer is worked out exactly.",
        (small_pilots,),
        "The plans from 4 and 5 stores claimed a chance of {says 4} and {says 5}. Below 10 "
        "stores the plan carries a note that says how far off the size can be.",
    ),
    Section(
        "Switchbacks: with few stores of one cycle, can a plan be trusted?",
        "Each store ran both arms once. We asked how often an effect of two standard deviations "
        "would be found, then made up {runs} experiments of each size.",
        (one_cycle,),
        "With six stores the test has 64 orders to go by, and its p-values come in large steps.",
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
