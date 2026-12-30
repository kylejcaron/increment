"""The simulated figures of switchback intervals and plans: docs/guides/switchbacks.md and repeats."""

import math
from dataclasses import replace
from typing import cast

import numpy as np
import polars as pl
from scipy import stats

import increment as incr
from validation._report import Figure, Measured, average, share, study

GUIDE = "docs/guides/switchbacks.md"
SMALL = "docs/guides/small-samples.md"
LIMITS = "docs/limitations.md"
DIFFERENCES = "docs/differences.md"
LATER = "docs/development/later.md"


def _steps(
    rng: np.random.Generator, law, units: int, cycles: int
) -> tuple[incr.switchback.Schedule, pl.DataFrame]:
    """A newly drawn schedule with a row for each of its steps."""
    schedule = incr.switchback.draw(
        law,
        units=[f"u{i:02}" for i in range(units)],
        cycles=cycles,
        seed=int(rng.integers(2**32)),
        control="control",
    )
    steps = pl.DataFrame({"step": range(law.steps)})
    return schedule, schedule.to_frame("polars").join(steps, how="cross")


@study(
    runs=512,
    figures={
        "0.5": Figure(
            GUIDE,
            "four stores, 95% interval holds the truth, where there is an interval",
            "87%",
            near="With four stores",
            also=(
                (SMALL, "A switchback in four stores"),
                (LIMITS, "a switchback in four stores"),
                (LATER, "87% instead of 95%"),
            ),
        ),
        "0.8": Figure(
            GUIDE,
            "four stores, order drawn at 0.8, interval holds the truth, where there is an interval",
            "59%",
            near="With four stores",
            also=((LIMITS, "with the order drawn at 0.8"), (LATER, "59% when the order")),
        ),
    },
)
def four_stores(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """One cycle per store; a period effect, and noise in treated steps only."""
    result = {}
    for name in ("0.5", "0.8"):
        law = incr.switchback.Paired(shared=False, washout=1, observe=3, probability=float(name))
        held = intervals = 0
        for _ in range(runs):
            schedule, table = _steps(rng, law, units=4, cycles=1)
            treated = (table["arm"] != "control").to_numpy()
            y = 2.0 + 2.0 * table["period"].to_numpy() + treated * rng.normal(size=len(table))
            (row,) = incr.analyze(
                table.with_columns(y=pl.Series(y)), design=schedule, metrics=[incr.mean("y")]
            ).rows
            if row.diff_lower is None or row.diff_upper is None:
                continue
            intervals += 1
            held += row.diff_lower <= 0 <= row.diff_upper
        result[name] = share(held, intervals)
    return result


@study(
    runs=4_000,
    figures={
        "held": Figure(
            GUIDE,
            "coin at 0.2, event in 1 of 20 windows, interval holds the truth, where there is an interval",
            "92% of the 95% intervals",
            value=0.92,
            rounding=0.005,
        ),
        "lower": Figure(GUIDE, "coin at 0.2, rare event, interval says lower", "7.9%"),
        "higher": Figure(GUIDE, "coin at 0.2, rare event, interval says higher", "0.4%"),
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
        ),
        "skewed": Figure(
            GUIDE,
            "coin at 0.2, lognormal values, interval holds the truth, where there is an interval",
            "strongly skewed (94%)",
            value=0.94,
            rounding=0.005,
        ),
        # The values of the next two are a reading of the words: nearly every miss on one side.
        "zeros side": Figure(
            GUIDE,
            "coin at 0.2, 90% zeros, share of the misses that say lower",
            "miss the same way",
            kind="at least",
            value=0.9,
        ),
        "skewed side": Figure(
            GUIDE,
            "coin at 0.2, lognormal values, share of the misses that say lower",
            "miss the same way",
            kind="at least",
            value=0.9,
        ),
        # The words deny both halves of the problem, so two readings: coverage at the promised
        # 95%, and misses split evenly between the sides.
        "even": Figure(
            GUIDE,
            "coin at 0.5, rare event, interval holds the truth, where there is an interval",
            "has no such problem",
            value=0.95,
            rounding=0.005,
        ),
        "even side": Figure(
            GUIDE,
            "coin at 0.5, rare event, share of the misses that say lower",
            "has no such problem",
            value=0.5,
            rounding=0.05,
        ),
    },
)
def rare_events(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """20 stores, 20 windows of one step each, no effect."""
    uneven, even = (
        incr.switchback.Coin(probability=p, shared=False, washout=0, observe=1) for p in (0.2, 0.5)
    )
    metrics = [incr.conversion("event"), incr.mean("zeros"), incr.mean("skewed")]
    names = tuple(metric.name for metric in metrics)
    held = dict.fromkeys((*names, "even"), 0)
    intervals = dict.fromkeys(held, 0)
    lower = dict.fromkeys(held, 0)  # misses: the whole interval below the truth
    higher = dict.fromkeys(held, 0)
    for _ in range(runs):
        schedule, table = _steps(rng, uneven, units=20, cycles=20)
        n = len(table)
        table = table.with_columns(
            event=pl.Series(rng.random(n) < 0.05),
            zeros=pl.Series(np.where(rng.random(n) < 0.1, rng.exponential(10, n), 0.0)),
            skewed=pl.Series(rng.lognormal(size=n)),
        )
        rows = incr.analyze(table, design=schedule, metrics=metrics).rows
        schedule, table = _steps(rng, even, units=20, cycles=20)
        table = table.with_columns(event=pl.Series(rng.random(len(table)) < 0.05))
        rows = (*rows, *incr.analyze(table, design=schedule, metrics=metrics[:1]).rows)
        for name, row in zip(held, rows, strict=True):  # rows come as the metrics do
            if row.diff_lower is None or row.diff_upper is None:
                continue
            intervals[name] += 1
            held[name] += row.diff_lower <= 0 <= row.diff_upper
            lower[name] += row.diff_upper < 0
            higher[name] += row.diff_lower > 0
    side = {}
    for name in held:
        missed = lower[name] + higher[name]
        # A short run can miss nothing: no share then, and NaN reads `moved`.
        side[name] = share(lower[name], missed) if missed else Measured(math.nan, math.nan)
    coverage = {name: share(held[name], intervals[name]) for name in held}
    return {
        "held": coverage["event"],
        "lower": share(lower["event"], intervals["event"]),
        "higher": share(higher["event"], intervals["event"]),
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


def _drawn(
    law, units: list[str], cycles: int, seed: int
) -> tuple[incr.switchback.Schedule, pl.DataFrame]:
    """A schedule of a law with one step a period, and its rows in unit, cycle, period order."""
    schedule = incr.switchback.draw(law, units=units, cycles=cycles, seed=seed, control="control")
    return schedule, schedule.to_frame("polars").with_columns(step=pl.lit(0))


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
            GUIDE, "pilot of pairs, 4 stores, power the plan says", "0.82", near=PAIRS
        ),
        "has 4": Figure(GUIDE, "pilot of pairs, 4 stores, true power", "0.67", near=PAIRS),
        "has 12": Figure(GUIDE, "pilot of pairs, 12 stores, true power", "0.75", near=PAIRS),
        "has 20": Figure(GUIDE, "pilot of pairs, 20 stores, true power", "0.79", near=PAIRS),
        "says 5": Figure(
            LATER, "pilot of pairs, 5 units, power the plan says", "0.82", near=FEW_PILOT
        ),
        "has 5": Figure(LATER, "pilot of pairs, 5 units, true power", "0.69", near=FEW_PILOT),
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


def _coin() -> incr.switchback.Coin:
    return incr.switchback.Coin(probability=0.3, shared=False, washout=0, observe=1)


def _coin_plan(windows: int, effect: float) -> tuple[int, float, float]:
    """The size for a coin at 0.3 and windows of standard deviation 2."""
    baseline = incr.switchback.Baseline.windows(_coin(), 2.0)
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
        "80": Figure(LATER, "coin at 0.3, 80 windows, power the plan says", "0.824", near=FEW),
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
        ),
        "80": Figure(
            LATER, "coin at 0.3, 80 windows, power of the planned size", "0.807", near=FEW
        ),
        # A reading of the words: the power found less the power the plan says.
        "200": Figure(
            LATER,
            "coin at 0.3, 200 windows, power found less power said",
            "right at 200",
            value=0.0,
            rounding=0.005,
        ),
    },
)
def coin_windows_found(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """Experiments of the planned size, each unit at a level of its own."""
    law = _coin()
    result = {}
    for windows, effect in ((20, 1.0), (80, 0.5), (200, 0.32)):
        units, _, alpha = _coin_plan(windows, effect)
        level = 50 + 3 * np.sin(np.arange(units)).repeat(windows * law.periods)
        names = [f"u{i:04}" for i in range(units)]
        found = 0
        for _ in range(runs):
            schedule, table = _drawn(law, names, windows, int(rng.integers(2**60)))
            treated = (table["arm"] != "control").to_numpy()
            y = level + 2.0 * rng.normal(size=len(table)) + effect * treated
            (row,) = incr.analyze(
                table.with_columns(y=pl.Series(y)), design=schedule, metrics=[incr.mean("y")]
            ).rows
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
    variance = 9 * (0.1 * math.e**2 - 0.01 * math.e)  # of one value of `_zeros`
    # 2.95 standard errors of the difference, for a power near 0.8.
    effect = 2.95 * math.sqrt(variance * (1 / 4 + 1) / (units * cycles))
    return law, pilot, (units, cycles), effect


ZERO_CLAIM = Figure(
    GUIDE,
    "90% zeros, 4 of 5 treated, power the plan says, own schedules",
    "0.86 to 0.89",
    near="90% zeros and 4 of 5",
    also=((LATER, ZEROS),),
)


@study(
    runs=80,
    figures={
        "own": ZERO_CLAIM,
        "shared": replace(
            ZERO_CLAIM, claim="90% zeros, 4 of 5 treated, power the plan says, one schedule"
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
    "0.80",
    near="90% zeros and 4 of 5",
    also=((LATER, ZEROS),),
)


@study(
    runs=20_000,
    figures={
        "own": ZERO_POWER,
        "shared": replace(
            ZERO_POWER, claim="90% zeros, 4 of 5 treated, power of the planned size, one schedule"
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
            (row,) = incr.analyze(
                table.with_columns(y=pl.Series(y)), design=schedule, metrics=[incr.mean("y")]
            ).rows
            found += row.p_value is not None and row.p_value < 0.05
        result[name] = share(found, runs)
    return result
