"""The simulated figures of the switchback intervals: docs/guides/switchbacks.md and its repeats."""

import math

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, Measured, share, study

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
