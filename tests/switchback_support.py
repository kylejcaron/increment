"""Schedules, their made-up tables and the plain sums of them that the switchback tests share."""

from datetime import date

import numpy as np
import polars as pl

import increment as incr
from increment.switchback import Coin, FixedCount, Paired, draw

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
