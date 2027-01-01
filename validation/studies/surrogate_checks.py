"""Simulated figures of the checks of an index, printed in the guide and the limitations."""

from statistics import NormalDist
from typing import cast

import numpy as np
import polars as pl

import increment as incr
from increment.surrogate.record import ExperimentGap, IndexCheck
from validation._report import Figure, Measured, share, study

GUIDE, LIMITS = "docs/guides/long-term.md", "docs/limitations.md"
HELD, NEAR = "held a new experiment's gap", "The weights' numbers move together"
Z = NormalDist().inv_cdf(0.975)
PAST, PART = 50_000, 2_500  # past users of an index; users in each part of a check
CELLS = [(s, u) for s in (0.0, 0.5, 1.0, 3.0) for u in (False, True)]


def _covered(rng: np.random.Generator, past: int, spread: float, *, unequal: bool) -> bool:
    """Whether a further experiment's gap falls inside the allowance of `past` experiments."""
    if unequal:
        sizes = np.exp(rng.uniform(np.log(800.0), np.log(80_000.0), past)).round().astype(int)
    else:
        sizes = np.full(past, 16_000)
    se = np.sqrt(16_000 / sizes)
    diff = spread * rng.normal(size=past) + se * rng.normal(size=past)
    # the log and level fields are not used here
    gaps = tuple(
        ExperimentGap(f"e{k}", 1, n // 2, n - n // 2, float(d), float(e), None, None, None, None)
        for k, (n, d, e) in enumerate(zip(sizes.tolist(), diff, se, strict=True))
    )
    ends = IndexCheck("y", ("s1",), 0.0, (1.0,), 0.05, None, (), gaps).new_gap("diff")
    assert ends is not None  # four past experiments or more
    new = spread * rng.normal()
    return ends[0] <= new <= ends[1]


@study(
    runs=2000,
    figures={
        "four": Figure(GUIDE, "four past", "98 of 100", kind="at least", near=HELD),
        "thirty": Figure(GUIDE, "thirty past", "95 of 100", near=HELD),
        "least": Figure(LIMITS, "least, a hundred past", "92 of 100", near="Where exactly"),
    },
)
def allowance(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    four = [_covered(rng, 4, s, unequal=u) for _ in range(runs) for s, u in CELLS]
    thirty = [_covered(rng, 30, s, unequal=u) for _ in range(runs) for s, u in CELLS]
    least = [_covered(rng, 100, 0.5, unequal=False) for _ in range(runs)]
    return {
        "four": share(sum(four), len(four)),
        "thirty": share(sum(thirty), len(thirty)),
        "least": share(sum(least), len(least)),
    }


def _table(rng: np.random.Generator, treated: np.ndarray) -> pl.DataFrame:
    n = treated.size
    s1 = rng.normal(10.0, 3.0, n) + 0.5 * treated
    s2 = rng.normal(0.2, 0.4, n) + 0.05 * treated
    x = rng.normal(0.0, 1.0, n)
    y = 5.0 + 2.0 * s1 + 3.0 * s2 + 0.5 * x + rng.normal(0.0, 2.0, n)
    return pl.DataFrame({"y": y, "s1": s1, "s2": s2, "x": x, "arm": np.where(treated, "t", "c")})


@study(
    runs=200, figures={"uneven": Figure(GUIDE, "tenths, valid index", "5 of 100", near="as chance")}
)
def tenths(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    uneven = several = 0
    for _ in range(runs):
        past = _table(rng, np.zeros(PAST, dtype=bool))
        index = incr.surrogate.fit(past, outcome="y", short_term=["s1", "s2"], covariate=["x"])
        tables = {f"e{k}": _table(rng, rng.random(20_000) < 0.5) for k in range(12)}
        hit, count = incr.surrogate.check(index, tables, arm="arm", control="c").uneven()
        uneven, several = uneven + hit, several + count
    return {"uneven": share(uneven, several)}


def _shop(rng: np.random.Generator, n: int) -> pl.DataFrame:
    bought = rng.random(n) < 0.2
    spend = bought * rng.gamma(2.0, 25.0, n)
    before = rng.gamma(2.0, 10.0, n)
    repeat = bought * (60 + 12 * np.sqrt(spend)) * rng.gamma(4.0, 0.25, n)
    revenue = spend + repeat + 2 * before + rng.gamma(2.0, 5.0, n)
    names = ["revenue_180d", "revenue_14d", "bought_14d", "pre_revenue"]
    return pl.DataFrame(dict(zip(names, [revenue, spend, bought * 1.0, before], strict=True)))


def _lognormal(rng: np.random.Generator, n: int) -> pl.DataFrame:
    bought = rng.random(n) < 0.2
    s1, s2 = bought * rng.lognormal(0.0, 1.5, n), bought.astype(float)
    x = rng.normal(0.0, 1.0, n)
    y = 5.0 + 2.0 * s1 + 3.0 * s2 + 0.5 * x + rng.normal(0.0, 2.0, n)
    return pl.DataFrame({"y": y, "s1": s1, "s2": s2, "x": x})


def _flags(rng: np.random.Generator, make, outcome, short, cov) -> dict[str, bool]:
    """Which weights, the constant included, leave out zero in another part of users."""
    fit = incr.surrogate.fit(make(rng, PART), outcome=outcome, short_term=short, covariate=cov)
    check = incr.surrogate.check_users(fit, make(rng, PART))
    return {
        one.column: abs(one.change) > Z * one.change_se
        for one in check.weights
        if one.change is not None and one.change_se is not None
    }


@study(runs=2000, figures={"shop": Figure(GUIDE, "two of four, shop", "7 of 100", near=NEAR)})
def shop_checks(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    hits = 0
    for _ in range(runs):
        flags = _flags(rng, _shop, "revenue_180d", ["revenue_14d", "bought_14d"], ["pre_revenue"])
        hits += sum(flags.values()) >= 2
    return {"shop": share(hits, runs)}


@study(runs=2000, figures={"spend": Figure(GUIDE, "lognormal spend", "7 of 100", near=NEAR)})
def lognormal_checks(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    hits = sum(
        _flags(rng, _lognormal, "y", ["s1", "s2"], ["x"]).get("s1", False) for _ in range(runs)
    )
    return {"spend": share(hits, runs)}


def _many(rng: np.random.Generator, n: int) -> pl.DataFrame:
    values = rng.normal(1.0, 1.0, (n, 14))
    named = {f"c{j}": values[:, j] for j in range(14)}
    return pl.DataFrame({"y": values.sum(axis=1) + rng.normal(0.0, 1.0, n), **named})


@study(
    runs=1000,
    figures={"below": Figure(GUIDE, "inputs_shift below 0.1", "95 of 100", near="`inputs_shift`")},
)
def joint(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    names = [f"c{j}" for j in range(14)]
    below = 0
    for _ in range(runs):
        index = incr.surrogate.fit(_many(rng, PAST), outcome="y", short_term=names)
        control, treatment = _many(rng, 1000), _many(rng, 1000)
        both = pl.concat(
            [control.with_columns(arm=pl.lit("c")), treatment.with_columns(arm=pl.lit("t"))]
        )
        result = incr.analyze(
            both, metrics=[incr.long_term(index, name="long")], arm="arm", control="c"
        )
        below += float(cast(float, result.rows[0].extra["inputs_shift"])) < 0.1
    return {"below": share(below, runs)}
