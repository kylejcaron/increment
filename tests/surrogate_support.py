"""Tables and calls shared by the tests of the surrogate index and its checks."""

import numpy as np
import polars as pl
from scipy import stats

import increment as incr


def past(n: int = 4000, seed: int = 1) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    s1, s2, x = rng.gamma(2.0, 1.0, n), (rng.random(n) < 0.3).astype(float), rng.normal(0.0, 1.0, n)
    y = 1.0 + 2.0 * s1 + 3.0 * s2 + 0.5 * x + rng.normal(0.0, 1.0 + s1, n)
    return pl.DataFrame({"y": y, "s1": s1, "s2": s2, "x": x})


def narrowest_half(own, own_df, more, more_df, tail):
    """The least half-width over any error in place of `own` and no smaller, by brute force."""
    own2 = own**2 + np.r_[0.0, np.geomspace(1e-4, 1e4, 4001)] * more**2
    total = own2 + more**2
    df = np.minimum(own_df, total**2 / (own2**2 / own_df + more**4 / more_df))
    return float(np.min(stats.t.isf(tail, df) * np.sqrt(total)))


FIT = {"outcome": "y", "short_term": ["s1", "s2"], "covariate": ["x"]}
ARMS = {"arm": "arm", "control": "c"}
LOOKS = {
    "design": incr.Randomized(allocation={"c": 1, "t": 1}),
    "sequential": incr.Sequential(method="asymptotic", expected_units=400),
    "unit": "user",
    "exposed": "exposed",
}
PLAN = {**ARMS, **LOOKS}


def duckdb(frame: pl.DataFrame):
    from tests.warehouse_support import connect  # a bare install has no ibis

    con = connect()
    con.create_table("past", frame.to_arrow())
    return con.table("past")


def experiment(n: int = 6000, seed: int = 2, moved: float = 0.3) -> pl.DataFrame:
    history = past(n, seed)
    treated = np.arange(n) % 2 == 1
    arm = pl.Series(np.where(treated, "t", "c"))
    place = pl.when(pl.col("x") > 0).then(pl.lit("north")).otherwise(pl.lit("south"))
    return history.with_columns(arm=arm, place=place, s1=pl.col("s1") + moved * treated)


def note(result, code):
    (found,) = (one for one in result.notes if one.code == code)
    return found


def arrivals(n: int) -> pl.DataFrame:
    """Users in the order they arrived, control and treatment in turn."""
    return experiment(n).with_columns(user=pl.int_range(n), exposed=pl.int_range(n))


def world(k: int, *, unseen: float = 0.0, direct: float = 0.0, n: int = 4000) -> pl.DataFrame:
    """Treatment moves `s1`, by which alone it moves `y`, but for `direct`. An `unseen` cause of
    both is in the history too, and biases the weight fitted on `s1`.
    """
    rng = np.random.default_rng(100 + k)
    u = unseen * rng.normal(0.0, 1.0, n)
    s1, s2 = rng.gamma(2.0, 1.0, n) + u, (rng.random(n) < 0.3).astype(float)
    x = rng.normal(0.0, 1.0, n)
    treated = np.arange(n) % 2 == 1
    moved = 0.15 + 0.025 * k  # a lift of 5 to 15% of a mean near 6
    s1 += moved * treated
    y = 1 + 2 * s1 + 3 * s2 + 0.5 * x + u + rng.normal(0.0, 1.0, n) + direct * treated
    arm = np.where(treated, "t", "c")
    return pl.DataFrame({"arm": arm, "y": y, "s1": s1, "s2": s2, "x": x})


def checked_world(*, unseen: float = 0.0, direct: float = 0.0) -> incr.surrogate.IndexCheck:
    """Twelve experiments of a world, checked against an index fitted on its past users."""
    history = world(-4, unseen=unseen, n=20000).filter(pl.col("arm") == "c")
    index = incr.surrogate.fit(history, **FIT)
    named = {f"e{k}": world(k, unseen=unseen, direct=direct * (-1) ** k) for k in range(12)}
    return incr.surrogate.check(index, named, **ARMS)
