"""The simulated figures of docs/guides/targeting.md and the pages that repeat them."""

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, Measured, share, study

GUIDE = "docs/guides/targeting.md"
LIMITS = "docs/limitations.md"
DIFFERENCES = "docs/differences.md"
VARY_BY = ["z", "plan"]
SLOPE = 0.6  # the effect rises by this much per standard deviation of z
SKEWED = (("lognormal", 2000), ("zeros", 2000), ("conversion", 10_000))


def _spec(cluster: str | None) -> incr.Spec:
    """Units are assigned one by one, or whole shops (`cluster`) are."""
    return incr.Spec(
        arm="arm",
        control="c",
        unit="id",
        metrics=[incr.mean("y")],
        design=incr.Randomized(cluster=cluster),
    )


def _values(rng: np.random.Generator, kind: str, n: int, z: np.ndarray, lean: float) -> np.ndarray:
    """Outcomes whose spread leans on z; the lean alternates by run, as first measured."""
    if kind == "normal":
        return 3 * lean * z + 2 * rng.normal(size=n)
    if kind == "lognormal":
        return np.exp(rng.normal(size=n) + lean * z)
    if kind == "zeros":
        buyers = rng.random(n) < 0.05 * np.exp(lean * z)
        return np.where(buyers, np.exp(rng.normal(size=n) + 3), 0.0)
    return (rng.random(n) < np.clip(0.03 * (1 + lean * z), 0, 1)) * 1.0


def _experiment(
    rng: np.random.Generator,
    kind: str,
    n: int,
    p: float,
    lean: float,
    shops: int = 0,
    slope: float = 0.0,
) -> pl.DataFrame:
    """One table: a share `p` treated, with whole shops treated together when `shops` is set."""
    z = rng.normal(size=n)
    y = _values(rng, kind, n, z, lean)
    columns: dict[str, object] = {}
    if shops:
        # A shop-level shift makes units of one shop alike, as clustered data does.
        g = rng.permutation(np.arange(n) % shops)
        y = y + y.std() * 0.45 * rng.normal(size=shops)[g]
        treated = (rng.permutation(shops) < max(4, round(p * shops)))[g]
        columns["g"] = g.astype(str)
    else:
        treated = rng.random(n) < p
    y = y + treated * slope * z
    return pl.DataFrame(
        {
            "id": rng.integers(0, 2**40, n).astype(str),
            "arm": np.where(treated, "t", "c"),
            "y": y,
            "z": z,
            "plan": rng.choice(["a", "b", "c"], n),
            **columns,
        }
    )


@study(
    runs=400,
    figures={
        "20 shops": Figure(
            GUIDE,
            "confirmed with 20 shops and 1,000 users",
            "6 of 10",
            also=((LIMITS, "seldom confirms"),),
        ),
        "40 shops": Figure(
            GUIDE,
            "confirmed with 40 shops and 1,000 users",
            "6 of 10",
            also=((LIMITS, "seldom confirms"),),
        ),
        "40 shops, strong ranking": Figure(
            DIFFERENCES,
            "confirmed with 40 shops, a strong ranking",
            "61%",
            near="of 40 shops with a strong ranking",
        ),
        "80 shops": Figure(GUIDE, "confirmed with 80 shops and 2,000 users", "9 of 10"),
    },
)
def few_shops(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """Share of runs the check confirms, with whole shops assigned; 40 shops are measured once."""
    shares: dict[int, Measured] = {}
    for shops, n in ((20, 1000), (40, 1000), (80, 2000)):
        hits = 0
        for run in range(runs):
            lean = 0.3 if run % 2 else -0.3
            data = _experiment(rng, "normal", n, 0.5, lean, shops=shops, slope=SLOPE)
            hits += (
                incr.targeting.validate(data, _spec("g"), vary_by=VARY_BY).finding == "confirmed"
            )
        shares[shops] = share(hits, runs)
    return {
        "20 shops": shares[20],
        "40 shops": shares[40],
        "40 shops, strong ranking": shares[40],
        "80 shops": shares[80],
    }


@study(
    runs=800,
    figures={
        "false alarms, lowest": Figure(
            DIFFERENCES,
            "false alarms, lowest of the skewed cases",
            "4 to 7%",
            near="skewed values with 10% or 90% treated",
        ),
        "false alarms, highest": Figure(
            DIFFERENCES,
            "false alarms, highest of the skewed cases",
            "4 to 7%",
            near="skewed values with 10% or 90% treated",
        ),
        "groups hold, lowest": Figure(
            GUIDE,
            "five groups hold together, lowest of the skewed cases",
            "50 to 80%",
            near="hold together only",
            also=((LIMITS, "hold together only"),),
        ),
        "groups hold, highest": Figure(
            GUIDE,
            "five groups hold together, highest of the skewed cases",
            "50 to 80%",
            near="hold together only",
            also=((LIMITS, "hold together only"),),
        ),
    },
)
def skewed_nulls(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """With no effect at all, skewed values and a tenth or nine tenths treated.

    The lowest and highest of the cases are reported, as the pages give a range.
    """
    alarms: list[Measured] = []
    holds: list[Measured] = []
    for kind, n in SKEWED:
        for p in (0.9, 0.1):
            confirmed = holding = with_groups = 0
            for run in range(runs):
                lean = 0.3 if run % 2 else -0.3
                check = incr.targeting.validate(
                    _experiment(rng, kind, n, p, lean), _spec(None), vary_by=VARY_BY
                )
                confirmed += check.finding == "confirmed"
                # A group without an interval says nothing about the truth, so it is left out.
                verdicts = []
                for group in check.groups:
                    lower, upper = group.effect_lower, group.effect_upper
                    if lower is not None and upper is not None:
                        verdicts.append(lower <= 0 <= upper)
                if verdicts:
                    with_groups += 1
                    holding += all(verdicts)
            alarms.append(share(confirmed, runs))
            holds.append(share(holding, with_groups))
    low_alarm, high_alarm = min(alarms, key=lambda m: m.value), max(alarms, key=lambda m: m.value)
    low_hold, high_hold = min(holds, key=lambda m: m.value), max(holds, key=lambda m: m.value)
    return {
        "false alarms, lowest": low_alarm,
        "false alarms, highest": high_alarm,
        "groups hold, lowest": low_hold,
        "groups hold, highest": high_hold,
    }
