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
            "five groups hold together where arms are drawn and there is an interval, lowest",
            "50 to 80%",
            near="hold together only",
            also=((LIMITS, "hold together only"),),
        ),
        "groups hold, highest": Figure(
            GUIDE,
            "five groups hold together where arms are drawn and there is an interval, highest",
            "50 to 80%",
            near="hold together only",
            also=((LIMITS, "hold together only"),),
        ),
        "false alarms, guide": Figure(
            GUIDE,
            "the check stays right with skewed values and unequal arms, 4 to 7%",
            "stays right",
            value=0.055,
            rounding=0.015,
            near="the check stays right",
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
        # The page's "stays right" reads the 4 to 7% false alarms of the figures above.
        "false alarms, guide": high_alarm,
    }


CURSE_UNITS = 2000
CURSE_POPULATION = 200_000
CURSE_ALSO = (
    (GUIDE, "A new experiment on them settles it"),
    (LIMITS, "Only a new experiment on them settles it"),
)


def _curse(rng: np.random.Generator, b: float, runs: int) -> Measured:
    """The gain shown over the true gain, among the confirmed rankings.

    The effect is 1 + b x, so the true gain of the units treated is b times their mean x. The
    error is the delta method for a ratio of two means, over the confirmed runs only.
    """
    population = rng.normal(size=CURSE_POPULATION)
    shown, true = [], []
    for _ in range(runs):
        x = rng.normal(size=CURSE_UNITS)
        treated = rng.random(CURSE_UNITS) < 0.5
        y = 0.5 * x + treated * (1 + b * x) + rng.normal(size=CURSE_UNITS)
        data = pl.DataFrame(
            {
                "id": rng.integers(0, 2**40, CURSE_UNITS).astype(str),
                "arm": np.where(treated, "t", "c"),
                "y": y,
                "x": x,
            }
        )
        found = incr.targeting.rule(data, _spec(None), vary_by=["x"], fraction=0.4)
        if found.validation.finding != "confirmed":
            continue
        treated, everybody = found.treated.effect, found.everybody.effect
        if treated is None or everybody is None:
            raise ValueError("a confirmed ranking has no effect to compare")
        shown.append(treated - everybody)
        chosen = found.predict(pl.DataFrame({"x": population}))
        true.append(b * population[chosen].mean())
    if not shown:
        raise ValueError(f"no ranking was confirmed at b={b}, so there is no ratio")
    s, t = np.array(shown), np.array(true)
    ratio = s.mean() / t.mean()
    error = np.std(s - ratio * t, ddof=1) / (t.mean() * np.sqrt(len(s)))
    return Measured(float(ratio), float(error))


@study(
    runs=1200,
    figures={
        # The page's "two or three" has two ends: the small effect gives three, the larger two.
        # The values and the half unit of rounding are our reading of those words.
        "three times, b=0.05": Figure(
            GUIDE,
            "gain shown over the true gain, small effect",
            "two or three times",
            value=3.0,
            rounding=0.5,
            near="and a small p-value does not protect you",
            also=CURSE_ALSO,
        ),
        "two times, b=0.1": Figure(
            GUIDE,
            "gain shown over the true gain, larger effect",
            "two or three times",
            value=2.0,
            rounding=0.5,
            near="and a small p-value does not protect you",
            also=CURSE_ALSO,
        ),
    },
)
def curse(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """The gain shown over the true gain among confirmed rankings, at two effect sizes."""
    return {
        "three times, b=0.05": _curse(rng, 0.05, runs),
        "two times, b=0.1": _curse(rng, 0.1, runs),
    }
