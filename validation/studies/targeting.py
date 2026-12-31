"""The simulated figures of docs/guides/targeting.md and the pages that repeat them."""

import math

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, Measured, Section, held, share, study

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
            near="with 40 shops and a strong ranking",
        ),
        "80 shops": Figure(GUIDE, "confirmed with 80 shops and 2,000 users", "9 of 10"),
    },
)
def few_shops(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """Share of runs the check confirms, with whole shops assigned; 40 shops are measured once."""
    result: dict[str, Measured] = {}
    for shops, n in ((20, 1000), (40, 1000), (80, 2000)):
        hits = 0
        for run in range(runs):
            lean = 0.3 if run % 2 else -0.3
            data = _experiment(rng, "normal", n, 0.5, lean, shops=shops, slope=SLOPE)
            hits += (
                incr.targeting.validate(data, _spec("g"), vary_by=VARY_BY).finding == "confirmed"
            )
        result[f"{shops} shops"] = share(hits, runs)
    return result | {"40 shops, strong ranking": result["40 shops"]}


@study(
    runs=800,
    figures={
        "false alarms, lowest": Figure(
            DIFFERENCES,
            "false alarms, lowest of the skewed cases",
            "4 to 7%",
            near="skewed values with 10% or 90% treated",
            tried="No effect at all, best case: how often is a ranking confirmed?",
            right="5% or less",
            verdict="right",
        ),
        "false alarms, highest": Figure(
            DIFFERENCES,
            "false alarms, highest of the skewed cases",
            "4 to 7%",
            near="skewed values with 10% or 90% treated",
            tried="No effect at all, worst case: how often is a ranking confirmed?",
            right="5% or less",
            verdict="a little high",
        ),
        "groups hold, lowest": Figure(
            GUIDE,
            "five groups hold together where arms are drawn and there is an interval, lowest",
            "50 to 80%",
            tried="Five groups, worst case: how often do all their intervals hold the truth?",
            right="95% or more",
            verdict="far too low",
            near="hold together only",
            also=((LIMITS, "hold together only"),),
        ),
        "groups hold, highest": Figure(
            GUIDE,
            "five groups hold together where arms are drawn and there is an interval, highest",
            "50 to 80%",
            tried="Five groups, best case: how often do all their intervals hold the truth?",
            right="95% or more",
            verdict="too low",
            near="hold together only",
            also=((LIMITS, "hold together only"),),
        ),
        "false alarms, guide": Figure(
            GUIDE,
            "the check stays right with skewed values and unequal arms, 4 to 7%",
            "stays right",
            kind="at most",
            value=0.07,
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
                together = held(check.groups, "effect").value
                with_groups += together >= 0  # NaN where no group shows one
                holding += together == 1
            alarms.append(share(confirmed, runs))
            holds.append(share(holding, with_groups))
    # A case where no run showed an interval measured nothing; min and max would pass it over.
    lost = [one for one in holds if math.isnan(one.value)]
    return {
        "false alarms, lowest": min(alarms),
        "false alarms, highest": max(alarms),
        "groups hold, lowest": lost[0] if lost else min(holds),
        "groups hold, highest": lost[0] if lost else max(holds),
        # The page's "stays right" reads the 4 to 7% false alarms of the figures above.
        "false alarms, guide": max(alarms),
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
    if not shown:  # no ranking confirmed at this size: NaN reads `moved`, as an empty share does
        return Measured(math.nan, math.nan)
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
            tried="Effect hardly differs between users: how many times the true gain is shown?",
            right="1",
            verdict="far too high",
            near="and a small p-value does not protect you",
            also=CURSE_ALSO,
        ),
        "two times, b=0.1": Figure(
            GUIDE,
            "gain shown over the true gain, larger effect",
            "two or three times",
            value=2.0,
            rounding=0.5,
            tried="Effect differs twice as much: how many times the true gain is shown?",
            right="1",
            verdict="too high",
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


SECTIONS = (
    Section(
        "Targeting: when whole shops are assigned, is a real difference confirmed?",
        "incr.targeting.validate checks whether users can be ranked by how much they gain. "
        "The effect truly ran from about -1.2 to +1.2 with one trait of the user, beside "
        "noise of 2. We made up {runs} experiments of each size, assigning whole shops, half "
        "of them treated.",
        (few_shops,),
        "The check confirmed {20 shops} experiments with 20 shops and 1,000 users, {40 shops} "
        "with 40 shops and 1,000 users, and {80 shops} with 80 shops and 2,000 users. With few "
        "shops a real difference is often missed.",
    ),
    Section(
        "Targeting: with skewed values and unequal arms, is a ranking confirmed that isn't there?",
        "No effect at all, and 1 in 10 or 9 in 10 users treated. We made up {runs} "
        "experiments each of skewed spending (2,000 users), mostly zeros (2,000) and rare "
        "conversions (10,000). Best and worst of these six cases are shown. The check also "
        "gives the effect in five groups of users.",
        (skewed_nulls,),
        "A note says when the intervals of the five groups can't be relied on.",
    ),
    Section(
        "Targeting: does a confirmed rule gain as much as it shows?",
        "We made up {runs} experiments of 2,000 users, half treated. On half of the users we "
        "fit a rule that treats 40%, and we kept the rules that the other half confirmed. "
        "The gain is how much more the treated users gain than the average user.",
        (curse,),
        "A small p-value does not protect you. Only a new experiment on the treated settles it.",
    ),
)
