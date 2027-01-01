"""The simulated figures of docs/guides/small-samples.md, docs/differences.md and their copies."""

from collections.abc import Iterable

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, Measured, Section, held, share, study

PAGE = "docs/guides/small-samples.md"
LIMITS = "docs/limitations.md"
DIFFERENCES = "docs/differences.md"
LATER = "docs/development/later.md"
ARMS = ("c", "a", "b")
CLUSTERS_PER_ARM = 25
METHODS = ("iptw", "aipw", "dml", "unadjusted")
CLUSTERS = 6
UNITS = 30 * CLUSTERS  # the original's 30 units on average per cluster
MOST_WITHHELD = 0.5  # the most of the runs that may show no interval before a figure is refused


def coverage(rows: Iterable[object], on: str = "lift", truth: float = 0.0) -> Measured:
    """`held`, refused when over half the runs show no interval: few would then decide."""
    rows = list(rows)
    shown = [row for row in rows if getattr(row, f"{on}_lower", None) is not None]
    if len(rows) - len(shown) > MOST_WITHHELD * len(rows):
        raise ValueError(f"{len(rows) - len(shown)} of {len(rows)} runs show no interval")
    return held(shown, on, truth)


def _ratio(rng: np.random.Generator, users: int, zeros: float, sd: float) -> object:
    """One ratio with no effect. Orders are log-normal and zero for a share of users; revenue
    is the orders times a noisy price, so a user without orders has no revenue."""
    orders = rng.lognormal(0.0, sd, 2 * users)
    orders = np.where(rng.random(2 * users) < zeros, 0.0, orders)
    revenue = 3.0 * orders * rng.lognormal(-0.125, 0.5, 2 * users)
    frame = pl.DataFrame(
        {
            "arm": np.repeat(["control", "treatment"], users),
            "revenue": revenue,
            "orders": orders,
        }
    )
    metrics = [incr.ratio("revenue", "orders")]
    return incr.analyze(frame, arm="arm", control="control", metrics=metrics).row()


@study(
    runs=1_600,
    figures={
        "skewed mean": Figure(
            PAGE,
            "coverage of a skewed mean, 300 against 60, where there is an interval",
            "92%",
            near="skewed mean, 300 users",
            also=((LIMITS, "skewed mean, 300 users"),),
            tried="A mean of skewed values, 300 users against 60: does the interval hold the truth?",
            right="95%",
            verdict="a little low",
        ),
        "skewed mean, later": Figure(
            LATER,
            "coverage of a skewed mean, 300 against 60, where there is an interval",
            "0.92",
        ),
    },
)
def skewed_mean(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """One mean with no effect: 300 control users against 60 treated, log-normal, sigma 1."""
    rows = []
    for _ in range(runs):
        frame = pl.DataFrame(
            {
                "arm": np.repeat(["control", "treatment"], [300, 60]),
                "revenue": rng.lognormal(0.0, 1.0, 360),
            }
        )
        metrics = [incr.mean("revenue")]
        rows.append(incr.analyze(frame, arm="arm", control="control", metrics=metrics).row())
    measured = coverage(rows)
    return {"skewed mean": measured, "skewed mean, later": measured}


@study(
    runs=1_800,
    figures={
        "ratio": Figure(
            PAGE,
            "coverage of a ratio, zeros in 30%, 400 per arm, where there is an interval",
            "93 to 94%",
            near="denominator is zero for 30%",
            also=((LIMITS, "denominator is zero for 30%"),),
            tried="Revenue per order, 30% order nothing, 400 per arm: does the interval hold "
            "the truth?",
            right="95%",
            verdict="a little low",
        ),
        "ratio, later": Figure(
            LATER,
            "coverage of a ratio, zeros in 30%, 400 per arm, where there is an interval",
            "0.93 to 0.94",
        ),
    },
)
def noisy_ratio(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    measured = coverage(_ratio(rng, 400, 0.3, 1.2) for _ in range(runs))
    return {"ratio": measured, "ratio, later": measured}


@study(
    runs=1_500,
    figures={
        "half zeros": Figure(
            PAGE,
            "share of rows with no interval, ratio with half zeros, sigma 2, 60 per arm",
            "about half",
            value=0.5,
            rounding=0.05,  # "about half" is read as within five points
            near="half zeros",
        ),
        "150 users": Figure(
            LIMITS, "share of rows with no interval, the same ratio with 150 per arm", "22%"
        ),
    },
)
def half_zeros(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    found = {}
    for key, users in (("half zeros", 60), ("150 users", 150)):
        rows = [_ratio(rng, users, 0.5, 2.0) for _ in range(runs)]
        withheld = sum(getattr(row, "lift_lower", None) is None for row in rows)
        found[key] = share(withheld, runs)
    return found


@study(
    runs=40_000,
    figures={
        "primary": Figure(
            PAGE,
            "some primary found without an effect, two arms, 25 clusters each",
            "5.2%",
            kind="about",
            near="clusters of unequal size",
            also=((LIMITS, "25 unequal clusters"), (LATER, "25 unequal clusters")),
            tried="25 clusters per arm: how often is an effect on a main metric reported?",
            right="5% or less",
            verdict="about right",
        ),
    },
)
def clustered_primaries(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    found = 0
    groups = len(ARMS) * CLUSTERS_PER_ARM
    arm_of_group = np.array(ARMS)[np.arange(groups) % len(ARMS)]
    for _ in range(runs):
        sizes = np.maximum(5, rng.lognormal(3.4, 0.7, groups).astype(int))
        k = np.repeat(np.arange(groups), sizes)
        n = len(k)
        arm = arm_of_group[k]
        treated = arm != "c"
        frame = pl.DataFrame(
            {
                "k": k,
                "arm": arm,
                "y": rng.gamma(2, 5, n) + rng.normal(0.0, 1.5, groups)[k] + 3,
                "w": rng.poisson(2, n) + 1.0,
                "x": rng.random(n) < np.clip(0.2 + rng.normal(0.0, 0.04, groups)[k], 0.01, 0.9),
                "g": (rng.gamma(4, 2.5, n) + rng.normal(0.0, 0.6, groups)[k])
                * (1 - 0.10 * treated),
            }
        )
        rows = incr.analyze(
            frame,
            arm="arm",
            control="c",
            design=incr.Randomized(cluster="k", allocation=dict.fromkeys(ARMS, 1)),
            metrics=[
                incr.mean("y", role="primary", better="higher"),
                incr.conversion("x", role="primary", better="higher"),
                incr.mean("g", role="guardrail", better="higher", margin_lift=0.10),
                incr.ratio("y", "w", role="secondary"),
            ],
        ).rows
        primaries = [row for row in rows if row.metric in ("y", "x")]
        found += int(any(row.finding in ("better", "worse") for row in primaries))
    return {"primary": share(found, runs)}


@study(
    runs=700,
    figures={
        "few clusters, lowest": Figure(
            DIFFERENCES,
            "coverage of a mean, 6 clusters, lowest method, where there is an interval",
            "87 to 90%",
            near="compare with few clusters",
            tried="6 clusters in all, the weakest of four methods: does the interval hold the truth?",
            right="95%",
            verdict="too low",
        ),
        "few clusters, highest": Figure(
            DIFFERENCES,
            "coverage of a mean, 6 clusters, highest method, where there is an interval",
            "87 to 90%",
            near="compare with few clusters",
            tried="6 clusters in all, the best of four methods: does the interval hold the truth?",
            right="95%",
            verdict="too low",
        ),
    },
)
def few_clusters(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """Six clusters in all, each holding both arms, with a confounder and a cluster effect.

    Each run draws one set of clusters and units, which the four methods share; each then
    draws its own arms and outcome. The truth is 1, and 0 for "dml", whose effect is zero.
    """
    rows: dict[str, list] = {method: [] for method in METHODS}
    for _ in range(runs):
        size = rng.lognormal(0.0, 1.0, CLUSTERS)
        cluster = rng.choice(CLUSTERS, UNITS, p=size / size.sum())
        effect = rng.normal(0.0, 1.0, CLUSTERS)
        x = rng.normal(size=UNITS)
        for method in METHODS:
            confounding = 0.0 if method == "unadjusted" else 1.0
            treated = rng.random(UNITS) < 1 / (1 + np.exp(-confounding * x))
            tau = 0.0 * x if method == "dml" else 1.0 + x
            frame = pl.DataFrame(
                {
                    "id": np.arange(UNITS),
                    "cl": cluster,
                    "arm": np.where(treated, "treatment", "control"),
                    "x": x,
                    "y": 10 + x + treated * tau + effect[cluster] + rng.normal(size=UNITS),
                }
            )
            if method == "unadjusted":
                design = incr.Observational(method=method, cluster="cl")
            else:
                design = incr.Observational(
                    method=method, cluster="cl", adjust=["x"], min_overlap=0.001
                )
            try:
                result = incr.analyze(
                    frame,
                    arm="arm",
                    control="control",
                    unit="id",
                    metrics=[incr.mean("y")],
                    design=design,
                )
                rows[method].append(result.row())
            except incr.IncrementError:
                rows[method].append(None)  # no interval
    shares = [coverage(got, "diff", 0.0 if one == "dml" else 1.0) for one, got in rows.items()]
    return {"few clusters, lowest": min(shares), "few clusters, highest": max(shares)}


SECTIONS = (
    Section(
        "Small samples: how often does a 95% interval hold the true effect?",
        "We made up at least {runs} experiments per row, with no effect and skewed values, and "
        "looked at the interval of the lift. Experiments that show no interval are left out.",
        (skewed_mean, noisy_ratio, half_zeros),
        "First row: equal arms, a cap or more users help. Second: read an interval that "
        "barely clears zero as no finding. With half the users at zero, far more skew and 60 "
        "users an arm, {half zeros} of the experiments showed no interval, because orders per "
        "user were too close to zero: wait for more users.",
    ),
    Section(
        "Small samples: with clusters, how often is an effect reported that isn't there?",
        'We made up {runs} experiments where two main metrics (role="primary") did not '
        "change and a third metric fell by 10%. Whole clusters of users, such as stores, of "
        "unequal size and typically about 30 users, were assigned (cluster=) to control or "
        "one of two treatments.",
        (clustered_primaries,),
        "No note warns of this: it comes below 40 clusters, and each comparison here has 50.",
    ),
    Section(
        "Small samples: does the interval hold the true effect with only six clusters?",
        "We made up {runs} experiments of 180 users in 6 clusters, such as stores, most with "
        "users of both arms. We tried the four methods for users who were not assigned by "
        'chance: "iptw", "aipw", "dml" and "unadjusted". Results without an interval are '
        "left out.",
        (few_clusters,),
        "Use more clusters. With fewer than 40, a note says that intervals can be too narrow.",
    ),
)
