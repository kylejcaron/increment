"""The simulated figures of docs/guides/small-samples.md, docs/differences.md and their copies."""

from collections.abc import Iterable

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, Measured, share, study

PAGE = "docs/guides/small-samples.md"
LIMITS = "docs/limitations.md"
DIFFERENCES = "docs/differences.md"
LATER = "docs/development/later.md"
ARMS = ("c", "a", "b")
CLUSTERS_PER_ARM = 25
METHODS = ("iptw", "aipw", "dml", "unadjusted")
CLUSTERS = 6
UNITS = 30 * CLUSTERS  # the original's 30 units on average per cluster
MOST_WITHHELD = 0.05


def cluster_noise(rng: np.random.Generator, sd: float, clusters: int, k: np.ndarray) -> np.ndarray:
    """One shared draw per cluster, so that units in a cluster move together."""
    return rng.normal(0.0, sd, clusters)[k]


def within(lower: float | None, upper: float | None, truth: float) -> bool | None:
    """Whether an interval holds the truth; None where the row shows no interval."""
    if lower is None and upper is None:
        return None
    return (lower is None or lower <= truth) and (upper is None or truth <= upper)


def coverage(holds: Iterable[bool | None]) -> Measured:
    """The share of the intervals that hold the truth, over the runs that show one.

    Refuses when more than a twentieth of the runs show none: the share would be read from
    the few that remain, and an all-refused method has no share.
    """
    outcomes = list(holds)
    shown = [one for one in outcomes if one is not None]
    if len(shown) < (1 - MOST_WITHHELD) * len(outcomes):
        raise ValueError(f"{len(outcomes) - len(shown)} of {len(outcomes)} runs show no interval")
    return share(sum(shown), len(shown))


def ratio_holds_zero(rng: np.random.Generator, users: int, zeros: float, sd: float) -> bool | None:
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
    (row,) = incr.analyze(
        frame, arm="arm", control="control", metrics=[incr.ratio("revenue", "orders")]
    ).rows
    return within(row.lift_lower, row.lift_upper, 0.0)


@study(
    runs=1_600,
    figures={
        "skewed mean": Figure(
            PAGE,
            "coverage of a skewed mean, 300 against 60, where there is an interval",
            "92%",
            near="skewed mean, 300 users",
            also=((LIMITS, "skewed mean, 300 users"),),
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
    holds = []
    for _ in range(runs):
        frame = pl.DataFrame(
            {
                "arm": np.repeat(["control", "treatment"], [300, 60]),
                "revenue": rng.lognormal(0.0, 1.0, 360),
            }
        )
        (row,) = incr.analyze(
            frame, arm="arm", control="control", metrics=[incr.mean("revenue")]
        ).rows
        holds.append(within(row.lift_lower, row.lift_upper, 0.0))
    measured = coverage(holds)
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
        ),
        "ratio, later": Figure(
            LATER,
            "coverage of a ratio, zeros in 30%, 400 per arm, where there is an interval",
            "0.93 to 0.94",
        ),
    },
)
def noisy_ratio(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    measured = coverage(ratio_holds_zero(rng, 400, 0.3, 1.2) for _ in range(runs))
    return {"ratio": measured, "ratio, later": measured}


@study(
    runs=1_500,
    figures={
        "half zeros": Figure(
            PAGE,
            "coverage of a ratio, half zeros, sigma 2, 60 per arm, where there is an interval",
            "76%",
            near="half zeros",
            also=((LIMITS, "half zeros"),),
        ),
        "half zeros, later": Figure(
            LATER,
            "coverage of a ratio, half zeros, sigma 2, 60 per arm, where there is an interval",
            "0.76",
        ),
    },
)
def half_zeros(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    measured = coverage(ratio_holds_zero(rng, 60, 0.5, 2.0) for _ in range(runs))
    return {"half zeros": measured, "half zeros, later": measured}


@study(
    runs=40_000,
    figures={
        "primary": Figure(
            PAGE,
            "some primary found without an effect, two arms, 25 clusters each",
            "5.2%",
            kind="about",
            near="25 unequal clusters",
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
                "y": rng.gamma(2, 5, n) + cluster_noise(rng, 1.5, groups, k) + 3,
                "w": rng.poisson(2, n) + 1.0,
                "x": rng.random(n) < np.clip(0.2 + cluster_noise(rng, 0.04, groups, k), 0.01, 0.9),
                "g": (rng.gamma(4, 2.5, n) + cluster_noise(rng, 0.6, groups, k))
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
        ),
        "few clusters, highest": Figure(
            DIFFERENCES,
            "coverage of a mean, 6 clusters, highest method, where there is an interval",
            "87 to 90%",
            near="compare with few clusters",
        ),
    },
)
def few_clusters(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """Six clusters in all, each holding both arms, with a confounder and a cluster effect.

    Each run draws one set of clusters and units, which the four methods share; each then
    draws its own arms and outcome. The truth is 1, and 0 for "dml", whose effect is zero.
    """
    holds: dict[str, list[bool | None]] = {method: [] for method in METHODS}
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
                (row,) = incr.analyze(
                    frame,
                    arm="arm",
                    control="control",
                    unit="id",
                    metrics=[incr.mean("y")],
                    design=design,
                ).rows
            except incr.IncrementError:
                row = None
            if row is None or row.diff_lower is None:
                holds[method].append(None)
                continue
            truth = 0.0 if method == "dml" else 1.0
            holds[method].append(within(row.diff_lower, row.diff_upper, truth))
    shares = {method: coverage(outcomes) for method, outcomes in holds.items()}
    return {
        "few clusters, lowest": min(shares.values(), key=lambda one: one.value),
        "few clusters, highest": max(shares.values(), key=lambda one: one.value),
    }
