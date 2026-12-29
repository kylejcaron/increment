"""The simulated figures of docs/guides/small-samples.md."""

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, Measured, share, study

PAGE = "docs/guides/small-samples.md"
LIMITS = "docs/limitations.md"
DIFFERENCES = "docs/differences.md"
ARMS = ("c", "a", "b")
CLUSTERS_PER_ARM = 25


def cluster_noise(rng: np.random.Generator, sd: float, clusters: int, k: np.ndarray) -> np.ndarray:
    """One shared draw per cluster, so that units in a cluster move together."""
    return rng.normal(0.0, sd, clusters)[k]


def covers_zero(row) -> bool:
    """A withheld row has no interval, so it covers nothing: a user reads none."""
    return row.lift_lower is not None and row.lift_lower <= 0 <= row.lift_upper


def skewed_mean_coverage(runs: int, rng: np.random.Generator) -> Measured:
    """Equal arms of log-normal values, 300 against 60; the interval of the lift."""
    hits = 0
    for _ in range(runs):
        revenue = np.concatenate([rng.lognormal(0.0, 1.5, 300), rng.lognormal(0.0, 1.5, 60)])
        frame = pl.DataFrame({"arm": ["control"] * 300 + ["treatment"] * 60, "revenue": revenue})
        (row,) = incr.analyze(
            frame, arm="arm", control="control", metrics=[incr.mean("revenue")]
        ).rows
        hits += int(covers_zero(row))
    return share(hits, runs)


def ratio_coverage(
    runs: int, rng: np.random.Generator, users: int, zeros: float, sd: float
) -> Measured:
    """Log-normal values; the denominator is zero for a share of users, the arms are equal."""
    hits = 0
    arm = np.repeat(["control", "treatment"], users)
    for _ in range(runs):
        numerator = rng.lognormal(0.0, sd, 2 * users)
        orders = rng.lognormal(0.0, sd, 2 * users)
        orders = np.where(rng.random(2 * users) < zeros, 0.0, orders)
        frame = pl.DataFrame({"arm": arm, "revenue": numerator, "orders": orders})
        (row,) = incr.analyze(
            frame, arm="arm", control="control", metrics=[incr.ratio("revenue", "orders")]
        ).rows
        hits += int(covers_zero(row))
    return share(hits, runs)


@study(
    runs=4_000,
    figures={
        "skewed mean": Figure(
            PAGE,
            "coverage of a skewed mean, 300 against 60",
            "92%",
            near="skewed mean, 300 users",
            also=((LIMITS, "skewed mean, 300 users"),),
        ),
    },
)
def skewed_mean(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return {"skewed mean": skewed_mean_coverage(runs, rng)}


@study(
    runs=4_000,
    figures={
        "ratio": Figure(
            PAGE,
            "coverage of a ratio, denominator zero for 30%, 400 per arm",
            "93 to 94%",
            near="denominator is zero for 30%",
            also=((LIMITS, "denominator is zero for 30%"),),
        ),
    },
)
def noisy_ratio(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return {"ratio": ratio_coverage(runs, rng, users=400, zeros=0.3, sd=1.2)}


@study(
    runs=4_000,
    figures={
        "half zeros": Figure(
            PAGE,
            "coverage of a ratio, half zeros, 60 per arm",
            "76%",
            near="half zeros",
            also=((LIMITS, "half zeros"),),
        ),
    },
)
def half_zeros(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return {"half zeros": ratio_coverage(runs, rng, users=60, zeros=0.5, sd=2.0)}


@study(
    runs=4_000,
    figures={
        "primary": Figure(
            PAGE,
            "some primary found without an effect, two arms, 25 clusters each",
            "6.1%",
            also=(LIMITS, ("docs/development/later.md", "25 unequal clusters")),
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
    runs=4_000,
    figures={
        "few clusters": Figure(
            DIFFERENCES,
            "coverage of a mean at 6 clusters per arm, from Student's t",
            "87 to 90%",
            near="compare with few clusters",
        ),
    },
)
def few_clusters(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    hits = 0
    groups = 2 * 6
    arm_of_group = np.where(np.arange(groups) < 6, "control", "treatment")
    for _ in range(runs):
        sizes = np.maximum(5, rng.lognormal(3.4, 0.7, groups).astype(int))
        k = np.repeat(np.arange(groups), sizes)
        frame = pl.DataFrame(
            {
                "k": k,
                "arm": arm_of_group[k],
                "y": rng.gamma(2, 5, len(k)) + cluster_noise(rng, 1.5, groups, k) + 3,
            }
        )
        (row,) = incr.analyze(
            frame,
            arm="arm",
            control="control",
            design=incr.Randomized(cluster="k"),
            metrics=[incr.mean("y")],
        ).rows
        hits += int(covers_zero(row))
    return {"few clusters": share(hits, runs)}
