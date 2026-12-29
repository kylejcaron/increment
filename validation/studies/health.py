"""The arm-size test of docs/guides/health.md: its false alarms and what it finds."""

import math

import numpy as np
from scipy import optimize, special, stats

import increment as incr
from validation._report import Figure, Measured, share, study

LEVEL = 0.001  # the level of `arm_sizes`
BLOCK = 200  # experiments drawn together

# Sound splits, looked at after each of the first 300 units and then more, to 10 million.
SOUND = ((0.5, 0.5), (0.95, 0.05), (0.99, 0.01), (0.25,) * 4, (0.85, 0.05, 0.05, 0.05))
SOUND += ((1 / 15,) * 15,)
LOOKS = np.unique(np.concatenate([np.arange(1, 300), np.geomspace(300, 1e7, 500).astype(int)]))

# Planned splits and sizes at which a bad split is drawn.
PLANS = ((2, None), (2, 0.95), (3, None), (4, None), (4, 0.95), (8, None), (15, None), (15, 0.95))
SIZES = (100, 1000, 10_000, 100_000, 10_000_000)


def _mismatch(counts: np.ndarray, plan: dict[str, float], *, once: bool = False) -> bool:
    found = incr.health.arm_sizes(dict(zip(plan, counts.tolist(), strict=True)), plan, once=once)
    return found.finding == "mismatch"


def _ever(split: tuple[float, ...], runs: int, rng: np.random.Generator) -> int:
    """How many sound experiments are called a mismatch at any look."""
    q = np.array(split)
    plan = {f"arm{i}": float(x) for i, x in enumerate(q)}
    steps = np.diff(LOOKS, prepend=0)
    planned = LOOKS[:, None, None] * q
    hits = 0
    for start in range(0, runs, BLOCK):
        size = min(BLOCK, runs - start)
        counts = rng.multinomial(steps[:, None], q, size=(len(steps), size)).cumsum(axis=0)
        # The test weighs evidence averaged over splits, never above that of the best split,
        # exp(sum n log(n / planned)). Looks below 1 / LEVEL there cannot fail and are skipped.
        possible = special.xlogy(counts, counts / planned).sum(axis=2) >= -np.log(LEVEL) - 1e-6
        for run in np.flatnonzero(possible.any(axis=0)):
            looks = np.flatnonzero(possible[:, run])
            hits += any(_mismatch(counts[look, run], plan) for look in looks)
    return hits


@study(
    runs=10_000,
    figures={
        "sound": Figure(
            "docs/guides/health.md",
            "sound experiments ever failed, looked at however often (highest of six splits)",
            "1,000",
            kind="at most",
            near="false alarm",
            also=(
                ("docs/api.md", "false alarm once"),
                ("docs/differences.md", "1 false alarm in 1,000"),
                ("docs/differences.md", "1 in 1,000"),
            ),
            value=LEVEL,
        ),
    },
)
def false_alarms(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return {"sound": share(max(_ever(split, runs, rng) for split in SOUND), runs)}


def _bad_splits(runs: int, rng: np.random.Generator):
    """Each case's plan and counts: a split that chi-square at `LEVEL` finds in 99% of runs."""
    for arms, first in PLANS:
        if first is None:
            q = np.full(arms, 1 / arms)
        else:
            q = np.array([first] + [(1 - first) / (arms - 1)] * (arms - 1))
        plan = {f"arm{i}": float(x) for i, x in enumerate(q)}
        critical = stats.chi2.isf(LEVEL, arms - 1)
        noncentral = optimize.brentq(
            lambda x, critical=critical, df=arms - 1: stats.ncx2.sf(critical, df, x) - 0.99,
            0.1,
            500,
        )
        for units in SIZES:
            one_short = np.zeros(arms)
            one_short[-1] = -1
            shapes = [one_short * q]
            if arms > 2:
                half = np.zeros(arms)
                half[: arms // 2] = 1
                shapes += [rng.normal(size=arms) * np.sqrt(q), half * q]
            for shape in shapes:
                off = shape - q * shape.sum()
                truth = q + off * np.sqrt(noncentral / units / (off**2 / q).sum())
                if (truth > 0).all():
                    yield plan, rng.multinomial(units, truth, size=runs)


@study(
    runs=4_000,
    figures={
        "one look": Figure(
            "docs/guides/health.md", "bad splits found by chi-square, looked at once", "99 of 100"
        ),
        "any time": Figure(
            "docs/guides/health.md",
            "the same bad splits found by the test that may be repeated",
            "88",
            near="is found in",
            also=(("docs/development/methods/srm_health.md", "the core 88%"),),
            value=0.88,
            rounding=0.005,
        ),
    },
)
def power(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    found: dict[str, list[Measured]] = {"one look": [], "any time": []}
    for plan, drawn in _bad_splits(runs, rng):
        for key, once in (("one look", True), ("any time", False)):
            hits = sum(_mismatch(counts, plan, once=once) for counts in drawn)
            found[key].append(share(hits, runs))
    # The mean over the cases, each with the same number of runs.
    return {
        key: Measured(
            float(np.mean([one.value for one in cases])),
            math.hypot(*(one.error or 0.0 for one in cases)) / len(cases),
        )
        for key, cases in found.items()
    }
