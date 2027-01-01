"""The arm-size test of docs/guides/health.md: its false alarms and what it finds."""

import math
from collections.abc import Iterator

import numpy as np
from scipy import optimize, special, stats

import increment as incr
from validation._report import Figure, Measured, Section, share, study

LEVEL = 0.001  # the level of `arm_sizes`
BLOCK = 200  # experiments drawn together
CHECKED = 3  # experiments of each split in which every look is tested

# Sound splits, looked at after each of the first 300 units and then more, to 10 million.
SOUND = ((0.5, 0.5), (0.95, 0.05), (0.99, 0.01), (0.25,) * 4, (0.85, 0.05, 0.05, 0.05))
SOUND += ((1 / 15,) * 15,)
LOOKS = np.unique(np.concatenate([np.arange(1, 300), np.geomspace(300, 1e7, 500).astype(int)]))

# Planned splits and sizes at which a bad split is drawn.
PLANS = ((2, None), (2, 0.95), (3, None), (4, None), (4, 0.95), (8, None), (15, None), (15, 0.95))
SIZES = (100, 1000, 10_000, 100_000, 10_000_000)


def _sizes(counts: np.ndarray, plan: dict[str, float], *, once: bool = False) -> incr.health.Check:
    return incr.health.arm_sizes(dict(zip(plan, counts.tolist(), strict=True)), plan, once=once)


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
        bound = special.xlogy(counts, counts / planned).sum(axis=2)
        if start == 0:
            _check_bound(counts[:, :CHECKED], bound[:, :CHECKED], plan)
        possible = bound >= -np.log(LEVEL) - 1e-6
        for run in np.flatnonzero(possible.any(axis=0)):
            looks = np.flatnonzero(possible[:, run])
            hits += any(_sizes(counts[look, run], plan).finding == "mismatch" for look in looks)
    return hits


def _check_bound(counts: np.ndarray, bound: np.ndarray, plan: dict[str, float]) -> None:
    """Test every look of a few experiments, the skipped ones too.

    That the evidence stays under the best split's is a property of the test under study. A test
    that broke it could fail at a skipped look and still be measured as sound.
    """
    for look, run in np.ndindex(bound.shape):
        evidence = _sizes(counts[look, run], plan).details["log_e_value"]
        if evidence > bound[look, run] + 1e-6:
            raise ValueError(f"evidence {evidence} above the best split's {bound[look, run]}")


@study(
    runs=100_000,  # 2 false alarms in 1,000 then read `moved`; at 10,000 even 3 read `same`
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
            ),
            value=LEVEL,
            tried="Nothing is wrong, tested over and over: how often is the split ever called wrong?",
            right="0.1% or less",
            verdict="right",
        ),
    },
)
def false_alarms(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return {"sound": share(max(_ever(split, runs, rng) for split in SOUND), runs)}


def _bad_splits(
    runs: int, rng: np.random.Generator
) -> Iterator[tuple[dict[str, float], np.ndarray]]:
    """Each case's plan and the counts of the experiments whose bad split can exist.

    Chi-square at `LEVEL` finds that split in 99% of runs. "All arms off" has a new direction in
    each experiment, and some would need a share below zero.
    """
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
            shapes = [np.tile(one_short * q, (runs, 1))]
            if arms > 2:
                half = np.zeros(arms)
                half[: arms // 2] = 1
                all_off = rng.normal(size=(runs, arms)) * np.sqrt(q)
                shapes += [all_off, np.tile(half * q, (runs, 1))]
            for shape in shapes:
                off = shape - q * shape.sum(axis=1, keepdims=True)
                size = np.sqrt(noncentral / units / (off**2 / q).sum(axis=1, keepdims=True))
                truth = q + off * size
                truth = truth[(truth > 0).all(axis=1)]
                if len(truth):
                    yield plan, rng.multinomial(units, truth)


@study(
    runs=4_000,
    figures={
        "one look": Figure(
            "docs/guides/health.md",
            "bad splits found by chi-square, looked at once",
            "99 of 100",
            tried="A broken split, tested a single time with once=True: how often is it found?",
            right="99%",
            verdict="right",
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
    found: dict[str, list[np.ndarray]] = {"one look": [], "any time": []}
    for plan, drawn in _bad_splits(runs, rng):
        for key, once in (("one look", True), ("any time", False)):
            hits = [_sizes(counts, plan, once=once).finding == "mismatch" for counts in drawn]
            found[key].append(np.array(hits))
    return {key: _pooled(cases, runs) for key, cases in found.items()}


def _pooled(cases: list[np.ndarray], runs: int) -> Measured:
    """The share found of all experiments whose bad split can exist, so a case weighs as much."""
    drawn = sum(len(hits) for hits in cases)
    value = sum(int(hits.sum()) for hits in cases) / drawn
    # How many of a case's `runs` draws exist is random too: an impossible one adds 0 to both sums.
    spread = 0.0
    for hits in cases:
        left = np.zeros(runs)
        left[: len(hits)] = hits - value
        spread += runs * left.var(ddof=1)
    return Measured(value, math.sqrt(spread) / drawn)


SECTIONS = (
    Section(
        "Health: how often is a good split of users between arms called broken?",
        "We made up {runs} experiments with nothing wrong for each of six planned splits, from "
        "50/50 to 15 equal arms. We tested the split again and again, up to 10 million users, "
        "and show the worst of the six.",
        (false_alarms,),
    ),
    Section(
        "Health: how often is a broken split of users found?",
        "We made up {runs} experiments of each kind with a broken split: 2 to 15 arms, 100 to "
        "10 million users. Each is broken just enough that one standard test, run a single "
        "time, finds it 99 times in 100.",
        (power,),
        "The default test lets you look as often as you like, and that has a price: the share "
        "of the same broken splits it found was {any time}. So "
        '"consistent" means that no fault is shown, not that there is none.',
    ),
)
