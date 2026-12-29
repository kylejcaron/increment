"""How the long-term row and the check of an index behave where the truth is known.

Prints four Markdown tables and the acceptance bars on stdout, progress on stderr:
`uv run python scripts/simulate_long_term.py [--runs N] [--seed 0] [--jobs 8]`.
"""

import argparse
import math
import os
import subprocess
import sys
import time
import zlib
from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from typing import NamedTuple

os.environ.update(
    dict.fromkeys(
        ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"),
        "1",
    ),
    POLARS_MAX_THREADS="1",
)

import numpy as np
import polars as pl

import increment as incr

BAR_RUNS, OTHER_RUNS = 2000, 400
HISTORIES = (500, 5_000, 200_000)
CHECKED = (3, 12, 30, 100)  # past experiments behind a check
LABELS = ("c", "t", "u")

Columns = dict[str, np.ndarray]
Cells = Iterator[tuple[str, str, dict[str, float]]]  # table, row, what one run saw


# --- Worlds ------------------------------------------------------------------------------------


@lru_cache
def _labels(n: int, arms: int) -> pl.Series:
    return pl.Series("arm", np.resize(np.array(LABELS[:arms]), n))


def table(columns: Columns, arms: int = 2) -> pl.DataFrame:
    """An experiment of arms that take turns, so that each has the same number of users."""
    return pl.DataFrame(columns).with_columns(_labels(len(columns["y"]), arms))


def normal(
    rng: np.random.Generator,
    n: int,
    *,
    arm: np.ndarray | int = 0,
    e1: tuple[float, ...] = (0.0, 0.0),
    e2: float = 0.0,
    direct: float = 0.0,
    confounded: bool = False,
    level: float = 0.0,
    kept: Columns | None = None,
) -> Columns:
    """Normal inputs `s1`, `s2`, covariate `x`. Holds: the outcome is a line in them, and treatment
    moves it through them. `confounded` breaks causal weights, `direct` breaks surrogacy, `level`
    breaks users like the history's. `kept` are users seen before: their x and habits persist.
    """
    treated = np.asarray(arm) > 0
    step = np.asarray(e1)[arm]
    x, habits = rng.standard_normal(n), rng.standard_normal((3, n))
    if kept is not None:
        known = len(kept["x"])
        x[:known], habits[:, :known] = kept["x"], (kept["h1"], kept["h2"], kept["hy"])
    fresh = rng.standard_normal((3, n))
    noise = (habits + fresh) / math.sqrt(2.0)
    u = rng.standard_normal(n) if confounded else 0.0
    s1 = 1.0 + 0.5 * x + 0.7 * u + step + noise[0]
    s2 = 2.0 + 0.3 * x + e2 * treated + noise[1]
    y = 3.0 + 2.0 * s1 + 1.5 * s2 + 0.8 * x + 2.0 * u + direct * treated + level + 3.0 * noise[2]
    found = {"y": y, "s1": s1, "s2": s2, "x": x}
    return found | {"h1": habits[0], "h2": habits[1], "hy": habits[2]}


def spending(
    rng: np.random.Generator,
    n: int,
    *,
    buyers: float,
    sigma: float,
    arm: np.ndarray | int = 0,
    more_buyers: float = 0.0,
    larger: float = 0.0,
) -> np.ndarray:
    """What users spend in the short window: none, or a lognormal amount."""
    treated = np.asarray(arm) > 0
    amount = np.exp(rng.normal(3.0, sigma, n)) * (1.0 + larger * treated)
    return np.where(rng.random(n) < buyers + more_buyers * treated, amount, 0.0)


def line(rng: np.random.Generator, spend: np.ndarray) -> Columns:
    """Holds: the long-term outcome is a line in `spend`, with noise that grows with it."""
    y = 5.0 + 2.0 * spend + rng.standard_normal(len(spend)) * (10.0 + 1.5 * spend)
    return {"y": y, "spend": spend}


def _retained(spend: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(2.5 - 0.9 * np.log1p(spend)))


def retained(rng: np.random.Generator, spend: np.ndarray) -> Columns:
    """A yes/no outcome. Holds: treatment moves it through `spend`. Fails: it is no line in
    `spend` and `bought`, so the index is an approximation.
    """
    y = (rng.random(len(spend)) < _retained(spend)).astype(float)
    return {"y": y, "spend": spend, "bought": (spend > 0).astype(float)}


def bent(rng: np.random.Generator, spend: np.ndarray) -> Columns:
    """Revenue with a step at the first purchase and a curve after it. Holds: treatment moves it
    through `spend`. Fails: it is no line in `spend`, with or without `bought` beside it.
    """
    mean = 30.0 * (spend > 0) + 12.0 * np.sqrt(spend)
    y = mean * rng.gamma(0.5, 2.0, len(spend))
    return {"y": y, "spend": spend, "bought": (spend > 0).astype(float)}


def revenue_mean(buyers: float, larger: float = 0.0) -> float:
    """The mean of `bent`'s revenue: a buyer's root of spend has a closed mean."""
    return buyers * (30.0 + 12.0 * math.sqrt(1.0 + larger) * math.exp(1.5 + 0.125))


def retained_share(buyers: float, larger: float = 0.0) -> float:
    """The share retained, by quadrature over the buyers' lognormal spend."""
    at, weights = np.polynomial.hermite_e.hermegauss(200)
    spend = np.exp(3.0 + at) * (1.0 + larger)
    bought = float(weights @ _retained(spend) / weights.sum())
    return (1.0 - buyers) * float(_retained(np.array(0.0))) + buyers * bought


# --- One run of one group of rows that share its draws -------------------------------------------


def _rows(data: pl.DataFrame, metrics: list) -> dict:
    result = incr.analyze(data, metrics=metrics, arm="arm", control="c")
    return {(row.metric, row.arm): row for row in result.rows}


def _covers(row, diff: float, lift: float) -> dict[str, float]:
    """Whether each interval holds the truth; one that is withheld does not."""
    held = row.lift_lower is not None and row.lift_lower <= lift <= row.lift_upper
    return {"lift": float(held), "diff": float(row.diff_lower <= diff <= row.diff_upper)}


def _coverage(
    label: str,
    data: pl.DataFrame,
    metric,
    truths: dict[str, tuple[float, float]],
    *,
    names: dict[str, str] | None = None,
    waiting=None,
    against_truth: bool = False,
) -> Cells:
    """The long-term row beside the truth, and beside waiting for the outcome itself."""
    waiting = incr.mean("y") if waiting is None else waiting
    rows = _rows(data, [metric, waiting])
    for arm, (diff, lift) in truths.items():
        row, waited = rows[metric.name, arm], rows[waiting.name, arm]
        seen = _covers(row, diff, lift)
        if row.lift_lower is not None and waited.lift_lower is not None:
            seen["width"] = (row.lift_upper - row.lift_lower) / (
                waited.lift_upper - waited.lift_lower
            )
        if against_truth:
            seen["ratio"] = row.diff / diff
        yield "coverage", label if names is None else names[arm], seen


def _fit_normal(columns: Columns, n: int) -> incr.surrogate.Index:
    past = pl.DataFrame({name: columns[name][:n] for name in ("y", "s1", "s2", "x")})
    return incr.surrogate.fit(past, outcome="y", short_term=["s1", "s2"], covariate=["x"])


E1, E2 = 0.10, 0.05  # what treatment does to the two inputs, unless a row says
NORMAL_DIFF = 2.0 * E1 + 1.5 * E2
USUAL = {"t": (NORMAL_DIFF, NORMAL_DIFF / 8.0)}  # true difference and lift; control's mean is 8


def _usual(rng: np.random.Generator) -> pl.DataFrame:
    """A Normal experiment of two arms with the usual effect."""
    arm = np.arange(16_000) % 2
    return table(normal(rng, len(arm), arm=arm, e1=(0.0, E1), e2=E2))


def cover_normal(rng: np.random.Generator, run: int, runs: int) -> Cells:
    past = normal(rng, HISTORIES[-1])
    data = _usual(rng)
    for n in HISTORIES if run < runs else HISTORIES[1:]:
        metric = incr.long_term(_fit_normal(past, n))
        yield from _coverage(f"Normal inputs, {n:,} past users", data, metric, USUAL)


def cover_line(
    rng: np.random.Generator, run: int, runs: int, name: str, sigma: float, buyers: float
) -> Cells:
    past = pl.DataFrame(line(rng, spending(rng, HISTORIES[-1], buyers=buyers, sigma=sigma)))
    arm = np.arange(200_000) % 2
    moved = spending(rng, len(arm), buyers=buyers, sigma=sigma, arm=arm, larger=0.10)
    data = table(line(rng, moved))
    spent = buyers * math.exp(3.0 + sigma**2 / 2.0)  # the mean spend without treatment
    diff = 2.0 * 0.10 * spent
    truth = {"t": (diff, diff / (5.0 + 2.0 * spent))}
    for n in HISTORIES:
        index = incr.surrogate.fit(past.head(n), outcome="y", short_term=["spend"])
        label = f"{name} spend (lognormal sigma {sigma}, {buyers:.0%} buy), the outcome a "
        label += f"straight line in spend, {n:,} past users"
        yield from _coverage(label, data, incr.long_term(index), truth)


CHANGES = (
    ("2 points more buyers", {"more_buyers": 0.02}, 0.22, 0.0),
    ("8% larger baskets", {"larger": 0.08}, 0.2, 0.08),
)


def _cover_bought(
    rng: np.random.Generator,
    outcome: Callable[[np.random.Generator, np.ndarray], Columns],
    truth: Callable[..., float],
    indexes: dict[str, incr.surrogate.Index],
) -> Cells:
    """Each change to what users spend, under each index; `truth` is the outcome's mean."""
    arm = np.arange(100_000) % 2
    before = truth(0.2)
    for what, change, buyers, larger in CHANGES:
        moved = spending(rng, len(arm), buyers=0.2, sigma=1.0, arm=arm, **change)
        data = table(outcome(rng, moved))
        after = truth(buyers, larger)
        truths = {"t": (after - before, after / before - 1.0)}
        for label, index in indexes.items():
            said = label.format(change=what)
            metric = incr.long_term(index)
            yield from _coverage(said, data, metric, truths, against_truth=True)


def cover_retained(rng: np.random.Generator, run: int, runs: int) -> Cells:
    past = pl.DataFrame(retained(rng, spending(rng, 200_000, buyers=0.2, sigma=1.0)))
    index = incr.surrogate.fit(past, outcome="y", short_term=["spend", "bought"])
    label = "Yes/no outcome, {change} (the line is an approximation), index on spend and bought, "
    label += "200,000 past users"
    yield from _cover_bought(rng, retained, retained_share, {label: index})


def cover_revenue(rng: np.random.Generator, run: int, runs: int) -> Cells:
    past = pl.DataFrame(bent(rng, spending(rng, 200_000, buyers=0.2, sigma=1.0)))
    indexes = {}
    for inputs in (["spend"], ["spend", "bought"]):
        label = "Zero-heavy revenue (80% zeros), no straight line in spend, {change}, index on "
        label += f"{' and '.join(inputs)}, 200,000 past users"
        indexes[label] = incr.surrogate.fit(past, outcome="y", short_term=inputs)
    yield from _cover_bought(rng, bent, revenue_mean, indexes)


COVARIATE = "Normal inputs, adjusted for the covariate, 5,000 past users"
THREE_ARMS = {
    name: f"Three arms, the {word} treatment arm, 5,000 past users"
    for name, word in (("t", "first"), ("u", "second"))
}
OVERLAP = "All 5,000 past users are also in the experiment, 31% of its users"


def cover_covariate(rng: np.random.Generator, run: int, runs: int) -> Cells:
    metric = incr.long_term(_fit_normal(normal(rng, 5_000), 5_000), covariate="x")
    waiting = incr.mean("y", covariate="x")
    yield from _coverage(COVARIATE, _usual(rng), metric, USUAL, waiting=waiting)


def cover_three_arms(rng: np.random.Generator, run: int, runs: int) -> Cells:
    index = _fit_normal(normal(rng, 5_000), 5_000)
    arm = np.arange(24_000) % 3
    data = table(normal(rng, len(arm), arm=arm, e1=(0.0, E1, 0.25), e2=E2), arms=3)
    truths = {}
    for name, step in (("t", E1), ("u", 0.25)):
        diff = 2.0 * step + 1.5 * E2
        truths[name] = diff, diff / 8.0
    yield from _coverage("", data, incr.long_term(index), truths, names=THREE_ARMS)


def cover_overlap(rng: np.random.Generator, run: int, runs: int) -> Cells:
    past = normal(rng, 5_000)
    index = _fit_normal(past, 5_000)
    arm = np.arange(16_000) % 2
    rng.shuffle(arm)  # the past users, who come first, fall in both arms by chance
    data = table(normal(rng, len(arm), arm=arm, e1=(0.0, E1), e2=E2, kept=past))
    data = data.with_columns(arm=pl.Series(np.array(LABELS)[arm]))
    yield from _coverage(OVERLAP, data, incr.long_term(index), USUAL)


def _excludes_zero(index: incr.surrogate.Index, data: pl.DataFrame) -> dict[str, float]:
    metric = incr.long_term(index)
    row = _rows(data, [metric])[metric.name, "t"]
    return {
        name: float(low > 0 or high < 0)
        for name, low, high in (
            ("lift", row.lift_lower, row.lift_upper),
            ("diff", row.diff_lower, row.diff_upper),
        )
    }


def aa(rng: np.random.Generator, run: int, runs: int, kind: str) -> Cells:
    """Treatment does nothing, in an index that is valid, confounded or bent."""
    if kind == "bent":
        past = pl.DataFrame(bent(rng, spending(rng, 200_000, buyers=0.2, sigma=1.0)))
        index = incr.surrogate.fit(past, outcome="y", short_term=["spend"])
        name = "Bent (a line through zero-heavy revenue), 200,000 past users"
    else:
        confounded = kind == "confounded"
        index = _fit_normal(normal(rng, 20_000, confounded=confounded), 20_000)
        name = f"{kind.capitalize()}, 20,000 past users"
    for n in (16_000, 160_000):
        if kind == "bent":
            data = table(bent(rng, spending(rng, n, buyers=0.2, sigma=1.0)))
        else:
            data = table(normal(rng, n, confounded=kind == "confounded"))
        yield "aa", f"{name} | {n:,}", _excludes_zero(index, data)


class World(NamedTuple):
    """A world of past experiments: each draws what it does to `s1`, and straight to `y`."""

    name: str
    confounded: bool = False  # the history's weights are not causal
    moves: tuple[float, float] = (0.10, 0.05)  # mean and spread of its effect on `s1`
    direct: tuple[float, float] = (0.0, 0.0)  # mean and spread of its direct effect on `y`
    null: float = 0.0  # the share of experiments that leave `s1` alone
    level: float = 0.0  # what `y` lies above the history's, in the experiments alone


WORLDS = {
    "valid": World("Valid"),
    "one_way": World("Confounded, past effects one way", confounded=True),
    "both_signs": World("Confounded, strong effects of both signs", True, moves=(0.0, 0.15)),
    "direct": World("Direct effects, mean 0.10", direct=(0.10, 0.10)),
    "direct_zero": World("Direct effects, mean 0", direct=(0.0, 0.10)),
    "mostly_null": World(
        "Confounded, 70% of experiments, the new one included, leave the confounded input alone",
        confounded=True,
        moves=(0.15, 0.10),
        null=0.7,
    ),
    "level": World("Users at a level 30% above the history's", level=2.4),
}
FAILING = ("one_way", "both_signs", "direct", "direct_zero")


def _experiment(rng: np.random.Generator, world: str, n: int) -> tuple[pl.DataFrame, float, float]:
    """An experiment of a world with effects of its own, and its true difference and lift."""
    held = WORLDS[world]
    e1 = 0.0 if rng.random() < held.null else rng.normal(*held.moves)
    direct = rng.normal(*held.direct)
    arm = np.arange(n) % 2
    diff = 2.0 * e1 + 1.5 * E2 + direct
    columns = normal(
        rng,
        n,
        arm=arm,
        e1=(0.0, e1),
        e2=E2,
        direct=direct,
        confounded=held.confounded,
        level=held.level,
    )
    found = table(columns)
    return found, diff, diff / (8.0 + held.level)


def _seen(check: incr.surrogate.IndexCheck) -> dict[str, float]:
    """What one check shows."""
    pooled = check.pooled("lift")
    if pooled.lower is None or pooled.upper is None or pooled.q_p_value is None:
        raise ValueError(f"only {pooled.experiments} experiments have a lift gap: none is pooled")
    if pooled.beyond is None:
        raise ValueError("no arm has a lift gap")
    gap = pooled.lower > 0 or pooled.upper < 0
    spread = pooled.q_p_value < check.alpha
    calls = [(arm.outcome_call, arm.index_call) for arm in check.arms]
    agree = sum(seen == said for seen, said in calls) / len(calls)
    chance = (
        sum(
            sum(seen == call for seen, _ in calls) * sum(said == call for _, said in calls)
            for call in ("higher", "lower", "inconclusive")
        )
        / len(calls) ** 2
    )
    found = {"gap": float(gap), "spread": float(spread), "speaks": float(gap or spread)}
    return found | {"beyond": pooled.beyond, "agree": agree, "chance": chance}


def checked(rng: np.random.Generator, run: int, runs: int, world: str) -> Cells:
    name, confounded = WORLDS[world][:2]
    index = _fit_normal(normal(rng, 200_000, confounded=confounded), 200_000)
    data, diff, lift = _experiment(rng, world, 16_000)
    metric = incr.long_term(index)
    covers = _covers(_rows(data, [metric])[metric.name, "t"], diff, lift)
    check, done = None, 0
    for count in CHECKED if run < runs else (12,):
        more = {f"e{k}": _experiment(rng, world, 16_000)[0] for k in range(done, count)}
        added = incr.surrogate.check(index, more, arm="arm", control="c")
        check, done = added if check is None else check + added, count
        # The new experiment's coverage says nothing of how many were checked: one row has it.
        yield "check", f"{name} | {count}", _seen(check) | (covers if count == 12 else {})


def small_history(rng: np.random.Generator, run: int, runs: int) -> Cells:
    past = normal(rng, 50_000)
    drawn = [_experiment(rng, "valid", 200_000) for _ in range(12)]
    new = _experiment(rng, "valid", 200_000)
    for n in (500, 5_000, 50_000):
        index = _fit_normal(past, n)
        metric = incr.long_term(index)
        for users in (20_000, 200_000):
            data, diff, lift = new[0].head(users), new[1], new[2]
            covers = _covers(_rows(data, [metric])[metric.name, "t"], diff, lift)
            named = {f"e{k}": one[0].head(users) for k, one in enumerate(drawn)}
            check = incr.surrogate.check(index, named, arm="arm", control="c")
            yield "small", f"{n:,} | {users:,}", covers | _seen(check)


# name, what one run of it does, and whether an acceptance bar reads it
GROUPS: dict[str, tuple[Callable[..., Cells], bool]] = {
    "Normal inputs": (cover_normal, True),
    "skewed spend": (partial(cover_line, name="Skewed", sigma=1.6, buyers=0.3), False),
    "zero-heavy spend": (partial(cover_line, name="Zero-heavy", sigma=2.0, buyers=0.1), False),
    "yes/no outcome": (cover_retained, False),
    "zero-heavy revenue": (cover_revenue, False),
    "covariate": (cover_covariate, True),
    "three arms": (cover_three_arms, True),
    "overlap": (cover_overlap, True),
    **{f"A/A {kind}": (partial(aa, kind=kind), True) for kind in ("valid", "confounded", "bent")},
    **{
        f"check: {key}": (partial(checked, world=key), key == "valid" or key in FAILING)
        for key in WORLDS
    },
    "small history": (small_history, False),
}


def one_run(job: tuple[str, int, int, int]) -> tuple[str, float, list]:
    """What one run of a group saw; its draws depend on the seed, the group and the run alone."""
    group, run, runs, seed = job
    begun = time.perf_counter()
    key = (seed, zlib.crc32(group.encode()), run)
    rng = np.random.default_rng(np.random.SeedSequence(key))
    cells = list(GROUPS[group][0](rng, run, runs))
    return group, time.perf_counter() - begun, cells


# --- Tables and bars -----------------------------------------------------------------------------


def rate(values: list[float]) -> str:
    """A rate and one standard error of the simulation."""
    se = float(np.std(values, ddof=1)) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return f"{np.mean(values):.3f} ±{se:.3f}"


def markdown(title: str, head: list[str], rows: list[list[str]], note: str) -> None:
    print(f"\n### {title}\n")
    for row in (head, ["---"] * len(head), *rows):
        print(f"| {' | '.join(row)} |")
    print(f"\n{note} ± is one standard error of the simulation.")


USUAL_SAID = (
    "The usual effect with Normal inputs moves s1 by 0.10 and s2 by 0.05, together "
    f"{NORMAL_DIFF:.3f} in outcome units on a control mean of 8"
)
DRAWN = (
    "Each experiment draws its effect on s1 with mean 0.10 and spread 0.05, where 0.10 is worth "
    "0.20 in outcome units on a control mean of 8, and moves s2 by 0.05"
)


def tables(found: dict) -> None:
    covered = [
        [
            row,
            rate(seen["lift"]),
            rate(seen["diff"]),
            f"{np.mean(seen['width']):.2f}" if seen["width"] else "—",
            rate(seen["ratio"]) if "ratio" in seen else "—",
        ]
        for (name, row), seen in found.items()
        if name == "coverage"
    ]
    head = ["Setting", "Lift covered", "Difference covered", "Half-width over waiting's (lift)"]
    note = (
        "95% intervals. Users per experiment: Normal inputs 16,000 (24,000 over three arms), "
        "skewed and zero-heavy spend 200,000, yes/no and revenue outcomes 100,000. "
        f"{USUAL_SAID}; of the three arms the two treatment arms move s1 by 0.10 and 0.25. "
        "Waiting is adjusted for the covariate where the row is."
    )
    head.append("Difference over the true one")
    markdown("Coverage of the true long-term effect", head, covered, note)

    rows = [
        [*row.split(" | "), rate(seen["lift"]), rate(seen["diff"])]
        for (name, row), seen in found.items()
        if name == "aa"
    ]
    head = ["Index", "Users in the experiment", "Lift interval excludes 0"]
    head.append("Difference interval excludes 0")
    markdown("A/A tests", head, rows, "Treatment does nothing; 95% intervals.")

    shown = ["Average gap excludes 0", '"No spread" rejected', "One or the other"]
    shown += ["Arms beyond their own error", "Calls agree", "Agreement by chance"]
    covering = ["New experiment: lift covered", "New experiment: difference covered"]
    keys = ("lift", "diff", "gap", "spread", "speaks", "beyond", "agree", "chance")
    for name, title, first, note in (
        (
            "check",
            "What a check shows (200,000 past users)",
            ["World", "Past experiments"],
            "Each past and new experiment has 16,000 users. The average gap is that of the "
            f"lifts. {DRAWN}; with effects of both signs the mean on s1 is 0 and the spread 0.15, "
            "and where most leave s1 alone the others draw 0.15 and 0.10. Direct effects have a "
            "spread of 0.10 in outcome units; at a level 30% above, control's mean is 10.4. A new "
            "experiment's coverage does not depend on how many past ones were checked.",
        ),
        (
            "small",
            "A valid index with a small history (twelve past experiments)",
            ["Past users", "Users in each experiment"],
            f"The new experiment is as large as each past one. The average gap is that of the "
            f"lifts. {DRAWN}.",
        ),
    ):
        rows = [
            [*row.split(" | "), *(rate(seen[key]) if key in seen else "" for key in keys)]
            for (table_name, row), seen in found.items()
            if table_name == name
        ]
        markdown(title, [*first, *covering, *shown], rows, note)


def _bar(what: str, values: list[float], level: float, *, at_least: bool = False) -> str:
    seen = float(np.mean(values))
    within = 2.0 * math.sqrt(level * (1.0 - level) / len(values))
    met = seen >= level if at_least else abs(seen - level) <= within
    wanted = "at least" if at_least else "level"
    said = f"| {what} | {seen:.4f} | {wanted} {level:.4f} | {within:.4f} | {len(values)} | "
    return said + f"{'met' if met else 'missed'} |"


def bars(found: dict) -> None:
    print("\n### Acceptance bars\n")
    print("| Bar | Rate | Wanted | Twice the simulation's error | Runs | Result |")
    print("| --- | --- | --- | --- | --- | --- |")
    for (name, row), seen in found.items():
        if name == "aa":
            for scale in ("lift", "diff"):
                print(_bar(f"1. A/A {scale}: {row.replace(' | ', ', ')} users", seen[scale], 0.05))
    # Every row with Normal inputs where the outcome is a line in them, the effect goes through them
    # alone, and the history has 5,000 users or more. Skewed spend needs more users than that.
    held = {f"Normal inputs, {n:,} past users": "coverage" for n in HISTORIES[1:]}
    held |= dict.fromkeys((COVARIATE, *THREE_ARMS.values(), OVERLAP), "coverage")
    held[f"{WORLDS['valid'].name} | 12"] = "check"
    for row, name in held.items():
        said = f"new experiment, {WORLDS['valid'].name} world" if name == "check" else row
        for scale in ("lift", "diff"):
            seen = found[name, row][scale]
            print(_bar(f"2. Coverage of the {scale}: {said}", seen, 0.95))
    for world in FAILING:
        name = WORLDS[world].name
        seen = found["check", f"{name} | 12"]
        print(
            _bar(
                f'3. Average gap or "no spread" speaks: {name}', seen["speaks"], 0.90, at_least=True
            )
        )
    seen = found["check", f"{WORLDS['valid'].name} | 12"]
    print(_bar("3. Average gap excludes 0: valid world", seen["gap"], 0.05))
    print(_bar('3. "No spread" rejected: valid world', seen["spread"], 0.05))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, help="runs of every row, for a quick look")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    begun = time.perf_counter()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    print(f"commit {commit.strip()}, seed {args.seed}, {args.jobs} jobs", file=sys.stderr)
    other = args.runs or OTHER_RUNS
    # A group that a bar reads goes on past `other` runs, and then does its bar rows alone.
    jobs = [
        (group, run, other, args.seed)
        for group, (_, barred) in GROUPS.items()
        for run in range(args.runs or (BAR_RUNS if barred else OTHER_RUNS))
    ]
    found: dict = defaultdict(lambda: defaultdict(list))
    spent: dict = defaultdict(list)
    with ProcessPoolExecutor(args.jobs) as pool:
        for done, (group, seconds, cells) in enumerate(pool.map(one_run, jobs), 1):
            spent[group].append(seconds)
            for name, row, seen in cells:
                for key, value in seen.items():
                    found[name, row][key].append(value)
            if done % max(len(jobs) // 20, 1) == 0:
                print(f"{done} of {len(jobs)} runs", file=sys.stderr)
    for group, seconds in spent.items():
        print(f"{group}: {np.mean(seconds):.2f} s a run", file=sys.stderr)
    tables(found)
    bars(found)
    print(f"{time.perf_counter() - begun:.0f} seconds", file=sys.stderr)


if __name__ == "__main__":
    main()
