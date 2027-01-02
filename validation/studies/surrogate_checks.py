"""Simulated figures of the checks of an index, printed in the guide and the limitations."""

import math
from fractions import Fraction
from statistics import NormalDist
from typing import cast

import numpy as np
import polars as pl
from scipy import stats

import increment as incr
from increment.numerics import narrowest_df
from increment.surrogate.record import ArmGap, ExperimentGap, IndexCheck
from increment.surrogate.slope import learn
from validation._report import Figure, Measured, Section, share, study

GUIDE, LIMITS = "docs/guides/long-term.md", "docs/limitations.md"
HELD, NEAR = "held a new experiment's gap", "The weights' numbers move together"
BESIDE = ((LIMITS, "Where exactly"),)
Z = NormalDist().inv_cdf(0.975)
PAST, PART = 50_000, 2_500  # past users of an index; users in each part of a check


def _covered(rng: np.random.Generator, past: int, spread: float) -> bool:
    """Whether a further gap falls inside the allowance of `past` experiments, each of error 1."""
    diff = rng.normal(0.0, np.hypot(spread, 1.0), past)
    # the log and level fields are not used here
    gaps = tuple(
        ExperimentGap(f"e{k}", 1, 8_000, 8_000, float(d), 1.0, None, None, None, None)
        for k, d in enumerate(diff)
    )
    ends = IndexCheck("y", ("s1",), 0.0, (1.0,), 0.05, None, (), gaps).new_gap("diff")
    assert ends is not None  # four past experiments or more
    new = spread * rng.normal()
    return ends[0] <= new <= ends[1]


@study(
    runs=10_000,
    figures={
        "four": Figure(GUIDE, "four past", "98 of 100", kind="at least", near=HELD, also=BESIDE),
        "thirty": Figure(GUIDE, "thirty past", "92 of 100", near=HELD, also=BESIDE),
    },
)
def allowance(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    # The spread at which each number of experiments held it least, in the method note's table.
    four = [_covered(rng, 4, 1.0) for _ in range(runs)]
    thirty = [_covered(rng, 30, 0.5) for _ in range(runs)]
    return {
        "four": share(sum(four), len(four)),
        "thirty": share(sum(thirty), len(thirty)),
    }


def _table(rng: np.random.Generator, treated: np.ndarray) -> pl.DataFrame:
    n = treated.size
    s1 = rng.normal(10.0, 3.0, n) + 0.5 * treated
    s2 = rng.normal(0.2, 0.4, n) + 0.05 * treated
    x = rng.normal(0.0, 1.0, n)
    y = 5.0 + 2.0 * s1 + 3.0 * s2 + 0.5 * x + rng.normal(0.0, 2.0, n)
    return pl.DataFrame({"y": y, "s1": s1, "s2": s2, "x": x, "arm": np.where(treated, "t", "c")})


@study(
    runs=200,
    figures={
        "uneven": Figure(
            GUIDE,
            "tenths, valid index",
            "5 of 100",
            near="as chance",
            tried="A sound index: how often do its groups of users seem to differ?",
            right="5%",
            verdict="right",
        )
    },
)
def tenths(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    uneven = several = 0
    for _ in range(runs):
        past = _table(rng, np.zeros(PAST, dtype=bool))
        index = incr.surrogate.fit(past, outcome="y", short_term=["s1", "s2"], covariate=["x"])
        tables = {f"e{k}": _table(rng, rng.random(20_000) < 0.5) for k in range(12)}
        hit, count = incr.surrogate.check(index, tables, arm="arm", control="c").uneven()
        uneven, several = uneven + hit, several + count
    return {"uneven": share(uneven, several)}


def _shop(rng: np.random.Generator, n: int) -> pl.DataFrame:
    bought = rng.random(n) < 0.2
    spend = bought * rng.gamma(2.0, 25.0, n)
    before = rng.gamma(2.0, 10.0, n)
    repeat = bought * (60 + 12 * np.sqrt(spend)) * rng.gamma(4.0, 0.25, n)
    revenue = spend + repeat + 2 * before + rng.gamma(2.0, 5.0, n)
    names = ["revenue_180d", "revenue_14d", "bought_14d", "pre_revenue"]
    return pl.DataFrame(dict(zip(names, [revenue, spend, bought * 1.0, before], strict=True)))


def _lognormal(rng: np.random.Generator, n: int) -> pl.DataFrame:
    bought = rng.random(n) < 0.2
    s1, s2 = bought * rng.lognormal(0.0, 1.5, n), bought.astype(float)
    x = rng.normal(0.0, 1.0, n)
    y = 5.0 + 2.0 * s1 + 3.0 * s2 + 0.5 * x + rng.normal(0.0, 2.0, n)
    return pl.DataFrame({"y": y, "s1": s1, "s2": s2, "x": x})


def _flags(rng: np.random.Generator, make, outcome, short, cov) -> dict[str, bool]:
    """Which weights, the constant included, leave out zero in another part of users."""
    fit = incr.surrogate.fit(make(rng, PART), outcome=outcome, short_term=short, covariate=cov)
    check = incr.surrogate.check_users(fit, make(rng, PART))
    return {
        one.column: abs(one.change) > Z * one.change_se
        for one in check.weights
        if one.change is not None and one.change_se is not None
    }


@study(runs=2000, figures={"shop": Figure(GUIDE, "two of four, shop", "7 of 100", near=NEAR)})
def shop_checks(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    hits = 0
    for _ in range(runs):
        flags = _flags(rng, _shop, "revenue_180d", ["revenue_14d", "bought_14d"], ["pre_revenue"])
        hits += sum(flags.values()) >= 2
    return {"shop": share(hits, runs)}


@study(
    runs=2000,
    figures={
        "spend": Figure(
            GUIDE,
            "lognormal spend",
            "7 of 100",
            near="long tail",
            tried="Nothing changed: how often does the weight of a long-tailed column seem to?",
            right="5%",
            verdict="a little high",
        )
    },
)
def lognormal_checks(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    hits = sum(
        _flags(rng, _lognormal, "y", ["s1", "s2"], ["x"]).get("s1", False) for _ in range(runs)
    )
    return {"spend": share(hits, runs)}


def _many(rng: np.random.Generator, n: int) -> pl.DataFrame:
    values = rng.normal(1.0, 1.0, (n, 14))
    named = {f"c{j}": values[:, j] for j in range(14)}
    return pl.DataFrame({"y": values.sum(axis=1) + rng.normal(0.0, 1.0, n), **named})


@study(
    runs=1000,
    figures={"below": Figure(GUIDE, "inputs_shift below 0.1", "95 of 100", near="`inputs_shift`")},
)
def joint(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    names = [f"c{j}" for j in range(14)]
    below = 0
    for _ in range(runs):
        index = incr.surrogate.fit(_many(rng, PAST), outcome="y", short_term=names)
        control, treatment = _many(rng, 1000), _many(rng, 1000)
        both = pl.concat(
            [control.with_columns(arm=pl.lit("c")), treatment.with_columns(arm=pl.lit("t"))]
        )
        result = incr.analyze(
            both, metrics=[incr.long_term(index, name="long")], arm="arm", control="c"
        )
        below += float(cast(float, result.rows[0].extra["inputs_shift"])) < 0.1
    return {"below": share(below, runs)}


NOTE = "docs/development/methods/surrogate.md"


def _taught(rng: np.random.Generator, past: int, *, alike: bool) -> bool | None:
    """Whether the slope's interval holds the true one, where the true slope, the size of the
    effects and their distance from the line are drawn; None where no slope is learned. Without
    `alike` the experiments' errors differ up to tenfold."""
    slope, moved = rng.choice([0.0, 0.5, 1.0]), rng.choice([2.0, 4.0])
    off = rng.choice([0.0, 1.0, 3.0])
    size = np.ones(past) if alike else np.exp(rng.uniform(0.0, np.log(10.0), past))
    sx, sy = 0.010 * size, 0.012 * size
    both = 0.4 * sx * sy  # the covariance of an arm's two effects
    first, second = rng.normal(size=(2, past))
    true = rng.normal(0.0, moved * 0.010, past)
    x = true + sx * first
    y = slope * true + rng.normal(0.0, off * 0.012, past)
    y += sy * (0.4 * first + np.sqrt(1 - 0.4**2) * second)
    gap = np.sqrt(sx**2 + sy**2 - 2 * both)
    arms = []
    for k, effects in enumerate(np.column_stack([y, sy, x, sx, gap]).tolist()):
        arms.append(ArmGap(f"e{k}", "t", 9, 9, *effects, *effects, "inconclusive", "inconclusive"))
    found = learn(arms, 0.05)
    if found.lower is None or found.upper is None:
        return None
    return found.lower <= slope <= found.upper


TAUGHT = {4: ("50%", "93%", "91%"), 6: ("71%", "94%", "89%")}
TAUGHT |= {12: ("93%", "94%", "93%"), 30: ("100%", "95%", "95%")}


@study(
    runs=5000,
    figures={
        f"{past} {what}": Figure(
            NOTE,
            f"slope {what}, {past} past",
            shown,
            near=f"| {past} | ",
            also=((LIMITS, "held the true slope"),)
            if (past, what) in ((4, "held"), (6, "held unlike"))
            else (),
        )
        for past, row in TAUGHT.items()
        for what, shown in zip(("learned", "held", "held unlike"), row, strict=True)
    },
)
def slope_interval(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    found = {}
    for past in TAUGHT:
        alike, unlike = (
            [_taught(rng, past, alike=same) for _ in range(runs)] for same in (True, False)
        )
        held, others = ([one for one in ran if one is not None] for ran in (alike, unlike))
        found[f"{past} learned"] = share(len(held), runs)
        found[f"{past} held"] = share(sum(held), len(held))
        found[f"{past} held unlike"] = share(sum(others), len(others))
    return found


PAST_SPREAD, USERS_SE = 0.010, 0.010  # one index effect's size; one experiment's error on it
CELLS = {  # name: (past experiments, the slope the index truly has, the new change's size)
    "right 4": (4, 1.0, 3.0),
    "right 12": (12, 1.0, 3.0),
    "wrong 12": (12, 0.5, 7.5),
    "wrong 30": (30, 0.5, 7.5),
}
SHOWN = {  # what each cell prints, of the histories where a slope was learned
    "right 4": ("learned", "calibrated holds", "decides calibrated", "decides today"),
    "right 12": ("learned", "calibrated holds", "decides calibrated", "decides today"),
    "wrong 12": ("calibrated holds", "today holds"),
    "wrong 30": ("calibrated holds", "today holds"),
}
TEXT = {
    "right 4 learned": "59 of 100",
    "right 4 calibrated holds": "99 of 100",
    "right 4 decides calibrated": "6 of 100",
    "right 4 decides today": "52 of 100",
    "right 12 learned": "99 of 100",
    "right 12 calibrated holds": "97 of 100",
    "right 12 decides calibrated": "21 of 100",
    "right 12 decides today": "54 of 100",
    "wrong 12 calibrated holds": "97 of 100",
    "wrong 12 today holds": "35 of 100",
    "wrong 30 calibrated holds": "96 of 100",
    "wrong 30 today holds": "35 of 100",
}


def _calibrated(
    rng: np.random.Generator, past: int, slope: float, change: float
) -> tuple[bool, bool, bool, bool] | None:
    """For one history: whether the calibrated and today's intervals hold the new experiment's true
    effect, and whether each decides it; None where no slope is learned. The past experiments'
    errors are alike, as in the slope interval study."""
    off = rng.choice([0.0, 1.0, 3.0])
    sy = 0.012
    both = 0.4 * PAST_SPREAD * sy  # the covariance of an arm's two effects
    first, second = rng.normal(size=(2, past))
    true = rng.normal(0.0, 3.0 * PAST_SPREAD, past)
    x = true + PAST_SPREAD * first
    y = slope * true + rng.normal(0.0, off * 0.012, past)
    y += sy * (0.4 * first + math.sqrt(1 - 0.4**2) * second)
    gap = math.sqrt(PAST_SPREAD**2 + sy**2 - 2 * both)
    arms = [
        ArmGap(
            f"e{k}",
            "t",
            9,
            9,
            yk,
            sy,
            xk,
            PAST_SPREAD,
            gap,
            *(None,) * 5,
            "inconclusive",
            "inconclusive",
        )
        for k, (yk, xk) in enumerate(zip(y.tolist(), x.tolist(), strict=True))
    ]
    fit = learn(arms, 0.05, scale="diff")
    if fit.slope is None:
        return None
    new_true = rng.normal(0.0, change * PAST_SPREAD)
    new_x = new_true + USERS_SE * rng.normal()
    truth = slope * new_true + rng.normal(0.0, off * 0.012)
    done = fit.applied(Fraction(10), Fraction(10) + Fraction(new_x), (USERS_SE**2, 0.0, 0.0))
    df = min(1000.0, narrowest_df(done.own, 1000.0, done.history, done.history_df, 0.025))
    half = stats.t.isf(0.025, df) * math.sqrt(done.variance[0])
    low, high = done.step - half, done.step + half
    plain = Z * USERS_SE
    return (
        low <= truth <= high,
        new_x - plain <= truth <= new_x + plain,
        low > 0 or high < 0,
        new_x - plain > 0 or new_x + plain < 0,
    )


@study(
    runs=2000,
    figures={key: Figure(GUIDE, key, text) for key, text in TEXT.items()},
)
def calibrated(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    found = {}
    by = {"calibrated holds": 0, "today holds": 1, "decides calibrated": 2, "decides today": 3}
    for name, (past, slope, change) in CELLS.items():
        got = [
            row
            for row in (_calibrated(rng, past, slope, change) for _ in range(runs))
            if row is not None
        ]
        for what in SHOWN[name]:
            if what == "learned":
                found[f"{name} {what}"] = share(len(got), runs)
            else:
                found[f"{name} {what}"] = share(sum(row[by[what]] for row in got), len(got))
    return found


SECTIONS = (
    Section(
        "Long-term index: how large may the error of a new experiment be?",
        "We made up {runs} histories of past experiments, each with an error of its own, and then "
        "one experiment more. We asked whether that one's error fell inside the range that "
        "incr.surrogate.check gives for it, where the range does worst.",
        (allowance,),
        "With 4 past experiments the range held the new error in {four} cases, and with 30 in "
        "{thirty} cases. Read it as an allowance, not as a 95% interval.",
    ),
    Section(
        "Long-term index: does the range of the slope hold the true one?",
        "We made up {runs} histories of each length, whose outcomes followed the index's effect by "
        "a slope of 0, 0.5 or 1, and learned the slope and its 95% range as incr.surrogate.check "
        "does.",
        (slope_interval,),
        "Where a slope was learned, its range held the true one in {4 held} of cases with 4 past "
        "experiments and {30 held} with 30. Where the experiments' errors differed up to tenfold, "
        "in {4 held unlike} and {30 held unlike}.",
    ),
    Section(
        "Long-term index: does the check by groups of users see an error that isn't there?",
        "We made up {runs} sound indexes, each checked on 12 past experiments of 20,000 users. The "
        "check compares ten groups of users, from a low to a high index.",
        (tenths,),
    ),
    Section(
        "Long-term index: do newer users seem to have changed when they haven't?",
        "We made up {runs} pairs of 2,500 users each, all alike, fitted the index on one part and "
        "checked it on the other (incr.surrogate.check_users). One kind of spending had a very "
        "long tail.",
        (lognormal_checks, shop_checks),
        "The weights move together, so two at once are no proof of a change: in an ordinary shop, "
        "two or more of the four seemed to change in {shop} cases.",
    ),
    Section(
        "Long-term index: do an experiment's users read as unlike the past ones when they are not?",
        "We made up {runs} experiments with 1,000 users in control, all like the past users, and an "
        "index of 14 columns. The shift (inputs_shift) is 0 for users exactly alike.",
        (joint,),
        "The shift stayed below 0.1 in {below} experiments.",
    ),
    Section(
        "Long-term index: does the calibrated interval hold when the index is wrong?",
        "We made up {runs} histories for each of four cells. Each had an index whose slope on the "
        "outcome is 1 (right) or 0.5 (wrong), past experiments of it, and one new experiment. "
        "Where a slope was learned, we compared the calibrated interval with today's.",
        (calibrated,),
    ),
)
