"""The simulated figures of docs/guides/days.md: the ratio of the last week to the first, and the
calendar case of users who entered together."""

from dataclasses import dataclass

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, Measured, Section, share, study

GUIDE = "docs/guides/days.md"
LIMITS = "docs/limitations.md"
WRONG = "Wrong alarms"  # the guide's line for the ratio
ALSO = ((LIMITS, "The last week against the first"),)
ENTRY = np.arange(21)  # a user enters on day 0 to 20
GROWTH = 1.015  # the calendar trend, per day
LATE = 0.6  # week 4 is worth this share of the same calendar run
TREATED_LIFT = 1.05  # on both weeks of the treatment, so the ratio does not see it


def _factor(day: np.ndarray) -> np.ndarray:
    """The calendar factor: a weekend is 30% busier, with a trend of 1.5% a day."""
    return np.where(day % 7 >= 5, 1.3, 1.0) * GROWTH**day


FIRST = np.sum([_factor(ENTRY + k) for k in range(7)], axis=0)  # week 1 of each entry day
LAST = np.sum([_factor(ENTRY + k) for k in range(21, 28)], axis=0)  # week 4


@dataclass(frozen=True)
class Cell:
    key: str
    users: int
    sd: float | None  # the log standard deviation of an order; None for counts
    check: str  # "wrong" for the rows that show an interval, "withheld" for all rows


COUNTS = (Cell("count 60", 60, None, "wrong"), Cell("count 400", 400, None, "wrong"))
AMOUNTS = (
    Cell("amount 60", 60, 1.5, "withheld"),
    Cell("amount, 2 60", 60, 2.0, "withheld"),
    Cell("amount 400", 400, 1.5, "wrong"),
    Cell("amount, 2 400", 400, 2.0, "wrong"),
)

COUNT_FIGURES = {
    "count 60 wrong": Figure(
        GUIDE,
        "wrong alarms, counts, 60 an arm",
        "6%",
        near=WRONG,
        also=ALSO,
        tried="Counts, 60 users an arm, nothing changes: how often is a change reported?",
        right="5%",
        verdict="a little high",
    ),
    "count 400 wrong": Figure(
        GUIDE,
        "wrong alarms, counts, 400 an arm",
        "5%",
        near=WRONG,
        also=ALSO,
        tried="Counts, 400 users an arm, nothing changes: how often is a change reported?",
        right="5%",
        verdict="about right",
    ),
}
AMOUNT_FIGURES = {
    "amount 60 withheld": Figure(
        GUIDE,
        "withheld, amounts, 60 an arm",
        "most",
        kind="at least",
        value=0.5,
        near=WRONG,
        also=ALSO,
    ),
    "amount, 2 60 withheld": Figure(
        GUIDE,
        "withheld, amounts, sd 2, 60 an arm",
        "most",
        kind="at least",
        value=0.5,
        near=WRONG,
        also=ALSO,
    ),
    "amount 400 wrong": Figure(
        GUIDE, "wrong alarms, amounts, 400 an arm", "6%", near=WRONG, also=ALSO
    ),
    "amount, 2 400 wrong": Figure(
        GUIDE,
        "wrong alarms, amounts, sd 2, 400 an arm",
        "8%",
        near=WRONG,
        also=ALSO,
        tried="Amounts, 400 users an arm, sd 2, nothing changes: how often is a change reported?",
        right="5%",
        verdict="too high",
    ),
}
CALENDAR_FIGURES = {
    "calendar higher": Figure(
        GUIDE,
        "a calendar effect read as age, 10,000 users in three days",
        "198 of 200",
        near="Users who entered together",
        tried="Users who entered together, a calendar effect and none with age: how often is "
        "a rise read?",
        right="5% or less",
        verdict="far too high",
    ),
}


def _mu(zeros: float, first: np.ndarray) -> float:
    """The rate at which the share at zero in the first week is `zeros`: the mean over the entry
    days of `(1 + 2 mu S) ** -0.5`, which falls as mu grows, so bisection finds it."""
    low, high = 0.0, 1e6
    for _ in range(200):
        mid = (low + high) / 2
        if np.mean((1 + 2 * mid * first) ** -0.5) > zeros:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def _total(rng: np.random.Generator, orders: np.ndarray, sd: float | None) -> np.ndarray:
    """A count of orders, or the sum of that many log-normal amounts when `sd` is given."""
    if sd is None:
        return orders.astype(float)
    owner = np.repeat(np.arange(len(orders)), orders)
    amounts = rng.lognormal(0.0, sd, owner.size)
    return np.bincount(owner, weights=amounts, minlength=len(orders))


def _week_ratio(rng: np.random.Generator, cell: Cell):
    """One experiment with no effect: the ratio of week 4 to week 1, treatment against control."""
    mu = _mu(0.5, FIRST)
    arm = np.repeat(["control", "treatment"], cell.users)
    entry = rng.integers(0, ENTRY.size, 2 * cell.users)
    lift = np.where(arm == "treatment", TREATED_LIFT, 1.0)
    u = rng.gamma(0.5, 2.0, 2 * cell.users)  # each user's own rate, mean 1
    first = rng.poisson(mu * u * lift * FIRST[entry])
    last = rng.poisson(mu * u * lift * LATE * LAST[entry])
    frame = pl.DataFrame(
        {
            "arm": arm,
            "week_1": _total(rng, first, cell.sd),
            "week_4": _total(rng, last, cell.sd),
        }
    )
    metrics = [incr.ratio("week_4", "week_1")]
    return incr.analyze(frame, arm="arm", control="control", metrics=metrics).row()


def _measure(cells: tuple[Cell, ...], runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    found = {}
    for cell in cells:
        rows = [_week_ratio(rng, cell) for _ in range(runs)]
        shown = [row for row in rows if getattr(row, "lift_lower", None) is not None]
        if cell.check == "wrong":
            wrong = sum(row.lift_lower > 0 or row.lift_upper < 0 for row in shown)
            found[f"{cell.key} wrong"] = share(wrong, len(shown))
        else:
            found[f"{cell.key} withheld"] = share(runs - len(shown), runs)
    return found


# The calendar case: 5,000 users an arm entering on days 0 to 2, with the rate set so that half
# the first weeks are zero, and a lift of 20% on calendar days 7 to 13 against 5% on the others.
CALENDAR_USERS = 5_000
CALENDAR_ENTRY = np.arange(3)


def _calendar_sum(days: range, *, lift: bool) -> np.ndarray:
    """Each entry day's volume over `days` since entering, with the lift on calendar days if asked."""
    total = np.zeros(CALENDAR_ENTRY.size)
    for k in days:
        day = CALENDAR_ENTRY + k
        gain = np.where((day >= 7) & (day <= 13), 1.20, 1.05) if lift else 1.0
        total += _factor(day) * gain
    return total


WEEK_1 = _calendar_sum(range(7), lift=False)
WEEK_2 = _calendar_sum(range(7, 14), lift=False)
WEEK_1_TREATED = _calendar_sum(range(7), lift=True)
WEEK_2_TREATED = _calendar_sum(range(7, 14), lift=True)


def _calendar_ratio(rng: np.random.Generator):
    mu = _mu(0.5, FIRST[: CALENDAR_ENTRY.size])
    arm = np.repeat(["control", "treatment"], CALENDAR_USERS)
    treated = arm == "treatment"
    entry = rng.integers(0, CALENDAR_ENTRY.size, 2 * CALENDAR_USERS)
    u = rng.gamma(0.5, 2.0, 2 * CALENDAR_USERS)  # each user's own rate, mean 1
    week_1 = rng.poisson(mu * u * np.where(treated, WEEK_1_TREATED[entry], WEEK_1[entry]))
    week_2 = rng.poisson(mu * u * np.where(treated, WEEK_2_TREATED[entry], WEEK_2[entry]))
    frame = pl.DataFrame({"arm": arm, "week_1": week_1, "week_2": week_2})
    metrics = [incr.ratio("week_2", "week_1")]
    return incr.analyze(frame, arm="arm", control="control", metrics=metrics).row()


@study(runs=4_000, figures=COUNT_FIGURES)
def counts(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return _measure(COUNTS, runs, rng)


@study(runs=2_000, figures=AMOUNT_FIGURES)
def amounts(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return _measure(AMOUNTS, runs, rng)


@study(runs=200, figures=CALENDAR_FIGURES)
def calendar(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    hits = 0
    for _ in range(runs):
        lower = _calendar_ratio(rng).lift_lower
        hits += lower is not None and lower > 0
    return {"calendar higher": share(hits, runs)}


SECTIONS = (
    Section(
        "Days: comparing the last week with the first, how often is a change reported that "
        "isn't there?",
        "We made up experiments in which nothing changed, for counts and for amounts, with 60 "
        "and 400 users an arm. Each was analyzed as the ratio of the fourth week to the first. "
        "Experiments that show no interval are left out.",
        (counts, amounts),
        "With 60 users an arm, amounts mostly show no interval, so wait for more users.",
    ),
    Section(
        "Days: when users entered together, does the last week against the first read a change "
        "that is only the calendar?",
        "We made up 200 experiments of 10,000 users who entered within three days. The "
        "treatment adds 20% to sales in calendar days 7 to 13 and 5% on other days, and the "
        "ratio of the second week to the first was analyzed.",
        (calendar,),
        "Compare users who entered in different weeks: entry over several weeks weakens this "
        "and does not remove it.",
    ),
)
