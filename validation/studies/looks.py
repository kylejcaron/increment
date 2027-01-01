"""The simulated figures of docs/guides/looks.md and the pages that print them again."""

import math
from collections.abc import Callable, Iterable

import numpy as np
import polars as pl
from scipy.special import lambertw

import increment as incr
from validation._report import Figure, Measured, Section, share, study

PAGE = "docs/guides/looks.md"
LIMITS = "docs/limitations.md"
DIFFERENCES = "docs/differences.md"
LATER = "docs/development/later.md"
USERS = 5_000  # where no look has told a change or raised an alarm by then, none has
ALPHA = 0.05
CHANGE = ("better", "worse")
# Of the plain gap's square over its boundary: below it, no look is analyzed. Chosen from the
# runs whose alarm is lost in a separate simulation of 20,000 paths, before these studies ran:
# 0 of 897 with normal values, 3 of 1,025 in the one-sided case. It cannot hide a package that
# compared whole arms, as such an alarm passes it.
SCREEN = 0.5


def _plan(
    treated: float,
    expected: int,
    *,
    better: str = "higher",
    alternative: str = "two-sided",
) -> incr.Spec:
    """A plan of looks at one metric, for arms planned at these shares."""
    return incr.Spec(
        arm="arm",
        control="control",
        unit="id",
        exposed="day",
        metrics=[incr.mean("y", role="primary", better=better)],
        alternative=alternative,
        design=incr.Randomized(allocation={"control": 1 - treated, "treatment": treated}),
        sequential=incr.Sequential(method="asymptotic", expected_units=expected),
    )


def _users(treated: np.ndarray, y: np.ndarray, day: np.ndarray) -> pl.DataFrame:
    """One row per user in order of arrival, so a look is the first rows."""
    return pl.DataFrame(
        {
            "id": np.arange(len(y)),
            "day": day,
            "arm": np.where(treated, "treatment", "control"),
            "y": y,
        }
    )


def _grid(users: int, least: int) -> list[int]:
    """Looks from 40 users on, `least` apart and, later, a fiftieth of the users so far.

    Used where a look after every user costs too much or the screen below does not serve. It can
    only lose alarms: for false alarms in separate simulations of 10,000 paths, 3.60% read 3.21%
    (exponential values, 10% treated) and 0.47% read 0.45% (90% zeros, 5%); the median of 1,036
    users read 1,045, and 6.6% of canaries told read 6.3%.
    """
    looks, at = [], 40
    while at < users:
        looks.append(at)
        at += max(least, at // 50)
    return [*looks, users]


def _screened(
    treated: np.ndarray, y: np.ndarray, expected: int, *, lower_only: bool = False
) -> list[int]:
    """The looks, after every user, whose plain gap comes near the plan's boundary.

    The plain gap is that of all users of each arm, from running sums; the package may compare
    fewer of the larger arm. With skewed values and 10 or 5% treated the screen then loses the
    alarm of 16 to 36% of the runs that have one, so those cases use the grid. At 30% treated,
    one-sided, it lost 3 of 1,025.
    """
    n = np.arange(1, len(y) + 1)
    arms = []
    for arm in (~treated, treated):
        count = np.cumsum(arm)
        with np.errstate(invalid="ignore"):
            mean = np.cumsum(y * arm) / count
            arms.append((count, mean, (np.cumsum(y * y * arm) / count - mean**2) / count))
    (n0, mean0, var0), (n1, mean1, var1) = arms
    x = -1.0 - lambertw(-(ALPHA**2) / math.e, -1).real
    x = x * n / expected
    spent = 2 * ALPHA if lower_only else ALPHA  # one-sided: the level on one end of two
    boundary = (np.log1p(x) - 2 * math.log(spent)) * (1 + 1 / x)
    gap = mean1 - mean0
    with np.errstate(invalid="ignore", divide="ignore"):
        near = gap**2 / (var0 + var1) >= SCREEN * boundary
    near &= (n0 >= 20) & (n1 >= 20)  # no verdict before
    if lower_only:
        near &= gap < 0
    return (np.flatnonzero(near) + 1).tolist()


def _first_look(
    data: pl.DataFrame,
    plan: incr.Spec,
    looks: Iterable[int],
    words: tuple[str, ...] = CHANGE,
) -> tuple[int, int] | None:
    """The first look whose finding is one of `words`, and the look before it."""
    before = 0
    for users in looks:
        if incr.analyze(data.head(users), plan).row().finding in words:
            return before, users
        before = users
    return None


def _told(data: pl.DataFrame, plan: incr.Spec, looks: list[int]) -> int:
    """The users at which the metric was first called worse; twice the run's where never."""
    found = _first_look(data, plan, looks, ("worse",))
    if found is None:
        return 2 * USERS
    before, at = found
    while at - before > 1:  # back to the user at which it began, between the two looks
        middle = (before + at) // 2
        if incr.analyze(data.head(middle), plan).row().finding == "worse":
            at = middle
        else:
            before = middle
    return at


def _median(users: list[int]) -> Measured:
    """The median user, with half the width of one standard error of its rank."""
    ordered = np.sort(users)
    runs, half = len(ordered), max(1, round(math.sqrt(len(ordered)) / 2))
    low, high = ordered[max(0, runs // 2 - half)], ordered[min(runs - 1, runs // 2 + half)]
    return Measured(float(np.median(ordered)), float(high - low) / 2)


def _exponential(rng: np.random.Generator) -> np.ndarray:
    return rng.exponential(10.0, USERS)


def _revenue(rng: np.random.Generator) -> np.ndarray:
    """Zero for 90% of users, lognormal for the others."""
    return (rng.random(USERS) < 0.1) * rng.lognormal(3.0, 1.0, USERS)


def _halved(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return 0.5 * y


def _fewer_buyers(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return y * (rng.random(len(y)) < 0.5)


def _dead(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return np.zeros_like(y)


def _canaries(
    runs: int,
    rng: np.random.Generator,
    canary: float,
    draw: Callable[[np.random.Generator], np.ndarray],
    change: Callable[[np.ndarray, np.random.Generator], np.ndarray],
) -> list[int]:
    """When each of `runs` canaries with this change in treatment was told."""
    plan, looks, day = _plan(canary, 1_000), _grid(USERS, 5), np.arange(USERS) // 200
    told = []
    for _ in range(runs):
        treated = rng.random(USERS) < canary
        y = draw(rng)
        y = np.where(treated, change(y, rng), y)
        told.append(_told(_users(treated, y, day), plan, looks))
    return told


@study(
    runs=2_000,
    figures={
        "exponential halved, 10%": Figure(
            PAGE,
            "median user by which an exponential metric halved in a 10% canary is told",
            "user 510",
            value=510,
            rounding=5,
        ),
        "exponential halved, 5%": Figure(
            PAGE,
            "median user by which an exponential metric halved in a 5% canary is told",
            "user 1,030",
            value=1_030,
            rounding=5,
        ),
        "revenue halved, 5%": Figure(
            PAGE,
            "revenue halved in a 5% canary told within 5,000 users",
            "7 of 100",
            also=((LIMITS, "canary, was seen within 5,000"),),
        ),
        "revenue halved, 5%, later": Figure(
            LATER,
            "revenue halved in a 5% canary told within 5,000 users",
            "7%",
            near="told within 5,000 users",
        ),
        "exponential dead": Figure(
            PAGE,
            "median user by which an exponential metric gone from a 10% canary is told",
            "user 300",
            value=300,
            rounding=5,
        ),
        "revenue dead": Figure(
            PAGE,
            "median user by which revenue gone from a 10% canary is told",
            "user 3,500",
            value=3_500,
            rounding=50,
        ),
    },
)
def told(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    halved_10 = _canaries(runs, rng, 0.10, _exponential, _halved)
    halved_5 = _canaries(runs, rng, 0.05, _exponential, _halved)
    revenue_5 = _canaries(runs, rng, 0.05, _revenue, _fewer_buyers)
    seen = share(sum(users <= USERS for users in revenue_5), runs)
    return {
        "exponential halved, 10%": _median(halved_10),
        "exponential halved, 5%": _median(halved_5),
        "revenue halved, 5%": seen,
        "revenue halved, 5%, later": seen,
        "exponential dead": _median(_canaries(runs, rng, 0.10, _exponential, _dead)),
        "revenue dead": _median(_canaries(runs, rng, 0.10, _revenue, _dead)),
    }


def _normal(rng: np.random.Generator) -> np.ndarray:
    return rng.normal(10.0, 10.0, USERS)


def _alarms(
    runs: int,
    rng: np.random.Generator,
    treated_share: float,
    draw: Callable[[np.random.Generator], np.ndarray],
    looks_at: Callable[[np.ndarray, np.ndarray], list[int]],
) -> Measured:
    """How often a run without an effect is called changed at a look; the plan is for 200 users."""
    plan, day = _plan(treated_share, 200), np.arange(USERS) // 200
    alarms = 0
    for _ in range(runs):
        treated, y = rng.random(USERS) < treated_share, draw(rng)
        looks = looks_at(treated, y)
        alarms += _first_look(_users(treated, y, day), plan, looks) is not None
    return share(alarms, runs)


_FALSE_ALARMS = {
    "normal": "normal values, 35% treated",
    "exponential": "exponential values, 10% treated (a tenth of the runs)",
    "revenue": "90% zeros, 5% treated (a tenth of the runs)",
}
_TRIED = {
    "normal": "No effect, 35% treated, bell-shaped values: how often is one ever reported?",
    "exponential": "No effect, 10% treated, skewed values: how often is one ever reported?",
    "revenue": "No effect, 5% treated, 9 users in 10 at zero: how often is one ever reported?",
}


@study(
    runs=4_000,
    figures={
        f"{page}, {case}": Figure(
            path,
            f"two-sided false alarms from 20 users an arm, {values}",
            shown,
            kind="at most",
            value=0.05,
            also=also,
            # The row is the looks page's; the limitations print the same measurement.
            tried=_TRIED[case] if page == "looks" else None,
            right="5% or less" if page == "looks" else None,
            verdict="right" if page == "looks" else None,
        )
        for case, values in _FALSE_ALARMS.items()
        for page, path, shown, also in (
            ("looks", PAGE, "at most 5%", ((DIFFERENCES, "false alarms of 5 to 45%"),)),
            ("limitations", LIMITS, "kept to 5%", ()),
        )
    },
)
def false_alarms(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """Three of the cases first measured, each tuned to 200 users and judged on its own runs.

    Normal values with 35% treated, the highest; exponential with 10% and 90% zeros with 5%,
    each on a tenth of the runs. Comparing whole arms, the last gives a third false alarms.
    """
    fewer, grid = max(runs // 10, 1), _grid(USERS, 1)
    cases = {
        "normal": _alarms(runs, rng, 0.35, _normal, lambda treated, y: _screened(treated, y, 200)),
        "exponential": _alarms(fewer, rng, 0.10, _exponential, lambda treated, y: grid),
        "revenue": _alarms(fewer, rng, 0.05, _revenue, lambda treated, y: grid),
    }
    return {
        f"{page}, {case}": measured
        for case, measured in cases.items()
        for page in ("looks", "limitations")
    }


@study(
    runs=4_000,
    figures={
        "worst": Figure(
            PAGE,
            "false alarms where the arms lie otherwise than planned, worst case measured",
            "5.5%",
            kind="at most",
            also=(
                (LIMITS, "where the arms lie otherwise"),
                (DIFFERENCES, "false alarms of 5 to 45%"),
                (LATER, "where the arms lie otherwise"),
            ),
            tried="No effect, 30% treated where half was planned: how often is one reported?",
            right="5% or less",
            verdict="a little high",
        ),
    },
)
def other_shares(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """30% treated where half was planned, exponential values that rise by half over the run.

    One-sided, on the side that skewed values in unequal arms inflate: the worst case measured.
    """
    users = 3_000
    plan = _plan(0.5, 500, better="lower", alternative="less")
    day, rise = np.arange(users) // 200, 1 + 0.5 * np.arange(users) / users
    alarms = 0
    for _ in range(runs):
        treated, y = rng.random(users) < 0.3, rng.exponential(10.0, users) * rise
        looks = _screened(treated, y, 500, lower_only=True)
        data = _users(treated, y, day)
        alarms += _first_look(data, plan, looks, ("better",)) is not None
    return {"worst": share(alarms, runs)}


@study(
    runs=1_000,
    figures={
        "rollouts": Figure(
            PAGE,
            "rollouts from 2% to 25% treated, no effect, a metric that rises, called different",
            "every one was called",
            value=1.0,
            also=((LIMITS, "2% to 25% treated"),),
            tried="Share treated raised 2% to 25% as the metric grew, no effect: how often is one reported?",
            right="5% or less",
            verdict="far too high",
        ),
    },
)
def rollouts(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """Four stages of equal length, 2, 5, 10 and 25% treated, and 40 looks; one plan for all."""
    users, stages = 20_000, np.array((0.02, 0.05, 0.10, 0.25))
    arrival = np.arange(users) / users
    chance, rise = stages[(arrival * 4).astype(int)], 1 + 0.5 * arrival
    plan = _plan(float(stages.mean()), users // 4)
    looks = np.linspace(users // 40, users, 40).astype(int).tolist()
    day = (arrival * 28).astype(int)  # a week for each stage
    called = 0
    for _ in range(runs):
        data = _users(rng.random(users) < chance, rise * rng.normal(10.0, 5.0, users), day)
        called += _first_look(data, plan, looks) is not None
    return {"rollouts": share(called, runs)}


def _mismatch(data: pl.DataFrame, plan: incr.Spec) -> bool:
    """Whether the check of the arm sizes, run at the end of every day, ever failed."""
    return "allocation_mismatch" in incr.analyze(data, plan).decision.reasons


@study(
    runs=10_000,
    figures={
        "late": Figure(
            PAGE,
            "experiments at 10%, then 2% and 18% for 500 users each, whose check fails",
            "1 of 100",
            kind="at most",
            near="moves the counts little",
        ),
    },
)
def late_change(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """Eight days of 500 users: six at the planned 10%, then one at 2% and one at 18%."""
    day = np.repeat(np.arange(8), 500)
    treated_by_day = np.array((0.10,) * 6 + (0.02, 0.18))[day]
    plan = _plan(0.10, 4_000)
    seen = 0
    for _ in range(runs):
        data = _users(rng.random(len(day)) < treated_by_day, rng.normal(10.0, 5.0, len(day)), day)
        seen += _mismatch(data, plan)
    return {"late": share(seen, runs)}


@study(
    runs=10_000,
    figures={
        "seen": Figure(
            PAGE,
            "experiments at 8% and then 12% treated whose arm sizes fail the check",
            "6 of 100",
            near="So is a small one",
        ),
        "unseen": Figure(
            PAGE,
            "experiments at 8% and then 12% treated whose arm sizes never fail the check",
            "9 of 10",
            kind="at least",
            near="too small for the counts",
        ),
    },
)
def small_change(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """About 5,000 users over four weeks, fewer at weekends; the share rises halfway through."""
    week = np.tile((1.3, 1.2, 1.1, 1.1, 1.0, 0.4, 0.3), 4)
    week = week / week.sum()
    treated_by_day = np.where(np.arange(28) < np.searchsorted(week.cumsum(), 0.5), 0.08, 0.12)
    plan = _plan(0.10, 5_000)
    seen = 0
    for _ in range(runs):
        day = np.repeat(np.arange(28), rng.poisson(5_000 * week))
        treated = rng.random(len(day)) < treated_by_day[day]
        data = _users(treated, rng.normal(10.0, 5.0, len(day)), day)
        seen += _mismatch(data, plan)
    return {"seen": share(seen, runs), "unseen": share(runs - seen, runs)}


@study(
    runs=400,
    figures={
        "weekend": Figure(
            PAGE,
            "sound experiments blocked where one arm's weekend users are dated Monday",
            "97 of 100",
            near="rests at the weekend",
            tried="One arm's weekend users dated Monday: how often is a sound experiment blocked?",
            right="0.1% or less",
            verdict="far too high",
        ),
    },
)
def weekend_job(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """Four weeks of about 2,000 users a day, equal arms, one check at the end."""
    plan, days = _plan(0.5, 56_000), 28
    blocked = 0
    for _ in range(runs):
        day = np.repeat(np.arange(days), rng.poisson(2_000 * rng.gamma(4, 0.25, days)))
        treated = rng.random(len(day)) < 0.5
        monday = day + 7 - day % 7
        late = treated & (day % 7 >= 5) & (monday < days)  # the last weekend has no Monday
        data = _users(treated, rng.normal(10.0, 5.0, len(day)), np.where(late, monday, day))
        blocked += _mismatch(data, plan)
    return {"weekend": share(blocked, runs)}


SECTIONS = (
    Section(
        "Looks: if you check again and again, do you see effects that aren't there?",
        "We made up {runs} experiments without any effect (a tenth as many for rows 2 and 3), "
        "planned for 200 users, and looked again and again while 5,000 arrived. The last row "
        "has 3,000 users, planned for 500, with skewed values that rise by half, and looks "
        "only for a fall.",
        (false_alarms, other_shares),
    ),
    Section(
        "Looks: how soon does a look tell you that a change did harm?",
        "We made up {runs} canaries, where a small share of users gets the change, for each "
        "case below: 5,000 users, 200 a day, and a look after every few users.",
        (told,),
        "Skewed values, like order sizes, cut in half: half of the canaries were reported worse "
        "by user {exponential halved, 10%} with 10% treated, and by user "
        "{exponential halved, 5%} with 5%. If those values all drop to zero, 10% treated: by "
        "user {exponential dead}. Where 9 users in 10 buy nothing and all revenue is gone, 10% "
        "treated: by user {revenue dead}. Where half of the buyers stop buying, 5% treated, "
        "only {revenue halved, 5%} canaries were reported within the 5,000 users.",
    ),
    Section(
        "Looks: may you change the share of users treated while the experiment runs?",
        "We made up {runs} experiments or more without any effect, where the share treated "
        "changed on the way. In the row below, 20,000 users came in four equal stages while "
        "the metric grew by half, with 40 looks.",
        (rollouts, late_change, small_change),
        "So keep the share fixed. The share is also checked at the end of every day, and a "
        "clear change blocks the result. Late or small changes mostly pass that check: it "
        "noticed only {late} experiments where 10% treated for 3,000 users became 2% and then "
        "18% for 500 each, and {seen} experiments of 5,000 users where 8% became 12%.",
    ),
    Section(
        "Looks: what if one arm's users are written down a day or two late?",
        "We made up {runs} sound experiments: two equal arms, four weeks, about 2,000 users a "
        "day. A job that rests at the weekend dated one arm's Saturday and Sunday users on "
        "Monday.",
        (weekend_job,),
        "Record the day a user entered, not the day the row was written. The block stays at "
        "every later look: fix the dates, then start again with the same plan and without "
        "previous=, which names the look before.",
    ),
)
