"""The simulated planning figures of docs/guides/planning.md and the pages that repeat them."""

import math
from collections.abc import Callable, Iterator

import numpy as np
import polars as pl
from scipy.stats import lognorm

import increment as incr
from validation._report import Figure, Measured, Section, average, share, study

GUIDE = "docs/guides/planning.md"
SIZING = "docs/development/methods/sequential_sizing.md"
# Findings that say a look told the arms, or a margin, apart.
TOLD = ("better", "worse", "higher", "lower", "no_worse")
FLOOR = 20  # a look with fewer units in an arm gives no verdict

Draw = Callable[[np.random.Generator, int, float], dict[str, np.ndarray]]


def _normal(mean: float, sd: float) -> Draw:
    return lambda rng, n, lift: {"y": rng.normal(mean * (1 + lift), sd, n)}


def _exponential(rng: np.random.Generator, n: int, lift: float) -> dict[str, np.ndarray]:
    return {"y": rng.exponential(20.0, n)}


def _buyers(rng: np.random.Generator, n: int, lift: float) -> dict[str, np.ndarray]:
    return {"y": (rng.random(n) < 0.05) * rng.lognormal(3, 0.8, n)}


def _with_covariate(rng: np.random.Generator, n: int, lift: float) -> dict[str, np.ndarray]:
    x = rng.normal(size=n)
    y = 10 + 5 * (0.6 * x + 0.8 * rng.normal(size=n))
    return {"y": y, "x": x}


def _pair(rng: np.random.Generator, n: int, lift: float) -> dict[str, np.ndarray]:
    w = rng.normal(2.0, 0.5, n)
    return {"y": 1.5 * w + rng.normal(0, 0.8, n), "w": w}


def _scaled(draw: Draw) -> Draw:
    """The lift multiplies each value instead of adding to it."""

    def drawn(rng: np.random.Generator, n: int, lift: float) -> dict[str, np.ndarray]:
        values = draw(rng, n, 0.0)
        return values | {"y": values["y"] * (1 + lift)}

    return drawn


def _plans() -> dict[str, tuple]:
    """Each case's baseline, metric, treated share, lift and draw, as first measured."""
    base = incr.Baseline
    mean = incr.mean("y")
    buy = 0.05 * math.exp(3.32)
    buyers = base.mean(buy, math.sqrt(0.05 * math.exp(6 + 2 * 0.64) - buy**2))
    spread = math.hypot(0.75, 0.8)
    ratio = base.ratio(
        numerator_mean=3.0,
        denominator_mean=2.0,
        numerator_sd=spread,
        denominator_sd=0.5,
        correlation=0.75 / spread,
    )
    guard = incr.mean("y", role="guardrail", better="higher", margin_lift=0.05)
    normal = _normal(10.0, 5.0)
    wide = base.mean(10.0, 10.0)
    tight = base.mean(10.0, 5.0)
    return {
        "exponential x 1.1": (base.mean(20.0, 20.0), mean, 0.5, 0.1, _scaled(_exponential)),
        "exponential x 1.3": (base.mean(20.0, 20.0), mean, 0.5, 0.3, _scaled(_exponential)),
        "Normal x 1.1": (tight, mean, 0.5, 0.1, _scaled(normal)),
        "Normal x 1.3": (wide, mean, 0.5, 0.3, _scaled(_normal(10.0, 10.0))),
        "5% buyers x 1.2": (buyers, mean, 0.5, 0.2, _scaled(_buyers)),
        "Normal x 1.1, 20% treated": (tight, mean, 0.2, 0.1, _scaled(normal)),
        "exponential x 1.1, 80% treated": (
            base.mean(20.0, 20.0),
            mean,
            0.8,
            0.1,
            _scaled(_exponential),
        ),
        "guardrail 5%, Normal x 1.02": (tight, guard, 0.5, 0.02, _scaled(normal)),
        "covariate, rho .6, x 1.1": (
            base.mean(10.0, 5.0, rho=0.6),
            incr.mean("y", covariate="x"),
            0.5,
            0.1,
            _scaled(_with_covariate),
        ),
        "ratio x 1.05": (ratio, incr.ratio("y", "w", name="r"), 0.5, 0.05, _scaled(_pair)),
        "Normal + 10%": (tight, mean, 0.5, 0.1, normal),
        "Normal + 30%": (wide, mean, 0.5, 0.3, _normal(10.0, 10.0)),
        "exponential x 0.9": (base.mean(20.0, 20.0), mean, 0.5, -0.1, _scaled(_exponential)),
    }


ADDED = ("Normal + 10%", "Normal + 30%", "exponential x 0.9")


def _spec(metric, treated: float, looks: int) -> incr.Spec:
    return incr.Spec(
        arm="v",
        control="control",
        unit="u",
        exposed="e",
        design=incr.Randomized(
            allocation={"control": 1 - treated, "treatment": treated}, scheme="independent"
        ),
        metrics=[metric],
        sequential=incr.Sequential(method="asymptotic", looks=looks),
    )


def _told(data: pl.DataFrame, spec: incr.Spec, words: tuple[str, ...] = TOLD) -> bool:
    return incr.analyze(data, spec).rows[0].finding in words


@study(
    runs=6_000,
    figures={
        "lowest": Figure(
            GUIDE,
            "power of a plan with looks, a lift that multiplies (lowest of 10)",
            "79 to 81%",
            tried="Lift multiplies each value, weakest of 10 plans: how often is it found?",
            right="80%",
            verdict="about right",
        ),
        "highest": Figure(
            GUIDE,
            "power of a plan with looks, a lift that multiplies (highest of 10)",
            "79 to 81%",
            tried="Lift multiplies each value, strongest of 10 plans: how often is it found?",
            right="80%",
            verdict="about right",
        ),
        "Normal + 10%": Figure(
            GUIDE,
            "the same, an increase of 10% added to everyone",
            "85% at +10%",
            value=0.85,
            rounding=0.005,
            tried="Same amount added to everyone, +10%: how often is it found?",
            right="80%",
            verdict="plan too large",
        ),
        "Normal + 30%": Figure(
            GUIDE,
            "the same, an increase of 30% added to everyone",
            "92% at +30%",
            value=0.92,
            rounding=0.005,
            tried="Same amount added to everyone, +30%: how often is it found?",
            right="80%",
            verdict="plan too large",
        ),
        "exponential x 0.9": Figure(
            GUIDE,
            "the same, a decrease of 10% that multiplies",
            "85% at -10%",
            value=0.85,
            rounding=0.005,
            tried="Each value cut by 10%: how often is it found?",
            right="80%",
            verdict="plan too large",
        ),
    },
)
def looks_power(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """Plans of 14 looks for 80% power, each read at every look."""
    found = {}
    for name, (baseline, metric, treated, lift, draw) in _plans().items():
        spec = _spec(metric, treated, 14)
        plan = incr.sample_size(baseline, spec, metric=metric.name, lift=lift, power=0.8)
        found[name] = share(
            _plan_hits(spec.replace(sequential=plan.sequential), plan, lift, draw, runs, rng), runs
        )
    others = {name: found.pop(name) for name in ADDED}
    return {"lowest": min(found.values()), "highest": max(found.values())} | others


def _frames(
    sizes: tuple[int, int], lift: float, draw: Draw, rng: np.random.Generator
) -> list[pl.DataFrame]:
    """Each arm's users in the order they arrive."""
    return [
        pl.DataFrame(
            {
                "v": np.full(size, arm),
                "u": np.arange(size) + offset,
                "e": (np.arange(size) + 0.5) / size,  # both arms arrive evenly
                **draw(rng, size, got),
            }
        )
        for arm, size, offset, got in zip(
            ("control", "treatment"), sizes, (0, sizes[0]), (0.0, lift), strict=True
        )
    ]


def _seen(frames: list[pl.DataFrame], look: int, looks: int) -> pl.DataFrame:
    """The users of both arms at a look, after equal shares of each arm."""
    return pl.concat([frame.head(-(-look * frame.height // looks)) for frame in frames])


def _plan_hits(
    spec: incr.Spec, plan, lift: float, draw: Draw, runs: int, rng: np.random.Generator
) -> int:
    """How many experiments of the planned size tell the arms apart at some look."""
    sizes = plan.n_control, plan.n_treatment
    looks = plan.sequential.looks
    hits = 0
    for _ in range(runs):
        frames = _frames(sizes, lift, draw, rng)
        # The last look first: a run found there needs no other.
        for look in range(looks, 0, -1):
            seen = [-(-look * size // looks) for size in sizes]
            if min(seen) < FLOOR:
                break
            if _told(_seen(frames, look, looks), spec):
                hits += 1
                break
    return hits


@study(
    runs=10_000,
    figures={
        # "one in three" read as between one in three and a half and one in 2.7.
        "short": Figure(
            "docs/limitations.md",
            "plans from 1,000 users, 5% buyers, with less than 70% power",
            "one plan in three",
            value=1 / 3,
            rounding=0.04,
            also=(("docs/differences.md", "from 1,000 users of whom 5% buy"),),
        ),
    },
)
def pilots(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """Sizes for +5% from pilots of 1,000 users, 5% of whom spend a lognormal amount."""
    rate = 0.05
    mean = rate * math.exp(0.5)
    truth = incr.Baseline.mean(mean, math.sqrt(rate * math.exp(2) - mean**2))
    short = 0
    for _ in range(runs):
        pilot = pl.DataFrame({"y": (rng.random(1000) < rate) * rng.lognormal(0, 1, 1000)})
        baseline = incr.Baseline.from_data(pilot, incr.mean("y"))
        users = incr.sample_size(baseline, lift=0.05).n_control
        short += incr.power(truth, lift=0.05, n_control=users).power < 0.7
    return {"short": share(short, runs)}


# Store effects and sizes of five kinds, as first measured: how alike a store's users are, the
# variation of store sizes, their mean size and whether the effects are skewed.
STORES = ((0.05, 0.0, 42, False), (0.2, 0.0, 42, False), (0.2, 0.6, 42, False))
STORES += ((0.2, 0.0, 42, True), (0.02, 0.0, 1000, False))


@study(
    runs=20_000,
    figures={
        # "more often ... than" read as more than half of pilots, in every kind of store.
        "too many": Figure(
            GUIDE,
            "plans from 20 stores that ask for more than needed (lowest of 5 kinds of store)",
            "more often asks for too many than for too few",
            kind="at least",
            value=0.5,
            tried="From 20 past stores: how often does the plan ask for more than needed?",
            right="50% or more",
            verdict="right",
        ),
    },
)
def few_stores(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """Sizes for +5% from pilots of 20 stores, against the size their true spread needs."""
    by_store = incr.Randomized(cluster="store")
    found = []
    for icc, cv, size, skewed in STORES:
        truth = incr.Baseline.mean(10.0, 1.0, cluster_size=size, icc=icc, cluster_size_cv=cv)
        needed = incr.sample_size(truth, lift=0.05).n_control
        over = 0
        for _ in range(runs):
            sizes = np.full(20, size)
            if cv:
                spread = math.log1p(cv**2)
                drawn = size * rng.lognormal(-spread / 2, math.sqrt(spread), 20)
                sizes = np.maximum(2, np.round(drawn)).astype(int)
            effects = rng.exponential(1.0, 20) - 1 if skewed else rng.normal(size=20)
            store = np.repeat(np.arange(20), sizes)
            noise = rng.normal(size=len(store)) * math.sqrt(1 - icc)
            pilot = pl.DataFrame(
                {"store": store, "y": 10 + effects[store] * math.sqrt(icc) + noise}
            ).with_columns(arm=pl.lit("control"))
            baseline = incr.Baseline.from_data(
                pilot, incr.mean("y"), arm="arm", control="control", design=by_store
            )
            over += incr.sample_size(baseline, lift=0.05).n_control > needed
        found.append(share(over, runs))
    return {"too many": min(found)}


@study(
    runs=2_000,
    figures={
        # "almost to the end" read as at least 95% of the users planned.
        "used": Figure(
            GUIDE,
            "without any lift, share of the planned users a monitored experiment takes",
            "almost to the end",
            kind="at least",
            value=0.95,
            tried="Plan for +10%, no real effect: how much of the planned size is used?",
            right="95% or more",
            verdict="right",
        ),
    },
)
def no_lift(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """A plan of 14 looks for +10% on values with sd = mean, run without any lift."""
    metric = incr.mean("y")
    spec = _spec(metric, 0.5, 14)
    plan = incr.sample_size(incr.Baseline.mean(20.0, 20.0), spec, metric="y", lift=0.1)
    spec = spec.replace(sequential=plan.sequential)
    used = []
    for _ in range(runs):
        frames = _frames((plan.n_control, plan.n_treatment), 0.0, _exponential, rng)
        share_used = 1.0
        for look in range(1, 15):
            data = _seen(frames, look, 14)
            if _told(data, spec):
                share_used = data.height / plan.n_total
                break
        used.append(share_used)
    return {"used": average(used)}


ENDS = {"lowest": ("conversion 10%", 0.9, 0.5), "highest": ("lognormal 1", 0.2, -0.5)}


@study(
    runs=2_000,
    figures={
        "lowest": Figure(
            SIZING,
            "power of the plan first found lowest of 77",
            "0.790",
            near="Simulated power",
            tried="10% buy, 90% treated, 50% more buyers: how often is it found?",
            right="80%",
            verdict="about right",
        ),
        "highest": Figure(
            SIZING,
            "power of the plan first found highest of 77",
            "0.992",
            near="Simulated power",
            tried="Skewed values cut by 50%, 20% treated: how often is it found?",
            right="80%",
            verdict="plan too large",
        ),
    },
)
def end_plans(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """The two plans of the 77 that first gave the lowest and the highest power."""
    plans = {case[:3]: case for case in _skewed_plans()}
    return {key: _power_of_plan(*plans[case], runs, rng) for key, case in ENDS.items()}


# A screen: at the first measurement's 2,000 experiments a plan the 77 take hours. At 200 the least
# of 77 lies near 0.73 even when every plan has 0.80, and passes from about 0.63: it sees a plan
# that lost much of its power, not 0.790 against 0.80. `end_plans` holds the ends.
@study(
    runs=200,
    figures={
        "least": Figure(
            "docs/differences.md",
            "least power over 77 plans with unequal arms and skewed values, 200 experiments each",
            "79%",
            kind="at least",
            near="77 simulated plans",
        ),
    },
)
def seventy_seven_plans(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """Plans of 50 looks for 80% power, unequal arms and skewed values among them."""
    powers = [_power_of_plan(*case, runs, rng) for case in _skewed_plans()]
    if len(powers) != 77:
        raise ValueError(f"{len(powers)} plans, not the 77 the pages count")
    return {"least": min(powers)}


def _skewed_baseline(name: str) -> incr.Baseline:
    if name == "normal":
        return incr.Baseline.mean(10.0, 5.0, skewness=0.0)
    if name == "exponential":
        return incr.Baseline.mean(10.0, 10.0, skewness=2.0)
    if name.startswith("lognormal"):
        mean, var, skew = map(float, lognorm.stats(float(name.split()[1]), moments="mvs"))
        return incr.Baseline.mean(mean, math.sqrt(var), skewness=skew)
    if name == "revenue":
        m1, m2, m3 = (0.1 * math.exp(3 * k + k * k / 2) for k in (1, 2, 3))
        v = m2 - m1**2
        skew = (m3 - 3 * m1 * m2 + 2 * m1**3) / v**1.5
        return incr.Baseline.mean(m1, math.sqrt(v), skewness=skew)
    return incr.Baseline.conversion(0.1)


VALUES: dict[str, Callable[[np.random.Generator, int], np.ndarray]] = {
    "normal": lambda rng, n: rng.normal(10.0, 5.0, n),
    "exponential": lambda rng, n: rng.exponential(10.0, n),
    "lognormal 1": lambda rng, n: rng.lognormal(0.0, 1.0, n),
    "lognormal 1.5": lambda rng, n: rng.lognormal(0.0, 1.5, n),
    "revenue": lambda rng, n: (rng.random(n) < 0.1) * rng.lognormal(3.0, 1.0, n),
    "conversion 10%": lambda rng, n: (rng.random(n) < 0.1) * 1.0,
}
LIFTS = {
    "normal": (-0.2, 0.2),
    "exponential": (-0.5, -0.2, 0.2, 0.5),
    "lognormal 1": (-0.5, -0.2, 0.5),
    "lognormal 1.5": (-0.5, 0.5),
    "revenue": (-0.5, 0.5),
    "conversion 10%": (-0.5, -0.2, 0.5),
}


def _skewed_plans() -> Iterator[tuple[str, float, float, incr.Spec, int]]:
    """Each plan's values, share, lift, spec and units; those above 60,000 were not simulated."""
    for name, lifts in LIFTS.items():
        for treated in (0.05, 0.1, 0.2, 0.5, 0.9):
            for lift in lifts:
                if treated == 0.9 and lift == 0.2:
                    continue
                kind = incr.conversion if name.startswith("conv") else incr.mean
                spec = _spec(kind("y", role="primary", better="higher"), treated, 50)
                plan = incr.sample_size(_skewed_baseline(name), spec, lift=lift, power=0.8)
                units = math.ceil(plan.n_total / 50) * 50
                if units <= 60_000:
                    yield name, treated, lift, spec.replace(sequential=plan.sequential), units


def _changed(name: str, lift: float, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """What the treatment makes of treated users' values."""
    if name.startswith("conv") and lift > 0:
        return np.maximum(y, rng.random(len(y)) < 0.1 * lift / 0.9)
    if name.startswith("conv") or (name == "revenue" and lift < 0):
        return y * (rng.random(len(y)) < 1 + lift)  # fewer buyers, not smaller orders
    return y * (1 + lift)


def _power_of_plan(
    name: str,
    treated: float,
    lift: float,
    spec: incr.Spec,
    units: int,
    runs: int,
    rng: np.random.Generator,
) -> Measured:
    """The share of experiments whose planned change some look finds, in its own direction."""
    words = ("better",) if lift > 0 else ("worse",)
    step = units // 50
    hits = 0
    for _ in range(runs):
        arm = rng.random(units) < treated
        y = VALUES[name](rng, units)
        y[arm] = _changed(name, lift, y[arm], rng)
        data = pl.DataFrame(
            {
                "v": np.where(arm, "treatment", "control"),
                "u": np.arange(units),
                "e": np.arange(units) // step,  # a day per look: many days slow a look
                "y": y,
            }
        )
        came = np.cumsum(arm)
        for seen in range(units, 0, -step):
            if min(came[seen - 1], seen - came[seen - 1]) < FLOOR:
                break
            if _told(data.head(seen), spec, words):
                hits += 1
                break
    return share(hits, runs)


# A steady metric, whose lift multiplies every value, as a plan assumes.
STEADY = _scaled(_normal(20.0, 2.0))


def _found_higher(n: int, runs: int, rng: np.random.Generator) -> int:
    """How many experiments of `n` users an arm find a lift of 30% on a steady mean at the end."""
    hits = 0
    for _ in range(runs):
        data = pl.concat(_frames((n, n), 0.3, STEADY, rng))
        finding = incr.analyze(data, arm="v", control="control", metrics=[incr.mean("y")])
        hits += finding.rows[0].finding == "higher"
    return hits


@study(
    runs=10_000,
    figures={
        "3 an arm": Figure(
            GUIDE,
            "a lift of 30% on a steady mean found by 3 users an arm",
            "57%",
        ),
        "4 an arm": Figure(
            GUIDE,
            "the same by the 4 users an arm planned",
            "83%",
            tried="4 users an arm, +30% on a steady mean: how often is it found?",
            right="80%",
            verdict="about right",
        ),
    },
)
def few_users(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """A lift of 30% on values with mean 20 and sd 2, by 3 users an arm and by the plan's size."""
    planned = incr.sample_size(incr.Baseline.mean(20.0, 2.0), lift=0.3).n_control
    return {f"{n} an arm": share(_found_higher(n, runs, rng), runs) for n in (3, planned)}


SECTIONS = (
    Section(
        "Planning: with looks, does a plan find the effect as often as promised?",
        "A look is a reading of the results before the end. We planned experiments with 14 "
        "looks for an 80% chance to find the effect, then made up at least {runs} of each "
        "and read them at every look. Values were bell-shaped, long-tailed, mostly zero or "
        "ratios.",
        (looks_power, no_lift),
        "A plan that is too large costs users, not missed effects.",
    ),
    Section(
        "Planning: is a size read from little past data enough?",
        "We made up at least {runs} sets of past data, planned from each to find a lift of "
        "+5% 80% of the time, and compared with the true numbers. The stores were of 5 "
        "kinds; the row shows the kind that did worst.",
        (pilots, few_stores),
        "From 1,000 past users of whom 5% buy, {short} of the plans had less than a 70% "
        "chance to find the lift, though 80% was asked. A plan from little past data carries "
        "the note small_pilot with the range of sizes, so plan from more users or stores "
        "where you can.",
    ),
    Section(
        "Planning: with looks, do plans hold for unequal arms and skewed values?",
        "We planned 77 experiments with 50 looks for an 80% chance to find the change: 5% to "
        "90% of users treated, changes of -50% to +50%, up to 60,000 users. The rows are the "
        "plans that first came out weakest and strongest, each made up at least {runs} times.",
        (end_plans, seventy_seven_plans),
        "We also made up {runs} experiments for each of the 77 plans: the weakest found its "
        "change in {least} of them. At 200 experiments each, luck alone would put the lowest of "
        "77 near 73%, even if every plan had exactly 80%.",
    ),
    Section(
        "Planning: how few users can a lift of a mean be planned from?",
        "We made up at least {runs} experiments of a steady mean of 20 with sd 2, for a lift of "
        "30%, with 3 users an arm and with the plan's users an arm, and read each at its end.",
        (few_users,),
    ),
)
