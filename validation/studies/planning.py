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


def _found(spec_of: dict, frames: list[pl.DataFrame]) -> bool:
    """Whether one reading at the end says that treatment is higher."""
    data = pl.concat(frames)
    return incr.analyze(data, arm="v", control="control", **spec_of).rows[0].finding == "higher"


def _hits(
    draw: Draw, n: int, lift: float, runs: int, rng: np.random.Generator, **spec_of: object
) -> Measured:
    """The share of experiments of `n` units an arm that find the lift."""
    spec_of = spec_of or {"metrics": [incr.mean("y")]}
    hits = sum(_found(spec_of, _frames((n, n), lift, draw, rng)) for _ in range(runs))
    return share(hits, runs)


# A steady metric, whose lift multiplies every value.
STEADY = _scaled(_normal(20.0, 2.0))
STEADY_LINE = "on a steady metric"
RELEASE = "docs/reference/release-history.md"


@study(
    runs=10_000,
    figures={
        "3 an arm": Figure(
            "docs/differences.md",
            "a lift of 30% on a steady metric found by 3 units an arm",
            "57%",
            near=STEADY_LINE,
            also=((RELEASE, STEADY_LINE),),
        ),
        "4 an arm": Figure(
            "docs/differences.md",
            "the same by the 4 an arm that are planned",
            "83%",
            near=STEADY_LINE,
            also=((RELEASE, STEADY_LINE),),
            tried="4 users an arm, +30% on a steady amount: how often is it found?",
            right="80%",
            verdict="about right",
        ),
    },
)
def few_units(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """A lift of 30% on values with mean 20 and sd 2, by the arms now planned and by 3 units, which
    the Normal took to be enough.
    """
    planned = incr.sample_size(incr.Baseline.mean(20.0, 2.0), lift=0.3).n_control
    return {
        key: _hits(STEADY, n, 0.3, runs, rng) for key, n in (("3 an arm", 3), ("4 an arm", planned))
    }


@study(
    runs=20_000,
    figures={
        "found": Figure(
            "docs/limitations.md",
            "power found where a lift of 293% was planned for 80%",
            "0.67",
            near="planned error on the log scale",
            tried="10 users an arm, +293% on uneven amounts: how often is it found?",
            right="80%",
            verdict="plan too small",
        ),
    },
)
def large_lift(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """10 units an arm, values with sd = mean, the lift for which they are planned."""
    lift = incr.mde(incr.Baseline.mean(1.0, 1.0), n_control=10, n_treatment=10).lift
    return {"found": _hits(_scaled(_normal(1.0, 1.0)), 10, lift, runs, rng)}


def _in_stores(rng: np.random.Generator, n: int, lift: float) -> dict[str, np.ndarray]:
    """Whole stores of 10 units, intraclass correlation 0.05, mean 10 and sd 10."""
    stores = n // 10
    effect = np.repeat(rng.normal(size=stores), 10) * math.sqrt(0.05)
    y = 10 * (1 + effect + rng.normal(size=n) * math.sqrt(0.95))
    return {"y": y * (1 + lift), "store": np.repeat(np.arange(stores), 10)}


@study(
    runs=30_000,
    figures={
        "8": Figure(
            "docs/limitations.md",
            "power found with 8 whole clusters an arm where 80% was planned",
            "0.75",
            near="whole clusters",
            tried="8 whole stores an arm: how often is the planned lift found?",
            right="80%",
            verdict="plan too small",
        ),
        "20": Figure(
            "docs/limitations.md",
            "the same with 20 clusters an arm",
            "0.78",
            near="whole clusters",
            tried="20 whole stores an arm: how often is the planned lift found?",
            right="80%",
            verdict="plan a little small",
        ),
    },
)
def few_clusters(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """Each count of clusters at the lift for which the plan gives it 80% power."""

    def drawn(treated: float) -> Draw:
        # `_frames` numbers each arm's stores from 0; the two arms' stores are others.
        def draw(rng: np.random.Generator, n: int, lift: float) -> dict[str, np.ndarray]:
            values = _in_stores(rng, n, lift)
            return values | {"store": values["store"] + n * (lift == treated)}

        return draw

    found = {}
    for stores in (8, 20):
        units = 10 * stores
        planned = incr.Baseline.mean(10.0, 10.0, cluster_size=10, icc=0.05)
        lift = incr.mde(planned, n_control=units, n_treatment=units).lift
        found[str(stores)] = _hits(
            drawn(lift),
            units,
            lift,
            runs,
            rng,
            metrics=[incr.mean("y")],
            design=incr.Randomized(cluster="store"),
        )
    return found


def _bought_within(days: int) -> float:
    """The 7-day rate of the users who enter within `days` days of a made-up log: 300,000 known
    users, who come at rates of a gamma with shape 0.3 and mean 0.05 a day, and 800 new ones a day.
    Each visit buys with a chance of 0.08; those who come often enter first.
    """

    def lasting(day: float) -> float:
        return (1 + day / 6) ** -0.3

    known, new = 300_000, 800
    came = 1 - lasting(days)
    bought = known * (came - 0.92 * (lasting(0.56) - lasting(days + 0.56)))
    bought += new * days * (1 - 0.92 * lasting(0.56))
    return bought / (known * came + new * days)


@study(
    runs=4_000,
    figures={
        "found": Figure(
            "docs/limitations.md",
            "power of a plan read over one week of entry and run over eight, 80% asked",
            "0.70",
            near="made-up log",
            tried="Planned from one week's users, run on eight weeks': how often is it found?",
            right="80%",
            verdict="plan too small",
        ),
    },
)
def another_length(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    """A plan for +6% on the rate of one week's users, run on those of eight."""
    read, ran = _bought_within(7), _bought_within(56)
    users = incr.sample_size(incr.Baseline.conversion(read), lift=0.06).n_control

    def buyers(rng: np.random.Generator, n: int, lift: float) -> dict[str, np.ndarray]:
        return {"y": (rng.random(n) < ran * (1 + lift)).astype(float)}

    return {"found": _hits(buyers, users, 0.06, runs, rng, metrics=[incr.conversion("y")])}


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
        "Planning: with very few users or stores, or a very large lift, is the promised chance kept?",
        "We planned experiments to find a lift 80% of the time, then made up at least {runs} "
        "of each and read them once at the end. The lift multiplies each value: +30% on a steady "
        "amount with 4 users an arm, +293% on amounts as uneven as their average with 10 users "
        "an arm, and the lift planned for 8 or 20 whole stores of 10 users an arm.",
        (few_units, large_lift, few_clusters),
        "A plan for a very large lift or for a few whole stores can promise too much, so take "
        "its chance as the best case and add users or stores where you can.",
    ),
    Section(
        "Planning: can a past period shorter than the experiment be used to plan it?",
        "Visitors who come often show up first, so one week's users differ from eight weeks'. "
        "We made up such a shop, planned from the share of one week's users who bought for a "
        "lift of +6%, and made up at least {runs} experiments on the users of eight weeks.",
        (another_length,),
        "Read as many past weeks as the experiment runs, or give the plan traffic= with a past "
        "table of users and days, and it takes the users of a run of its length.",
    ),
)
