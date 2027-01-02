"""The simulated figures of docs/guides/track-record.md."""

import math
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, Measured, Section, share, study

PAGE = "docs/guides/track-record.md"
LIMITS = "docs/limitations.md"
LATER = "docs/development/later.md"
METHOD = "docs/development/methods/program.md"
N = 10_000  # units per experiment
UNITS = 20_000.0  # units each launched experiment gets
MEAN = 10.0  # control's average revenue
SD = 30.0  # control's spread; precise experiments use 3
LOOKS = 5  # planned looks; each reads one more fifth of the units
MONITORED = 0.3  # chance that an experiment in a setting with looks is looked at up to five times
METRIC = "revenue"
Range = tuple[float, float, float] | None  # lower and upper end of a range, and its truth


def _lifts(rng: np.random.Generator, *, wide: bool, count: int) -> list[float]:
    """True lifts: Normal(0.005, 0.06), or for wide effects 95% Normal(0.005, 0.015) and 5%
    Normal(0.005, 0.48), each redrawn below -0.9 so that treated revenue stays above a tenth of
    control's."""
    if not wide:
        return rng.normal(0.005, 0.06, count).tolist()
    lifts: list[float] = []
    while len(lifts) < count:
        lift = rng.normal(0.005, 0.015 if rng.random() < 0.95 else 0.48)
        if lift > -0.9:
            lifts.append(lift)
    return lifts


def _experiment(rng: np.random.Generator, lift: float, treated: float, sd: float) -> pl.DataFrame:
    """One experiment's units: control's revenue is lognormal with mean MEAN and spread sd, and the
    treated units' revenue is multiplied by 1 + lift."""
    sigma2 = math.log(1 + (sd / MEAN) ** 2)
    control = np.exp(math.log(MEAN) - sigma2 / 2 + math.sqrt(sigma2) * rng.standard_normal(N))
    arm = np.where(rng.permutation(N) < round(N * treated), "treatment", "control")
    return pl.DataFrame(
        {
            "user_id": np.arange(N),
            "variant": arm,
            "revenue": np.where(arm == "treatment", control * (1 + lift), control),
            "day": np.arange(N) * 10 // N,
        }
    )


def _allocation(treated: float) -> incr.Randomized:
    return incr.Randomized(allocation={"control": 1 - treated, "treatment": treated})


def _analyse(df: pl.DataFrame, measure: incr.Metric, treated: float) -> incr.Result:
    return incr.analyze(
        df,
        arm="variant",
        control="control",
        unit="user_id",
        metrics=[measure],
        design=_allocation(treated),
    )


def _analyse_looks(
    df: pl.DataFrame, measure: incr.Metric, treated: float, folder: Path
) -> incr.Result:
    """Looked at as docs/guides/looks.md says: each look is saved and loaded by the next, and the
    experiment stops at the first look with a finding, or at the last."""
    plan = incr.Spec(
        arm="variant",
        control="control",
        unit="user_id",
        exposed="day",
        design=_allocation(treated),
        metrics=[measure],
        sequential=incr.Sequential(method="asymptotic", expected_units=N, looks=LOOKS),
    )
    folder.mkdir()
    result = incr.analyze(df.filter(pl.col("day") <= 1), plan)
    result.save(folder / "look1.look")
    for look in range(2, LOOKS + 1):
        if result.row(metric=METRIC).finding in ("better", "worse"):
            break
        through = df.filter(pl.col("day") <= 2 * look - 1)
        previous = incr.load(folder / f"look{look - 1}.look")
        result = incr.analyze(through, previous=previous)
        result.save(folder / f"look{look}.look")
    return result


def _range(lower: float | None, upper: float | None, truth: float) -> Range:
    return None if lower is None or upper is None else (lower, upper, truth)


def _ranges(
    found: incr.program.TrackRecord, lifts: list[float], next_lift: float
) -> dict[str, Range]:
    """Each figure's range with its truth: the average of the true effects, the next experiment's
    true effect, and the units times the true difference of each counted launch."""
    true = {f"e{index}": lift for index, lift in enumerate(lifts)}
    rows = {row.experiment: row for row in found.experiments}
    lines = {line.scale: line for line in found.lines}
    lift_on = [name for name in true if rows[name].lift is not None]
    diff_on = [name for name in true if rows[name].diff is not None]
    counted = [
        (row.units, true[row.experiment])
        for row in found.experiments
        if row.diff is not None and row.launched and row.units is not None
    ]
    average_lift = math.expm1(np.mean([math.log1p(true[name]) for name in lift_on]))
    total = sum(units * MEAN * lift for units, lift in counted)
    diff, lift = lines["diff"], lines["lift"]
    return {
        "average diff": _range(
            diff.average_lower, diff.average_upper, MEAN * np.mean([true[name] for name in diff_on])
        ),
        "next diff": _range(diff.next_lower, diff.next_upper, MEAN * next_lift),
        "average lift": _range(lift.average_lower, lift.average_upper, average_lift),
        "total": _range(found.shipped.lower, found.shipped.upper, total),
    }


def _programme(
    rng: np.random.Generator,
    *,
    experiments: int,
    wide: bool = False,
    treated: float = 0.5,
    sd: float = SD,
    looks: bool = False,
) -> dict[str, Range]:
    """One programme: each experiment is analysed and saved, then the record is read."""
    draws = _lifts(rng, wide=wide, count=experiments + 1)
    lifts, next_lift = draws[:experiments], draws[experiments]
    measure = incr.mean(METRIC, better="higher")
    launched: list[bool] = []
    with tempfile.TemporaryDirectory() as tmp:
        store = incr.Store(Path(tmp) / "store")
        for index, lift in enumerate(lifts):
            df = _experiment(rng, lift, treated, sd)
            if looks and rng.random() < MONITORED:
                saved = _analyse_looks(df, measure, treated, Path(tmp) / f"e{index}")
            else:
                saved = _analyse(df, measure, treated)
            store.save(saved, f"e{index}")
            launched.append(saved.row(metric=METRIC).finding == "better")
        table = pl.DataFrame(
            {
                "experiment": [f"e{index}" for index in range(experiments)],
                "launched": launched,
                "units": pl.Series([UNITS if one else None for one in launched], dtype=pl.Float64),
            }
        )
        found = incr.program.record(store, table, METRIC)
    return _ranges(found, lifts, next_lift)


def _held(results: Sequence[Mapping[str, Range]], key: str) -> Measured:
    """The share of the ranges under `key` that hold their truth, withheld ones left out."""
    shown = [value for one in results if (value := one[key]) is not None]
    held = sum(low <= truth <= high for low, high, truth in shown)
    return share(held, len(shown))


def _missed(
    results: Sequence[Mapping[str, Range]], key: str, side: Literal["above", "below"]
) -> Measured:
    """The share of the ranges under `key` whose truth lay above them, or below, withheld ones
    left out: the misses on each side, which with `_held` make up every range."""
    shown = [value for one in results if (value := one[key]) is not None]
    if side == "above":
        missed = sum(truth > high for _, high, truth in shown)
    else:
        missed = sum(truth < low for low, _, truth in shown)
    return share(missed, len(shown))


def _shares(
    runs: int, rng: np.random.Generator, keys: Sequence[str], **setting
) -> dict[str, Measured]:
    results = [_programme(rng, **setting) for _ in range(runs)]
    return {key: _held(results, key) for key in keys}


@study(
    runs=200,
    figures={
        "average diff": Figure(
            PAGE,
            "average difference, ordinary experiments",
            "95.0%",
            near="Ordinary experiments",
            tried="Ten ordinary experiments: how often does the range of the average difference hold its truth?",
            right="95%",
            verdict="right",
        ),
        "next diff": Figure(
            PAGE,
            "next difference, ordinary experiments",
            "99.5%",
            near="Ordinary experiments",
            tried="Ten ordinary experiments: how often does the range of the next difference hold its truth?",
            right="95%",
            verdict="too high",
        ),
        "total": Figure(
            PAGE,
            "total, ordinary experiments",
            "98.4%",
            near="Ordinary experiments",
            tried="Ten ordinary experiments: how often does the range of the total hold its truth?",
            right="95%",
            verdict="a little high",
        ),
    },
)
def ordinary(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return _shares(runs, rng, ("average diff", "next diff", "total"), experiments=10)


@study(
    runs=200,
    figures={
        "next diff": Figure(
            PAGE,
            "next difference, precise experiments",
            "99.5%",
            near="Precise experiments",
            also=((METHOD, "held the next difference 99.5%"),),
            tried="Ten precise experiments: how often does the range of the next difference hold its truth?",
            right="95%",
            verdict="too high",
        ),
        "total": Figure(
            PAGE,
            "total, precise experiments",
            "96.0%",
            near="Precise experiments",
            tried="Ten precise experiments: how often does the range of the total hold its truth?",
            right="95%",
            verdict="right",
        ),
    },
)
def precise(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return _shares(runs, rng, ("next diff", "total"), experiments=10, sd=3.0)


@study(
    runs=200,
    figures={
        "total": Figure(
            PAGE,
            "total, a few very large effects",
            "86.5%",
            near="A few very large effects",
            also=((LIMITS, "held 86.5%"), (LATER, "held 86.5%")),
            tried=(
                "100 experiments, a few with very large effects, arms of 9,000 to 1,000: "
                "how often does the range of the total hold its truth?"
            ),
            right="95%",
            verdict="too low",
        ),
        "total above": Figure(
            PAGE,
            "total's truth above its range, a few very large effects",
            "13.5%",
            near="A few very large effects",
            also=((LIMITS, "above the range in"), (LATER, "above the range in")),
        ),
        "total below": Figure(
            PAGE,
            "total's truth below its range, a few very large effects",
            "0%",
            near="A few very large effects",
            also=((LIMITS, "below it in"), (LATER, "below it in")),
        ),
    },
)
def large_winners(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    results = [_programme(rng, experiments=100, wide=True, treated=0.1) for _ in range(runs)]
    return {
        "total": _held(results, "total"),
        "total above": _missed(results, "total", "above"),
        "total below": _missed(results, "total", "below"),
    }


@study(
    runs=200,
    figures={
        "next diff": Figure(
            PAGE,
            "next difference, uneven arms",
            "94.5%",
            near="Uneven arms",
            also=((LIMITS, "the next difference held 94.5%"),),
            tried=(
                "100 experiments, arms of 9,000 to 1,000: "
                "how often does the range of the next difference hold its truth?"
            ),
            right="95%",
            verdict="right",
        ),
        "average lift": Figure(
            PAGE,
            "average lift, uneven arms",
            "93.0%",
            near="Uneven arms",
            also=((LIMITS, "the average lift held 93.0%"),),
            tried=(
                "100 experiments, arms of 9,000 to 1,000: "
                "how often does the range of the average lift hold its truth?"
            ),
            right="95%",
            verdict="a little low",
        ),
    },
)
def uneven_arms(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return _shares(runs, rng, ("next diff", "average lift"), experiments=100, treated=0.1)


@study(
    runs=200,
    figures={
        "average diff": Figure(
            PAGE,
            "average difference, experiments with looks",
            "95.0%",
            near="Experiments with looks",
            tried=(
                "30 experiments, 30% looked at up to five times: "
                "how often does the range of the average difference hold its truth?"
            ),
            right="95%",
            verdict="right",
            also=(
                (LIMITS, "the average difference held 95.0%"),
                (METHOD, "the average difference held 95.0%"),
            ),
        ),
    },
)
def with_looks(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return _shares(runs, rng, ("average diff",), experiments=30, looks=True)


SECTIONS = (
    Section(
        "Track record: how often do its ranges hold the truth?",
        "We made up {runs} programmes of experiments where we know every true effect. "
        "Revenue is skewed, with a spread of three times its mean, or 0.3 times in the precise "
        "experiments. A total counts only the programmes in which something launched. Each "
        "experiment has 10,000 users and is analyzed, saved and read back by the record. An "
        "experiment launches when its analysis finds it better, and then counts 20,000 units.",
        (ordinary, precise, large_winners, uneven_arms, with_looks),
        "With a few very large effects at arms of 9,000 to 1,000, the truth was above the total's "
        "range in {total above} of programmes and below it in {total below}.",
    ),
)
