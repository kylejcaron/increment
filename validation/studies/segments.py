"""The simulated figures of docs/guides/segments.md and the pages that repeat them."""

from collections.abc import Callable, Sequence

import numpy as np
import polars as pl

import increment as incr
from validation._report import Figure, Measured, Section, average, share, study

GUIDE = "docs/guides/segments.md"
SMALL = "docs/guides/small-samples.md"
LIMITS = "docs/limitations.md"
LATER = "docs/development/later.md"
VALUES = ("normal", "skewed", "zeros")
WORDS = {"normal": "close to normal", "skewed": "skewed", "zeros": "mostly zero"}
ARMS = np.array(["control", "treatment"])
ROW_WORDS = {"normal": "bell-shaped values", "skewed": "skewed values", "zeros": "90% zeros"}


def _draw(rng: np.random.Generator, values: str, size: int) -> np.ndarray:
    if values == "normal":
        return rng.normal(20, 8, size)
    if values == "skewed":
        return rng.lognormal(0, 1.5, size)
    return np.where(rng.random(size) < 0.1, rng.lognormal(3, 1, size), 0.0)


def _layout(segments: int, control: int, treatment: int) -> dict[str, np.ndarray]:
    """The arm and segment of each user, every segment with the same two arm sizes."""
    arm = np.tile(np.repeat(ARMS, [control, treatment]), segments)
    names = [f"s{i}" for i in range(segments)]
    return {"arm": arm, "segment": np.repeat(names, control + treatment)}


def _analyze(columns: dict[str, np.ndarray], metrics: Sequence[incr.Metric]) -> incr.Result:
    return incr.analyze(
        pl.DataFrame(columns), arm="arm", control="control", by="segment", metrics=metrics
    )


def _reported(result: incr.Result) -> bool:
    """Whether any segment of any metric is called different from no effect."""
    return any(row.finding not in ("inconclusive", "unavailable") for row in result.rows)


def _some_reported(
    rng: np.random.Generator,
    runs: int,
    values: str,
    control: int,
    treatment: int,
    cap: float | None = None,
) -> tuple[int, int]:
    """Experiments of ten segments without effect that report one: as they are, and capped."""
    columns = _layout(10, control, treatment)
    plain = capped = 0
    for _ in range(runs):
        columns["y"] = _draw(rng, values, len(columns["arm"]))
        plain += _reported(_analyze(columns, [incr.mean("y")]))
        if cap is not None:
            capped += _reported(_analyze(columns, [incr.mean("y", cap=cap)]))
    return plain, capped


def _cell(
    control: int,
    treatment: int,
    values: str,
    shown: str,
    verdict: str,
    also: tuple[str | tuple[str, str], ...] = (),
) -> Figure:
    users = f"{control:,} and {treatment:,}"
    return Figure(
        GUIDE,
        f"some segment reported, {WORDS[values]} values, {control} and {treatment} users",
        shown,
        near=f"| {users} |",
        also=also,
        tried=f"{control:,} and {treatment:,} users, {ROW_WORDS[values]}: is one reported?",
        right="10% or less",
        verdict=verdict,
    )


def _cells(
    rng: np.random.Generator, runs: int, sizes: Sequence[tuple[int, int]]
) -> dict[str, Measured]:
    return {
        f"{values} {control}/{treatment}": share(
            _some_reported(rng, runs, values, control, treatment)[0], runs
        )
        for control, treatment in sizes
        for values in VALUES
    }


@study(
    runs=3_100,
    figures={
        "normal 100/100": _cell(100, 100, "normal", "9%", "right"),
        "skewed 100/100": _cell(100, 100, "skewed", "19%", "too high"),
        "zeros 100/100": _cell(100, 100, "zeros", "4%", "right"),
        "normal 180/20": _cell(180, 20, "normal", "10%", "right"),
        "skewed 180/20": _cell(
            180,
            20,
            "skewed",
            "50%",
            "far too high",
            also=((LIMITS, "with 180 against 20, in 50%"),),
        ),
        "zeros 180/20": _cell(180, 20, "zeros", "79%", "far too high"),
        "normal 900/100": _cell(900, 100, "normal", "10%", "right"),
        "skewed 900/100": _cell(
            900, 100, "skewed", "34%", "too high", also=((LIMITS, "900 against 100 users"),)
        ),
        "zeros 900/100": _cell(900, 100, "zeros", "41%", "too high"),
        "capped": Figure(
            GUIDE,
            "some segment reported, skewed values, 900 and 100 users, cap from earlier data",
            "21%",
            near="brings the 34%",
            tried="900 and 100 users, skewed values, cap set from earlier data: is one reported?",
            right="10% or less",
            verdict="too high",
        ),
        "small samples low": Figure(
            SMALL,
            "some segment reported, skewed values, 900 and 100 users",
            "34 to 41%",
            near="ten segments of 900",
        ),
        "small samples high": Figure(
            SMALL,
            "some segment reported, mostly zeros, 900 and 100 users",
            "34 to 41%",
            near="ten segments of 900",
        ),
    },
)
def skewed_segments(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    result = _cells(rng, runs, [(100, 100), (180, 20)])
    for values in VALUES:
        # The cap is the 99th percentile of users seen before, drawn like the experiment's.
        cap = float(np.quantile(_draw(rng, values, 200_000), 0.99)) if values == "skewed" else None
        plain, capped = _some_reported(rng, runs, values, 900, 100, cap)
        result[f"{values} 900/100"] = share(plain, runs)
        if cap is not None:
            result["capped"] = share(capped, runs)
    result["small samples low"] = result["skewed 900/100"]
    result["small samples high"] = result["zeros 900/100"]
    return result


@study(
    runs=800,
    figures={
        "normal 2000/2000": _cell(2_000, 2_000, "normal", "10%", "right"),
        "skewed 2000/2000": _cell(2_000, 2_000, "skewed", "11%", "a little high"),
        "zeros 2000/2000": _cell(2_000, 2_000, "zeros", "14%", "too high"),
    },
)
def large_equal_segments(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return _cells(rng, runs, [(2_000, 2_000)])


@study(
    runs=700,
    figures={
        "normal 4500/500": _cell(4_500, 500, "normal", "10%", "right"),
        "skewed 4500/500": _cell(4_500, 500, "skewed", "22%", "too high"),
        "zeros 4500/500": _cell(4_500, 500, "zeros", "16%", "too high"),
    },
)
def large_unequal_segments(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return _cells(rng, runs, [(4_500, 500)])


@study(
    runs=300,
    figures={
        "reported": Figure(
            GUIDE,
            "split by buyer or not, some segment reported though nothing changed",
            "95%",
            near="In 300 experiments",
            tried='Split by "buyer or not", revenue unchanged: is a segment reported?',
            right="10% or less",
            verdict="far too high",
        )
    },
)
def split_by_outcome(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    users = 4_000
    treated = np.arange(users) % 2
    arm = ARMS[treated]
    reported = 0
    for _ in range(runs):
        taste = rng.normal(size=users)
        buyer = taste + 0.4 * treated + rng.normal(size=users) > 1
        revenue = 10 + 3 * taste + rng.normal(size=users)
        columns = {"arm": arm, "segment": buyer, "revenue": revenue}
        reported += _reported(_analyze(columns, [incr.mean("revenue")]))
    return {"reported": share(reported, runs)}


@study(
    runs=1_000,
    figures={
        "two alike": Figure(
            GUIDE,
            "some segment reported, two metrics without a role",
            "9%",
            near="With one of each",
            tried="50 and 50 users, two metrics without a role=: is one reported?",
            right="10% or less",
            verdict="right",
        ),
        "one of each": Figure(
            GUIDE,
            "some segment reported, one metric with a role and one without",
            "16%",
            near="With one of each",
        ),
    },
)
def role_families(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    columns = _layout(10, 50, 50)
    calls = {
        "one of each": [incr.mean("y", role="primary", better="higher"), incr.mean("z")],
        "two alike": [incr.mean("y"), incr.mean("z")],
    }
    reported = dict.fromkeys(calls, 0)
    for name, metrics in calls.items():
        for _ in range(runs):
            for metric in ("y", "z"):
                columns[metric] = _draw(rng, "normal", len(columns["arm"]))
            reported[name] += _reported(_analyze(columns, metrics))
    return {name: share(hits, runs) for name, hits in reported.items()}


def _claimed(
    runs: int, control: int, treatment: int, scale: str, draw: Callable[[int], np.ndarray]
) -> dict[str, Measured]:
    """How often the test says that the effect differs between ten segments where none does."""
    columns = _layout(10, control, treatment)
    differs = 0
    for _ in range(runs):
        columns["y"] = draw(len(columns["arm"]))
        test = incr.heterogeneity.test(_analyze(columns, [incr.mean("y")]))
        rows = test.to_frame(backend="polars").filter(scale=scale)
        differs += rows["finding"].item() == "differs"
    return {"differs": share(differs, runs)}


@study(
    runs=10_000,
    figures={
        "differs": Figure(
            GUIDE,
            "test claims a difference, lognormal sigma 1 values, ten segments of 180 and 20 users",
            "19%",
            near="claimed a difference",
            tried="180 and 20 users, skewed values: is a difference claimed?",
            right="5% or less",
            verdict="too high",
        )
    },
)
def skewed_difference(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    # Sigma 1, as first measured: milder than the 1.5 of the table's skewed values.
    return _claimed(runs, 180, 20, "lift", lambda users: rng.lognormal(0, 1, users))


@study(
    runs=10_000,
    figures={
        "differs": Figure(
            LIMITS,
            "test claims a difference, ten segments of 5 users an arm",
            "16.5%",
            near="ten segments of 5 users",
            also=((LATER, "ten segments of 5 units"),),
            tried="5 users per arm, bell-shaped values: is a difference claimed?",
            right="5% or less",
            verdict="too high",
        )
    },
)
def small_segment_difference(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    return _claimed(runs, 5, 5, "diff", rng.standard_normal)


@study(
    runs=4_000,
    figures={
        "held": Figure(
            GUIDE,
            "shrunk 95% interval holds the truth, twelve segments, where there is one",
            "93%",
            near="A shrunk interval",
            tried="Twelve segments: how often does the shrunk 95% interval hold the true effect?",
            right="95%",
            verdict="a little low",
        )
    },
)
def shrunk_intervals(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    segments = 12
    names = [f"s{i:02d}" for i in range(segments)]
    error = np.linspace(0.3, 0.9, segments) * np.sqrt(2 / 1_000)  # of log(1 + lift)
    coverage = []
    for _ in range(runs):
        truth = rng.normal(0.05, 0.03, segments)
        estimate = truth + error * rng.standard_normal(segments)
        table = pl.DataFrame({"segment": names, "lift": np.expm1(estimate), "log_lift_se": error})
        found = incr.heterogeneity.test(table).to_frame("segments", backend="polars")
        held = [
            low <= np.expm1(truth[int(name[1:])]) <= high
            for name, low, high in found.select("segment", "shrunk_lower", "shrunk_upper").rows()
            if low is not None and high is not None
        ]
        coverage.append(np.mean(held))
    # The segments of one experiment share a pooled mean, so the experiment is the unit.
    return {"held": average(coverage)}


@study(
    runs=3_000,
    figures={
        "gains low": Figure(
            GUIDE, "verdict gains with no effect, fewest", "4 to 9 of 100", near="Act on `gains`"
        ),
        "gains high": Figure(
            GUIDE, "verdict gains with no effect, most", "4 to 9 of 100", near="Act on `gains`"
        ),
        # "About half" is read as 0.5, over the four numbers of segments together.
        "expected gain": Figure(
            GUIDE,
            "verdict expected_gain with no effect",
            "about half",
            value=0.5,
            rounding=0.05,
            near="Act on `gains`",
        ),
    },
)
def rollout_without_effect(runs: int, rng: np.random.Generator) -> dict[str, Measured]:
    gains = []
    expected = np.zeros(runs)
    counts = (2, 5, 10, 30)
    for segments in counts:
        names = [f"s{i:02d}" for i in range(segments)]
        gained = 0
        for run in range(runs):
            table = pl.DataFrame(
                {
                    "segment": names,
                    "lift": np.expm1(0.03 * rng.standard_normal(segments)),
                    "log_lift_se": np.full(segments, 0.03),
                    "better": "higher",
                }
            )
            answer = incr.heterogeneity.rollout(table)
            verdict = answer.to_frame(backend="polars")["verdict"].item()
            gained += verdict == "gains"
            expected[run] += (verdict == "expected_gain") / len(counts)
        gains.append(share(gained, runs))
    return {
        "gains low": min(gains),
        "gains high": max(gains),
        "expected gain": average(expected.tolist()),
    }


SECTIONS = (
    Section(
        "Segments: with no effect anywhere, how often is some segment reported?",
        "We made up at least {runs} experiments per row, with ten segments and no effect at all. "
        "A row gives the users of each segment in control and in treatment.",
        (skewed_segments, large_equal_segments, large_unequal_segments, role_families),
        "What helps: equal arms, more users, and a cap set from earlier data. Metrics with a "
        "role= and those without are each held to 10% on their own: with one of each, some "
        "segment was reported in {one of each} of experiments.",
    ),
    Section(
        "Segments: what if users are split by something the treatment changed?",
        "We made up {runs} experiments of 4,000 users, where treatment raised how many buy but "
        "left revenue alone, and split each by who bought.",
        (split_by_outcome,),
        "Split only by what was known before the experiment.",
    ),
    Section(
        "Segments: is a difference between segments claimed where there is none?",
        "We made up {runs} experiments per row, with ten segments and no effect, and asked "
        "incr.heterogeneity.test whether the effect differs between them.",
        (skewed_difference, small_segment_difference),
    ),
    Section(
        "Segments: how often does a shrunk interval hold the true effect?",
        "incr.heterogeneity.test pulls the results of noisy segments toward the others, "
        "which is called shrinking. We made up {runs} sets of results for twelve segments "
        "whose true effects differ, some measured more precisely than others.",
        (shrunk_intervals,),
    ),
    Section(
        "Segments: what does rollout() say when nothing has an effect?",
        'rollout() says where a change pays: "gains" when it is at least 95% sure of a '
        'segment, "expected_gain" when it only expects one. We made up {runs} sets of '
        "segment results without any effect, for each of 2, 5, 10 and 30 segments.",
        (rollout_without_effect,),
        'Depending on the number of segments it said "gains" in {gains low} to {gains high} '
        'experiments. Over all of them it said "expected_gain" in {expected gain}. Act on '
        '"gains", not on "expected_gain".',
    ),
)
