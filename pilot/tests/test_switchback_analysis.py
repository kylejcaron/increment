"""Switchbacks through ``incr.analyze``: each rule against a plain computation, and what must not
matter: the order of the rows, the library or the warehouse they come from, a common offset."""

import copy
import pickle
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import ibis
import incr
import numpy as np
import polars as pl
import pytest
from incr.switchback import Coin, FixedCount, Paired, Schedule, check, draw
from scipy import stats

ONE = {"washout": 0, "observe": 1}
WIDE = {"washout": 1, "observe": 3, "carryover": 1, "burnout": 1}
KEPT = {5: (2, 3)}  # by the steps of a period, the ones that count; where not named, all do
LAWS = {
    "paired": Paired(treatment="b", probability=0.6, shared=False, **WIDE),
    "paired shared": Paired(treatment="b", probability=0.5, shared=True, **WIDE),
    "fixed": FixedCount(periods=4, treated={"b": 1}, shared=False, **WIDE),
    "fixed shared": FixedCount(periods=3, treated={"b": 2}, shared=True, **WIDE),
    "fixed, two arms": FixedCount(periods=4, treated={"b": 1, "c": 2}, shared=False, **WIDE),
    "coin": Coin(probability={"b": 0.4}, shared=False, **WIDE),
    "coin shared": Coin(probability={"b": 0.5}, shared=True, **WIDE),
    "coin, two arms": Coin(probability={"b": 0.3, "c": 0.3}, shared=False, **WIDE),
}
METRICS = [
    incr.mean("y"),
    incr.conversion("event"),
    incr.ratio("y", "w"),
    incr.mean("y", covariate="forecast", name="adjusted"),
]
CLOCKS = {"forecast_at": date(2025, 1, 1), "assigned_at": date(2025, 1, 2)}


def scheduled(law, cycles=30, units=("n", "s", "e", "w")):
    return draw(law, units=list(units), cycles=cycles, seed=3, control="a")


def panel(schedule):
    """A row per unit, cycle, period and step; steps that must not count hold wild values."""
    law, rng = schedule.law, np.random.default_rng(5)
    steps = pl.DataFrame({"step": range(law.steps)}, schema={"step": pl.Int64})
    table = schedule.to_frame("polars")
    table = table.with_columns(forecast=pl.Series(rng.normal(10, 2, len(table)).round(3)))
    table = table.join(steps, how="cross")
    n, counts = len(table), pl.col("step").is_in(KEPT.get(law.steps, tuple(range(law.steps))))
    treated = pl.col("arm").ne("a").cast(pl.Float64)
    noise = pl.Series(rng.normal(0, 1, n).round(3))
    return table.with_columns(
        y=pl.when(counts).then(pl.col("forecast") + treated + noise).otherwise(1e6).round(3),
        w=pl.when(counts).then(pl.Series(rng.integers(2, 9, n))).otherwise(-1),
        event=pl.Series(rng.random(n) < 0.2) | ~counts,
        **{name: pl.lit(day) for name, day in CLOCKS.items()},
    )


def by_period(table, law, values):
    """Kept totals of each period, as plain floats."""
    kept = table.filter(pl.col("step").is_in(KEPT.get(law.steps, tuple(range(law.steps)))))
    keys = ["unit", "cycle", "period", "arm"]
    return kept.group_by(keys, maintain_order=True).agg(pl.col(values).sum())


def levels(table, schedule, value, arm):
    """Each unit's, or each block's, treated and control level: the estimators' raw material."""
    law, grain = schedule.law, "cycle" if schedule.law.shared else "unit"
    rows = []
    for _, one in by_period(table, law, [value]).group_by(grain, maintain_order=True):
        weights = dict.fromkeys(("a", arm), 1.0 / one.filter(arm="a").height)
        weights[arm] = 1.0 / one.filter(arm=arm).height
        if law.name == "paired":  # weighted by the inverse chance of the order of its cycle
            first = one.filter(period=0).select("unit", "cycle", first=pl.col("arm"))
            one = one.join(first, on=["unit", "cycle"])
            p, cycles = law.probability, len(first)
            weight = pl.when(first="a").then(1 / (2 * p)).otherwise(1 / (2 * (1 - p))) / cycles
            one = one.with_columns(pl.col(value) * weight)
            weights = {"a": 1.0, arm: 1.0}
        rows.append([one.filter(arm=label)[value].sum() * weights[label] for label in (arm, "a")])
    return np.array(rows).T


@pytest.mark.parametrize("name", [name for name in LAWS if not name.startswith("coin")])
def test_units_or_blocks_are_compared_by_students_t(name):
    schedule = scheduled(LAWS[name])
    table = panel(schedule)
    for row in incr.analyze(table, design=schedule, metrics=METRICS[:1], alpha=0.1).rows:
        treated, control = levels(table, schedule, "y", row.arm)
        want = stats.ttest_1samp(treated - control, 0.0)
        ends = want.confidence_interval(0.9)
        assert row.diff == pytest.approx(np.mean(treated - control), rel=1e-10)
        assert (row.p_value, row.df) == (pytest.approx(want.pvalue, rel=1e-9), len(treated) - 1)
        assert (row.diff_lower, row.diff_upper) == pytest.approx(tuple(ends), rel=1e-9)
        assert row.lift == pytest.approx(row.diff / control.mean(), rel=1e-10)
        assert row.lift_lower < row.lift < row.lift_upper and row.confidence == 0.9


@pytest.mark.parametrize("units", [2, 5])
def test_the_ends_of_a_lift_are_the_lifts_a_t_test_just_rejects(units):
    """With two units the effect and the level vary together exactly: nothing may round before."""
    schedule = scheduled(LAWS["fixed"], units="nsewm"[:units])
    table = panel(schedule)
    row = incr.analyze(table, design=schedule, metrics=METRICS[:1], alpha=0.2).rows[0]
    treated, control = levels(table, schedule, "y", "b")
    assert row.lift_lower < row.lift < row.lift_upper
    for lift in (row.lift_lower, row.lift_upper):
        p = stats.ttest_1samp(treated - (1 + lift) * control, 0.0).pvalue
        assert p == pytest.approx(0.2, rel=1e-6)


@pytest.mark.parametrize("name", ["paired", "fixed shared"])
def test_a_ratio_and_a_forecast_are_compared_over_the_same_replicates(name):
    schedule = scheduled(LAWS[name])
    table = panel(schedule)
    result = incr.analyze(table, design=schedule, metrics=METRICS[2:])
    (yt, yc), (wt, wc) = (levels(table, schedule, value, "b") for value in ("y", "w"))
    rates = yt.sum() / wt.sum(), yc.sum() / wc.sum()
    spread = (yt - rates[0] * wt) / wt.mean() - (yc - rates[1] * wc) / wc.mean()
    row, n = result.row(metric="y/w"), len(yt)
    assert row.diff == pytest.approx(rates[0] - rates[1], rel=1e-10)
    assert row.se == pytest.approx(spread.std(ddof=0) / np.sqrt(n - 1), rel=1e-9)
    # A forecast is one number per period; the sum over its two kept steps is twice that.
    ft, fc = levels(table, schedule, "forecast", "b") / 2
    x, y, everyone = ft - fc, yt - yc, np.arange(n)
    left_out = [np.polyfit(x[everyone != i], y[everyone != i], 1)[1] for i in everyone]
    row = result.row(metric="adjusted")
    assert row.diff == pytest.approx(np.polyfit(x, y, 1)[1], rel=1e-8)
    assert row.se == pytest.approx(np.std(left_out) * np.sqrt(n - 1), rel=1e-7)
    assert (row.df, row.reason, row.control) == (n - 2, "unsupported_construction", None)


def test_windows_are_compared_within_each_unit_by_welch():
    schedule = scheduled(LAWS["coin"])
    table = panel(schedule)
    windows = by_period(table, schedule.law, ["y"])
    parts, spent, total = [], 0.0, len(windows)
    for _, one in windows.group_by("unit", maintain_order=True):
        treated, control = (one.filter(arm=arm)["y"].to_numpy() for arm in "ba")
        errors = [
            (len(one) / total) ** 2 * arm.var(ddof=1) / len(arm) for arm in (treated, control)
        ]
        spent += sum(e**2 / (len(a) - 1) for e, a in zip(errors, (treated, control), strict=True))
        parts.append((len(one) / total * (treated.mean() - control.mean()), sum(errors)))
    diff, variance = np.sum(parts, axis=0)
    result = incr.analyze(table, design=schedule, metrics=METRICS[:1])
    (row,) = result.rows
    assert (row.diff, row.se) == pytest.approx((diff, np.sqrt(variance)), rel=1e-9)
    assert row.df == pytest.approx(variance**2 / spent, rel=1e-9)
    assert result.sample_ratio.finding == "consistent"
    assert sum(result.sample_ratio.counts.values()) == total


def test_a_forecast_adjusts_windows_by_a_slope_for_each_arm():
    """One shared series: the arms' regressions at the mean forecast, with HC2 errors."""
    schedule = scheduled(LAWS["coin shared"], cycles=40)
    table = panel(schedule)
    windows = by_period(table, schedule.law, ["y", "forecast"]).group_by("cycle", "arm")
    windows = windows.agg(pl.col("y").mean(), pl.col("forecast").mean() / 2)
    centre, found = windows["forecast"].mean(), {}
    for arm in "ab":
        one = windows.filter(arm=arm)
        x = np.column_stack([np.ones(len(one)), one["forecast"].to_numpy() - centre])
        inverse = np.linalg.inv(x.T @ x)
        fit = inverse @ x.T @ one["y"].to_numpy()
        residual = one["y"].to_numpy() - x @ fit
        leverage = np.einsum("ij,jk,ik->i", x, inverse, x)
        meat = (x.T * (residual**2 / (1 - leverage))) @ x
        found[arm] = fit[0], (inverse @ meat @ inverse)[0, 0]
    row = incr.analyze(table, design=schedule, metrics=METRICS[3:]).rows[0]
    assert row.diff == pytest.approx(found["b"][0] - found["a"][0], rel=1e-8)
    assert row.se == pytest.approx(np.sqrt(found["a"][1] + found["b"][1]), rel=1e-7)


def test_a_one_sided_test_and_a_margin():
    schedule = scheduled(LAWS["paired"])
    table = panel(schedule)
    two = incr.analyze(table, design=schedule, metrics=METRICS[:1], alpha=0.1).rows[0]
    one = incr.analyze(
        table, design=schedule, metrics=METRICS[:1], alpha=0.05, alternative="greater"
    ).rows[0]
    assert one.p_value == pytest.approx(two.p_value / 2, rel=1e-9)
    assert (one.diff_lower, one.confidence) == (two.diff_lower, 0.9)
    guard = incr.mean("y", role="guardrail", better="higher", margin_diff=0.5)
    row = incr.analyze(table, design=schedule, metrics=[guard]).rows[0]
    want = stats.t.sf((two.diff + 0.5) / two.se, two.df)
    assert row.p_value == pytest.approx(want, rel=1e-8) and row.finding == "no_worse"


def test_primaries_share_the_level_with_the_arms():
    schedule = scheduled(LAWS["fixed, two arms"])
    metrics = [incr.mean("y", role="primary", better="higher"), incr.mean("w")]
    result = incr.analyze(panel(schedule), design=schedule, metrics=metrics)
    assert [row.confidence for row in result.rows] == pytest.approx([0.975, 0.975, 0.95, 0.95])
    assert "treatment" not in result.to_frame().columns  # a switchback never has that number
    assert result.sample_ratio.reason == "fixed_by_design"


# What must not matter


def numbers(result):
    names = ("diff", "diff_lower", "diff_upper", "p_value", "control", "lift", "lift_lower")
    return [[getattr(row, name) for name in names] + [row.reason] for row in result.rows]


def same(one, other):
    for left, right in zip(numbers(one), numbers(other), strict=True):
        assert [x is None for x in left] == [x is None for x in right] and left[-1] == right[-1]
        found, want = ([x for x in row[:-1] if x is not None] for row in (left, right))
        assert found == pytest.approx(want, rel=1e-9)


@pytest.fixture(scope="module")
def con():
    return ibis.duckdb.connect()


@pytest.mark.parametrize("name", LAWS)
def test_neither_order_nor_library_nor_warehouse_matters(name, con):
    schedule = scheduled(LAWS[name])
    table = panel(schedule)
    want = incr.analyze(table, design=schedule, metrics=METRICS)
    assert all(row.diff is not None for row in want.rows)
    rows = table.sample(fraction=1.0, shuffle=True, seed=1)
    assert numbers(incr.analyze(rows, design=schedule, metrics=METRICS)) == numbers(want)
    log = schedule.to_frame().sample(fraction=1.0, shuffle=True, seed=2)
    about = {"units": ["w", "s", "n", "e"], "cycles": 30, "control": "a"}
    supplied = Schedule(schedule.law, log.to_pandas(), **about)
    unlogged = Schedule(schedule.law, control="a")  # the arms stand in the table itself
    for library, design in ((rows.to_pandas(), supplied), (rows.to_arrow(), unlogged)):
        assert numbers(incr.analyze(library, design=design, metrics=METRICS)) == numbers(want)
    exact = [pl.col(name).cast(pl.Decimal(12, 3)) for name in ("y", "forecast")]
    stored = con.create_table("steps", rows.with_columns(exact), overwrite=True)
    tables = {"log": con.create_table("log", log, overwrite=True)}
    units = con.create_table("units", pl.DataFrame({"unit": about["units"]}), overwrite=True)
    remote = Schedule(schedule.law, tables["log"], **about | {"units": units})
    for design in (schedule, remote):
        found = incr.analyze(stored, design=design, metrics=METRICS)
        same(found, want)
        assert found.sample_ratio == want.sample_ratio and found.notes == want.notes
    assert check(stored, design=remote) == check(table, design=schedule)
    assert found.provenance["source"].split(", ")[1:] == [
        f"memory.main.log ({len(log)} rows)",
        "memory.main.units (4 rows)",
    ]


def test_whole_numbers_past_the_floats_are_exact():
    """Counts near 2**60 whose differences a float cannot hold."""
    schedule = scheduled(Paired(shared=False, **ONE), cycles=4)
    table = panel(schedule).with_columns(y=pl.col("w"), far=pl.col("w") + 2**60)
    near, far = incr.analyze(
        table, design=schedule, metrics=[incr.mean("y"), incr.mean("far")]
    ).rows
    assert (far.diff, far.se, far.p_value) == (near.diff, near.se, near.p_value)


# Timed events, and what is not there

START = datetime(2025, 3, 8, 20, tzinfo=UTC)  # clocks change in Los Angeles within the first day


def timed(*, shared=False):
    law = Paired(
        shared=shared, washout=1, observe=2, first_step=START, step_length=timedelta(hours=2)
    )
    return draw(law, units=["n", "s", "e"], cycles=6, seed=1, control="a", time="at")


def events(schedule):
    """Two events in every step that counts, except in one period, and some outside the schedule."""
    rows = []
    for row in schedule.to_frame("polars").iter_rows(named=True):
        for step in (0, 1, 2):
            for part in (0, 1):
                at = row["period_start"] + timedelta(hours=2 * step, minutes=119 * part)
                if (row["unit"], row["cycle"]) != ("n", 2):
                    value = 1.5 + (row["arm"] != "a") + row["cycle"] % 3
                    rows.append((row["unit"], at, value if step else 1e6))
    end = START + timedelta(hours=2 * 3 * 2 * 6)
    rows += [("n", START - timedelta(microseconds=1), 1e9), ("s", end, 1e9)]
    return pl.DataFrame(rows, schema=["unit", "at", "y"], orient="row")


@pytest.mark.parametrize("zone", ["UTC", "America/Los_Angeles", None])
def test_events_fall_in_the_step_they_happen_in(zone, con):
    schedule = timed()
    table = events(schedule)
    at = pl.col("at").dt.convert_time_zone(zone or "UTC")
    table = table.with_columns(at=at if zone else at.dt.replace_time_zone(None))
    stored = con.create_table(
        "events", table.with_columns(pl.col("y").cast(pl.Decimal(12, 1))), overwrite=True
    )
    metrics = [incr.mean("y", missing="zero"), incr.mean("y", name="strict")]
    result = incr.analyze(table, design=schedule, metrics=metrics)
    filled, strict = result.rows
    empty = sum(
        row["arm"] != "a"
        for row in schedule.to_frame("polars").rows(named=True)
        if row["unit"] == "n" and row["cycle"] == 2
    )
    assert empty == 1 and filled.diff == pytest.approx(4.0 * 17 / 18)  # four events, one cycle bare
    assert (strict.diff, strict.reason) == (None, "unobserved_response")
    (gap,) = (
        note
        for note in result.notes
        if note.code == "unobserved_response" and note.details["arm"] == "a"
    )
    assert (gap.details["steps"], gap.details["cycle"], gap.details["step"]) == (2, 2, 1)
    assert "'n'" not in gap.message  # a note never names a unit
    found = incr.analyze(stored, design=schedule, metrics=metrics)
    same(found, result)
    assert found.notes == result.notes
    seen = check(stored, design=schedule)
    assert seen == check(table, design=schedule) and (seen.events_before, seen.events_after) == (
        1,
        1,
    )


def test_missing_data_leaves_the_other_metrics_and_arms_standing():
    schedule = scheduled(LAWS["fixed, two arms"])
    table = panel(schedule)
    first = table.with_row_index().filter(arm="c", step=2)["index"][0]
    hole = pl.when(pl.int_range(pl.len()) == first).then(None)
    table = table.with_columns(
        w=hole.otherwise("w"),
        forecast=pl.when(pl.col("arm") == "c", cycle=0).then(None).otherwise("forecast"),
    )
    result = incr.analyze(table, design=schedule, metrics=[*METRICS, incr.mean("w")])
    reasons = {(row.metric, row.arm): row.reason for row in result.rows if row.diff is None}
    assert reasons == {
        ("y/w", "c"): "unobserved_response",
        ("w", "c"): "unobserved_response",
        ("adjusted", "c"): "missing_forecast",
    }


@pytest.mark.parametrize(
    ("change", "metric", "reason"),
    [
        ({"y": pl.lit(3.0)}, METRICS[0], "zero_variance"),
        ({"w": pl.lit(0)}, METRICS[2], "zero_denominator"),
        ({"w": pl.col("cycle") % 2 * 20 - 9}, METRICS[2], "weak_denominator"),
        ({"forecast": pl.lit(1.0)}, METRICS[3], "constant_covariate"),
        ({"y": -pl.col("y")}, METRICS[0], "nonpositive_mean"),
    ],
)
def test_a_row_says_why_a_number_is_missing(change, metric, reason):
    schedule = scheduled(LAWS["fixed shared"])
    table = panel(schedule).with_columns(**change)
    row = incr.analyze(table, design=schedule, metrics=[metric]).rows[0]
    assert row.reason == reason and row.lift is None or reason == "zero_variance"
    assert (row.finding == "unavailable") == (reason != "nonpositive_mean")


def test_cautions_come_with_the_result():
    thin = Coin(probability=0.2, shared=False, **ONE)
    schedule = scheduled(thin, cycles=9)
    result = incr.analyze(panel(schedule), design=schedule, metrics=METRICS[:1])
    codes = [note.code for note in result.notes]
    assert codes == ["approximate_t", "few_windows", "units_left_out"]
    assert "few" in repr(result) and result.rows[0].units + result.rows[0].units_left_out == 4
    rests = check(panel(schedule), design=schedule).arms["treatment"]
    assert rests["units"] == result.rows[0].units
    few = scheduled(Paired(shared=False, **ONE))
    result = incr.analyze(panel(few), design=few, metrics=METRICS[:1])
    assert result.notes[0].details["units"] == 4 and "4 independent units" in repr(result)


# Schedules


def test_the_published_draw_gives_these_schedules():
    """The draw is a published procedure: these arms were drawn by today's package."""
    drawn = {
        name: "".join(scheduled(LAWS[name], cycles=12).to_frame("polars")["arm"])[:24]
        for name in ("paired", "fixed shared", "fixed, two arms", "coin", "coin, two arms")
    }
    assert drawn == {
        "paired": "ababbababaabababbababaab",
        "fixed shared": "bbabababbbbaabbabbbababb",
        "fixed, two arms": "acbcccabaccbccbaacbcacbc",
        "coin": "baabbbababaaabbbaabbabbb",
        "coin, two arms": "bcbcbacaccbaacbaaacbbaac",
    }


def test_a_schedule_is_a_table_in_every_library():
    schedule = timed()
    table = schedule.to_frame("polars")
    assert table.columns == ["unit", "cycle", "period", "arm", "period_start", "period_end"]
    assert table["period_end"][0] - table["period_start"][0] == timedelta(hours=6)
    assert table["period_start"][0] == START and len(table) == 3 * 6 * 2
    for backend in ("pandas", "pyarrow"):
        assert pl.DataFrame(schedule.to_frame(backend)).equals(table)
    assert (
        draw(schedule.law, units=["s", "e", "n"], cycles=6, seed=1, control="a", time="at")
        == schedule
    )
    assert timed() != draw(
        schedule.law, units=["s", "e", "n"], cycles=6, seed=2, control="a", time="at"
    )


def test_a_schedule_and_a_result_are_read_in_a_new_process(tmp_path, con):
    for name, schedule in {"timed": timed(), "arms": scheduled(LAWS["fixed, two arms"])}.items():
        spec = incr.Spec(design=schedule, metrics=METRICS[:2])
        spec.save(tmp_path / f"{name}.spec")
        loaded = incr.load(tmp_path / f"{name}.spec")
        assert loaded == spec and loaded.design.seed == schedule.seed is not None
        assert copy.deepcopy(schedule) == pickle.loads(pickle.dumps(schedule)) == schedule
    table = panel(schedule)
    result = incr.analyze(table, spec)
    result.save(tmp_path / "result")
    table.write_parquet(tmp_path / "table")
    code = (
        "import incr, polars as pl; saved = incr.load('result'); "
        "again = incr.analyze(pl.read_parquet('table'), incr.load('arms.spec')); "
        "assert saved == again; print(repr(saved))"
    )
    path = str(Path(__file__).parents[1])
    ran = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env={"PYTHONPATH": path},
        capture_output=True,
        text=True,
        check=False,
    )
    assert ran.stdout.strip() == repr(result), ran.stderr
    log = con.create_table("saved_log", schedule.to_frame(), overwrite=True)
    remote = Schedule(schedule.law, log, units=["n", "s", "e", "w"], cycles=30, control="a")
    incr.Spec(design=remote, metrics=METRICS[:1]).save(tmp_path / "remote.spec")
    loaded = incr.load(tmp_path / "remote.spec")
    stored = con.create_table("saved_steps", table.drop("y", "forecast"), overwrite=True)
    with pytest.raises(incr.InvalidArgument) as raised:
        incr.analyze(stored, loaded.replace(metrics=[incr.mean("w")]))
    assert "con.table('memory.main.saved_log')" in raised.value.route


# Refusals

LAW = Paired(shared=False, **ONE)
HOURLY = {"first_step": START, "step_length": timedelta(hours=1)}


def analyzed(change=None, metric=None, law=LAW, *, log=False, **given):
    """A small analysis with one thing wrong."""
    schedule = scheduled(law, cycles=4)
    table = panel(schedule)
    table = table if change is None else change(table)
    design = schedule if log else Schedule(law, control="a")
    return incr.analyze(table, design=design, metrics=[metric or incr.mean("y")], **given)


def supplied(change=lambda log: log, **given):
    about = {"units": ["n", "s", "e", "w"], "cycles": 4, "control": "a"} | given
    return Schedule(LAW, change(scheduled(LAW, cycles=4).to_frame("polars")), **about)


def put(**columns):
    return lambda table: table.with_columns(**columns)


FIRST = pl.int_range(pl.len()) == 0
LATER = datetime(2025, 1, 1)
REFUSED = [
    # The law and the schedule
    (
        "out_of_range",
        "periods",
        lambda: FixedCount(periods=2, treated={"b": 1}, shared=False, **ONE),
    ),
    (
        "out_of_range",
        "treated",
        lambda: FixedCount(periods=3, treated={"b": 3}, shared=False, **ONE),
    ),
    ("invalid_option", "treated", lambda: FixedCount(periods=3, treated=1, shared=False, **ONE)),
    ("out_of_range", "probability", lambda: Coin(probability=1.0, shared=False, **ONE)),
    (
        "out_of_range",
        "probability",
        lambda: Coin(probability={"b": 0.5, "c": 0.5}, shared=False, **ONE),
    ),
    ("out_of_range", "carryover", lambda: Paired(shared=False, carryover=1, **ONE)),
    ("invalid_option", "shared", lambda: Paired(shared="unit", **ONE)),
    ("missing_option", "step_length", lambda: Paired(shared=False, first_step=START, **ONE)),
    (
        "invalid_option",
        "first_step",
        lambda: Paired(shared=False, **ONE, **HOURLY | {"first_step": LATER}),
    ),
    (
        "invalid_option",
        "step_length",
        lambda: Paired(shared=False, **ONE, **HOURLY | {"step_length": 60}),
    ),
    ("invalid_option", "law", lambda: Schedule("paired", control="a")),
    (
        "conflicting_option",
        "control",
        lambda: Schedule(Paired(shared=False, treatment="a", **ONE), control="a"),
    ),
    (
        "missing_option",
        "time",
        lambda: Schedule(Paired(shared=False, **ONE, **HOURLY), control="a"),
    ),
    ("conflicting_option", "time", lambda: Schedule(LAW, control="a", time="at")),
    (
        "missing_option",
        "log",
        lambda: Schedule(Paired(shared=False, **ONE, **HOURLY), control="a", time="at"),
    ),
    ("conflicting_option", "unit", lambda: Schedule(LAW, control="a", cycle="unit")),
    ("conflicting_option", "cycles", lambda: Schedule(LAW, control="a", cycles=4)),
    ("missing_option", "units", lambda: supplied(units=None)),
    ("invalid_option", "units", lambda: supplied(units=["n", "n"])),
    ("missing_assignment", "log", lambda: supplied(lambda log: log[1:])),
    ("missing_assignment", "log", lambda: supplied(put(arm=pl.when(~FIRST).then("arm")))),
    ("invalid_schedule", "log", lambda: supplied(units=["n", "s"])),
    ("invalid_schedule", "log", lambda: supplied(lambda log: pl.concat([log, log[:1]]))),
    (
        "invalid_schedule",
        "arm",
        lambda: supplied(put(arm=pl.when(FIRST).then(pl.lit("z")).otherwise("arm"))),
    ),
    ("invalid_schedule", "arm", lambda: supplied(put(arm=pl.lit("treatment")))),
    ("unknown_column", "log", lambda: supplied(lambda log: log.drop("cycle"))),
    ("out_of_range", "seed", lambda: draw(LAW, units=["n"], cycles=1, seed=-1, control="a")),
    (
        "too_many_orders",
        "periods",
        lambda: scheduled(FixedCount(periods=70, treated={"b": 35}, shared=False, **ONE)),
    ),
    ("unsupported_schedule", "seed", lambda: scheduled(Paired(shared=True, **ONE), cycles=1)),
    # The metrics and the plan
    ("unsupported", "metrics", lambda: analyzed(metric=incr.quantile("y", 0.5))),
    ("unsupported", "cap", lambda: analyzed(metric=incr.mean("y", cap=9.0))),
    ("unsupported", "role", lambda: analyzed(metric=incr.mean("y", role="secondary"))),
    (
        "unsupported",
        "margin_lift",
        lambda: analyzed(metric=incr.mean("y", better="higher", margin_lift=0.1)),
    ),
    (
        "unsupported",
        "covariate",
        lambda: analyzed(metric=incr.conversion("event", covariate="forecast")),
    ),
    ("unsupported", "missing", lambda: analyzed(metric=incr.mean("y", missing="zero"))),
    (
        "unsupported",
        "missing",
        lambda: analyzed(metric=incr.ratio("y", "w", missing="zero"), log=True),
    ),
    ("unsupported", "by", lambda: analyzed(by="unit")),
    ("conflicting_option", "arm", lambda: analyzed(arm="arm")),
    ("conflicting_option", "metrics", lambda: analyzed(metric=incr.mean("step"))),
    # The data
    ("unknown_column", "data", lambda: analyzed(lambda table: table.drop("step"))),
    ("invalid_steps", "cycle", lambda: analyzed(put(cycle=pl.col("cycle") + 1))),
    ("invalid_steps", "step", lambda: analyzed(put(step=pl.lit(0.5)))),
    ("invalid_schedule", "data", lambda: analyzed(lambda table: table[1:])),
    ("invalid_labels", "unit", lambda: analyzed(put(unit=pl.when(~FIRST).then("unit")))),
    ("unmatched_rows", "data", lambda: analyzed(put(cycle=pl.col("cycle") + 9), log=True)),
    (
        "unmatched_rows",
        "data",
        lambda: analyzed(lambda table: pl.concat([table, table[:1]]), log=True),
    ),
    ("unmatched_rows", "arm", lambda: analyzed(put(arm=pl.lit("a")), log=True)),
    ("missing_values", "metrics", lambda: analyzed(put(y=pl.when(~FIRST).then("y")))),
    (
        "missing_values",
        "metrics",
        lambda: analyzed(put(y=pl.when(FIRST).then(np.inf).otherwise("y"))),
    ),
    ("not_numeric", "metrics", lambda: analyzed(put(y=pl.lit("high")))),
    ("not_binary", "metrics", lambda: analyzed(metric=incr.conversion("w"))),
    (
        "invalid_forecast",
        "covariate",
        lambda: analyzed(put(forecast_at=pl.col("assigned_at")), METRICS[3]),
    ),
    (
        "invalid_forecast",
        "covariate",
        lambda: analyzed(
            put(forecast=pl.col("y") + pl.int_range(pl.len())),
            METRICS[3],
            law=Paired(shared=False, washout=0, observe=2),
        ),
    ),
    (
        "implausible_split",
        "design",
        lambda: _split(),
    ),
    ("too_few_units", "unit", lambda: analyzed(lambda table: table.filter(unit="n"))),
    (
        "not_representable",
        "metrics",
        lambda: analyzed(put(y=pl.when(arm="a").then(-1.7e308).otherwise(1.7e308))),
    ),
]


def _split():
    """Orders that a probability of 0.999 does not give."""
    log = scheduled(LAW, cycles=30).to_frame("polars")
    law = Paired(probability=0.999, shared=False, **ONE)
    design = Schedule(law, log, units=["n", "s", "e", "w"], cycles=30, control="a")
    return incr.analyze(log.with_columns(step=0, y=1), design=design, metrics=[incr.mean("y")])


@pytest.mark.parametrize(
    ("code", "field", "call"), REFUSED, ids=lambda one: one if isinstance(one, str) else ""
)
def test_a_refusal_names_the_fault_and_the_way_on(code, field, call):
    with pytest.raises(incr.IncrError) as raised:
        call()
    error = raised.value
    assert (error.code, error.field) == (code, field) and error.route
    assert str(pickle.loads(pickle.dumps(error))) == str(copy.deepcopy(error)) == str(error)


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (put(y=pl.col("y").cast(pl.Float64)), "not_numeric"),
        (put(unit=pl.lit("nowhere")), "unmatched_rows"),
        (put(step=pl.col("step") + 9), "unmatched_rows"),
        (put(cycle=pl.when(~FIRST).then("cycle")), "invalid_steps"),
        (lambda table: pl.concat([table, put(arm=pl.lit("a"))(table)]), "unmatched_rows"),
        (lambda table: pl.concat([table, put(arm=pl.lit("z"))(table)]), "unmatched_rows"),
        (put(forecast_at=pl.col("assigned_at")), "invalid_forecast"),
    ],
)
def test_a_warehouse_table_is_checked_like_any_other(change, code, con):
    schedule = scheduled(LAW, cycles=4)
    table = panel(schedule).with_columns(y=pl.col("y").cast(pl.Decimal(12, 3)))
    stored = con.create_table("faulty", change(table), overwrite=True)
    with pytest.raises(incr.InvalidData) as raised:
        incr.analyze(stored, design=schedule, metrics=[METRICS[0], METRICS[3]])
    assert raised.value.code == code and "nowhere" not in str(raised.value)


def test_tables_that_one_statement_cannot_read_are_refused(con):
    schedule = scheduled(LAW, cycles=4)
    table = panel(schedule).with_columns(y=pl.col("y").cast(pl.Decimal(12, 3)))
    stored = con.create_table("apart", table, overwrite=True)
    elsewhere = ibis.duckdb.connect().create_table("log", schedule.to_frame())
    about = {"units": schedule.units, "cycles": 4, "control": "a"}
    apart = Schedule(schedule.law, elsewhere, **about)
    for data, design in ((stored, apart), (ibis.memtable(table), schedule)):
        with pytest.raises(incr.Unsupported) as raised:
            incr.analyze(data, design=design, metrics=[METRICS[0]])
        assert (raised.value.code, raised.value.field) == ("unsupported", "data")
        assert raised.value.route


def test_a_column_of_the_user_is_never_replaced(con):
    """A value column named like the numbers a calendar computes (a defect of today's)."""
    schedule = timed()
    table = events(schedule).with_columns(pl.col("y").cast(pl.Decimal(12, 1)), Cycle=Decimal(7))
    stored = con.create_table("clash", table, overwrite=True)
    metric = incr.mean("Cycle", missing="zero")
    found = incr.analyze(stored, design=schedule, metrics=[metric])
    same(found, incr.analyze(table, design=schedule, metrics=[metric]))
    assert found.rows[0].control > 7
