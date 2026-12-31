import functools
import math
import re
from dataclasses import replace
from datetime import datetime

import ibis
import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from scipy import integrate, stats

import increment as incr
from increment.surrogate.record import LevelGap
from tests.surrogate_support import (
    ARMS,
    FIT,
    PLAN,
    checked_world,
    duckdb,
    experiment,
    note,
    past,
    world,
)
from tests.warehouse_support import connect


def _shop(n, rng, *, buy=0.2, basket=1.0):
    """The guide's shop in two columns: spend and bought."""
    bought = rng.random(n) < buy
    return bought * rng.gamma(2.0, 25.0 * basket, n), bought.astype(float)


def test_the_joint_shift_sees_what_no_single_column_shows():
    # Past users: 20% buy, baskets Gamma(2, 25): covariance [[650, 8], [8, 0.16]], means (10, 0.2).
    # As many buyers again at half the basket: means (10, 0.4), so only "bought" moves, by 0.5 of
    # its spread, and the joint shift is sqrt(16.25 * 0.2**2) = 0.806.
    rng = np.random.default_rng(3)
    spend, bought = _shop(200_000, rng)
    history = pl.DataFrame(
        {"y": spend + 100 * bought + rng.normal(0, 1, len(spend)), "s1": spend, "s2": bought}
    )
    index = incr.surrogate.fit(history, outcome="y", short_term=["s1", "s2"])
    spend, bought = _shop(100_000, rng, buy=0.4, basket=0.5)
    table = pl.DataFrame(
        {"arm": np.where(rng.random(len(spend)) < 0.5, "t", "c"), "s1": spend, "s2": bought}
    )
    row = (
        incr.analyze(table, metrics=[incr.long_term(index)], **ARMS)
        .to_frame(detail="full")
        .row(0, named=True)
    )
    assert row["furthest_input"] == "s2" and row["furthest_input_shift"] == pytest.approx(
        0.5, abs=0.02
    )
    assert row["inputs_shift"] == pytest.approx(math.sqrt(16.25 * 0.04), abs=0.02)


def test_one_column_shifts_jointly_as_it_does_alone():
    # one column moved by 0.3 of its spread: the chance part is 1/50,000 + 1/500,000 of 0.09
    rng = np.random.default_rng(4)
    s1 = rng.normal(5.0, 1.0, 500_000)
    history = pl.DataFrame({"y": 2 * s1 + rng.normal(0, 1, len(s1)), "s1": s1})
    index = incr.surrogate.fit(history, outcome="y", short_term=["s1"])
    table = pl.DataFrame({"arm": np.tile(["t", "c"], 50_000), "s1": rng.normal(5.3, 1.0, 100_000)})
    row = (
        incr.analyze(table, metrics=[incr.long_term(index)], **ARMS)
        .to_frame(detail="full")
        .row(0, named=True)
    )
    assert abs(row["furthest_input_shift"]) == pytest.approx(0.3, abs=0.02)
    assert row["inputs_shift"] == pytest.approx(abs(row["furthest_input_shift"]), abs=2e-3)


def test_the_joint_shift_is_the_formula_with_the_chance_part_taken_off():
    # 3 columns, 2,000 in control, one moved by 0.2 of its spread: D2 is about 0.04, of which chance
    # (3/2000 + 3/20000) would add 4% if it were left in
    history, columns = past(20_000, seed=5), ["s1", "s2", "x"]
    index = incr.surrogate.fit(history, **FIT)
    table = experiment(4_000, seed=6, moved=0.0).with_columns(x=pl.col("x") + 0.2)
    row = (
        incr.analyze(table, metrics=[incr.long_term(index)], **ARMS)
        .to_frame(detail="full")
        .row(0, named=True)
    )
    old, control = (
        history.select(columns).to_numpy(),
        table.filter(pl.col("arm") == "c").select(columns).to_numpy(),
    )
    delta = control.mean(axis=0) - old.mean(axis=0)
    solved = np.linalg.solve(
        np.cov(old, rowvar=False), np.column_stack([delta, np.cov(control, rowvar=False)])
    )
    d2 = delta @ solved[:, 0] - np.trace(solved[:, 1:]) / len(control) - len(columns) / len(old)
    assert d2 > 0.02 and row["inputs_shift"] == pytest.approx(math.sqrt(d2), rel=1e-9)


def test_users_like_the_past_ones_read_as_no_shift():
    index = incr.surrogate.fit(past(20_000, seed=5), **FIT)
    table = experiment(4_000, seed=6, moved=0.0)
    row = (
        incr.analyze(table, metrics=[incr.long_term(index)], **ARMS)
        .to_frame(detail="full")
        .row(0, named=True)
    )
    assert row["inputs_shift"] < 0.06


@pytest.mark.integration
def test_the_joint_shift_is_the_same_from_every_way_in():
    index = incr.surrogate.fit(past(20_000, seed=5), **FIT)
    table = experiment(4_000, seed=6, moved=0.0).with_columns(x=pl.col("x") + 0.2)
    metric = incr.long_term(index)

    def shift(data):
        return (
            incr.analyze(data, metrics=[metric], **ARMS)
            .to_frame(detail="full")
            .row(0, named=True)["inputs_shift"]
        )

    want = shift(table)
    assert shift(incr.summarize(table, metrics=[metric], **ARMS)) == pytest.approx(want, rel=1e-9)
    assert shift(duckdb(table)) == pytest.approx(want, rel=1e-9)
    # The same users at a look: the table carries the arrival order that the look reads.
    arrived = table.with_columns(user=pl.int_range(len(table)), exposed=pl.int_range(len(table)))
    at_look = incr.analyze(arrived, metrics=[metric], **PLAN).rows[0].extra["inputs_shift"]
    assert at_look == pytest.approx(want, rel=1e-9)


def test_a_segment_is_measured_against_its_own_control():
    index = incr.surrogate.fit(past(20_000, seed=5), **FIT)
    table = experiment(4_000, seed=6, moved=0.0).with_columns(x=pl.col("x") + 0.2)
    rows = incr.analyze(table, metrics=[incr.long_term(index)], by="place", **ARMS)
    north = (
        rows.to_frame(detail="full")
        .filter(pl.col("segment") == "north")
        .row(0, named=True)["inputs_shift"]
    )
    alone = incr.analyze(
        table.filter(pl.col("place") == "north"), metrics=[incr.long_term(index)], **ARMS
    )
    assert north == pytest.approx(
        alone.to_frame(detail="full").row(0, named=True)["inputs_shift"], rel=1e-9
    )


def test_a_scored_index_has_no_joint_shift():
    scored = incr.surrogate.scored("s1", outcome="y")
    table = experiment(4_000, seed=6, moved=0.0)
    row = (
        incr.analyze(table, metrics=[incr.long_term(scored)], **ARMS)
        .to_frame(detail="full")
        .row(0, named=True)
    )
    assert row["inputs_shift"] is None


def test_the_check_reports_the_joint_shift_of_each_experiment():
    index = incr.surrogate.fit(past(20_000, seed=5), **FIT)
    table = experiment(4_000, seed=6, moved=0.0).with_columns(x=pl.col("x") + 0.2)
    row = (
        incr.analyze(table, metrics=[incr.long_term(index)], **ARMS)
        .to_frame(detail="full")
        .row(0, named=True)
    )
    check = incr.surrogate.check(index, {"shifted": table}, **ARMS)
    assert check.experiments[0].shift == pytest.approx(row["inputs_shift"], rel=1e-9)


SCORED = incr.surrogate.scored("s1", outcome="y")


def _offset(n, seed):
    """Non-buyers gain 1.0 outside the index in treatment and buyers lose 4.0: 0.8 * 1 - 0.2 * 4 = 0."""
    rng = np.random.default_rng(seed)
    treated, bought = rng.random(n) < 0.5, rng.random(n) < 0.2
    s1 = bought * rng.gamma(2.0, 25.0, n)
    noise = rng.normal(0, 1, n)  # y - s1 has spread 1
    y = 5.0 + s1 + noise + treated * np.where(bought, -4.0, 1.0)
    columns = {"user": np.arange(n), "arm": np.where(treated, "t", "c"), "s1": s1, "y": y}
    return pl.DataFrame(columns)


def _users(levels):
    return levels["n_control"] + levels["n_treatment"]


def _adds_up(check):
    """The tenths hold the experiment's users and add up to its difference, with no tenth left out."""
    levels, whole = check.to_frame(of="levels", backend="polars"), check.experiments[0]
    assert (levels["n_control"].sum(), levels["n_treatment"].sum()) == (
        whole.n_control,
        whole.n_treatment,
    )
    treatment = np.average(levels["control_gap"] + levels["gap"], weights=levels["n_treatment"])
    control = np.average(levels["control_gap"], weights=levels["n_control"])
    assert treatment - control == pytest.approx(whole.diff, rel=1e-9)


def test_a_gap_that_cancels_on_average_shows_by_tenth():
    check = incr.surrogate.check(SCORED, {"a": _offset(40_000, 1)}, **ARMS)
    assert abs(check.experiments[0].diff) < 3 * check.experiments[0].diff_se  # the average hides it
    levels = check.to_frame(of="levels", backend="polars")
    low, high = levels.filter(pl.col("index") == 0.0), levels.filter(pl.col("index") > 0.0)
    assert _users(low).sum() == pytest.approx(0.8 * 40_000, rel=0.02) and len(low) == 1
    assert low["gap"][0] == pytest.approx(1.0, abs=4 * low["gap_se"][0])
    assert np.average(high["gap"], weights=_users(high)) == pytest.approx(-4.0, abs=0.3)
    assert check.uneven() == (1, 1)
    assert check.trend().experiments == 1 and check.trend().mean is None  # pooled from three on


def test_users_in_an_arm_without_an_estimate_do_not_move_the_tenths():
    # A lone user's arm has no estimate, so it is left out of the tenths; that user must not shift
    # the other arms' tenths.
    base = _offset(4_000, 2)
    other = pl.DataFrame({"user": [4_000], "arm": "x", "s1": [0.0], "y": [0.0]})
    want = incr.surrogate.check(SCORED, {"a": base}, **ARMS).to_frame(of="levels", backend="polars")
    got = incr.surrogate.check(SCORED, {"a": pl.concat([base, other])}, **ARMS)
    assert_frame_equal(got.to_frame(of="levels", backend="polars"), want, check_exact=False)


def test_one_gap_in_every_tenth_is_no_uneven_gap():
    # the same +1.0 for everybody in treatment: the experiment's gap is far from zero, the tenths agree
    rng = np.random.default_rng(3)
    treated, s1 = rng.random(40_000) < 0.5, rng.gamma(2.0, 25.0, 40_000)
    y = 5.0 + s1 + rng.normal(0, 1, 40_000) + 1.0 * treated
    table = pl.DataFrame(
        {"user": np.arange(40_000), "arm": np.where(treated, "t", "c"), "s1": s1, "y": y}
    )
    check = incr.surrogate.check(SCORED, {"a": table}, **ARMS)
    assert abs(check.experiments[0].diff) > 5 * check.experiments[0].diff_se
    assert len(check.levels) == 10 and check.uneven() == (0, 1)


@pytest.mark.integration
def test_users_of_one_index_share_a_tenth_in_any_order():
    table = _offset(20_000, 2)
    one = incr.surrogate.check(SCORED, {"a": table}, **ARMS).levels
    shuffled = table.sample(fraction=1.0, shuffle=True, seed=5)
    other = incr.surrogate.check(SCORED, {"a": shuffled}, **ARMS).levels
    housed = incr.surrogate.check(SCORED, {"a": duckdb(table)}, unit="user", **ARMS).levels
    assert one == other
    assert len(housed) == len(one)
    for got, want in zip(housed, one, strict=True):
        assert (got.experiment, got.tenth, got.n_control, got.n_treatment, got.reason) == (
            want.experiment,
            want.tenth,
            want.n_control,
            want.n_treatment,
            want.reason,
        )
        for a, b in zip(got[4:8], want[4:8], strict=True):
            assert a is None if b is None else a == pytest.approx(b, rel=1e-9)


@pytest.mark.parametrize(("size", "seed"), [(40_000, 1), (40_000, 3)])
def test_the_tenths_add_up_to_the_experiment(size, seed):
    check = incr.surrogate.check(SCORED, {"a": _offset(size, seed)}, **ARMS)
    assert all(level.gap is not None for level in check.levels)  # each tenth has both arms
    _adds_up(check)


def test_a_tenth_with_one_arm_keeps_its_users_and_no_gap():
    check = incr.surrogate.check(SCORED, {"a": _offset(20_000, 2)}, **ARMS)
    levels, whole = check.to_frame(of="levels", backend="polars"), check.experiments[0]
    (one,) = [level for level in check.levels if level.gap is None]
    assert (one.n_control, one.n_treatment) == (0, 3) and one.reason is not None
    assert (levels["n_control"].sum(), levels["n_treatment"].sum()) == (
        whole.n_control,
        whole.n_treatment,
    )
    kept = [level for level in check.levels if level.gap is not None]
    assert check.uneven() == replace(check, levels=kept).uneven()


def test_the_tenths_count_the_users_the_whole_reading_counts():
    table = _offset(40_000, 1).with_columns(
        exposed=pl.when(pl.int_range(pl.len()) % 3 == 0).then(None).otherwise(pl.lit("d1"))
    )
    check = incr.surrogate.check(SCORED, {"a": table}, exposed="exposed", **ARMS)
    assert all(level.gap is not None for level in check.levels)
    _adds_up(check)


def test_users_the_whole_reading_leaves_out_are_left_out_of_the_tenths():
    table = _offset(40_000, 1).with_columns(
        arm=pl.when(pl.int_range(pl.len()) < 1).then(pl.lit("z")).otherwise(pl.col("arm")),
        y=pl.when(pl.int_range(pl.len()) < 200).then(None).otherwise(pl.col("y")),
    )
    check = incr.surrogate.check(SCORED, {"a": table}, missing="skip", **ARMS)
    assert all(level.gap is not None for level in check.levels)
    _adds_up(check)


@pytest.mark.integration
def test_an_exposures_table_with_windows_not_over_gives_tenths_that_add_up():
    frame = _offset(40_000, 1).with_columns(
        since=pl.datetime(2025, 1, 1) + pl.duration(days=pl.col("user") % 8)
    )
    con = connect()
    con.create_table("log", frame.select("user", "arm", "since").to_arrow())
    later = pl.col("since") + pl.duration(days=1)
    con.create_table("events", frame.select("user", "y", "s1", at=later).to_arrow())
    events = incr.measure.Events(con.table("events"), time="at")
    measures = {name: incr.measure.total(events, name) for name in ("y", "s1")}
    log = incr.Exposures(
        con.table("log"),
        unit="user",
        arm="arm",
        exposed="since",
        start="2025-01-01",
        end="2025-01-08",
        observed_through="2025-01-06",
        measures=measures,
    )
    check = incr.surrogate.check(SCORED, {"a": log}, **ARMS)
    whole = check.experiments[0]
    assert whole.n_control + whole.n_treatment < len(frame)  # some windows are not over
    assert all(level.gap is not None for level in check.levels)
    _adds_up(check)


def test_a_trend_interval_that_holds_zero_is_stated_with_its_signs():
    named = {f"e{seed}": _offset(40_000, seed) for seed in (1, 2, 3)}
    check = incr.surrogate.check(SCORED, named, **ARMS)
    levels = [
        LevelGap(name, tenth, 10, 10, float(tenth), 0.0, slope * tenth, 0.1, None)
        for name, slope in zip(named, (-0.3, 0.1, -0.1), strict=True)
        for tenth in range(4)
    ]
    checked = replace(check, levels=levels)
    trend = checked.trend()
    assert trend.mean < 0 and trend.lower < 0 < trend.upper
    assert f"(from {-trend.lower:.3g} lower to {trend.upper:.3g} higher)" in str(checked)


def test_three_experiments_give_the_trend_with_an_interval():
    named = {f"e{seed}": _offset(40_000, seed) for seed in (1, 2, 3)}
    trend = incr.surrogate.check(SCORED, named, **ARMS).trend()
    assert trend.experiments == 3 and trend.lower < trend.mean < trend.upper < 0


def test_checks_of_two_sets_of_experiments_hold_the_tenths_of_both():
    one = incr.surrogate.check(SCORED, {"a": _offset(20_000, 1)}, **ARMS)
    two = incr.surrogate.check(SCORED, {"b": _offset(20_000, 2)}, **ARMS)
    both = (one + two).levels
    assert len(both) == len(one.levels) + len(two.levels)
    assert {level.experiment for level in both} == {"a", "b"}


def test_a_saved_index_keeps_the_tenths_of_its_check(tmp_path):
    checked = SCORED.with_check(incr.surrogate.check(SCORED, {"a": _offset(20_000, 1)}, **ARMS))
    path = tmp_path / "offset.index"
    checked.save(path)
    loaded = incr.load(path)
    assert loaded == checked and loaded.check.levels == checked.check.levels
    assert len(loaded.check.levels) > 0


def test_a_fitted_index_has_tenths_that_add_up_as_the_scored_one_does():
    fitted = incr.surrogate.fit(past(20_000, seed=5), **FIT)
    _adds_up(incr.surrogate.check(fitted, {"a": experiment(4_000, seed=6, moved=0.0)}, **ARMS))


def _tenths(check):
    return check.to_frame(of="levels", backend="polars").select("tenth", "n_control", "n_treatment")


@pytest.mark.integration
@pytest.mark.parametrize(("arm", "control"), [("double", "0"), ("boolean", "false")])
def test_arms_stored_as_numbers_or_booleans_are_read_by_their_labels(arm, control):
    table = _offset(20_000, 2)
    stored = pl.col("arm").eq("t").cast(pl.Float64) if arm == "double" else pl.col("arm").eq("t")
    table = table.with_columns(arm=stored)
    want = incr.surrogate.check(SCORED, {"a": table}, arm="arm", control=control)
    got = incr.surrogate.check(
        SCORED, {"a": duckdb(table)}, unit="user", arm="arm", control=control
    )
    assert len(want.levels) > 0 and _tenths(got).equals(_tenths(want))


@pytest.mark.integration
def test_users_with_one_total_share_a_tenth_of_the_index():
    # 0.1 + 0.2 is 0.30000000000000004 in floats and 0.3 on one day is 0.3: the reader reports both
    # as 0.3, so the 200 users who reach it share a tenth.
    rng = np.random.default_rng(11)
    users = np.arange(400)
    noise = rng.normal(0.0, 1.0, 400)
    early, late, one_day = (
        ((2, 0.1), (3, 0.2)),
        ((2, 0.2), (3, 0.1)),
        ((2, 0.3),),
    )
    pieces = {u: (early, late, one_day)[u % 3] for u in range(200)}
    pieces |= {u: ((2, float(1 + u % 10)),) for u in range(200, 400)}
    events = [
        {"user": u, "at": datetime(2025, 1, day), "s1": s1, "y": s1 + (noise[u] if i == 0 else 0.0)}
        for u, found in pieces.items()
        for i, (day, s1) in enumerate(found)
    ]
    events.append({"user": 399, "at": datetime(2025, 1, 7), "s1": 0.0, "y": 0.0})
    log = pl.DataFrame(
        {
            "user": users,
            "arm": np.where(users % 2 == 1, "t", "c"),
            "since": [datetime(2025, 1, 1)] * 400,
        }
    )
    con = connect()
    con.create_table("log", log.to_arrow())
    con.create_table("events", pl.DataFrame(events).to_arrow())
    measures = {
        name: incr.measure.total(incr.measure.Events(con.table("events"), time="at"), name)
        for name in ("y", "s1")
    }
    exposures = incr.Exposures(
        con.table("log"),
        unit="user",
        arm="arm",
        exposed="since",
        start="2025-01-01",
        end="2025-01-05",
        observed_through="2025-01-08",
        measures=measures,
    )
    totals = [
        (0.30000000000000004 if u % 3 < 2 else 0.3) if u < 200 else float(1 + u % 10) for u in users
    ]
    table = pl.DataFrame(
        {
            "user": users,
            "arm": log["arm"],
            "s1": totals,
            "y": [total + noise[u] for u, total in zip(users, totals, strict=True)],
        }
    )
    got = incr.surrogate.check(SCORED, {"a": exposures}, **ARMS)
    want = incr.surrogate.check(SCORED, {"a": table}, **ARMS)
    assert max(level.n_control + level.n_treatment for level in got.levels) >= 200
    assert_frame_equal(
        got.to_frame(of="levels", backend="polars"),
        want.to_frame(of="levels", backend="polars"),
        check_exact=False,
    )


def test_a_tenth_whose_arms_differ_by_a_constant_keeps_its_gap_and_has_no_error():
    # Non-buyers have index 0 and outcome 0 or 1 by arm: their tenth has no spread in either arm.
    rng = np.random.default_rng(8)
    n = 4000
    treated, bought = np.arange(n) % 2 == 1, np.arange(n) >= 2000
    s1 = np.where(bought, rng.gamma(2.0, 25.0, n), 0.0)
    y = np.where(bought, s1 + rng.normal(0.0, 1.0, n), treated.astype(float))
    table = pl.DataFrame(
        {"user": np.arange(n), "arm": np.where(treated, "t", "c"), "s1": s1, "y": y}
    )
    levels = incr.surrogate.check(SCORED, {"a": table}, **ARMS).levels
    (level,) = [one for one in levels if one.index == 0.0]
    assert (level.n_control, level.n_treatment) == (1000, 1000)
    assert level.gap == pytest.approx(1.0, abs=1e-12) and level.gap_se is None
    assert level.reason is not None


def test_a_tenth_gap_is_the_difference_of_its_arms_means_with_welch_error():
    # Non-buyers have index 0, so their tenth is the outcome itself: treatment has sd 2, control 1.
    rng = np.random.default_rng(7)
    n = 4000
    treated, bought = np.arange(n) % 2 == 1, np.arange(n) >= 2000
    s1 = np.where(bought, rng.gamma(2.0, 25.0, n), 0.0)
    noise = rng.normal(0.0, 1.0, n) * np.where(treated, 2.0, 1.0)
    y = np.where(bought, s1 + noise, noise + 0.5 * treated)
    table = pl.DataFrame(
        {"user": np.arange(n), "arm": np.where(treated, "t", "c"), "s1": s1, "y": y}
    )
    levels = incr.surrogate.check(SCORED, {"a": table}, **ARMS).levels
    (level,) = [one for one in levels if one.index == 0.0]
    low = ~bought
    t, c = y[low & treated], y[low & ~treated]
    se = math.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c))
    assert level.gap == pytest.approx(t.mean() - c.mean(), rel=1e-9)
    assert level.gap_se == pytest.approx(se, rel=1e-9)


def test_the_trend_weights_each_tenth_by_its_precision_and_pools_its_error():
    named = {f"e{seed}": _offset(40_000, seed) for seed in (1, 2, 3)}
    check = incr.surrogate.check(SCORED, named, **ARMS)
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([0.2, -0.1, 0.3, -0.4])
    se = np.array([0.1, 0.2, 0.4, 0.05])
    levels = [
        LevelGap(name, tenth, 10, 10, float(x[tenth]), 0.0, y[tenth], se[tenth], None)
        for name in named
        for tenth in range(4)
    ]
    trend = replace(check, levels=levels).trend()
    w = 1 / se**2
    xbar, ybar = np.average(x, weights=w), np.average(y, weights=w)
    sxx = np.sum(w * (x - xbar) ** 2)
    slope = np.sum(w * (x - xbar) * (y - ybar)) / sxx
    half = stats.norm.ppf(1 - check.alpha / 2) * sxx**-0.5 / math.sqrt(3)
    assert trend.mean == pytest.approx(slope, rel=1e-9)
    assert (trend.lower, trend.upper) == pytest.approx((slope - half, slope + half), rel=1e-6)


@pytest.mark.integration
@pytest.mark.parametrize("name", ["(INDEX)", "(tenth)"])
def test_a_table_with_a_column_named_like_a_check_column_keeps_its_tenths(name):
    table = _offset(20_000, 2)
    want = incr.surrogate.check(SCORED, {"a": table}, **ARMS)
    housed = duckdb(table).mutate(**{name: ibis._.user})  # PostgreSQL loads no such name
    got = incr.surrogate.check(SCORED, {"a": housed}, unit="user", **ARMS)
    assert _tenths(got).equals(_tenths(want))


# statsmodels: OLS(y ~ (s1 + s2 + x) * newer).fit(cov_type="HC2") on the stacked 8,000 rows,
# past(8000)[:4000] older and [4000:] newer. The interaction terms are the changes and their errors.
CHANGES = (0.1205821823658542, -0.011090297299692575, 0.09742209057703627, -0.031244533005376676)
ERRORS = (0.15936805732263723, 0.09388729890121764, 0.16280406526692184, 0.07740706939781027)


def _split():
    return past(8000)[:4000], past(8000)[4000:]


def test_each_weight_fitted_again_is_set_beside_the_index_s():
    older, newer = _split()
    found = incr.surrogate.check_users(incr.surrogate.fit(older, **FIT), newer)
    assert [one.column for one in found.weights] == ["(constant)", "s1", "s2", "x"]
    assert [one.change for one in found.weights] == pytest.approx(CHANGES, rel=1e-9)
    assert [one.change_se for one in found.weights] == pytest.approx(ERRORS, rel=1e-9)


def test_the_printed_weights_show_each_change_with_its_interval():
    older, newer = _split()
    found = incr.surrogate.check_users(incr.surrogate.fit(older, **FIT), newer)
    text = str(found)
    assert "0.95 interval" in text
    z = 1.959963984540054  # the normal's 97.5% point
    for change, error in zip(CHANGES, ERRORS, strict=True):
        assert f"{change - z * error:+.3g} to {change + z * error:+.3g}" in text


def test_the_level_s_error_holds_the_weights_own():
    older, newer = _split()
    index = incr.surrogate.fit(older, **FIT)
    found = incr.surrogate.check_users(index, newer)
    scored = index.score(newer, name="i")
    y, i = scored["y"].to_numpy(), scored["i"].to_numpy()
    r = y.mean() / i.mean() - 1
    a = np.array(
        [1.0, *(newer[c].mean() - m for c, m in zip(index.columns, index.means, strict=True))]
    )
    own = np.var(y - (1 + r) * i, ddof=1) / len(y)
    expected = math.sqrt(own + (1 + r) ** 2 * a @ np.array(index.covariance) @ a) / i.mean()
    assert (found.level, found.level_se) == pytest.approx((r, expected), rel=1e-9)


def test_the_users_an_index_was_fitted_on_are_named_as_such():
    older, _ = _split()
    found = incr.surrogate.check_users(incr.surrogate.fit(older, **FIT), older)
    assert found.reason == "fitted_on_these_users" and found.level is None and not found.weights


def test_fewer_of_the_users_an_index_was_fitted_on_are_not_named_as_such():
    older, _ = _split()
    found = incr.surrogate.check_users(incr.surrogate.fit(older, **FIT), older.head(3000))
    assert found.reason is None and found.level is not None and found.weights


def test_a_scored_column_is_set_against_zero_and_one():
    _, newer = _split()
    found = incr.surrogate.check_users(incr.surrogate.scored("s1", outcome="y"), newer)
    assert [one.column for one in found.weights] == ["(constant)", "s1"]
    assert [one.weight for one in found.weights] == [0.0, 1.0]
    slope, intercept = np.polyfit(newer["s1"].to_numpy(), newer["y"].to_numpy(), 1)
    assert [one.again for one in found.weights] == pytest.approx([intercept, slope], rel=1e-9)
    b, v = _hc2(
        np.column_stack([np.ones(len(newer)), newer["s1"].to_numpy()]), newer["y"].to_numpy()
    )
    assert [one.change for one in found.weights] == pytest.approx([b[0], b[1] - 1.0], rel=1e-9)
    assert [one.change_se for one in found.weights] == pytest.approx(np.sqrt(np.diag(v)), rel=1e-9)
    r = newer["y"].mean() / newer["s1"].mean() - 1
    own = np.var(newer["y"].to_numpy() - (1 + r) * newer["s1"].to_numpy(), ddof=1) / len(newer)
    assert (found.level, found.level_se) == pytest.approx((r, math.sqrt(own) / newer["s1"].mean()))


def test_tenths_rank_users_by_the_index_not_by_the_outcome():
    # The outcome runs against the index, so ranking by outcome would move users between tenths.
    n = 1000
    steps = np.arange(n, dtype=float)
    users = pl.DataFrame({"s1": steps, "y": -steps + 0.3 * np.sin(steps)})
    found = incr.surrogate.check_users(incr.surrogate.scored("s1", outcome="y"), users)
    assert [one.users for one in found.tenths] == [100] * 10
    assert [one.index for one in found.tenths] == pytest.approx([100 * k + 49.5 for k in range(10)])


def test_a_column_constant_among_these_users_keeps_level_and_tenths():
    older, newer = _split()
    index = incr.surrogate.fit(older, **FIT)
    found = incr.surrogate.check_users(index, newer.with_columns(x=pl.lit(1.0)))
    (fitted,) = [one for one in found.weights if one.column == "x"]
    assert (
        fitted.again is None and fitted.change is None and fitted.reason == "constant_among_users"
    )
    assert found.level is not None and found.reason is None
    assert sum(one.users for one in found.tenths) == len(newer)


def test_a_mean_index_of_zero_or_below_gives_no_level_and_says_why():
    _, newer = _split()
    found = incr.surrogate.check_users(
        incr.surrogate.scored("neg", outcome="y"), newer.with_columns(neg=-pl.col("s1"))
    )
    assert found.level is None and found.reason == "nonpositive_index_mean"


def test_a_refit_that_cannot_be_made_keeps_level_and_tenths():
    older, newer = _split()
    index = incr.surrogate.fit(older, **FIT)
    found = incr.surrogate.check_users(index, newer.with_columns(s2=2 * pl.col("s1")))
    assert found.level is not None and found.level_se is not None
    assert sum(one.users for one in found.tenths) == len(newer)
    assert all(one.again is None and one.reason == "refit_refused" for one in found.weights)


def test_too_few_users_to_fit_again_stay_refused():
    older, newer = _split()
    index = incr.surrogate.fit(older, **FIT)
    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.check_users(index, newer.head(1))
    assert refused.value.code == "unusable_model" and refused.value.route == "users=<more users>"


def test_an_index_zero_for_every_user_puts_them_in_one_tenth_and_no_warning():
    _, newer = _split()
    found = incr.surrogate.check_users(
        incr.surrogate.scored("s1", outcome="y"), newer.with_columns(s1=pl.lit(0.0))
    )
    assert found.level is None and found.reason == "nonpositive_index_mean"
    assert [one.users for one in found.tenths] == [len(newer)]


def test_users_with_a_gap_are_left_out_only_when_asked():
    older, newer = _split()
    index = incr.surrogate.fit(older, **FIT)
    gap = newer.with_columns(y=pl.when(pl.int_range(pl.len()) < 25).then(None).otherwise("y"))
    found = incr.surrogate.check_users(index, gap, missing="skip")
    assert (found.left_out, found.users) == (25, len(newer) - 25)
    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.check_users(index, gap)
    assert refused.value.code == "missing_values" and 'missing="skip"' in refused.value.route


@pytest.mark.parametrize(
    ("made", "code", "value", "route"),
    [
        (lambda users: ibis.memtable(users), "unsupported", None, "to_pyarrow"),
        (lambda users: users.drop("s2"), "unknown_column", "s2", "s2"),
    ],
)
def test_users_that_cannot_be_checked_are_refused_as_fit_refuses(made, code, value, route):
    older, newer = _split()
    index = incr.surrogate.fit(older, **FIT)
    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.check_users(index, made(newer))
    assert refused.value.code == code
    assert value is None or refused.value.value == value
    assert route in refused.value.route


def _hc2(x, y):
    """Ordinary least squares with HC2 errors, from the textbook sandwich formula."""
    bread = np.linalg.inv(x.T @ x)
    beta = bread @ x.T @ y
    residual = y - x @ beta
    leverage = np.einsum("ij,jk,ik->i", x, bread, x)
    meat = x.T @ (x * (residual**2 / (1 - leverage))[:, None])
    return beta, bread @ meat @ bread


def test_the_count_of_moved_weights_includes_the_constant():
    older, newer = _split()
    index = incr.surrogate.fit(older, **FIT)
    found = incr.surrogate.check_users(index, newer.with_columns(y=pl.col("y") + 1.0))
    assert "leaves out zero in 1 of 4 numbers, the constant included" in str(found)


def test_a_text_column_of_users_is_asked_for_as_numbers_not_as_0_1_columns():
    older, newer = _split()
    index = incr.surrogate.fit(older, **FIT)
    users = newer.with_columns(
        s2=pl.when(pl.col("s1") > 1).then(pl.lit("hi")).otherwise(pl.lit("lo"))
    )
    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.check_users(index, users)
    assert refused.value.code == "not_numeric" and "as numbers" in refused.value.route
    assert "0/1" not in refused.value.route


def test_the_same_users_in_another_order_are_the_fitted_users_though_a_weight_is_only_rounding():
    # The noise is exactly orthogonal to [1, s1, s2], so the weight of s2 is zero but for rounding.
    rng = np.random.default_rng(9)
    n = 2000
    s1, s2 = rng.gamma(2.0, 1.0, n), rng.normal(0.0, 1.0, n)
    design = np.column_stack([np.ones(n), s1, s2])
    noise = rng.normal(0.0, 1.0, n)
    noise -= design @ np.linalg.lstsq(design, noise, rcond=None)[0]
    history = pl.DataFrame({"y": 3.0 + 2.0 * s1 + noise, "s1": s1, "s2": s2})
    index = incr.surrogate.fit(history, outcome="y", short_term=["s1", "s2"])
    shuffled = history.sample(fraction=1.0, shuffle=True, seed=1)
    assert incr.surrogate.check_users(index, shuffled).reason == "fitted_on_these_users"


def test_a_column_within_rounding_of_one_value_is_constant_among_users():
    older, newer = _split()
    index = incr.surrogate.fit(older, **FIT)
    rounded = (
        pl.when(pl.int_range(pl.len()) % 2 == 0).then(pl.lit(0.1 + 0.2)).otherwise(pl.lit(0.3))
    )
    found = incr.surrogate.check_users(index, newer.with_columns(x=rounded))
    (covariate,) = [one for one in found.weights if one.column == "x"]
    assert covariate.reason == "constant_among_users"


def test_a_refused_refit_keeps_a_constant_column_its_own_reason():
    older, newer = _split()
    index = incr.surrogate.fit(older, **FIT)
    found = incr.surrogate.check_users(
        index, newer.with_columns(s2=2 * pl.col("s1"), x=pl.lit(1.0))
    )
    reasons = {one.column: one.reason for one in found.weights}
    assert reasons["x"] == "constant_among_users"
    assert reasons["s1"] == reasons["s2"] == "refit_refused"


def test_a_users_check_given_a_table_instead_of_an_index_is_refused():
    older, newer = _split()
    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.check_users(newer, older)
    assert refused.value.code == "invalid_option" and refused.value.field == "index"
    assert "incr.surrogate.fit" in refused.value.route


def test_no_users_are_refused_naming_the_columns_the_index_has():
    older, newer = _split()
    index = incr.surrogate.fit(older, **FIT)
    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.check_users(index, newer.head(0))
    assert refused.value.code == "unusable_model" and "for 3 columns" in str(refused.value)


def test_users_whose_index_differs_only_in_rounding_share_a_tenth():
    # Five pairs of users whose index differs by 1e-12: a pair is one rank, so no tenth splits it.
    steps = np.repeat(np.arange(5, dtype=float), 2)
    steps[1::2] += 1e-12
    users = pl.DataFrame({"s1": steps, "y": steps + np.sin(np.arange(10))})
    found = incr.surrogate.check_users(incr.surrogate.scored("s1", outcome="y"), users)
    assert sum(one.users for one in found.tenths) == 10
    assert all(one.users % 2 == 0 for one in found.tenths)


HALF = incr.Randomized(allocation={"c": 1, "t": 1})


@functools.cache
def _past_index():
    return incr.surrogate.fit(past(20_000, seed=5), **FIT)


@pytest.mark.parametrize(
    ("metric", "moved", "null", "end"),
    [
        ({"role": "primary", "better": "higher"}, 0.6, 0.0, "lift_lower"),
        (
            {"role": "guardrail", "better": "higher", "margin_lift": 0.05},
            0.6,
            -0.05,
            "lift_lower",
        ),
        (
            {"role": "guardrail", "better": "higher", "margin_diff": 0.1},
            0.6,
            -0.1,
            "diff_lower",
        ),
        (
            {"role": "guardrail", "better": "lower", "margin_lift": 0.05},
            -0.6,
            0.05,
            "lift_upper",
        ),
    ],
)
def test_the_tipping_gap_is_the_way_from_the_nearer_end_to_the_null(metric, moved, null, end):
    index = _past_index()
    result = incr.analyze(
        experiment(moved=moved),
        metrics=[incr.long_term(index, **metric)],
        design=HALF,
        **ARMS,
    )
    row = result.to_frame(detail="full").row(0, named=True)

    if end.startswith("diff"):
        expected = null - row[end]
    else:
        expected = (1 + null) / (1 + row[end]) - 1
    assert row["tipping_gap"] == pytest.approx(expected, rel=1e-12)


def test_a_row_whose_interval_holds_its_null_has_no_tipping_gap():
    index = _past_index()
    result = incr.analyze(
        experiment(moved=0.0), metrics=[incr.long_term(index)], design=HALF, **ARMS
    )
    assert result.to_frame(detail="full").row(0, named=True)["tipping_gap"] is None


def test_a_null_of_zero_on_a_non_positive_control_tips_on_the_difference():
    from increment import words

    # The outcome and its index sit below zero, so no ratio exists: the gap is on the difference.
    shift = -100.0
    index = incr.surrogate.fit(past(20_000, seed=5).with_columns(y=pl.col("y") + shift), **FIT)
    table = experiment(moved=0.6).with_columns(y=pl.col("y") + shift)
    result = incr.analyze(
        table, metrics=[incr.long_term(index, role="primary", better="higher")], design=HALF, **ARMS
    )
    row = result.to_frame(detail="full").row(0, named=True)

    assert result.rows[0].scale == "diff" and result.rows[0].lift is None
    assert row["diff_lower"] > 0
    assert row["tipping_gap"] == pytest.approx(0.0 - row["diff_lower"], rel=1e-12)
    sentence = words.on_prediction(result.spec, result.decision, result.rows, result.notes)[1]
    shown = float(re.search(r"more than ([0-9.]+) lower than the predicted one", sentence)[1])
    assert shown == pytest.approx(abs(row["tipping_gap"]), rel=0.05)
    assert "unless the outcome's difference" in sentence


def test_the_tipping_gap_from_a_summary_is_the_one_from_the_table():
    index = _past_index()
    metric = incr.long_term(index, role="primary", better="higher")
    table = experiment(moved=0.6)

    direct = incr.analyze(table, metrics=[metric], design=HALF, **ARMS)
    summary = incr.summarize(table, metrics=[metric], design=HALF, **ARMS)
    expected = direct.to_frame(detail="full").row(0, named=True)["tipping_gap"]
    found = incr.analyze(summary).to_frame(detail="full").row(0, named=True)["tipping_gap"]
    assert found == pytest.approx(expected, rel=1e-9)


@pytest.mark.integration
def test_the_tipping_gap_from_a_warehouse_is_the_one_from_the_table():
    index = _past_index()
    metric = incr.long_term(index, role="primary", better="higher")
    table = experiment(moved=0.6)

    direct = incr.analyze(table, metrics=[metric], design=HALF, **ARMS)
    warehouse = incr.analyze(duckdb(table), metrics=[metric], design=HALF, **ARMS)
    expected = direct.to_frame(detail="full").row(0, named=True)["tipping_gap"]
    found = warehouse.to_frame(detail="full").row(0, named=True)["tipping_gap"]
    assert found == pytest.approx(expected, rel=1e-9)


def test_each_look_has_the_tipping_gap_from_its_own_lift_lower():
    index = _past_index()
    metric = incr.long_term(index, role="primary", better="higher")
    table = experiment(moved=0.6).with_columns(user=pl.int_range(6000), exposed=pl.int_range(6000))
    gaps = []
    for size in (2_000, 4_000, 6_000):  # each look reads the arrivals so far
        row = incr.analyze(table.head(size), metrics=[metric], **PLAN).rows[0]
        if row.lift_lower > 0:
            gaps.append((row.extra["tipping_gap"], 1 / (1 + row.lift_lower) - 1))
        else:
            assert row.extra["tipping_gap"] is None
    assert gaps
    for found, expected in gaps:
        assert found == pytest.approx(expected, rel=1e-12)


def test_a_row_without_a_role_has_the_tipping_gap_column():
    index = _past_index()
    result = incr.analyze(
        experiment(moved=0.6), metrics=[incr.long_term(index)], design=HALF, **ARMS
    )
    assert "tipping_gap" in result.to_frame(detail="full").columns


def test_a_group_of_residuals_counts_by_its_mean():
    from increment.surrogate import slope

    # One group of two residuals with equal variance: Q(t) = mean(r^2 / (1 + t)) = 2 / (1 + t).
    value = slope.spread_mean([1.0, 3.0], [1.0, 1.0], [0, 0], 3.0)
    expected = integrate.quad(lambda t: stats.chi2.cdf(2.0 / (1.0 + t), 3.0), 0.0, np.inf)[0]
    assert value == pytest.approx(expected, rel=1e-8)


def test_a_new_experiment_s_gap_is_ranged_with_the_mean_of_the_spread_s_distribution():
    from increment.surrogate import slope
    from increment.surrogate.record import ExperimentGap, IndexCheck

    gaps = np.array([0.01, -0.02, 0.03, 0.00])
    v = 0.01**2
    ss = float(((gaps - gaps.mean()) ** 2).sum())
    spread2 = ss * stats.chi2.cdf(ss / v, 1) - v * stats.chi2.cdf(ss / v, 3)
    half = stats.t.isf(0.025, 3) * math.sqrt(ss / 12 + spread2)
    ends = (gaps.mean() - half, gaps.mean() + half)

    assert ends == pytest.approx((-0.110115, 0.120115), abs=1e-6)
    spread = slope.spread_mean((gaps - gaps.mean()) ** 2, np.full(4, v), np.arange(4), 3)
    assert spread == pytest.approx(spread2, rel=1e-8)

    experiments = tuple(
        ExperimentGap(f"e{k}", 1, 1000, 1000, float(gap), 0.01, None, None, None, None)
        for k, gap in enumerate(gaps)
    )
    check = IndexCheck(
        outcome="y",
        columns=("s1", "s2"),
        constant=0.0,
        weights=(1.0, 0.0),
        alpha=0.05,
        better=None,
        arms=(),
        experiments=experiments,
    )
    assert check.new_gap("diff") == pytest.approx(ends, rel=1e-8)


def test_identical_gaps_give_a_normal_allowance_not_a_point():
    from increment.surrogate.record import ExperimentGap, IndexCheck

    v = 0.01**2
    experiments = tuple(
        ExperimentGap(f"e{k}", 1, 1000, 1000, 0.01, 0.01, None, None, None, None) for k in range(4)
    )
    check = IndexCheck(
        outcome="y",
        columns=("s1", "s2"),
        constant=0.0,
        weights=(1.0, 0.0),
        alpha=0.05,
        better=None,
        arms=(),
        experiments=experiments,
    )
    half = stats.norm.isf(0.025) * math.sqrt(v / 4)
    assert check.new_gap("diff") == pytest.approx((0.01 - half, 0.01 + half), rel=1e-8)


def _allowance(text):
    found = re.search(r"between ([0-9.]+)% (lower|higher) and ([0-9.]+)% (lower|higher)", text)
    sign = {"lower": -1.0, "higher": 1.0}
    return (
        sign[found[2]] * float(found[1]) / 100,
        sign[found[4]] * float(found[3]) / 100,
    )


def test_the_printed_gap_of_a_check_is_named_only_with_a_prediction():
    check = checked_world()
    history = world(-4, n=20000).filter(pl.col("arm") == "c")
    index = incr.surrogate.fit(history, **FIT).with_check(check)
    table = experiment(moved=0.6)

    bare = str(incr.analyze(table, metrics=[incr.long_term(index)], design=HALF, **ARMS))
    assert re.search(r"between [0-9.]+% (lower|higher) and", bare) is None

    primary = incr.long_term(index, role="primary", better="higher")
    named = str(incr.analyze(table, metrics=[primary], design=HALF, **ARMS))
    assert _allowance(named) == pytest.approx(check.new_gap("lift"), rel=0.06)


@pytest.mark.parametrize("scale", [0.2, 1.0, 20.0], ids=["close", "brief", "wide"])
@pytest.mark.parametrize("se", [1e-5, 1e-3, 1e-2, 1e3])
def test_the_spread_mean_is_the_closed_form_at_any_size_of_error(se, scale):
    from increment.surrogate import slope

    # Four equal errors; the brief's gaps are its pattern at a standard error of 0.01.
    gaps = scale * se * np.array([1.0, -2.0, 3.0, 0.0])
    v = se * se
    ss = float(((gaps - gaps.mean()) ** 2).sum())
    expected = ss * stats.chi2.cdf(ss / v, 1) - v * stats.chi2.cdf(ss / v, 3)
    spread = slope.spread_mean((gaps - gaps.mean()) ** 2, np.full(4, v), np.arange(4), 3)
    assert spread == pytest.approx(expected, rel=1e-6)


def test_the_spread_mean_is_zero_when_no_residual_is_above_zero():
    from increment.surrogate import slope

    assert slope.spread_mean(np.zeros(4), np.full(4, 1e-4), np.arange(4), 3) == 0.0


def test_the_diff_clause_counts_the_experiments_its_range_rests_on():
    from increment import words

    # Five experiments carry a difference; the one whose control mean is below zero has no lift.
    index = incr.surrogate.fit(world(-4, n=20000).filter(pl.col("arm") == "c"), **FIT)
    named = {f"e{k}": world(k) for k in range(5)}
    named["e4"] = named["e4"].with_columns(
        y=pl.when(pl.col("arm") == "c").then(pl.col("y") - 100.0).otherwise(pl.col("y"))
    )
    check = incr.surrogate.check(index, named, **ARMS)
    metric = incr.long_term(index.with_check(check), role="primary", better="higher")
    result = incr.analyze(experiment(moved=0.6), metrics=[metric], design=HALF, **ARMS)
    found = note(result, "checked")

    assert found.details["experiments"] == 4 and found.details["experiments_diff"] == 5
    assert found.details["new_gap_diff"] is not None
    assert "allowing for what 5 past experiments" in words._past(found.metric, [found], "diff")


@pytest.mark.parametrize(
    ("share", "scale", "printed"),
    [
        (1.2, "lift", "120%"),
        (15.0, "lift", "1500%"),
        (0.0004, "lift", "0.04%"),
        (-0.0029, "lift", "0.29%"),
        (0.00004, "diff", "0.00004"),
        (0.0123, "diff", "0.012"),
        (1500.0, "diff", "1500"),
    ],
)
def test_a_printed_gap_has_two_digits_in_fixed_notation(share, scale, printed):
    from increment import words

    assert words._size(share, scale) == printed


def test_one_past_experiment_is_named_in_the_singular():
    from increment import words
    from increment.cells import Note

    one = Note(
        "checked",
        "",
        "y",
        details={
            "experiments": 1,
            "experiments_diff": 1,
            "new_gap_lift": None,
            "new_gap_diff": None,
        },
    )
    assert words._past("y", [one], "diff") == (
        "one past experiment is too few to show how large the gap has been"
    )


def test_the_prediction_sentence_gives_the_allowance_and_its_past_count():
    from increment import words

    check = checked_world()
    index = incr.surrogate.fit(world(-4, n=20000).filter(pl.col("arm") == "c"), **FIT)
    metric = incr.long_term(index.with_check(check), role="primary", better="higher")
    result = incr.analyze(experiment(moved=0.6), metrics=[metric], design=HALF, **ARMS)
    sentence = words.on_prediction(result.spec, result.decision, result.rows, result.notes)[1]

    assert int(re.search(r"allowing for what (\d+) past experiments", sentence)[1]) == 12
    assert _allowance(sentence) == pytest.approx(check.new_gap("lift"), rel=0.06)


def test_each_treatment_arm_has_its_own_prediction_sentence_naming_it():
    from increment import words

    table = experiment(moved=0.6)
    arm = np.where(np.arange(table.height) % 4 == 3, "u", table["arm"].to_numpy())
    table = table.with_columns(arm=pl.Series(arm))
    design = incr.Randomized(allocation={"c": 2, "t": 1, "u": 1})
    metric = incr.long_term(_past_index(), role="primary", better="higher")
    result = incr.analyze(table, metrics=[metric], design=design, **ARMS)
    sentences = words.on_prediction(result.spec, result.decision, result.rows, result.notes)

    for arm_name in ("t", "u"):
        named = [one for one in sentences if one.startswith(f"For {arm_name}, ")]
        assert len(named) == 1


def test_a_saved_result_with_four_checked_experiments_loads_equal(tmp_path):
    index = _past_index()
    check = incr.surrogate.check(index, {f"e{k}": world(k) for k in range(4)}, **ARMS)
    metric = incr.long_term(index.with_check(check), role="primary", better="higher")
    result = incr.analyze(experiment(moved=0.6), metrics=[metric], design=HALF, **ARMS)

    result.save(tmp_path / "checked.json")
    assert incr.load(tmp_path / "checked.json") == result
