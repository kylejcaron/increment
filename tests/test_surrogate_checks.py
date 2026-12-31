import math
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

import increment as incr
from increment.surrogate.record import LevelGap
from tests.surrogate_support import ARMS, FIT, PLAN, duckdb, experiment, past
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
        arm=pl.when(pl.int_range(pl.len()) < 300).then(pl.lit("z")).otherwise(pl.col("arm")),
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
    assert f"({trend.lower:+.3g} to {trend.upper:+.3g})" in str(checked)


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
