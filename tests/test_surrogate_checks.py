import math

import numpy as np
import polars as pl
import pytest

import increment as incr
from tests.surrogate_support import ARMS, FIT, PLAN, duckdb, experiment, past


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
