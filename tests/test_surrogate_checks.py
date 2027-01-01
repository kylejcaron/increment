import functools
import math
import re
from dataclasses import replace

import ibis
import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from scipy import stats

import increment as incr
from increment import words
from increment.surrogate import slope
from increment.surrogate.record import ExperimentGap, IndexCheck, TenthGap
from tests.surrogate_support import (
    ARMS,
    FIT,
    PLAN,
    checked_world,
    duckdb,
    experiment,
    past,
    world,
)
from tests.warehouse_support import connect


def _full(data, metric, **given):
    """The first row of the metric's result, in full detail."""
    result = incr.analyze(data, metrics=[metric], **ARMS, **given)
    return result.to_frame(detail="full").row(0, named=True)


def _shifted():
    return experiment(4_000, seed=6, moved=0.6).with_columns(x=pl.col("x") + 0.2)


def test_the_joint_shift_is_the_formula_with_the_chance_part_taken_off():
    # 3 columns, 2,000 in control, one moved by 0.2 of its spread: D2 is about 0.04, of which chance
    # (3/2000 + 3/20000) would add 4% if it were left in
    metric, columns = incr.long_term(_past_index()), ["s1", "s2", "x"]
    old = past(20_000, seed=5).select(columns).to_numpy()
    control = _shifted().filter(pl.col("arm") == "c").select(columns).to_numpy()
    delta = control.mean(axis=0) - old.mean(axis=0)
    solved = np.linalg.solve(
        np.cov(old, rowvar=False), np.column_stack([delta, np.cov(control, rowvar=False)])
    )
    d2 = delta @ solved[:, 0] - np.trace(solved[:, 1:]) / len(control) - len(columns) / len(old)
    assert d2 > 0.02
    assert _full(_shifted(), metric)["inputs_shift"] == pytest.approx(math.sqrt(d2), rel=1e-9)
    # Users like the past ones differ by less than chance gives.
    assert _full(experiment(4_000, seed=6, moved=0.0), metric)["inputs_shift"] == 0.0


@pytest.mark.integration
def test_the_shift_and_the_tipping_gap_are_the_same_from_every_way_in():
    index, table = _past_index(), _shifted()
    metric = incr.long_term(index, role="primary", better="higher")
    names = ["inputs_shift", "tipping_gap"]
    row = _full(table, metric, design=HALF)
    want = [row[name] for name in names]
    assert None not in want
    for data in (incr.summarize(table, metrics=[metric], design=HALF, **ARMS), duckdb(table)):
        row = _full(data, metric, design=HALF)
        assert [row[name] for name in names] == pytest.approx(want, rel=1e-9)
    # The same users at a look: the table carries the arrival order that the look reads.
    arrived = table.with_columns(user=pl.int_range(len(table)), exposed=pl.int_range(len(table)))
    at_look = incr.analyze(arrived, metrics=[metric], **PLAN).rows[0].extra["inputs_shift"]
    shift = incr.surrogate.check(index, {"a": table}, **ARMS).experiments[0].shift
    assert [at_look, shift] == pytest.approx([want[0]] * 2, rel=1e-9)


def test_a_segment_is_measured_against_its_own_control():
    metric = incr.long_term(_past_index())
    rows = incr.analyze(_shifted(), metrics=[metric], by="place", **ARMS).rows
    (north,) = [row.extra["inputs_shift"] for row in rows if row.segment == "north"]
    alone = _full(_shifted().filter(pl.col("place") == "north"), metric)["inputs_shift"]
    assert north == pytest.approx(alone, rel=1e-9)


def test_a_scored_index_has_no_joint_shift():
    assert _full(_shifted(), incr.long_term(SCORED))["inputs_shift"] is None


SCORED = incr.surrogate.scored("s1", outcome="y")


def _offset(n, seed, buyers=-4.0):
    """Non-buyers gain 1.0 outside the index in treatment and buyers lose 4.0: 0.8 * 1 - 0.2 * 4 = 0."""
    rng = np.random.default_rng(seed)
    treated, bought = rng.random(n) < 0.5, rng.random(n) < 0.2
    s1 = bought * rng.gamma(2.0, 25.0, n)
    noise = rng.normal(0, 1, n)  # y - s1 has spread 1
    y = 5.0 + s1 + noise + treated * np.where(bought, buyers, 1.0)
    columns = {"user": np.arange(n), "arm": np.where(treated, "t", "c"), "s1": s1, "y": y}
    return pl.DataFrame(columns)


def _tenths(table, index=SCORED, **given):
    check = incr.surrogate.check(index, {"a": table}, **{**ARMS, **given})
    return check.to_frame(of="tenths", backend="polars")


def _adds_up(check):
    """The tenths hold the experiment's users and add up to its difference, with no tenth left out."""
    tenths, whole = check.to_frame(of="tenths", backend="polars"), check.experiments[0]
    assert tenths["gap"].null_count() == 0  # each tenth has both arms
    assert (tenths["n_control"].sum(), tenths["n_treatment"].sum()) == (
        whole.n_control,
        whole.n_treatment,
    )
    treatment = np.average(tenths["control_gap"] + tenths["gap"], weights=tenths["n_treatment"])
    control = np.average(tenths["control_gap"], weights=tenths["n_control"])
    assert treatment - control == pytest.approx(whole.diff, rel=1e-9)


def test_a_gap_that_cancels_on_average_shows_by_tenth():
    check = incr.surrogate.check(SCORED, {"a": _offset(40_000, 1)}, **ARMS)
    assert abs(check.experiments[0].diff) < 3 * check.experiments[0].diff_se  # the average hides it
    tenths = check.to_frame(of="tenths", backend="polars")
    tenths = tenths.with_columns(users=pl.col("n_control") + pl.col("n_treatment"))
    low, high = tenths.filter(pl.col("index") == 0.0), tenths.filter(pl.col("index") > 0.0)
    assert low["users"].sum() == pytest.approx(0.8 * 40_000, rel=0.02) and len(low) == 1
    assert low["gap"][0] == pytest.approx(1.0, abs=4 * low["gap_se"][0])
    assert np.average(high["gap"], weights=high["users"]) == pytest.approx(-4.0, abs=0.3)
    assert check.uneven() == (1, 1)
    assert check.trend().experiments == 1 and check.trend().mean is None  # pooled from three on


def test_one_gap_in_every_tenth_is_no_uneven_gap():
    check = incr.surrogate.check(SCORED, {"a": _offset(40_000, 3, buyers=1.0)}, **ARMS)
    assert abs(check.experiments[0].diff) > 5 * check.experiments[0].diff_se
    assert check.uneven() == (0, 1)


@pytest.mark.integration
def test_users_of_one_index_share_a_tenth_in_any_order():
    # Non-buyers' index is 0.3 or 1e-12 more, as sums in another order can be: they are one rank.
    near = 0.3 + 1e-12 * (pl.col("user") % 2)
    table = _offset(20_000, 2).with_columns(s1=pl.when(pl.col("s1") > 0).then("s1").otherwise(near))
    tenths = _tenths(table)
    assert (tenths["n_control"] + tenths["n_treatment"]).max() > 15_000
    assert_frame_equal(_tenths(table.sample(fraction=1.0, shuffle=True, seed=5)), tenths)
    assert_frame_equal(_tenths(duckdb(table), unit="user"), tenths, check_exact=False)


FEW = pl.int_range(pl.len())


@pytest.mark.parametrize(
    ("changes", "given"),
    [
        ({"exposed": pl.when(FEW % 3 > 0).then(pl.lit("d1"))}, {"exposed": "exposed"}),
        # two treatment arms, added up in each tenth
        (
            {
                "arm": pl.when((FEW % 3 > 0) | (pl.col("arm") == "c"))
                .then("arm")
                .otherwise(pl.lit("u"))
            },
            {},
        ),
        (  # a gap, and an arm of one user, who has no estimate
            {
                "arm": pl.when(FEW == 200).then(pl.lit("z")).otherwise("arm"),
                "y": pl.when(FEW >= 200).then("y"),
            },
            {"missing": "skip"},
        ),
    ],
)
def test_the_tenths_count_the_users_the_whole_reading_counts(changes, given):
    table = _offset(40_000, 1).with_columns(**changes)
    _adds_up(incr.surrogate.check(SCORED, {"a": table}, **given, **ARMS))


def test_a_fitted_index_has_tenths_that_add_up_as_the_scored_one_does():
    table = experiment(4_000, seed=6, moved=0.0)
    _adds_up(incr.surrogate.check(_past_index(), {"a": table}, **ARMS))


def test_a_tenth_with_one_arm_keeps_its_users_and_no_gap():
    check = incr.surrogate.check(SCORED, {"a": _offset(20_000, 2)}, **ARMS)
    (one,) = [tenth for tenth in check.tenths if tenth.gap is None]
    assert (one.n_control, one.n_treatment) == (0, 3) and one.reason is not None
    kept = [tenth for tenth in check.tenths if tenth.gap is not None]
    assert check.uneven() == replace(check, tenths=kept).uneven()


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
    _adds_up(check)


@pytest.mark.integration
@pytest.mark.parametrize(("arm", "control"), [(pl.Float64, "0"), (pl.Boolean, "false")])
def test_arms_stored_as_numbers_or_booleans_are_read_by_their_labels(arm, control):
    table = _offset(20_000, 2).with_columns(arm=pl.col("arm").eq("t").cast(arm))
    want = _tenths(table, control=control)
    got = _tenths(duckdb(table), unit="user", control=control)
    assert len(want) > 0
    assert_frame_equal(got, want, check_exact=False)


@pytest.mark.integration
def test_a_table_with_a_column_named_like_a_tenth_keeps_its_tenths():
    table = _offset(20_000, 2)
    housed = duckdb(table).mutate(**{"(TENTH)": ibis._.user})  # PostgreSQL loads no such name
    assert_frame_equal(_tenths(housed, unit="user"), _tenths(table), check_exact=False)


@pytest.mark.parametrize("sd", [0.0, 1.0])
def test_a_tenth_gap_is_the_difference_of_its_arms_means_with_welch_error(sd):
    # Non-buyers have index 0, so their tenth is the outcome itself: treatment has sd 2, control 1,
    # or neither has any, and then the gap has no error.
    rng = np.random.default_rng(7)
    n = 4000
    treated, bought = np.arange(n) % 2 == 1, np.arange(n) >= 2000
    s1 = np.where(bought, rng.gamma(2.0, 25.0, n), 0.0)
    noise = rng.normal(0.0, 1.0, n) * np.where(treated, 2.0, 1.0)
    y = np.where(bought, s1 + noise, sd * noise + 0.5 * treated)
    tenths = _tenths(pl.DataFrame({"arm": np.where(treated, "t", "c"), "s1": s1, "y": y}))
    tenth = tenths.filter(pl.col("index") == 0.0).row(0, named=True)
    t, c = y[~bought & treated], y[~bought & ~treated]
    se = math.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c))
    assert (tenth["n_control"], tenth["n_treatment"]) == (1000, 1000)
    assert tenth["gap"] == pytest.approx(t.mean() - c.mean(), rel=1e-9)
    assert tenth["gap_se"] == (pytest.approx(se, rel=1e-9) if sd else None)
    assert (tenth["reason"] is None) is (sd > 0.0)


def test_the_trend_weights_each_tenth_by_its_precision_and_pools_its_error():
    named = {f"e{seed}": _offset(40_000, seed) for seed in (1, 2, 3)}
    check = incr.surrogate.check(SCORED, named, **ARMS)
    assert check.trend().experiments == 3 and check.trend().upper < 0  # buyers have the high index
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([0.2, -0.1, 0.3, -0.4])
    se = np.array([0.1, 0.2, 0.4, 0.05])
    tenths = [
        TenthGap(name, tenth, 50, 50, float(x[tenth]), 0.0, y[tenth], se[tenth], None)
        for name in named
        for tenth in range(4)
    ]
    trend = replace(check, tenths=tenths).trend()
    w = 1 / se**2
    xbar, ybar = np.average(x, weights=w), np.average(y, weights=w)
    sxx = np.sum(w * (x - xbar) ** 2)
    slope = np.sum(w * (x - xbar) * (y - ybar)) / sxx
    half = stats.norm.ppf(1 - check.alpha / 2) * sxx**-0.5 / math.sqrt(3)
    assert trend.mean == pytest.approx(slope, rel=1e-9)
    assert (trend.lower, trend.upper) == pytest.approx((slope - half, slope + half), rel=1e-6)


def test_checks_of_two_sets_of_experiments_hold_the_tenths_of_both():
    one, two = (
        incr.surrogate.check(SCORED, {name: _offset(20_000, seed)}, **ARMS)
        for name, seed in (("a", 1), ("b", 2))
    )
    assert (one + two).tenths == one.tenths + two.tenths


# statsmodels: OLS(y ~ (s1 + s2 + x) * newer).fit(cov_type="HC2") on the stacked 8,000 rows,
# past(8000)[:4000] older and [4000:] newer. The interaction terms are the changes and their errors.
CHANGES = (0.1205821823658542, -0.011090297299692575, 0.09742209057703627, -0.031244533005376676)
ERRORS = (0.15936805732263723, 0.09388729890121764, 0.16280406526692184, 0.07740706939781027)


@functools.cache
def _split():
    """An index fitted on the older users, those users, and the newer ones."""
    older, newer = past(8000)[:4000], past(8000)[4000:]
    return incr.surrogate.fit(older, **FIT), older, newer


def _checked(**changes):
    index, _, newer = _split()
    return incr.surrogate.check_users(index, newer.with_columns(**changes))


def test_each_weight_fitted_again_is_set_beside_the_index_s():
    found = _checked()
    assert [one.column for one in found.weights] == ["(constant)", "s1", "s2", "x"]
    assert [one.change for one in found.weights] == pytest.approx(CHANGES, rel=1e-9)
    assert [one.change_se for one in found.weights] == pytest.approx(ERRORS, rel=1e-9)
    z = 1.959963984540054  # the normal's 97.5% point
    for change, error in zip(CHANGES, ERRORS, strict=True):
        assert f"{change - z * error:+.3g} to {change + z * error:+.3g}" in str(found)
    moved = _checked(y=pl.col("y") + 1.0)
    assert "leaves out zero in 1 of 4 numbers, the constant included" in str(moved)


def test_the_level_s_error_holds_the_weights_own():
    index, _, newer = _split()
    found = _checked()
    y, i = newer["y"].to_numpy(), index.score(newer, name="i")["i"].to_numpy()
    r = y.mean() / i.mean() - 1
    a = np.array(
        [1.0, *(newer[c].mean() - m for c, m in zip(index.columns, index.means, strict=True))]
    )
    own = np.var(y - (1 + r) * i, ddof=1) / len(y)
    expected = math.sqrt(own + (1 + r) ** 2 * a @ np.array(index.covariance) @ a) / i.mean()
    assert (found.level, found.level_se) == pytest.approx((r, expected), rel=1e-9)


def test_only_exactly_the_users_an_index_was_fitted_on_are_named_as_such():
    # The noise is exactly orthogonal to [1, s1, s2], so the weight of s2 is zero but for rounding.
    rng = np.random.default_rng(9)
    n = 2000
    s1, s2 = rng.gamma(2.0, 1.0, n), rng.normal(0.0, 1.0, n)
    design = np.column_stack([np.ones(n), s1, s2])
    noise = rng.normal(0.0, 1.0, n)
    noise -= design @ np.linalg.lstsq(design, noise, rcond=None)[0]
    history = pl.DataFrame({"y": 3.0 + 2.0 * s1 + noise, "s1": s1, "s2": s2})
    index = incr.surrogate.fit(history, outcome="y", short_term=["s1", "s2"])
    found = incr.surrogate.check_users(index, history.sample(fraction=1.0, shuffle=True, seed=1))
    assert found.reason == "fitted_on_these_users" and found.level is None and not found.weights
    fewer = incr.surrogate.check_users(index, history.head(1500))
    assert fewer.reason is None and fewer.level is not None and fewer.weights


def test_a_scored_column_is_set_against_zero_and_one():
    _, _, newer = _split()
    found = incr.surrogate.check_users(SCORED, newer)
    again = incr.surrogate.fit(newer, outcome="y", short_term=["s1"]).to_frame()
    assert [one.weight for one in found.weights] == [0.0, 1.0]
    assert [one.again for one in found.weights] == pytest.approx([*again["weight"]], rel=1e-9)
    assert [one.change_se for one in found.weights] == pytest.approx([*again["se"]], rel=1e-9)
    r = newer["y"].mean() / newer["s1"].mean() - 1
    own = np.var(newer["y"].to_numpy() - (1 + r) * newer["s1"].to_numpy(), ddof=1) / len(newer)
    assert (found.level, found.level_se) == pytest.approx((r, math.sqrt(own) / newer["s1"].mean()))


def test_tenths_rank_users_by_the_index_not_by_the_outcome():
    # The outcome runs against the index, so ranking by outcome would move users between tenths.
    steps = np.arange(1000.0)
    users = pl.DataFrame({"s1": steps, "y": -steps + 0.3 * np.sin(steps)})
    found = incr.surrogate.check_users(SCORED, users)
    assert [one.users for one in found.tenths] == [100] * 10
    assert [one.index for one in found.tenths] == pytest.approx([100 * k + 49.5 for k in range(10)])


def test_users_whose_index_differs_only_in_rounding_share_a_tenth():
    # Five pairs of users whose index differs by 1e-12: a pair is one rank, so no tenth splits it.
    steps = np.repeat(np.arange(5, dtype=float), 2)
    steps[1::2] += 1e-12
    users = pl.DataFrame({"s1": steps, "y": steps + np.sin(np.arange(10))})
    found = incr.surrogate.check_users(SCORED, users)
    assert [one.users for one in found.tenths] == [2] * 5


NOISY = pl.when(pl.int_range(pl.len()) % 2 == 0).then(0.1 + 0.2).otherwise(0.3)  # one value


@pytest.mark.parametrize(
    ("changes", "constant", "refused"),
    [
        ({"x": NOISY}, ["(constant)", "x"], []),
        ({"s2": 2 * pl.col("s1")}, [], ["(constant)", "s1", "s2", "x"]),
        ({"s2": 2 * pl.col("s1"), "x": pl.lit(1.0)}, ["x"], ["(constant)", "s1", "s2"]),
    ],
)
def test_weights_that_cannot_be_fitted_again_keep_level_and_tenths(changes, constant, refused):
    found = _checked(**changes)
    assert found.level is not None and found.level_se is not None and found.reason is None
    assert sum(one.users for one in found.tenths) == 4000
    for one in found.weights:
        why = {**dict.fromkeys(constant, "constant_among_users")} | dict.fromkeys(
            refused, "refit_refused"
        )
        assert one.reason == why.get(one.column)
        assert (one.again is None) is (one.change is None) is (one.column in why)


@pytest.mark.parametrize("by", [-1.0, 0.0])
def test_a_mean_index_of_zero_or_below_gives_no_level_and_says_why(by):
    _, _, newer = _split()
    found = incr.surrogate.check_users(SCORED, newer.with_columns(s1=by * pl.col("s1")))
    assert found.level is None and found.reason == "nonpositive_index_mean"
    assert len(found.tenths) == (10 if by else 1)  # an index of zero for all is one tenth


def test_users_with_a_gap_are_left_out_only_when_asked():
    index, _, newer = _split()
    gap = newer.with_columns(y=pl.when(pl.int_range(pl.len()) >= 25).then("y"))
    found = incr.surrogate.check_users(index, gap, missing="skip")
    assert (found.left_out, found.users) == (25, len(newer) - 25)
    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.check_users(index, gap)
    assert refused.value.code == "missing_values" and 'missing="skip"' in refused.value.route


@pytest.mark.parametrize(
    ("made", "code", "route"),
    [
        (ibis.memtable, "unsupported", "users=<the table>.to_pyarrow()"),
        (lambda users: users.drop("s2"), "unknown_column", "users=<the table with a column 's2'>"),
        (
            lambda users: users.with_columns(s2=pl.lit("hi")),
            "not_numeric",
            "users=<the table with 's2' as numbers>",
        ),
        (lambda users: users.head(1), "unusable_model", "users=<more users>"),
        (lambda users: users.head(0), "unusable_model", "users=<more users>"),
    ],
)
def test_users_that_cannot_be_checked_are_refused_as_fit_refuses(made, code, route):
    index, _, newer = _split()
    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.check_users(index, made(newer))
    assert (refused.value.code, refused.value.route) == (code, route)


def test_a_users_check_given_a_table_instead_of_an_index_is_refused():
    _, older, newer = _split()
    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.check_users(newer, older)
    assert refused.value.code == "invalid_option" and refused.value.field == "index"


HALF = incr.Randomized(allocation={"c": 1, "t": 1})


@functools.cache
def _past_index():
    return incr.surrogate.fit(past(20_000, seed=5), **FIT)


@pytest.mark.parametrize(
    ("metric", "moved", "null", "end"),
    [
        ({}, 0.6, 0.0, "lift_lower"),
        ({}, 0.0, 0.0, None),  # the interval holds the null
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
    metrics = [incr.long_term(_past_index(), **metric)]
    result = incr.analyze(experiment(moved=moved), metrics=metrics, design=HALF, **ARMS)
    row = result.to_frame(detail="full").row(0, named=True)
    expected = None
    if end:
        ratio = (1 + null) / (1 + row[end]) - 1
        expected = pytest.approx(ratio if end.startswith("lift") else null - row[end], rel=1e-12)
    assert row["tipping_gap"] == expected


def test_a_null_of_zero_on_a_non_positive_control_tips_on_the_difference():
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
    sentence = words.on_prediction(result)[1]
    shown = float(re.search(r"more than ([0-9.]+) lower than the predicted one", sentence)[1])
    assert shown == pytest.approx(abs(row["tipping_gap"]), rel=0.05)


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


def _check_of(gaps):
    """A check of experiments with these gaps of the differences, each with an error of 0.01."""
    rows = [ExperimentGap(f"e{k}", 1, 9, 9, gap, 0.01, *[None] * 4) for k, gap in enumerate(gaps)]
    return IndexCheck("y", ("s1",), 0.0, (1.0,), 0.05, None, (), tuple(rows))


def test_a_new_experiment_s_gap_is_ranged_with_the_mean_of_the_spread_s_distribution():
    gaps = np.array([0.01, -0.02, 0.03, 0.00])
    v = 0.01**2
    ss = float(((gaps - gaps.mean()) ** 2).sum())
    spread2 = ss * stats.chi2.cdf(ss / v, 1) - v * stats.chi2.cdf(ss / v, 3)
    half = stats.t.isf(0.025, 3) * math.sqrt(ss / 12 + spread2)
    ends = (gaps.mean() - half, gaps.mean() + half)
    assert ends == pytest.approx((-0.110115, 0.120115), abs=1e-6)
    assert _check_of(gaps).new_gap("diff") == pytest.approx(ends, rel=1e-8)
    assert _check_of(gaps[:3]).new_gap("diff") is None


def test_identical_gaps_give_a_normal_allowance_not_a_point():
    half = stats.norm.isf(0.025) * 0.01 / 2
    assert _check_of([0.01] * 4).new_gap("diff") == pytest.approx((0.01 - half, 0.01 + half))


def test_the_printed_gap_of_a_check_is_named_only_with_a_prediction():
    check = checked_world()
    history = world(-4, n=20000).filter(pl.col("arm") == "c")
    index = incr.surrogate.fit(history, **FIT).with_check(check)

    def shown(**role):
        metric = incr.long_term(index, **role)
        return str(incr.analyze(experiment(moved=0.6), metrics=[metric], design=HALF, **ARMS))

    assert "a new experiment's ratio lies between" not in shown()
    ends = r"for what 12 past .* between ([0-9.]+)% (lower|higher) and ([0-9.]+)% (lower|higher)"
    low, way, high, other = re.search(ends, shown(role="primary", better="higher")).groups()
    signed = [
        float(end) / {"lower": -100, "higher": 100}[to] for end, to in ((low, way), (high, other))
    ]
    assert signed == pytest.approx(check.new_gap("lift"), rel=0.06)


@pytest.mark.parametrize("scale", [0.2, 1.0, 20.0], ids=["close", "brief", "wide"])
@pytest.mark.parametrize("se", [1e-5, 1e-3, 1e-2, 1e3])
def test_the_spread_mean_is_the_closed_form_at_any_size_of_error(se, scale):
    # Four equal errors; the brief's gaps are its pattern at a standard error of 0.01.
    gaps = scale * se * np.array([1.0, -2.0, 3.0, 0.0])
    v = se * se
    ss = float(((gaps - gaps.mean()) ** 2).sum())
    expected = ss * stats.chi2.cdf(ss / v, 1) - v * stats.chi2.cdf(ss / v, 3)
    spread = slope.spread_mean((gaps - gaps.mean()) ** 2, np.full(4, v), 3)
    assert spread == pytest.approx(expected, rel=1e-6)


def test_the_diff_clause_counts_the_experiments_its_range_rests_on():
    # Five experiments carry a difference; the one whose control mean is below zero has no lift.
    below = pl.when(pl.col("arm") == "c").then(pl.col("y") - 100.0).otherwise("y")
    named = {f"e{k}": world(k) for k in range(4)} | {"e4": world(4).with_columns(y=below)}
    index = _past_index().with_check(incr.surrogate.check(_past_index(), named, **ARMS))
    (found,) = index.notes("y")
    assert found.details["experiments"] == 4 and found.details["experiments_diff"] == 5
    assert "allowing for what 5 past experiments" in words._past("y", [found], "diff", -1.0)
    # With a gap on the other scale only, it does not say that there is none at all.
    other = replace(found, details={**found.details, "experiments": 0})
    assert words._past("y", [other], "lift", -1.0) != words._past("y", [], "lift", -1.0)


@pytest.mark.parametrize(
    ("share", "scale", "printed"),
    [
        (15.0, "lift", "1500% higher"),
        (-0.0029, "lift", "0.29% lower"),
        (0.00004, "diff", "0.00004 higher"),
        (0.0123, "diff", "0.012 higher"),
    ],
)
def test_a_printed_gap_has_two_digits_in_fixed_notation(share, scale, printed):
    assert words._way(share, scale) == printed


def test_each_treatment_arm_has_its_own_prediction_sentence_naming_it():
    table = experiment(moved=0.6)
    arm = np.where(np.arange(table.height) % 4 == 3, "u", table["arm"].to_numpy())
    table = table.with_columns(arm=pl.Series(arm))
    design = incr.Randomized(allocation={"c": 2, "t": 1, "u": 1})
    metric = incr.long_term(_past_index(), role="primary", better="higher")
    result = incr.analyze(table, metrics=[metric], design=design, **ARMS)
    sentences = words.on_prediction(result)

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


@functools.cache
def _checked_offsets(cancelling, constant=0):
    """The index checked on experiments whose gaps cancel on average, and on `constant` more with
    one gap in every tenth."""
    named = {f"e{seed}": _offset(40_000, seed) for seed in range(1, cancelling + 1)}
    named |= {f"k{seed}": _offset(40_000, seed, buyers=1.0) for seed in range(11, 11 + constant)}
    return SCORED.with_check(incr.surrogate.check(SCORED, named, **ARMS))


def _new_result(index, spend):
    """A new experiment whose treatment's spend is `spend` times control's: its result, the
    `checked` note and how the sentence under the verdict ends."""
    s1 = pl.when(pl.col("arm") == "t").then(pl.col("s1") * spend).otherwise("s1")
    metric = incr.long_term(index, role="primary", better="higher")
    table = _offset(40_000, 9).with_columns(s1=s1)
    result = incr.analyze(table, metrics=[metric], design=HALF, **ARMS)
    (note,) = [one for one in result.notes if one.code == "checked"]
    return result, note, words.on_prediction(result)[-1].split("than it; ")[1]


# The treatment's spend on the new result, as a multiple: two large effects and two near the flip.
@pytest.mark.parametrize(
    ("spend", "flips"), [(1.5, False), (1.1, True), (0.95, True), (0.6, False)]
)
def test_a_new_result_says_what_the_tenths_showed_and_whether_it_can_flip(spend, flips):
    index = _checked_offsets(6)

    result, note, ending = _new_result(index, spend)

    check = index.check
    assert (note.details["uneven"], note.details["with_tenths"]) == check.uneven() == (6, 6)
    assert note.details["depends_on_index"] is True
    printed = " ".join(str(check).split())
    for sentence in ("past experiments the gap differs between tenths", "for each 1.00 more"):
        line = next(part for part in note.message.split("; ") if sentence in part)
        assert line in printed
    (row,) = result.rows
    gap, (low, high) = row.extra["tipping_gap"], check.new_gap()
    assert (row.finding, gap < 0) == (("better", True) if spend > 1 else ("worse", False))
    assert flips == (low < gap if gap < 0 else high > gap)
    assert (ending == "that is enough to flip it.") == flips


def test_a_range_that_would_not_flip_does_not_reassure_where_the_gap_depends_on_the_index():
    _, one_in_four, alike = _new_result(_checked_offsets(1, constant=3), 1.5)
    _, all_six, doubted = _new_result(_checked_offsets(6), 1.5)

    # One uneven experiment in four is what chance gives.
    assert (one_in_four.details["uneven"], one_in_four.details["with_tenths"]) == (1, 4)
    assert one_in_four.details["depends_on_index"] is False
    assert all_six.details["depends_on_index"] is True
    assert doubted != alike


def test_past_experiments_too_small_for_tenths_do_not_reassure():
    # 900 users make tenths of about 45 in each arm, none with the 50 that a comparison takes.
    index = _past_index()
    named = {f"e{k}": world(k, n=900) for k in range(4)}
    checked = index.with_check(incr.surrogate.check(index, named, **ARMS))
    moved = pl.when(pl.col("arm") == "t").then(pl.col("s1") + 2.0).otherwise("s1")
    metric = incr.long_term(checked, role="primary", better="higher")

    result = incr.analyze(world(0).with_columns(s1=moved), metrics=[metric], design=HALF, **ARMS)

    (note,) = [one for one in result.notes if one.code == "checked"]
    assert (note.details["with_tenths"], note.details["tenths_shown"]) == (0, False)
    assert "would not flip it, but too few" in words.on_prediction(result)[-1]
    assert "depends on the index is not shown" in " ".join(str(checked.check).split())


def test_a_primary_without_better_that_passes_has_its_sentence():
    metric = incr.long_term(_past_index(), role="primary")
    table = experiment(moved=0.6)

    result = incr.analyze(table, metrics=[metric], design=HALF, alternative="greater", **ARMS)

    (row,) = result.rows
    assert (row.finding, result.decision.verdict) == ("higher", "pass")
    assert row.extra["tipping_gap"] < 0
    assert len(words.on_prediction(result)) == 2


def _by_ranks(seed, few):
    """Three tenths of a scored index: 400 users, 100, and `few` in treatment beside 50 in control.
    The last tenth's treatment is 100 higher, the others' arms differ by chance alone."""
    rng = np.random.default_rng(seed)
    sizes = [(200, 200), (50, 50), (50, few)]
    s1 = np.repeat([0.0, 1.0, 2.0], [sum(one) for one in sizes])
    treated = np.concatenate([np.repeat([False, True], one) for one in sizes])
    y = s1 + rng.normal(0.0, 1.0, s1.size) + 100.0 * (treated & (s1 == 2.0))
    return pl.DataFrame({"arm": np.where(treated, "t", "c"), "s1": s1, "y": y})


@pytest.mark.parametrize(("few", "counted"), [(49, False), (50, True)])
def test_a_tenth_is_compared_from_fifty_users_in_each_arm(few, counted):
    named = {f"e{seed}": _by_ranks(seed, few) for seed in (1, 2, 3)}

    check = incr.surrogate.check(SCORED, named, **ARMS)

    assert [one.n_treatment for one in check.tenths] == [200, 50, few] * 3
    assert all(one.gap is not None and one.gap_se is not None for one in check.tenths)
    assert check.uneven() == (3 if counted else 0, 3)
    assert check.trend().experiments == 3
    assert (check.trend().mean > 10) == counted


def test_the_tenths_are_counted_on_the_row_from_three_experiments():
    two = {f"e{seed}": _offset(40_000, seed) for seed in (1, 2)}
    check = incr.surrogate.check(SCORED, two, **ARMS)
    (note,) = [one for one in SCORED.with_check(check).notes("y") if one.code == "checked"]
    assert (note.details["uneven"], note.details["with_tenths"]) == check.uneven() == (2, 2)
    assert "between tenths" not in note.message and "between tenths" in str(check)


def test_a_note_leaves_out_a_trend_that_may_be_none():
    named = {f"e{seed}": _offset(20_000, seed, buyers=1.0) for seed in (1, 2, 3)}
    check = incr.surrogate.check(SCORED, named, **ARMS)
    (note,) = [one for one in SCORED.with_check(check).notes("y") if one.code == "checked"]
    assert check.trend().lower < 0 < check.trend().upper and "for each 1.00" not in note.message
