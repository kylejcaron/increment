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
from increment.surrogate.record import ExperimentGap, IndexCheck, TenthGap
from tests.surrogate_support import (
    ARMS,
    FIT,
    PLAN,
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
    # Users like the past ones differ by less than chance gives, and a scored column has no shift.
    assert _full(experiment(4_000, seed=6, moved=0.0), metric)["inputs_shift"] == 0.0
    assert _full(_shifted(), incr.long_term(SCORED))["inputs_shift"] is None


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
    look = incr.analyze(arrived, metrics=[metric], **PLAN).rows[0]
    assert look.extra["tipping_gap"] == pytest.approx(1 / (1 + look.lift_lower) - 1, rel=1e-12)
    assert want[1] < look.extra["tipping_gap"] < 0  # a look's interval is wider: nearer to a flip
    shift = incr.surrogate.check(index, {"a": table}, **ARMS).experiments[0].shift
    assert [look.extra["inputs_shift"], shift] == pytest.approx([want[0]] * 2, rel=1e-9)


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


def _tenths(table, **given):
    check = incr.surrogate.check(SCORED, {"a": table}, **{**ARMS, **given})
    return check.to_frame(of="tenths", backend="polars")


def _adds_up(check):
    """The tenths hold the experiment's users and add up to its difference."""
    tenths, whole = check.to_frame(of="tenths", backend="polars"), check.experiments[0]
    users = (tenths["n_control"].sum(), tenths["n_treatment"].sum())
    assert users == (whole.n_control, whole.n_treatment)
    treatment = np.average(tenths["control_gap"] + tenths["gap"], weights=tenths["n_treatment"])
    control = np.average(tenths["control_gap"], weights=tenths["n_control"])
    assert treatment - control == pytest.approx(whole.diff, rel=1e-9)


@pytest.mark.parametrize(("buyers", "uneven"), [(-4.0, 1), (1.0, 0)])
def test_the_tenths_show_a_gap_that_differs_by_index_and_not_one_that_does_not(buyers, uneven):
    check = incr.surrogate.check(SCORED, {"a": _offset(40_000, 1, buyers)}, **ARMS)

    low, *high = check.tenths
    assert (low.index, low.gap) == (0.0, pytest.approx(1.0, abs=4 * low.gap_se))
    users = [one.n_control + one.n_treatment for one in high]
    gaps = [one.gap for one in high]
    assert np.average(gaps, weights=users) == pytest.approx(buyers, abs=0.3)
    assert check.uneven() == (uneven, 1)


def test_the_tenths_add_up_with_two_arms_a_lone_arm_gaps_and_users_not_exposed():
    # A third of the treated are arm "u"; arm "z" is one user, 200 have no outcome, and one user in
    # seven was not exposed.
    row = pl.int_range(pl.len())
    third = pl.when((row % 3 > 0) | (pl.col("arm") == "c")).then("arm").otherwise(pl.lit("u"))
    table = _offset(40_000, 1).with_columns(
        arm=pl.when(row == 200).then(pl.lit("z")).otherwise(third),
        y=pl.when(row >= 200).then("y"),
        exposed=pl.when(row % 7 > 0).then(pl.lit("d1")),
    )
    given = {"missing": "skip", "exposed": "exposed"}
    _adds_up(incr.surrogate.check(SCORED, {"a": table}, **given, **ARMS))


def test_a_tenth_with_one_arm_keeps_its_users_and_says_why_it_has_no_gap():
    check = incr.surrogate.check(SCORED, {"a": _offset(20_000, 2)}, **ARMS)

    (one,) = [tenth for tenth in check.tenths if tenth.gap is None]
    assert (one.n_control, one.n_treatment, one.reason) == (0, 3, "no_units")
    assert check.uneven() == (1, 1)


@pytest.mark.integration
def test_a_warehouse_gives_the_tenths_a_dataframe_gives():
    # Non-buyers' index is 0.3 or 1e-12 more, as sums in another order can be: they are one rank.
    # The arms are booleans, and a column is named as the ranking's own.
    near = 0.3 + 1e-12 * (pl.col("user") % 2)
    table = _offset(20_000, 2).with_columns(
        arm=pl.col("arm") == "t", s1=pl.when(pl.col("s1") > 0).then("s1").otherwise(near)
    )
    want = _tenths(table, control="false")
    assert (want["n_control"] + want["n_treatment"]).max() > 15_000
    housed = duckdb(table.sample(fraction=1.0, shuffle=True, seed=5))
    housed = housed.mutate(**{"(TENTH)": ibis._.user})  # PostgreSQL loads no such name
    got = _tenths(housed, unit="user", control="false")
    assert_frame_equal(got, want, check_exact=False)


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
    one, two, three = (
        incr.surrogate.check(SCORED, {f"e{seed}": _offset(40_000, seed)}, **ARMS)
        for seed in (1, 2, 3)
    )
    check, named = one + two + three, ("e1", "e2", "e3")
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


def test_the_level_and_the_weights_fitted_again_are_set_beside_the_index_s():
    index, _, newer = _split()
    found = _checked()
    assert [one.change for one in found.weights] == pytest.approx(CHANGES, rel=1e-9)
    assert [one.change_se for one in found.weights] == pytest.approx(ERRORS, rel=1e-9)
    z = 1.959963984540054  # the normal's 97.5% point
    for change, error in zip(CHANGES, ERRORS, strict=True):
        assert f"{change - z * error:+.3g} to {change + z * error:+.3g}" in str(found)
    moved = _checked(y=pl.col("y") + 1.0)
    assert "leaves out zero in 1 of 4 numbers, the constant included" in str(moved)
    # The level's error holds the weights' own.
    y, i = newer["y"].to_numpy(), index.score(newer, name="i")["i"].to_numpy()
    r = y.mean() / i.mean() - 1
    at = [newer[c].mean() - m for c, m in zip(index.columns, index.means, strict=True)]
    a = np.array([1.0, *at])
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
    r = newer["y"].mean() / newer["s1"].mean() - 1
    own = np.var(newer["y"].to_numpy() - (1 + r) * newer["s1"].to_numpy(), ddof=1) / len(newer)
    assert (found.level, found.level_se) == pytest.approx((r, math.sqrt(own) / newer["s1"].mean()))


def test_tenths_rank_users_by_the_index_and_rounding_splits_none():
    # Five pairs of users whose index differs by 1e-12, and an outcome that runs against it.
    steps = np.repeat(np.arange(5, dtype=float), 2)
    steps[1::2] += 1e-12
    users = pl.DataFrame({"s1": steps, "y": -steps + np.sin(np.arange(10))})
    found = incr.surrogate.check_users(SCORED, users)
    assert [one.users for one in found.tenths] == [2] * 5
    assert [one.index for one in found.tenths] == pytest.approx([0, 1, 2, 3, 4])


NOISY = pl.when(pl.int_range(pl.len()) % 2 == 0).then(0.1 + 0.2).otherwise(0.3)  # one value


@pytest.mark.parametrize(
    ("changes", "constant", "refused"),
    [
        ({"x": NOISY}, ["(constant)", "x"], []),
        ({"s2": 2 * pl.col("s1"), "x": pl.lit(1.0)}, ["x"], ["(constant)", "s1", "s2"]),
    ],
)
def test_weights_that_cannot_be_fitted_again_keep_level_and_tenths(changes, constant, refused):
    found = _checked(**changes)
    assert found.level is not None and sum(one.users for one in found.tenths) == 4000
    why = dict.fromkeys(constant, "constant_among_users") | dict.fromkeys(refused, "refit_refused")
    for one in found.weights:
        assert one.reason == why.get(one.column)
        assert (one.change is None) is (one.column in why)


@pytest.mark.parametrize("by", [-1.0, 0.0])
def test_a_mean_index_of_zero_or_below_gives_no_level_and_says_why(by):
    _, _, newer = _split()
    found = incr.surrogate.check_users(SCORED, newer.with_columns(s1=by * pl.col("s1")))
    assert found.level is None and found.reason == "nonpositive_index_mean"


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
        (lambda users: users.head(3), "unusable_model", "users=<more users>"),
        (lambda users: users.head(0), "unusable_model", "users=<more users>"),
    ],
)
def test_users_that_cannot_be_checked_are_refused_as_fit_refuses(made, code, route):
    index, _, newer = _split()
    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.check_users(index, made(newer))
    assert (refused.value.code, refused.value.route) == (code, route)


def test_a_users_check_with_its_arguments_swapped_says_so():
    index, _, newer = _split()
    with pytest.raises(incr.IncrementError) as refused:
        incr.surrogate.check_users(newer, index)
    assert (refused.value.code, refused.value.field) == ("invalid_option", "index")


HALF = incr.Randomized(allocation={"c": 1, "t": 1})


@functools.cache
def _past_index():
    return incr.surrogate.fit(past(20_000, seed=5), **FIT)


@pytest.mark.parametrize(
    ("metric", "moved", "shift", "null", "end"),
    [
        ({}, 0.6, 0, 0, "lift_lower"),
        ({}, 0.0, 0, 0, None),  # the interval holds zero
        (
            {"role": "guardrail", "better": "higher", "margin_lift": 0.05},
            0.6,
            0,
            -0.05,
            "lift_lower",
        ),
        ({"role": "guardrail", "better": "higher", "margin_diff": 0.1}, 0.6, 0, -0.1, "diff_lower"),
        (
            {"role": "guardrail", "better": "lower", "margin_lift": 0.05},
            -0.6,
            0,
            0.05,
            "lift_upper",
        ),
        # no ratio exists below zero, so the gap is on the difference
        ({"role": "primary", "better": "higher"}, 0.6, -100, 0, "diff_lower"),
    ],
)
def test_the_tipping_gap_is_the_way_from_the_nearer_end_to_the_null(
    metric, moved, shift, null, end
):
    index = _past_index()
    if shift:
        index = incr.surrogate.fit(past(20_000, seed=5).with_columns(y=pl.col("y") + shift), **FIT)
    table = experiment(moved=moved).with_columns(y=pl.col("y") + shift)
    metrics = [incr.long_term(index, **metric)]
    result = incr.analyze(table, metrics=metrics, design=HALF, **ARMS)
    row = result.to_frame(detail="full").row(0, named=True)
    expected = None
    if end:
        ratio = (1 + null) / (1 + row[end]) - 1
        expected = pytest.approx(ratio if end.startswith("lift") else null - row[end], rel=1e-12)
    assert row["tipping_gap"] == expected


def _check_of(gaps, se):
    """A check of experiments with these gaps, the same on both scales, each with this error."""
    rows = [ExperimentGap(f"e{k}", 1, 9, 9, g, se, g, se, None, None) for k, g in enumerate(gaps)]
    return IndexCheck("y", ("s1",), 0.0, (1.0,), 0.05, None, (), tuple(rows))


@pytest.mark.parametrize("apart", [0.2, 1.0, 20.0])
@pytest.mark.parametrize("se", [1e-5, 1e-2, 1e3])
def test_a_new_experiment_s_range_is_the_closed_form_for_equal_errors(se, apart):
    gaps = apart * se * np.array([1.0, -2.0, 3.0, 0.0])
    ss = float(((gaps - gaps.mean()) ** 2).sum())
    spread2 = ss * stats.chi2.cdf(ss / se**2, 1) - se**2 * stats.chi2.cdf(ss / se**2, 3)
    half = stats.t.isf(0.025, 3) * math.sqrt(ss / 12 + spread2)
    ends = gaps.mean() - half, gaps.mean() + half
    check = _check_of(gaps, se)
    assert check.new_gap("diff") == pytest.approx(ends, rel=1e-6)
    if se < 1:  # a lift's range is found on the log scale
        assert check.new_gap("lift") == pytest.approx(tuple(np.expm1(ends)), rel=1e-6)
    assert _check_of(gaps[:3], se).new_gap("diff") is None


def test_identical_gaps_give_a_normal_allowance_not_a_point():
    half = stats.norm.isf(0.025) * 0.01 / 2
    assert _check_of([0.01] * 4, 0.01).new_gap("diff") == pytest.approx((0.01 - half, 0.01 + half))


def _below_zero(table):
    """Control's outcome below zero: the experiment has a gap of the differences and none of lifts."""
    return table.with_columns(
        y=pl.when(pl.col("arm") == "c").then(pl.col("y") - 100.0).otherwise("y")
    )


@functools.cache
def _checked_offsets(uneven, even):
    """The scored column checked on experiments whose gaps cancel on average over the index, and on
    `even` more with one gap in every tenth."""
    named = {f"e{seed}": _offset(40_000, seed) for seed in range(1, uneven + 1)}
    named |= {f"k{seed}": _offset(40_000, seed, buyers=1.0) for seed in range(11, 11 + even)}
    return SCORED.with_check(incr.surrogate.check(SCORED, named, **ARMS))


def _checked_worlds(count, *, n=4000, spoiled=0):
    named = {f"e{k}": world(k, n=n) for k in range(count)}
    named |= {f"b{k}": _below_zero(world(k)) for k in range(spoiled)}
    return _past_index().with_check(incr.surrogate.check(_past_index(), named, **ARMS))


def _sentence(index, table, **metric):
    metric = incr.long_term(index, **{"role": "primary", "better": "higher", **metric})
    # a guardrail alone gives no verdict, so a primary stands beside every long-term metric
    metrics = [incr.mean("s2", role="primary"), metric]
    if metric.role == "primary":
        metrics = [metric]
    result = incr.analyze(table, metrics=metrics, design=HALF, **ARMS)
    return words.on_prediction(result)[-1]


def _spent(spend):
    """A new experiment whose treatment's spend is `spend` times control's."""
    s1 = pl.when(pl.col("arm") == "t").then(pl.col("s1") * spend).otherwise("s1")
    return _offset(40_000, 9).with_columns(s1=s1)


@pytest.mark.parametrize(
    ("index", "table", "says"),
    [
        (_past_index, experiment, "no past experiment shows how large"),
        (lambda: _checked_worlds(2), experiment, "2 past experiments are too few"),
        (
            lambda: _checked_worlds(0, spoiled=5),
            experiment,
            "no past experiment has a gap of the lift",
        ),
        (lambda: _checked_offsets(6, 0), lambda: _spent(1.5), "may be off by more"),
        # near the flip on either side, whatever the tenths showed
        (lambda: _checked_offsets(6, 0), lambda: _spent(1.1), "that is enough to flip it."),
        (lambda: _checked_offsets(6, 0), lambda: _spent(0.95), "that is enough to flip it."),
        # one uneven experiment in four is what chance gives
        (lambda: _checked_offsets(1, 3), lambda: _spent(1.5), "that would not flip it."),
        # 900 users make tenths of about 45 in each arm, none with the 50 that a comparison takes
        (
            lambda: _checked_worlds(4, n=900),
            lambda: world(0).with_columns(s1=pl.col("s1") + 2.0 * (pl.col("arm") == "t")),
            "would not flip it, but too few of them",
        ),
    ],
    ids=["none", "two", "other-scale", "uneven", "flips-up", "flips-down", "stays", "no-tenths"],
)
def test_the_sentence_says_what_past_experiments_can_and_cannot_rule_out(index, table, says):
    assert says in _sentence(index(), table())


def test_the_range_in_the_sentence_is_that_of_the_row_s_scale():
    index = _checked_worlds(4, spoiled=1)  # four gaps of the lifts, five of the differences
    for metric, scale, what, count, unit in (
        ({}, "lift", "ratio", 4, "%"),
        ({"margin_diff": 0.1, "role": "guardrail"}, "diff", "difference", 5, ""),
    ):
        said = _sentence(index, experiment(), **metric)
        ends = (
            rf"what {count} past .* {what} lies between (\S+?){unit} (\w+) and (\S+?){unit} (\w+)"
        )
        low, way, high, other = re.search(ends, said).groups()
        signed = [
            float(end) * {"lower": -1, "higher": 1}[to] / (100 if unit else 1)
            for end, to in ((low, way), (high, other))
        ]
        assert signed == pytest.approx(index.check.new_gap(scale), rel=0.06)


def test_each_treatment_arm_has_its_own_sentence_naming_it():
    table = experiment(moved=0.6)
    arm = np.where(np.arange(table.height) % 4 == 3, "u", table["arm"].to_numpy())
    design = incr.Randomized(allocation={"c": 2, "t": 1, "u": 1})
    metric = incr.long_term(_past_index(), role="primary")  # "higher", as no side is good
    result = incr.analyze(
        table.with_columns(arm=pl.Series(arm)),
        metrics=[metric],
        design=design,
        alternative="greater",
        **ARMS,
    )
    sentences = words.on_prediction(result)[1:]
    assert [one.split(",")[0] for one in sentences] == ["For t", "For u"]
    assert all("stays higher unless" in one for one in sentences)


def test_a_saved_result_with_four_checked_experiments_loads_equal(tmp_path):
    metric = incr.long_term(_checked_worlds(4), role="primary", better="higher")
    result = incr.analyze(experiment(), metrics=[metric], design=HALF, **ARMS)

    result.save(tmp_path / "checked.json")
    loaded = incr.load(tmp_path / "checked.json")
    assert loaded == result and words.on_prediction(loaded) == words.on_prediction(result)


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
    assert check.uneven() == (3 if counted else 0, 3)
    assert (check.trend().mean > 10) == counted
    assert ("3 tenths left out" in str(check)) != counted


@pytest.mark.parametrize("experiments", [2, 3])
def test_the_note_says_of_tenths_only_what_enough_experiments_show(experiments):
    # One gap in every tenth: the trend's interval holds zero.
    named = {f"e{seed}": _offset(20_000, seed, buyers=1.0) for seed in range(1, experiments + 1)}
    check = incr.surrogate.check(SCORED, named, **ARMS)

    (note,) = [one for one in SCORED.with_check(check).notes("y") if one.code == "checked"]

    assert (note.details["uneven"], note.details["with_tenths"]) == check.uneven()
    assert ("between tenths" in note.message) == (experiments == 3)
    assert "between tenths" in str(check) and "for each 1.00" not in note.message
