"""The slope that past experiments teach an index, and what the check says of it."""

import math
from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from scipy import stats

import increment as incr
from increment.numerics import narrowest_df
from increment.surrogate.record import ArmGap
from increment.surrogate.slope import Slope, held, learn
from tests.surrogate_support import (
    ARMS,
    FIT,
    PLAN,
    arrivals,
    checked_world,
    duckdb,
    experiment,
    narrowest_half,
    note,
    world,
)

X = [0.031, -0.024, 0.047, 0.012, -0.038, 0.026, 0.041, -0.015, 0.055, 0.008, -0.029, 0.036]
Y = [0.027, -0.018, 0.035, 0.016, -0.033, 0.014, 0.039, -0.019, 0.041, 0.011, -0.016, 0.030]


def _arms(x, y, sx, sy, *, c=0.0, lift=True, per=1, calls=("inconclusive",)):
    """Arms of index effects x and outcome effects y, their errors and covariance c, `per` of them
    an experiment; without `lift` only on the difference."""
    gap = math.sqrt(sx * sx + sy * sy - 2 * c)
    found = []
    for k, (a, b) in enumerate(zip(x, y, strict=True)):
        logs = (b, sy, a, sx, gap) if lift else (None,) * 5
        call = calls[k % len(calls)]
        effects = (b, sy, a, sx, gap, *logs, "inconclusive", call)
        found.append(ArmGap(f"e{k // per}", f"t{k % per}", 9, 9, *effects))
    return found


def _hand(**given):
    """Four experiments on the difference, errors 1 and covariance 0.5."""
    return _arms([2.0, 4.0, -2.0, 6.0], [2.0, 2.0, -2.0, 4.0], 1.0, 1.0, c=0.5, lift=False, **given)


def test_the_slope_is_the_debiased_one_and_arms_of_one_experiment_are_one():
    # MendelianRandomization::mr_divw(mr_input(bx = X, bxse = rep(0.010, 12), by = Y, byse = rep(0.012, 12)))
    apart = learn(_arms(X, Y, 0.010, 0.012), 0.05)
    together = learn(_arms(X, Y, 0.010, 0.012, per=2), 0.05)
    assert (apart.scale, apart.experiments, together.experiments) == ("lift", 12, 6)
    assert [apart.slope, together.slope] == pytest.approx([0.87883101658013751] * 2, rel=1e-9)
    n, d = np.multiply(X, Y), np.square(X) - 0.010**2  # equal errors: equal weights
    left = [
        np.delete(n, [k, k + 1]).sum() / np.delete(d, [k, k + 1]).sum() for k in range(0, 12, 2)
    ]
    se = math.sqrt(5 / 6 * np.sum((left - np.mean(left)) ** 2))
    half = stats.t.isf(0.025, 5) * se
    ends = (together.slope - half, together.slope + half)
    assert (together.se, together.lower, together.upper) == pytest.approx((se, *ends), rel=1e-9)


def test_the_slope_its_error_and_the_spread_by_hand():
    # Less the noise: x y gives 3.5, 7.5, 3.5 and 23.5, x^2 gives 3, 15, 3 and 35.
    b = 38 / 56
    left = np.array([34.5 / 53, 30.5 / 41, 34.5 / 53, 14.5 / 21])
    se = math.sqrt(0.75 * ((left - left.mean()) ** 2).sum())
    v = 1 - b + b * b
    ss = sum((y - b * x) ** 2 for x, y in ((2, 2), (4, 2), (-2, -2), (6, 4)))
    spread = math.sqrt(ss * stats.chi2.cdf(ss / v, 1) - v * stats.chi2.cdf(ss / v, 3))
    found = learn(_hand(), 0.05, "diff")
    assert (found.scale, held(_hand(), 0.05, "diff")) == (
        "diff",
        None,
    )  # each leaves three: too few
    assert (found.slope, found.se, found.spread) == pytest.approx((b, se, spread), rel=1e-9)
    df = max(3 * (spread**2 / (spread**2 + v)) ** 2, 1.0)
    assert found.spread_df == pytest.approx(df, rel=1e-9)


def test_each_arm_of_an_experiment_counts_as_a_share_of_it_in_the_spread():
    x, y = np.repeat([2.0, 4.0, -2.0, 6.0], 2), np.repeat([2.0, 2.0, -2.0, 4.0], 2)
    twice = learn(_arms(x, y, 1.0, 1.0, c=0.5, lift=False, per=2), 0.05, "diff")
    assert twice.spread == pytest.approx(learn(_hand(), 0.05, "diff").spread, rel=1e-9)


def test_an_outcome_that_is_a_multiple_of_the_index_has_that_slope():
    # No user has noise about the line, as in a made-up table; then one ordinary experiment more.
    exact = _arms(X, np.multiply(2, X), 0.010, 0.020, c=0.010 * 0.020)
    found = learn(exact, 0.05)
    assert (found.slope, found.lower, found.upper) == pytest.approx((2.0, 2.0, 2.0), abs=1e-6)
    mixed = learn(exact[:11] + _arms(X, np.multiply(2, X), 0.010, 0.030)[11:], 0.05)
    assert (mixed.slope, mixed.lower, mixed.upper) == pytest.approx((2.0, 2.0, 2.0), abs=1e-3)


def test_an_arm_with_a_larger_error_weighs_less():
    # The two steps of the method note's weights, written out in NumPy apart from the package.
    small, large = _arms(X, Y, 0.010, 0.012), _arms(X, Y, 0.020, 0.012)
    mixed = [(large if k % 2 else small)[k] for k in range(12)]
    assert learn(mixed, 0.05).slope == pytest.approx(0.9296025681887637, rel=1e-9)


@pytest.mark.parametrize(
    ("arms", "reason"),
    [
        (_arms(X[:3], Y[:3], 0.010, 0.012), "too_few_experiments"),
        # Each effect is just past its error, so their sum is positive and no more than noise gives.
        (_arms([0.105] * 5, [0.05] * 5, 0.1, 0.001), "index_barely_moved"),
        # One experiment's arms carry the whole index move, so it is not read as a slope.
        (
            _arms(
                [0.10, 0.0095, 0.0102, 0.011],
                [0.07, 0.004, -0.012, 0.015],
                0.010,
                0.012,
                c=0.6 * 0.010 * 0.012,
            ),
            "one_experiment_carries_it",
        ),
    ],
)
def test_a_history_that_teaches_no_slope_says_why(arms, reason):
    found = learn(arms, 0.05)
    assert (found.slope, found.reason) == (None, reason)


@pytest.mark.parametrize(
    ("calls", "one_way"),
    [(["higher"], "higher"), (["higher", "lower"], None), (["higher", "inconclusive"], None)],
)
def test_a_history_that_moved_the_index_one_way_says_so(calls, one_way):
    assert learn(_arms(X, Y, 0.010, 0.012, calls=calls), 0.05).one_way == one_way


def test_each_experiment_is_read_from_the_others():
    # Five lie on y = x / 2 and the sixth far off. Read from the five, it is 27.5 from the line with
    # a half-width of 2.4; each of the five is well inside the spread that the sixth makes.
    x, y = [4.0, -4.0, 6.0, -6.0, 8.0, 5.0], [2.0, -2.0, 3.0, -3.0, 4.0, 30.0]
    assert held(_arms(x, y, 1.0, 1.0, c=0.5, lift=False), 0.05, "diff") == (5, 6, 6)
    # Without the first, the second alone carries what the others teach: the first is not read.
    x, y = [12.0, 12.0, 1.2, -1.2, 1.2], [6.0, 6.0, 0.6, -0.6, 0.6]
    assert held(_arms(x, y, 1.0, 1.0, c=0.5, lift=False), 0.05, "diff") == (3, 3, 5)


def test_a_check_prints_its_slope():
    check = checked_world()
    found = check.slope()
    assert found.experiments == 12
    shown = f"was {found.slope:.2f} times the index's ({found.lower:.2f} to {found.upper:.2f})"
    assert shown in str(check)


# A history in which the outcome moved about 0.6 times as much as the index, and not on one line.
OFF = [0.6 * x + (0.008 if k % 3 else -0.012) for k, x in enumerate(X)]


@pytest.fixture(scope="module")
def bare():
    return incr.surrogate.fit(world(-4, n=20000).filter(arm="c"), **FIT)


@pytest.fixture(scope="module")
def made(bare):
    return incr.surrogate.check(bare, {"a": experiment(400)}, **ARMS)


def _given(index, check, x=X, y=OFF, *, sx=0.010, sy=0.012, c=0.0, lift=True):
    """The index with a check whose arms, and so its slope, are these."""
    arms = tuple(_arms(x, y, sx, sy, c=c, lift=lift))
    return index.with_check(replace(check, arms=arms))


def _once(index, table=None, *, given=ARMS, **metric):
    table = experiment() if table is None else table
    return incr.analyze(table, metrics=[incr.long_term(index, **metric)], **given)


def _look(index, table=None, **metric):
    return _once(index, arrivals(2000) if table is None else table, given=PLAN, **metric)


both = pytest.mark.parametrize("ask", [_once, _look], ids=["one readout", "a look"])


def _joined(*errors):
    """The size of independent errors, pairs with their degrees of freedom, and their joint df."""
    squares = sum(se**2 for se, _ in errors)
    return math.sqrt(squares), squares**2 / sum(se**4 / df for se, df in errors)


@pytest.mark.parametrize(("looks_for", "tail"), [("two-sided", 0.025), ("greater", 0.05)])
def test_the_row_is_the_slope_times_todays_with_the_historys_errors(bare, made, looks_for, tail):
    index = _given(bare, made, X[:4], OFF[:4])  # so few that more users could widen it
    given = ARMS | {"alternative": looks_for}
    (row,), (today,) = (_once(one, given=given).rows for one in (index, bare))
    fit = index.check.slope()
    b, e, own = fit.slope, math.log1p(today.lift), today.log_lift_se
    history = (abs(e) * fit.se, 3), (fit.spread, fit.spread_df)
    added, added_df = _joined(*history)
    error = math.hypot(b * own, added)
    half = narrowest_half(b * own, today.df, added, added_df, tail)
    ends = [math.expm1(b * e + side * half) for side in (-1, 0, 1)]
    assert (row.method, row.slope) == ("calibrated_index", b)
    assert [row.lift_lower, row.lift, row.lift_upper] == pytest.approx(ends, rel=1e-4)
    weights = b * math.sqrt(own**2 - today.users_log_lift_se**2), today.weights_df
    want = error, b * today.users_log_lift_se, _joined(weights, *history)[1]
    found = row.log_lift_se, row.users_log_lift_se, row.weights_df
    assert found == pytest.approx(want, rel=1e-9)
    assert (row.slope_se, row.slope_df) == (fit.se, 3)
    was = today.lift, today.lift_lower, today.lift_upper
    assert (row.uncalibrated, row.uncalibrated_lower, row.uncalibrated_upper) == was


@pytest.mark.parametrize("lift", [True, False], ids=["on the lift", "on the difference"])
def test_both_scales_of_a_calibrated_row_by_hand(lift):
    # A scored column has no error but its users', so all follows from the arms' means.
    scored = incr.surrogate.scored("s1", outcome="y")
    check = incr.surrogate.check(scored, {"a": experiment(400)}, **ARMS)
    times = 1 if lift else 10
    index = _given(scored, check, np.multiply(times, X), np.multiply(times, OFF), lift=lift)
    (row,), fit, table = _once(index).rows, index.check.slope(), experiment()
    (c, vc), (t, vt) = (
        (one.mean(), one.var() / len(one)) for one in (table.filter(arm=arm)["s1"] for arm in "ct")
    )
    b, e = fit.slope, math.log(t / c) if lift else t - c
    moved = c * math.exp(b * e) if lift else c + b * e
    p, q = (b * moved / t, (1 - b) * moved / c) if lift else (b, 1 - b)
    history = (e * e * fit.se**2 + fit.spread**2) * (moved**2 if lift else 1)
    diff = p * p * vt + (q - 1) ** 2 * vc + history
    log = (p * p * vt + (q - moved / c) ** 2 * vc + history) / moved**2
    found = row.treatment, row.diff, row.lift, row.diff_se**2, row.log_lift_se**2
    assert found == pytest.approx((moved, moved - c, moved / c - 1, diff, log), rel=1e-9)


@both
def test_a_slope_of_one_without_error_or_spread_is_todays_row(bare, made, ask):
    sloped = _given(bare, made, X, X, sx=1e-6, sy=1e-6, c=1e-12)
    (row,), (today,) = ask(sloped).rows, ask(bare).rows
    assert row.slope == pytest.approx(1.0)
    for name in ("lift", "lift_lower", "lift_upper"):
        assert getattr(row, name) == pytest.approx(getattr(today, name), rel=1e-3), name


def test_a_calibrated_row_with_a_covariate_keeps_its_users_error(bare, made):
    sloped = _given(bare, made, X, X, sx=1e-6, sy=1e-6, c=1e-12)
    base = experiment(moved=0.0)
    # A pre-treatment covariate tightly tied to the index, with a large treatment lift.
    table = base.with_columns(
        z=pl.col("s1") + 0.05 * pl.col("x"),
        s1=pl.col("s1") + pl.when(pl.col("arm") == "t").then(3.0).otherwise(0.0),
    )
    (row,), (today,) = (_once(one, table, covariate="z").rows for one in (sloped, bare))
    for name in ("users_log_lift_se", "log_lift_se", "users_diff_se", "diff_se"):
        assert getattr(row, name) == pytest.approx(getattr(today, name), rel=1e-3), name
    # A covariate that explains the index to rounding must stay positive semi-definite.
    z = np.random.default_rng(1).normal(0.0, 1.0, 200)
    treated = np.arange(200) >= 100
    s1 = np.where(treated, 10.001 + z, 10.0 + (1.0 + 1e-8) * z)
    tight = pl.DataFrame({"arm": np.where(treated, "t", "c"), "z": z, "s1": s1, "y": s1})
    scored = incr.surrogate.scored("s1", outcome="y")
    checked = _given(scored, incr.surrogate.check(scored, {"a": tight}, **ARMS), X, OFF)
    narrow = _once(checked, tight, covariate="z").rows[0]
    assert narrow.method == "calibrated_index" and narrow.users_diff_se >= 0.0


@both
def test_without_a_slope_or_an_effect_on_its_scale_the_row_is_todays(bare, made, ask):
    low = replace(bare, constant=-1e6)  # no mean above 0, so no lift
    short, below = _given(bare, made, X[:3], OFF[:3]), _given(low, replace(made, constant=-1e6))
    found = ask(below)
    assert (ask(short).rows, found.rows) == (ask(bare).rows, ask(low).rows)
    assert found.rows[0].slope is None and "slope" not in note(found, "checked").details


@pytest.mark.integration
def test_the_calibrated_row_is_the_same_from_sums_and_a_warehouse(bare, made):
    pytest.importorskip("ibis")
    table, metrics = experiment(), [incr.long_term(_given(bare, made), covariate="x")]
    given = {"metrics": metrics, "by": "place", **ARMS}
    want = incr.analyze(table, **given).rows
    assert {row.method for row in want} == {"calibrated_index"}
    for source in (incr.summarize(table, **given), duckdb(table)):
        for one, other in zip(incr.analyze(source, **given).rows, want, strict=True):
            for name in ("treatment", "lift", "lift_lower", "diff", "diff_se", "df", "slope"):
                assert getattr(one, name) == pytest.approx(getattr(other, name), rel=1e-9), name


def test_a_check_reads_an_index_without_its_own_slope(bare, made):
    experiments = {"a": experiment(600)}  # the index makes a call, and would not by the slope
    found = incr.surrogate.check(_given(bare, made), experiments, **ARMS)
    assert found.arms == incr.surrogate.check(bare, experiments, **ARMS).arms


@pytest.mark.parametrize(
    ("x", "beyond"),
    [([-3 * abs(x) for x in X], True), ([20 * abs(x) for x in X], False)],
    ids=["a sign none had", "less than any"],
)
def test_the_row_says_whether_the_change_went_beyond_the_checked_ones(bare, made, x, beyond):
    index = _given(bare, made, x, [0.6 * one for one in x])
    assert _once(index).rows[0].beyond_checked is beyond  # today's lift is about 9%


@both
def test_a_change_is_beyond_the_checked_ones_only_by_more_than_its_own_error(bare, made, ask):
    (today,) = _once(bare, None if ask is _once else arrivals(2000)).rows
    for errors, beyond in (
        (1.9, False),
        (2.1, True),
    ):  # past the furthest arm, by errors of its own
        furthest = math.log1p(today.lift) - errors * today.log_lift_se
        x = [furthest / max(X) * one for one in X]
        result = ask(_given(bare, made, x, [0.6 * one for one in x], sx=1e-3, sy=1.2e-3))
        assert result.rows[0].beyond_checked is beyond
        assert ("beyond_checked" in {one.code for one in result.notes}) is beyond


def test_each_segment_is_shrunk_by_its_own_degrees_of_freedom(bare, made):
    index = _given(bare, made, X[:5], OFF[:5])
    frame = _once(index, given=ARMS | {"by": "place"}).to_frame(detail="full")
    # The same errors widened beforehand, and no degrees of freedom: nothing left to widen by.
    z = stats.norm.isf(0.025)
    wider = np.array(
        [narrowest_half(0.0, math.inf, 1.0, df, 0.025) / z for df in frame["weights_df"]]
    )
    assert wider[0] != wider[1]
    widened = frame.drop("weights_df").with_columns(
        (pl.col(users) ** 2 + (pl.col(se) ** 2 - pl.col(users) ** 2) * wider**2).sqrt().alias(se)
        for se, users in (("diff_se", "users_diff_se"), ("log_lift_se", "users_log_lift_se"))
    )
    found, want = (incr.heterogeneity.test(one).segments for one in (frame, widened))
    ends = [[(one.shrunk_lower, one.shrunk_upper) for one in held] for held in (found, want)]
    assert np.array(ends[0]) == pytest.approx(np.array(ends[1]), rel=1e-4)


def _segments(slope, se):
    """A table of calibrated segments, their index effects 5 apart, with errors of 1."""
    effects, held = [0.0, 5 * slope, 10 * slope], {"slope": slope, "slope_se": se, "slope_df": 5}
    return pl.DataFrame({"segment": list("abc"), "diff": effects, "diff_se": 1.0, **held})


@pytest.mark.parametrize("se", [0.01, 1.0], ids=["well known", "not told from 0"])
def test_calibrated_segments_differ_only_as_far_as_the_slope_differs_from_0(se):
    found = incr.heterogeneity.test(_segments(0.5, se))
    y = np.array([0.0, 2.5, 5.0])
    cochran = stats.chi2.sf(np.sum((y - y.mean()) ** 2), 2)
    p = max(cochran, 2 * stats.t.sf(0.5 / se, 5))
    (row,) = (one for one in found.rows if one.scale == "diff")
    assert row.p_value == pytest.approx(p, rel=1e-9)
    assert row.finding == ("differs" if p < 0.05 else "inconclusive")
    assert "differences_rest_on_slope" in {one.code for one in found.notes}


def test_a_segment_that_could_not_be_calibrated_is_left_out_beside_those_that_are(bare, made):
    low = experiment(40, seed=5).with_columns(pl.col("s1") - 3, place=pl.lit("low"))  # no lift
    table = pl.concat([experiment(), low])
    result = _once(_given(bare, made), table, given=ARMS | {"by": "place"})
    assert {row.segment: row.slope is None for row in result.rows}["low"]
    found = incr.heterogeneity.test(result)
    left = [one for one in found.segments if one.segment == "low"]
    assert [one.reason for one in left] == ["nonpositive_mean"] * 2  # on either scale
    assert {(one.effect, one.effect_lower, one.effect_upper) for one in left} == {(None,) * 3}
    assert [one.segments for one in found.rows] == [2, 2]
    with pytest.raises(incr.IncrementError, match="low"):
        incr.heterogeneity.contrast(result, "north", "low", scale="diff")


def test_a_contrast_of_calibrated_segments_holds_the_slopes_error():
    found = incr.heterogeneity.contrast(_segments(0.5, 0.1), "c", "a", scale="diff")
    users, more = math.sqrt(2.0), 5.0 * 0.1 / 0.5
    half = narrowest_half(users, math.inf, more, 5, 0.025)
    assert (found.effect_lower, found.effect_upper) == pytest.approx((5 - half, 5 + half), rel=1e-4)


def test_the_narrowest_reference_by_brute_force():
    df = narrowest_df(0.3, 40.0, 1.0, 3.0, 0.025)
    want = narrowest_half(0.3, 40.0, 1.0, 3.0, 0.025)
    assert stats.t.isf(0.025, df) * math.hypot(0.3, 1.0) == pytest.approx(want, rel=1e-4)


# The tail of a one-sided look: of both its bounds alone, of the family's level with segments.
@pytest.mark.parametrize(("segments", "tail"), [(1, 0.05), (10, 0.0025)], ids=["alone", "ten"])
def test_a_look_is_as_much_wider_as_the_historys_errors_make_it(bare, made, segments, tail):
    index = _given(bare, made, [10 * x for x in X[:4]], [10 * y for y in OFF[:4]], lift=False)
    fit, names = index.check.slope(), [str(at) for at in range(segments)]
    table = arrivals(8000).with_columns(
        part=(pl.int_range(pl.len()) // 2 % segments).cast(pl.String)
    )
    looks = incr.Sequential(method="asymptotic", expected_units=400, segments={"part": names})
    plan = PLAN if segments == 1 else PLAN | {"by": "part", "sequential": looks}
    # In units an interval is symmetric, and a look's is today's times what the error grew by.
    metric = {"role": "guardrail", "better": "higher", "margin_diff": 0.1}
    rows, before = (_once(one, table, given=plan, **metric).rows for one in (index, bare))
    for row, today in zip(rows, before, strict=True):
        here = table if segments == 1 else table.filter(part=row.segment)
        own = _once(bare, here).rows[0].diff_se
        size = abs(today.diff) * fit.se
        added, df = _joined((size, 3), (fit.spread, fit.spread_df))
        half = narrowest_half(fit.slope * own, math.inf, added, df, tail)
        wider = half / (own * stats.norm.isf(tail))
        want = wider * (today.diff_upper - today.diff_lower)
        # One readout divides by a user less than a look, of 400.
        assert row.diff_upper - row.diff_lower == pytest.approx(want, rel=2e-3)


def test_a_look_continued_keeps_the_slope(bare, made):
    index, table = _given(bare, made), arrivals(2000)
    metric = {"role": "primary", "better": "higher"}
    look, today = (
        incr.analyze(table, previous=_look(one, table[:1000], **metric)) for one in (index, bare)
    )
    (row,), (was,) = look.rows, today.rows
    assert row.slope == index.check.slope().slope
    ends = was.lift, was.lift_lower, was.lift_upper
    assert (row.uncalibrated, row.uncalibrated_lower, row.uncalibrated_upper) == ends


@both
def test_a_guardrail_in_units_reads_the_calibrated_arm(bare, made, ask):
    index = _given(bare, made)
    metric = {"role": "guardrail", "better": "higher", "margin_diff": 0.1}
    (row,), (today,) = ask(index, **metric).rows, ask(bare, **metric).rows
    want = today.diff / today.lift * math.expm1(index.check.slope().slope * math.log1p(today.lift))
    assert (row.scale, row.diff) == ("diff", pytest.approx(want, rel=1e-9))
    assert row.uncalibrated == today.diff


@pytest.mark.parametrize(("k", "selected"), [(12, True), (5, False)])
def test_a_secondary_of_five_is_selected_by_its_calibrated_interval(bare, made, k, selected):
    index = _given(bare, made, X[:k], OFF[:k])
    metrics = [incr.long_term(index, role="secondary")]
    metrics += [incr.mean(name, role="secondary") for name in ("y", "s1", "s2", "x")]
    row = incr.analyze(arrivals(20_000), metrics=metrics, **PLAN).rows[0]
    assert row.selected == (row.lift_lower > 0) == selected
    assert row.uncalibrated_lower > 0


@pytest.mark.parametrize(
    ("k", "noise", "once", "looks"),
    [(12, 0.5, None, None), (4, 0.5, None, True), (12, 2, False, False)],
    ids=["well known", "one readout can", "only more experiments can"],
)
def test_a_slope_too_poorly_known_for_any_users_says_what_can_settle_it(
    bare, made, k, noise, once, looks
):
    y = [0.6 * x + noise * (0.008 if i % 3 else -0.012) for i, x in enumerate(X)]
    index = _given(bare, made, X[:k], y[:k])
    for ask, want in ((_once, once), (_look, looks)):
        notes = {note.code: note for note in ask(index).notes}
        found = notes.get("slope_cannot_settle")
        assert (found and found.details["one_readout"]) is want
    within = _once(index, role="guardrail", better="higher", margin_lift=0.05)
    assert "slope_cannot_settle" not in {note.code for note in within.notes}  # no test against 0


def test_no_slope_is_said_to_give_nothing_beside_a_finding(bare, made):
    y = [0.6 * x + 2 * (0.008 if i % 3 else -0.012) for i, x in enumerate(X)]
    index = _given(bare, made, X, y)  # too poorly known for a change like the checked ones
    far = experiment(moved=3.0)  # and this one is far larger
    result = _once(index, far)
    assert result.rows[0].lift_lower > 0
    assert "slope_cannot_settle" not in {one.code for one in result.notes}
    usual = experiment().filter(arm="t").with_columns(arm=pl.lit("u"))  # which has none
    assert note(_once(index, pl.concat([far, usual])), "slope_cannot_settle")
    # Rejected at alpha, but not selected by BH: still inconclusive, so the note stays.
    unselected = experiment(moved=0.6).with_columns(**{f"n{i}": pl.col("x") for i in range(4)})
    family = [incr.long_term(index, role="secondary")] + [
        incr.mean(f"n{i}", role="secondary") for i in range(4)
    ]
    checked = incr.analyze(unselected, metrics=family, **ARMS)
    assert checked.rows[0].selected is False and checked.rows[0].finding == "inconclusive"
    assert note(checked, "slope_cannot_settle")


# A look's set of lifts is `exp(m) (1 +- h)`, so it leaves out 0 where `expm1(-m)` is beyond `h`.
@pytest.mark.parametrize("end", [0.05, -0.05], ids=["a gain", "a fall"])
def test_a_look_can_give_a_finding_just_past_the_width_of_its_set(end):
    se, spread, boundary, tail = 0.1, 0.01, 3.0, 0.025
    error, df = _joined((abs(end) * se, 11), (spread, 5.0))
    once = narrowest_half(0.0, math.inf, error, df, tail)
    half = boundary / stats.norm.isf(tail) * once
    needed = -math.log1p(-half) if end > 0 else math.log1p(half)
    for times, shown in ((1.001, True), (0.999, False)):
        b = times * needed / abs(end)
        reach = min(0.0, end), max(0.0, end)
        fit = Slope("lift", 12, 12, b, se, 0.0, 2 * b, spread, spread_df=5.0, reach=reach)
        assert fit.settles(tail, boundary) is shown
