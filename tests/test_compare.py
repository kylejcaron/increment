"""What a user notices of the plain comparison: its numbers, verdicts, withheld rows and refusals."""

import math
from dataclasses import replace
from fractions import Fraction
from functools import partial

import numpy as np
import polars as pl
import pytest
from scipy import stats

import increment as incr
from increment import mean as mean_metric
from increment.cells import SIZE, Arms, Key, Reading, Row, Slice, Test
from increment.compare import (
    Estimate,
    balance_note,
    cells,
    compare,
    joint_row,
    over_cluster_rows,
    slope,
)
from increment.errors import IncrementError
from increment.moments import Moments, bernoulli, centred

KEY = Key("m", "t")

RNG = np.random.default_rng(3)
Y = [RNG.normal(at, 2.0, n) for at, n in ((5.0, 40), (6.0, 55))]
W = [RNG.uniform(1.0, 3.0, len(y)) for y in Y]


def close(value):
    return pytest.approx(value, rel=1e-9, abs=1e-12)


def arm(y, w=None, **given):
    return centred({"y": y} if w is None else {"y": y, "w": w}, third=w is not None, **given)


def pair(kind="mean", ys=Y, ws=W):
    """The cell of two arms of units, control first."""
    arms = [arm(y, w if kind == "ratio" else None) for y, w in zip(ys, ws, strict=True)]
    return compare(KEY, kind, *arms)


def grouped(*arms, kind="mean"):
    """The cell of two arms of clusters, each given as its totals and its sizes."""
    second = "w" if kind == "ratio" else SIZE
    held = [centred({"y": y, second: w}, third=True, units=int(sum(w))) for y, w in arms]
    return compare(KEY, kind, *held)


def by_hand(kind):
    """Each arm's value, standard error and size, from textbook formulas."""
    if kind == "mean":
        return [(y.mean(), y.std(ddof=1) / math.sqrt(len(y)), len(y)) for y in Y]
    found = []
    for y, w in zip(Y, W, strict=True):
        ratio = y.mean() / w.mean()
        found.append((ratio, (y - ratio * w).std(ddof=1) / math.sqrt(len(y)) / w.mean(), len(y)))
    return found


def welch(se_c, n_c, se_t, n_t):
    df = (se_c**2 + se_t**2) ** 2 / (se_c**4 / (n_c - 1) + se_t**4 / (n_t - 1))
    return math.hypot(se_c, se_t), df


@pytest.mark.parametrize(
    ("kind", "test", "tail"),
    [
        ("mean", Test(0.05), 0.025),
        ("ratio", Test(0.05, "greater"), 0.05),
        ("ratio", Test(0.05, "less", 0.1), 0.05),
        ("mean", Test(0.05, "greater", -0.2, "diff"), 0.05),
        ("ratio", Test(0.05, use="selected"), 0.025),
    ],
)
def test_a_row_is_the_textbook_welch_interval_on_both_scales(kind, test, tail):
    (c, se_c, n_c), (t, se_t, n_t) = by_hand(kind)
    row = pair(kind).cut(test)
    log_se, log_df = welch(se_c / c, n_c, se_t / t, n_t)
    se, df = welch(se_c, n_c, se_t, n_t)
    half, log_half = stats.t.isf(tail, df) * se, stats.t.isf(tail, log_df) * log_se
    log = math.log(t / c)
    assert (row.control, row.treatment) == close((c, t))
    assert (row.n_control, row.n_treatment) == (n_c, n_t)
    assert [row.lift.point, row.lift.lower, row.lift.upper] == close(
        [math.expm1(x) for x in (log, log - log_half, log + log_half)]
    )
    assert [row.diff.point, row.diff.lower, row.diff.upper] == close(
        [t - c, t - c - half, t - c + half]
    )
    assert row.lift.confidence == row.diff.confidence == close(1 - 2 * tail)
    on_diff = test.scale == "diff"
    z, law = (
        ((t - c - test.null) / se, stats.t(df))
        if on_diff
        else ((log - math.log1p(test.null)) / log_se, stats.t(log_df))
    )
    p = {"greater": law.sf(z), "less": law.cdf(z), "two-sided": 2 * law.sf(abs(z))}[test.side]
    assert (row.p_value, row.scale) == (close(p), test.scale)
    assert row.rejected is bool(p < test.level)


@pytest.mark.parametrize(
    ("side", "open_end", "end"), [("greater", "upper", "lower"), ("less", "lower", "upper")]
)
def test_a_selected_one_sided_row_shows_the_end_it_tests_at_the_whole_level(side, open_end, end):
    row, plainly = pair().cut(Test(0.03, side, use="selected")), pair().cut(Test(0.03, side))
    assert getattr(row.lift, open_end) is None
    assert row.reason == "one_sided"
    assert getattr(row.lift, end) == close(getattr(plainly.lift, end))
    assert row.lift.confidence == close(0.97)
    assert row.diff == pair().cut(Test(0.03)).diff
    assert row.p_value == plainly.p_value


def test_a_verdict_names_the_side_of_the_null():
    low, high = Y[0], Y[0] + 3.0
    assert pair(ys=(low, high)).cut(Test(0.05)).direction == "higher"
    assert pair(ys=(high, low)).cut(Test(0.05)).direction == "lower"
    assert pair(ys=(high, low)).cut(Test(0.05, "greater")).rejected is False
    # Three more is a gain, but not one of five.
    assert pair(ys=(low, high)).cut(Test(0.05, null=5.0, scale="diff")).direction == "lower"


FLAT, SPREAD = np.full(30, 2.0), np.linspace(1.0, 3.0, 30)


@pytest.mark.parametrize(
    ("control", "treatment", "reason"),
    [
        (SPREAD - 2.5, SPREAD, "nonpositive_mean"),
        (FLAT, SPREAD, "zero_variance"),
        (SPREAD - 1.9, SPREAD, "unreliable_lift"),
    ],
)
def test_a_withheld_lift_leaves_the_difference_and_its_test(control, treatment, reason):
    cell = pair(ys=(control, treatment))
    row = cell.cut(Test(0.05))
    size = len(control)
    se, df = welch(control.std(ddof=1) / size**0.5, size, treatment.std(ddof=1) / size**0.5, size)
    p = 2 * stats.t.sf(abs(treatment.mean() - control.mean()) / se, df)
    assert (row.lift, row.reason, row.scale) == (None, reason, "diff")
    assert (row.p_value, row.diff.df) == close((p, df))
    assert row.rejected is bool(p < 0.05)
    assert (row.control, row.treatment) == close((control.mean(), treatment.mean()))
    assert (row.n_control, row.n_treatment) == (size, size)
    guard = cell.cut(Test(0.05, "greater", -0.1))
    assert (guard.p_value, guard.rejected) == (1.0, None)  # no lift to hold a margin against
    margin = Test(0.05, "greater", -5.0, "diff")
    assert cell.cut(margin).rejected is True
    split = compare(Key("m", "t", "eu"), "mean", arm(control), arm(treatment)).cut(margin)
    assert (split.n_control, split.n_treatment, split.control) == (size, size, row.control)


@pytest.mark.parametrize(("spread", "reason"), [(0.353, None), (0.354, "unreliable_lift")])
def test_a_lift_is_shown_up_to_an_error_of_a_half_on_the_log_scale(spread, reason):
    noisy = np.array([1.0 - spread, 1.0 + spread])  # each arm's relative error is its spread
    assert pair(ys=(noisy, noisy)).cut(Test(0.05)).reason == reason


ONE = arm([1.0])
WHOLE = arm(SPREAD)
NONE = arm([])


@pytest.mark.parametrize(
    ("kind", "control", "treatment", "reason"),
    [
        ("mean", WHOLE, None, "no_units"),
        ("mean", NONE, WHOLE, "no_values"),
        ("mean", WHOLE, ONE, "too_few_units"),
        ("mean", arm(FLAT), arm(FLAT), "zero_variance"),
        ("ratio", arm(SPREAD, FLAT), arm(SPREAD, 0 * FLAT), "zero_denominator"),
        ("ratio", arm(SPREAD, FLAT), arm(SPREAD, -FLAT), "nonpositive_denominator"),
    ],
)
def test_a_pair_without_an_estimate_gives_an_empty_row_with_its_reason(
    kind, control, treatment, reason
):
    cell = compare(KEY, kind, control, treatment)
    row = cell.cut(Test(0.05))
    assert (row.reason, row.lift, row.diff, row.p_value, row.rejected) == (reason, *[None] * 4)
    assert cell.reason == reason


def ten(*values):
    """Ten units: these values, then zeros."""
    return np.array([*values, *[0.0] * (10 - len(values))])


# Each arm has 10 units, so 9 degrees of freedom: t(0.025, 9) = 2.2622, t(0.005, 9) = 3.2498 and
# t(0.05, 9) = 1.8331 (SciPy). m, how many of its standard errors an arm's mean denominator lies
# above zero, is mean(w) / sqrt(var(w) / 10); the row has no interval where m is at most t.
LEVEL = arm(ten(2, 4, 6, 8, 10), ten(2, 2, 2, 2, 2)), arm(ten(4, 6, 8, 10, 12), ten(2, 2, 2, 2, 2))
STEADY = arm(np.array([3.0, 8.0] * 5), np.array([1.0, 2.0] * 5))  # m = 9
FEW = arm(ten(15, 20), ten(5, 5))  # m = 1.5
GUARDED = arm(ten(3, 6, 9), ten(3, 3, 3))  # m = sqrt(0.81 / 0.21) = 1.9640
BOTH = arm(ten(1, 19), ten(5, 5)), arm(ten(2, 22), ten(5, 5))  # m = 1.5; log errors 0.671, 0.621
# Adjusted by x, each arm's denominator lies 2.630 and 2.643 of its errors above zero (§6.4).
BY_X = [
    centred(
        {"y": ten(2, 4, 6, 8, 10), "w": ten(2, 2, 2, 2, 2), "x": [2, 2, 2, 2, 2, 0, 0, 0, 0, 1]}
    ),
    centred({"y": ten(15, 20), "w": ten(5, 5), "x": ten(5, 5) + np.eye(10)[9]}),
]


@pytest.mark.parametrize(
    ("arms", "covariate", "test", "weak"),
    [
        (LEVEL, None, Test(0.05), None),  # m = 3 in both arms
        (LEVEL, None, Test(0.01), (3.0, 4.0, 1 / 3, 1.0)),
        ((STEADY, FEW), None, Test(0.05), (11 / 3, 3.5, 3.5 * 3 / 11 - 1, -1 / 6)),
        ((STEADY, GUARDED), None, Test(0.05, "greater", -0.5), None),  # a guardrail, t(0.05)
        (BOTH, None, Test(0.05), (2.0, 2.4, None, 0.4)),  # today withheld without arm values
        (BY_X, "x", Test(0.05), None),
        (BY_X, "x", Test(0.01), (3.0, 3.5, 1 / 6, 0.5)),
    ],
)
def test_a_ratio_shows_only_its_points_where_a_denominator_is_too_close_to_zero(
    arms, covariate, test, weak
):
    row = compare(KEY, "ratio", *arms, covariate=covariate).cut(test)
    if weak is None:
        assert row.reason is None and row.p_value is not None
        return
    control, treatment, lift, diff = weak
    assert (row.reason, row.p_value, row.rejected) == ("weak_denominator", None, None)
    assert (row.control, row.treatment, row.diff.point) == close((control, treatment, diff))
    assert row.diff.lower is None
    assert (row.lift and (row.lift.point, row.lift.lower)) == (lift and (close(lift), None))


def test_a_weak_ratio_keeps_its_row_where_no_float_would_hold_its_interval():
    """At 1e-4, with about one degree of freedom, the unused upper end of the lift overflows."""
    data = pl.DataFrame(
        {
            "arm": ["c", "c", "t", "t"],
            "y": [3.0, 4.5, 3.0, 5.0],
            "w": [1.0, 2.9, 1.0, 1.1],
            "sound": [10.0, 10.1, 10.0, 10.2],  # so little spread that its interval is held
        }
    )
    metrics = [incr.ratio("y", "w"), incr.mean("sound")]
    result = incr.analyze(data, arm="arm", control="c", metrics=metrics, alpha=1e-4)
    weak, sound = result.rows
    assert (weak.reason, weak.effect_lower, sound.reason) == ("weak_denominator", None, None)
    assert weak.effect == close((8.0 / 2.1) / (7.5 / 3.9) - 1)


def test_a_withheld_ratio_says_nothing_of_a_denominators_interval():
    """Its denominator is imprecise, but it shows no interval, so no caution is about one."""
    data = pl.DataFrame(
        {
            "arm": ["c", "c", "t", "t"],
            "y": [3.0, 4.5, 3.0, 5.0],
            "w": [1.0, 2.9, 1.0, 1.1],
        }
    )
    result = incr.analyze(data, arm="arm", control="c", metrics=[incr.ratio("y", "w")], alpha=1e-4)
    (weak,) = result.rows
    cautions = {note.code for note in result.notes if note.metric == weak.metric}
    assert weak.reason == "weak_denominator"
    assert not cautions & {"imprecise_denominator", "skewed_denominator", "unchecked_denominator"}


def test_a_weak_ratio_whose_lift_no_float_holds_shows_its_difference_alone():
    """Its arms are near 1e-150 and 1e270, so the log of their ratio is past what expm1 takes."""
    control = arm([3e-150, 4.5e-150], [1.0, 2.9])
    row = compare(KEY, "ratio", control, arm([3e150, 5e150], [1e-120, 1.1e-120])).cut(Test(0.05))
    assert (row.lift, row.scale, row.reason) == (None, "diff", "weak_denominator")


def test_a_denominator_imprecise_but_not_too_close_to_zero_keeps_todays_reason():
    """m = 3.5 > t(0.025, 4) = 2.776, a relative error of 0.286 > 0.15, and no positive mean."""
    row = compare(KEY, "ratio", arm(-SPREAD[:5], [1.0, 1.0, 1.0, 1.0, 3.0]), arm(SPREAD, SPREAD))
    found = row.cut(Test(0.05))
    assert (found.reason, found.control, found.diff, found.p_value) == (
        "nonpositive_mean",
        *[None] * 3,
    )


# Clusters


SIZES = [RNG.integers(5, 15, k).astype(float) for k in (12, 9)]
TOTALS = [size * RNG.normal(at, 0.6, len(size)) for size, at in zip(SIZES, (4.0, 5.0), strict=True)]


def cluster_arms(shift=0.0):
    return [(y + shift * w, w) for y, w in zip(TOTALS, SIZES, strict=True)]


def ratio_by_hand(y, w):
    value = y.sum() / w.sum()
    return value, (y - value * w).std(ddof=1) / math.sqrt(len(y)) / w.mean()


@pytest.mark.parametrize("side", ["two-sided", "greater"])
def test_clusters_give_the_lifts_their_joint_error_does_not_reject(side):
    (c, se_c), (t, se_t) = (ratio_by_hand(*one) for one in cluster_arms())
    row = grouped(*cluster_arms()).cut(Test(0.05, side))
    df, tail = 8, 0.025 if side == "two-sided" else 0.05
    assert row.lift.point == close(t / c - 1)
    for end in (row.lift.lower, row.lift.upper):  # treatment - (1 + end) control is just rejected
        z = (t - (1 + end) * c) / math.hypot(se_t, (1 + end) * se_c)
        assert abs(z) == close(stats.t.isf(tail, df))
    p = stats.t.sf(abs(t - c) / math.hypot(se_t, se_c), df)
    assert row.p_value == close(p * (2 if side == "two-sided" else 1))
    assert (row.clusters, row.n_control, row.control) == ((12, 9), SIZES[0].sum(), close(c))
    se, welch_df = welch(se_c, 12, se_t, 9)
    assert row.diff.upper == close(t - c + stats.t.isf(tail, welch_df) * se)


def test_a_ratio_over_clusters_shows_no_arm_values():
    row = grouped(*cluster_arms(), kind="ratio").cut(Test(0.05))
    assert (row.control, row.treatment, row.reason) == (None, None, "unsupported_construction")


def test_a_selected_one_sided_row_of_clusters_keeps_the_end_it_tests():
    cell = grouped(*cluster_arms())
    row, plainly = cell.cut(Test(0.05, "less", use="selected")), cell.cut(Test(0.05, "less"))
    assert (row.lift.lower, row.lift.upper, row.reason) == (None, plainly.lift.upper, "one_sided")
    assert (row.lift.confidence, row.diff.confidence) == close((0.95, 0.90))  # one end; both


def test_a_one_sided_p_value_of_clusters_that_lie_the_other_way_is_that_of_the_same_statistic():
    (c, se_c), (t, se_t) = (ratio_by_hand(*one) for one in cluster_arms())
    cell = grouped(*cluster_arms())
    p = stats.t.sf(-(t - c) / math.hypot(se_t, se_c), 8)
    row = cell.cut(Test(0.05, "less"))
    assert (row.p_value, row.rejected) == (close(p), False)
    assert 0.5 < p < 1.0 and cell.cut(Test(0.05, "greater")).p_value == close(1.0 - p)


def test_a_margin_in_the_metrics_units_over_clusters_has_a_verdict_and_no_p_value():
    row = grouped(*cluster_arms()).cut(Test(0.05, "greater", -1.0, "diff"))
    assert (row.rejected, row.direction, row.p_value, row.reason) == (
        True,
        "higher",
        None,
        "interval_only",
    )


SAME = np.full(8, 10.0)


def test_clusters_with_a_control_near_zero_do_not_settle_the_lift():
    near = 0.01 - ratio_by_hand(TOTALS[0], SIZES[0])[0]
    cell = grouped(*cluster_arms(near))
    row = cell.cut(Test(0.05))
    assert (row.reason, row.rejected, row.direction) == ("disconnected_interval", True, None)
    assert (row.lift.point is None, row.lift.lower) == (False, None)
    # Lifts on both sides of the null reject it as a whole, never toward one side.
    assert cell.cut(Test(0.05, "greater")).rejected is False


@pytest.mark.parametrize("shift", [-9.0, None])  # control -5, treatment -4; or control exactly 0
def test_clusters_with_a_control_at_or_below_zero_are_tested_on_the_difference(shift):
    control, treatment = cluster_arms(shift or 0.0)
    if shift is None:
        control = (0.0 * SIZES[0], SIZES[0])
    cell = grouped(control, treatment)
    row = cell.cut(Test(0.05))
    (c, se_c), (t, se_t) = ratio_by_hand(*control), ratio_by_hand(*treatment)
    se, df = welch(se_c, 12, se_t, 9)
    p = 2 * stats.t.sf((t - c) / se, df)
    assert (row.lift, row.scale, row.reason) == (None, "diff", "nonpositive_mean")
    assert (row.diff.point, row.diff.df, row.p_value) == close((t - c, df, p))
    assert (row.rejected, row.direction) == (True, "higher")
    guard = cell.cut(Test(0.05, "greater", -0.1))
    assert (guard.p_value, guard.rejected) == (1.0, None)
    margin = cell.cut(Test(0.05, "greater", -0.1, "diff"))
    assert (margin.p_value, margin.rejected, margin.reason) == (None, True, "nonpositive_mean")
    assert cell.cut(Test(0.05, "greater", use="selected")).diff.confidence == close(0.90)


def test_clusters_all_alike_over_a_control_of_zero_show_the_difference_untested():
    row = grouped((0.0 * SAME, SAME), (2.0 * SAME, SAME)).cut(Test(0.05))
    assert (row.diff.point, row.lift, row.reason) == (2.0, None, "nonpositive_mean")
    assert (row.diff.lower, row.p_value, row.rejected) == (None, None, None)


def test_clusters_that_are_all_alike_show_a_lift_without_error():
    row = grouped((2.0 * SAME, SAME), (2.2 * SAME, SAME)).cut(Test(0.05))
    assert (row.lift.point, row.lift.lower, row.reason) == (
        close(0.1),
        None,
        "zero_relative_variance",
    )
    assert (row.p_value, row.rejected, row.lift.df) == (None, None, 7)


# Conversions


def rate(successes, n=6000):
    return bernoulli("y", n, successes)


@pytest.mark.parametrize(
    ("least", "test", "method"),
    [
        (2140, Test(0.05), "welch"),
        (2139, Test(0.05), "exact"),
        (1062, Test(0.05, "greater"), "welch"),
        (1061, Test(0.05, "greater"), "exact"),
        (1062, Test(0.05, "greater", use="selected"), "welch"),  # the level of the end it shows
        (412, Test(0.4), "welch"),
        (411, Test(0.4), "exact"),
    ],
)
def test_the_counts_and_the_level_choose_a_conversions_test(least, test, method):
    assert compare(KEY, "conversion", rate(least), rate(3000)).cut(test).method == method


def test_a_family_reads_the_exact_p_value_where_its_levels_make_the_counts_small():
    cell = compare(KEY, "conversion", rate(2200), rate(2400))
    alone, member = cell.cut(Test(0.05)), cell.cut(Test(0.05, use="member"))
    assert (alone.method, member.method, member.lift) == ("welch", "exact", alone.lift)
    exact = compare(KEY, "conversion", rate(2200), rate(2400), exact=True).cut(Test(0.05))
    assert member.p_value == exact.p_value
    faint = compare(KEY, "conversion", rate(2200), rate(2210))
    assert faint.cut(Test(0.05, use="member")) == faint.cut(Test(0.05))


def test_a_conversion_of_one_unit_still_has_a_test():
    cell = compare(KEY, "conversion", rate(20, 200), rate(1, 1))
    assert (cell.reason, cell.cut(Test(0.05)).p_value is None) == (None, False)


@pytest.mark.parametrize("use", ["alone", "member", "selected"])
@pytest.mark.parametrize("side", ["two-sided", "greater"])
def test_a_control_without_a_conversion_is_tested_on_the_difference(side, use):
    """There is no lift to show, and the interval shown is the one that decides."""
    cell = compare(KEY, "conversion", rate(0, 200), rate(9, 200))
    row = cell.cut(Test(0.05, side, use=use))
    assert (row.diff.point, row.treatment, row.reason) == (close(0.045), 0.045, "nonpositive_mean")
    assert 0.0 < row.diff.lower < 0.045 < row.diff.upper
    assert (row.rejected, row.direction, row.p_value < 0.05) == (True, "higher", True)
    margin = cell.cut(Test(0.05, "less", 0.02, "diff"))  # of its own test
    assert margin.diff.lower < 0.045 < margin.diff.upper and margin.p_value > 0.5


def test_a_conversion_with_small_counts_shows_both_scales():
    cell = compare(KEY, "conversion", rate(20, 200), rate(38, 200))
    row = cell.cut(Test(0.05))
    assert (row.control, row.treatment, row.successes) == (close(0.1), close(0.19), (20, 38))
    assert (row.lift.point, row.diff.point) == close((0.9, 0.09))
    assert (row.rejected, row.direction) == (row.p_value < 0.05, "higher")
    bound = cell.cut(Test(0.05, "greater"))
    assert (bound.lift.upper, bound.reason, bound.lift.confidence) == (
        None,
        "one_sided",
        close(0.95),
    )
    bound = cell.cut(Test(0.05, "less"))  # not -1, which reads as a bound that was found
    assert (bound.lift.lower, bound.reason) == (None, "one_sided")
    margin = cell.cut(Test(0.05, "less", 0.2, "diff"))
    assert (margin.scale, margin.rejected, margin.direction) == ("diff", True, "lower")
    assert margin.p_value < 0.05
    assert (margin.diff.lower is None, margin.lift.lower, margin.reason) == (False, None, None)


@pytest.mark.parametrize(
    ("control", "level", "reason"),
    [(rate(0, 200), 0.05, "nonpositive_mean"), (rate(20, 200), 1e-9, "beyond_exact_test")],
)
def test_a_conversion_the_exact_test_cannot_place_says_why(control, level, reason):
    row = compare(KEY, "conversion", control, rate(38, 200)).cut(Test(level))
    assert (row.reason, row.scale) == (reason, "diff")
    assert (row.p_value is None) is (reason == "beyond_exact_test")


def test_a_conversion_with_large_counts_compares_the_logs_of_its_rates():
    row = compare(KEY, "conversion", rate(3000, 100_000), rate(3300, 100_000)).cut(Test(0.05))
    z = math.log(1.1) / math.sqrt(0.97 / 3000 + 0.967 / 3300)
    assert row.p_value == pytest.approx(2 * stats.norm.sf(z), rel=1e-3)
    assert (row.successes, row.control) == ((3000, 3300), close(0.03))
    huge = rate(2**52, 2**53 + 1)  # more units than a float counts one by one
    assert compare(KEY, "conversion", huge, huge).cut(Test(0.05)).p_value == 1.0


# Invariance


def test_neither_the_order_nor_the_split_of_the_rows_changes_a_row():
    whole = [arm(y, w) for y, w in zip(Y, W, strict=True)]
    shuffled = [arm(y[::-1], w[::-1]) for y, w in zip(Y, W, strict=True)]
    merged = [arm(y[:7], w[:7]) + arm(y[7:], w[7:]) for y, w in zip(Y, W, strict=True)]
    row = compare(KEY, "ratio", *whole).cut(Test(0.05))
    assert compare(KEY, "ratio", *shuffled).cut(Test(0.05)) == row
    again = compare(KEY, "ratio", *merged).cut(Test(0.05))
    assert (again.p_value, again.lift.upper) == close((row.p_value, row.lift.upper))


def test_a_large_offset_leaves_the_difference():
    near, far = pair().cut(Test(0.05)), pair(ys=[y + 2.0**30 for y in Y]).cut(Test(0.05))
    held = [far.diff.point, far.diff.upper]
    assert held == pytest.approx([near.diff.point, near.diff.upper], rel=1e-6)


# Notes


def codes(cell):
    return {note.code for note in cell.notes}


def test_few_clusters_are_noted():
    of = lambda k: (np.arange(k, dtype=float) + 20.0, np.full(k, 10.0))  # noqa: E731
    assert codes(grouped(of(20), of(19))) == {"few_clusters"}
    assert codes(grouped(of(20), of(20))) == set()


def test_a_ratio_notes_a_doubtful_denominator():
    heavy = np.array([1.0] * 40 + [60.0])
    even = np.full(41, 2.0) + np.linspace(-1, 1, 41)
    fine, bad = arm(even, even[::-1]), arm(even, heavy)
    assert codes(compare(KEY, "ratio", fine, fine)) == set()
    assert codes(compare(KEY, "ratio", fine, bad)) == {
        "imprecise_denominator",
        "skewed_denominator",
    }
    assert codes(compare(KEY, "ratio", fine, replace(fine, c3=None))) == {"unchecked_denominator"}


@pytest.mark.parametrize(
    ("denominator", "noted"),
    [
        ([0.851, 1.149], set()),  # a relative error of 0.149
        ([0.849, 1.151], {"imprecise_denominator"}),
        ([1.0] * 91 + [2.0] * 9, set()),  # a skewness of the mean of 0.287
        ([1.0] * 92 + [2.0] * 8, {"skewed_denominator"}),  # of 0.310
    ],
)
def test_a_denominator_is_noted_past_its_limit(denominator, noted):
    of = arm(np.arange(len(denominator)) + 1.0, np.array(denominator))
    assert codes(compare(KEY, "ratio", of, of)) == noted


# One covariate


def test_the_slope_on_a_covariate_is_shared_by_the_arms():
    x = [RNG.normal(0.0, 1.0, len(y)) for y in Y]
    arms = [centred({"y": y + 2.0 * a, "x": a}) for y, a in zip(Y, x, strict=True)]
    cov = [np.cov(y + 2.0 * a, a) / len(y) for y, a in zip(Y, x, strict=True)]
    theta = sum(c[0, 1] for c in cov) / sum(c[1, 1] for c in cov)
    assert slope(arms, x=1) == close(theta)
    flat = [centred({"y": y, "x": np.ones(len(y))}) for y in Y]
    assert slope(flat, x=1) is None


def test_a_covariate_that_differs_between_the_arms_is_noted():
    x = RNG.normal(0.0, 1.0, 50)
    even, moved = centred({"y": x, "x": x}), centred({"y": x, "x": x + 2.0})
    assert balance_note(KEY, even, even, x=1) is None
    assert balance_note(KEY, even, moved, x=1).code == "covariate_imbalance"


# A whole reading


NOISY = arm([1.0, 1.7])  # a lift no float holds at a strict level: without segments a refusal


@pytest.mark.parametrize(
    ("segment", "kind", "arms", "reason", "counted"),
    [
        ("eu", "mean", (ONE, NONE), "too_few_units", True),
        ("eu", "ratio", (NONE, ONE), "too_few_units", True),
        ("eu", "conversion", (ONE, NONE), "no_values", True),
        (None, "mean", (ONE, NONE), "no_values", True),
        ("eu", "mean", (NOISY, NOISY), "not_representable", False),
    ],
)
def test_a_segment_that_cannot_be_estimated_says_why(segment, kind, arms, reason, counted):
    cell = compare(Key("m", "t", segment), kind, *arms)
    assert cell.reason == (reason if counted else None)
    assert cell.cut(Test(1e-6)).reason == reason


def test_a_reading_gives_a_cell_per_segment_and_arm_in_its_own_order():
    held = {
        Slice("y", "a", "eu"): WHOLE,
        Slice("y", "b", "eu"): WHOLE,
        Slice("y", "a", "us"): NONE,
        Slice("y", "b", "us"): WHOLE,
    }
    arms = Arms({"b": 60, "c": 0, "a": 30})
    reading = Reading((), control="b", arms=arms, moments=held, segments=("eu", "us"))
    rows = [cell.cut(Test(0.05)) for cell in cells(reading, mean_metric("y"))]
    found = [(row.key.segment, row.key.arm, row.reason) for row in rows]
    assert found == [
        ("eu", "c", "no_units"),
        ("eu", "a", None),
        ("us", "c", "no_units"),
        ("us", "a", "no_values"),
    ]


# Refusals

IMPOSSIBLE = Moments(("y", "w"), 20, (5.0, 2.0), (0.0, 0.0), ((9.0, 99.0), (99.0, 9.0)))


@pytest.mark.parametrize(
    ("code", "call"),
    [
        ("too_few_clusters", lambda: grouped((SAME[:1], SAME[:1]), (SAME, SAME))),
        ("impossible_moments", lambda: compare(KEY, "ratio", IMPOSSIBLE, IMPOSSIBLE)),
        ("not_representable", lambda: pair().cut(Test(5e-324))),
        ("not_representable", lambda: pair("ratio", ys=[1e-300 * y for y in Y])),
    ],
)
def test_a_refusal_names_its_route(code, call):
    with pytest.raises(IncrementError) as caught:
        call()
    error = caught.value
    assert error.code == code
    assert error.route


@pytest.mark.parametrize("clusters", [None, (9, 9)])
def test_a_row_of_two_estimates_that_share_an_error(clusters):
    """By hand: a change of 1 on 10, errors 0.5 and 0.4, covariance 0.1, a Normal reference."""
    joint = tuple(map(Fraction, ("1", "10", "0.25", "0.16", "0.1")))
    known = Row(key=Key("m", "t"), method="fieller", clusters=clusters)
    cut = partial(joint_row, known, joint, None, Estimate(1.0, 0.5, None))
    row = cut(Test(0.05))
    assert row.lift.point == pytest.approx(0.1)
    for end in (row.lift.lower, row.lift.upper):  # where the change less that lift is 1.96 errors
        assert abs(1 - 10 * end) == pytest.approx(
            1.959963985 * math.sqrt(0.25 - 2 * end * 0.1 + end**2 * 0.16)
        )
    assert row.p_value == pytest.approx(0.04550026, rel=1e-6)  # of a change of two errors
    assert row.diff.upper == pytest.approx(1 + 1.959963985 * 0.5)
    margin = cut(Test(0.05, "greater", -0.25, "diff"))
    assert margin.rejected and margin.lift.point == pytest.approx(0.1)
    if clusters:
        assert (margin.p_value, margin.reason) == (None, "interval_only")
    else:
        assert margin.p_value == pytest.approx(0.006209665, rel=1e-6)  # of 1.25 over 0.5
        assert margin.reason is None


def test_a_lift_without_an_error_of_its_own_is_not_tested():
    """The change is a tenth of control's value, and moves with it."""
    joint = tuple(map(Fraction, ("1", "10", "0.01", "1", "0.1")))
    row = joint_row(Row(key=KEY, method="iptw"), joint, None, Estimate(1.0, 0.1, None), Test(0.05))
    assert (row.lift.point, row.reason) == (pytest.approx(0.1), "zero_relative_variance")
    assert (row.p_value, row.rejected) == (None, None)


# Whole clusters with covariate columns. The references are R's clubSandwich on the users of
# STORES: `lm(y ~ treat + xc)` and `lm(y ~ treat)` with `vcovCR(type = "CR2")` by store and
# `coef_test(test = "Satterthwaite")`, xc the store's mean of x less the mean of all users; and for
# a ratio, sandwich's HC2 of `lm(I(y / s) ~ treat + xc, weights = s)` on the stores' totals.

STORE = np.repeat(np.arange(8), [3, 2, 4, 3, 2, 3, 3, 4])
TREATED_STORE = np.arange(8) >= 4
USER_Y = np.array(
    [12.0, 11.6, 8.1, 8.9, 10.2, 9.5, 8.6, 14.0, 11.2, 9.5, 10.0, 10.8]
    + [10.3, 7.9, 10.4, 13.8, 14.8, 9.5, 10.2, 9.7, 13.6, 11.6, 11.7, 9.3]
)
USER_X = np.array(
    [5.4, 4.6, 4.0, 4.4, 5.0, 4.9, 5.5, 7.2, 4.7, 3.3, 4.2, 5.2]
    + [3.8, 2.1, 4.8, 6.1, 5.5, 3.3, 4.4, 4.2, 7.1, 5.3, 4.1, 3.6]
)
USER_S = np.array([1, 4, 4, 4, 2, 1, 1, 3, 4, 4, 2, 2, 3, 3, 2, 1, 2, 1, 3, 4, 4, 4, 1, 4.0])


def stores(weights=None):
    """Each store's total of y, its weight (users, or the total of s) and its mean of x, centred
    where the fit weighs it."""
    users = np.bincount(STORE).astype(float)
    weight = users if weights is None else np.bincount(STORE, weights)
    mean_x = np.bincount(STORE, USER_X) / users
    return np.bincount(STORE, USER_Y), weight, mean_x - weight @ mean_x / weight.sum()


def fieller_row(fit, df):
    return joint_row(
        Row(key=KEY, method="fieller", clusters=(4, 4)), fit.joint, df, fit.diff, Test(0.05)
    )


@pytest.mark.parametrize(
    ("weights", "columns", "expected"),
    [
        # intercept, arm, V of the intercept, V of the two, V of the arm, df, ends of the lifts
        (
            None,
            1,
            (10.1462035606207, 1.14092621209195, 0.103684094284469, -0.111582122746921)
            + (0.227296705628155, 4.11516704835877, -0.0156006504964116, 0.258691162366283),
        ),
        (
            None,
            0,
            (10.3666666666667, 0.7, 0.0665023148148148, -0.0665023148148144, 0.67954861111111)
            + (5.625, -0.127909102954433, 0.271160556876825),
        ),
        (
            USER_S,
            1,
            (3.69347457284798, 0.650550854304033, 0.0671837455697465, -0.1824630134571)
            + (1.27504429903396, None, None, None),
        ),
    ],
    ids=["a covariate", "none", "a ratio"],
)
def test_clusters_with_columns_give_the_values_and_errors_of_cr2(weights, columns, expected):
    total, weight, centred_x = stores(weights)
    fit = over_cluster_rows(total, weight, TREATED_STORE, centred_x[:, None][:, :columns])
    change, base, var_change, var_base, cov = map(float, fit.joint)
    c0, a, vc, cv, va, df, lower, upper = expected
    found = (base, change, var_base, cov, var_change)
    assert found == pytest.approx((c0, a, vc, cv, va), rel=1e-12)
    if df is not None:
        assert fit.df == pytest.approx(df, rel=1e-12)
        row = fieller_row(fit, fit.df)
        assert (row.lift.lower, row.lift.upper) == pytest.approx((lower, upper), rel=1e-9)


def test_a_cluster_with_a_numerator_and_no_denominator_keeps_its_row():
    total, weight, centred_x = stores(USER_S)
    weight[2] = 0.0  # a refund in a store with no order
    for columns in (0, 1):
        fit = over_cluster_rows(total, weight, TREATED_STORE, centred_x[:, None][:, :columns])
        change, base, var_change, var_base, _ = fit.joint
        if not columns:  # each arm's totals over its weights
            own = total[:4].sum() / weight[:4].sum()
            expected = (own, total[4:].sum() / weight[4:].sum() - own)
            assert (float(base), float(change)) == close(expected)
        assert var_base > 0 and var_change > 0 and fit.df >= 1.0


@pytest.mark.parametrize("scale", [100.0, 2.0**-40])
def test_clusters_rows_do_not_depend_on_the_metrics_unit(scale):
    total, weight, centred_x = stores()
    one = over_cluster_rows(total, weight, TREATED_STORE, centred_x[:, None])
    other = over_cluster_rows(scale * total, weight, TREATED_STORE, centred_x[:, None])
    powers = (scale, scale, scale**2, scale**2, scale**2)
    assert [float(a) for a in other.joint] == close(
        [float(a) * f for a, f in zip(one.joint, powers, strict=True)]
    )
    assert other.df == close(one.df)


def test_clusters_that_a_column_explains_exactly_show_a_lift_without_error():
    _, weight, centred_x = stores()
    total = weight * (np.where(TREATED_STORE, 2.2, 2.0) + 0.5 * centred_x)
    row = fieller_row(over_cluster_rows(total, weight, TREATED_STORE, centred_x[:, None]), 3.0)
    assert (row.lift.point, row.lift.lower, row.reason) == (
        close(0.1),
        None,
        "zero_relative_variance",
    )
