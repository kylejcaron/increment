"""The slope that past experiments teach an index, and what the check says of it."""

import math
from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from scipy import stats

import increment as incr
from increment import words
from increment.surrogate.record import ArmGap
from increment.surrogate.slope import held, learn
from tests.surrogate_support import (
    ARMS,
    FIT,
    PLAN,
    arrivals,
    checked_world,
    duckdb,
    experiment,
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


def _rows(index, table=None, *, covariate=None, **given):
    metrics = [incr.long_term(index, covariate=covariate)]
    table = experiment() if table is None else table
    return incr.analyze(table, metrics=metrics, **ARMS, **given).rows


def _welch(a, df_a, b, df_b):
    return (a * a + b * b) ** 2 / (a**4 / df_a + b**4 / df_b)


def _calibrated_as_by_hand(row, today, fit):
    """The lift of a calibrated row, from today's row and the slope's numbers."""
    b, se, spread = fit.slope, fit.se, fit.spread
    e, own = math.log1p(today.lift), today.log_lift_se
    size = math.sqrt(e * e + own**2) * se
    history_df = _welch(size, fit.experiments - 1, spread, fit.spread_df)
    history = math.sqrt(size**2 + spread**2)
    error = math.hypot(b * own, history)
    df = min(today.df, _welch(b * own, today.df, history, history_df))
    half = stats.t.isf(0.025, df) * error
    ends = [math.expm1(b * e + side * half) for side in (-1, 0, 1)]
    assert row.method == "calibrated_index"
    assert (row.lift_lower, row.lift, row.lift_upper) == pytest.approx(ends, rel=1e-9)
    assert (row.log_lift_se, row.df) == pytest.approx((error, df), rel=1e-9)
    assert row.treatment - row.control == pytest.approx(row.diff, rel=1e-9)
    assert (row.uncalibrated, row.uncalibrated_lower, row.uncalibrated_upper) == (
        today.lift,
        today.lift_lower,
        today.lift_upper,
    )
    assert row.users_log_lift_se == pytest.approx(b * today.users_log_lift_se, rel=1e-9)


def test_the_row_is_the_slope_times_todays_with_the_historys_errors(bare, made):
    index = _given(bare, made)
    _calibrated_as_by_hand(_rows(index)[0], _rows(bare)[0], index.check.slope())

    scored = incr.surrogate.scored("s1", outcome="y")
    index = _given(scored, incr.surrogate.check(scored, {"a": experiment(400)}, **ARMS))
    row, table, b = _rows(index)[0], experiment(), index.check.slope().slope
    control = table.filter(arm="c")["s1"].to_numpy()
    vc, k = control.var(ddof=1) / len(control), row.treatment / control.mean()
    t, v = row.treatment, row.log_lift_se**2
    want = t * t * v + (k - 1) ** 2 * vc - 2 * t * (k - 1) * b * vc / control.mean()
    assert row.diff_se == pytest.approx(math.sqrt(want), rel=1e-9)


@pytest.mark.parametrize("lift", [True, False], ids=["on the lift", "on the difference"])
def test_a_slope_of_one_without_error_or_spread_is_todays_row(bare, made, lift):
    x = X if lift else [10 * one for one in X]
    index = _given(bare, made, x, x, sx=1e-6, sy=1e-6, c=1e-12, lift=lift)
    row, today = _rows(index)[0], _rows(bare)[0]
    assert row.method == "calibrated_index"
    for name in ("lift", "lift_lower", "lift_upper", "diff", "diff_lower", "diff_upper"):
        assert getattr(row, name) == pytest.approx(getattr(today, name), rel=1e-3), name


def test_a_history_that_teaches_no_slope_leaves_the_row(bare, made):
    rows = _rows(_given(bare, made, X[:3], OFF[:3]))
    assert rows == _rows(bare) and rows[0].method == "index"


@pytest.mark.integration
@pytest.mark.parametrize("given", [{}, {"by": "place"}], ids=["whole", "by segment"])
def test_the_calibrated_row_is_the_same_from_sums_and_a_warehouse(bare, made, given):
    index, table = _given(bare, made), experiment()
    metrics = [incr.long_term(index, covariate="x")]
    summary = incr.summarize(table, metrics=metrics, **ARMS, **given)
    want = _rows(index, table, covariate="x", **given)
    assert {row.method for row in want} == {"calibrated_index"}
    for source in (summary, duckdb(table)):
        found = incr.analyze(source, metrics=metrics, **ARMS, **given).rows
        for one, other in zip(found, want, strict=True):
            for name in ("treatment", "lift", "lift_lower", "diff", "diff_se", "df", "slope"):
                assert getattr(one, name) == pytest.approx(getattr(other, name), rel=1e-9), name


def test_each_of_two_treatments_is_calibrated(bare, made):
    index, table = _given(bare, made), experiment()
    arm = pl.when(pl.col("arm") == "t", pl.int_range(pl.len()) % 4 == 1).then(pl.lit("u"))
    table = table.with_columns(arm=arm.otherwise(pl.col("arm")))
    for row, today in zip(_rows(index, table), _rows(bare, table), strict=True):
        _calibrated_as_by_hand(row, today, index.check.slope())


def test_a_slope_on_the_difference_calibrates_the_difference(bare, made):
    index = _given(bare, made, [10 * x for x in X], [10 * y for y in OFF], lift=False)
    row, today = _rows(index)[0], _rows(bare)[0]
    b = index.check.slope().slope
    assert index.check.slope().scale == "diff"
    assert row.diff == pytest.approx(b * today.diff, rel=1e-9)
    assert row.lift == pytest.approx(b * today.diff / today.control, rel=1e-9)
    assert row.uncalibrated == today.lift


def test_a_row_without_a_lift_is_not_calibrated_by_a_slope_of_lifts(bare, made):
    low = replace(bare, constant=-1e6)
    index = _given(low, replace(made, constant=-1e6))
    rows = _rows(index)
    assert rows == _rows(low) and rows[0].slope is None
    result = incr.analyze(experiment(), metrics=[incr.long_term(index)], **ARMS)
    assert "slope" not in next(note for note in result.notes if note.code == "checked").details


def test_a_check_reads_an_index_without_its_own_slope(bare, made):
    experiments = {"a": experiment()}
    found = incr.surrogate.check(_given(bare, made), experiments, **ARMS)
    assert found.arms == incr.surrogate.check(bare, experiments, **ARMS).arms


@pytest.mark.parametrize(
    ("x", "beyond"),
    [(X, True), ([-3 * abs(x) for x in X], True), ([3 * x for x in X], False)],
    ids=["further than all", "a sign none had", "within"],
)
def test_the_row_says_whether_the_change_went_beyond_the_checked_ones(bare, made, x, beyond):
    index = _given(bare, made, x, [0.6 * one for one in x])
    assert _rows(index)[0].beyond_checked is beyond  # today's lift is about 9%


def test_calibrated_segments_share_their_history_when_pooled_and_shrunk(bare, made):
    index = _given(bare, made, X[:5], OFF[:5])
    part = pl.int_range(pl.len()) % 3
    table = experiment().with_columns(place=pl.concat_str(pl.lit("p"), part.cast(pl.String)))
    result = incr.analyze(table, metrics=[incr.long_term(index)], by="place", **ARMS)
    found = incr.heterogeneity.test(result)

    rows = result.rows
    y = np.log1p([row.lift for row in rows])
    v = np.array([row.users_log_lift_se for row in rows]) ** 2
    shared = np.sqrt(np.array([row.log_lift_se for row in rows]) ** 2 - v)
    w = 1 / v
    q = np.sum(w * (y - w @ y / w.sum()) ** 2)
    w = 1 / (v + max(0.0, (q - 2) / (w.sum() - (w * w).sum() / w.sum())))
    mean = w @ y / w.sum()
    se = math.sqrt(w @ (y - mean) ** 2 / (2 * w.sum()))
    df = min(row.weights_df for row in rows)
    half = math.hypot(stats.t.isf(0.025, 2) * se, stats.t.isf(0.025, df) * (w @ shared) / w.sum())
    lift = found.rows[0]
    assert (lift.pooled_lower, lift.pooled_upper) == pytest.approx(
        (math.expm1(mean - half), math.expm1(mean + half)), rel=1e-9
    )

    normal = incr.heterogeneity.test(result.to_frame(detail="full").drop("weights_df"))
    widths = [
        [one.shrunk_upper - one.shrunk_lower for one in answer.segments if one.scale == "lift"]
        for answer in (found, normal)
    ]
    assert np.all(np.array(widths[0]) > widths[1])


def _look(index, table=None, previous=None, **metric):
    if previous is not None:
        return incr.analyze(table, previous=previous)
    table = arrivals(2000) if table is None else table
    return incr.analyze(table, metrics=[incr.long_term(index, **metric)], **PLAN)


def test_a_look_by_a_slope_of_one_without_error_or_spread_is_todays_look(bare, made):
    index = _given(bare, made, X, X, sx=1e-6, sy=1e-6, c=1e-12)
    row, today = _look(index).rows[0], _look(bare).rows[0]
    assert row.slope == pytest.approx(1.0) and row.method == "asymptotic"
    ends = (today.lift, today.lift_lower, today.lift_upper)
    assert (row.lift, row.lift_lower, row.lift_upper) == pytest.approx(ends, rel=1e-3)


@pytest.mark.parametrize("lift", [True, False], ids=["on the lift", "on the difference"])
def test_the_variance_of_a_calibrated_look_by_hand(bare, made, lift):
    x = X if lift else [10 * one for one in X]
    index = _given(bare, made, x, x if lift else [0.6 * one for one in x], lift=lift)
    fit = index.check.slope()
    b, se, spread = fit.slope, fit.se, fit.spread
    # Control 10 and treatment 11, with variances 0.03 and 0.04 and no covariance.
    three = (0.07, 0.03, 0.03)
    treatment, found, _ = index.calibrated(10, 11, three, 0.05)

    e = math.log(1.1) if lift else 1.0
    own = (0.07 + 2 * 0.03 * 0.1 + 0.03 * 0.01) / 121 if lift else 0.07
    moved = 10 * math.exp(b * e) if lift else 10 + b
    p, q = (b * moved / 11, (1 - b) * moved / 10) if lift else (b, 1 - b)
    size = math.sqrt(e * e + own) * se
    history = size**2 + spread**2
    history_df = _welch(size, fit.experiments - 1, spread, fit.spread_df)
    df = history_df * (1 + b * b * own / history) ** 2
    rho2 = (stats.t.isf(0.025, df) / stats.norm.isf(0.025)) ** 2
    cov = q * 0.03
    gap = p * p * 0.04 + q * q * 0.03 - 2 * cov + 0.03 + history * (moved**2 if lift else 1)
    assert float(treatment) == pytest.approx(moved, rel=1e-9)
    want = [rho2 * gap, rho2 * (0.03 - cov), rho2 * 0.03]
    assert [float(one) for one in found] == pytest.approx(want, rel=1e-9)


@pytest.mark.parametrize("segments", [1, 10], ids=["alone", "ten segments"])
def test_a_calibrated_look_holds_the_one_readout(bare, made, segments):
    index = _given(bare, made, X[:4], OFF[:4])
    part = (pl.int_range(pl.len()) // 2 % segments).cast(pl.String)
    table = arrivals(8000).with_columns(part=part)
    names = [str(at) for at in range(segments)]
    plan = incr.Sequential(method="asymptotic", expected_units=400, segments={"part": names})
    given = PLAN if segments == 1 else PLAN | {"sequential": plan, "by": "part"}
    metrics = [incr.long_term(index)]
    rows = incr.analyze(table, metrics=metrics, **given).rows
    for row in rows:
        here = table if segments == 1 else table.filter(part=row.segment)
        one = incr.analyze(here, metrics=metrics, alpha=0.05 / segments, **ARMS).rows[0]
        assert row.lift_lower < one.lift_lower < one.lift_upper < row.lift_upper


def test_a_look_continued_keeps_the_slope(bare, made):
    table, index = arrivals(2000), _given(bare, made)
    metric = {"role": "primary", "better": "higher"}
    first, plain = _look(index, table[:1000], **metric), _look(bare, table[:1000], **metric)
    look, today = _look(None, table, first), _look(None, table, plain)
    row, was = look.rows[0], today.rows[0]
    assert row.slope == first.rows[0].slope == index.check.slope().slope
    assert (row.uncalibrated, row.uncalibrated_lower, row.uncalibrated_upper) == (
        was.lift,
        was.lift_lower,
        was.lift_upper,
    )
    assert f"{row.uncalibrated:.4f}" in " ".join(words.on_prediction(look))


def test_a_guardrail_in_units_reads_the_calibrated_arm(bare, made):
    index = _given(bare, made)
    metric = {"role": "guardrail", "better": "higher", "margin_diff": 0.1}
    row, today = _look(index, **metric).rows[0], _look(bare, **metric).rows[0]
    control = today.diff / today.lift
    want = control * math.expm1(index.check.slope().slope * math.log1p(today.lift))
    assert (row.scale, row.diff) == ("diff", pytest.approx(want, rel=1e-9))
    assert row.uncalibrated == today.diff


def test_a_secondary_of_five_is_selected_where_its_calibrated_interval_leaves_out_zero(bare, made):
    metrics = [incr.long_term(_given(bare, made), role="secondary")]
    metrics += [incr.mean(name, role="secondary") for name in ("y", "s1", "s2", "x")]
    selected = []
    for n in (1000, 20_000):
        row = incr.analyze(arrivals(n), metrics=metrics, **PLAN).rows[0]
        assert row.selected == (row.lift_lower > 0 or row.lift_upper < 0)
        selected.append(row.selected)
    assert selected == [False, True]


@pytest.mark.parametrize(
    ("noise", "one_readout"),
    [(1, None), (2, True), (3, False)],
    ids=["well known", "one readout can", "only more experiments can"],
)
def test_a_slope_too_poorly_known_for_looks_says_what_can_settle_it(bare, made, noise, one_readout):
    # 6.4, 2.8 and 1.6 standard errors from 0; a look of this plan takes 3.0.
    y = [0.6 * x + noise * (0.008 if k % 3 else -0.012) for k, x in enumerate(X)]
    result = _look(_given(bare, made, X, y))
    notes = {note.code: note for note in result.notes}
    found = notes.get("look_cannot_settle")
    assert (found and found.details["one_readout"]) is one_readout
    assert ("holds 0" in notes["checked"].message) is (one_readout is False)
