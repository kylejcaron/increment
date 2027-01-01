"""The slope that past experiments teach an index, and what it says of the outcome."""

import math

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from scipy import stats

import increment as incr
from increment.surrogate.record import ArmGap
from increment.surrogate.slope import Slope, learn

# twelve arms, one experiment each, with their index X and outcome Y
X = np.array(
    [0.031, -0.024, 0.047, 0.012, -0.038, 0.026, 0.041, -0.015, 0.055, 0.008, -0.029, 0.036]
)
Y = np.array(
    [0.027, -0.018, 0.035, 0.016, -0.033, 0.014, 0.039, -0.019, 0.041, 0.011, -0.016, 0.030]
)
XY = list(zip(X, Y, strict=True))
HAND_X = [2.0, 4.0, -2.0, 6.0]
HAND_Y = [2.0, 2.0, -2.0, 4.0]


def _arm(experiment, x, sx, y, sy, *, arm="t", c=0.0, log=True, index_call="inconclusive"):
    """One arm: its index x and outcome y with their errors, and the covariance c of the two.
    Its lift is read too, unless `log` is off."""
    gap = math.sqrt(sx * sx + sy * sy - 2 * c)
    lift = (y, sy, x, sx, gap) if log else (None,) * 5
    return ArmGap(
        experiment,
        arm,
        1,
        1,
        y,
        sy,
        x,
        sx,
        gap,
        *lift,
        "inconclusive",
        index_call,
    )


def _ols(x, y, sx):
    """The slope through zero of equal-error arms, with the index's error taken out of the gap."""
    return np.sum(x * y) / np.sum(x * x - sx * sx)


def _hand(arms=1, *, log=True):
    """Four experiments with unit errors and covariance 0.5, each with `arms` copies of its arm."""
    return [
        _arm(f"e{k}", x, 1.0, y, 1.0, c=0.5, log=log)
        for k, (x, y) in enumerate(zip(HAND_X, HAND_Y, strict=True))
        for _ in range(arms)
    ]


def _hand_truth():
    """The hand case in closed form: its slope, the error of the slope, the spread about it,
    and the noise of one arm."""
    b = 38 / 56
    left = np.array([34.5 / 53, 30.5 / 41, 34.5 / 53, 14.5 / 21])  # leaving one experiment out
    se = math.sqrt(0.75 * np.sum((left - left.mean()) ** 2))
    v = 1 - b + b * b
    ss = sum((y - b * x) ** 2 for x, y in zip(HAND_X, HAND_Y, strict=True))
    spread = math.sqrt(ss * stats.chi2.cdf(ss / v, 1) - v * stats.chi2.cdf(ss / v, 3))
    return b, se, spread, v


def test_the_slope_is_the_closed_form_where_the_arms_have_equal_errors():
    fit = learn([_arm(f"e{k}", x, 0.010, y, 0.012) for k, (x, y) in enumerate(XY)], 0.05)
    assert fit.scale == "lift"
    assert fit.slope == pytest.approx(0.87883101658013751, rel=1e-9)


@pytest.mark.parametrize("arms", [1, 2])
def test_the_slope_its_error_and_the_spread_by_hand(arms):
    b, se, spread, v = _hand_truth()
    fit = learn(_hand(arms, log=False), 0.05)
    t = stats.t.isf(0.025, 3)
    assert fit.scale == "diff"
    assert (fit.experiments, fit.arms) == (4, 4 * arms)
    assert fit.slope == pytest.approx(b, rel=1e-9)
    assert fit.se == pytest.approx(se, rel=1e-9)
    assert (fit.lower, fit.upper) == pytest.approx((b - t * se, b + t * se), rel=1e-9)
    assert fit.spread == pytest.approx(spread, rel=1e-9)
    assert fit.noise == pytest.approx(v, rel=1e-9)


def test_two_arms_of_one_experiment_are_not_two_experiments():
    arms = [_arm(f"e{k // 2}", x, 0.010, y, 0.012, arm=f"t{k % 2}") for k, (x, y) in enumerate(XY)]
    fit = learn(arms, 0.05)
    left = []
    for j in range(6):
        keep = np.ones(12, dtype=bool)
        keep[2 * j : 2 * j + 2] = False
        left.append(_ols(X[keep], Y[keep], 0.010))
    left = np.array(left)
    se = math.sqrt(5 / 6 * np.sum((left - left.mean()) ** 2))
    t = stats.t.isf(0.025, 5)
    assert (fit.experiments, fit.arms) == (6, 12)
    assert fit.slope == pytest.approx(_ols(X, Y, 0.010), rel=1e-9)
    assert fit.se == pytest.approx(se, rel=1e-9)
    assert fit.lower == pytest.approx(fit.slope - t * se, rel=1e-9)


@pytest.mark.parametrize(
    ("arms", "reason"),
    [
        # three experiments are too few
        (
            [_arm(f"e{k}", x, 0.010, y, 0.012) for k, (x, y) in enumerate(XY)][:3],
            "too_few_experiments",
        ),
        # an index that hardly moved: its changes sit inside their own errors
        (
            [_arm(f"e{k}", x / 10, 0.010, y / 10, 0.012) for k, (x, y) in enumerate(XY)],
            "index_barely_moved",
        ),
        # the sum of the changes is positive, yet each arm sits inside its own error
        (
            [
                _arm(f"e{k}", math.sqrt(1.1) * 0.1, 0.1, 0.05, 1e-4)
                for k in range(5)
                for _ in range(2)
            ],
            "index_barely_moved",
        ),
    ],
)
def test_a_slope_is_refused_with_the_reason_and_nothing_held(arms, reason):
    fit = learn(arms, 0.05)
    assert (fit.reason, fit.slope, fit.held) == (reason, None, None)


@pytest.mark.parametrize(
    ("calls", "one_way"),
    [
        (("higher",), "higher"),
        (("lower",), "lower"),
        (("higher", "lower"), None),
        (("higher", "inconclusive"), None),
    ],
)
def test_the_arms_move_the_index_one_way_only_when_they_all_call_it_the_same(calls, one_way):
    arms = [
        _arm(
            f"e{k}",
            0.3 + 0.1 * k,
            1e-4,
            0.5 * (0.3 + 0.1 * k),
            1e-4,
            index_call=calls[k % len(calls)],
        )
        for k in range(5)
    ]
    assert learn(arms, 0.05).one_way == one_way


def test_each_experiment_is_read_from_the_others():
    x = [4, -4, 6, -6, 8, 5]
    y = [2, -2, 3, -3, 4, 30]  # the last experiment lies far off the line
    arms = [
        _arm(f"e{k}", xi, 1.0, yi, 1.0, c=0.5, log=False)
        for k, (xi, yi) in enumerate(zip(x, y, strict=True))
    ]
    assert learn(arms, 0.05).held == (5, 6)


def test_the_least_index_effect_is_the_closed_form_and_none_where_the_slope_is_too_small():
    b, se, spread, _ = _hand_truth()
    t = stats.t.isf(0.025, 3)
    fit = learn(_hand(), 0.05)
    assert fit.least_effect(0.05) == pytest.approx(
        t * spread / math.sqrt(b * b - (t * se) ** 2), rel=1e-9
    )
    assert Slope("lift", 6, 12, 0.1, 0.1, 0.0, 0.3, 0.2, 0.01).least_effect(0.05) is None


def test_the_arms_weigh_by_their_own_errors_and_the_spread_between_experiments():
    # computed in NumPy from the two-step weights, separately from slope.py
    arms = [
        _arm(f"e{k}", x, 0.010 if k % 2 == 0 else 0.020, y, 0.012) for k, (x, y) in enumerate(XY)
    ]
    assert learn(arms, 0.05).slope == pytest.approx(0.9296025681887637, rel=1e-9)


def _shop(n, rng, *, more_buyers=0.0, bigger=0.0):
    """The guide's made-up shop. In treatment, `more_buyers` more of them buy and buyers spend
    `bigger` more."""
    treated = rng.random(n) < 0.5
    bought = rng.random(n) < 0.2 + more_buyers * treated
    spend = bought * rng.gamma(2.0, 25.0, n) * (1 + bigger * treated)
    before = rng.gamma(2.0, 10.0, n)
    repeat = bought * (60 + 12 * np.sqrt(spend)) * rng.gamma(4.0, 0.25, n)
    return pl.DataFrame(
        {
            "user": np.arange(n),
            "arm": np.where(treated, "treatment", "control"),
            "country": rng.choice(["us", "eu"], n),
            "revenue_14d": spend,
            "bought_14d": bought.astype(int),
            "pre_revenue": before,
            "revenue_180d": spend + repeat + 2 * before + rng.gamma(2.0, 5.0, n),
        }
    )


def _row(index, this_test, spec):
    return incr.analyze(this_test, spec, metrics=[incr.long_term(index)]).to_frame(detail="full")


@pytest.mark.slow
def test_the_guide_experiments_teach_a_slope_that_the_print_and_the_note_show_and_the_row_keeps():
    rng = np.random.default_rng(7)
    past = _shop(20_000, rng).with_columns(
        revenue_180d=pl.when(pl.col("user") < 16_000).then("revenue_180d")
    )
    index = incr.surrogate.fit(
        past,
        outcome="revenue_180d",
        short_term=["revenue_14d", "bought_14d"],
        covariate=["pre_revenue"],
        missing="skip",
    )
    spec = incr.Spec(arm="arm", control="control")
    this_test = _shop(8000, rng, more_buyers=0.03).drop("revenue_180d")
    experiments = {
        "coupon": _shop(20_000, rng, more_buyers=0.04),
        "paywall": _shop(20_000, rng, more_buyers=-0.03),
        "bundles": _shop(20_000, rng, bigger=0.25),
        "onboarding": _shop(20_000, rng, more_buyers=0.06),
    }
    before = _row(index, this_test, spec)
    check = incr.surrogate.check(index, experiments, spec=spec, better="higher")
    assert_frame_equal(_row(index, this_test, spec), before)
    fit = check.slope()
    assert (fit.reason, fit.experiments) == (None, 4)
    shown = f"was {fit.slope:.2f} times the index's ({fit.lower:.2f} to {fit.upper:.2f})"
    assert shown in str(check)
    assert shown in check.said()
    assert "this row does not use it" in check.said()
