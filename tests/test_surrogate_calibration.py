"""The slope that past experiments teach an index, and what it says of the outcome."""

import math
import re

import pytest
from scipy import stats

from increment.surrogate.record import ArmGap, ExperimentGap, IndexCheck
from increment.surrogate.slope import Slope, learn


def _arm(experiment, x, sx, y, sy, *, log=True, call="inconclusive", c=0.0):
    """One arm: its index x and outcome y with their errors, and the covariance c of the two.
    On the lift too, unless `log` is off."""
    gap = math.sqrt(sx * sx + sy * sy - 2 * c)
    lift = (y, sy, x, sx, gap) if log else (None, None, None, None, None)
    return ArmGap(
        experiment,
        "t",
        1,
        1,
        y,
        sy,
        x,
        sx,
        gap,
        lift[0],
        lift[1],
        lift[2],
        lift[3],
        lift[4],
        "inconclusive",
        call,
    )


def _exact(experiments=5, arms=2, slope=0.5, bump=0.0, **given):
    """Arms whose outcome is the slope times the index, with tiny errors: each experiment has
    `arms` of them, and the first arm of the first experiment is moved off the line by `bump`."""
    return [
        _arm(f"e{k}", x, 1e-4, slope * x + (bump if k == j == 0 else 0.0), 1e-4, **given)
        for k in range(experiments)
        for j in range(arms)
        for x in [0.3 + 0.1 * k + 0.05 * j]
    ]


def test_the_slope_of_arms_on_a_line_is_the_line_and_every_arm_is_held():
    fit = learn(_exact(), 0.05)
    assert fit.reason is None
    assert (fit.experiments, fit.arms) == (5, 10)
    assert fit.slope == pytest.approx(0.5, abs=1e-3)
    assert fit.spread < 1e-3
    assert fit.held == (10, 10)


def test_an_arm_off_the_line_is_not_held_by_the_slope_of_the_others():
    fit = learn(_exact(bump=0.3), 0.05)
    inside, read = fit.held
    assert read == 10
    assert inside < read


def test_the_interval_is_the_slope_plus_or_minus_t_times_the_error_leaving_one_experiment_out():
    arms = _exact(bump=0.3)
    fit = learn(arms, 0.05)
    names = sorted({one.experiment for one in arms})
    left = [learn([one for one in arms if one.experiment != k], 0.05).slope for k in names]
    K, mean = len(names), sum(left) / len(names)
    se = math.sqrt((K - 1) / K * sum((b - mean) ** 2 for b in left))
    assert fit.upper - fit.slope == pytest.approx(stats.t.isf(0.025, K - 1) * se)
    assert fit.slope - fit.lower == pytest.approx(fit.upper - fit.slope)


def test_an_index_that_moved_less_than_its_error_is_refused_though_its_sum_is_positive():
    arms = [
        _arm(f"e{k}", math.sqrt(1.1) * 0.1, 0.1, 0.05, 1e-4) for k in range(5) for _ in range(2)
    ]
    fit = learn(arms, 0.05)
    assert fit.reason == "index_barely_moved"
    assert fit.slope is None


def test_the_slope_is_learned_on_the_log_lift_where_an_arm_has_one_and_on_the_difference_else():
    assert learn(_exact(log=False), 0.05).scale == "diff"
    assert learn(_exact(), 0.05).scale == "lift"


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (_exact(experiments=3), "too_few_experiments"),
        # an index that hardly moved: its changes sit inside their own errors
        ([_arm(f"e{k}", 0.0, 0.5, 0.0, 0.5) for k in range(5)], "index_barely_moved"),
    ],
)
def test_a_slope_is_refused_with_the_reason_and_nothing_held(data, reason):
    fit = learn(data, 0.05)
    assert fit.reason == reason
    assert fit.slope is None and fit.held is None


@pytest.mark.parametrize(
    ("calls", "one_way"),
    [
        (("higher",), True),
        (("lower",), True),
        (("higher", "lower"), False),
        (("higher", "inconclusive"), False),
    ],
)
def test_the_arms_move_the_index_one_way_only_when_they_all_call_it_the_same(calls, one_way):
    arms = [
        _arm(f"e{k}", 0.3 + 0.1 * k, 1e-4, 0.5 * (0.3 + 0.1 * k), 1e-4, call=calls[k % len(calls)])
        for k in range(5)
    ]
    assert learn(arms, 0.05).one_way is one_way


def test_the_least_index_effect_is_the_closed_form_and_none_where_the_slope_is_too_small():
    t = stats.t.isf(0.025, 5)
    fit = Slope("lift", 6, 12, 0.5, 0.1, 0.3, 0.7, 0.2, 0.01)
    assert fit.least_effect(0.05) == pytest.approx(t * 0.2 / math.sqrt(0.25 - (t * 0.1) ** 2))
    assert Slope("lift", 6, 12, 0.1, 0.1, 0.0, 0.3, 0.2, 0.01).least_effect(0.05) is None


def test_the_sentence_quotes_the_slope_with_its_interval_and_says_the_row_does_not_use_it():
    arms = _exact()
    experiments = tuple(
        ExperimentGap(f"e{k}", 2, 1, 1, None, None, 0.0, 0.1, None, None) for k in range(5)
    )
    check = IndexCheck("y", ("s1",), 0.0, (1.0,), 0.05, None, tuple(arms), experiments)
    said = check.said()
    assert "this row does not use it" in said
    shown = float(re.search(r"was ([-\d.]+) times", said)[1])
    assert shown == pytest.approx(learn(arms, 0.05).slope, abs=0.005)
