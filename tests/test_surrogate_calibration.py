"""The slope that past experiments teach an index, and what the check says of it."""

import math

import numpy as np
import pytest
from scipy import stats

import increment as incr
from increment.surrogate.record import ArmGap
from increment.surrogate.slope import held, learn
from tests.surrogate_support import ARMS, FIT, checked_world, experiment, world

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


def test_a_check_prints_its_slope_and_changes_no_number_of_a_row():
    check = checked_world()
    bare = incr.surrogate.fit(world(-4, n=20000).filter(arm="c"), **FIT)
    found = check.slope()
    assert found.experiments == 12
    shown = f"was {found.slope:.2f} times the index's ({found.lower:.2f} to {found.upper:.2f})"
    assert shown in str(check)
    rows = [
        incr.analyze(experiment(), metrics=[incr.long_term(index)], **ARMS).rows
        for index in (bare, bare.with_check(check))
    ]
    assert rows[0] == rows[1]
