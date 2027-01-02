"""The programme model matches a dense grid, and stays finite and stable."""

from math import isfinite, sqrt

import numpy as np
import pytest
from scipy.special import ndtri

from increment.program import effects

from .program_support import CASES


def _fit(case, weights=None):
    return effects.fit(CASES[case]["y"], CASES[case]["se"], weights)


def _width(case):
    expected = CASES[case]["next_effect"]
    return expected["upper"] - expected["lower"]


@pytest.mark.parametrize("case", ["mixed_sizes", "big_winners"])
def test_the_next_effect_matches_a_dense_grid(case):
    expected = CASES[case]["next_effect"]
    got = _fit(case)
    width = _width(case)
    assert got.chance_above_zero == pytest.approx(expected["probability_increase"], abs=3e-3)
    assert (got.next_lower, got.next_upper) == pytest.approx(
        (expected["lower"], expected["upper"]), abs=3e-3 * width
    )


@pytest.mark.parametrize("name", ["one", "two", "all"])
def test_a_total_is_near_a_dense_grids(name):
    case = CASES["mixed_sizes"]
    expected = case["weighted_total"][name]
    got = effects.fit(case["y"], case["se"], expected["weights"])
    width = expected["upper"] - expected["lower"]
    assert got.total == pytest.approx(expected["total"], abs=1e-3 * width)
    # Given the hyperparameters the total's sum is taken as Normal, so its ends are looser.
    assert (got.total_lower, got.total_upper) == pytest.approx(
        (expected["lower"], expected["upper"]), abs=0.15 * width
    )


def test_the_forecast_is_not_narrower_than_the_spread_of_precise_estimates():
    # Twelve estimates of error 1 spread by 10: their between-experiment variance is var - 1.
    y = 10 * ndtri((np.arange(1, 13) - 0.5) / 12)
    got = effects.fit(y, np.ones(12))
    tau2 = np.var(y, ddof=1) - 1
    assert got.next_upper - got.next_lower >= 2 * 1.96 * sqrt(tau2)


def test_equal_weights_give_the_mean_of_a_large_programme():
    expected = CASES["big_winners"]["average_effect"]
    n = len(CASES["big_winners"]["y"])
    got = _fit("big_winners", [1.0] * n)
    width = expected["upper"] - expected["lower"]
    assert got.total / n == pytest.approx(expected["estimate"], abs=1e-3 * width)


def test_a_precisely_measured_launch_counts_as_measured():
    y, se = [0.5, -0.2, 0.1, 0.3, 2.0], [1, 1, 1, 1, 1e-4]
    got = effects.fit(y, se, [0, 0, 0, 0, 1000])
    assert got.total == pytest.approx(2000, abs=0.01)
    assert got.total_lower == pytest.approx(2000 - 0.196, abs=0.005)
    assert got.total_upper == pytest.approx(2000 + 0.196, abs=0.005)


def test_a_total_scales_with_its_units():
    case = CASES["mixed_sizes"]
    weights = case["weighted_total"]["two"]["weights"]
    base = effects.fit(case["y"], case["se"], weights)
    big = effects.fit(case["y"], case["se"], [10 * w for w in weights])
    assert (big.total, big.total_lower, big.total_upper) == pytest.approx(
        (10 * base.total, 10 * base.total_lower, 10 * base.total_upper), rel=1e-9
    )


def test_a_fit_does_not_depend_on_the_order_of_experiments():
    case = CASES["mixed_sizes"]
    base = _fit("mixed_sizes")
    reverse = slice(None, None, -1)
    got = effects.fit(case["y"][reverse], case["se"][reverse])
    assert (got.chance_above_zero, got.next_lower, got.next_upper) == pytest.approx(
        (base.chance_above_zero, base.next_lower, base.next_upper), rel=1e-6
    )
    assert got.effects == pytest.approx(base.effects[reverse], rel=1e-6)


@pytest.mark.parametrize(
    ("y", "se"),
    [
        ([0.3] * 8, [1.0] * 8),
        ([0.1, -0.2, 0.3, 0.0, -0.1, 0.2, -0.3, 1e6], [1.0] * 8),
        (
            [0.002, -0.01, 0.03, 0.2, -0.5, 2.0, -8.0, 40.0],
            [1e-3, 1e-2, 0.03, 0.3, 1, 10, 1e2, 1e3],
        ),
        ([1.0, 1.0], [1.0, 1.0]),
        ([0.5, -0.2], [1.0, 300.0]),
    ],
    ids=["all-equal", "one-enormous", "se-across-six-decades", "two-equal", "far-apart"],
)
def test_odd_programmes_stay_finite(y, se):
    for scale in (1e-12, 1.0, 1e12):
        got = effects.fit([scale * v for v in y], [scale * s for s in se], [1.0] * len(y))
        assert 0.0 <= got.chance_above_zero <= 1.0
        assert got.next_lower < got.next_upper
        numbers = (got.next_lower, got.next_upper, got.total, got.total_lower, got.total_upper)
        assert all(map(isfinite, [*numbers, *got.effects]))


def test_the_units_of_the_estimates_do_not_change_the_answer_beyond_scale():
    y, se = [1, 3, -2, 5], [1, 1, 1, 1]
    unit = effects.fit(y, se)
    tiny = effects.fit([v * 1e-12 for v in y], [s * 1e-12 for s in se])
    assert tiny.chance_above_zero == pytest.approx(unit.chance_above_zero, abs=1e-9)
    assert (tiny.next_lower * 1e12, tiny.next_upper * 1e12) == pytest.approx(
        (unit.next_lower, unit.next_upper), rel=1e-6
    )
