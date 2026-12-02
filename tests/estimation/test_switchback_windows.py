import math
from fractions import Fraction

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from increment.estimation.switchback_windows import (
    merge_arm_moments,
    merge_moments,
    moments,
    series_moments,
    window_arm_spread,
    window_difference,
    window_forecast_adjusted,
    window_ratio,
)

A = ((True, True, False, False), (10, 12, 7, 9))  # τ=3, s1²=s0²=2
B = ((True, True, True, False, False), (5, 9, 7, 4, 6))  # τ=2, s1²=4, s0²=2
SA = series_moments(*A)  # τ=3, s1²=s0²=2, V_A=2
SB = series_moments(*B)  # τ=2, s1²=4, s0²=2, V_B=7/3


def test_two_units_weighted_by_retained_windows():
    fit = window_difference((SA, SB))
    assert fit.center == Fraction(22, 9)
    assert fit.se == pytest.approx(math.sqrt(271 / 243), rel=1e-15)
    assert fit.dof == pytest.approx(73441 / 15233, rel=1e-15)


def test_one_series_is_the_shared_variant():
    fit = window_difference((SA,))
    # dof = 2²/(1/1+1/1)
    assert fit.center == 3
    assert fit.se is not None
    assert fit.se**2 == pytest.approx(2.0)
    assert fit.dof == pytest.approx(2.0)


def test_arm_spread_is_sample_variance_per_arm():
    assert window_arm_spread((SA,), ratio=False) == ((2, Fraction(2), 2, Fraction(2)),)


def test_zero_spread_keeps_point_and_reason():
    fit = window_difference((series_moments((True, True, False, False), (5, 5, 3, 3)),))
    assert fit.center == 2
    assert fit.se == 0
    assert fit.dof is None
    assert fit.reason == "zero_standard_error"


def test_large_offset_keeps_unit_difference():
    shift = 10**12
    moved = window_difference((series_moments(A[0], tuple(v + shift for v in A[1])),))
    base = window_difference((SA,))
    assert (moved.center, moved.se, moved.dof) == (base.center, base.se, base.dof)


def test_forecast_uncorrelated_within_arms_reproduces_difference_point():
    # within-arm cov(f, y) = 0
    arms, y, f = (True,) * 3 + (False,) * 3, (10, 12, 11, 7, 9, 8), (1, 1, 2, 1, 1, 2)
    assert window_forecast_adjusted((arms,), (y,), (f,)).center == Fraction(3)


def test_lin_adjusted_matches_hand_derived_hc2():
    # Treated: ȳ=7/3, β=3/2, HC2 variance 1/18.
    # Control: ȳ=4/3, β=1, HC2 variance 2/9. Forecast mean 1 in every arm.
    arms, y, f = (True,) * 3 + (False,) * 3, (1, 2, 4, 0, 2, 2), (0, 1, 2, 0, 1, 2)
    fit = window_forecast_adjusted((arms,), (y,), (f,))
    assert fit.center == 1
    assert fit.se == pytest.approx(math.sqrt(5 / 18), rel=1e-15)
    assert fit.dof == pytest.approx(25 / 17, rel=1e-15)


def test_constant_forecast_within_an_arm_is_rank_deficient():
    arms = (True,) * 3 + (False,) * 3
    fit = window_forecast_adjusted((arms,), ((10, 12, 11, 7, 9, 8),), ((1,) * 6,))
    assert fit.reason == "rank_deficient"


def test_lin_with_two_windows_in_an_arm_is_insufficient():
    fit = window_forecast_adjusted((A[0],), (A[1],), ((1, 2, 3, 4),))
    assert fit.reason == "insufficient_replicates"


def test_ratio_of_retained_totals_per_arm():
    series = series_moments((True, True, False, False), (4, 6, 2, 2), (2, 2, 2, 2))
    fit = window_ratio((series,), alpha=0.05)
    assert fit.center == Fraction(10, 4) - Fraction(4, 4)


def test_ratio_zero_spread_keeps_point_and_center():
    series = series_moments((True, True, False, False), (4, 4, 2, 2), (2, 2, 2, 2))
    fit = window_ratio((series,), alpha=0.05)
    assert fit.point == 1
    assert fit.center == 1
    assert fit.se is None
    assert fit.dof is None
    assert fit.reason == "zero_spread"


def test_ratio_rejects_zero_denominator_arm():
    series = series_moments((True, True, False, False), (4, 6, 2, 2), (0, 0, 2, 2))
    fit = window_ratio((series,), alpha=0.05)
    assert fit.reason == "zero_denominator"
    assert fit.arm == "treatment"


def test_ratio_rejects_weak_denominator_arm():
    # Treated denominators (1, 3) have squared CV 1/4 against t_{0.975, 1}² ≈ 161.
    series = series_moments((True, True, False, False), (4, 6, 2, 2), (1, 3, 2, 2))
    fit = window_ratio((series,), alpha=0.05)
    assert fit.reason == "weak_denominator"
    assert fit.arm == "treatment"


@pytest.mark.parametrize("alpha", [0.0, 1.0])
def test_ratio_rejects_alpha_outside_unit_interval(alpha):
    series = series_moments((True, True, False, False), (4, 6, 2, 2), (2, 2, 2, 2))
    assert window_ratio((series,), alpha=alpha).reason == "invalid_input"


@given(st.lists(st.integers(-(10**6), 10**6), min_size=2, max_size=12), st.integers(1, 11))
def test_merged_partitions_match_whole_series(values, cut):
    assume(cut < len(values))
    assert merge_moments(moments(values[:cut]), moments(values[cut:])) == moments(values)


@given(
    st.lists(
        st.tuples(st.integers(-(10**6), 10**6), st.integers(1, 10**3)),
        min_size=2,
        max_size=12,
    ),
    st.integers(1, 11),
)
def test_merged_ratio_partitions_match_whole_series(pairs, cut):
    assume(cut < len(pairs))
    arms = (True,) * len(pairs)
    y = tuple(p[0] for p in pairs)
    d = tuple(p[1] for p in pairs)
    whole = series_moments(arms, y, d).treated
    left = series_moments(arms[:cut], y[:cut], d[:cut]).treated
    right = series_moments(arms[cut:], y[cut:], d[cut:]).treated
    assert merge_arm_moments(left, right) == whole


@given(st.permutations(range(5)))
def test_estimate_is_invariant_to_window_order(perm):
    arms, y = B
    permuted = series_moments(tuple(arms[i] for i in perm), tuple(y[i] for i in perm))
    assert window_difference((permuted,)) == window_difference((SB,))
