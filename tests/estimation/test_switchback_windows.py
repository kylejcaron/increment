import math
from fractions import Fraction

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from increment.errors import CodedError
from increment.estimation.switchback_windows import (
    merge_arm_moments,
    merge_moments,
    moments,
    series_moments,
    window_arm_spread,
    window_control_moments,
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


def test_lin_leverage_one_keeps_point_and_reason():
    # Treated forecast (0, 0, 1) has within-arm leverage 1 at its third window.
    arms, y, f = (True,) * 3 + (False,) * 3, (1, 2, 4, 0, 2, 2), (0, 0, 1, 0, 1, 2)
    fit = window_forecast_adjusted((arms,), (y,), (f,))
    assert fit.reason == "high_leverage"
    assert fit.point is not None
    assert fit.center is not None
    assert fit.se is None


def test_lin_two_series_uncorrelated_forecast_matches_difference_center():
    # Within-arm cov(f, y) = 0 in both series, so each Lin intercept is its arm mean.
    rows = (
        ((True,) * 3 + (False,) * 3, (10, 12, 11, 7, 9, 8), (1, 1, 2, 1, 1, 2)),
        ((True,) * 4 + (False,) * 3, (5, 6, 7, 4, 7, 9, 8), (1, 1, 2, 2, 1, 1, 2)),
    )
    fit = window_forecast_adjusted(
        tuple(r[0] for r in rows), tuple(r[1] for r in rows), tuple(r[2] for r in rows)
    )
    diff = window_difference(tuple(series_moments(arms, y) for arms, y, _ in rows))
    assert fit.reason == "high_leverage"
    assert fit.center == diff.center


def test_lin_two_series_pools_hc2_variance_and_dof():
    # Forecasts (0, 1, 2) give max leverage 5/6. Series 1 is the hand case (intercepts
    # 7/3 and 4/3, HC2 variances 1/18 and 2/9); series 2 treated y=(0, 1, 5) has intercept
    # 2 and variance 1/2. Weights 1/2 give center 5/6, variance 1/4 and dof 54/19 (df 1 per arm).
    arms = ((True,) * 3 + (False,) * 3,) * 2
    outcomes = ((1, 2, 4, 0, 2, 2), (0, 1, 5, 0, 2, 2))
    forecasts = ((0, 1, 2, 0, 1, 2),) * 2
    fit = window_forecast_adjusted(arms, outcomes, forecasts)
    assert fit.reason is None
    assert fit.center == Fraction(5, 6)
    assert fit.se == pytest.approx(0.5, rel=1e-12)
    assert fit.dof == pytest.approx(54 / 19, rel=1e-12)


def test_lin_centers_arm_intercepts_at_pooled_forecast_mean():
    # Arm forecast means 1 and 2 sit either side of the pooled mean 3/2, with slopes 3/2 and 1.
    # Intercepts at 3/2: treated 7/3 + (3/2)(1/2) = 37/12, control 4/3 - 1/2 = 5/6.
    # HC2 variances 11/144 and 11/36 give se sqrt(55/144) and Satterthwaite dof 25/17.
    arms = ((True,) * 3 + (False,) * 3,)
    outcomes = ((1, 2, 4, 0, 2, 2),)
    forecasts = ((0, 1, 2, 1, 2, 3),)
    fit = window_forecast_adjusted(arms, outcomes, forecasts)
    assert fit.reason is None
    assert fit.center == Fraction(9, 4)
    assert fit.se == pytest.approx(math.sqrt(55 / 144), rel=1e-12)
    assert fit.dof == pytest.approx(25 / 17, rel=1e-12)


def test_lin_asymmetric_residuals_pin_hc2_weight_sign():
    # Treated f=(0,1,2,3), y=(0,1,1,4); control f=(1,2,3,4), y=(2,2,3,3). Pooled mean 2.
    # Intercepts 21/10 and 23/10 give center -1/5. Asymmetric treated residuals pin the
    # HC2 weight sign: variances 883/2100 and 47/2100; Satterthwaite df 2 per arm.
    arms = ((True,) * 4 + (False,) * 4,)
    outcomes = ((0, 1, 1, 4, 2, 2, 3, 3),)
    forecasts = ((0, 1, 2, 3, 1, 2, 3, 4),)
    fit = window_forecast_adjusted(arms, outcomes, forecasts)
    assert fit.reason is None
    assert fit.center == Fraction(-1, 5)
    assert fit.se == pytest.approx(math.sqrt(31 / 70), rel=1e-12)
    assert fit.dof == pytest.approx(864900 / 390949, rel=1e-12)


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


def _ratio_reference(series):
    """Linearised ratio per arm: contributions (y - r d) / dbar, Satterthwaite dof."""
    total = sum(len(ys) for _, ys, _ in series)
    center = Fraction(0)
    terms = []
    for flags, ys, ds in series:
        weight = Fraction(len(ys), total)
        for arm, sign in ((True, 1), (False, -1)):
            ids = [i for i, flag in enumerate(flags) if flag == arm]
            y = [Fraction(ys[i]) for i in ids]
            d = [Fraction(ds[i]) for i in ids]
            n = len(y)
            rate = sum(y) / sum(d)
            dbar = sum(d) / n
            contrib = [(a - rate * b) / dbar for a, b in zip(y, d, strict=True)]
            mean = sum(contrib) / n
            spread = sum((c - mean) ** 2 for c in contrib) / (n - 1)
            center += sign * weight * rate
            terms.append((weight, spread / n, n - 1))
    variance = sum(w * w * v for w, v, _ in terms)
    dof = variance**2 / sum(w**4 * v * v / df for w, v, df in terms)
    return center, variance, float(dof)


def test_ratio_matches_linearised_reference_across_series():
    rows = (
        (
            (True, True, True, False, False, False),
            (101, 103, 104, 99, 101, 100),
            (100, 101, 102, 100, 101, 102),
        ),
        (
            (True, True, False, False, False),
            (100, 103, 99, 101, 100),
            (100, 101, 100, 101, 102),
        ),
    )
    center, variance, dof = _ratio_reference(rows)
    fit = window_ratio(tuple(series_moments(*row) for row in rows), alpha=0.05)
    assert fit.reason is None
    assert fit.center == center
    assert fit.se == pytest.approx(math.sqrt(variance), rel=1e-12)
    assert fit.dof == pytest.approx(dof, rel=1e-12)


def test_ratio_guard_uses_each_arms_own_replicates():
    # Treated (n=2) has squared CV about 2.5e-5, which passes t_{0.975, 1}².
    # Control (n=4) has squared CV 1/60: t_{0.975, 3}²/60 < 1 passes, while
    # t_{0.975, 1}²/60 >= 1 would refuse it.
    series = series_moments(
        (True, True, False, False, False, False),
        (100, 100, 14, 18, 22, 27),
        (100, 101, 7, 9, 11, 13),
    )
    fit = window_ratio((series,), alpha=0.05)
    assert fit.reason is None
    assert fit.se is not None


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


ALIGNMENT = "estimation.switchback.window_alignment"


@pytest.mark.parametrize(
    ("build", "lengths"),
    [
        (lambda: series_moments((True, False, True), (1, 2)), (3, 2)),
        (lambda: series_moments((True, False), (1, 2), (1,)), (2, 2, 1)),
        (lambda: window_forecast_adjusted(((True, False),), ((1, 2),), ((1,),)), (2, 2, 1)),
        (lambda: window_forecast_adjusted(((True,),), ((1, 2),), ((1,),)), (1, 2, 1)),
    ],
)
def test_misaligned_windows_refuse_with_the_alignment_code(build, lengths):
    with pytest.raises(CodedError) as exc:
        build()
    assert exc.value.code == ALIGNMENT
    assert exc.value.context["lengths"] == lengths


def test_merging_a_denominator_partition_with_a_bare_one_refuses():
    with_denominators = series_moments((True, False), (1, 2), (1, 1)).treated
    bare = series_moments((True, False), (1, 2)).treated
    with pytest.raises(CodedError) as exc:
        merge_arm_moments(with_denominators, bare)
    assert exc.value.code == "estimation.switchback.denominators_mixed"


def test_ratio_without_denominators_refuses_with_the_required_code():
    series = series_moments((True, True, False, False), (1, 2, 3, 4))
    with pytest.raises(CodedError) as exc:
        window_ratio((series,), alpha=0.05)
    assert exc.value.code == "estimation.switchback.denominators_required"


A6 = ((True, True, False, False, False, False), (10, 12, 7, 9, 8, 8))  # control mean 8, s0² = 2/3
B6 = ((True, True, True, False, False, False), (5, 9, 7, 4, 6, 5))  # control mean 5, s0² = 1


def test_window_control_moments_two_stores():
    # w = 1/2: μ̂_C = 13/2; var_c = ¼(1/6 + 1/3) = 1/8; cov = −1/8; var_a = ¼(1 + 1/6 + 4/3 + 1/3) = 17/24
    series = (series_moments(*A6), series_moments(*B6))
    assert window_control_moments(series) == (
        Fraction(13, 2),
        Fraction(17, 24),
        Fraction(1, 8),
        Fraction(-1, 8),
    )
