import itertools
import math
from fractions import Fraction

import numpy as np
import pytest
import scipy.stats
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
    # A forecast that differs only between units is still constant within each of them.
    fit = window_forecast_adjusted(
        (arms,) * 2, ((10, 12, 11, 7, 9, 8),) * 2, ((1,) * 6, (0, 2, 5, 4, 4, 4))
    )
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
    # Within-arm cov(f, y) = 0 in both series, so both slopes are zero.
    rows = (
        ((True,) * 3 + (False,) * 3, (10, 12, 11, 7, 9, 8), (1, 1, 2, 1, 1, 2)),
        ((True,) * 4 + (False,) * 3, (5, 6, 7, 4, 7, 9, 8), (1, 1, 2, 2, 1, 1, 2)),
    )
    fit = window_forecast_adjusted(
        tuple(r[0] for r in rows), tuple(r[1] for r in rows), tuple(r[2] for r in rows)
    )
    diff = window_difference(tuple(series_moments(arms, y) for arms, y, _ in rows))
    # Alone, series 1 has a window of leverage 1; the second series shares the slope.
    assert fit.reason is None
    assert fit.center == diff.center


def test_lin_two_series_pools_hc2_variance_and_dof():
    # Forecast mean 1 in every arm, so the center averages the arm means: (1 + 2/3)/2.
    # Shared slopes are 2 treated and 1 control, with Sxx = 4: leverages 7/12, 1/3, 7/12.
    # Treated residuals (2, -1, -1)/3 and (0, -1, 1) give variances 1/24 and 13/120; control
    # residuals (-1, 2, -1)/3 give 1/30 twice. Total 13/60, on 3 - 1 - 1/2 df per term.
    arms = ((True,) * 3 + (False,) * 3,) * 2
    outcomes = ((1, 2, 4, 0, 2, 2), (0, 1, 5, 0, 2, 2))
    forecasts = ((0, 1, 2, 0, 1, 2),) * 2
    fit = window_forecast_adjusted(arms, outcomes, forecasts)
    assert fit.reason is None
    assert fit.center == Fraction(5, 6)
    assert fit.se == pytest.approx(math.sqrt(13 / 60), rel=1e-12)
    assert fit.dof == pytest.approx(507 / 113, rel=1e-12)


def _least_squares_reference(rows):
    """Point, SE and dof from one regression per arm: y on unit dummies and the forecast."""
    shares = np.array([len(y) for _, y, _ in rows]) / sum(len(y) for _, y, _ in rows)
    units = np.repeat(np.arange(len(rows)), [len(y) for _, y, _ in rows])
    flags, outcomes, forecasts = (np.concatenate([row[i] for row in rows]) for i in range(3))
    contrast = np.append(shares, shares @ [np.mean(f) for _, _, f in rows])
    point, variances, dofs = 0.0, [], []
    for arm, sign in ((True, 1), (False, -1)):
        of, y, f = units[flags == arm], outcomes[flags == arm], forecasts[flags == arm]
        design = np.column_stack([of[:, None] == np.arange(len(rows)), f]).astype(float)
        coef = np.linalg.lstsq(design, y, rcond=None)[0]
        inverse = np.linalg.pinv(design)
        slack = 1 - np.diag(design @ inverse)
        terms = (contrast @ inverse) ** 2 * (y - design @ coef) ** 2 / slack
        point += sign * (contrast @ coef)
        variances.extend(np.bincount(of, terms))
        dofs.extend(np.bincount(of) - 1 - 1 / len(rows))
    variance = sum(variances)
    dof = variance**2 / sum(v * v / d for v, d in zip(variances, dofs, strict=True))
    return point, math.sqrt(variance), dof


_LONG = ((True,) * 5 + (False,) * 3, (9, 4, 7, 12, 6, 3, 8, 5), (4, 1, 3, 7, 2, 1, 5, 2))
_MIDDLE = ((True,) * 4 + (False,) * 3, (21, 15, 18, 17, 11, 16, 12), (9, 5, 8, 6, 4, 8, 3))
_SHORT = ((True,) * 3 + (False,) * 3, (2, 6, 3, 1, 2, 5), (0, 3, 2, 1, 0, 4))


@pytest.mark.parametrize(
    "third",
    [
        _SHORT,
        # Exactly two treated windows.
        (_SHORT[0][1:], _SHORT[1][1:], _SHORT[2][1:]),
        (*_SHORT[:2], (2,) * 6),
    ],
    ids=["uneven", "two-window-unit", "constant-forecast-unit"],
)
def test_forecast_adjustment_matches_unit_dummy_regression(third):
    rows = (_LONG, _MIDDLE, third)
    fit = window_forecast_adjusted(
        [arms for arms, _, _ in rows], [y for _, y, _ in rows], [f for _, _, f in rows]
    )
    assert fit.reason is None
    assert (fit.point, fit.se, fit.dof) == pytest.approx(_least_squares_reference(rows), rel=1e-9)


def test_forecast_adjustment_has_no_bias_that_survives_adding_units():
    # No effect, and the outcome is the squared forecast. One unit takes each of the 56 ways to
    # treat 3 of 8 windows, so arm forecast means average out to the units' own. A slope per
    # unit instead averages 56 separate biases, which copies of these units would not shrink.
    forecast = tuple(range(8))
    draws = [
        tuple(window in treated for window in forecast)
        for treated in itertools.combinations(forecast, 3)
    ]
    outcome = tuple(f * f for f in forecast)
    fit = window_forecast_adjusted(draws, (outcome,) * len(draws), (forecast,) * len(draws))
    assert fit.reason is None
    assert fit.center == 0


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
    fit = window_ratio((series,) * 2, alpha=0.05)
    assert fit.reason == "zero_denominator"
    assert fit.arm == "treatment"


def test_ratio_is_available_when_only_one_unit_has_a_zero_denominator():
    # Control totals combine to (16 + 0)/2 over (10 + 0)/2, so the ratio is 8/5; treated is 21/10.
    idle = series_moments(_STEADY[0], (21, 19, 23, 0, 0, 0), (10, 10, 10, 0, 0, 0))
    fit = window_ratio((series_moments(*_STEADY), idle), alpha=0.05)
    assert fit.reason is None
    assert fit.center == Fraction(1, 2)


@pytest.mark.parametrize(
    ("denominators", "units", "arm"),
    [
        # Squared CV 1/4 against t_{0.975, 1}² ≈ 161.
        ((1, 3, 2, 2), 1, "treatment"),
        # Two units at weight 1/2 combine to 1/8 on 2 dof, against t_{0.975, 2}² ≈ 18.5.
        ((2, 2, 1, 3), 2, "control"),
    ],
)
def test_ratio_rejects_weak_denominator_arm(denominators, units, arm):
    series = series_moments((True, True, False, False), (4, 6, 2, 3), denominators)
    fit = window_ratio((series,) * units, alpha=0.05)
    assert fit.point is not None
    assert fit.se is None
    assert fit.reason == "weak_denominator"
    assert fit.arm == arm


def _ratio_reference(series):
    """Ratio of weighted arm totals: contributions (y - R d) / D, centred within each series."""
    total = sum(len(ys) for _, ys, _ in series)
    center = Fraction(0)
    terms = []
    for arm, sign in ((True, 1), (False, -1)):
        rows = [
            (
                Fraction(len(ys), total),
                [Fraction(y) for y, flag in zip(ys, flags, strict=True) if flag == arm],
                [Fraction(d) for d, flag in zip(ds, flags, strict=True) if flag == arm],
            )
            for flags, ys, ds in series
        ]
        level = sum(w * sum(d) / len(d) for w, _, d in rows)
        rate = sum(w * sum(y) / len(y) for w, y, _ in rows) / level
        center += sign * rate
        for weight, y, d in rows:
            n = len(y)
            contrib = [(a - rate * b) / level for a, b in zip(y, d, strict=True)]
            mean = sum(contrib) / n
            spread = sum((c - mean) ** 2 for c in contrib) / (n - 1)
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


# Control denominators (9, 10, 11): squared CV of the mean 2/(3·2·10²) = 1/300 on 2 dof.
_STEADY = ((True,) * 3 + (False,) * 3, (21, 19, 23, 14, 18, 16), (10, 10, 10, 9, 10, 11))
# Exactly two control windows, (8, 12): squared CV of the mean 8/(2·1·10²) = 1/25 on 1 dof.
_THIN = ((True,) * 4 + (False,) * 2, (21, 19, 23, 20, 13, 18), (10, 10, 10, 10, 8, 12))


# Denominator level four times _STEADY's in both arms, with different ratios.
_LARGE = ((True,) * 3 + (False,) * 3, (110, 120, 100, 84, 80, 88), (40,) * 6)


@pytest.mark.parametrize(
    ("rows", "center", "variance", "dof"),
    [
        # Treated 21/10, sum of squares 8. Control 16/10, with 8 - 2(1.6)(2) + (1.6)²(2) = 6.72.
        # Each term is its sum of squares over 10²·2·3 on 2 dof.
        ((_STEADY,), 21 / 10 - 16 / 10, 14.72 / 600, 14.72**2 / ((8**2 + 6.72**2) / 2)),
        # Treated (21 + 110)/(10 + 40), sums of squares 8 and 200.
        # Control (16 + 84)/(10 + 40) = 2, with 8 - 2(2)(2) + 2²(2) = 8, and 32.
        # Each term is (1/2)² of its sum of squares over 25²·2·3 on 2 dof. The average of the
        # units' own ratios would give 0.575.
        (
            (_STEADY, _LARGE),
            131 / 50 - 2,
            248 / 4 / 3750,
            248**2 / ((8**2 + 200**2 + 8**2 + 32**2) / 2),
        ),
    ],
    ids=["one-unit", "two-levels"],
)
def test_ratio_matches_hand_arithmetic(rows, center, variance, dof):
    fit = window_ratio(tuple(series_moments(*row) for row in rows), alpha=0.05)
    assert fit.reason is None
    assert (fit.point, fit.se, fit.dof) == pytest.approx(
        (center, math.sqrt(variance), dof), rel=1e-12
    )


def test_ratio_has_no_bias_that_survives_adding_units():
    # Every window expects 10 over 2 in both arms, so the effect is zero. The two control
    # denominators take each pair from {1, 3} equally often, unrelated to the numerator.
    # The units' own control ratios 10, 5, 5 and 10/3 average 35/6, a bias of -5/6 at any count.
    flags = (True,) * 4 + (False,) * 2
    units = [
        series_moments(flags, (9, 11, 9, 11, 9, 11), (2, 2, 2, 2, first, second))
        for first in (1, 3)
        for second in (1, 3)
    ]
    fit = window_ratio(units * 10, alpha=0.05)
    assert fit.reason is None
    assert fit.center == 0


def test_ratio_is_available_when_one_of_many_units_has_two_dispersed_windows():
    rows = (_STEADY,) * 9 + (_THIN,)
    center, variance, dof = _ratio_reference(rows)
    fit = window_ratio(tuple(series_moments(*row) for row in rows), alpha=0.05)
    assert fit.reason is None
    assert fit.center == center
    assert fit.se == pytest.approx(math.sqrt(variance), rel=1e-12)
    assert fit.dof == pytest.approx(dof, rel=1e-12)


@pytest.mark.parametrize(
    ("rows", "relative_variance", "dof"),
    [
        ((_STEADY,), 1 / 300, 2),
        ((_THIN,), 1 / 25, 1),
        # Weights are 1/10 each: (9/300 + 1/25)/100 = 7/10⁴, and
        # (7/100)² / (9·(1/300)²/2 + (1/25)²/1) = 98/33 dof.
        ((_STEADY,) * 9 + (_THIN,), 7 / 10**4, 98 / 33),
        # Only _STEADY varies: (1/2)²·2/(3·2) over the combined mean 25².
        ((_STEADY, _LARGE), 1 / 7500, 2),
    ],
    ids=["one-steady-unit", "one-thin-unit", "combined", "two-levels"],
)
def test_ratio_denominator_turns_weak_at_its_combined_t_threshold(rows, relative_variance, dof):
    series = tuple(series_moments(*row) for row in rows)
    threshold = 2 * scipy.stats.t.sf(1 / math.sqrt(relative_variance), dof)
    assert window_ratio(series, alpha=threshold * (1 + 1e-6)).reason is None
    weak = window_ratio(series, alpha=threshold * (1 - 1e-6))
    assert (weak.reason, weak.arm) == ("weak_denominator", "control")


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
