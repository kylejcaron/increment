"""Additive residual quadratics keep the variance the supplied floats represent.

Expected values are hand-derived from exact rationals or follow from the
construction. They do not re-evaluate the implementation's formula.
"""

from __future__ import annotations

import math
from fractions import Fraction

import pytest
from scipy.stats import t as student_t

from increment.errors import InvalidRequestError
from increment.estimation.armstats import ArmStats as _ArmStats
from increment.estimation.armstats import CenteredMoments, scaled_sqrt, welch_satterthwaite_df
from increment.estimation.cuped.scalar import NUMERATOR, CupedFit
from increment.estimation.variance import ratio_abs_diff_se, ratio_log_mean_se

H = 2.0**-26


class TestAdditiveRatioResidualIsExact:
    """1rf2: proportional arms have a zero residual, and the SE must say so."""

    def test_proportional_numerator_has_exact_zero_uncertainty(self):
        # D=(7,9), N=D: mean 8, ddof=1 var 2, cov 2 -- the residual N - D is identically 0.
        r, se = ratio_abs_diff_se(8.0, 8.0, 2.0, 2.0, 2.0, 2)
        assert r == 1.0
        assert se == 0.0

    def test_doubled_numerator_has_exact_zero_uncertainty(self):
        # N=2D=(14,18): mean 16, var 8, cov 4 -- the residual N - 2D is identically 0.
        r, se = ratio_abs_diff_se(16.0, 8.0, 8.0, 2.0, 4.0, 2)
        assert r == 2.0
        assert se == 0.0

    def test_nearby_nonproportional_numerator_keeps_positive_uncertainty(self):
        # N=(7,10): mean 8.5, var 4.5, cov 3 with D=(7,9).
        se = ratio_abs_diff_se(8.5, 8.0, 4.5, 2.0, 3.0, 2)[1]
        assert se > 0.0
        # N=(7,10), D=(7,9): R=17/16 and residual 4.5 - 2*(17/16)*3 + (17/16)**2*2 = 49/128,
        # so SE = sqrt((49/128) / (2 * 8**2)) = 7/128 exactly.
        assert se == pytest.approx(7 / 128, rel=1e-12, abs=0.0)

    @pytest.mark.parametrize("k", [1, 3, 7])
    def test_shear_numerator_by_multiples_of_denominator_keeps_contrast_and_variance(self, k):
        # N -> N + k*D shifts the ratio by k and leaves Var(N - R*D) unchanged.
        num_bar, den_bar, var_num, var_den, cov, n = 8.5, 8.0, 4.5, 2.0, 3.0, 2
        base = ratio_abs_diff_se(num_bar, den_bar, var_num, var_den, cov, n)
        shear = ratio_abs_diff_se(
            num_bar + k * den_bar,
            den_bar,
            var_num + 2 * k * cov + k * k * var_den,
            var_den,
            cov + k * var_den,
            n,
        )
        assert shear[0] == pytest.approx(base[0] + k, rel=1e-15)
        assert shear[1] == pytest.approx(base[1], rel=1e-12)


class TestCupedResidualKeepsPositiveVariance:
    """tr74: a residual of size h must keep an SE of sqrt(2)*h, not 2*h."""

    @staticmethod
    def _arm(y_var: float, cov: float, x_var: float, n: int = 2, y_ref: float = 0.0) -> _ArmStats:
        moments = CenteredMoments(
            n=n,
            variables=("x", "y"),
            ref={"x": 0.0, "y": y_ref},
            c1={("x", None): 0.0, ("y", None): 0.0},
            c2={
                ("x", "x", None): x_var * (n - 1),
                ("y", "y", None): y_var * (n - 1),
                ("x", "y", None): cov * (n - 1),
            },
            count={},
        )
        return _ArmStats.from_moments(moments, study_id="s", metric="m", group_id="g")

    def test_residual_of_fixed_slope_one_is_two_h_squared(self):
        # Y - X has values 16 -/+ h on X = -1, 1: sample variance 2h^2.
        # Var(Y) = 2+4h+2h^2, Cov(X, Y) = 2+2h, Var(X) = 2, all exact binary floats.
        arm = self._arm(y_var=2.0 + 4 * H + 2 * H * H, cov=2.0 + 2 * H, x_var=2.0)
        fit = CupedFit(theta=1.0, mean_x_pooled=0.0, arms=(arm,), family=NUMERATOR)
        assert fit.residual_var(arm, 1.0) == 2 * H * H
        # One arm holds the pooled anchor fixed, so its own slope is theta*(1-w) = 0
        # and the SE is sd(Y)/sqrt(n) = sqrt((2+4h+2h^2)/2) = 1+h.
        se = fit.adjusted_mean_se(arm)
        assert se == pytest.approx(1.0 + H, rel=1e-12)

    def test_predictor_addition_keeps_the_residual_variance(self):
        # Y -> Y + k*X with the slope moved to theta + k leaves Y - slope*X unchanged.
        # Only shifts whose stored moments stay exact in binary keep the 2h^2 term:
        # for k = 1 the residual rounds to exactly zero, and for |k| = 2 the term
        # falls below the ulp of the shifted Var(Y), so those are not used here.
        base_y, base_cov, base_x = 2.0 + 4 * H + 2 * H * H, 2.0 + 2 * H, 2.0
        for k in (-1.0, -0.5, -0.25):
            shifted = self._arm(
                y_var=base_y + 2 * k * base_cov + k * k * base_x,
                cov=base_cov + k * base_x,
                x_var=base_x,
            )
            fit = CupedFit(theta=1.0 + k, mean_x_pooled=0.0, arms=(shifted,), family=NUMERATOR)
            assert fit.residual_var(shifted, 1.0 + k) == 2 * H * H

    def test_residual_beyond_float_range_refuses_by_code(self):
        # Var(Y) = 1e308 and Var(X) = 1e300 are finite, but slope 1e10 puts
        # slope**2 * Var(X) = 1e620 into the exact residual, which no float holds.
        arm = self._arm(y_var=1e308, cov=0.0, x_var=1e300)
        fit = CupedFit(theta=1e10, mean_x_pooled=0.0, arms=(arm,), family=NUMERATOR)
        with pytest.raises(InvalidRequestError) as exc_info:
            fit.residual_var(arm, 1e10)
        assert exc_info.value.code == "estimation.cuped.cuped_adjusted_variance_not_representable"

    def test_non_finite_slope_refuses_by_the_non_finite_code(self):
        arm = self._arm(y_var=2.0, cov=1.0, x_var=2.0)
        fit = CupedFit(theta=1.0, mean_x_pooled=0.0, arms=(arm,), family=NUMERATOR)
        with pytest.raises(InvalidRequestError) as exc_info:
            fit.residual_var(arm, math.nan)
        assert exc_info.value.code == "estimation.variance.non_finite_moment"
        slope = exc_info.value.context["slope"]
        assert isinstance(slope, float) and math.isnan(slope)

    def test_welch_components_at_a_seven_h_shift_exclude_zero(self):
        """Component check: the contrast, residuals, SE and Welch df at a 7h shift.

        The lower bound is assembled here from those components. The production
        interval is not reached from these two arms, so it is not exercised.
        """
        # Both arms carry the residual above (variance 2h^2, n = 2); the treatment
        # mean is shifted by 7h. The contrast SE is sqrt(2)*h and the Welch df is 2,
        # so the lower bound diff - t_2(0.975)*SE is positive: t_2(0.975)*sqrt(2) < 7.
        y_var, cov, x_var = 2.0 + 4 * H + 2 * H * H, 2.0 + 2 * H, 2.0
        control = self._arm(y_var=y_var, cov=cov, x_var=x_var)
        treatment = self._arm(y_var=y_var, cov=cov, x_var=x_var, y_ref=7 * H)
        fit = CupedFit(theta=1.0, mean_x_pooled=0.0, arms=(control, treatment), family=NUMERATOR)
        diff = fit.adjusted_contrast(treatment, control)
        assert diff == 7 * H
        v_t = fit.residual_var(treatment, 1.0)
        v_c = fit.residual_var(control, 1.0)
        assert v_t == 2 * H * H
        assert v_c == 2 * H * H
        se = math.sqrt(v_t / treatment.n + v_c / control.n)
        assert se == pytest.approx(math.sqrt(2) * H, rel=1e-12, abs=0.0)
        df = welch_satterthwaite_df(
            v_t / treatment.n, treatment.n - 1, v_c / control.n, control.n - 1
        )
        assert df == pytest.approx(2.0, rel=1e-12)
        assert diff - student_t.isf(0.025, df) * se > 0.0


class TestLogRatioKeepsTheRepresentedCovarianceDeficit:
    """gwnk: the log Jacobian contraction keeps a covariance deficit of 2^-50."""

    @pytest.mark.parametrize("exponent", [0, 20, 100, 300])
    def test_near_proportional_cell_keeps_its_standard_error(self, exponent):
        s = 2.0**exponent
        cov = (1.0 - 2.0**-50) * s * s
        _, se = ratio_log_mean_se(10 * s, 10 * s, s * s, s * s, cov, 100, group_id="g", metric="m")
        assert se == pytest.approx(4.214684851089403e-10, rel=1e-10, abs=0.0)

    def test_exact_proportionality_is_zero_uncertainty(self):
        s = 2.0**20
        _, se = ratio_log_mean_se(
            10 * s, 10 * s, s * s, s * s, s * s, 100, group_id="g", metric="m"
        )
        assert se == 0.0


class TestUnrepresentableResultsRefuseByCode:
    """Results that overflow float refuse by code, never as a wrong value."""

    def test_ratio_that_overflows_float_refuses_even_when_its_se_is_finite(self):
        # R = 1e200 / 1e-200 overflows float64, while the residual N - R*D is finite.
        with pytest.raises(InvalidRequestError) as exc_info:
            ratio_abs_diff_se(1e200, 1e-200, 1.0, 0.0, 0.0, 100)
        assert exc_info.value.code == "estimation.variance.ratio_se_final_not_representable"

    def test_non_finite_moment_refuses_by_code_for_log_ratio(self):
        with pytest.raises(InvalidRequestError) as exc_info:
            ratio_log_mean_se(
                num_bar=1.0,
                den_bar=1.0,
                var_num=math.inf,
                var_den=1.0,
                cov_num_den=0.0,
                n=10,
                group_id="g",
                metric="m",
            )
        assert exc_info.value.code == "estimation.variance.non_finite_moment"
        assert exc_info.value.context["var_num"] == math.inf
        assert exc_info.value.context["group_id"] == "g"

    def test_non_finite_numerator_refuses_by_the_non_finite_code_for_absolute_se(self):
        with pytest.raises(InvalidRequestError) as exc_info:
            ratio_abs_diff_se(1.0, 1.0, math.inf, 1.0, 0.0, 10)
        assert exc_info.value.code == "estimation.variance.non_finite_moment"
        assert exc_info.value.context["var_num"] == math.inf

    def test_log_se_beyond_float_range_refuses_as_out_of_range(self):
        # Var / (num_bar**2 * n) is about 1e900, so the exact log SE is about 1e450.
        with pytest.raises(InvalidRequestError) as exc_info:
            ratio_log_mean_se(
                num_bar=1e-300,
                den_bar=1.0,
                var_num=1e300,
                var_den=1.0,
                cov_num_den=0.0,
                n=10,
                group_id="g",
                metric="m",
            )
        assert exc_info.value.code == "estimation.variance.ratio_variance.true_se_out_of_range"

    def test_log_se_below_float_range_refuses_as_not_representable(self):
        # The exact SE sqrt(5e-324 / 10**700) is below the smallest subnormal, so it rounds to 0.
        with pytest.raises(InvalidRequestError) as exc_info:
            ratio_log_mean_se(
                num_bar=1.0,
                den_bar=1.0,
                var_num=5e-324,
                var_den=0.0,
                cov_num_den=0.0,
                n=10**700,
                group_id="g",
                metric="m",
            )
        assert exc_info.value.code == "estimation.variance.ratio_variance.se_not_representable"

    def test_absolute_se_below_float_range_refuses_as_not_representable(self):
        # The exact SE sqrt(5e-324 / 10**700) is below the smallest subnormal, so it rounds to 0.
        with pytest.raises(InvalidRequestError) as exc_info:
            ratio_abs_diff_se(1.0, 1.0, 5e-324, 0.0, 0.0, 10**700)
        assert exc_info.value.code == "estimation.variance.ratio_se_representable"

    def test_absolute_se_underflow_whose_residual_exceeds_float_range_refuses_by_code(self):
        # The residual is about 1e340, past float64, and sqrt(1e340 / (1e1200 * 1e-20)) is
        # about 1e-420, so the SE underflows to zero. The refusal reports the residual's scale.
        with pytest.raises(InvalidRequestError) as exc_info:
            ratio_abs_diff_se(1e10, 1e-10, 0.0, 1e300, 0.0, 10**1200)
        assert exc_info.value.code == "estimation.variance.ratio_se_representable"

    def test_log_negative_variance_refusal_reports_a_scale_free_value_and_threshold(self):
        # Var(N - R*D) = var_num + var_den = -2 + 1 = -1 at R = 1 with no covariance: a negative
        # variance input, not a Cauchy-Schwarz violation. n scales the SE and not the reported
        # value, which must match across n.
        contexts = []
        for n in (10, 1000):
            with pytest.raises(InvalidRequestError) as exc_info:
                ratio_log_mean_se(
                    num_bar=1.0,
                    den_bar=1.0,
                    var_num=-2.0,
                    var_den=1.0,
                    cov_num_den=0.0,
                    n=n,
                    group_id="g",
                    metric="m",
                )
            assert (
                exc_info.value.code
                == "estimation.variance.ratio_variance.variance_scale_not_representable"
            )
            contexts.append(exc_info.value.context)
        first, second = contexts
        value = first["value"]
        assert isinstance(value, float) and value < 0.0
        assert value == second["value"]
        # The refusal fired beyond the threshold it reports.
        slack = first["variance_slack"]
        assert isinstance(slack, float)
        assert -value > slack

    @pytest.mark.parametrize("cov", [-1e200, 1e200], ids=["negative", "positive"])
    def test_log_ratio_refuses_an_implied_correlation_far_past_the_bound_on_either_sign(self, cov):
        # Implied |correlation| is 1e200 against a Cauchy-Schwarz bound of 1. Such moments are
        # corrupt whichever way the covariance points, so both signs refuse by the same code.
        with pytest.raises(InvalidRequestError) as exc_info:
            ratio_log_mean_se(
                num_bar=1.0,
                den_bar=1.0,
                var_num=1.0,
                var_den=1.0,
                cov_num_den=cov,
                n=10,
                group_id="g",
                metric="m",
            )
        assert (
            exc_info.value.code
            == "estimation.variance.ratio_variance.correlation_not_representable"
        )

    @pytest.mark.parametrize(
        ("den_bar", "cov"),
        [(1.0, -50.0), (1000.0, 50.0)],
        ids=["negative_cov", "positive_cov_with_positive_quadratic"],
    )
    def test_log_ratio_refuses_a_moderate_cauchy_schwarz_violation_on_either_sign(
        self, den_bar, cov
    ):
        # Implied |correlation| is 50 against a bound of 1. The residual quadratic at
        # R=1/den_bar stays nonnegative here, so only the Cauchy-Schwarz screen can refuse.
        with pytest.raises(InvalidRequestError) as exc_info:
            ratio_log_mean_se(1.0, den_bar, 1.0, 1.0, cov, 100, group_id="g", metric="m")
        assert (
            exc_info.value.code
            == "estimation.variance.ratio_variance.correlation_not_representable"
        )


class TestScaledSqrtMantissaRange:
    """scaled_sqrt keeps its mantissa in [1, 2) even where the float root rounds up to 2."""

    def test_a_root_just_below_four_normalizes_to_the_half_open_mantissa(self):
        # sqrt(4 - 2**-60) = 2 - 2**-61 rounds to 2.0 in float64, so the mantissa must carry
        # the exponent instead of reaching 2.
        m, k = scaled_sqrt(Fraction(4) - Fraction(1, 2**60))
        assert 1.0 <= m < 2.0
        assert math.ldexp(m, k) == pytest.approx(2.0, rel=1e-15)
