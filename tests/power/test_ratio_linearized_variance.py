"""Exact per-unit ratio variance for planning (w6ct).

``ratio_linearized_variance`` is the quadratic ``Var(Num - R*Den) / mean_den**2``.
Its three terms are of comparable size near a proportional cell, so evaluating
them in floating point cancels catastrophically. The expected values below are
hand-derived from the defining quadratic, not computed by the implementation.
"""

from __future__ import annotations

import math

import pytest

from increment.power.core import ratio_linearized_variance


class TestRatioLinearizedVarianceIsExact:
    @pytest.mark.parametrize(
        ("var_num", "expected"),
        [
            pytest.param(1e16 + 10, 10.0, id="ten"),
            pytest.param(1e16 + 2, 2.0, id="two"),
            pytest.param(1e16 + 6, 6.0, id="six"),
        ],
    )
    def test_cancelling_terms_keep_the_residual(self, var_num, expected):
        # R = 1e8 and Den = 1, so the three terms are 1e16+10, 1e16 and 2e16.
        assert ratio_linearized_variance(1e8, 1.0, var_num, 1.0, 1e8) == expected

    def test_ulp_scale_residual_is_not_rounded_to_zero(self):
        ulp = math.nextafter(1.0, math.inf) - 1.0
        got = ratio_linearized_variance(1.0, 1.0, 1.0 + ulp, 1.0, 1.0)
        assert got == 2.0**-52

    def test_proportional_cell_residual_is_hand_derived(self):
        # r = 3/7, quad = 5 + 2*(9/49) - 2*(3/7)*1.5 = 200/49, so the result is (200/49)/49.
        assert ratio_linearized_variance(3.0, 7.0, 5.0, 2.0, 1.5) == 200 / 2401

    def test_quadratic_overflowing_float_is_infinite(self):
        assert ratio_linearized_variance(1e300, 1e-300, 1.0, 1.0, 0.0) == math.inf

    def test_negative_quadratic_overflowing_float_is_negative_infinite(self):
        assert ratio_linearized_variance(1e300, 1e-300, 0.0, 0.0, 1.0) == -math.inf

    def test_ordinary_inputs_keep_the_linearized_value(self):
        # Var(Num - R*Den)/D**2 with R = 2: 3 + 4*0.5 - 4*0.2 = 4.2.
        assert ratio_linearized_variance(2.0, 1.0, 3.0, 0.5, 0.2) == pytest.approx(4.2)

    def test_nonfinite_inputs_propagate_without_raising(self):
        assert math.isnan(ratio_linearized_variance(1.0, 1.0, math.nan, 1.0, 0.0))
