import math
from fractions import Fraction

import pytest

from increment._unit_cycle import window_admission_rule


@pytest.mark.parametrize(
    ("windows", "treated", "admitted"),
    [(4, 2, True), (5, 1, False), (5, 4, False), (6, 4, True)],
)
def test_window_admission_rule_needs_two_windows_in_each_arm(windows, treated, admitted):
    assert window_admission_rule(windows, 0.5).admits(treated) is admitted


@pytest.mark.parametrize(
    ("windows", "probability", "expected"),
    [
        # P(2 <= Bin(4, 1/2) <= 2) = 6/16
        (4, 0.5, 6 / 16),
        # P(2 <= Bin(5, 1/2) <= 3) = (C(5,2) + C(5,3)) / 32 = 20/32
        (5, 0.5, 20 / 32),
    ],
)
def test_window_admission_probability_is_the_binomial_mass_of_admitted_counts(
    windows, probability, expected
):
    assert window_admission_rule(windows, probability).probability == pytest.approx(
        expected, rel=1e-12
    )


def test_window_admission_probability_is_zero_below_four_windows():
    assert window_admission_rule(3, 0.5).probability == 0.0


def test_window_admission_probability_keeps_precision_near_one():
    # The admitted mass 2 <= k <= W-2 is tiny when p is near 1; a survival-function
    # difference would cancel to zero. The reference sums the exact rational pmf.
    windows, probability = 40, Fraction(0.999)
    expected = sum(
        math.comb(windows, k) * probability**k * (1 - probability) ** (windows - k)
        for k in range(2, windows - 1)
    )
    got = window_admission_rule(windows, float(probability)).probability
    assert got > 0.0
    assert math.isclose(got, float(expected), rel_tol=1e-9)


@pytest.mark.parametrize(
    ("windows", "refused"),
    [(4, Fraction(10, 16)), (48, Fraction(98, 2**48)), (59, Fraction(120, 2**59))],
)
def test_window_refusal_probability_is_the_exact_complementary_tail(windows, refused):
    # At p = 1/2 the refused tail is P(Bin <= 1) + P(Bin >= windows - 1).
    got = window_admission_rule(windows, 0.5).refusal_probability
    assert got == pytest.approx(float(refused), rel=1e-12, abs=0.0)


def test_window_log_refusal_resolves_masses_below_float_precision():
    # 202 / 2**100 underflows relative to one; its log must still be exact.
    got = window_admission_rule(100, 0.5).log_refusal
    assert got == pytest.approx(math.log(float(Fraction(202, 2**100))), abs=1e-12)


def test_window_refusal_is_certain_below_four_windows():
    rule = window_admission_rule(3, 0.5)
    assert rule.refusal_probability == 1.0
    assert rule.log_refusal == 0.0


def test_refused_tail_past_float_underflow_keeps_its_log():
    # 2(T+1)/2**T underflows to zero near T=1087 at p = 1/2; its log must not.
    rule = window_admission_rule(1200, 0.5)
    expected = math.log(2 * 1201) - 1200 * math.log(2)
    assert rule.log_refusal == pytest.approx(expected, rel=1e-12, abs=0.0)
    assert rule.refusal_probability == 0.0
