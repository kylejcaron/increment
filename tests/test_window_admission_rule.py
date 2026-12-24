import itertools
import math
from fractions import Fraction

import pytest

from increment._unit_cycle import pair_window_admission_rule, window_admission_rule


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


@pytest.mark.parametrize(
    ("windows", "p_arm", "p_control"),
    [(4, 0.3, 0.3), (6, 0.2, 0.5), (8, 0.25, 0.1), (7, 0.5, 0.4)],
)
def test_pair_admission_matches_enumeration(windows, p_arm, p_control):
    # Every label sequence over the arm, the control and a third arm. A unit is
    # admitted for the pair when its arm and control windows each number at least two.
    law = {"arm": p_arm, "control": p_control, "other": 1 - p_arm - p_control}
    admitted = 0.0
    for labels in itertools.product(law, repeat=windows):
        if labels.count("arm") >= 2 and labels.count("control") >= 2:
            admitted += math.prod(law[label] for label in labels)
    rule = pair_window_admission_rule(windows, p_arm, p_control)
    assert rule.probability == pytest.approx(admitted, abs=1e-12)
    assert rule.refusal_probability == pytest.approx(1 - admitted, abs=1e-12)


def test_pair_admission_reduces_to_the_two_arm_rule_without_a_third_arm():
    pair = pair_window_admission_rule(7, 0.35, 0.65)
    two_arm = window_admission_rule(7, 0.35)
    assert pair.probability == pytest.approx(two_arm.probability, abs=1e-12)


def test_pair_admission_at_a_billion_windows_matches_the_poisson_limit():
    # With n*p = 1 the arm count tends to Poisson(1); the control count is ~0 at p = 0.5.
    # Refused = P(arm <= 1) = 2/e. Evaluated in constant time, not over the 1e9 windows.
    rule = pair_window_admission_rule(10**9, 1e-9, 0.5)
    assert rule.refusal_probability == pytest.approx(2 / math.e, abs=1e-7)
    assert rule.probability == pytest.approx(1 - 2 / math.e, abs=1e-7)


def test_pair_refusal_log_stays_finite_where_the_refused_mass_underflows():
    # At 10_000 windows every refused term is below float resolution; the log must stay finite
    # and agree with the two-arm rule at the same arm probability.
    pair = pair_window_admission_rule(10_000, 0.3, 0.7)
    two_arm = window_admission_rule(10_000, 0.3)
    assert math.isfinite(pair.log_refusal)
    assert pair.log_refusal == pytest.approx(two_arm.log_refusal, rel=1e-9)


def _exact_pair_admission(windows, p_arm, p_control):
    """P(arm holds >= 2 and control holds >= 2), summed over count pairs in exact rationals."""
    arm, control = Fraction(p_arm), Fraction(p_control)
    other = 1 - arm - control
    total = Fraction(0)
    for control_count in range(2, windows + 1):
        for arm_count in range(2, windows - control_count + 1):
            rest = windows - control_count - arm_count
            ways = math.factorial(windows) // (
                math.factorial(control_count) * math.factorial(arm_count) * math.factorial(rest)
            )
            total += ways * control**control_count * arm**arm_count * other**rest
    return total


@pytest.mark.parametrize(("windows", "p_arm"), [(60, 1e-9), (112, 1e-6)])
def test_pair_admission_keeps_relative_precision_for_tiny_arm_probability(windows, p_arm):
    # The admitted mass is ~1.8e-15 at (60, 1e-9) and ~6.2e-9 at (112, 1e-6). Even with the
    # exact refused mass rounded once to float, 1 - refused misses it by a relative ~4e-3 and
    # ~2e-9, both outside the 1e-9 tolerance.
    expected = _exact_pair_admission(windows, p_arm, 0.5)
    got = pair_window_admission_rule(windows, p_arm, 0.5).probability
    assert got == pytest.approx(float(expected), rel=1e-9, abs=0.0)


def test_pair_refusal_log_is_never_positive():
    # A refusal probability of 1 - 6e-18 has a log of -6e-18, not a positive number.
    rule = pair_window_admission_rule(4, 1e-9, 0.5)
    assert rule.log_refusal <= 0.0
    assert rule.refusal_probability <= 1.0
