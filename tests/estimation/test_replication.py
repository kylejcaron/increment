"""Synthesis uses stable centered calculations and does not infer its model from Q."""

from __future__ import annotations

from math import nextafter, sqrt, ulp

import pytest


def test_ties_keep_nonzero_interval():
    from increment.estimation.replication import fit_mean

    fit = fit_mean((2.0, 2.0, 2.0), (0.3, 0.4, 1.2), model="exchangeable")
    assert fit.estimate == 2.0 and fit.se == 0.0
    assert fit.interval_scale == pytest.approx(1.3 / 3)
    assert fit.lower is not None and fit.lower < 2.0
    assert fit.upper is not None and fit.upper > 2.0
    assert fit.tau2 == 0.0 and fit.q == 0.0


def test_exchangeable_mean_cancels_exactly_even_when_unscaled_sum_overflows():
    from increment.estimation.replication import fit_mean

    largest = 2.0**1023
    step = 2.0**970
    effects = (largest, largest, -largest, -largest + step, -step)
    errors = (2.0**1020,) * len(effects)
    for values in (effects, effects[::-1]):
        assert fit_mean(values, errors, model="exchangeable").estimate == 0.0


def test_large_common_offset_preserves_heterogeneity_and_permutation():
    from increment.estimation.replication import fit_mean

    origin = 2.0**50
    step = ulp(origin)
    values = (origin, nextafter(origin, float("inf")), origin + 2 * step)
    fit = fit_mean(values, (step, step, step), model="common")
    reversed_fit = fit_mean(values[::-1], (step, step, step), model="common")
    assert fit.estimate == values[1] == reversed_fit.estimate
    assert fit.q == pytest.approx(2.0)
    assert fit.q == reversed_fit.q
    assert fit.se == pytest.approx(step / sqrt(3))


def test_common_fit_preserves_small_effect_between_canceling_studies():
    from increment.estimation.replication import fit_mean

    base = 2.0**53
    for small in (-0.5, 0.5):
        fit = fit_mean((-base, small, base), (1.0, 1.0, 1.0), model="common")
        assert fit.estimate == pytest.approx(small / 3)


def test_common_omission_preserves_small_effect_between_canceling_studies():
    from increment.estimation.replication import leave_one_out

    base = 2.0**53
    points = leave_one_out((-base, 0.5, base, 1.0), (1.0,) * 4, model="common")
    assert points[3] == pytest.approx(1 / 6)


def test_common_fit_keeps_effect_sign_with_unequal_precisions_exactly_canceling():
    from increment.estimation.replication import fit_mean, leave_one_out

    base = 2.0**53
    effects = (-base, 0.5, 9 * base)
    for errors in ((1.0, 1.0, 3.0), (3.0, 3.0, 9.0)):
        fit = fit_mean(effects, errors, model="common")
        assert fit.estimate == pytest.approx(9 / 38)
        assert leave_one_out(effects, errors, model="common")[1] == 0.0
    assert fit_mean((-9 * base, 16 * base), (3.0, 4.0), model="common").estimate == 0.0


def test_common_fit_remains_finite_when_study_variances_overflow_or_underflow():
    from increment.estimation.replication import fit_mean

    for base in (1e-200, 1e200):
        fit = fit_mean((-base, base), (base, base), model="common")
        assert fit.estimate == 0.0
        assert fit.se is not None and fit.se / base == pytest.approx(1 / sqrt(2))
        assert fit.q == pytest.approx(2.0)
        assert fit.upper is not None and fit.upper / base == pytest.approx(1.38590382435)


def test_imprecise_extreme_does_not_erase_precise_studies():
    from increment.estimation.replication import fit_mean

    fit = fit_mean((1.0, 2.0, 1e300), (1.0, 1.0, 1e300), model="common")
    assert fit.estimate == pytest.approx(1.5)
    assert fit.q == pytest.approx(1.5)


def test_omitting_dominant_study_reweights_remaining_studies():
    from increment.estimation.replication import leave_one_out

    points = leave_one_out((7.0, -4.0, 6.0), (1e-180, 0.5, 1.0), model="common")
    assert points == pytest.approx((-2.0, 7.0, 7.0))
    assert leave_one_out((1.0, 2.0), (1.0, 2.0), model="exchangeable") == (None, None)


def test_q_upper_bounds_crossing_in_variance_units():
    from increment.estimation.replication import q_upper

    scores, errors = (-0.02, 0.0, 0.02), (0.01, 0.04, 0.01)
    roots = tuple(q_upper(scores, errors, critical=critical) for critical in (4.0, 2.0, 1.0))
    exact = tuple(0.0008 / critical - 0.0001 for critical in (4.0, 2.0, 1.0))
    assert roots == pytest.approx(exact, rel=1e-11)
    assert all(
        0.0008 / (0.0001 + root) <= c for root, c in zip(roots, (4.0, 2.0, 1.0), strict=True)
    )


def test_study_interval_normal_reference_is_the_wald_interval():
    from scipy.stats import norm

    from increment.estimation.replication import study_interval

    interval = study_interval(1.0, 0.5, reference="normal", reference_df=None, alpha=0.05)
    half = float(norm.isf(0.025)) * 0.5
    assert interval.reason is None
    assert interval.lower == pytest.approx(1.0 - half, rel=1e-12)
    assert interval.upper == pytest.approx(1.0 + half, rel=1e-12)


def test_study_interval_t_reference_uses_the_student_quantile():
    from scipy.stats import t

    from increment.estimation.replication import study_interval

    interval = study_interval(1.0, 0.5, reference="t", reference_df=10.0, alpha=0.05)
    half = float(t.isf(0.025, 10)) * 0.5
    assert interval.lower == pytest.approx(1.0 - half, rel=1e-12)
    assert interval.upper == pytest.approx(1.0 + half, rel=1e-12)


def test_study_interval_t_at_huge_df_matches_normal():
    from increment.estimation.replication import study_interval

    normal = study_interval(1.0, 0.5, reference="normal", reference_df=None, alpha=0.05)
    huge = study_interval(1.0, 0.5, reference="t", reference_df=1e12, alpha=0.05)
    assert huge.lower == pytest.approx(normal.lower, rel=1e-9)
    assert huge.upper == pytest.approx(normal.upper, rel=1e-9)


def test_study_interval_with_unrepresentable_width_has_no_bounds():
    from increment.estimation.replication import StudyInterval, study_interval

    assert study_interval(
        0.0, 1e308, reference="normal", reference_df=None, alpha=0.05
    ) == StudyInterval(None, None, "estimation.tails.unresolvable")


def test_study_interval_t_reference_without_df_is_refused():
    from increment.errors import InvalidRequestError
    from increment.estimation.replication import study_interval

    with pytest.raises(InvalidRequestError) as error:
        study_interval(1.0, 0.5, reference="t", reference_df=None, alpha=0.05)
    assert error.value.code == "synthesis.invalid_fit_input"


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5, float("nan")])
def test_study_interval_alpha_outside_unit_interval_is_refused_not_nulled(alpha):
    from increment.errors import InvalidRequestError
    from increment.estimation.replication import study_interval

    with pytest.raises(InvalidRequestError) as error:
        study_interval(1.0, 0.5, reference="normal", reference_df=None, alpha=alpha)
    assert error.value.code == "synthesis.invalid_fit_input"


def test_average_matches_metafor_equal_effects_unweighted():
    from increment.estimation.replication import average_of_included

    ten = [0.1, -0.2, 0.3, 0.0, -0.1, 0.2, -0.3, 0.1, 0.0, 10.0]
    a = average_of_included(ten, [1.0] * 10, [None] * 10)
    assert (a.estimate, a.se) == pytest.approx((1.01, 0.31622777), rel=1e-7)
    assert (a.lower, a.upper) == pytest.approx((0.390205, 1.629795), abs=1e-6)
    assert a.df is None


def test_average_uses_satterthwaite_degrees_of_freedom():
    from scipy.stats import t

    from increment.estimation.replication import average_of_included

    a = average_of_included([0.0, 1.0], [1.0, 2.0], [10.0, 20.0])
    df = 25 / (1 / 10 + 16 / 20)
    assert a.df == pytest.approx(df)
    half = t.isf(0.025, df) * sqrt(5) / 2
    assert (a.lower, a.upper) == pytest.approx((0.5 - half, 0.5 + half), rel=1e-9)
    assert average_of_included([0.0, 1.0], [1.0, 2.0], [None, 20.0]).df == pytest.approx(
        25 / (16 / 20)
    )


@pytest.mark.parametrize(
    "df",
    [[0.0, 20.0], [-5.0, 20.0], [float("nan"), 20.0], [20.0]],
    ids=["zero", "negative", "nan", "short"],
)
def test_average_refuses_invalid_degrees_of_freedom(df):
    from increment.errors import InvalidRequestError
    from increment.estimation.replication import average_of_included

    with pytest.raises(InvalidRequestError) as error:
        average_of_included([0.0, 1.0], [1.0, 2.0], df)
    assert error.value.code == "synthesis.invalid_fit_input"
