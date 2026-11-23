"""Fixed-horizon event-time effects against independent analytic oracles."""

from math import log, nextafter, sqrt

import pytest
from scipy.special import log_ndtr

from increment.errors import CodedError
from increment.estimation.delayed_outcomes import EventTimeUnit, estimate_delayed_outcome


def _arm(arm: str, *observations: tuple[float, bool]) -> list[EventTimeUnit]:
    return [
        EventTimeUnit(unit_id=f"{arm}/{i}", arm=arm, duration=time, event_observed=event)
        for i, (time, event) in enumerate(observations)
    ]


def test_rmst_integrates_to_zero_after_the_last_at_risk_unit_fails():
    control = _arm("C", (3, True), (2, False), (1, True), (2, False))
    treatment = _arm("T", (4, False))
    result = estimate_delayed_outcome(control + treatment, horizon=4, control="C", treatment="T")

    assert (result.control.n, result.treatment.n) == (4, 1)
    assert result.control.restricted_mean == pytest.approx(2.5)
    assert result.control.greenwood_variance == pytest.approx(0.1875)
    assert result.effect == pytest.approx(1.5)
    assert result.treatment.restricted_mean == 4.0


def test_unsupported_positive_survival_tail_refuses_instead_of_extrapolating():
    control = _arm("C", (1, True), (2, False), (2, False), (3, False))
    treatment = _arm("T", (4, False))
    with pytest.raises(CodedError) as exc:
        estimate_delayed_outcome(control + treatment, horizon=4, control="C", treatment="T")
    assert exc.value.code == "estimation.delayed_outcomes.insufficient_followup"
    assert dict(exc.value.context) == {"arm": "C", "last_duration": 3.0, "horizon": 4.0}


def test_event_at_the_same_time_as_censoring_uses_both_in_the_risk_set():
    control = _arm("C", (0, False), (0, True), (3, False))
    treatment = _arm("T", (3, False))
    result = estimate_delayed_outcome(control + treatment, horizon=3, control="C", treatment="T")
    # At zero, 1 of 3 fails, so survival is 2/3 through the horizon.
    assert result.control.restricted_mean == pytest.approx(2)
    assert result.control.greenwood_variance == pytest.approx(2 / 3)


def test_complete_followup_matches_restricted_arithmetic_mean():
    control = _arm("C", (0, True), (1, True), (4, True), (5, True))
    treatment = _arm("T", (0, True), (2, True), (4, False), (7, True))
    result = estimate_delayed_outcome(control + treatment, horizon=4, control="C", treatment="T")
    assert result.control.restricted_mean == pytest.approx((0 + 1 + 4 + 4) / 4)
    assert result.treatment.restricted_mean == pytest.approx((0 + 2 + 4 + 4) / 4)
    assert result.effect == pytest.approx(0.25)
    assert result.control.informative_events == 2


def test_a_shared_event_free_period_does_not_erase_the_effect():
    offset = float(2**52 - 1)
    control = _arm("C", *((offset + 1, True),) * 100, *((offset + 2, True),) * 100)
    treatment = _arm("T", *((offset, True),) * 100, *((offset + 2, True),) * 100)
    result = estimate_delayed_outcome(
        control + treatment, horizon=offset + 3, control="C", treatment="T"
    )
    assert result.effect == pytest.approx(-0.5)
    assert result.control.greenwood_variance == pytest.approx(0.00125)
    assert result.treatment.greenwood_variance == pytest.approx(0.005)
    radius = 1.95996398454 * sqrt(0.00125 + 0.005)
    assert result.interval == pytest.approx((-0.5 - radius, -0.5 + radius))


def test_a_shared_partial_survival_period_does_not_erase_the_effect():
    offset = float(2**52)
    control = _arm("C", (0, True), *((offset, True),) * 3)
    treatment = _arm("T", (0, True), (offset, True), (offset, True), (offset + 1, True))
    result = estimate_delayed_outcome(
        control + treatment, horizon=offset + 10, control="C", treatment="T"
    )

    # With full follow-up, one of four treated units gains one time unit.
    assert result.effect == pytest.approx(0.25)


@pytest.mark.parametrize(
    ("control_times", "treatment_times", "expected"),
    [
        ((0.0, 2.0**53, 2.0**53), (2.0**52, 2.0**52, 2.0**53), 0.0),
        ((2.0**52, 2.0**52), (0.25, 2.0**53), 0.125),
    ],
)
def test_complete_followup_preserves_exact_contrast_after_cancellation(
    control_times, treatment_times, expected
):
    control = _arm("C", *((time, True) for time in control_times))
    treatment = _arm("T", *((time, True) for time in treatment_times))
    result = estimate_delayed_outcome(
        control + treatment, horizon=2.0**53 + 10, control="C", treatment="T"
    )
    assert result.effect == expected


def test_censored_contrast_preserves_small_gap_after_shared_partial_survival():
    offset = float(2**52)
    control = _arm("C", (0.0, True), (0.0, False), (offset, True), (offset, True))
    treatment = _arm("T", (0.0, True), (0.0, False), (offset, True), (offset + 1, True))
    result = estimate_delayed_outcome(
        control + treatment, horizon=offset + 10, control="C", treatment="T"
    )
    # The event at zero leaves 3/4 survival. Only treatment keeps half of
    # those survivors for the extra unit of time.
    assert result.effect == 3 / 8


def test_nine_informative_events_are_not_enough_even_with_ten_observed_failures():
    control = _arm("C", *((1, True),) * 9, (3, True))
    treatment = _arm("T", *((1, True),) * 10, *((4, False),) * 10)
    result = estimate_delayed_outcome(control + treatment, horizon=4, control="C", treatment="T")
    assert result.control.restricted_mean == pytest.approx(1.2)
    assert result.control.informative_events == 9
    assert result.interval is None
    assert result.interval_unavailable_reason == "too_few_events"


def test_event_at_horizon_does_not_supply_missing_variability():
    control = _arm("C", *((4, True),) * 20)
    treatment = _arm("T", *((1, True),) * 10, *((4, False),) * 10)
    result = estimate_delayed_outcome(control + treatment, horizon=4, control="C", treatment="T")
    assert result.effect == pytest.approx(-1.5)
    assert result.control.greenwood_variance == 0
    assert result.treatment.greenwood_variance == pytest.approx(0.1125)
    assert result.interval is None
    assert result.interval_unavailable_reason == "no_estimated_variability"


@pytest.mark.parametrize(("alpha", "scale"), [(0.05, 1.0), (5e-324, 1e154)])
def test_greenwood_normal_interval_uses_independent_arm_variances_and_the_lower_tail(alpha, scale):
    control = _arm("C", *((scale, True),) * 10, *((4 * scale, False),) * 10)
    treatment = _arm("T", *((2 * scale, True),) * 10, *((4 * scale, False),) * 10)
    result = estimate_delayed_outcome(
        control + treatment, horizon=4 * scale, control="C", treatment="T", alpha=alpha
    )
    # For each arm, d=10 of n=20 fail. The survival tail areas are 1.5 and 1.
    assert result.control.greenwood_variance / scale / scale == pytest.approx(0.1125)
    assert result.treatment.greenwood_variance / scale / scale == pytest.approx(0.05)
    assert result.interval_method == "normal_greenwood_approximate"
    assert result.interval_unavailable_reason is None
    assert result.interval is not None
    lower, upper = result.interval
    assert (lower / scale + upper / scale) / 2 == pytest.approx(0.5)
    z = (upper / scale - lower / scale) / (2 * sqrt(0.1625))
    assert log_ndtr(-z) == pytest.approx(log(alpha) - log(2), abs=1e-10, rel=0)


def test_rounded_away_interval_retains_the_point_and_names_the_cause():
    control = _arm("C", *((0, True),) * 10, *((1, True),) * 10)
    treatment = _arm("T", *((3, True),) * 10, *((4, False),) * 10)
    result = estimate_delayed_outcome(
        control + treatment, horizon=4, control="C", treatment="T", alpha=nextafter(1.0, 0.0)
    )
    assert result.effect == 3
    assert result.interval is None
    assert result.interval_unavailable_reason == "interval_not_representable"


@pytest.mark.parametrize("horizon", [1e-200, 1e155])
def test_nonzero_variance_outside_float_range_refuses_instead_of_rounding_to_zero_or_infinity(
    horizon,
):
    control = _arm("C", (0, True), (horizon, False))
    treatment = _arm("T", (horizon, False))
    with pytest.raises(CodedError) as exc:
        estimate_delayed_outcome(control + treatment, horizon=horizon, control="C", treatment="T")
    assert exc.value.code == "estimation.delayed_outcomes.numeric_range"


def test_an_assigned_unit_cannot_appear_in_both_arms():
    control = _arm("C", (4, False))
    treatment = [EventTimeUnit(unit_id="C/0", arm="T", duration=4, event_observed=False)]
    with pytest.raises(CodedError) as exc:
        estimate_delayed_outcome(control + treatment, horizon=4, control="C", treatment="T")
    assert exc.value.code == "estimation.delayed_outcomes.duplicate_unit"
    assert exc.value.context["unit_id"] == "C/0"


def test_unknown_arm_is_not_silently_dropped_from_the_assigned_roster():
    units = _arm("C", (4, False)) + _arm("T", (4, False)) + _arm("other", (4, False))
    with pytest.raises(CodedError) as exc:
        estimate_delayed_outcome(units, horizon=4, control="C", treatment="T")
    assert exc.value.code == "estimation.delayed_outcomes.unknown_arm"
    assert exc.value.context["arm"] == "other"


def test_missing_arm_is_not_reported_as_an_arm_with_zero_event_free_time():
    with pytest.raises(CodedError) as exc:
        estimate_delayed_outcome(_arm("T", (4, False)), horizon=4, control="C", treatment="T")
    assert exc.value.code == "estimation.delayed_outcomes.empty_arm"
    assert exc.value.context["arm"] == "C"


def test_nonfinite_duration_not_used_to_claim_followup_through_horizon():
    with pytest.raises(CodedError) as exc:
        control = _arm("C", (float("inf"), False))
        estimate_delayed_outcome(
            control + _arm("T", (4, False)), horizon=4, control="C", treatment="T"
        )
    assert exc.value.code == "estimation.delayed_outcomes.invalid_unit"


def test_exponential_reference_does_not_treat_every_unit_as_observed_to_horizon():
    from calibration.delayed_outcomes import administrative_event_probability, exponential_rmst

    assert exponential_rmst(log(2), 4) == pytest.approx(15 / (16 * log(2)))
    # Integrate 2**(-c) from 1 to 4 and add the unit interval with survival 2**(-4).
    assert administrative_event_probability(log(2)) == pytest.approx(
        1 - (7 / (16 * log(2)) + 1 / 16) / 4
    )
    # An upper bound on sparse availability, even if every observed event is informative.
    assert 64 * administrative_event_probability(0.02) / 10 < 0.92


def test_exact_binomial_enclosures_include_boundary_counts():
    from calibration.delayed_outcomes import binomial_enclosure

    # Four simultaneous two-sided enclosures, family error 0.05. The all-success
    # lower bound at n=2 solves p²=0.05/8; the all-miss upper bound is its reflection.
    lower = sqrt(0.05 / 8)
    assert binomial_enclosure(2, 2) == pytest.approx((lower, 1))
    assert binomial_enclosure(0, 2) == pytest.approx((0, 1 - lower))
    assert binomial_enclosure(0, 0) is None


@pytest.mark.parametrize(
    ("emitted", "covered", "failed_gates"),
    [
        (400, 400, []),
        (400, 360, ["coverage_among_emitted"]),
        (300, 300, ["availability"]),
        (0, 0, ["availability", "coverage_among_emitted"]),
    ],
)
def test_qualification_requires_both_availability_and_coverage(emitted, covered, failed_gates):
    from calibration.delayed_outcomes import qualification_summary

    summary = qualification_summary(covered=covered, emitted=emitted, attempts=400)
    assert summary["availability"]["denominator"] == 400
    assert summary["coverage_among_emitted"]["denominator"] == emitted
    assert summary["failed_gates"] == failed_gates
    assert summary["qualified"] is (not failed_gates)
