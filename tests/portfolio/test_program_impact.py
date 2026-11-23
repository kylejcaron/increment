"""Program effects use the original randomized populations and an additive scale."""

from __future__ import annotations

from datetime import UTC, datetime
from math import sqrt

import pytest
from scipy.stats import t

from increment import portfolio
from increment.errors import IncrementWarning, InvalidRequestError

_REGISTERED = datetime(2025, 1, 1, tzinfo=UTC)
_START = datetime(2025, 2, 1, tzinfo=UTC)
_END = datetime(2025, 3, 1, tzinfo=UTC)


def _protocol(*, policy: bool = False) -> portfolio.ImpactProtocol:
    return portfolio.ImpactProtocol(
        protocol_id="winter-v1",
        estimand="decision_policy_itt" if policy else "bundle_itt",
        population="eligible markets" if policy else "eligible subscribers",
        assignment_unit="market" if policy else "subscriber",
        outcome="period order count",
        outcome_unit="orders",
        registered_at=_REGISTERED,
        window_start=_START,
        window_end=_END,
        intervention=portfolio.ImpactCondition(
            kind="ship_policy" if policy else "bundle", name="candidate", version="1"
        ),
        control=portfolio.ImpactCondition(
            kind="ship_policy" if policy else "holdout", name="current", version="1"
        ),
        allocation_scheme="independent",
        intervention_probability=0.5,
        no_interference=True,
        assignments=tuple(
            portfolio.ImpactAssignment(
                unit_id=f"assigned-{index}",
                group="control" if index < 3 else "intervention",
                assigned_at=_START,
            )
            for index in range(6)
        ),
    )


def _outcomes(*values: float) -> tuple[portfolio.ImpactOutcome, ...]:
    return tuple(
        portfolio.ImpactOutcome(protocol_id="winter-v1", unit_id=f"assigned-{index}", value=value)
        for index, value in enumerate(values)
    )


def _assert_welch_effect(report: portfolio.ImpactReport) -> None:
    assert report.status == "estimated"
    assert report.reason_code is None
    assert report.effect == pytest.approx(2.0)
    assert report.standard_error == pytest.approx(sqrt(8 / 3))
    assert (report.lower, report.upper) == pytest.approx((-2.53391587105504, 6.53391587105504))
    assert report.confidence_level == pytest.approx(0.95)


def test_bundle_uses_original_assignments_and_welch_interval() -> None:
    report = portfolio.measure_impact(_protocol(), reversed(_outcomes(8, 10, 12, 10, 12, 14)))
    _assert_welch_effect(report)
    assert (report.n_control, report.n_intervention, report.n_measured) == (3, 3, 6)
    assert report.assignment_integrity is not None
    assert report.assignment_integrity.status == "not_rejected"


def test_program_impact_discloses_failed_balance_without_changing_interval() -> None:
    protocol = _protocol().model_copy(
        update={
            "assignments": tuple(
                portfolio.ImpactAssignment(
                    unit_id=f"assigned-{index}",
                    group="control" if index < 96 else "intervention",
                    assigned_at=_START,
                )
                for index in range(104)
            ),
        }
    )
    outcomes = _outcomes(*((9, 11) * 48 + (13, 15) * 4))
    report = portfolio.measure_impact(protocol, outcomes)
    v_control, v_intervention = 1 / 95, 1 / 7
    variance = v_control + v_intervention
    dof = variance**2 / (v_control**2 / 95 + v_intervention**2 / 7)
    half_width = t.isf(0.025, dof) * sqrt(variance)
    assert report.status == "estimated"
    assert report.reason_code is None
    assert report.effect == pytest.approx(4)
    assert (report.lower, report.upper) == pytest.approx((4 - half_width, 4 + half_width))
    check = report.assignment_integrity
    assert check is not None
    assert check.status == "failed"
    assert check.analysis_population == "assigned"
    assert check.randomization_grain == "unit"
    assert check.observed == {"control": 96, "intervention": 8}
    assert check.expected == {"control": 0.5, "intervention": 0.5}
    assert portfolio.ImpactReport.model_validate_json(report.model_dump_json()) == report
    matched = portfolio.measure_impact(
        protocol.model_copy(update={"intervention_probability": 8 / 104}), outcomes
    )
    assert matched.assignment_integrity is not None
    assert matched.assignment_integrity.status == "not_rejected"
    assert (matched.effect, matched.lower, matched.upper) == (
        report.effect,
        report.lower,
        report.upper,
    )


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_common_offset_does_not_erase_fractional_program_effect(sign: float) -> None:
    protocol = _protocol().model_copy(
        update={
            "intervention_probability": 0.9,
            "assignments": tuple(
                portfolio.ImpactAssignment(
                    unit_id=f"assigned-{index}",
                    group="control" if index < 100 else "intervention",
                    assigned_at=_START,
                )
                for index in reversed(range(1000))
            ),
        },
    )
    offset = 2.0**52
    # The unrounded arm means are offset + 3/5 and offset + 7/5.
    residuals = (0,) * 40 + (1,) * 600 + (2,) * 360
    report = portfolio.measure_impact(
        protocol, _outcomes(*(sign * (offset + residual) for residual in residuals))
    )
    assert report.status == "estimated"
    assert report.effect == pytest.approx(sign * 0.8)
    assert report.standard_error == pytest.approx(0.05187683217766577)
    bounds = (0.697303296091153, 0.9026967039088468)
    expected = bounds if sign > 0 else (-bounds[1], -bounds[0])
    assert (report.lower, report.upper) == pytest.approx(expected)


def test_market_policy_interval_survives_zero_control_mean() -> None:
    report = portfolio.measure_impact(_protocol(policy=True), _outcomes(-2, 0, 2, 0, 2, 4))
    _assert_welch_effect(report)
    assert report.estimand == "decision_policy_itt"
    assert report.assignment_unit == "market"


def test_bundle_holdout_cannot_identify_policy_effect() -> None:
    protocol = _protocol().model_copy(update={"estimand": "decision_policy_itt"})
    with pytest.raises(InvalidRequestError) as caught:
        portfolio.measure_impact(protocol, ())
    assert caught.value.code == "portfolio.impact.comparator_mismatch"


@pytest.mark.parametrize(
    "field,value", [("allocation_scheme", "quota"), ("no_interference", False)]
)
def test_dependence_outside_assigned_unit_contrast_refuses(field: str, value: object) -> None:
    protocol = _protocol().model_copy(update={field: value})
    with pytest.raises(InvalidRequestError) as caught:
        portfolio.measure_impact(protocol, ())
    assert caught.value.code == "portfolio.impact.unsupported_design"


def test_assignment_after_outcome_window_starts_refuses() -> None:
    protocol = _protocol()
    late = protocol.assignments[0].model_copy(update={"assigned_at": _END})
    protocol = protocol.model_copy(update={"assignments": (late, *protocol.assignments[1:])})
    with pytest.raises(InvalidRequestError) as caught:
        portfolio.measure_impact(protocol, ())
    assert caught.value.code == "portfolio.impact.invalid_window"


@pytest.mark.parametrize("binding", ["unit_id", "protocol_id"])
def test_outcome_at_wrong_grain_or_for_wrong_protocol_refuses(binding: str) -> None:
    outcome = _outcomes(1)[0].model_copy(update={binding: "unmatched"})
    with pytest.raises(InvalidRequestError) as caught:
        portfolio.measure_impact(_protocol(policy=True), (outcome,))
    assert caught.value.code == "portfolio.impact.measurement_mismatch"


@pytest.mark.parametrize("duplicate", ["assignment", "measurement"])
def test_repeated_units_refuse_before_weighting(duplicate: str) -> None:
    protocol = _protocol()
    outcomes = _outcomes(8, 10, 12, 10, 12, 14)
    if duplicate == "assignment":
        protocol = protocol.model_copy(
            update={"assignments": (*protocol.assignments, protocol.assignments[0])}
        )
    else:
        outcomes = (*outcomes, outcomes[0])
    with pytest.raises(InvalidRequestError) as caught:
        portfolio.measure_impact(protocol, outcomes)
    assert caught.value.code == "portfolio.impact.duplicate_unit"


@pytest.mark.parametrize(
    "assigned,measured,reason",
    [(0, 0, "missing_roster"), (3, 3, "missing_arm"), (6, 5, "missing_outcomes")],
)
def test_incomplete_assigned_evidence_does_not_report_complete_case_effect(
    assigned: int, measured: int, reason: str
) -> None:
    protocol = _protocol()
    protocol = protocol.model_copy(update={"assignments": protocol.assignments[:assigned]})
    report = portfolio.measure_impact(protocol, _outcomes(8, 10, 12, 10, 12, 14)[:measured])
    assert report.status == "not_identified"
    assert report.reason_code == f"portfolio.impact.{reason}"
    assert report.n_control + report.n_intervention == assigned
    assert report.n_measured == measured
    assert (report.effect, report.standard_error, report.lower, report.upper) == (None,) * 4
    assert report.assignment_integrity is None


def test_degenerate_complete_arms_preserve_numeric_unavailability() -> None:
    with pytest.warns(IncrementWarning):
        report = portfolio.measure_impact(_protocol(), _outcomes(2, 2, 2, 4, 4, 4))
    assert report.status == "unavailable"
    assert report.reason_code == "estimation.engine.lift_guard"
    assert (report.effect, report.standard_error, report.lower, report.upper) == (None,) * 4
