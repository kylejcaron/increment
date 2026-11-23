"""Numerical and reporting contracts for independent constrained policy assessment."""

from math import log, sqrt
from typing import Literal

import pytest
from scipy.special import ndtri_exp

from increment.errors import InvalidRequestError
from increment.estimation.constrained_policy import (
    ConstrainedPolicyPlan,
    PolicyCohort,
    PolicyHarmMargin,
    PolicyRow,
    evaluate_constrained_policy,
)


def _plan(
    *,
    capacity: float = 0.65,
    cost_mode: Literal["known", "measured"] = "known",
    candidate_ids: tuple[str, ...] = ("A", "B"),
    harm_margins: tuple[PolicyHarmMargin, ...] = (PolicyHarmMargin(name="health", margin=0.75),),
    alpha: float = 0.05,
) -> ConstrainedPolicyPlan:
    return ConstrainedPolicyPlan(
        discovery_id="discovery",
        assessment_id="assessment",
        baseline_id="control",
        candidate_ids=candidate_ids,
        harm_margins=harm_margins,
        max_incremental_cost=20,
        max_treated_fraction=capacity,
        cost_mode=cost_mode,
        alpha=alpha,
    )


def _cohort(
    cohort_id: str,
    *,
    benefit_a: float = 4,
    benefit_b: float = 1,
    harm_a: float = -2,
    vary_harm_b: bool = True,
    measured_cost: bool = False,
) -> PolicyCohort:
    rows = []
    for stratum in (0, 1):
        for i in range(40):
            for assigned in (False, True):
                harm_b = (0.25 if i % 2 else -0.25) if vary_harm_b else 0.0
                rows.append(
                    PolicyRow(
                        unit_id=f"{cohort_id}-{stratum}-{i}-{assigned}",
                        assigned_treatment=assigned,
                        treatment_probability=0.5,
                        baseline_action=False,
                        candidate_actions=(stratum == 0, stratum == 1),
                        benefit=(benefit_a, benefit_b)[stratum] if assigned else 0,
                        harms=((harm_a, harm_b)[stratum] if assigned else 0,),
                        cost=100 + 20 * assigned if measured_cost else (100, 120),
                    )
                )
    return PolicyCohort(
        cohort_id=cohort_id,
        baseline_id="control",
        candidate_ids=("A", "B"),
        harm_names=("health",),
        rows=tuple(rows),
    )


def test_discovery_excludes_higher_benefit_on_harm_and_assesses_known_incremental_cost():
    result = evaluate_constrained_policy(_cohort("discovery"), _cohort("assessment"), plan=_plan())

    assert result.selected_policy == "B"
    assert result.certified
    assert result.assessment is not None
    assert result.assessment.benefit.estimate == pytest.approx(0.5)
    assert result.assessment.benefit.bound == pytest.approx(0.5 - 1.64485362695 * sqrt(0.75 / 159))
    assert result.assessment.harms[0].estimate == pytest.approx(0.0)
    assert result.assessment.incremental_cost.estimate == pytest.approx(10.0)
    assert result.assessment.incremental_cost.standard_error == pytest.approx(sqrt(100.0 / 159))
    assert result.assessment.treated_fraction.estimate == pytest.approx(0.5)


def test_adverse_assessment_does_not_reselect_a_viable_alternative():
    assessment = _cohort("assessment", benefit_b=-1, harm_a=0.25)
    result = evaluate_constrained_policy(_cohort("discovery"), assessment, plan=_plan())

    assert result.selected_policy == "B"
    assert result.reason == "assessment_margin_not_cleared"
    assert result.assessment is not None
    assert result.assessment.benefit.estimate == pytest.approx(-0.5)


def test_point_capacity_excludes_all_candidates():
    result = evaluate_constrained_policy(
        _cohort("discovery", harm_a=0.25), _cohort("assessment"), plan=_plan(capacity=0.4)
    )

    assert result.selected_policy == "control"
    assert result.reason == "no_point_feasible_policy"
    assert result.assessment is None


def test_capacity_requires_an_upper_bound_not_just_a_feasible_point():
    result = evaluate_constrained_policy(
        _cohort("discovery"), _cohort("assessment"), plan=_plan(capacity=0.55)
    )

    assert result.selected_policy == "B"
    assert result.reason == "assessment_margin_not_cleared"
    assert result.assessment is not None
    capacity = result.assessment.treated_fraction
    assert capacity.method == "hoeffding"
    assert capacity.bound == pytest.approx(0.5 + sqrt(-log(0.05) / 320))
    assert not capacity.clears


def test_measured_cost_uses_both_observed_arms_and_can_block_certification():
    result = evaluate_constrained_policy(
        _cohort("discovery", measured_cost=True),
        _cohort("assessment", measured_cost=True),
        plan=_plan(cost_mode="measured"),
    )

    assert result.selected_policy == "B"
    assert result.reason == "assessment_margin_not_cleared"
    assert result.assessment is not None
    cost = result.assessment.incremental_cost
    assert cost.estimate == pytest.approx(10.0)
    assert cost.standard_error == pytest.approx(sqrt(3_888_000 / (160 * 159)))
    assert not cost.clears


def test_unequal_propensities_and_reversing_baseline_preserve_paired_contrasts():
    plan = _plan(candidate_ids=("shift",))

    def cohort(cohort_id):
        rows = []
        for add_treatment in (False, True):
            for i in range(80):
                assigned = i % 4 < (3 if add_treatment else 1)
                control, treatment = (4, 7) if add_treatment else (3, 2)
                rows.append(
                    PolicyRow(
                        unit_id=f"{cohort_id}-{add_treatment}-{i}",
                        assigned_treatment=assigned,
                        treatment_probability=0.75 if add_treatment else 0.25,
                        baseline_action=not add_treatment,
                        candidate_actions=(add_treatment,),
                        benefit=treatment if assigned else control,
                        harms=(1,),
                        cost=(90, 97) if add_treatment else (60, 70),
                    )
                )
        return PolicyCohort(
            cohort_id=cohort_id,
            baseline_id="control",
            candidate_ids=("shift",),
            harm_names=("health",),
            rows=tuple(rows),
        )

    result = evaluate_constrained_policy(cohort("discovery"), cohort("assessment"), plan=plan)

    assert result.selected_policy == "shift"
    assert result.assessment is not None
    assert result.assessment.benefit.estimate == pytest.approx(2.0)
    assert result.assessment.incremental_cost.estimate == pytest.approx(-1.5)
    assert result.assessment.treated_fraction.estimate == pytest.approx(0.5)


def test_point_ties_keep_the_first_registered_candidate():
    result = evaluate_constrained_policy(
        _cohort("discovery", benefit_a=1, harm_a=0.25),
        _cohort("assessment", benefit_a=0.75),
        plan=_plan(),
    )

    assert result.selected_policy == "A"
    assert result.assessment is not None
    assert result.assessment.benefit.estimate == pytest.approx(0.375)


def test_harm_bound_equal_to_margin_does_not_certify():
    # B's harm scores: 20 at -0.5, 20 at +0.5, and 120 at zero.
    margin = float(-ndtri_exp(log(0.05))) * sqrt(10 / (160 * 159))
    result = evaluate_constrained_policy(
        _cohort("discovery"),
        _cohort("assessment"),
        plan=_plan(harm_margins=(PolicyHarmMargin(name="health", margin=margin),)),
    )

    assert result.selected_policy == "B"
    assert result.reason == "assessment_margin_not_cleared"
    assert result.assessment is not None
    assert result.assessment.harms[0].bound == -margin


def test_second_harm_with_opposite_direction_must_also_clear():
    def with_complaints(cohort_id, treated_complaints):
        cohort = _cohort(cohort_id)
        return cohort.model_copy(
            update={
                "harm_names": ("health", "complaints"),
                "rows": tuple(
                    row.model_copy(
                        update={
                            "harms": (
                                *row.harms,
                                treated_complaints if row.assigned_treatment else 1,
                            )
                        }
                    )
                    for row in cohort.rows
                ),
            }
        )

    plan = _plan(
        harm_margins=(
            PolicyHarmMargin(name="health", margin=0.75),
            PolicyHarmMargin(name="complaints", margin=0.5, direction="lower_is_better"),
        )
    )
    result = evaluate_constrained_policy(
        with_complaints("discovery", 1), with_complaints("assessment", 3), plan=plan
    )

    assert result.selected_policy == "B"
    assert result.reason == "assessment_margin_not_cleared"
    assert result.assessment is not None
    health, complaints = result.assessment.harms
    assert health.clears
    assert complaints.direction == "upper"
    assert complaints.estimate == pytest.approx(1.0)
    assert not complaints.clears


def test_zero_variance_harm_does_not_become_a_perfect_bound():
    result = evaluate_constrained_policy(
        _cohort("discovery"), _cohort("assessment", vary_harm_b=False), plan=_plan()
    )

    assert result.selected_policy == "B"
    assert result.reason == "assessment_bound_unavailable"
    assert result.assessment is not None
    harm = result.assessment.harms[0]
    assert harm.estimate == 0.0
    assert harm.bound is None
    assert harm.unavailable_reason == "zero_estimated_variance"


def _with_few_treated_for_b(cohort):
    # Preserve just one treated observation among records where B differs from control.
    return cohort.model_copy(
        update={
            "rows": tuple(
                row.model_copy(
                    update={"assigned_treatment": False, "benefit": 0.0, "harms": (0.0,)}
                )
                if row.candidate_actions[1] and row.assigned_treatment and index != 81
                else row
                for index, row in enumerate(cohort.rows)
            )
        }
    )


def test_insufficient_holdout_support_reports_unavailable_for_the_locked_policy():
    result = evaluate_constrained_policy(
        _cohort("discovery"), _with_few_treated_for_b(_cohort("assessment")), plan=_plan()
    )

    assert result.selected_policy == "B"
    assert result.reason == "assessment_bound_unavailable"
    assert result.assessment is not None
    assert result.assessment.benefit.estimate is None
    assert result.assessment.benefit.unavailable_reason == "insufficient_assignment_support"
    assert result.assessment.incremental_cost.estimate == pytest.approx(10.0)


def test_discovery_does_not_skip_an_unsupported_candidate():
    discovery = _with_few_treated_for_b(_cohort("discovery", harm_a=0.25))
    last_treated = discovery.rows[81].model_copy(update={"assigned_treatment": False})
    discovery = discovery.model_copy(
        update={"rows": (*discovery.rows[:81], last_treated, *discovery.rows[82:])}
    )

    with pytest.raises(InvalidRequestError) as raised:
        evaluate_constrained_policy(discovery, _cohort("assessment"), plan=_plan())

    assert raised.value.code == "estimation.constrained_policy.discovery_support"
    assert raised.value.context["policy_id"] == "B"


def test_an_assessment_unit_cannot_also_appear_in_discovery():
    discovery, assessment = _cohort("discovery"), _cohort("assessment")
    shared = assessment.rows[0].model_copy(update={"unit_id": discovery.rows[0].unit_id})
    assessment = assessment.model_copy(update={"rows": (shared, *assessment.rows[1:])})

    with pytest.raises(InvalidRequestError) as raised:
        evaluate_constrained_policy(discovery, assessment, plan=_plan())

    assert raised.value.code == "estimation.constrained_policy.shared_unit"
    assert raised.value.context["unit_id"] == shared.unit_id


def test_action_columns_must_match_the_frozen_policy_order():
    assessment = _cohort("assessment").model_copy(update={"candidate_ids": ("B", "A")})

    with pytest.raises(InvalidRequestError) as raised:
        evaluate_constrained_policy(_cohort("discovery"), assessment, plan=_plan())

    assert raised.value.code == "estimation.constrained_policy.cohort_mismatch"


def test_deterministic_assignment_is_not_valid_support():
    discovery = _cohort("discovery")
    deterministic = discovery.rows[0].model_copy(update={"treatment_probability": 0.0})
    discovery = discovery.model_copy(update={"rows": (deterministic, *discovery.rows[1:])})

    with pytest.raises(InvalidRequestError) as raised:
        evaluate_constrained_policy(discovery, _cohort("assessment"), plan=_plan())

    assert raised.value.code == "estimation.constrained_policy.invalid_propensity"


def test_tiny_alpha_does_not_collapse_the_normal_quantile():
    result = evaluate_constrained_policy(
        _cohort("discovery"), _cohort("assessment"), plan=_plan(alpha=1e-100)
    )

    assert result.assessment is not None
    assert result.assessment.benefit.bound == pytest.approx(0.5 - 21.27345356097 * sqrt(0.75 / 159))


@pytest.mark.parametrize("limit", ["benefit", "cost"])
def test_discovery_requires_the_benefit_floor_and_cost_ceiling(limit):
    limits = {"min_benefit": 0.6} if limit == "benefit" else {"max_incremental_cost": 9.0}
    result = evaluate_constrained_policy(
        _cohort("discovery"), _cohort("assessment"), plan=_plan().model_copy(update=limits)
    )

    assert result.selected_policy == "control"
    assert result.reason == "no_point_feasible_policy"


@pytest.mark.parametrize("update", [{"benefit": float("nan")}, {"cost": 100.0}])
def test_incomplete_or_wrong_kind_of_outcome_is_not_dropped(update):
    discovery = _cohort("discovery")
    row = discovery.rows[0].model_copy(update=update)
    discovery = discovery.model_copy(update={"rows": (row, *discovery.rows[1:])})

    with pytest.raises(InvalidRequestError) as raised:
        evaluate_constrained_policy(discovery, _cohort("assessment"), plan=_plan())

    assert raised.value.code == "estimation.constrained_policy.invalid_row"
    assert raised.value.context["unit_id"] == row.unit_id
