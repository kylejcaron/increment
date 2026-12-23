"""The switchback planners judge the rule the runtime compiles from the plan."""

from __future__ import annotations

from typing import Literal

import pytest

from increment import ExperimentMetric
from increment.errors import CodedError
from increment.estimation.decision_types import ContrastDecisionProcedure
from increment.frame import MetricSpec
from increment.power import (
    SwitchbackBaseline,
    SwitchbackTrajectoryBaseline,
    SwitchbackWindowBaseline,
    switchback_achieved_power,
    switchback_minimum_detectable_effect,
    switchback_profile_plan,
    switchback_required_blocks_or_units,
)
from increment.power.switchback import (
    _two_arm_achieved_power,
    _two_arm_minimum_detectable_effect,
    _two_arm_required_blocks_or_units,
)
from increment.semantics.assignment import (
    BernoulliWindowOrder,
    FixedCountOrder,
    IndependentBernoulliOrder,
    SwitchbackAssignment,
    SwitchbackWindow,
)
from increment.semantics.models import AnalysisPlan
from increment.semantics.unit_cycle import UnitCycleTApproximation
from tests.power.test_planning_rule import _METRICS, _baseline, frame_rules

_WINDOW_ARMS = {"B": 0.25, "C": 0.25, "D": 0.25}


def _profile_alpha(plan: AnalysisPlan, metrics: list[MetricSpec], metric: str) -> float:
    grid = switchback_profile_plan(
        _baseline(metric), plan, metrics=metrics, sizes=[4], effects=[0.0], repetitions=2
    )
    return grid.procedure.alpha


def test_planner_alpha_matches_runtime_for_three_primaries_three_arms():
    plan = AnalysisPlan(alpha=0.05, alternative="two-sided", primary=_METRICS)
    metrics = [MetricSpec(name=m, type="mean") for m in _METRICS]
    runtime = frame_rules(plan, metrics)["orders"]
    assert _profile_alpha(plan, metrics, "orders") == runtime.alpha


def _guarded(*names: str) -> AnalysisPlan:
    """One primary, orders, with each named metric a guardrail.

    Switchback plans refuse secondary metrics, so a guardrail is the plan's other role.
    """
    return AnalysisPlan(
        alpha=0.05,
        alternative="two-sided",
        primary=("orders",),
        guardrails=[ExperimentMetric(metric=name, margin_abs=1.0) for name in names],
    )


def test_planner_alpha_matches_runtime_for_guardrail_metrics():
    plan = _guarded("visits", "revenue")
    metrics = [
        MetricSpec(name=m, type="mean", preferred_direction=None if m == "orders" else "increase")
        for m in _METRICS
    ]
    runtime = frame_rules(plan, metrics)
    for metric in _METRICS:
        assert _profile_alpha(plan, metrics, metric) == runtime[metric].alpha


def _window_baseline() -> SwitchbackWindowBaseline:
    return SwitchbackWindowBaseline(
        assignment=SwitchbackAssignment(
            sequence=BernoulliWindowOrder(
                probability_treated=_WINDOW_ARMS, independence_unit="unit_cycle"
            ),
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        ),
        metric="orders",
        control_group="control",
        windows_per_unit=16,
        sd_control=dict.fromkeys(_WINDOW_ARMS, 1.0),
    )


def _two_arm_baseline() -> SwitchbackBaseline:
    return SwitchbackBaseline(
        assignment=SwitchbackAssignment(
            sequence=IndependentBernoulliOrder(probability_ct=0.75),
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        ),
        metric="orders",
        control_group="control",
        treatment_group="treatment",
        aggregation="sum",
        estimand="retained_window_total_difference",
        cycles_per_unit=1,
        delta_ref=0.0,
        sd_a=1.0,
        sd_g=0.5,
        rho=0.0,
    )


def test_two_arm_public_call_equals_private_core():
    baseline = _two_arm_baseline()
    plan = AnalysisPlan(alpha=0.05, alternative="two-sided", primary=("orders",))
    # The rule a one-primary, two-arm plan compiles to, written out by hand.
    rule = ContrastDecisionProcedure(
        metric="orders",
        role="primary",
        alternative="two-sided",
        null_abs=0.0,
        alpha=0.05,
        reference=UnitCycleTApproximation(),
    )
    assert switchback_achieved_power(12, 1.0, baseline, plan) == _two_arm_achieved_power(
        12, 1.0, baseline, rule
    )
    assert switchback_minimum_detectable_effect(
        12, baseline, plan
    ) == _two_arm_minimum_detectable_effect(12, baseline, rule, target_power=0.8)
    assert switchback_required_blocks_or_units(
        1.0, baseline, plan
    ) == _two_arm_required_blocks_or_units(1.0, baseline, rule, target_power=0.8)


_ORDERS_PLAN = AnalysisPlan(alpha=0.05, alternative="two-sided", primary=("orders",))
_RATIO = MetricSpec(name="orders", type="ratio", numerator="n", denominator="d")


def _two_arm_profile(grain: Literal["unit_cycle", "shared_block"]) -> SwitchbackTrajectoryBaseline:
    return SwitchbackTrajectoryBaseline(
        assignment=SwitchbackAssignment(
            periods_per_cycle=4,
            sequence=FixedCountOrder(treated_periods=2, independence_unit=grain),
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        ),
        metric="orders",
        control_group="control",
        treatment_group="treatment",
        roster=("a",),
        cycles_per_unit=1,
        profiles=(((1, 2, 3, 4),),),
    )


@pytest.mark.parametrize(
    "plan_call",
    [
        pytest.param(
            lambda grain=grain: switchback_profile_plan(
                _two_arm_profile(grain),
                _ORDERS_PLAN,
                metrics=[_RATIO],
                sizes=[4],
                effects=[0.0],
                repetitions=2,
            ),
            id=f"ratio-over-{grain}-totals",
        )
        for grain in ("unit_cycle", "shared_block")
    ]
    + [
        pytest.param(
            lambda: switchback_achieved_power(
                12, 1.0, _two_arm_baseline(), _ORDERS_PLAN, metrics=[_RATIO]
            ),
            id="ratio-over-paired-mean",
        ),
        pytest.param(
            lambda: switchback_achieved_power(
                4,
                0.5,
                _window_baseline().model_copy(update={"metric_kind": "ratio"}),
                _ORDERS_PLAN,
                metrics=[MetricSpec(name="orders", type="mean")],
                arm="B",
            ),
            id="mean-over-ratio-pilot",
        ),
        pytest.param(
            lambda: switchback_achieved_power(  # ty: ignore[no-matching-overload]
                12,
                1.0,
                _two_arm_baseline(),
                ContrastDecisionProcedure(
                    metric="orders",
                    role="primary",
                    alternative="two-sided",
                    null_abs=0.0,
                    alpha=0.05,
                ),
            ),
            id="rule-in-place-of-plan",
        ),
    ],
)
def test_refusal_names_plan_not_procedure(plan_call):
    # Each plan asks for a test this pilot's model does not describe.
    with pytest.raises(CodedError) as caught:
        plan_call()
    assert caught.value.code == "power.switchback.plan"
    assert caught.value.context["field"] == "plan"
