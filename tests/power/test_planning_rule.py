"""The planners' decision rule is the one the runtime compiles from the same plan."""

from __future__ import annotations

from datetime import date
from typing import Any

import polars as pl
import pytest

from increment import Method
from increment.errors import CodedError
from increment.frame import MetricSpec, from_switchback_panel
from increment.power._planning_rule import planning_procedure
from increment.power.switchback_profiles import SwitchbackTrajectoryBaseline
from increment.semantics.assignment import (
    FixedCountOrder,
    SwitchbackAssignment,
    SwitchbackWindow,
)
from increment.semantics.design import Randomized
from increment.semantics.models import AnalysisPlan

# A three-arm schedule of 4 stores and 14 cycles, planned with three primaries.
_PATTERN = ("control", "B", "C", "D")
_TREATED = {"B": 1, "C": 1, "D": 1}
_STORES = ("a", "b", "c", "d")
_CYCLES = 14
_METRICS = ("orders", "visits", "revenue")


def _assignment() -> SwitchbackAssignment:
    return SwitchbackAssignment(
        periods_per_cycle=len(_PATTERN),
        sequence=FixedCountOrder(treated_periods=_TREATED, independence_unit="unit_cycle"),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )


def _baseline(metric: str = "orders") -> SwitchbackTrajectoryBaseline:
    return SwitchbackTrajectoryBaseline(
        assignment=_assignment(),
        metric=metric,
        control_group="control",
        treatment_group="B",
        roster=("a",),
        cycles_per_unit=1,
        profiles=(((1, 2, 3, 4),),),
    )


def frame_rules(plan: AnalysisPlan | None, metrics: list[MetricSpec]) -> Any:
    """Every rule the dataframe runtime compiles for this plan; ``f`` is a per-cell forecast."""
    cells = [
        (index, store, cycle, period)
        for index, store in enumerate(_STORES)
        for cycle in range(_CYCLES)
        for period in range(len(_PATTERN))
    ]
    rows = [
        {
            "store": store,
            "cycle": cycle,
            "period": period,
            "step": 0,
            "arm": _PATTERN[(period + cycle + index) % len(_PATTERN)],
            **{m: float(1 + period + 2 * cycle + index * (k + 1)) for k, m in enumerate(_METRICS)},
        }
        for index, store, cycle, period in cells
    ]
    forecasts = pl.DataFrame(
        [
            {
                "store": store,
                "cycle": cycle,
                "period": period,
                "f": float(index + period),
                "forecast_at": date(2025, 1, 1),
                "assigned_at": date(2025, 1, 2),
            }
            for index, store, cycle, period in cells
        ]
    )
    adjusted = any(metric.decision_method is not None for metric in metrics)
    source = from_switchback_panel(
        pl.DataFrame(rows),
        unit="store",
        cycle="cycle",
        period="period",
        step="step",
        group="arm",
        metrics=metrics,
        identification=Randomized(
            control_group="control", allocation=dict.fromkeys(_PATTERN, 1 / len(_PATTERN))
        ),
        assignment=_assignment(),
        plan=plan,
        pre_assignment_forecasts=forecasts if adjusted else None,
    )
    return source.context.procedures


def _frame_rule(plan: AnalysisPlan | None, metrics: list[MetricSpec], name: str) -> Any:
    return frame_rules(plan, metrics)[name]


def _warehouse_rule(tmp_path: Any, name: str) -> tuple[Any, Any, Any]:
    """The runtime's rule for one metric of a warehouse plan that binds CUPED on revenue."""
    ibis = pytest.importorskip("ibis")
    from increment.semantics.loader import load
    from tests.test_switchback_warehouse_declaration import (
        _FORECASTS,
        _bind,
        _cuped_primary,
        _multi_arm_warehouse_declaration,
    )

    con = ibis.duckdb.connect()
    _, reader = _bind(
        tmp_path,
        con,
        _multi_arm_warehouse_declaration(len(_PATTERN), _TREATED, _CYCLES, forecasts=_FORECASTS),
        metrics=[
            {"type": "mean", "name": m, "entity": "store_id", "fact": fact, "aggregation": "sum"}
            for m, fact in zip(_METRICS, ("purchase", "session", "returns"), strict=True)
        ],
        primary=["orders", "visits", _cuped_primary("revenue")],
        allocation=dict.fromkeys(_PATTERN, 1 / len(_PATTERN)),
    )
    try:
        rule = reader._source.context.procedures[name]
    finally:
        reader.close()
        con.disconnect()
    definitions = load(tmp_path / "definitions.yaml")
    experiment = definitions.experiment("exp")
    assert experiment is not None
    declared = {metric.name: metric for metric in definitions.metrics}
    return rule, experiment.plan, [declared[m] for m in _METRICS]


@pytest.mark.parametrize(
    "route", ["frame", pytest.param("warehouse", marks=pytest.mark.integration)]
)
def test_planning_procedure_matches_runtime_rule(tmp_path, route):
    if route == "frame":
        plan = AnalysisPlan(alpha=0.05, alternative="two-sided", primary=_METRICS)
        metrics = [MetricSpec(name=m, type="mean") for m in _METRICS]
        runtime = _frame_rule(plan, metrics, "orders")
    else:
        runtime, plan, metrics = _warehouse_rule(tmp_path, "orders")
    assert planning_procedure(_baseline(), plan, metrics=metrics) == runtime


def test_planning_procedure_without_plan_matches_runtime_default():
    runtime = _frame_rule(None, [MetricSpec(name="orders", type="mean")], "orders")
    assert planning_procedure(_baseline(), None, metrics=None) == runtime


def test_planner_takes_the_metric_declarations_the_analysis_takes():
    plan = AnalysisPlan(alpha=0.05, alternative="two-sided", primary=_METRICS)
    runtime = _frame_rule(plan, [MetricSpec(name=m, type="mean") for m in _METRICS], "orders")
    assert planning_procedure(_baseline(), plan, metrics=dict.fromkeys(_METRICS, "mean")) == runtime
    # A bare name takes the pilot's own kind; any other bare name has no type to plan with.
    bare = ["orders", {"name": "visits", "type": "mean"}, {"name": "revenue", "type": "mean"}]
    assert planning_procedure(_baseline(), plan, metrics=bare) == runtime
    with pytest.raises(CodedError) as untyped:
        planning_procedure(_baseline(), plan, metrics=list(_METRICS))
    assert untyped.value.context["route"] == "Give each metric's type, e.g. {'orders': 'mean'}."
    with pytest.raises(CodedError) as caught:
        planning_procedure(_baseline(), plan, metrics=None)
    assert caught.value.context["route"] == "Pass the study's metric declarations as metrics=."


def test_planned_cuped_metric_carries_no_forecast():
    plan = AnalysisPlan(alpha=0.05, alternative="two-sided", primary=("orders", "revenue"))
    metrics = [
        MetricSpec(name="orders", type="mean"),
        MetricSpec(name="revenue", type="mean", decision_method=Method.cuped(covariates="f")),
    ]
    # Planning reads the pilot's unadjusted metric, so the planned rule carries no forecast.
    assert planning_procedure(_baseline("revenue"), plan, metrics=metrics).forecast_column is None


def test_planning_procedure_unknown_metric_refuses():
    plan = AnalysisPlan(alpha=0.05, alternative="two-sided", primary=("visits",))
    with pytest.raises(CodedError) as caught:
        planning_procedure(_baseline(), plan, metrics=[MetricSpec(name="visits", type="mean")])
    assert caught.value.code == "power.switchback.baseline"
    assert caught.value.context["reason"] == "metric_not_in_plan"
