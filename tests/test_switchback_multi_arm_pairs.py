"""Per-pair multi-arm comparison rows: wire shape, unavailable rows, and planning refusal."""

from __future__ import annotations

import itertools

import polars as pl
import pytest

from increment import from_switchback_frame
from increment.declarations import ContrastHypothesisKey
from increment.errors import InvalidRequestError
from increment.estimation.contrast import ContrastStats, UnavailableContrastStats, estimate_contrast
from increment.estimation.decision_types import ContrastDecisionProcedure
from increment.estimators import FixedCountOrder, SwitchbackAssignment, SwitchbackWindow
from increment.semantics.design import Randomized
from increment.semantics.unit_cycle import UnitCycleTApproximation
from tests.analysis_factory import bound_source


def _assignment(k, m, grain):
    return SwitchbackAssignment(
        periods_per_cycle=k,
        sequence=FixedCountOrder(treated_periods=m, independence_unit=grain),
        window=SwitchbackWindow(washout_steps=1, observation_steps=3, carryover_order=1),
    )


def _build(rows, assignment, *, metrics=None):
    k, m = assignment.periods_per_cycle, assignment.sequence.treated_periods
    return from_switchback_frame(
        pl.DataFrame(rows).reverse(),
        unit="u",
        cycle="c",
        period="p",
        step="s",
        group="arm",
        metrics={"response": "mean"} if metrics is None else metrics,
        identification=Randomized(control_group="A", allocation={"A": (k - m) / k, "B": m / k}),
        assignment=assignment,
    )


def _two_arm_rows():
    rows = []
    for i, unit in enumerate(("a", "b", "c")):
        for c in range(3):
            treated = {(c + i) % 6, (c + i + 3) % 6}
            for p in range(6):
                for s in range(4):
                    t = p in treated
                    rows.append(
                        {
                            "u": unit,
                            "c": c,
                            "p": p,
                            "s": s,
                            "arm": "B" if t else "A",
                            "response": 1000 * (s < 2) + (1 + p) ** 2 + (2 + c) * int(t) + s,
                        }
                    )
    return rows


def _schedule_pair(*, metric="orders", treatment="C", periods=4, treated=2, **extra):
    return UnavailableContrastStats(
        metric=metric,
        aggregation="sum",
        probability_ct=None,
        randomization_law="fixed_count",
        independence_grain="unit_cycle",
        periods_per_cycle=periods,
        treated_periods=treated,
        treatment_probability=treated / periods,
        washout_steps=1,
        carryover_order=1,
        observation_steps=3,
        retained_steps=2,
        control_group="A",
        treatment_group=treatment,
        n_units=10,
        n_cycles=20,
        mean_slope=1.0,
        failure_code="source.frame.switchback.schedule",
        failure_context={
            "metric": metric,
            "treatment_group": treatment,
            "reason": "missing_position_support",
            "positions": (0,),
            "order_draws": 20,
        },
        **extra,
    )


def test_one_position_per_arm_pair_row_validates_only_as_a_multi_arm_comparison():
    from increment.frame import MetricSpec
    from increment.switchback import (
        RetainedPeriodSummaries,
        SwitchbackArmComparisons,
        _fixed_count_stats,
    )

    units, cycles = ("u1", "u2"), (0, 1)
    labels, values = [], []
    orders = list(itertools.permutations(("A", "B", "C")))
    for unit_index in range(len(units)):
        for cycle in cycles:
            labels.extend(orders[(len(labels) // 3) % len(orders)])
            values.extend((10 + unit_index + cycle, 13 + unit_index, 17 + cycle))
    window = SwitchbackWindow(washout_steps=1, observation_steps=3, carryover_order=1)
    summary = RetainedPeriodSummaries(
        units=units,
        cycles=cycles,
        periods_per_cycle=3,
        keys=tuple(
            (unit, cycle, period) for unit in units for cycle in cycles for period in range(3)
        ),
        arms=tuple(labels),
        control_group="A",
        treatment_group="B",
        values={"orders": values},
        window=window,
    )
    assignment = SwitchbackAssignment(
        periods_per_cycle=3,
        sequence=FixedCountOrder(treated_periods={"B": 1, "C": 1}, independence_unit="unit_cycle"),
        window=window,
    )
    stats = _fixed_count_stats(assignment, (MetricSpec(name="orders", type="mean"),), summary)[
        "orders"
    ]
    assert isinstance(stats, SwitchbackArmComparisons)
    row = next(c for c in stats.comparisons if c.treatment_group == "B")
    assert row.multi_arm_comparison is True
    assert (row.periods_per_cycle, row.treated_periods, row.treatment_probability) == (2, 1, 0.5)
    procedure = ContrastDecisionProcedure(
        reference=UnitCycleTApproximation(),
        metric="orders",
        role="primary",
        alternative="two-sided",
        null_abs=0.0,
        alpha=0.05,
    )
    (result,) = estimate_contrast(row, procedure).results
    assert (result.periods_per_cycle, result.treated_periods) == (2, 1)
    with pytest.raises(InvalidRequestError):
        ContrastStats.model_validate({**row.model_dump(), "multi_arm_comparison": False})


def test_unsupported_comparison_is_unavailable_row_only():
    procedure = ContrastDecisionProcedure(
        reference=UnitCycleTApproximation(),
        metric="orders",
        role="primary",
        alternative="two-sided",
        null_abs=0.0,
        alpha=0.05,
    )
    computed = estimate_contrast(_schedule_pair(), procedure)
    assert computed.results == ()
    assert computed.evidence == {}
    assert set(computed.failures) == {ContrastHypothesisKey("orders", "A", "C")}


def test_planning_baseline_refuses_schedule_gap_without_reading_forecast_fields(monkeypatch):
    _, reader = _build(_two_arm_rows(), _assignment(6, 2, "unit_cycle"))
    source = bound_source(reader)
    stats = _schedule_pair(metric="response", treatment="B")
    monkeypatch.setattr(source, "contrast_stats", lambda metric: stats)
    with pytest.raises(InvalidRequestError) as caught:
        source.planning_baseline(source.metrics[0])
    assert caught.value.context["reason"] == "missing_position_support"


def _unavailable_arm_scope(alpha):
    from increment.estimation.contrast import SwitchbackArmComparisons, unavailable_contrast
    from increment.readouts._contrast_scope import scope_contrast_results

    _, reader = _build(_two_arm_rows(), _assignment(6, 2, "unit_cycle"))
    source = bound_source(reader)
    procedure = ContrastDecisionProcedure(
        reference=UnitCycleTApproximation(),
        metric="response",
        role="primary",
        alternative="two-sided",
        null_abs=0.0,
        alpha=alpha,
    )
    pairs = (
        _schedule_pair(
            metric="response", treatment="B", periods=2, treated=1, multi_arm_comparison=True
        ),
        _schedule_pair(
            metric="response", treatment="C", periods=3, treated=2, multi_arm_comparison=True
        ),
    )
    comparisons = SwitchbackArmComparisons(
        metric="response",
        control_group="A",
        periods_per_cycle=4,
        treated_periods={"B": 1, "C": 2},
        independence_grain="unit_cycle",
        draws=20,
        comparisons=pairs,
    )
    results = []
    for item in pairs:
        (failure,) = estimate_contrast(item, procedure).failures.values()
        results.append(unavailable_contrast(item, procedure, failure))
    return scope_contrast_results(
        results,
        metrics=source.metrics,
        stats={},
        arm_comparisons={"response": comparisons},
        procedures={"response": procedure},
    )


def test_scope_names_each_unavailable_arm_and_integrity_counts_each_arm():
    rows = _unavailable_arm_scope(0.05)
    assert rows.metadata is not None
    first = next(iter(rows))
    assert first.decision_scope_reason_context is not None
    assert first.decision_scope_reason_context["unavailable_comparisons"] == (
        ("response", "B"),
        ("response", "C"),
    )
    assert first.decision_scope_reason_context["unavailable_metrics"] == ("response",)
    (scope,) = rows.metadata.scope.by_source.values()
    (integrity,) = scope.integrity
    assert dict(integrity.context["treated_periods"]) == {"B": 1, "C": 2}
    assert dict(integrity.context["treatment_probability"]) == {"B": 0.25, "C": 0.5}


def test_multi_arm_scopes_differing_only_in_procedure_get_different_snapshot_ids():
    default = next(iter(_unavailable_arm_scope(0.05)))
    stricter = next(iter(_unavailable_arm_scope(0.10)))
    assert default.source_snapshot_id is not None
    assert default.source_snapshot_id != stricter.source_snapshot_id


def test_unavailable_arm_blocks_only_its_own_comparison():
    from types import SimpleNamespace

    from increment.decide.evaluator import _scope_blocked

    arm_scope = {
        "unavailable_metrics": ("response",),
        "unavailable_comparisons": (("response", "C"),),
    }

    def row(metric, treatment, context):
        return SimpleNamespace(
            metric=metric, treatment_group=treatment, decision_scope_reason_context=context
        )

    assert not _scope_blocked(row("response", "B", arm_scope))
    assert _scope_blocked(row("response", "C", arm_scope))
    assert not _scope_blocked(row("other", "B", arm_scope))
    assert _scope_blocked(
        row("other", "B", {"unavailable_metrics": ("other",), "unavailable_comparisons": ()})
    )
