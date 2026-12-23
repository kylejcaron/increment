"""Per-pair multi-arm comparison rows: wire shape, unavailable rows, and planning refusal."""

from __future__ import annotations

import itertools
from datetime import date
from typing import Any, Literal, cast

import narwhals as nw
import polars as pl
import pytest

from increment import (
    Method,
    SwitchbackObservationSchedule,
    draw_switchback_schedule,
    from_switchback_frame,
    run,
)
from increment._switchback_small_design import SMALL_DESIGN_NOTE
from increment.declarations import ContrastHypothesisKey
from increment.errors import CodedError, InvalidRequestError
from increment.estimation.contrast import (
    ContrastStats,
    UnavailableContrastStats,
    estimate_contrast,
)
from increment.estimation.decision_types import ContrastDecisionProcedure
from increment.estimation.results import contrast_p_value
from increment.estimators import (
    FixedCountOrder,
    IndependentBernoulliOrder,
    SharedScheduleOrder,
    SwitchbackAssignment,
    SwitchbackWindow,
)
from increment.frame import MetricSpec, from_switchback_panel
from increment.semantics.design import Randomized
from increment.semantics.models import AnalysisPlan
from increment.semantics.unit_cycle import (
    ProspectiveAssumptionProvenance,
    UnitCycleTApproximation,
    UnitCycleVarianceEnvelope,
)
from increment.switchback import SwitchbackArmComparisons, _pair_summaries
from tests.analysis_factory import bound_source, contrast_rows, view_readout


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


def _schedule_pair(*, metric="orders", treatment="C", periods=4, treated=2):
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
        multi_arm_comparison=True,
        failure_code="source.frame.switchback.schedule",
        failure_context={
            "metric": metric,
            "treatment_group": treatment,
            "reason": "missing_position_support",
            "positions": (0,),
            "order_draws": 20,
        },
    )


def _three_arm_stats():
    from increment.frame import MetricSpec
    from increment.switchback import RetainedPeriodSummaries, _fixed_count_stats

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
    return _fixed_count_stats(assignment, (MetricSpec(name="orders", type="mean"),), summary)[
        "orders"
    ]


def test_one_position_per_arm_pair_row_validates_only_as_a_multi_arm_comparison():
    stats = _three_arm_stats()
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
        _schedule_pair(metric="response", treatment="B", periods=2, treated=1),
        _schedule_pair(metric="response", treatment="C", periods=3, treated=2),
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


def test_one_treatment_percent_lift_row_keeps_percent_lift():
    from increment import run

    # K = 3, m = 1, unit-cycle: a, b, c each have one treated period in one cycle.
    table = {
        "a": (("B", 12), ("A", 10), ("A", 11)),
        "b": (("A", 8), ("B", 9), ("A", 7)),
        "c": (("A", 6), ("A", 8), ("B", 10)),
    }
    rows = [
        {"u": unit, "c": 0, "p": period, "s": 0, "arm": arm, "response": value}
        for unit, cells in table.items()
        for period, (arm, value) in enumerate(cells)
    ]
    assignment = SwitchbackAssignment(
        periods_per_cycle=3,
        sequence=FixedCountOrder(treated_periods=1, independence_unit="unit_cycle"),
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
    )
    experiment, reader = _build(rows, assignment)
    try:
        (result,) = contrast_rows(run(experiment, reader).readout())
    finally:
        reader.close()
    assert result.relative_unavailable_reason is None
    assert result.lift is not None


def _multi_arm_total_rows(
    pattern: tuple[str, ...],
    *,
    units: int,
    cycles: int,
    grain: str = "unit_cycle",
    conversion: bool = False,
):
    periods = len(pattern)
    effect = {"A": 0.0, "B": 1.5, "C": -0.8, "D": 2.2, "E": 0.6, "F": -1.1}
    rows = []
    for unit_index in range(units):
        unit = f"u{unit_index}"
        for cycle in range(cycles):
            offset = cycle if grain == "shared_block" else cycle + unit_index
            for period in range(periods):
                arm = pattern[(period + offset) % periods]
                for step in range(4):
                    value = (
                        10.0
                        + (unit_index + 1) * (1.0 + 0.5 * cycle)
                        + (period + 1) ** 2
                        + 0.3 * step
                        + effect[arm] * (1.0 + 0.1 * (unit_index % 2))
                    )
                    rows.append(
                        {
                            "u": unit,
                            "c": cycle,
                            "p": period,
                            "s": step,
                            "arm": arm,
                            # A conversion fires on a deterministic third of the scaled values.
                            "response": int(int(value * 10) % 3 == 0) if conversion else value,
                        }
                    )
    return rows


def _pair_only_rows(rows: list[dict[str, object]], treatment: str) -> list[dict[str, object]]:
    filtered = [row for row in rows if row["arm"] in ("A", treatment)]
    filtered.sort(key=lambda row: (row["u"], row["c"], row["p"], row["s"]))
    pair_rows: list[dict[str, object]] = []
    current_key: tuple[object, object] | None = None
    period_map: dict[object, int] = {}
    for row in filtered:
        key = (row["u"], row["c"])
        if key != current_key:
            current_key = key
            period_map = {}
        orig_period = row["p"]
        if orig_period not in period_map:
            period_map[orig_period] = len(period_map)
        pair_rows.append({**row, "p": period_map[orig_period]})
    return pair_rows


def _pair_sequence(arm_count: int, pair_k: int, grain: str):
    if pair_k >= 3:
        independence = cast(Literal["unit_cycle", "shared_block"], grain)
        return FixedCountOrder(treated_periods=arm_count, independence_unit=independence)
    if grain == "shared_block":
        return SharedScheduleOrder(probability_ct=0.5)
    return IndependentBernoulliOrder(probability_ct=0.5)


_TOTAL_CASES = (
    pytest.param(
        ("A", "B", "C", "D"),
        {"B": 1, "C": 1, "D": 1},
        4,
        14,
        "unit_cycle",
        id="K4_A1_B1_C1_D1",
    ),
    pytest.param(
        ("A", "A", "B", "C", "D"),
        {"B": 1, "C": 1, "D": 1},
        4,
        28,
        "unit_cycle",
        id="K5_A2_B1_C1_D1",
    ),
    pytest.param(
        ("A", "B", "C", "D", "E"),
        {"B": 1, "C": 1, "D": 1, "E": 1},
        4,
        14,
        "unit_cycle",
        id="K5_A1_B1_C1_D1_E1",
    ),
    pytest.param(
        ("A", "A", "B", "B", "C", "C", "D", "D"),
        {"B": 2, "C": 2, "D": 2},
        4,
        14,
        "shared_block",
        id="K8_A2_B2_C2_D2_shared_block",
    ),
    pytest.param(
        ("A", "B", "C", "D"),
        {"B": 1, "C": 1, "D": 1},
        4,
        14,
        "shared_block",
        id="K4_A1_B1_C1_D1_shared_block",
    ),
    # A mix and size no calibration simulated: three control periods, ten cycles.
    pytest.param(
        ("A", "A", "A", "B", "C"),
        {"B": 1, "C": 1},
        3,
        10,
        "unit_cycle",
        id="K5_A3_B1_C1_untested",
    ),
)


@pytest.mark.parametrize("metric", ("mean", "conversion"))
@pytest.mark.parametrize(
    ("pattern", "treated_periods", "units", "cycles", "grain"),
    _TOTAL_CASES,
)
def test_multi_arm_pair_equivalence_frame(pattern, treated_periods, units, cycles, grain, metric):
    alternative, alpha = "two-sided", 0.05
    periods = len(pattern)
    control_count = periods - sum(treated_periods.values())
    rows = _multi_arm_total_rows(
        pattern, units=units, cycles=cycles, grain=grain, conversion=metric == "conversion"
    )
    allocation = {
        "A": control_count / periods,
        **{arm: cnt / periods for arm, cnt in treated_periods.items()},
    }
    experiment, reader = from_switchback_frame(
        pl.DataFrame(rows),
        unit="u",
        cycle="c",
        period="p",
        step="s",
        group="arm",
        metrics={"response": metric},
        identification=Randomized(control_group="A", allocation=allocation),
        assignment=SwitchbackAssignment(
            periods_per_cycle=periods,
            sequence=FixedCountOrder(treated_periods=treated_periods, independence_unit=grain),
            window=SwitchbackWindow(washout_steps=1, observation_steps=3, carryover_order=1),
        ),
        plan=AnalysisPlan(alpha=alpha, alternative=alternative, primary=("response",)),
    )
    try:
        multi_rows = {
            row.treatment_group: row for row in contrast_rows(run(experiment, reader).readout())
        }
    finally:
        reader.close()

    assert set(multi_rows) == set(treated_periods)
    pair_alpha = alpha / len(treated_periods)
    for arm, arm_count in treated_periods.items():
        pair_k = control_count + arm_count
        pair_exp, pair_reader = from_switchback_frame(
            pl.DataFrame(_pair_only_rows(rows, arm)),
            unit="u",
            cycle="c",
            period="p",
            step="s",
            group="arm",
            metrics={"response": metric},
            identification=Randomized(
                control_group="A",
                allocation={"A": control_count / pair_k, arm: arm_count / pair_k},
            ),
            assignment=SwitchbackAssignment(
                periods_per_cycle=pair_k,
                sequence=_pair_sequence(arm_count, pair_k, grain),
                window=SwitchbackWindow(washout_steps=1, observation_steps=3, carryover_order=1),
            ),
            plan=AnalysisPlan(alpha=pair_alpha, alternative=alternative, primary=("response",)),
        )
        try:
            (pair_row,) = contrast_rows(run(pair_exp, pair_reader).readout())
        finally:
            pair_reader.close()

        multi_row = multi_rows[arm]
        assert multi_row.estimate is not None and pair_row.estimate is not None
        assert multi_row.estimand == pair_row.estimand
        assert multi_row.estimand.endswith("conversion_difference") == (metric == "conversion")
        assert multi_row.estimate.value == pytest.approx(pair_row.estimate.value, rel=1e-9)
        assert multi_row.standard_error == pytest.approx(pair_row.standard_error, rel=1e-9)
        assert multi_row.dof == pytest.approx(pair_row.dof, rel=1e-9)
        assert contrast_p_value(multi_row) == pytest.approx(contrast_p_value(pair_row), rel=1e-9)
        assert multi_row.alpha == pair_row.alpha


@pytest.mark.parametrize(
    ("pattern", "treated_periods", "units", "cycles", "grain"),
    _TOTAL_CASES,
)
def test_multi_arm_pair_equivalence_dataframe(pattern, treated_periods, units, cycles, grain):
    alternative, alpha = "two-sided", 0.05
    periods = len(pattern)
    control_count = periods - sum(treated_periods.values())
    rows = _multi_arm_total_rows(pattern, units=units, cycles=cycles, grain=grain)
    allocation = {
        "A": control_count / periods,
        **{arm: cnt / periods for arm, cnt in treated_periods.items()},
    }
    source = from_switchback_panel(
        pl.DataFrame(rows),
        unit="u",
        cycle="c",
        period="p",
        step="s",
        group="arm",
        metrics={"response": "mean"},
        identification=Randomized(control_group="A", allocation=allocation),
        assignment=SwitchbackAssignment(
            periods_per_cycle=periods,
            sequence=FixedCountOrder(treated_periods=treated_periods, independence_unit=grain),
            window=SwitchbackWindow(washout_steps=1, observation_steps=3, carryover_order=1),
        ),
        plan=AnalysisPlan(alpha=alpha, alternative=alternative, primary=("response",)),
    )
    metric = next(m for m in source.context.metrics if m.name == "response")
    stats = source.contrast_stats(metric)
    procedure = source.context.procedures["response"]
    assert isinstance(stats, SwitchbackArmComparisons)
    assert len(stats.comparisons) == len(treated_periods)
    multi_by_arm = {
        comp.treatment_group: estimate_contrast(comp, procedure).results[0]
        for comp in stats.comparisons
    }

    pair_alpha = alpha / len(treated_periods)
    for arm, arm_count in treated_periods.items():
        pair_k = control_count + arm_count
        pair_source = from_switchback_panel(
            pl.DataFrame(_pair_only_rows(rows, arm)),
            unit="u",
            cycle="c",
            period="p",
            step="s",
            group="arm",
            metrics={"response": "mean"},
            identification=Randomized(
                control_group="A",
                allocation={"A": control_count / pair_k, arm: arm_count / pair_k},
            ),
            assignment=SwitchbackAssignment(
                periods_per_cycle=pair_k,
                sequence=_pair_sequence(arm_count, pair_k, grain),
                window=SwitchbackWindow(washout_steps=1, observation_steps=3, carryover_order=1),
            ),
            plan=AnalysisPlan(alpha=pair_alpha, alternative=alternative, primary=("response",)),
        )
        pair_metric = next(m for m in pair_source.context.metrics if m.name == "response")
        pair_stats = pair_source.contrast_stats(pair_metric)
        (pair_res,) = estimate_contrast(
            pair_stats, pair_source.context.procedures["response"]
        ).results

        multi_res = multi_by_arm[arm]
        assert multi_res.estimate is not None and pair_res.estimate is not None
        assert multi_res.estimate.value == pytest.approx(pair_res.estimate.value, rel=1e-9)
        assert multi_res.standard_error == pytest.approx(pair_res.standard_error, rel=1e-9)
        assert multi_res.dof == pytest.approx(pair_res.dof, rel=1e-9)
        assert contrast_p_value(multi_res) == pytest.approx(contrast_p_value(pair_res), rel=1e-9)
        assert multi_res.alpha == pair_res.alpha


_SEVERAL_ARM_CASES = (
    pytest.param(
        ("A", "B", "C", "A"),
        {"B": 1, "C": 1},
        4,
        14,
        "unit_cycle",
        id="K4_A2_B1_C1_J2",
    ),
    _TOTAL_CASES[0],
)


def _fixed_count_source(pattern, treated_periods, units, cycles, grain, references):
    periods = len(pattern)
    control_count = periods - sum(treated_periods.values())
    rows = _multi_arm_total_rows(pattern, units=units, cycles=cycles, grain=grain)
    allocation = {
        "A": control_count / periods,
        **{arm: cnt / periods for arm, cnt in treated_periods.items()},
    }
    return from_switchback_panel(
        pl.DataFrame(rows),
        unit="u",
        cycle="c",
        period="p",
        step="s",
        group="arm",
        metrics={"response": "mean"},
        identification=Randomized(control_group="A", allocation=allocation),
        assignment=SwitchbackAssignment(
            periods_per_cycle=periods,
            sequence=FixedCountOrder(treated_periods=treated_periods, independence_unit=grain),
            window=SwitchbackWindow(washout_steps=1, observation_steps=3, carryover_order=1),
        ),
        plan=AnalysisPlan(alpha=0.05, alternative="two-sided", primary=("response",)),
        contrast_references=references,
    )


def _contrast_summary_by_arm(source):
    metric = next(m for m in source.context.metrics if m.name == "response")
    stats = source.contrast_stats(metric)
    procedure = source.context.procedures["response"]
    assert isinstance(stats, SwitchbackArmComparisons)
    summary = {}
    for comp in stats.comparisons:
        res = estimate_contrast(comp, procedure).results[0]
        assert res.estimate is not None
        summary[comp.treatment_group] = (
            res.estimate.value,
            res.standard_error,
            res.dof,
            contrast_p_value(res),
            res.alpha,
        )
    return summary


def _variance_envelope() -> UnitCycleVarianceEnvelope:
    return UnitCycleVarianceEnvelope(
        assignment=SwitchbackAssignment(
            sequence=IndependentBernoulliOrder(probability_ct=0.5),
            window=SwitchbackWindow(washout_steps=1, observation_steps=3, carryover_order=1),
        ),
        metric="response",
        control_group="A",
        treatment_group="B",
        response_meaning="retained_total",
        provenance=ProspectiveAssumptionProvenance(
            assumption_id="population-law",
            assumption_version="1",
            justification="Independent prospective scientific argument.",
            declaration_id="example",
        ),
        cycles_per_unit=1,
        residual_variance_upper=1,
    )


@pytest.mark.parametrize(
    ("pattern", "treated_periods", "units", "cycles", "grain"),
    _SEVERAL_ARM_CASES,
)
def test_declared_t_approximation_matches_omitted_on_several_arms(
    pattern, treated_periods, units, cycles, grain
):
    declared = _fixed_count_source(
        pattern,
        treated_periods,
        units,
        cycles,
        grain,
        {"response": UnitCycleTApproximation()},
    )
    omitted = _fixed_count_source(pattern, treated_periods, units, cycles, grain, None)
    assert declared.context == omitted.context
    assert _contrast_summary_by_arm(declared) == _contrast_summary_by_arm(omitted)


@pytest.mark.parametrize(
    ("pattern", "treated_periods", "units", "cycles", "grain"),
    _SEVERAL_ARM_CASES,
)
def test_variance_envelope_refuses_on_every_fixed_count_design(
    pattern, treated_periods, units, cycles, grain
):
    with pytest.raises(CodedError) as caught:
        _fixed_count_source(
            pattern,
            treated_periods,
            units,
            cycles,
            grain,
            {"response": _variance_envelope()},
        )
    assert caught.value.code == "unit_cycle.reference_mismatch"
    assert caught.value.context["reason"] == "assignment_or_groups"


def test_sample_ratio_flags_deviant_arm_three_treatments():
    pattern = ("A", "B", "C", "D")
    treated_periods = {"B": 1, "C": 1, "D": 1}
    rows = _multi_arm_total_rows(pattern, units=4, cycles=14, grain="unit_cycle")
    # Relabel the 3rd treatment arm D in (u0, cycle 0) to A so B and C keep their declared counts.
    bad_rows = [
        {**row, "arm": "A"} if row["u"] == "u0" and row["c"] == 0 and row["arm"] == "D" else row
        for row in rows
    ]
    kwargs: dict[str, Any] = {
        "unit": "u",
        "cycle": "c",
        "period": "p",
        "step": "s",
        "group": "arm",
        "metrics": {"response": "mean"},
        "identification": Randomized(
            control_group="A",
            allocation={"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25},
        ),
        "assignment": SwitchbackAssignment(
            periods_per_cycle=4,
            sequence=FixedCountOrder(
                treated_periods=treated_periods, independence_unit="unit_cycle"
            ),
            window=SwitchbackWindow(washout_steps=1, observation_steps=3, carryover_order=1),
        ),
        "plan": AnalysisPlan(alpha=0.05, alternative="two-sided", primary=("response",)),
    }
    for constructor in (from_switchback_frame, from_switchback_panel):
        with pytest.raises(CodedError) as caught:
            constructor(pl.DataFrame(bad_rows), **kwargs)
        assert caught.value.code == "source.frame.switchback.schedule"
        assert caught.value.context["reason"] == "invalid_period_assignment"
        assert caught.value.context["unit"] == "u0"
        assert caught.value.context["cycle"] == 0
        assert caught.value.context["observed_arms"] == ("A", "B", "C", "A")


def _fixed_count_design(pattern, treated_periods, units, cycles, grain="unit_cycle", names=("y",)):
    rows = _multi_arm_total_rows(pattern, units=units, cycles=cycles, grain=grain)
    metrics = [MetricSpec(name=name, type="mean", value_column="response") for name in names]
    return _multi_arm_experiment(
        rows, treated_periods, len(pattern), grain, metrics=metrics, primary=names
    )


def _coin_flip_design():
    from tests.test_switchback_window_frame import _frame_experiment, _labelled_units

    # 98 windows per store at a 10% chance per treated arm.
    return _frame_experiment(
        _labelled_units(units=4, cycles=98),
        metrics=("orders",),
        probability={"B": 0.1, "C": 0.1},
        control_group="A",
    )


@pytest.mark.parametrize(
    "design",
    [
        pytest.param(
            lambda: _fixed_count_design(("A", "A", "A", "B", "C"), {"B": 1, "C": 1}, 4, 14),
            id="three_control_periods",
        ),
        pytest.param(
            lambda: _fixed_count_design(
                ("A", "B", "C", "D", "E", "F"), dict.fromkeys("BCDEF", 1), 4, 14
            ),
            id="five_treatment_arms",
        ),
        pytest.param(
            lambda: _fixed_count_design(("A", "B", "C"), {"B": 1, "C": 1}, 4, 10),
            id="ten_cycles",
        ),
        pytest.param(_coin_flip_design, id="98_window_coin_flip"),
        pytest.param(
            lambda: _fixed_count_design(
                ("A", "B", "C", "D"), dict.fromkeys("BCD", 1), 4, 14, names=("a", "b", "c", "d")
            ),
            id="four_primaries",
        ),
    ],
)
def test_several_arm_design_runs_on_the_same_terms_as_two_arms(design):
    experiment, reader = design()
    try:
        rows = contrast_rows(run(experiment, reader).readout())
    finally:
        reader.close()
    assert len({row.treatment_group for row in rows}) >= 2
    for row in rows:
        assert row.estimate is not None and row.sampling_available, row.treatment_group


def test_comparison_with_few_repeats_says_so_once():
    # Ten shared blocks are fewer than fourteen independent repeats; fourteen are not.
    experiment, reader = _fixed_count_design(
        ("A", "B", "C"), {"B": 1, "C": 1}, 4, 10, grain="shared_block"
    )
    with reader:
        small = run(experiment, reader)
    # The small-design note comes first and keeps the t-approximation caveat after it.
    for row in contrast_rows(small.readout()):
        note = row.reference_qualification
        assert note is not None and note.startswith(SMALL_DESIGN_NOTE)
        assert "t approximation" in note.removeprefix(SMALL_DESIGN_NOTE)
    assert repr(small).count(SMALL_DESIGN_NOTE) == 1
    assert f"B vs A, C vs A: {SMALL_DESIGN_NOTE}" in repr(small)
    experiment, reader = _fixed_count_design(
        ("A", "B", "C"), {"B": 1, "C": 1}, 4, 14, grain="shared_block"
    )
    with reader:
        rows = contrast_rows(run(experiment, reader).readout())
    assert all(SMALL_DESIGN_NOTE not in (row.reference_qualification or "") for row in rows)


def test_several_arm_design_with_too_little_data_refuses_before_any_estimate():
    with pytest.raises(CodedError) as caught:
        experiment, reader = _fixed_count_design(("A", "B", "C"), {"B": 1, "C": 1}, 1, 14)
        with reader:
            run(experiment, reader)
    assert (caught.value.code, caught.value.context["reason"]) == (
        "source.frame.switchback.units",
        "insufficient_independent_units",
    )


def test_three_arm_journey_draw_analyze_rows():
    """A drawn three-treatment schedule analyses into one contrast row per treatment arm."""
    treated = {"B": 1, "C": 1, "D": 1}
    identification = Randomized(
        control_group="A", allocation={"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}
    )
    assignment = SwitchbackAssignment(
        periods_per_cycle=4,
        sequence=FixedCountOrder(treated_periods=treated, independence_unit="unit_cycle"),
        window=SwitchbackWindow(washout_steps=1, observation_steps=3, carryover_order=1),
    )
    schedule = draw_switchback_schedule(
        assignment,
        identification,
        units=[f"u{index}" for index in range(4)],
        cycles=14,
        seed=7,
        backend="polars",
    )
    # Each unit scales the per-step arm effect by 1 + 0.2 * (index - 1.5); the
    # four multipliers average to one, so unit-cycle contrasts differ while their
    # equal-weight mean is exactly the specified effect on each period total,
    # summed over the retained steps (observation_steps - carryover_order = 2).
    effect = {"A": 0.0, "B": 1.5, "C": -0.8, "D": 2.2}
    log = nw.from_native(schedule.assignments, eager_only=True)
    rows = [
        {
            "u": row["unit"],
            "c": row["cycle"],
            "p": row["period"],
            "s": step,
            "arm": row["group"],
            "response": 10.0
            + 0.5 * int(row["unit"][1:])
            + 0.2 * row["cycle"]
            + 0.3 * step
            + effect[row["group"]] * (1.0 + 0.2 * (int(row["unit"][1:]) - 1.5)),
        }
        for row in log.iter_rows(named=True)
        for step in range(4)
    ]
    experiment, reader = from_switchback_frame(
        pl.DataFrame(rows),
        unit="u",
        cycle="c",
        period="p",
        step="s",
        group="arm",
        metrics={"response": "mean"},
        identification=identification,
        assignment=assignment,
        plan=AnalysisPlan(alpha=0.05, alternative="two-sided", primary=("response",)),
    )
    try:
        results = contrast_rows(run(experiment, reader).readout())
    finally:
        reader.close()

    assert sorted(row.treatment_group for row in results) == ["B", "C", "D"]
    for row in results:
        assert row.control_group == "A"
        assert row.estimate is not None
        assert row.estimate.value == pytest.approx(2 * effect[row.treatment_group], rel=1e-9)
        assert row.standard_error is not None and row.standard_error > 0


def _j2_summary():
    import numpy as np

    from increment.switchback import RetainedPeriodSummaries

    units, cycles = ("u1", "u2"), (0, 1)
    arms = ("A", "B", "C", "C", "A", "B", "B", "C", "A", "A", "C", "B")
    positions = range(len(arms))
    return RetainedPeriodSummaries(
        units=units,
        cycles=cycles,
        periods_per_cycle=3,
        keys=tuple(
            (unit, cycle, period) for unit in units for cycle in cycles for period in range(3)
        ),
        arms=arms,
        control_group="A",
        treatment_group="B",
        values={"orders": [100 + p for p in positions]},
        window=SwitchbackWindow(washout_steps=1, observation_steps=3, carryover_order=1),
        forecasts={"orders": np.array([200.0 + p for p in positions]).reshape(2, 2, 3)},
        column_totals={"orders": [300 + p for p in positions]},
    )


def test_pair_summaries_keeps_only_pair_positions():
    import numpy as np

    pair = _pair_summaries(_j2_summary(), "C", "A")

    assert pair.arms == ("A", "C", "C", "A", "C", "A", "A", "C")
    assert pair.periods_per_cycle == 2
    assert pair.keys == tuple(
        (unit, cycle, period) for unit in ("u1", "u2") for cycle in (0, 1) for period in range(2)
    )
    assert (pair.control_group, pair.treatment_group) == ("A", "C")
    assert np.asarray(pair.values["orders"]).tolist() == [100, 102, 103, 104, 107, 108, 109, 110]
    assert np.asarray(pair.forecasts["orders"]).tolist() == [
        [[200, 202], [203, 204]],
        [[207, 208], [209, 210]],
    ]
    assert np.asarray(pair.column_totals["orders"]).tolist() == [
        300,
        302,
        303,
        304,
        307,
        308,
        309,
        310,
    ]


def test_pair_summaries_unknown_arm_refuses():
    with pytest.raises(CodedError) as caught:
        _pair_summaries(_j2_summary(), "Z", "A")
    assert caught.value.code == "source.frame.switchback.schedule"
    assert caught.value.context["reason"] == "invalid_period_assignment"


_RATIO = MetricSpec(name="y", type="ratio", numerator="num", denominator="den")
_RATIO_DESIGNS = (
    pytest.param(("A", "A", "B", "C"), {"B": 1, "C": 1}, "unit_cycle", id="two-treatments"),
    pytest.param(
        ("A", "B", "C", "D"), {"B": 1, "C": 1, "D": 1}, "unit_cycle", id="three-treatments"
    ),
    pytest.param(
        ("A", "B", "C", "D"),
        {"B": 1, "C": 1, "D": 1},
        "shared_block",
        id="K4_A1_B1_C1_D1_shared_block",
    ),
)


def _ratio_rows(rows):
    return [
        {
            **row,
            "num": row["response"],
            "den": 1.0 + 0.5 * (row["p"] % 3) + float(row["arm"] == "C"),
        }
        for row in rows
    ]


def _multi_arm_experiment(
    rows, treated_periods, periods, grain, *, metrics, forecasts=None, primary=("y",)
):
    control_count = periods - sum(treated_periods.values())
    allocation = {
        "A": control_count / periods,
        **{arm: cnt / periods for arm, cnt in treated_periods.items()},
    }
    return from_switchback_frame(
        pl.DataFrame(rows),
        unit="u",
        cycle="c",
        period="p",
        step="s",
        group="arm",
        metrics=metrics,
        pre_assignment_forecasts=None if forecasts is None else pl.DataFrame(forecasts),
        schedule=SwitchbackObservationSchedule(
            assignments=pl.DataFrame(rows).select("u", "c", "p", "arm").unique(),
            units=tuple(sorted({row["u"] for row in rows})),
            cycles=1 + max(row["c"] for row in rows),
        ),
        identification=Randomized(control_group="A", allocation=allocation),
        assignment=SwitchbackAssignment(
            periods_per_cycle=periods,
            sequence=FixedCountOrder(treated_periods=treated_periods, independence_unit=grain),
            window=SwitchbackWindow(washout_steps=1, observation_steps=3, carryover_order=1),
        ),
        plan=AnalysisPlan(alpha=0.05, alternative="two-sided", primary=primary),
    )


def _ratio_contrasts(rows, treated_periods, periods, grain):
    experiment, reader = _multi_arm_experiment(
        rows, treated_periods, periods, grain, metrics=[_RATIO]
    )
    try:
        results = contrast_rows(run(experiment, reader).readout())
        return {row.treatment_group: row for row in results}
    finally:
        reader.close()


def _ratio_view(rows, treated_periods, periods, grain):
    """Readout rows keyed by arm, with unavailable pairs kept as rows."""
    experiment, reader = _multi_arm_experiment(
        rows, treated_periods, periods, grain, metrics=[_RATIO]
    )
    try:
        results = contrast_rows(view_readout(experiment, reader))
        return {row.treatment_group: row for row in results}
    finally:
        reader.close()


def _pair_ratio_contrast(rows, arm, control_count, arm_count, alpha, grain):
    pair_k = control_count + arm_count
    experiment, reader = from_switchback_frame(
        pl.DataFrame(_pair_only_rows(rows, arm)),
        unit="u",
        cycle="c",
        period="p",
        step="s",
        group="arm",
        metrics=[_RATIO],
        identification=Randomized(
            control_group="A",
            allocation={"A": control_count / pair_k, arm: arm_count / pair_k},
        ),
        assignment=SwitchbackAssignment(
            periods_per_cycle=pair_k,
            sequence=_pair_sequence(arm_count, pair_k, grain),
            window=SwitchbackWindow(washout_steps=1, observation_steps=3, carryover_order=1),
        ),
        plan=AnalysisPlan(alpha=alpha, alternative="two-sided", primary=("y",)),
    )
    try:
        (row,) = contrast_rows(run(experiment, reader).readout())
    finally:
        reader.close()
    return row


@pytest.mark.parametrize(("pattern", "treated_periods", "grain"), _RATIO_DESIGNS)
def test_ratio_pair_equals_two_arm_pair_frame(pattern, treated_periods, grain):
    periods = len(pattern)
    control_count = periods - sum(treated_periods.values())
    rows = _ratio_rows(_multi_arm_total_rows(pattern, units=6, cycles=14, grain=grain))
    multi_rows = _ratio_contrasts(rows, treated_periods, periods, grain)
    assert set(multi_rows) == set(treated_periods)
    pair_alpha = 0.05 / len(treated_periods)
    for arm, arm_count in treated_periods.items():
        pair_row = _pair_ratio_contrast(rows, arm, control_count, arm_count, pair_alpha, grain)
        multi_row = multi_rows[arm]
        assert multi_row.estimate is not None and pair_row.estimate is not None
        assert multi_row.estimate.value == pytest.approx(pair_row.estimate.value, rel=1e-12)
        assert multi_row.standard_error == pytest.approx(pair_row.standard_error, rel=1e-12)
        assert multi_row.dof == pytest.approx(pair_row.dof, rel=1e-12)
        assert contrast_p_value(multi_row) == pytest.approx(contrast_p_value(pair_row), rel=1e-12)
        assert multi_row.alpha == pair_row.alpha


def test_ratio_denominator_uses_pair_positions_only():
    pattern, treated_periods = ("A", "B", "C", "D"), {"B": 1, "C": 1, "D": 1}
    rows = _ratio_rows(_multi_arm_total_rows(pattern, units=6, cycles=14))
    # Rescale only arm D's denominators: it lies outside the B-versus-A and C-versus-A pairs.
    rescaled = [{**row, "den": row["den"] * 3.0} if row["arm"] == "D" else row for row in rows]
    base = _ratio_contrasts(rows, treated_periods, 4, "unit_cycle")
    shifted = _ratio_contrasts(rescaled, treated_periods, 4, "unit_cycle")
    assert shifted["D"].estimate.value != pytest.approx(base["D"].estimate.value)
    for arm in ("B", "C"):
        assert shifted[arm].estimate.value == pytest.approx(base[arm].estimate.value, rel=1e-12)
        assert shifted[arm].standard_error == pytest.approx(base[arm].standard_error, rel=1e-12)


def _cell_index(rows, arm):
    """Position of unit u0's cycle-3 step-2 row in arm's period, a retained step."""
    return next(
        i
        for i, row in enumerate(rows)
        if (row["u"], row["c"], row["s"], row["arm"]) == ("u0", 3, 2, arm)
    )


def test_ratio_unobserved_arm_leaves_only_its_pairs_unavailable():
    pattern, treated_periods = ("A", "B", "C", "D"), {"B": 1, "C": 1, "D": 1}
    rows = _ratio_rows(_multi_arm_total_rows(pattern, units=6, cycles=14))
    index = _cell_index(rows, "C")
    unobserved = [{**row, "num": None} if i == index else row for i, row in enumerate(rows)]
    readout = _ratio_view(unobserved, treated_periods, 4, "unit_cycle")
    assert readout["B"].sampling_available
    assert readout["D"].sampling_available
    assert not readout["C"].sampling_available
    assert readout["C"].sampling_reason_code == "source.frame.switchback.response_unobserved"
    assert readout["C"].sampling_reason_context["arm"] == "C"


@pytest.mark.parametrize("gap", ["null_denominator", "absent_row"])
def test_ratio_denominator_gap_in_one_arm_leaves_only_its_pairs_unavailable(gap):
    pattern, treated_periods = ("A", "B", "C", "D"), {"B": 1, "C": 1, "D": 1}
    rows = _ratio_rows(_multi_arm_total_rows(pattern, units=6, cycles=14))
    index = _cell_index(rows, "C")
    if gap == "null_denominator":
        gapped = [{**row, "den": None} if i == index else row for i, row in enumerate(rows)]
    else:
        gapped = [row for i, row in enumerate(rows) if i != index]
    complete = _ratio_contrasts(rows, treated_periods, 4, "unit_cycle")
    readout = _ratio_view(gapped, treated_periods, 4, "unit_cycle")
    # B and D never read C's position, so they estimate exactly as on complete data.
    for arm in ("B", "D"):
        got, want = readout[arm], complete[arm]
        assert got.sampling_available
        assert got.estimate.value == pytest.approx(want.estimate.value, rel=1e-12)
        assert got.standard_error == pytest.approx(want.standard_error, rel=1e-12)
    assert not readout["C"].sampling_available
    assert readout["C"].sampling_reason_code == "source.frame.switchback.response_unobserved"
    assert readout["C"].sampling_reason_context["arm"] == "C"


def test_weak_denominator_in_the_run_leaves_only_that_pair_unavailable():
    # A run whose own data leaves one pair without an answer keeps every other pair and metric.
    pattern, treated_periods = ("A", "B", "C", "D"), {"B": 1, "C": 1, "D": 1}
    rows = _ratio_rows(_multi_arm_total_rows(pattern, units=6, cycles=14))
    # Arm C's denominator sits in one store: its mean is too variable for the t reference.
    weak = [
        {**row, "den": 1000.0 if row["u"] == "u0" else 0.001} if row["arm"] == "C" else row
        for row in rows
    ]
    orders = MetricSpec(name="orders", type="mean", value_column="response")
    experiment, reader = _multi_arm_experiment(
        weak, treated_periods, 4, "unit_cycle", metrics=[_RATIO, orders], primary=("y", "orders")
    )
    try:
        results = {
            (row.metric, row.treatment_group): row
            for row in contrast_rows(run(experiment, reader).readout())
        }
    finally:
        reader.close()
    assert set(results) == {(metric, arm) for metric in ("y", "orders") for arm in "BCD"}
    unavailable = results[("y", "C")]
    assert not unavailable.sampling_available
    assert unavailable.sampling_reason_code == "evidence.p_value.unavailable"
    context = unavailable.sampling_reason_context
    assert context is not None and context["reason"] == "weak_denominator"
    for key, row in results.items():
        if key != ("y", "C"):
            assert row.sampling_available and row.estimate is not None, key


_FORECAST = MetricSpec(
    name="y",
    type="mean",
    value_column="response",
    decision_method=Method.cuped(covariates="forecast"),
)


def _forecast_table(rows):
    """One pre-assignment forecast per unit-cycle-period, read off its step-0 row."""
    return [
        {
            "u": row["u"],
            "c": row["c"],
            "p": row["p"],
            "forecast": 9.0 + 0.8 * row["p"] + 0.4 * row["c"] + 0.5 * (int(row["u"][1:]) % 3),
            "forecast_at": date(2025, 1, 1),
            "assigned_at": date(2025, 1, 2),
        }
        for row in rows
        if row["s"] == 0
    ]


def _pair_forecast_table(forecasts, rows, arm):
    """Forecasts of the cells A and arm occupy, periods re-indexed as in _pair_only_rows."""
    periods: dict[tuple[str, int], set[int]] = {}
    for row in rows:
        if row["s"] == 0 and row["arm"] in ("A", arm):
            periods.setdefault((row["u"], row["c"]), set()).add(row["p"])
    ordered = {key: sorted(ps) for key, ps in periods.items()}
    return [
        {**f, "p": ordered[(f["u"], f["c"])].index(f["p"])}
        for f in forecasts
        if f["p"] in periods.get((f["u"], f["c"]), ())
    ]


def _forecast_view(rows, forecasts, treated_periods, periods, grain):
    """Readout rows keyed by arm, with unavailable pairs kept as rows."""
    experiment, reader = _multi_arm_experiment(
        rows, treated_periods, periods, grain, metrics=[_FORECAST], forecasts=forecasts
    )
    try:
        results = contrast_rows(view_readout(experiment, reader))
        return {row.treatment_group: row for row in results}
    finally:
        reader.close()


def _pair_forecast_contrast(rows, forecasts, arm, control_count, arm_count, alpha, grain):
    pair_k = control_count + arm_count
    experiment, reader = from_switchback_frame(
        pl.DataFrame(_pair_only_rows(rows, arm)),
        unit="u",
        cycle="c",
        period="p",
        step="s",
        group="arm",
        metrics=[_FORECAST],
        pre_assignment_forecasts=pl.DataFrame(_pair_forecast_table(forecasts, rows, arm)),
        identification=Randomized(
            control_group="A",
            allocation={"A": control_count / pair_k, arm: arm_count / pair_k},
        ),
        assignment=SwitchbackAssignment(
            periods_per_cycle=pair_k,
            sequence=_pair_sequence(arm_count, pair_k, grain),
            window=SwitchbackWindow(washout_steps=1, observation_steps=3, carryover_order=1),
        ),
        plan=AnalysisPlan(alpha=alpha, alternative="two-sided", primary=("y",)),
    )
    try:
        (row,) = contrast_rows(run(experiment, reader).readout())
    finally:
        reader.close()
    return row


@pytest.mark.parametrize(("pattern", "treated_periods", "grain"), _RATIO_DESIGNS)
def test_forecast_adjusted_pair_equals_two_arm_pair_frame(pattern, treated_periods, grain):
    periods = len(pattern)
    control_count = periods - sum(treated_periods.values())
    rows = _multi_arm_total_rows(pattern, units=6, cycles=14, grain=grain)
    forecasts = _forecast_table(rows)
    multi_rows = _forecast_view(rows, forecasts, treated_periods, periods, grain)
    assert set(multi_rows) == set(treated_periods)
    pair_alpha = 0.05 / len(treated_periods)
    for arm, arm_count in treated_periods.items():
        pair_row = _pair_forecast_contrast(
            rows, forecasts, arm, control_count, arm_count, pair_alpha, grain
        )
        multi_row = multi_rows[arm]
        assert multi_row.estimate is not None and pair_row.estimate is not None
        assert multi_row.estimate.value == pytest.approx(pair_row.estimate.value, rel=1e-12)
        assert multi_row.standard_error == pytest.approx(pair_row.standard_error, rel=1e-12)
        assert multi_row.dof == pytest.approx(pair_row.dof, rel=1e-12)
        assert contrast_p_value(multi_row) == pytest.approx(contrast_p_value(pair_row), rel=1e-12)
        assert multi_row.alpha == pair_row.alpha


def test_forecasts_use_pair_positions_only():
    pattern, treated_periods = ("A", "B", "C", "D"), {"B": 1, "C": 1, "D": 1}
    rows = _multi_arm_total_rows(pattern, units=6, cycles=14)
    forecasts = _forecast_table(rows)
    d_cells = {
        (row["u"], row["c"], row["p"]) for row in rows if row["s"] == 0 and row["arm"] == "D"
    }
    # Rescale only arm D's forecasts: it lies outside the B-versus-A and C-versus-A pairs.
    rescaled = [
        {**f, "forecast": f["forecast"] * 3.0} if (f["u"], f["c"], f["p"]) in d_cells else f
        for f in forecasts
    ]
    base = _forecast_view(rows, forecasts, treated_periods, 4, "unit_cycle")
    shifted = _forecast_view(rows, rescaled, treated_periods, 4, "unit_cycle")
    assert shifted["D"].estimate.value != pytest.approx(base["D"].estimate.value)
    for arm in ("B", "C"):
        assert shifted[arm].estimate.value == pytest.approx(base[arm].estimate.value, rel=1e-12)
        assert shifted[arm].standard_error == pytest.approx(base[arm].standard_error, rel=1e-12)


def test_missing_forecast_in_one_arm_leaves_only_its_pairs_unavailable():
    pattern, treated_periods = ("A", "B", "C", "D"), {"B": 1, "C": 1, "D": 1}
    rows = _multi_arm_total_rows(pattern, units=6, cycles=14)
    forecasts = _forecast_table(rows)
    arm_of_cell = {(row["u"], row["c"], row["p"]): row["arm"] for row in rows if row["s"] == 0}
    index = next(
        i
        for i, f in enumerate(forecasts)
        if (f["u"], f["c"]) == ("u0", 3) and arm_of_cell[(f["u"], f["c"], f["p"])] == "C"
    )
    gapped = [{**f, "forecast": None} if i == index else f for i, f in enumerate(forecasts)]
    complete = _forecast_view(rows, forecasts, treated_periods, 4, "unit_cycle")
    readout = _forecast_view(rows, gapped, treated_periods, 4, "unit_cycle")
    # B and D never read C's period, so they estimate exactly as on complete data.
    for arm in ("B", "D"):
        got, want = readout[arm], complete[arm]
        assert got.sampling_available
        assert got.estimate.value == pytest.approx(want.estimate.value, rel=1e-12)
        assert got.standard_error == pytest.approx(want.standard_error, rel=1e-12)
    assert not readout["C"].sampling_available
    assert readout["C"].sampling_reason_code == "source.frame.switchback.metric"
    context = readout["C"].sampling_reason_context
    assert context["reason"] == "missing_forecast"
    assert context["missing_count"] == 1
    assert context["metric"] == "y"
    assert context["column"] == "forecast"
    # The key names the analyst's forecast period, not the pair's renumbered one.
    assert tuple(context["first_missing_key"]) == ("u0", 3, forecasts[index]["p"])


_PERCENT_LIFT_CASES = (
    pytest.param(("A", "A", "B", "C"), {"B": 1, "C": 1}, 4, 14, "unit_cycle", id="K4_J2"),
    pytest.param(("A", "B", "C", "D"), {"B": 1, "C": 1, "D": 1}, 4, 14, "unit_cycle", id="K4_J3"),
    pytest.param(
        ("A", "B", "C", "D"),
        {"B": 1, "C": 1, "D": 1},
        4,
        14,
        "shared_block",
        id="K4_A1_B1_C1_D1_shared_block",
    ),
)


def _total_frame(rows, *, allocation, periods, sequence, alpha):
    return from_switchback_frame(
        pl.DataFrame(rows),
        unit="u",
        cycle="c",
        period="p",
        step="s",
        group="arm",
        metrics={"response": "mean"},
        identification=Randomized(control_group="A", allocation=allocation),
        assignment=SwitchbackAssignment(
            periods_per_cycle=periods,
            sequence=sequence,
            window=SwitchbackWindow(washout_steps=1, observation_steps=3, carryover_order=1),
        ),
        plan=AnalysisPlan(alpha=alpha, alternative="two-sided", primary=("response",)),
    )


def _total_contrasts(rows, *, periods, treated, grain, alpha):
    control_count = periods - sum(treated.values())
    allocation = {"A": control_count / periods, **{arm: n / periods for arm, n in treated.items()}}
    experiment, reader = _total_frame(
        rows,
        allocation=allocation,
        periods=periods,
        sequence=FixedCountOrder(treated_periods=treated, independence_unit=grain),
        alpha=alpha,
    )
    try:
        results = contrast_rows(run(experiment, reader).readout())
        return {row.treatment_group: row for row in results}
    finally:
        reader.close()


def _pair_total_contrast(rows, *, arm, control_count, arm_count, grain, alpha):
    pair_k = control_count + arm_count
    experiment, reader = _total_frame(
        _pair_only_rows(rows, arm),
        allocation={"A": control_count / pair_k, arm: arm_count / pair_k},
        periods=pair_k,
        sequence=_pair_sequence(arm_count, pair_k, grain),
        alpha=alpha,
    )
    try:
        (row,) = contrast_rows(run(experiment, reader).readout())
    finally:
        reader.close()
    return row


def _assert_intervals_match(left, right):
    assert len(left) == len(right)
    for (left_lo, left_hi), (right_lo, right_hi) in zip(left, right, strict=True):
        for a, b in ((left_lo, right_lo), (left_hi, right_hi)):
            if a is None or b is None:
                assert a is b
            else:
                assert a == pytest.approx(b, rel=1e-12)


@pytest.mark.parametrize(
    ("pattern", "treated_periods", "units", "cycles", "grain"),
    _PERCENT_LIFT_CASES,
)
def test_percent_lift_pair_matches_two_arm_pair_frame(
    pattern, treated_periods, units, cycles, grain
):
    periods = len(pattern)
    control_count = periods - sum(treated_periods.values())
    rows = _multi_arm_total_rows(pattern, units=units, cycles=cycles, grain=grain)
    multi_rows = _total_contrasts(
        rows, periods=periods, treated=treated_periods, grain=grain, alpha=0.05
    )
    assert set(multi_rows) == set(treated_periods)
    pair_alpha = 0.05 / len(treated_periods)
    for arm, arm_count in treated_periods.items():
        pair_row = _pair_total_contrast(
            rows,
            arm=arm,
            control_count=control_count,
            arm_count=arm_count,
            grain=grain,
            alpha=pair_alpha,
        )
        multi_row = multi_rows[arm]
        assert multi_row.relative_unavailable_reason is None
        assert pair_row.relative_unavailable_reason is None
        assert multi_row.lift is not None and pair_row.lift is not None
        assert multi_row.lift.value == pytest.approx(pair_row.lift.value, rel=1e-12)
        multi_set = multi_row.relative_confidence_set
        pair_set = pair_row.relative_confidence_set
        assert multi_set is not None and pair_set is not None
        assert multi_set.geometry == pair_set.geometry
        _assert_intervals_match(multi_set.intervals, pair_set.intervals)


def _assert_refused_as(multi_row, pair_row, *, construction):
    assert multi_row.relative_unavailable_reason == "unsupported_construction"
    assert pair_row.relative_unavailable_reason == "unsupported_construction"
    assert multi_row.relative_error_context is not None
    assert pair_row.relative_error_context is not None
    assert multi_row.relative_error_context["construction"] == construction
    assert pair_row.relative_error_context["construction"] == construction


def test_percent_lift_ratio_and_adjusted_refuse_as_two_arm():
    pattern, treated_periods, grain = ("A", "B", "C", "D"), {"B": 1, "C": 1, "D": 1}, "unit_cycle"
    periods = len(pattern)
    control_count = periods - sum(treated_periods.values())
    pair_alpha = 0.05 / len(treated_periods)
    base = _multi_arm_total_rows(pattern, units=6, cycles=14, grain=grain)

    ratio_rows = _ratio_rows(base)
    multi_ratio = _ratio_contrasts(ratio_rows, treated_periods, periods, grain)
    for arm, arm_count in treated_periods.items():
        pair_row = _pair_ratio_contrast(
            ratio_rows, arm, control_count, arm_count, pair_alpha, grain
        )
        _assert_refused_as(multi_ratio[arm], pair_row, construction="ratio")

    forecasts = _forecast_table(base)
    multi_forecast = _forecast_view(base, forecasts, treated_periods, periods, grain)
    for arm, arm_count in treated_periods.items():
        pair_row = _pair_forecast_contrast(
            base, forecasts, arm, control_count, arm_count, pair_alpha, grain
        )
        _assert_refused_as(multi_forecast[arm], pair_row, construction="forecast_adjusted")
