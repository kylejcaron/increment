"""Focused tests for the eager narwhals switchback frame source."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from typing import Any, cast

import numpy as np
import polars as pl
import pytest

from increment import AnalysisPlan, SwitchbackObservationSchedule, from_switchback_frame
from increment.artifacts import artifact_context
from increment.errors import CapabilityError, CodedError, InvalidRequestError
from increment.estimation.contrast import ContrastStats
from increment.estimation.contrast_results import ContrastResult, ContrastResults
from increment.estimation.engine import Method
from increment.estimation.inference import Normal
from increment.frame import MetricSpec, from_switchback_panel
from increment.semantics.assignment import (
    BernoulliWindowOrder,
    FixedCountOrder,
    IndependentBernoulliOrder,
    ParallelAssignment,
    SharedScheduleOrder,
    SwitchbackAssignment,
    SwitchbackCalendar,
    SwitchbackWindow,
)
from increment.semantics.design import Randomized
from increment.semantics.models import InferenceSpec, Winsorization
from increment.semantics.unit_cycle import UnitCycleTApproximation
from increment.switchback import RetainedPeriodSummaries, reduce_switchback_period_summaries
from increment.workflows import assignment_diagnostic
from tests.analysis_factory import view_readout
from tests.capability_consumers_scalar import (
    IMPUTE_POOLED_MEAN,
    UNBOUNDED_RETENTION_SEQUENTIAL,
    refused,
)


def test_frame_input_type_refusals_name_the_route(monkeypatch):
    import ibis

    def forbidden_collect(self, *args, **kwargs):
        raise AssertionError("LazyFrame must not be collected")

    monkeypatch.setattr(pl.LazyFrame, "collect", forbidden_collect)

    cases: tuple[tuple[Any, str, str], ...] = (
        (
            ibis.memtable(
                {
                    "unit": ["u"],
                    "cycle": [0],
                    "period": ["control"],
                    "step": [0],
                    "group": ["control"],
                    "value": [1],
                }
            ),
            "Table",
            "table.to_pyarrow()",
        ),
        (
            pl.DataFrame(
                {
                    "unit": ["u"],
                    "cycle": [0],
                    "period": ["control"],
                    "step": [0],
                    "group": ["control"],
                    "value": [1],
                }
            ).lazy(),
            "LazyFrame",
            ".collect()",
        ),
        (
            [
                {
                    "unit": "u",
                    "cycle": 0,
                    "period": "control",
                    "step": 0,
                    "group": "control",
                    "value": 1,
                }
            ],
            "list",
            "a supported eager dataframe, such as pandas, Polars, or Arrow",
        ),
    )
    for frame, input_type, route in cases:
        with pytest.raises(InvalidRequestError) as caught:
            from_switchback_panel(
                cast(Any, frame),
                unit="unit",
                cycle="cycle",
                period="period",
                step="step",
                group="group",
                metrics={"value": "mean"},
                identification=_identification(),
                assignment=_assignment(),
            )
        assert caught.value.code == "source.frame.input_type"
        assert caught.value.context == {
            "constructor": "from_switchback_panel",
            "input_type": input_type,
            "route": route,
        }


def test_exact_shared_block_sums_preserve_signed_binary_values():
    from increment.switchback import _exact_shared_block_sums

    values = np.asarray([0.1, 0.3, 0.2, 0.4, 0.5, 0.9, 0.7, 0.8])
    totals = _exact_shared_block_sums(values, n_units=2, n_cycles=2, rows=1)
    assert totals == [
        Fraction(0.3) - Fraction(0.1) + Fraction(0.9) - Fraction(0.5),
        Fraction(0.4) - Fraction(0.2) + Fraction(0.8) - Fraction(0.7),
    ]
    assert [float(total) for total in totals] == [0.6, 0.3000000000000001]


def test_prospective_reference_binding_and_sufficient_state_are_preserved():
    from tests.estimation.test_unit_cycle_envelope import envelope

    reference = envelope(p=0.75, cycles=2, metric="mean").model_copy(
        update={"assignment": _assignment()}
    )
    references = {"mean": reference}
    source = _source(metrics={"mean": "mean"}, contrast_references=references)
    references.clear()
    assert source.contrast_references["mean"] == reference
    assert source.context.procedures["mean"].reference == reference
    with pytest.raises(TypeError):
        source.contrast_references["mean"] = UnitCycleTApproximation()  # type: ignore[index]
    stats = source.contrast_stats(source.metrics[0])
    assert stats.mean_slope == pytest.approx(4 / 3)
    assert (stats.ct_cycles, stats.tc_cycles) == (2, 2)
    assert stats.minimum_cycles_per_unit == stats.maximum_cycles_per_unit == 2
    assert stats.washout_steps == 1
    assert ContrastStats.model_validate_json(stats.model_dump_json()) == stats


def test_ordinary_panel_uses_independent_units_for_uncertainty():
    from scipy.stats import t

    experiment, resolver = from_switchback_frame(
        pl.DataFrame(_rows()),
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics={"mean": "mean"},
        identification=_identification(),
        assignment=_assignment(),
    )

    result = view_readout(experiment, resolver)[0]
    assert isinstance(result, ContrastResult)
    # Cycle-weighted unit contrasts are 42 and -102, not eight independent periods.
    assert result.estimate.value == pytest.approx(-30)
    assert result.standard_error == pytest.approx(72)
    assert result.dof == 1
    critical = t.isf(result.alpha / 2, 1)
    assert result.estimate.lb == pytest.approx(-30 - critical * 72)
    assert result.estimate.ub == pytest.approx(-30 + critical * 72)


def test_switchback_public_analysis_persists_and_round_trips(tmp_path):
    from increment import RunResult, run
    from increment.errors import CodedError
    from increment.store import ParquetResultsStore

    experiment, resolver = from_switchback_frame(
        pl.DataFrame(_rows()),
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics={"mean": "mean"},
        identification=_identification(),
        assignment=_assignment(),
        experiment_id="switchback",
    )
    with resolver:
        store = ParquetResultsStore(tmp_path)
        saved = run(experiment, resolver, results_store=store)
        handle = store.open_run("switchback", saved.run.analysis_spec_hash, saved.run.run_id)
        (cell,) = handle.envelope().cells
        assert cell.identity.key.value_scale == "absolute"
        assert handle.envelope().cells == saved.cells
        # A saved switchback run keeps no decision plan to decide it again from.
        with pytest.raises(CodedError) as restored:
            RunResult.from_handle(handle, registration=experiment.registration)
        assert restored.value.code == "store.decision.reference_invalid"


def test_switchback_analysis_run_reports_unsupported_assignment_integrity():
    experiment, resolver = from_switchback_frame(
        pl.DataFrame(_rows()),
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics={"mean": "mean"},
        identification=_identification(),
        assignment=_assignment(),
    )

    results = view_readout(experiment, resolver)

    assert results.metadata is not None
    (integrity,) = next(iter(results.metadata.scope.by_source.values())).integrity
    assert integrity.status == "unsupported_assignment"
    assert integrity.code == "integrity.switchback_assignment_law"


def test_switchback_metric_names_match_explicit_specs() -> None:
    rows = _rows()
    inferred_experiment, inferred_resolver = from_switchback_frame(
        pl.DataFrame(rows),
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics=["mean", "converted"],
        identification=_identification(),
        assignment=_assignment(),
    )
    explicit_experiment, explicit_resolver = from_switchback_frame(
        pl.DataFrame(rows),
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics=[
            MetricSpec(name="mean", type="mean"),
            MetricSpec(name="converted", type="conversion"),
        ],
        identification=_identification(),
        assignment=_assignment(),
    )
    try:
        by_metric_inferred = {
            row.metric: row for row in view_readout(inferred_experiment, inferred_resolver)
        }
        by_metric_explicit = {
            row.metric: row for row in view_readout(explicit_experiment, explicit_resolver)
        }
        assert by_metric_inferred.keys() == by_metric_explicit.keys()
        for metric, result in by_metric_inferred.items():
            expected = by_metric_explicit[metric]
            assert isinstance(result, ContrastResult)
            assert isinstance(expected, ContrastResult)
            for field in ("value", "lb", "ub"):
                assert getattr(result.estimate, field) == pytest.approx(
                    getattr(expected.estimate, field)
                )
    finally:
        inferred_resolver.close()
        explicit_resolver.close()


def test_switchback_integer_metric_name_requires_explicit_type() -> None:
    rows = [dict(row, orders=int(cast(float, row["mean"]))) for row in _rows()]
    with pytest.raises(InvalidRequestError) as raised:
        from_switchback_frame(
            pl.DataFrame(rows),
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics=["orders"],
            identification=_identification(),
            assignment=_assignment(),
        )
    assert raised.value.code == "frame.metrics.type_required"
    assert raised.value.context == {
        "metric": "orders",
        "dtype": "Int64",
        "options": ("mean", "conversion"),
    }


def test_artifact_context_refuses_switchback_source_with_method_context():
    experiment, resolver = from_switchback_frame(
        pl.DataFrame(_rows()),
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics={"mean": "mean"},
        identification=_identification(),
        assignment=_assignment(),
    )
    with pytest.raises(CapabilityError) as raised:
        _ = artifact_context(experiment, resolver)

    assert raised.value.code == "facade.analysis.contrast_unavailable"
    assert raised.value.context["method"] == "artifact_context"


@pytest.mark.parametrize("mismatch", ["assignment", "groups", "conversion", "unknown"])
def test_invalid_envelope_identity_refuses_before_frame_access(monkeypatch, mismatch):
    from tests.estimation.test_unit_cycle_envelope import envelope

    reference = envelope(p=0.75, cycles=2, metric="mean").model_copy(
        update={"assignment": _assignment()}
    )
    metrics = {"mean": "mean"}
    if mismatch == "assignment":
        reference = reference.model_copy(update={"assignment": _assignment(p_ct=0.5)})
    elif mismatch == "groups":
        reference = reference.model_copy(update={"control_group": "other"})
    elif mismatch == "conversion":
        metrics = {"mean": "conversion"}
    else:
        reference = reference.model_copy(update={"metric": "unknown"})

    def fail(*args, **kwargs):
        pytest.fail("reference identity must be checked before column access")

    monkeypatch.setattr("increment._frame_validation._validate_columns", fail)
    with pytest.raises(InvalidRequestError) as caught:
        from_switchback_panel(
            pl.DataFrame(),
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics=metrics,
            identification=_identification(),
            assignment=_assignment(),
            contrast_references={reference.metric: reference},
        )
    assert caught.value.code == "unit_cycle.reference_mismatch"


def test_envelope_cycle_mismatch_refuses_before_reduction(monkeypatch):
    from tests.estimation.test_unit_cycle_envelope import envelope

    reference = envelope(p=0.75, cycles=1, metric="mean").model_copy(
        update={"assignment": _assignment()}
    )

    def fail(*args, **kwargs):
        pytest.fail("cycle identity must be checked before reducing outcomes")

    monkeypatch.setattr("increment.switchback._build_stats", fail)
    with pytest.raises(InvalidRequestError) as caught:
        _source(metrics={"mean": "mean"}, contrast_references={"mean": reference})
    assert caught.value.code == "unit_cycle.reference_mismatch"
    assert caught.value.context["reason"] == "cycles_per_unit"


@pytest.mark.parametrize("n", [1, 4])
def test_same_order_zero_sample_se_has_finite_envelope_inference(n):
    from tests.estimation.test_unit_cycle_envelope import envelope

    reference = envelope(p=0.9, metric="mean")
    rows = [
        {
            "unit": f"u{u}",
            "cycle": 0,
            "period": period,
            "step": 0,
            "group": "control" if period == 0 else "treatment",
            "mean": float(period),
        }
        for u in range(n)
        for period in range(2)
    ]
    experiment, resolver = from_switchback_frame(
        pl.DataFrame(rows),
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics={"mean": "mean"},
        identification=_identification(),
        assignment=reference.assignment,
        contrast_references={"mean": reference},
    )
    result = view_readout(experiment, resolver)[0]
    assert isinstance(result, ContrastResult)
    assert result.estimate.value == pytest.approx(1 / 1.8)
    assert result.mean_slope == pytest.approx(1 / 1.8)
    assert result.standard_error == (None if n == 1 else 0)
    assert result.estimate.lb is not None and result.estimate.ub is not None
    assert (result.ct_cycles, result.tc_cycles) == (n, 0)


def test_ht_cycle_average_avoids_overflow_of_a_representable_mean():
    from increment.switchback import _unit_cycle_average

    assert _unit_cycle_average([1e308, 1e308]) == 1e308
    assert _unit_cycle_average([1e308, 1e308, -1e308, -1e308]) == 0


@pytest.mark.parametrize(
    "dtype,values",
    [
        (
            "float64",
            [1.1, -2.2, 5e-324, -5e-324, 1e308, -1e308, 0.0, -0.0, 2.0**-1074, 3.0 * 2.0**1000],
        ),
        ("int64", [2**63 - 1, -(2**63), 1, -1, 0, 2**53 + 1, -(2**53) - 1]),
        ("uint64", [2**64 - 1, 0, 1, 2**32, 2**32 - 1, 2**63]),
    ],
)
def test_exact_group_sums_match_rational_sums_on_adversarial_scalars(dtype, values):
    import numpy as np

    from increment.switchback import _exact_group_sums

    array = np.asarray(values, dtype=dtype)
    assert array.tolist() == values
    signs = np.array([1 if index % 3 else -1 for index in range(len(values))])
    groups = np.arange(len(values)) % 2
    expected = [
        sum(
            (
                Fraction(int(sign)) * Fraction(value)
                for value, sign, group in zip(values, signs, groups, strict=True)
                if group == target
            ),
            Fraction(0),
        )
        for target in range(2)
    ]
    assert _exact_group_sums(array, signs, groups, 2) == expected


def _exact_envelope_source(rows, *, steps=1, cycles=1):
    from tests.estimation.test_unit_cycle_envelope import envelope

    reference = envelope(p=0.75, variance=0, cycles=cycles, metric="mean").model_copy(
        update={"assignment": _assignment(washout=0, observation=steps)}
    )
    return from_switchback_panel(
        pl.DataFrame(rows),
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics={"mean": "mean"},
        identification=_identification(),
        assignment=reference.assignment,
        contrast_references={"mean": reference},
    ), reference


@pytest.mark.parametrize(
    "effect,null,p_value",
    [
        (1.1, 1.1, 1.0),
        (math.nextafter(1.0, math.inf), 1.0, 0.0),
    ],
)
def test_exact_raw_scalar_envelope_residual(effect, null, p_value):
    from increment.estimation.contrast import estimate_contrast
    from tests.estimation.test_unit_cycle_envelope import procedure

    rows = [
        {
            "unit": "u0",
            "cycle": 0,
            "period": period,
            "step": 0,
            "group": "control" if period == 0 else "treatment",
            "mean": 0.0 if period == 0 else effect,
        }
        for period in range(2)
    ]
    source, reference = _exact_envelope_source(rows)
    stats = source.contrast_stats(source.metrics[0])
    exact = Fraction(effect) * Fraction(2, 3)
    assert stats.exact_delta_total == (exact.numerator, exact.denominator)
    result = estimate_contrast(stats, procedure(reference, metric="mean", null_abs=null)).results[0]
    assert result.estimate is not None
    assert result.estimate.value == float(exact)
    assert result.residual_p_value == p_value
    assert result.refusal_probability_upper == result.residual_cutoff == 0
    assert result.estimate.lb == result.estimate.ub == effect


def _five_row_true_null_rows(orders):
    return [
        {
            "unit": unit,
            "cycle": cycle,
            "period": period,
            "step": step,
            "group": "control" if (period == 0) == ct else "treatment",
            "mean": 0.0 if (period == 0) == ct and step == 4 else 1.1,
        }
        for unit, unit_orders in orders.items()
        for cycle, ct in enumerate(unit_orders)
        for period in range(2)
        for step in range(5)
    ]


@pytest.mark.parametrize("ct", [True, False])
@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
def test_five_raw_rows_true_null_is_exact_under_row_permutations(ct, alternative):
    from increment.estimation.contrast import estimate_contrast
    from tests.estimation.test_unit_cycle_envelope import procedure

    rows = _five_row_true_null_rows({"u0": [ct]})
    assert math.fsum([1.1] * 5) == 5.5
    assert 5 * Fraction(1.1) - Fraction(5.5) == Fraction(1, 2**51)
    exact = Fraction(1.1) * (Fraction(2, 3) if ct else 2)
    results = []
    for ordered in (rows, rows[::-1], rows[3:] + rows[:3], rows[::2] + rows[1::2]):
        source, reference = _exact_envelope_source(ordered, steps=5)
        stats = source.contrast_stats(source.metrics[0])
        assert stats.exact_delta_total == (exact.numerator, exact.denominator)
        result = estimate_contrast(
            stats, procedure(reference, metric="mean", null_abs=1.1, alternative=alternative)
        ).results[0]
        assert result.estimate is not None
        assert result.estimate.value == float(exact)
        assert result.residual_p_value == 1.0
        if alternative != "less":
            assert result.estimate.lb == 1.1
        if alternative != "greater":
            assert result.estimate.ub == 1.1
        assert result.refusal_probability_upper == result.residual_cutoff == 0
        results.append(result.model_dump_json())
    assert all(result == results[0] for result in results)


def test_five_raw_rows_exact_state_survives_cycle_and_partition_permutations():
    from itertools import permutations

    from increment.estimation.contrast import (
        ContrastPartition,
        estimate_contrast,
        reduce_contrast_partitions,
    )
    from tests.estimation.test_unit_cycle_envelope import procedure

    orders = {"a": [True, False], "b": [True, False], "c": [True, False]}
    rows = _five_row_true_null_rows(orders)
    whole, reference = _exact_envelope_source(rows, steps=5, cycles=2)
    whole_stats = whole.contrast_stats(whole.metrics[0])
    exact_mean = Fraction(1.1) * Fraction(4, 3)
    exact_total = 3 * exact_mean
    assert whole_stats.exact_delta_total == (exact_total.numerator, exact_total.denominator)
    expected = estimate_contrast(
        whole_stats, procedure(reference, metric="mean", null_abs=1.1)
    ).results[0]
    assert expected.residual_p_value == 1.0
    assert expected.estimate is not None
    assert expected.estimate.value == float(exact_mean)
    parts = []
    for unit in orders:
        unit_rows = [row for row in rows[::-1] if row["unit"] == unit]
        source, _ = _exact_envelope_source(unit_rows, steps=5, cycles=2)
        stats = source.contrast_stats(source.metrics[0])
        assert stats.exact_delta_total is not None
        assert stats.mean_slope is not None and stats.ct_cycles is not None
        part = ContrastPartition(
            metric=stats.metric,
            aggregation=stats.aggregation,
            probability_ct=stats.probability_ct,
            randomization_law=stats.randomization_law,
            independence_grain=stats.independence_grain,
            carryover_order=stats.carryover_order,
            observation_steps=stats.observation_steps,
            retained_steps=stats.retained_steps,
            control_group=stats.control_group,
            treatment_group=stats.treatment_group,
            washout_steps=stats.washout_steps,
            unit_deltas={unit: math.fsum((stats.reference_delta, stats.mean_residual))},
            exact_unit_deltas={unit: stats.exact_delta_total},
            cycles_by_unit={unit: stats.n_cycles},
            unit_slopes={unit: stats.mean_slope},
            ct_counts_by_unit={unit: stats.ct_cycles},
        )
        parts.append(ContrastPartition.model_validate_json(part.model_dump_json()))
    for ordered in permutations(parts):
        merged = reduce_contrast_partitions(ordered)
        assert merged.exact_delta_total == whole_stats.exact_delta_total
        actual = estimate_contrast(
            merged, procedure(reference, metric="mean", null_abs=1.1)
        ).results[0]
        assert actual.model_dump_json() == expected.model_dump_json()
    reversed_cycles = [dict(row, cycle=1 - row["cycle"]) for row in rows[::-1]]
    reordered, _ = _exact_envelope_source(reversed_cycles, steps=5, cycles=2)
    assert (
        reordered.contrast_stats(reordered.metrics[0]).exact_delta_total
        == whole_stats.exact_delta_total
    )


def test_exhausted_admission_budget_refuses_before_response_reduction(monkeypatch):
    from increment.semantics.models import AnalysisPlan
    from tests.estimation.test_unit_cycle_envelope import envelope

    reference = envelope(p=0.5, metric="mean")
    rows = [
        {
            "unit": f"u{u}",
            "cycle": 0,
            "period": period,
            "step": 0,
            "group": "control" if (period == 0) == (u < 20) else "treatment",
            "mean": float(period),
        }
        for u in range(40)
        for period in range(2)
    ]

    def fail(*args, **kwargs):
        pytest.fail("admission budget must be checked before response reduction")

    monkeypatch.setattr("increment.switchback._build_stats", fail)
    with pytest.raises(InvalidRequestError) as caught:
        from_switchback_panel(
            pl.DataFrame(rows),
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics={"mean": "mean"},
            identification=_identification(),
            assignment=reference.assignment,
            contrast_references={"mean": reference},
            plan=AnalysisPlan(primary="mean", alpha=1e-20),
        )
    assert caught.value.code == "unit_cycle.error_budget_exhausted"


def _assignment(
    *,
    washout: int = 1,
    observation: int = 2,
    p_ct: float = 0.75,
    carryover_order: int = 0,
    burnout: int = 0,
):
    return SwitchbackAssignment(
        sequence=IndependentBernoulliOrder(probability_ct=p_ct),
        window=SwitchbackWindow(
            washout_steps=washout,
            observation_steps=observation,
            carryover_order=carryover_order,
            burnout_steps=burnout,
        ),
    )


def _identification() -> Randomized:
    return Randomized(
        control_group="control",
        allocation={"control": 0.5, "treatment": 0.5},
    )


def test_unit_cycle_cloning_preserves_independent_n_and_uncertainty():
    from increment.estimation.contrast import estimate_contrast
    from increment.estimation.decision_types import ContrastDecisionProcedure

    rows = _rows()
    cloned = rows + [dict(row, cycle=cast(int, row["cycle"]) + 2) for row in rows]
    proc = ContrastDecisionProcedure(
        reference=UnitCycleTApproximation(),
        metric="mean",
        role="primary",
        alpha=0.05,
        alternative="two-sided",
        null_abs=0.0,
    )
    results = []
    for panel in (rows, cloned):
        src = _source(panel, metrics={"mean": "mean"}, assignment=_assignment(p_ct=0.5))
        stats = src.contrast_stats(src.metrics[0])
        results.append(estimate_contrast(stats, proc).results[0])
    original, repeated = results
    assert original.n_units == repeated.n_units == 2
    assert repeated.n_cycles == 2 * original.n_cycles
    assert repeated.dof == original.dof
    assert repeated.estimate == original.estimate
    assert repeated.standard_error == original.standard_error
    with pytest.raises(InvalidRequestError) as caught:
        _source(rows + rows)
    assert caught.value.context["reason"] == "duplicate_schedule_cells"


def test_all_same_order_unit_point_has_no_fabricated_interval():
    from increment.estimation.contrast import estimate_contrast
    from increment.estimation.decision_types import ContrastDecisionProcedure

    rows = [
        {
            "unit": f"u{u}",
            "cycle": 0,
            "period": period,
            "step": 0,
            "group": "control" if period == 0 else "treatment",
            "mean": float(period),
        }
        for u in range(4)
        for period in range(2)
    ]
    src = _source(
        rows, metrics={"mean": "mean"}, assignment=_assignment(washout=0, observation=1, p_ct=0.9)
    )
    result = estimate_contrast(
        src.contrast_stats(src.metrics[0]),
        ContrastDecisionProcedure(
            reference=UnitCycleTApproximation(),
            metric="mean",
            role="primary",
            alpha=0.05,
            alternative="two-sided",
            null_abs=0.0,
        ),
    )
    row = result.results[0]
    assert row.estimate is not None
    assert row.estimate.value == pytest.approx(1 / 1.8)
    assert row.standard_error == 0
    assert row.estimate.lb is None and row.estimate.ub is None
    failure = next(iter(result.failures.values()))
    assert failure.code == "evidence.p_value.unavailable"
    assert failure.context["reason"] == "zero_standard_error"
    assert row.model_dump(mode="json")["estimate"]["lb"] is None
    varied = [
        dict(
            item,
            mean=cast(float, item["mean"]) + int(str(item["unit"])[1:]) * cast(int, item["period"]),
        )
        for item in rows
    ]
    other = _source(
        varied,
        metrics={"mean": "mean"},
        assignment=_assignment(washout=0, observation=1, p_ct=0.9),
    )
    available = estimate_contrast(
        other.contrast_stats(other.metrics[0]),
        ContrastDecisionProcedure(
            reference=UnitCycleTApproximation(),
            metric="mean",
            role="primary",
            alpha=0.05,
            alternative="two-sided",
            null_abs=0.0,
        ),
    ).results[0]
    output = ContrastResults([row, available]).to_frame(backend="polars")
    assert isinstance(output, pl.DataFrame)
    assert output["lb"][0] is None and output["ub"][0] is None
    assert math.isfinite(output["lb"][1]) and math.isfinite(output["ub"][1])


def _rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    # Two independent units, two cycles, two periods, one washout + two observations.
    orders = {
        "u1": {0: ("control", "treatment"), 1: ("treatment", "control")},
        "u2": {0: ("treatment", "control"), 1: ("control", "treatment")},
    }
    outcomes = {
        "u1": {0: (1.0, 10.0), 1: (20.0, 2.0)},
        "u2": {0: (4.0, 40.0), 1: (50.0, 5.0)},
    }
    for unit, cycles in orders.items():
        for cycle, arms in cycles.items():
            for period, group in enumerate(arms):
                for step in range(3):
                    row: dict[str, object] = {
                        "unit": unit,
                        "cycle": cycle,
                        "period": period,
                        "step": step,
                        "group": group,
                    }
                    value = outcomes[unit][cycle][period]
                    row["mean"] = value if step else 999.0
                    row["converted"] = bool(value > 5.0) if step else False
                    rows.append(row)
    return rows


def _source(rows=None, *, metrics=None, assignment=None, contrast_references=None):
    data = (
        rows if isinstance(rows, pl.LazyFrame) else pl.DataFrame(_rows() if rows is None else rows)
    )
    chosen_assignment = assignment or _assignment()
    return from_switchback_panel(
        data,
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics=metrics or {"mean": "mean", "converted": "conversion"},
        identification=_identification(),
        assignment=chosen_assignment,
        contrast_references=contrast_references,
    )


def _shared_assignment(
    *, washout: int = 1, observation: int = 1, p_ct: float = 0.5, carryover_order: int = 0
):
    return SwitchbackAssignment(
        sequence=SharedScheduleOrder(probability_ct=p_ct),
        window=SwitchbackWindow(
            washout_steps=washout,
            observation_steps=observation,
            carryover_order=carryover_order,
        ),
    )


def _shared_rows(roster, block_order, outcome_fn, *, washout: int = 1, observation: int = 1):
    """One shared, complete two-period block per declared cycle, realized
    identically for every unit in *roster*. ``block_order`` maps cycle ->
    ``("control", "treatment")`` or ``("treatment", "control")``.
    ``outcome_fn(unit, cycle, period, group)`` supplies the retained-window
    value; washout steps always carry a sentinel excluded by aggregation.
    """
    rows: list[dict[str, object]] = []
    total_steps = washout + observation
    for unit in roster:
        for cycle, order in block_order.items():
            for period, group in enumerate(order):
                for step in range(total_steps):
                    value = 999.0 if step < washout else outcome_fn(unit, cycle, period, group)
                    rows.append(
                        {
                            "unit": unit,
                            "cycle": cycle,
                            "period": period,
                            "step": step,
                            "group": group,
                            "mean": value,
                        }
                    )
    return rows


def _shared_source(rows, *, assignment=None, metrics=None):
    chosen_assignment = assignment or _shared_assignment()
    return from_switchback_panel(
        pl.DataFrame(rows),
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics=metrics or {"mean": "mean"},
        identification=_identification(),
        assignment=chosen_assignment,
    )


@pytest.mark.parametrize("carryover_order", [0, 1, 2])
@pytest.mark.parametrize("shared", [False, True])
def test_source_stats_preserve_declared_and_retained_window_lengths(shared, carryover_order):
    rows = _shared_rows(
        ["u1", "u2"],
        {0: ("control", "treatment"), 1: ("treatment", "control")},
        lambda unit, cycle, period, group: 1.0 + (group == "treatment"),
        observation=3,
    )
    assignment = (_shared_assignment if shared else _assignment)(
        observation=3, carryover_order=carryover_order, p_ct=0.5
    )
    source = _shared_source(rows, assignment=assignment)
    stats = source.contrast_stats(source.metrics[0])
    assert stats.observation_steps == 3
    assert stats.retained_steps == 3 - carryover_order
    assert stats.identifying_assumption == "no_residual_carryover_after_discarded_steps"
    assert stats.reference_delta + stats.mean_residual == pytest.approx(3 - carryover_order)
    assert ContrastStats.model_validate_json(stats.model_dump_json()) == stats


def _shared_result(rows, *, assignment=None) -> ContrastResult:
    chosen_assignment = assignment or _shared_assignment()
    experiment, resolver = from_switchback_frame(
        pl.DataFrame(rows),
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics={"mean": "mean"},
        identification=_identification(),
        assignment=chosen_assignment,
        contrast_references=(
            {"mean": UnitCycleTApproximation()}
            if isinstance(chosen_assignment.sequence, IndependentBernoulliOrder)
            else None
        ),
    )
    results = view_readout(experiment, resolver)
    assert isinstance(results, ContrastResults)
    return results[0]


def test_switchback_source_reports_schedule_and_integrity_diagnostics():
    source = _source()

    diagnostics = source.diagnostics
    assert diagnostics.probability_ct == pytest.approx(0.75)
    assert diagnostics.schedule_complete is True
    assert diagnostics.ct_cycles == 2
    assert diagnostics.tc_cycles == 2
    assert diagnostics.washout_steps == 1
    assert diagnostics.observation_steps == 2
    assert diagnostics.washout_rows == 8
    assert diagnostics.observation_rows == 16
    assert diagnostics.carryover_order == 0
    assert diagnostics.integrity_failures == ()


def test_switchback_mean_and_conversion_aggregate_after_washout():
    source = _source()
    mean = source.contrast_stats(next(m for m in source.context.metrics if m.name == "mean"))
    conversion = source.contrast_stats(
        next(m for m in source.context.metrics if m.name == "converted")
    )

    assert isinstance(mean, ContrastStats)
    # Mean period totals use only the two post-washout observations.
    assert mean.reference_delta + mean.mean_residual == pytest.approx(-30.0)
    # Conversion uses any over the two observation steps.
    assert conversion.reference_delta + conversion.mean_residual == pytest.approx(0.0)


def test_switchback_inverse_probability_recovers_order_contrast():
    source = _source(assignment=_assignment(p_ct=0.75))
    metric = next(m for m in source.context.metrics if m.name == "mean")
    stats = source.contrast_stats(metric)

    # Each sequence contribution is inverse-probability weighted and halved
    # because every cycle contributes one treatment and one control period.
    assert stats.reference_delta + stats.mean_residual == pytest.approx(-30.0)
    assert stats.n_units == 2
    assert stats.n_cycles == 4
    assert (stats.ct_cycles, stats.tc_cycles) == (2, 2)


def _geo_rows() -> list[dict[str, object]]:
    """A switchback randomized at geo grain, three geos over two cycles.

    Period totals are constant so the expected contrast is exact arithmetic:
    each post-washout period sums to 12 under treatment and 6 under control.
    """
    orders = {
        "geo-a": {0: ("control", "treatment"), 1: ("treatment", "control")},
        "geo-b": {0: ("control", "treatment"), 1: ("control", "treatment")},
        "geo-c": {0: ("treatment", "control"), 1: ("control", "treatment")},
    }
    rows: list[dict[str, object]] = []
    for geo, cycles in orders.items():
        for cycle, arms in cycles.items():
            for period, group in enumerate(arms):
                per_step = 6.0 if group == "treatment" else 3.0
                for step in range(3):
                    rows.append(
                        {
                            "geo": geo,
                            "cycle": cycle,
                            "period": period,
                            "step": step,
                            "group": group,
                            # Step 0 is washout and must be excluded; a wild value
                            # here would corrupt the total if it ever leaked in.
                            "revenue": 999.0 if step == 0 else per_step,
                        }
                    )
    return rows


def test_switchback_randomizes_at_the_declared_unit_grain_not_only_users():
    """`unit` is the randomization grain, so a geo column is a valid unit.

    Locks the geo/market case: the unit-level reference distribution must follow
    the geo count, so degrees of freedom come from the number of geos and not the
    number of users underneath, and the asymmetric inverse-probability weights
    must be applied per geo-cycle. More users per geo can still sharpen each
    geo-level aggregate; what they cannot do is add degrees of freedom.
    """
    source = from_switchback_panel(
        pl.DataFrame(_geo_rows()),
        unit="geo",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics={"revenue": "mean"},
        identification=_identification(),
        assignment=_assignment(p_ct=0.75),
    )

    metric = next(m for m in source.context.metrics if m.name == "revenue")
    stats = source.contrast_stats(metric)
    assert isinstance(stats, ContrastStats)

    # Degrees of freedom come from the geo count, not the row count.
    assert stats.n_units == 3
    assert stats.n_cycles == 6

    # Per geo-cycle the weighted contribution is (12 - 6) / (2 * 0.75) = 4.0 for a
    # control-then-treatment order and (12 - 6) / (2 * 0.25) = 12.0 for the
    # reverse. Averaged within geo: geo-a 8.0, geo-b 4.0, geo-c 8.0.
    assert stats.reference_delta + stats.mean_residual == pytest.approx(20.0 / 3.0)

    diagnostics = source.diagnostics
    assert diagnostics.n_units == 3
    assert diagnostics.ct_cycles == 4
    assert diagnostics.tc_cycles == 2
    assert diagnostics.schedule_complete is True
    assert diagnostics.integrity_failures == ()


@pytest.mark.parametrize(
    "field,values,reason",
    [
        ("cycle", [0, 4], "non_contiguous_cycle_domain"),
        ("period", [0, 2], "unexpected_domain"),
        ("step", [0, 1, 4], "unexpected_domain"),
    ],
)
def test_switchback_rejects_invalid_integer_domains(field, values, reason):
    rows = _rows()
    for index, value in enumerate(values):
        rows[index][field] = value
    with pytest.raises(InvalidRequestError) as raised:
        _source(rows)
    assert raised.value.code == "source.frame.switchback.domain"
    assert raised.value.context["reason"] == reason
    assert raised.value.context["field"] == field


def test_switchback_rejects_duplicate_schedule_cells():
    rows = _rows()
    rows.append(dict(rows[0]))
    with pytest.raises(InvalidRequestError) as raised:
        _source(rows)
    assert raised.value.code == "source.frame.switchback.schedule"
    assert raised.value.context["reason"] == "duplicate_schedule_cells"


def test_switchback_incomplete_schedule_counts_missing_cells():
    missing = {("u1", 0, 0, 0), ("u2", 0, 0, 1)}
    rows = [
        row
        for row in _rows()
        if (row["unit"], row["cycle"], row["period"], row["step"]) not in missing
    ]

    with pytest.raises(InvalidRequestError) as raised:
        _source(rows)

    assert raised.value.code == "source.frame.switchback.schedule"
    assert raised.value.context["reason"] == "incomplete_schedule"
    assert raised.value.context["missing_cells"] == len(missing)


def test_switchback_rejects_conflicting_arms_and_third_arm():
    rows = _rows()
    rows[0]["group"] = "treatment"
    with pytest.raises(InvalidRequestError) as raised:
        _source(rows)
    assert raised.value.code == "source.frame.switchback.schedule"
    assert raised.value.context["reason"] == "conflicting_arms"

    rows = _rows()
    for row in rows[:3]:
        row["group"] = "other"
    with pytest.raises(InvalidRequestError) as raised:
        _source(rows)
    assert raised.value.code == "source.frame.switchback.schedule"
    assert raised.value.context["reason"] == "third_arm"


def test_switchback_rejects_missing_and_nonfinite_values():
    rows = _rows()
    rows[0]["mean"] = None
    with pytest.raises(InvalidRequestError) as raised:
        _source(rows)
    assert raised.value.code == "source.frame.switchback.missingness"

    rows = _rows()
    rows[0]["mean"] = float("inf")
    with pytest.raises(InvalidRequestError) as raised:
        _source(rows)
    assert raised.value.code == "source.frame.switchback.numeric"


def test_switchback_rejects_parallel_assignment():
    with pytest.raises(InvalidRequestError) as raised:
        from_switchback_panel(
            pl.DataFrame(_rows()),
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics={"mean": "mean"},
            identification=_identification(),
            assignment=ParallelAssignment(),  # ty: ignore[invalid-argument-type] -- intentional negative test for the switchback-only contract
        )
    assert raised.value.code == "source.frame.switchback.assignment"
    assert raised.value.context["expected"] == "SwitchbackAssignment"


def test_switchback_is_eager_only():
    pl = pytest.importorskip("polars")
    with pytest.raises((TypeError, ValueError)):
        _source(pl.LazyFrame(_rows()))


def test_switchback_rejects_unsupported_metric_types():
    with pytest.raises(CapabilityError) as raised:
        _source(metrics=[MetricSpec(name="median", type="quantile", quantile=0.5)])
    assert raised.value.code == "source.frame.switchback.metric"
    assert raised.value.context["reason"] == "unsupported_metric_type"
    assert raised.value.context["metrics"] == ("median",)


def test_switchback_inverse_probability_recovers_homogeneous_treatment_effect():
    rows = _rows()
    for row in rows:
        row["mean"] = 3.0 if row["group"] == "treatment" else 0.0
    source = _source(rows, metrics={"mean": "mean"}, assignment=_assignment(p_ct=0.5))
    stats = source.contrast_stats(source.context.metrics[0])
    # Two observation steps are summed, so the effect is 2 * 3.
    assert stats.reference_delta + stats.mean_residual == pytest.approx(6.0)


def test_switchback_accepts_realized_order_imbalance_and_reports_counts():
    rows = _rows()
    for row in rows:
        row["group"] = "control" if row["period"] == 0 else "treatment"
    source = _source(rows)
    assert source.diagnostics.ct_cycles == 4
    assert source.diagnostics.tc_cycles == 0
    assert source.diagnostics.integrity_failures == ()


def test_switchback_deduplicates_shared_metric_source_columns():
    source = _source(
        metrics=[
            MetricSpec(name="first", value_column="mean"),
            MetricSpec(name="second", value_column="mean"),
        ]
    )

    assert [metric.name for metric in source.metrics] == ["first", "second"]


@pytest.mark.parametrize(
    "metric,field",
    [
        (MetricSpec(name="mean", winsorization=Winsorization(upper_value=10.0)), "winsorization"),
        (MetricSpec(name="mean", missing="zero"), "missing"),
        (MetricSpec(name="mean", missing="skip"), "missing"),
        (MetricSpec(name="mean", decision_method=Method(name="unadjusted")), "decision_method"),
        (
            MetricSpec(
                name="mean",
                sensitivity_methods=(Method(name="sensitivity"),),
            ),
            "sensitivity_methods",
        ),
        (MetricSpec(name="mean", prior=Normal(mu=0.0, sigma=1.0)), "prior"),
    ],
)
def test_switchback_rejects_unsupported_metric_policies(metric, field):
    with pytest.raises(CapabilityError) as raised:
        _source(metrics=[metric])
    assert raised.value.code == "source.frame.switchback.metric"
    assert raised.value.context["field"] == field


def test_switchback_sensitivity_only_refusal_names_sensitivity_field():
    with pytest.raises(CapabilityError) as raised:
        _source(
            metrics=[
                MetricSpec(
                    name="mean",
                    sensitivity_methods=(Method(name="sensitivity"),),
                )
            ]
        )

    assert raised.value.code == "source.frame.switchback.metric"
    assert raised.value.context["field"] == "sensitivity_methods"


@pytest.mark.parametrize(
    "case,error_type,code,expected_context",
    [
        (
            "assignment",
            InvalidRequestError,
            "source.frame.switchback.assignment",
            {"reason": "unsupported_assignment", "expected": "SwitchbackAssignment"},
        ),
        (
            "identification",
            InvalidRequestError,
            "source.frame.switchback.identification",
            {"reason": "unsupported_identification", "expected": "Randomized"},
        ),
        (
            "metric",
            CapabilityError,
            "source.frame.switchback.metric",
            {"reason": "ignored_metric_option", "field": "missing", "policy": "zero"},
        ),
        (
            "columns",
            InvalidRequestError,
            "source.frame.switchback.columns",
            {"reason": "missing_column"},
        ),
        (
            "domain",
            InvalidRequestError,
            "source.frame.switchback.domain",
            {"reason": "unexpected_domain", "column": "period"},
        ),
        (
            "schedule",
            InvalidRequestError,
            "source.frame.switchback.schedule",
            {"reason": "duplicate_schedule_cells"},
        ),
        (
            "missingness",
            InvalidRequestError,
            "source.frame.switchback.missingness",
            {"reason": "null_metric", "metric": "mean"},
        ),
        (
            "numeric",
            InvalidRequestError,
            "source.frame.switchback.numeric",
            {"reason": "nonfinite_numeric", "metric": "mean"},
        ),
        (
            "units",
            InvalidRequestError,
            "source.frame.switchback.units",
            {"reason": "insufficient_independent_units", "unit_count": 1},
        ),
    ],
)
def test_switchback_refusals_are_coded_public_contracts(case, error_type, code, expected_context):
    rows = _rows()
    kwargs = {}
    if case == "assignment":
        kwargs["assignment"] = ParallelAssignment()
    elif case == "identification":
        kwargs["identification"] = object()
    elif case == "metric":
        kwargs["metrics"] = [MetricSpec(name="mean", missing="zero")]
    elif case == "columns":
        for row in rows:
            del row["cycle"]
    elif case == "domain":
        rows[0]["period"] = 2
    elif case == "schedule":
        rows.append(dict(rows[0]))
    elif case == "missingness":
        rows[0]["mean"] = None
    elif case == "numeric":
        rows[0]["mean"] = float("inf")
    elif case == "units":
        rows = [row for row in rows if row["unit"] == "u1"]

    constructor_kwargs = {
        "unit": "unit",
        "cycle": "cycle",
        "period": "period",
        "step": "step",
        "group": "group",
        "metrics": {"mean": "mean"},
        "identification": _identification(),
        "assignment": _assignment(),
        **kwargs,
    }
    with pytest.raises(error_type) as raised:
        from_switchback_panel(pl.DataFrame(rows), **constructor_kwargs)  # ty: ignore[invalid-argument-type]

    assert type(raised.value) is error_type
    assert raised.value.code == code
    for key, value in expected_context.items():
        assert raised.value.context[key] == value


def test_switchback_rejects_unequal_windows_and_insufficient_units():
    rows = _rows()[:-1]
    with pytest.raises(InvalidRequestError) as raised:
        _source(rows)
    assert raised.value.code == "source.frame.switchback.schedule"
    assert raised.value.context["reason"] == "incomplete_schedule"

    rows = [row for row in _rows() if row["unit"] == "u1"]
    with pytest.raises(InvalidRequestError) as raised:
        _source(rows)
    assert raised.value.code == "source.frame.switchback.units"
    assert raised.value.context["reason"] == "insufficient_independent_units"


@pytest.mark.parametrize(
    ("field", "value", "code", "reason"),
    [
        ("unit", "", "source.frame.switchback.domain", "empty_label"),
        ("unit", 1, "source.frame.switchback.domain", "non_string_label"),
        ("group", "", "source.frame.switchback.columns", "empty_label"),
        ("group", 1, "source.frame.switchback.columns", "non_string_label"),
    ],
)
def test_switchback_rejects_empty_and_non_string_labels(field, value, code, reason):
    rows = _rows()
    for row in rows:
        row[field] = value

    with pytest.raises(InvalidRequestError) as raised:
        _source(rows)

    assert raised.value.code == code
    assert raised.value.context["column"] == field
    assert raised.value.context["reason"] == reason
    assert raised.value.context["field"] == field


def _panel_refusal(rows, *, metrics, identification, plan=None):
    with pytest.raises(CodedError) as raised:
        from_switchback_panel(
            pl.DataFrame(rows),
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics=metrics,
            identification=identification,
            assignment=_assignment(),
            plan=plan,
        )
    return raised.value


def test_unequal_allocation_refuses_before_metric_options_on_independent_law():
    error = _panel_refusal(
        _rows(),
        metrics=[MetricSpec(name="mean", winsorization=Winsorization(upper_value=10.0))],
        identification=Randomized(
            control_group="control", allocation={"control": 0.2, "treatment": 0.8}
        ),
    )
    assert error.code == "source.frame.switchback.identification"
    assert error.context["reason"] == "unequal_allocation"


def test_always_valid_plan_refuses_before_missing_group_column_on_independent_law():
    rows = [{key: value for key, value in row.items() if key != "group"} for row in _rows()]
    error = _panel_refusal(
        rows,
        metrics={"mean": "mean"},
        identification=_identification(),
        plan=AnalysisPlan(primary=("mean",), inference=InferenceSpec(kind="always_valid")),
    )
    assert error.code == "source.frame.switchback.plan"
    assert error.context["reason"] == "unsupported_inference"


def test_switchback_rejects_mean_observation_sum_overflow_with_numeric_context():
    rows = _rows()
    for row in rows:
        if row["step"] in (1, 2):
            row["mean"] = 1e308

    with pytest.raises(InvalidRequestError) as raised:
        _source(rows, metrics={"mean": "mean"})

    assert raised.value.code == "source.frame.switchback.numeric"
    assert raised.value.context["metric"] == "mean"
    assert raised.value.context["unit"] == "u1"
    assert raised.value.context["cycle"] == 0
    assert raised.value.context["reason"] == "aggregated_outcome_overflow"


def test_switchback_preserves_representable_mean_when_cycle_sum_overflows():
    from increment.estimation.contrast import estimate_contrast
    from increment.estimation.decision_types import ContrastDecisionProcedure

    rows = [row for row in _rows() if row["step"] != 2]
    for row in rows:
        if row["step"] == 1:
            row["mean"] = 1e308 if row["group"] == "treatment" else 0.0

    source = _source(
        rows,
        metrics={"mean": "mean"},
        assignment=_assignment(washout=1, observation=1, p_ct=0.5),
    )
    procedure = ContrastDecisionProcedure(
        reference=UnitCycleTApproximation(),
        metric="mean",
        role="primary",
        alpha=0.05,
        alternative="two-sided",
        null_abs=0.0,
    )
    result = estimate_contrast(source.contrast_stats(source.metrics[0]), procedure).results[0]
    assert result.estimate is not None
    assert result.estimate.value == 1e308


@pytest.mark.parametrize("field", ["cycle", "step"])
def test_switchback_sparse_huge_integer_domains_refuse_without_domain_materialization(field):
    rows = _rows()
    rows[0][field] = 10**12

    with pytest.raises(InvalidRequestError) as raised:
        _source(rows)

    assert raised.value.code == "source.frame.switchback.domain"
    assert raised.value.context["column"] == field
    assert raised.value.context["reason"] in {
        "non_contiguous_cycle_domain",
        "unexpected_domain",
    }


def test_switchback_huge_window_declaration_uses_coded_domain_refusal():
    huge = 10**30

    with pytest.raises(InvalidRequestError) as raised:
        _source(
            _rows()[:-1],
            assignment=_assignment(washout=huge, observation=huge),
        )

    assert raised.value.code == "source.frame.switchback.domain"
    assert raised.value.context["column"] == "step"
    assert raised.value.context["reason"] == "unexpected_domain"
    assert raised.value.context["expected"] == repr(range(2 * huge))


def test_switchback_small_step_domain_refusal_preserves_structured_expected_context():
    rows = [row for row in _rows() if row["step"] != 2]

    with pytest.raises(InvalidRequestError) as raised:
        _source(rows)

    assert raised.value.code == "source.frame.switchback.domain"
    assert raised.value.context["column"] == "step"
    assert raised.value.context["expected"] == (0, 1, 2)


def test_switchback_rejects_finite_centered_reduction_overflow_with_numeric_context():
    rows = [row for row in _rows() if row["step"] != 2]
    for row in rows:
        if row["step"] != 1:
            continue
        if row["unit"] == "u1":
            is_high = row["cycle"] == 0 and row["period"] == 1
            row["mean"] = 1e308 if is_high else 0.0
        else:
            row["mean"] = 0.0

    with pytest.raises(InvalidRequestError) as raised:
        _source(
            rows,
            metrics={"mean": "mean"},
            assignment=_assignment(washout=1, observation=1, p_ct=0.5),
        )

    assert raised.value.code == "source.frame.switchback.numeric"
    assert raised.value.context["metric"] == "mean"
    assert "unit" not in raised.value.context
    assert raised.value.context["reason"] == "centered_contrast_reduction_overflow"


# from_switchback_panel: a realized CT/TC split wildly incompatible with the
# declared probability_ct is evidence the declared mechanism is wrong.


def _all_ct_rows(n_units=20, n_cycles=4):
    rows = []
    for unit in range(n_units):
        for cycle in range(n_cycles):
            for period, group in enumerate(("control", "treatment")):
                for step in range(3):
                    rows.append(
                        {
                            "unit": f"u{unit}",
                            "cycle": cycle,
                            "period": period,
                            "step": step,
                            "group": group,
                            "y": 1.0 + (2.0 if group == "treatment" else 0.0),
                        }
                    )
    return rows


def test_realized_order_split_incompatible_with_declared_probability_refuses_before_construction():
    """probability_ct scales every inverse-probability contribution, so a
    declared 0.5 against 80 CT / 0 TC realized cycles is construction-time
    evidence the declared mechanism is wrong: it must refuse before any
    result is built, not surface a soft diagnostic after the fact. This is
    a smaller degenerate all-CT fixture; test_switchback_smoke.py reproduces
    the plan's 320-CT split through Analysis."""
    with pytest.raises(InvalidRequestError) as raised:
        from_switchback_panel(
            pl.DataFrame(_all_ct_rows()),
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics={"y": "mean"},
            identification=Randomized(
                control_group="control", allocation={"control": 0.5, "treatment": 0.5}
            ),
            assignment=SwitchbackAssignment(
                sequence=IndependentBernoulliOrder(probability_ct=0.5),
                window=SwitchbackWindow(washout_steps=1, observation_steps=2),
            ),
        )
    assert raised.value.code == "source.frame.switchback.schedule"
    assert raised.value.context["reason"] == "implausible_realized_split"
    assert raised.value.context["ct_cycles"] == 80
    assert raised.value.context["tc_cycles"] == 0
    assert raised.value.context["probability_ct"] == 0.5


def test_correctly_declared_shared_schedule_refuses_the_same_degenerate_witness():
    """An extended all-CT degenerate split refuses under a declared shared
    schedule too: never fabricate positive width for it, and never infer
    the true law from data that merely looks compatible. The shared law's
    integrity check uses block-level draw counts, not unit-cycle-inflated
    ones, so this witness needs enough blocks (not units) to be extreme."""
    with pytest.raises(InvalidRequestError) as raised:
        from_switchback_panel(
            pl.DataFrame(_all_ct_rows(n_units=5, n_cycles=24)),
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics={"y": "mean"},
            identification=Randomized(
                control_group="control", allocation={"control": 0.5, "treatment": 0.5}
            ),
            assignment=SwitchbackAssignment(
                sequence=SharedScheduleOrder(probability_ct=0.5),
                window=SwitchbackWindow(washout_steps=1, observation_steps=2),
            ),
        )
    assert raised.value.code == "source.frame.switchback.schedule"
    assert raised.value.context["reason"] == "implausible_realized_split"
    # Every unit in _all_ct_rows() shares the same CT order per cycle, so
    # the block-level (not unit-cycle-inflated) counts are 24 CT blocks / 0
    # TC -- distinguishing block draws from unit-cycle draws is exactly
    # what the shared law's diagnostics must do.
    assert raised.value.context["ct_cycles"] == 24
    assert raised.value.context["tc_cycles"] == 0


def test_correctly_declared_shared_schedule_estimates_matched_per_unit_effect_with_block_counts():
    """Shared inference uses block counts and the mean-unit effect."""
    roster = ["u0", "u1", "u2"]
    unit_effect = {"u0": 4.0, "u1": 6.0, "u2": 8.0}  # mean 6.0
    block_order = {
        0: ("control", "treatment"),
        1: ("control", "treatment"),
        2: ("treatment", "control"),
        3: ("treatment", "control"),
    }
    eps = {0: -1.0, 1: 1.0, 2: -2.0, 3: 2.0}  # sums to zero; leaves theta exactly 6.0

    def outcome_fn(unit, cycle, period, group):
        is_treatment = group == "treatment"
        return 10.0 + (unit_effect[unit] + eps[cycle]) * is_treatment

    rows = _shared_rows(roster, block_order, outcome_fn)
    source = _shared_source(rows, assignment=_shared_assignment(p_ct=0.5))

    diagnostics = source.diagnostics
    assert diagnostics.n_units == 3
    assert diagnostics.n_blocks == 4
    assert (diagnostics.ct_cycles, diagnostics.tc_cycles) == (2, 2)
    assert diagnostics.integrity_failures == ()

    metric = next(m for m in source.context.metrics if m.name == "mean")
    stats = source.contrast_stats(metric)
    assert isinstance(stats, ContrastStats)
    assert stats.randomization_law == "shared_schedule"
    assert stats.independence_grain == "shared_block"
    assert stats.exact_delta_total is None
    assert stats.n_units == 3
    assert stats.n_blocks == 4
    assert stats.n_cycles == 12
    assert (stats.ct_cycles, stats.tc_cycles) == (2, 2)
    # X_b per block: [5.0, 7.0, 4.0, 8.0] (mean-unit effect 6.0 plus eps/1);
    # theta = mean_b(X_b) recovers the matched per-unit effect exactly.
    theta = stats.reference_delta + stats.mean_residual
    assert theta == pytest.approx(6.0)
    assert stats.m2_delta == pytest.approx(10.0)


@pytest.mark.parametrize(
    ("periods", "p_ct", "expected"),
    [
        ([(1e15, 1e15 + 0.125), (1e15, 1e15), (1e15, 1e15)], 0.5, 0.125 / 3),
        ([(1e308, 1e308)] * 3, 0.5, 0.0),
        ([(1.0, 1e20), (0.0, -1e20)], 0.5, -0.5),
        ([(-1e308, 1e308), (1e308, -1e308)], 0.5, 0.0),
        ([(0.0, 1e308)] * 2, 0.75, 1e308 / 1.5),
    ],
    ids=[
        "neighboring-values",
        "large-common-offset",
        "cancellation",
        "opposite-extremes",
        "scaled-overflow",
    ],
)
def test_shared_roster_contrast_preserves_representable_effects(periods, p_ct, expected):
    roster = [f"u{i}" for i in range(len(periods))]
    values = dict(zip(roster, periods, strict=True))
    # Cycles 0-1 use CT; cycle 2 realizes TC for positivity. Reading it through
    # the swapped period index (scaled by weight_ct/weight_tc = 1/3 at p_ct=0.75
    # to stay representable) makes every cycle contribute identically, so the
    # expected value and m2_delta == 0 match an all-CT schedule.
    scale = 1.0 / 3.0 if p_ct == 0.75 else 1.0

    def outcome_fn(unit, cycle, period, group):
        if cycle in (0, 1):
            return values[unit][period]
        return values[unit][1 - period] * scale

    rows = _shared_rows(
        roster,
        {0: ("control", "treatment"), 1: ("control", "treatment"), 2: ("treatment", "control")},
        outcome_fn,
    )
    source = _shared_source(rows, assignment=_shared_assignment(p_ct=p_ct))
    stats = source.contrast_stats(source.context.metrics[0])
    assert (stats.ct_cycles, stats.tc_cycles) == (2, 1)
    assert stats.m2_delta == pytest.approx(0.0, abs=0.0)
    assert math.fsum((stats.reference_delta, stats.mean_residual)) == pytest.approx(
        expected, rel=2e-15, abs=0
    )


def test_shared_inference_uses_blocks_even_with_one_roster_member():
    rows = _shared_rows(
        ["u0"],
        {0: ("control", "treatment"), 1: ("control", "treatment"), 2: ("treatment", "control")},
        lambda unit, cycle, period, group: 10.0 + (4.0 + 2.0 * cycle) * (group == "treatment"),
    )
    result = _shared_result(rows)
    assert (result.n_units, result.n_blocks, result.dof) == (1, 3, 2)
    assert result.estimate is not None
    assert result.estimate.value == pytest.approx(6.0)
    assert result.standard_error == pytest.approx(math.sqrt(4.0 / 3))


def test_shared_schedule_refuses_a_plausible_but_degenerate_split_with_a_route_forward():
    """6/6 blocks all-CT at probability_ct=0.8 has binomial p=0.26 --
    nowhere near the 1e-6 mechanism threshold -- so only the positivity
    check catches it. Distinct from the existing all-CT witnesses in this
    file (which are extreme enough to already trip the mechanism test)."""
    block_order = dict.fromkeys(range(6), ("control", "treatment"))
    with pytest.raises(InvalidRequestError) as raised:
        from_switchback_panel(
            pl.DataFrame(
                _shared_rows(
                    ["u0", "u1", "u2"],
                    block_order,
                    lambda unit, cycle, period, group: 1.0 + (group == "treatment"),
                )
            ),
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics={"mean": "mean"},
            identification=_identification(),
            assignment=SwitchbackAssignment(
                sequence=SharedScheduleOrder(probability_ct=0.8),
                window=SwitchbackWindow(washout_steps=1, observation_steps=1),
            ),
        )
    assert raised.value.code == "source.frame.switchback.schedule"
    assert raised.value.context["reason"] == "shared_schedule_missing_cycle_order"
    assert (raised.value.context["ct_cycles"], raised.value.context["tc_cycles"]) == (6, 0)
    assert raised.value.context["n_blocks"] == 6
    assert raised.value.context["probability_ct"] == 0.8
    assert isinstance(raised.value.context["route"], str) and raised.value.context["route"]


def test_shared_schedule_whole_roster_cloning_preserves_estimate_se_and_evidence():
    """Cloning the roster cannot manufacture independent evidence."""
    roster = ["u0", "u1", "u2"]
    unit_effect = {"u0": 4.0, "u1": 6.0, "u2": 8.0}
    block_order = {
        0: ("control", "treatment"),
        1: ("control", "treatment"),
        2: ("treatment", "control"),
        3: ("treatment", "control"),
    }
    eps = {0: -1.0, 1: 1.0, 2: -2.0, 3: 2.0}

    def outcome_fn(unit, cycle, period, group):
        is_treatment = group == "treatment"
        base_unit = unit.removesuffix("-clone")
        return 10.0 + (unit_effect[base_unit] + eps[cycle]) * is_treatment

    original_rows = _shared_rows(roster, block_order, outcome_fn)
    cloned_roster = roster + [f"{unit}-clone" for unit in roster]
    cloned_rows = _shared_rows(cloned_roster, block_order, outcome_fn)

    original = _shared_result(original_rows)
    cloned = _shared_result(cloned_rows)
    assert cloned.n_units == 2 * original.n_units
    assert cloned.n_blocks == original.n_blocks == 4
    assert cloned.ct_cycles == original.ct_cycles == 2
    assert cloned.tc_cycles == original.tc_cycles == 2
    assert cloned.dof == original.dof == 3
    assert cloned.estimate is not None and original.estimate is not None
    assert cloned.estimate.value == pytest.approx(original.estimate.value)
    assert cloned.standard_error == pytest.approx(original.standard_error)
    assert original.standard_error == pytest.approx(math.sqrt(10.0 / 12))
    assert cloned.estimate.lb == pytest.approx(original.estimate.lb)
    assert cloned.estimate.ub == pytest.approx(original.estimate.ub)
    assert cloned.standard_error is not None and original.standard_error is not None
    assert cloned.estimate.value / cloned.standard_error == pytest.approx(
        original.estimate.value / original.standard_error
    )


def test_shared_schedule_requires_identical_realized_order_across_roster():
    """Every member must share its block's realized order."""
    roster = ["u0", "u1"]
    block_order = {0: ("control", "treatment"), 1: ("control", "treatment")}

    def outcome_fn(unit, cycle, period, group):
        return 1.0 if group == "treatment" else 0.0

    rows = _shared_rows(roster, block_order, outcome_fn)
    for row in rows:
        if row["unit"] == "u1" and row["cycle"] == 1:
            row["group"] = "control" if row["group"] == "treatment" else "treatment"

    with pytest.raises(InvalidRequestError) as raised:
        _shared_source(rows)
    assert raised.value.code == "source.frame.switchback.schedule"
    assert raised.value.context["reason"] == "shared_block_order_mismatch"
    assert raised.value.context["cycle"] == 1


def test_switchback_missing_discarded_carryover_step_still_refuses_incomplete_schedule():
    """A row missing only from the discarded carryover region still fails
    completeness: retained-window discarding never excuses an absent
    underlying observation."""
    missing = ("u1", 0, 1, 1)
    rows = [
        row for row in _rows() if (row["unit"], row["cycle"], row["period"], row["step"]) != missing
    ]
    with pytest.raises(InvalidRequestError) as raised:
        _source(rows, assignment=_assignment(carryover_order=1))
    assert raised.value.code == "source.frame.switchback.schedule"
    assert raised.value.context["reason"] == "incomplete_schedule"


@pytest.mark.parametrize("shared", [False, True])
def test_switchback_unit_missing_a_whole_cycle_refuses_as_incomplete(shared):
    """Retained blocks reshape uniformly only because every unit must hold
    every cycle; a roster ragged by a whole cycle refuses at the schedule."""
    if shared:
        rows = _shared_rows(
            ["u0", "u1"],
            {0: ("control", "treatment"), 1: ("treatment", "control")},
            lambda unit, cycle, period, group: 1.0,
        )
        build = _shared_source
    else:
        rows, build = _rows(), _source
    ragged = [row for row in rows if not (row["unit"] == "u1" and row["cycle"] == 1)]
    with pytest.raises(InvalidRequestError) as raised:
        build(ragged)
    assert raised.value.code == "source.frame.switchback.schedule"
    assert raised.value.context["reason"] == "incomplete_schedule"


def test_switchback_carryover_order_retains_declared_window_only():
    """carryover_order=1 discards one additional post-washout step. Every
    retained value in ``_rows()`` repeats identically across steps 1 and 2,
    so retaining only step 2 exactly halves the aggregated contrast."""
    baseline = _source()
    baseline_mean = baseline.contrast_stats(
        next(m for m in baseline.context.metrics if m.name == "mean")
    )
    source = _source(assignment=_assignment(carryover_order=1))
    mean = source.contrast_stats(next(m for m in source.context.metrics if m.name == "mean"))
    assert mean.reference_delta + mean.mean_residual == pytest.approx(
        (baseline_mean.reference_delta + baseline_mean.mean_residual) / 2.0
    )
    assert source.diagnostics.carryover_order == 1
    assert source.diagnostics.observation_steps == 2
    assert source.diagnostics.retained_steps == 1


def test_switchback_carryover_order_excludes_exactly_the_declared_discarded_step():
    """A dedicated fixture with distinct per-step values pins the retention
    boundary precisely: carryover_order=1 must drop step 1, not any step."""
    rows: list[dict[str, object]] = []
    orders = {"u1": ("control", "treatment"), "u2": ("treatment", "control")}
    step_values = {1: 1.0, 2: 10.0}
    for unit, order in orders.items():
        for period, group in enumerate(order):
            for step in range(3):
                value = (
                    999.0
                    if step == 0
                    else step_values[step] * (2.0 if group == "treatment" else 1.0)
                )
                rows.append(
                    {
                        "unit": unit,
                        "cycle": 0,
                        "period": period,
                        "step": step,
                        "group": group,
                        "mean": value,
                    }
                )
    order0 = _source(
        rows, metrics={"mean": "mean"}, assignment=_assignment(p_ct=0.5, carryover_order=0)
    )
    order1 = _source(
        rows, metrics={"mean": "mean"}, assignment=_assignment(p_ct=0.5, carryover_order=1)
    )
    mean0 = order0.contrast_stats(next(m for m in order0.context.metrics if m.name == "mean"))
    mean1 = order1.contrast_stats(next(m for m in order1.context.metrics if m.name == "mean"))
    theta0 = mean0.reference_delta + mean0.mean_residual
    theta1 = mean1.reference_delta + mean1.mean_residual
    # Retaining both steps: (2+20)-(1+10)=11 per unit-cycle, averaged over
    # both units with p=0.5 halving each -> theta0=11.0. Retaining only
    # step 2 (>=washout(1)+carryover(1)=2): (20-10)=10 -> theta1=10.0.
    assert theta0 == pytest.approx(11.0)
    assert theta1 == pytest.approx(10.0)


@pytest.mark.parametrize("sequence_type", [IndependentBernoulliOrder, SharedScheduleOrder])
@pytest.mark.parametrize("true_order", [0, 1, 2])
@pytest.mark.parametrize("declared_order", [0, 1, 2])
def test_finite_history_matrix_recovers_only_bounded_targets(
    sequence_type, true_order, declared_order
):
    rows = []
    tau, amplitude, observation = 2.0, 4.0, 3
    for unit in ("u0", "u1"):
        previous_treatment = False
        for cycle, order in enumerate((("treatment", "control"), ("control", "treatment"))):
            for period, group in enumerate(order):
                for step in range(observation):
                    rows.append(
                        {
                            "unit": unit,
                            "cycle": cycle,
                            "period": period,
                            "step": step,
                            "group": group,
                            "mean": 100.0
                            + tau * (group == "treatment")
                            + amplitude * previous_treatment * (step < true_order),
                        }
                    )
                previous_treatment = group == "treatment"
    source = _shared_source(
        rows,
        assignment=SwitchbackAssignment(
            sequence=sequence_type(probability_ct=0.5),
            window=SwitchbackWindow(
                washout_steps=0, observation_steps=observation, carryover_order=declared_order
            ),
        ),
    )
    stats = source.contrast_stats(source.context.metrics[0])
    target = tau * (observation - declared_order)
    bias = -(amplitude / 2) * max(0, true_order - declared_order)
    estimate = math.fsum((stats.reference_delta, stats.mean_residual))
    assert estimate == pytest.approx(target + bias)
    if declared_order >= true_order:
        assert estimate == pytest.approx(target)
    else:
        assert estimate < target


@pytest.mark.parametrize("p_ct", [0.5, 0.75, 0.9])
def test_shared_schedule_exact_ht_expectation_and_variance(p_ct):
    """Enumerate CT/TC: E[X]=(D_CT+D_TC)/2; Var[X]=p(1-p)(X_CT-X_TC)^2.

    Each enumerated source needs a second, opposite-order block to satisfy
    positivity; that block's values are chosen so its own inverse-probability
    contribution exactly reproduces the single-order value being enumerated
    (X_1 == X_0), leaving observed_ct/observed_tc numerically identical to
    the pre-fix single-block computation.
    """
    d_ct = 12.0
    d_tc = 4.0
    x_ct = d_ct / (2.0 * p_ct)
    x_tc = d_tc / (2.0 * (1.0 - p_ct))
    # Compensating-block values so the added opposite-order block's own
    # contribution equals x_ct (resp. x_tc) exactly.
    ct_compensator = d_ct * (1.0 - p_ct) / p_ct
    tc_compensator = d_tc * p_ct / (1.0 - p_ct)

    def outcome_fn_ct(unit, cycle, period, group):
        # period0=control -> 0.0, period1=treatment -> d_ct (M2-M1=d_ct).
        if cycle == 0:
            return d_ct if group == "treatment" else 0.0
        return ct_compensator if group == "treatment" else 0.0

    def outcome_fn_tc(unit, cycle, period, group):
        # period0=treatment -> d_tc, period1=control -> 0.0 (M1-M2=d_tc).
        if cycle == 0:
            return d_tc if group == "treatment" else 0.0
        return tc_compensator if group == "treatment" else 0.0

    roster = ["u0", "u1"]
    ct_rows = _shared_rows(
        roster, {0: ("control", "treatment"), 1: ("treatment", "control")}, outcome_fn_ct
    )
    tc_rows = _shared_rows(
        roster, {0: ("treatment", "control"), 1: ("control", "treatment")}, outcome_fn_tc
    )

    ct_source = _shared_source(ct_rows, assignment=_shared_assignment(p_ct=p_ct))
    tc_source = _shared_source(tc_rows, assignment=_shared_assignment(p_ct=p_ct))
    ct_stats = ct_source.contrast_stats(
        next(m for m in ct_source.context.metrics if m.name == "mean")
    )
    tc_stats = tc_source.contrast_stats(
        next(m for m in tc_source.context.metrics if m.name == "mean")
    )

    observed_ct = math.fsum((ct_stats.reference_delta, ct_stats.mean_residual))
    observed_tc = math.fsum((tc_stats.reference_delta, tc_stats.mean_residual))
    assert (observed_ct, observed_tc) == pytest.approx((x_ct, x_tc))
    expectation = p_ct * observed_ct + (1.0 - p_ct) * observed_tc
    variance = (
        p_ct * (observed_ct - expectation) ** 2 + (1.0 - p_ct) * (observed_tc - expectation) ** 2
    )
    assert expectation == pytest.approx((d_ct + d_tc) / 2)
    assert variance == pytest.approx(p_ct * (1.0 - p_ct) * (x_ct - x_tc) ** 2)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
def test_order_counts_reach_public_surfaces_independent_of_row_order(shared, backend):
    import narwhals as nw

    from increment.tables import estimates_to_readout

    pytest.importorskip(backend)
    rows = _shared_rows(
        ["u0", "u1", "u2"],
        {
            0: ("control", "treatment"),
            1: ("control", "treatment"),
            2: ("treatment", "control"),
            3: ("control", "treatment"),
        },
        lambda unit, cycle, period, group: 10.0 + (4.0 + cycle) * (group == "treatment"),
    )
    assignment = (_shared_assignment if shared else _assignment)(observation=1, p_ct=0.5)
    expected = (3, 1) if shared else (9, 3)
    for ordered_rows in (rows, list(reversed(rows))):
        source = _shared_source(ordered_rows, assignment=assignment)
        stats = source.contrast_stats(source.metrics[0])
        result = _shared_result(ordered_rows, assignment=assignment)
        restored_stats = ContrastStats.model_validate_json(stats.model_dump_json())
        restored_result = ContrastResult.model_validate_json(result.model_dump_json())
        for evidence in (source.diagnostics, stats, result, restored_stats, restored_result):
            assert (evidence.ct_cycles, evidence.tc_cycles) == expected
        frame = nw.from_native(ContrastResults([result]).to_frame(backend=backend), eager_only=True)
        assert frame["provider_owned"].to_list() == [False] * len(frame)
        row = estimates_to_readout([result])[0]
        assert (frame["ct_cycles"][0], frame["tc_cycles"][0]) == expected
        assert (row["ct_cycles"], row["tc_cycles"]) == expected


@pytest.mark.parametrize("shared", [False, True])
def test_assignment_diagnostic_refuses_inconsistent_order_count_sum(shared):
    rows = _shared_rows(
        ["u0", "u1"],
        {0: ("control", "treatment"), 1: ("treatment", "control")},
        lambda unit, cycle, period, group: 1.0 + (group == "treatment"),
    )
    assignment = (_shared_assignment if shared else _assignment)(observation=1, p_ct=0.5)
    diagnostic = _shared_source(rows, assignment=assignment).diagnostics
    values = diagnostic.model_dump()
    values["ct_cycles"] += 1
    with pytest.raises(InvalidRequestError) as raised:
        type(diagnostic).model_validate(values)
    assert raised.value.code == "estimation.contrast.order_counts"


@pytest.mark.parametrize("offset", [2**53, 2**54])
def test_neighboring_integer_responses_preserve_exact_totals_across_order_and_partitions(offset):
    from increment.estimation.contrast import (
        ContrastPartition,
        estimate_contrast,
        reduce_contrast_partitions,
    )
    from tests.estimation.test_unit_cycle_envelope import procedure

    rows = [
        {
            "unit": unit,
            "cycle": 0,
            "period": period,
            "step": 0,
            "group": "control" if (period == 0) == ct else "treatment",
            "mean": offset + (0 if (period == 0) == ct else 1),
        }
        for unit, ct in (("a", True), ("b", False))
        for period in range(2)
    ]
    expected_total = Fraction(8, 3)
    parts = []
    for selected in (rows, rows[::-1], rows[::2] + rows[1::2], rows[:2], rows[2:]):
        source, reference = _exact_envelope_source(selected)
        stats = source.contrast_stats(source.metrics[0])
        if stats.n_units == 2:
            assert stats.exact_delta_total == expected_total.as_integer_ratio()
            result = estimate_contrast(
                stats, procedure(reference, metric="mean", null_abs=1)
            ).results[0]
            assert result.estimate is not None
            assert result.estimate.value == float(expected_total / 2)
            assert result.residual_p_value == 1
        else:
            key = str(selected[0]["unit"])
            fields = {
                name: getattr(stats, name)
                for name in (
                    "metric",
                    "aggregation",
                    "probability_ct",
                    "randomization_law",
                    "independence_grain",
                    "washout_steps",
                    "carryover_order",
                    "observation_steps",
                    "retained_steps",
                    "control_group",
                    "treatment_group",
                )
            }
            parts.append(
                ContrastPartition(
                    **fields,
                    unit_deltas={key: stats.reference_delta + stats.mean_residual},
                    exact_unit_deltas={key: stats.exact_delta_total},
                    cycles_by_unit={key: 1},
                    unit_slopes={key: stats.mean_slope},
                    ct_counts_by_unit={key: stats.ct_cycles},
                )
            )
    for ordered in (parts, parts[::-1]):
        restored = [ContrastPartition.model_validate_json(p.model_dump_json()) for p in ordered]
        assert (
            reduce_contrast_partitions(restored).exact_delta_total
            == expected_total.as_integer_ratio()
        )


@pytest.mark.parametrize("offset", [0, 2**53])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("p_ct", [0.5, 0.75])
def test_neighboring_integer_period_levels_preserve_float_contrasts(offset, shared, p_ct):
    from scipy.stats import t

    rows = _shared_rows(
        ["a", "b"],
        {0: ("control", "treatment"), 1: ("treatment", "control")},
        lambda unit, cycle, period, group: offset + (group == "treatment"),
        washout=0,
        observation=1,
    )
    assignment = (_shared_assignment if shared else _assignment)(
        washout=0, observation=1, p_ct=p_ct
    )
    expected = 1 / (4 * p_ct) + 1 / (4 * (1 - p_ct))
    expected_se = abs(1 / (4 * p_ct) - 1 / (4 * (1 - p_ct))) if shared else 0
    for ordered in (rows, rows[::-1]):
        result = _shared_result(ordered, assignment=assignment)
        assert result.estimate is not None
        assert result.estimate.value == pytest.approx(expected)
        assert result.standard_error == pytest.approx(expected_se)
        if expected_se:
            radius = t.isf(result.alpha / 2, 1) * expected_se
            assert result.estimate.lb == pytest.approx(expected - radius)
            assert result.estimate.ub == pytest.approx(expected + radius)
        else:
            assert result.estimate.lb is None and result.estimate.ub is None


def test_switchback_missing_impute_refuses_with_the_shared_metric_code():
    raised = refused(
        IMPUTE_POOLED_MEAN,
        "from_switchback_panel-missing-impute-refused",
        lambda: _source(metrics=[{"name": "mean", "missing": "impute"}]),
    )
    assert isinstance(raised, InvalidRequestError)
    assert raised.context["metric"] == "mean"


def test_switchback_unbounded_retention_refuses_before_sequential_monitoring():
    unbounded = MetricSpec(name="d7", type="retention", threshold_days=7)
    raised = refused(
        UNBOUNDED_RETENTION_SEQUENTIAL,
        "switchback-retention-refused",
        lambda: _source(metrics=[unbounded]),
    )
    assert isinstance(raised, CapabilityError)
    assert raised.context["reason"] == "unsupported_metric_type"
    assert raised.context["metrics"] == ("d7",)


def _reduce_rows(sequence, rows):
    """Reduce hand-built period totals through the switchback reducer.

    ``rows`` maps each unit to its cycles, each cycle an ``(arms, values)`` pair
    where ``arms`` is a string of ``C``/``T`` per period.
    """
    units = tuple(rows)
    cycles = tuple(range(len(rows[units[0]])))
    periods = len(rows[units[0]][0][1])
    arms_by_cell = []
    values = []
    keys = []
    for unit in units:
        for cycle, (arms, cell_values) in enumerate(rows[unit]):
            for period, (arm, value) in enumerate(zip(arms, cell_values, strict=True)):
                keys.append((unit, cycle, period))
                arms_by_cell.append("treatment" if arm == "T" else "control")
                values.append(float(value))
    window = SwitchbackWindow(washout_steps=0, observation_steps=periods)
    summaries = RetainedPeriodSummaries(
        units=units,
        cycles=cycles,
        periods_per_cycle=periods,
        keys=tuple(keys),
        arms=tuple(arms_by_cell),
        control_group="control",
        treatment_group="treatment",
        values={"y": values},
        window=window,
    )
    assignment = SwitchbackAssignment(periods_per_cycle=periods, sequence=sequence, window=window)
    stats, _ = reduce_switchback_period_summaries(
        (MetricSpec(name="y"),),
        sequence,
        assignment,
        summaries,
        ("unit", "cycle", "period"),
        {},
    )
    return stats["y"]


def test_independent_order_control_level_uses_the_order_weights():
    # p = 0.8: w_CT = 5/8, w_TC = 5/2.
    # a: CT (C 10, T 13), TC (T 14, C 11) -> C_a = 16.875, D_a = 4.6875
    # b: CT (C 8, T 9), CT (C 12, T 12)   -> C_b = 6.25,   D_b = 0.3125
    # mean C = 11.5625, S_CC = 2*5.3125^2 = 56.4453125, S_DC = 2*2.1875*5.3125 = 23.2421875
    stats = _reduce_rows(
        IndependentBernoulliOrder(probability_ct=0.8),
        {
            "a": [("CT", (10, 13)), ("TC", (14, 11))],
            "b": [("CT", (8, 9)), ("CT", (12, 12))],
        },
    )
    assert math.fsum((stats.reference_control, stats.mean_control_residual)) == pytest.approx(
        11.5625, rel=1e-15
    )
    assert (stats.m2_control, stats.c2_delta_control) == pytest.approx(
        (56.4453125, 23.2421875), rel=1e-15
    )


def test_shared_block_control_level_is_the_weighted_roster_mean():
    # p = 0.5, w = 1. Blocks: CT a(C10,T12) b(C6,T9); TC a(T13,C10) b(T8,C7); CT a(C9,T9) b(C11,T13)
    # C = (8, 8.5, 10), D = (2.5, 2, 1): mean C = 53/6, S_CC = 13/6, S_DC = -19/12
    stats = _reduce_rows(
        SharedScheduleOrder(probability_ct=0.5),
        {
            "a": [("CT", (10, 12)), ("TC", (13, 10)), ("CT", (9, 9))],
            "b": [("CT", (6, 9)), ("TC", (8, 7)), ("CT", (11, 13))],
        },
    )
    assert math.fsum((stats.reference_control, stats.mean_control_residual)) == pytest.approx(
        53 / 6, rel=1e-15
    )
    assert (stats.m2_control, stats.c2_delta_control) == pytest.approx(
        (13 / 6, -19 / 12), rel=1e-15
    )


def test_fixed_count_control_level_is_the_mean_control_position_total():
    # K = 3, m = 1, unit-cycle, one cycle: a (T12, C10, C11), b (C8, T9, C7), c (C6, C8, T10)
    # C = (10.5, 7.5, 7), D = (1.5, 1.5, 3): mean C = 25/3, S_CC = 43/6, S_DC = -2
    stats = _reduce_rows(
        FixedCountOrder(treated_periods=1, independence_unit="unit_cycle"),
        {
            "a": [("TCC", (12, 10, 11))],
            "b": [("CTC", (8, 9, 7))],
            "c": [("CCT", (6, 8, 10))],
        },
    )
    assert math.fsum((stats.reference_control, stats.mean_control_residual)) == pytest.approx(
        25 / 3, rel=1e-15
    )
    assert (stats.m2_control, stats.c2_delta_control) == pytest.approx((43 / 6, -2.0), rel=1e-15)


def test_fixed_count_shared_control_level():
    # K = 3, m = 1, roster {a, b}. Block 0 treats position 0: C_0 = 9, D_0 = 1.5.
    # Block 1 treats position 2: C_1 = 6, D_1 = 3.5. mean C = 7.5, S_CC = 4.5, S_DC = -3
    stats = _reduce_rows(
        FixedCountOrder(treated_periods=1, independence_unit="shared_block"),
        {
            "a": [("TCC", (12, 10, 11)), ("CCT", (6, 8, 10))],
            "b": [("TCC", (9, 8, 7)), ("CCT", (4, 6, 9))],
        },
    )
    assert math.fsum((stats.reference_control, stats.mean_control_residual)) == pytest.approx(
        7.5, rel=1e-15
    )
    assert (stats.m2_control, stats.c2_delta_control) == pytest.approx((4.5, -3.0), rel=1e-15)


def test_additive_evidence_is_unchanged_by_control_levels():
    # Unit deltas (1, 2) with p = 0.5: reference 1, mean residual 0.5, m2 0.5, total 3.
    stats = _reduce_rows(
        IndependentBernoulliOrder(probability_ct=0.5),
        {"a": [("CT", (0, 1))], "b": [("CT", (0, 2))]},
    )
    assert (
        stats.reference_delta,
        stats.mean_residual,
        stats.m2_delta,
        stats.exact_delta_total,
    ) == (
        1.0,
        0.5,
        0.5,
        (3, 1),
    )


def _control_quad(stats) -> tuple[object, object, object, object]:
    return (
        stats.reference_control,
        stats.mean_control_residual,
        stats.m2_control,
        stats.c2_delta_control,
    )


def test_unrepresentable_independent_control_level_leaves_the_additive_row():
    # p = 0.2, CT cycles (C, T) = (1e308, 1e308): the control level 2.5e308 is not binary64.
    # Each unit contrasts equal values, so the additive row is exactly zero.
    stats = _reduce_rows(
        IndependentBernoulliOrder(probability_ct=0.2),
        {"a": [("CT", (1e308, 1e308))], "b": [("CT", (1e308, 1e308))]},
    )
    assert (stats.reference_delta, stats.mean_residual, stats.m2_delta) == (0.0, 0.0, 0.0)
    assert stats.exact_delta_total == (0, 1)
    assert _control_quad(stats) == (None, None, None, None)


def test_unrepresentable_fixed_count_control_totals_leave_the_additive_row():
    # K = 3, m = 1, unit-cycle: unit a controls at +1e308, unit b at -1e308. Their control
    # residual 2e308 is not binary64; each unit's treated and control totals cancel to zero.
    stats = _reduce_rows(
        FixedCountOrder(treated_periods=1, independence_unit="unit_cycle"),
        {
            "a": [("TCC", (1e308, 1e308, 1e308))],
            "b": [("TCC", (-1e308, -1e308, -1e308))],
        },
    )
    assert (stats.reference_delta, stats.mean_residual, stats.m2_delta) == (0.0, 0.0, 0.0)
    assert stats.exact_delta_total == (0, 1)
    assert _control_quad(stats) == (None, None, None, None)


def test_unrepresentable_independent_unit_levels_leave_the_additive_row():
    # p = 0.5 (weight 1): unit control levels +1e308 and -1e308. Their residual 2e308 is not
    # binary64; each unit contrasts equal values, so the additive row is exactly zero.
    stats = _reduce_rows(
        IndependentBernoulliOrder(probability_ct=0.5),
        {"a": [("CT", (1e308, 1e308))], "b": [("CT", (-1e308, -1e308))]},
    )
    assert (stats.reference_delta, stats.mean_residual, stats.m2_delta) == (0.0, 0.0, 0.0)
    assert stats.exact_delta_total == (0, 1)
    assert _control_quad(stats) == (None, None, None, None)


_FIXED_COUNT_ROWS = {
    "a": [("TCC", (12, 10, 11)), ("CCT", (6, 8, 10))],
    "b": [("TCC", (9, 8, 7)), ("CCT", (4, 6, 9))],
}


def _law_case(law):
    if law == "independent":
        return IndependentBernoulliOrder(probability_ct=0.5), {
            "a": [("CT", (10, 12)), ("TC", (13, 9))],
            "b": [("CT", (8, 11)), ("TC", (9, 10))],
        }
    if law == "shared":
        return SharedScheduleOrder(probability_ct=0.5), {
            "a": [("CT", (10, 13)), ("TC", (14, 11))],
            "b": [("CT", (8, 9)), ("TC", (12, 12))],
        }
    independence = "unit_cycle" if law == "fixed_count_unit" else "shared_block"
    return FixedCountOrder(treated_periods=1, independence_unit=independence), _FIXED_COUNT_ROWS


@pytest.mark.parametrize("law", ["independent", "shared", "fixed_count_unit", "fixed_count_shared"])
def test_each_law_tests_percent_lift_at_zero_with_the_additive_test(law):
    from increment.estimation.contrast import estimate_contrast
    from increment.estimation.decision_types import ContrastDecisionProcedure
    from increment.estimation.results import contrast_p_value

    sequence, rows = _law_case(law)
    procedure = ContrastDecisionProcedure(
        metric="y",
        reference=None if "shared" in law else UnitCycleTApproximation(),
        role="primary",
        alternative="two-sided",
        null_abs=0.0,
        alpha=0.05,
    )
    row = estimate_contrast(_reduce_rows(sequence, rows), procedure).results[0]
    assert row.relative_confidence_set is not None
    assert row.relative_confidence_set.p_value(0.0) == pytest.approx(
        contrast_p_value(row), rel=1e-12
    )
    assert row.relative_confidence_set.reference.df == row.dof


START = datetime(2026, 3, 2, 8, tzinfo=UTC)
STORES = ("a", "b")


def _log(periods_per_cycle: int = 2, cycles: int = 2) -> pl.DataFrame:
    """A deterministic assignment log: every unit follows the same arms, as a shared block requires."""
    return pl.DataFrame(
        [
            {
                "store": store,
                "cycle": cycle,
                "period": period,
                "arm": "control" if (cycle + period) % 2 == 0 else "treatment",
            }
            for store in STORES
            for cycle in range(cycles)
            for period in range(periods_per_cycle)
        ]
    )


def _calendar_assignment(sequence=None, periods_per_cycle=2):
    sequence = IndependentBernoulliOrder() if sequence is None else sequence
    return SwitchbackAssignment(
        sequence=sequence,
        periods_per_cycle=periods_per_cycle,
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        calendar=SwitchbackCalendar(start=START, step=timedelta(hours=1)),
    )


def _events() -> tuple[pl.DataFrame, dict[tuple[str, int], int]]:
    # Period index i = 2 * cycle + period starts at START + i hours. Counts per (store, i):
    counts = {
        ("a", 0): 2,
        ("a", 1): 4,
        ("a", 2): 5,
        ("a", 3): 1,
        ("b", 0): 6,
        ("b", 1): 3,
        ("b", 2): 2,
        ("b", 3): 7,
    }
    events = pl.DataFrame(
        [
            {"store": s, "at": START + timedelta(hours=i, minutes=7 * k), "orders": 1}
            for (s, i), n in counts.items()
            for k in range(n)
        ]
    )
    return events, counts


def _build(
    events,
    *,
    assignment=None,
    timestamp=None,
    step=None,
    period="period",
    complete=True,
    metrics=None,
    periods_per_cycle=2,
    cycles=2,
    identification=None,
    log=None,
):
    metrics = metrics or [MetricSpec(name="orders", missing="zero" if complete else "error")]
    return from_switchback_frame(
        events,
        unit="store",
        cycle="cycle",
        period=period,
        step=step,
        group="arm",
        timestamp=timestamp,
        metrics=metrics,
        identification=_identification() if identification is None else identification,
        assignment=assignment or _calendar_assignment(periods_per_cycle=periods_per_cycle),
        schedule=SwitchbackObservationSchedule(
            assignments=_log(periods_per_cycle, cycles) if log is None else log,
            units=STORES,
            cycles=cycles,
            complete_event_metrics=tuple(m.name for m in metrics) if complete else (),
        ),
    )


def _readout(events, **options):
    experiment, reader = _build(events, **options)
    with reader:
        return {row.metric: row for row in view_readout(experiment, reader)}


def _readout_with_outcomes(events, *, metrics):
    """Readout rows plus the aliased outcome columns the frame source declares."""
    experiment, reader = _build(events, timestamp="at", metrics=metrics)
    with reader:
        rows = {row.metric: row for row in view_readout(experiment, reader)}
        outcomes = reader._source.declaration_identity().get("outcome_columns", ())
    return experiment, outcomes, rows


def _summary(row):
    estimate = row.estimate
    interval = None if estimate is None else (estimate.value, estimate.lb, estimate.ub)
    return (interval, row.standard_error, row.dof, row.n_units, row.n_cycles)


@pytest.mark.parametrize(
    ("sequence", "periods_per_cycle"),
    [
        (IndependentBernoulliOrder(), 2),
        (BernoulliWindowOrder(probability_treated=0.5, independence_unit="unit_cycle"), 1),
        (BernoulliWindowOrder(probability_treated=0.5, independence_unit="shared_block"), 1),
    ],
)
@pytest.mark.filterwarnings("ignore:.*windows in the estimate")
def test_calendar_route_matches_the_integer_route_on_the_same_events(sequence, periods_per_cycle):
    events, counts = _events()
    cycles = 4 // periods_per_cycle
    by_step = pl.DataFrame(
        [
            {
                "store": s,
                "cycle": i // periods_per_cycle,
                "period": i % periods_per_cycle,
                "step": 0,
                "orders": n,
            }
            for (s, i), n in counts.items()
        ]
    )
    assignment = _calendar_assignment(sequence, periods_per_cycle)
    calendar_row = _readout(
        events,
        assignment=assignment,
        timestamp="at",
        periods_per_cycle=periods_per_cycle,
        cycles=cycles,
    )["orders"]
    integer_row = _readout(
        by_step,
        assignment=assignment.model_copy(update={"calendar": None}),
        step="step",
        periods_per_cycle=periods_per_cycle,
        cycles=cycles,
    )["orders"]
    assert _summary(calendar_row) == _summary(integer_row)


@pytest.mark.parametrize(
    ("calendar", "step", "timestamp", "reason"),
    [
        (True, None, None, "timestamp_required"),
        (False, "step", "at", "timestamp_without_calendar"),
        (True, "step", "at", "step_with_calendar"),
        (False, None, None, "step_required"),
    ],
)
def test_calendar_and_step_roles_are_exclusive(calendar, step, timestamp, reason):
    events, _ = _events()
    events = events.with_columns(step=pl.lit(0))
    assignment = _calendar_assignment() if calendar else _assignment(washout=1, observation=2)
    with pytest.raises(InvalidRequestError) as raised:
        from_switchback_frame(
            events,
            unit="store",
            cycle="cycle",
            period="period",
            step=step,
            group="arm",
            timestamp=timestamp,
            metrics=[MetricSpec(name="orders", missing="zero")],
            identification=_identification(),
            assignment=assignment,
        )
    assert raised.value.code == "source.frame.switchback.columns"
    assert raised.value.context["reason"] == reason


def test_calendar_accepts_a_null_step():
    events, _ = _events()
    row = _readout(events, timestamp="at")["orders"]
    assert row.estimate is not None


@pytest.mark.parametrize("dropped", ["orders", "store", "at"])
def test_calendar_refuses_a_missing_role_or_metric_column_before_placement(dropped):
    events, _ = _events()
    with pytest.raises(InvalidRequestError) as raised:
        _build(events.drop(dropped), timestamp="at")
    assert raised.value.code == "source.frame.switchback.columns"
    assert raised.value.context["reason"] == "missing_column"


@pytest.mark.parametrize("role", ["store", "cycle", "period", "arm", "at"])
def test_calendar_refuses_a_metric_named_like_a_placement_column(role):
    events, _ = _events()
    events = events.with_columns(pl.col("orders").alias(role))
    with pytest.raises(InvalidRequestError) as raised:
        _build(events, timestamp="at", metrics=[MetricSpec(name=role, missing="zero")])
    assert raised.value.code == "source.frame.switchback.columns"
    assert raised.value.context["reason"] == "metric_overlaps_column"


@pytest.mark.parametrize("independence_unit", ["unit_cycle", "shared_block"])
@pytest.mark.filterwarnings("ignore:.*windows in the estimate")
def test_calendar_coin_flip_without_period_matches_the_integer_route(independence_unit):
    events, counts = _events()
    sequence = BernoulliWindowOrder(probability_treated=0.5, independence_unit=independence_unit)
    by_step = pl.DataFrame(
        [{"store": s, "cycle": i, "step": 0, "orders": n} for (s, i), n in counts.items()]
    )
    options = {
        "identification": Randomized(control_group="control"),
        "periods_per_cycle": 1,
        "cycles": 4,
        "period": None,
        "log": _log(periods_per_cycle=1, cycles=4).drop("period"),
    }
    calendar_row = _readout(
        events,
        assignment=_calendar_assignment(sequence, 1),
        timestamp="at",
        **options,
    )["orders"]
    integer_row = _readout(
        by_step,
        assignment=_calendar_assignment(sequence, 1).model_copy(update={"calendar": None}),
        step="step",
        **options,
    )["orders"]
    assert _summary(calendar_row) == _summary(integer_row)


def test_calendar_requires_the_assignment_log():
    events, _ = _events()
    with pytest.raises(InvalidRequestError) as raised:
        from_switchback_frame(
            events,
            unit="store",
            cycle="cycle",
            period="period",
            group="arm",
            timestamp="at",
            metrics=[MetricSpec(name="orders", missing="zero")],
            identification=_identification(),
            assignment=_calendar_assignment(),
        )
    assert raised.value.code == "source.frame.switchback.observation_design"
    assert raised.value.context["field"] == "schedule"


def test_events_outside_horizon_are_counted_not_analyzed():
    events, _ = _events()
    extra = pl.DataFrame(
        [
            {"store": "a", "at": START - timedelta(minutes=1), "orders": 50},
            {"store": "b", "at": START + timedelta(hours=4), "orders": 50},
            {"store": "b", "at": START + timedelta(days=2), "orders": 50},
        ]
    )
    experiment, reader = _build(pl.concat([events, extra]), timestamp="at")
    with reader:
        diagnostic = assignment_diagnostic(experiment, reader)
        rows = {row.metric: row for row in view_readout(experiment, reader)}
    assert (diagnostic.events_before_start, diagnostic.events_after_end) == (1, 2)
    expected = _readout(events, timestamp="at")["orders"]
    assert rows["orders"].estimate.value == expected.estimate.value


def test_empty_event_table_still_checks_the_schedule():
    empty = pl.DataFrame(
        schema={"store": pl.String, "at": pl.Datetime("us", "UTC"), "orders": pl.Int64}
    )
    experiment, reader = _build(empty, timestamp="at")
    with reader:
        assert experiment is not None


@pytest.mark.parametrize("complete", [True, False])
def test_a_step_without_events_is_zero_only_for_a_complete_feed(complete):
    events, _ = _events()
    events = events.filter(
        ~(
            (pl.col("store") == "b")
            & (pl.col("at") >= START + timedelta(hours=1))
            & (pl.col("at") < START + timedelta(hours=2))
        )
    )
    row = _readout(events, timestamp="at", complete=complete)["orders"]
    if complete:
        assert row.estimate is not None
    else:
        assert row.failure_code == "source.frame.switchback.response_unobserved"
        assert list(row.failure_context["first_missing_key"]) == ["b", 0, 1, 0]


def test_conversion_sharing_a_count_column_matches_a_separate_indicator_column():
    events, _ = _events()
    # b's cycle 0, period 1 has no order, so "ordered" is false there and true elsewhere.
    events = events.filter(
        ~(
            (pl.col("store") == "b")
            & (pl.col("at") >= START + timedelta(hours=1))
            & (pl.col("at") < START + timedelta(hours=2))
        )
    )
    shared = [
        MetricSpec(name="orders", missing="zero"),
        MetricSpec(name="ordered", type="conversion", value_column="orders", missing="zero"),
    ]
    separate = [
        MetricSpec(name="orders", missing="zero"),
        MetricSpec(name="ordered", type="conversion", value_column="any_order", missing="zero"),
    ]
    experiment, outcomes, rows = _readout_with_outcomes(events, metrics=shared)
    _, _, expected = _readout_with_outcomes(
        events.with_columns(any_order=pl.lit(1)), metrics=separate
    )
    for name in ("orders", "ordered"):
        assert _summary(rows[name]) == _summary(expected[name])
    assert outcomes == (("ordered", "orders"),)
    assert "__any_orders" not in experiment.to_json()


def test_event_columns_named_like_the_axes_do_not_change_the_result():
    events, _ = _events()
    clashing = events.with_columns(cycle=pl.lit(9), period=pl.lit(9), step=pl.lit(9))
    plain = _readout(events, timestamp="at")["orders"]
    noisy = _readout(clashing, timestamp="at")["orders"]
    assert _summary(noisy) == _summary(plain)


def test_undeclared_contrast_reference_refuses_before_calendar_placement():
    from tests.estimation.test_unit_cycle_envelope import envelope

    events, _ = _events()
    # Null timestamps would fail calendar placement, so reaching it would change the code.
    unplaced = events.with_columns(at=pl.lit(None, dtype=events.schema["at"]))
    with pytest.raises(CodedError) as raised:
        from_switchback_panel(
            unplaced,
            unit="store",
            cycle="cycle",
            period="period",
            group="arm",
            timestamp="at",
            metrics=[MetricSpec(name="orders", missing="zero")],
            identification=_identification(),
            assignment=_calendar_assignment(),
            schedule=SwitchbackObservationSchedule(
                assignments=_log(), units=STORES, cycles=2, complete_event_metrics=("orders",)
            ),
            contrast_references={"other": envelope(metric="other", cycles=2)},
        )
    assert raised.value.code == "unit_cycle.reference_mismatch"
    assert raised.value.context["reason"] == "undeclared_metric"


def test_dense_route_requires_every_burnout_row():
    rows = [row for row in _rows() if row["step"] != 2]
    with pytest.raises(InvalidRequestError) as raised:
        _source(rows, assignment=_assignment(washout=1, observation=1, burnout=1))
    assert raised.value.code == "source.frame.switchback.domain"
    assert raised.value.context["reason"] == "unexpected_domain"


def test_burnout_rows_leave_dense_contrast_moments_unchanged():
    # One washout, two retained steps, one burn-out step carrying +1000 outcomes.
    burnout = [
        dict(row, step=3, mean=cast(float, row["mean"]) + 1000.0, converted=True)
        for row in _rows()
        if row["step"] == 2
    ]
    plain = _source(assignment=_assignment(washout=1, observation=2))
    logged = _source(_rows() + burnout, assignment=_assignment(washout=1, observation=2, burnout=1))
    for name in ("mean", "converted"):
        expected = plain.contrast_stats(next(m for m in plain.context.metrics if m.name == name))
        actual = logged.contrast_stats(next(m for m in logged.context.metrics if m.name == name))
        assert actual.reference_delta == expected.reference_delta
        assert actual.m2_delta == expected.m2_delta
        assert actual.exact_delta_total == expected.exact_delta_total


def test_omitted_step_refuses_when_burnout_is_one():
    frame = pl.DataFrame(
        {
            "unit": ["a", "b"],
            "cycle": [0, 0],
            "period": [0, 0],
            "arm": ["control", "treatment"],
            "orders": [1.0, 2.0],
        }
    )
    with pytest.raises(InvalidRequestError) as raised:
        from_switchback_frame(
            frame,
            unit="unit",
            cycle="cycle",
            period="period",
            group="arm",
            metrics=(MetricSpec(name="orders", value_column="orders"),),
            identification=_identification(),
            assignment=SwitchbackAssignment(
                sequence=BernoulliWindowOrder(
                    probability_treated=0.5, independence_unit="unit_cycle"
                ),
                window=SwitchbackWindow(washout_steps=0, observation_steps=1, burnout_steps=1),
            ),
        )
    assert raised.value.code == "source.frame.switchback.columns"
    assert raised.value.context["reason"] == "step_required"


def test_shared_schedule_refuses_explicit_unit_reference_at_the_builder():
    from increment.semantics.unit_cycle import UnitCycleTApproximation

    rows = _shared_rows(
        ["u1", "u2"],
        {0: ("control", "treatment"), 1: ("treatment", "control")},
        lambda unit, cycle, period, group: 1.0 if group == "treatment" else 0.0,
    )
    with pytest.raises(InvalidRequestError) as caught:
        from_switchback_panel(
            pl.DataFrame(rows),
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics={"mean": "mean"},
            identification=_identification(),
            assignment=_shared_assignment(),
            contrast_references={"mean": UnitCycleTApproximation()},
        )
    assert caught.value.code == "unit_cycle.reference_mismatch"
    assert caught.value.context["reason"] == "unit_reference_on_shared_schedule"
