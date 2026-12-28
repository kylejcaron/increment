import copy
import json
import pickle
from typing import Any, cast

import pytest

from increment.decision import ContrastDecisionProcedure
from increment.errors import CodedError, InvalidRequestError
from increment.estimation.contrast import ContrastStats, estimate_contrast
from increment.estimation.contrast_results import ContrastResult, ContrastResults
from increment.estimation.results import Estimate, JointContrastReference, relative_confidence_set
from increment.semantics.unit_cycle import UnitCycleTApproximation


def _result():
    stats = ContrastStats(
        metric="orders",
        aggregation="any",
        probability_ct=0.8,
        randomization_law="independent_bernoulli_order",
        independence_grain="unit_cycle",
        carryover_order=0,
        observation_steps=3,
        retained_steps=3,
        control_group="control",
        treatment_group="treatment",
        n_units=3,
        n_cycles=9,
        ct_cycles=7,
        tc_cycles=2,
        reference_delta=0.2,
        mean_residual=0.1,
        m2_delta=0.03,
    )
    procedure = ContrastDecisionProcedure(
        reference=UnitCycleTApproximation(),
        metric="orders",
        role="secondary",
        alternative="greater",
        null_abs=0.0,
        alpha=0.025,
    )
    return estimate_contrast(stats, procedure).results[0]


def test_print_preserves_additive_contrast_meaning():
    result = _result()

    rendered = str(result)

    assert "metric='orders'" in rendered
    assert "control='control'" in rendered and "treatment='treatment'" in rendered
    assert "population='assigned'" in rendered and "scale='absolute'" in rendered
    assert f"estimate={result.estimate.value!r}" in rendered
    assert f"interval=({result.estimate.lb!r}, {result.estimate.ub!r})" in rendered

    assert f"method={result.method!r}" in rendered
    assert f"estimand={result.estimand!r}" in rendered
    assert f"carryover_order={result.carryover_order}" in rendered


def test_contrast_results_as_cells_preserves_additive_effect():
    result = _result()

    (cell,) = ContrastResults([result]).as_cells()

    assert cell.identity.key.metric == result.metric
    assert cell.summary is not None
    assert cell.summary.value_scale == "absolute"
    assert cell.summary.point == pytest.approx(result.estimate.value)


def test_result_models_are_typed_and_immutable():
    result = _result()
    results = ContrastResults([result])

    assert isinstance(result, ContrastResult)
    assert isinstance(results, list)
    assert results[0] is result
    with pytest.raises((TypeError, ValueError)):
        result.metric = "other"  # type: ignore[misc]


def test_frame_keeps_unknown_evidence_nullable_in_pandas():
    frame = cast(Any, ContrastResults([_result()]).to_frame(backend="pandas"))

    assert str(frame["posterior_available"].dtype) == "boolean"
    assert frame["posterior_available"].isna().all()


def test_slice_preserves_contrast_results():
    result = _result()

    sliced = ContrastResults([result, result])[1:]

    assert isinstance(sliced, ContrastResults)
    assert sliced == [result]
    assert hasattr(sliced, "to_frame")


def test_concatenation_rejects_plain_lists():
    from increment.errors import InvalidRequestError

    with pytest.raises(InvalidRequestError) as raised:
        ContrastResults([_result()]) + [_result()]

    assert raised.value.code == "readout.collection.concat_type_mismatch"


def test_concatenation_preserves_contrast_results():
    left = ContrastResults([_result()])
    right = ContrastResults([_result()])

    combined = left + right

    assert isinstance(combined, ContrastResults)
    assert combined == [_result(), _result()]
    assert hasattr(combined, "to_frame")


def test_backend_survives_contrast_result_reconstruction():
    import copy
    import pickle

    import polars as pl

    result = _result()
    results = ContrastResults([result, result], default_backend="polars")
    transformed = pickle.loads(pickle.dumps(copy.deepcopy(results.filter(lambda _: True)[:1])))

    assert transformed._default_backend == "polars"
    assert isinstance(transformed.to_frame(), pl.DataFrame)


def test_concatenated_backend_is_kept_only_when_inputs_agree():
    left = ContrastResults([_result()], default_backend="polars")
    same = ContrastResults([_result()], default_backend="polars")
    different = ContrastResults([_result()], default_backend="pandas")

    assert (left + same)._default_backend == "polars"
    assert (left + different)._default_backend is None


@pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
def test_to_frame_supports_declared_backends(backend):
    pytest.importorskip(backend)
    frame = cast(Any, ContrastResults([_result()]).to_frame(backend=backend))
    columns = list(frame.columns) if backend != "pyarrow" else frame.column_names
    assert columns == [
        "metric",
        "control_group",
        "treatment_group",
        "method",
        "method_role",
        "role",
        "estimand",
        "aggregation",
        "probability_ct",
        "randomization_law",
        "independence_grain",
        "carryover_order",
        "observation_steps",
        "retained_steps",
        "identifying_assumption",
        "estimate",
        "lb",
        "ub",
        "standard_error",
        "alternative",
        "preferred_direction",
        "null_abs",
        "alpha",
        "n_units",
        "n_cycles",
        "n_blocks",
        "ct_cycles",
        "tc_cycles",
        "dof",
        "assignment",
        "inference",
        "reference",
        "open_side",
        "dof_unavailable_reason",
        "standard_error_unavailable_reason",
        "mean_slope",
        "minimum_cycles_per_unit",
        "maximum_cycles_per_unit",
        "washout_steps",
        "effective_alpha",
        "refusal_probability_upper",
        "residual_cutoff",
        "residual_p_value",
        "residual_side",
        "reference_spec",
        "provenance",
        "response_meaning",
        "value_scale",
        "analysis_population",
        "source_snapshot_id",
        "metric_type",
        "decision_scope_complete",
        "decision_scope_reason_code",
        "decision_scope_reason_context",
        "lift",
        "lift_lb",
        "lift_ub",
        "mean_control",
        "relative_unavailable_reason",
        "coherence",
        "effective_modes",
        "provider_owned",
        "comparison",
        "integrity_status",
        "integrity_code",
        "integrity_context",
        "required_cell_count",
        "available_cell_count",
        "source_cell_count",
        "unavailable_cell_count",
        "hidden_cell_count",
        "roster_complete",
        "roster_source",
        "sampling_available",
        "point_available",
        "posterior_available",
        "posterior_reason_code",
        "posterior_reason_context",
        "failure_code",
        "failure_context",
        "failure_message",
        "unavailable_cells",
        "hidden_cells",
        "advisories",
        "view_partial",
        "multiplicity_status",
        "retained_family",
    ]
    if backend == "pyarrow":
        row = frame.to_pylist()[0]
        assert row["estimate"] == pytest.approx(_result().estimate.value)
    else:
        assert frame["estimate"][0] == pytest.approx(_result().estimate.value)


@pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
def test_empty_to_frame_retains_typed_schema(backend):
    pytest.importorskip(backend)
    frame = cast(Any, ContrastResults().to_frame(backend=backend))
    columns = list(frame.columns) if backend != "pyarrow" else frame.column_names
    assert columns[0] == "metric"
    assert columns[-12:] == [
        "analysis_population",
        "source_snapshot_id",
        "metric_type",
        "decision_scope_complete",
        "decision_scope_reason_code",
        "decision_scope_reason_context",
        "lift",
        "lift_lb",
        "lift_ub",
        "mean_control",
        "relative_unavailable_reason",
        "view_partial",
    ]
    assert len(frame) == 0


@pytest.mark.parametrize("carryover_order", [0, 1, 2])
@pytest.mark.parametrize(
    ("randomization_law", "independence_grain"),
    [("independent_bernoulli_order", "unit_cycle"), ("shared_schedule", "shared_block")],
)
def test_result_json_round_trips_every_declared_law_and_order(
    randomization_law, independence_grain, carryover_order
):
    """Wire provenance distinguishes roster size from independent block count."""
    from increment.estimation.results import Estimate

    shared = randomization_law == "shared_schedule"
    result = ContrastResult(
        method="switchback_block_t" if shared else "switchback_unit_t_approximation",
        reference_spec=None if shared else UnitCycleTApproximation(),
        reference="block_t" if shared else "unit_t_approximation",
        metric="orders",
        control_group="control",
        treatment_group="treatment",
        estimand="retained_window_total_difference",
        aggregation="sum",
        probability_ct=0.6,
        randomization_law=randomization_law,
        independence_grain=independence_grain,
        carryover_order=carryover_order,
        observation_steps=3,
        retained_steps=3 - carryover_order,
        estimate=Estimate(value=1.0, lb=0.5, ub=1.5, level=0.95),
        standard_error=0.25,
        alternative="two-sided",
        null_abs=0.0,
        alpha=0.05,
        n_units=100 if shared else 3,
        n_cycles=300 if shared else 6,
        n_blocks=3 if shared else None,
        ct_cycles=2 if shared else 4,
        tc_cycles=1 if shared else 2,
        dof=2.0,
    )
    restored = ContrastResult.model_validate_json(result.model_dump_json())
    assert restored == result
    assert restored.randomization_law == randomization_law
    assert restored.independence_grain == independence_grain
    assert restored.carryover_order == carryover_order
    assert restored.observation_steps == 3
    assert restored.retained_steps == 3 - carryover_order


def _shared_result(**overrides):
    values = _result().model_dump()
    values.update(
        randomization_law="shared_schedule",
        independence_grain="shared_block",
        method="switchback_block_t",
        reference="block_t",
        reference_spec=None,
        n_units=100,
        n_cycles=300,
        n_blocks=3,
        ct_cycles=2,
        tc_cycles=1,
        dof=2.0,
    )
    values.update(overrides)
    return ContrastResult.model_validate(values)


@pytest.mark.parametrize(
    "changes,code",
    [
        ({"n_blocks": None}, "estimation.contrast.replication_counts"),
        ({"n_cycles": 299}, "estimation.contrast.replication_counts"),
        ({"dof": 99.0}, "estimation.contrast.reference_metadata"),
        ({"reference": "unit_t_approximation"}, "estimation.contrast.reference_metadata"),
        ({"method": "switchback_unit_t_approximation"}, "estimation.contrast.reference_metadata"),
        ({"independence_grain": "unit_cycle"}, "estimation.contrast.assignment_metadata"),
    ],
)
def test_shared_result_rejects_false_replication_provenance(changes, code):
    from increment.errors import InvalidRequestError

    with pytest.raises(InvalidRequestError) as exc_info:
        _shared_result(**changes)
    assert exc_info.value.code == code


def test_shared_reference_allows_one_unit_with_multiple_blocks():
    result = _shared_result(n_units=1, n_cycles=3)
    assert result.n_blocks == 3
    assert result.dof == 2.0


@pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
@pytest.mark.parametrize("carryover_order", [0, 1, 2])
def test_frames_preserve_absent_and_present_independent_block_counts(backend, carryover_order):
    import narwhals as nw

    pytest.importorskip(backend)
    results = ContrastResults(
        [
            _result(),
            _shared_result(carryover_order=carryover_order, retained_steps=3 - carryover_order),
        ]
    )
    frame = nw.from_native(results.to_frame(backend=backend), eager_only=True)
    assert frame["n_blocks"].dtype == nw.Int64
    assert frame["n_blocks"].is_null().to_list() == [True, False]
    assert frame["n_blocks"].drop_nulls().to_list() == [3]
    assert frame["n_units"].to_list() == [3, 100]
    assert frame["n_cycles"].to_list() == [9, 300]
    assert frame["ct_cycles"].dtype == nw.Int64
    assert frame["tc_cycles"].dtype == nw.Int64
    assert frame["ct_cycles"].to_list() == [7, 2]
    assert frame["tc_cycles"].to_list() == [2, 1]
    assert frame["observation_steps"].dtype == nw.Int64
    assert frame["retained_steps"].dtype == nw.Int64
    assert frame["observation_steps"].to_list() == [3, 3]
    assert frame["retained_steps"].to_list() == [3, 3 - carryover_order]


@pytest.mark.parametrize("order", [True, 1.0])
def test_result_carryover_order_is_not_coerced(order):
    from increment.errors import InvalidRequestError

    values = _result().model_dump()
    values["carryover_order"] = order
    with pytest.raises(InvalidRequestError) as raised:
        ContrastResult.model_validate(values)
    assert raised.value.code == "model.field.type"


@pytest.mark.parametrize("entry", ["constructor", "model_validate", "model_validate_json"])
@pytest.mark.parametrize(
    "changes",
    [
        {"retained_steps": 2},
        {"observation_steps": 2},
        {"carryover_order": 3},
    ],
)
def test_result_rejects_inconsistent_retained_window_coded(entry, changes):
    import json

    from increment.errors import InvalidRequestError

    values = _result().model_dump()
    values.update(changes)
    with pytest.raises(InvalidRequestError) as exc_info:
        if entry == "constructor":
            ContrastResult(**values)
        elif entry == "model_validate":
            ContrastResult.model_validate(values)
        else:
            ContrastResult.model_validate_json(json.dumps(values))
    error = exc_info.value
    assert error.code == "estimation.contrast.retained_window"
    assert error.context == {
        key: values[key] for key in ("observation_steps", "retained_steps", "carryover_order")
    }
    with pytest.raises(TypeError):
        cast("dict[str, object]", error.context)["retained_steps"] = 1


@pytest.mark.parametrize("field", ["observation_steps", "retained_steps"])
def test_result_wire_requires_declared_window_lengths_and_order_counts(field):
    from increment.errors import InvalidRequestError

    values = _result().model_dump()
    del values[field]
    with pytest.raises(InvalidRequestError) as raised:
        ContrastResult.model_validate(values)
    assert raised.value.code == "model.field.missing"


@pytest.mark.parametrize("field", ["ct_cycles", "tc_cycles"])
def test_result_wire_rejects_partial_order_counts(field):
    from increment.errors import InvalidRequestError

    values = _result().model_dump()
    del values[field]
    with pytest.raises(InvalidRequestError) as raised:
        ContrastResult.model_validate(values)
    assert raised.value.code == "estimation.contrast.order_counts"


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("model", ["stats", "result"])
@pytest.mark.parametrize("entry", ["constructor", "model_validate", "model_validate_json"])
@pytest.mark.parametrize("field", ["ct_cycles", "tc_cycles"])
def test_order_count_sum_is_required_at_every_public_entry(shared, model, entry, field):
    import json

    from increment.errors import InvalidRequestError
    from increment.estimation.contrast import ContrastPartition, reduce_contrast_partitions

    if model == "stats":
        original = reduce_contrast_partitions(
            [
                ContrastPartition(
                    metric="orders",
                    aggregation="sum",
                    probability_ct=0.8,
                    randomization_law=(
                        "shared_schedule" if shared else "independent_bernoulli_order"
                    ),
                    independence_grain="shared_block" if shared else "unit_cycle",
                    carryover_order=0,
                    observation_steps=3,
                    retained_steps=3,
                    control_group="control",
                    treatment_group="treatment",
                    unit_deltas={"a": 1.0, "b": 2.0},
                    cycles_by_unit={"a": 3, "b": 3},
                    ct_counts_by_unit={"a": 1, "b": 0},
                )
            ]
        )
    else:
        original = _shared_result() if shared else _result()
    constructor = type(original)
    values = original.model_dump()
    values[field] += 1
    with pytest.raises(InvalidRequestError) as raised:
        if entry == "constructor":
            constructor(**values)
        elif entry == "model_validate":
            constructor.model_validate(values)
        else:
            constructor.model_validate_json(json.dumps(values))
    assert raised.value.code == "estimation.contrast.order_counts"
    assert raised.value.context == {
        name: values[name]
        for name in ("randomization_law", "n_cycles", "n_blocks", "ct_cycles", "tc_cycles")
    }
    with pytest.raises(TypeError):
        cast("dict[str, object]", raised.value.context)[field] = 0


def _unit_t_row(*, estimate_value, dof, **fields):
    """A valid unit-cycle t row; percent-lift fields arrive through ``fields``."""
    base: dict[str, Any] = {
        "method": "switchback_unit_t_approximation",
        "reference_spec": UnitCycleTApproximation(),
        "reference": "unit_t_approximation",
        "metric": "orders",
        "control_group": "control",
        "treatment_group": "treatment",
        "estimand": "retained_window_total_difference",
        "aggregation": "sum",
        "probability_ct": 0.6,
        "randomization_law": "independent_bernoulli_order",
        "independence_grain": "unit_cycle",
        "carryover_order": 0,
        "observation_steps": 3,
        "retained_steps": 3,
        "estimate": Estimate(value=estimate_value, lb=0.5, ub=3.5, level=0.95),
        "standard_error": 0.25,
        "alternative": "two-sided",
        "null_abs": 0.0,
        "alpha": 0.05,
        "n_units": 3,
        "n_cycles": 6,
        "ct_cycles": 4,
        "tc_cycles": 2,
        "dof": dof,
    }
    return ContrastResult(**(base | fields))


def _bounded_row(**changes):
    # D̄ = 2, C̄ = 11, var_a = var_c = 1/3, cov = 1/6, df = 2 (spec, replicate-law interval)
    reference = JointContrastReference(
        a=2.0, c=11.0, var_a=1 / 3, var_c=1 / 3, cov_ac=1 / 6, kind="t", df=2.0
    )
    relative = relative_confidence_set(reference, alpha=0.05)
    fields = {
        "lift": relative.estimate(),
        "mean_control": 11.0,
        "relative_confidence_set": relative,
    }
    return _unit_t_row(estimate_value=2.0, dof=2.0, **(fields | changes))


def test_bounded_percent_lift_row_round_trips_json_pickle_and_deepcopy():
    row = _bounded_row()
    for restored in (
        ContrastResult.model_validate_json(row.model_dump_json()),
        pickle.loads(pickle.dumps(row)),
        copy.deepcopy(row),
    ):
        assert restored == row
        assert restored.lift == row.lift


def test_percent_point_must_be_the_additive_point_over_the_control_level():
    with pytest.raises(CodedError) as caught:
        _bounded_row(mean_control=12.0)
    assert caught.value.code == "estimation.contrast.percent_lift_state"


@pytest.mark.parametrize(
    ("reason", "mean_control", "lift", "context"),
    [
        (
            "zero_variance",
            11.0,
            Estimate(value=2.0 / 11.0),
            {"reason": "zero_variance", "metric": "orders", "arm": "control"},
        ),
        (
            "zero_denominator",
            0.0,
            None,
            {"reason": "zero_denominator", "metric": "orders", "arm": "control"},
        ),
        (
            "nonpositive_arm_mean",
            -11.0,
            None,
            {"reason": "nonpositive_arm_mean", "metric": "orders", "arm": "control"},
        ),
        (
            "unsupported_construction",
            None,
            None,
            {
                "reason": "unsupported_construction",
                "metric": "orders",
                "construction": "forecast_adjusted",
            },
        ),
    ],
)
def test_unavailable_percent_lift_rows_carry_reason_code_and_context(
    reason, mean_control, lift, context
):
    row = _unit_t_row(
        estimate_value=2.0,
        dof=2.0,
        lift=lift,
        mean_control=mean_control,
        relative_unavailable_reason=reason,
        relative_error_code="estimation.contrast.percent_lift_unavailable",
        relative_error_context=context,
    )
    assert row.relative_unavailable_reason == reason
    assert row.relative_confidence_set is None
    assert row.lift == lift
    # A bounded lift beside the same reason contradicts it and refuses.
    bounded = Estimate(value=2.0, lb=0.1, ub=0.3, level=0.95, alpha=0.05)
    with pytest.raises(CodedError) as caught:
        _unit_t_row(
            estimate_value=2.0,
            dof=2.0,
            lift=bounded,
            mean_control=mean_control,
            relative_unavailable_reason=reason,
            relative_error_code="estimation.contrast.percent_lift_unavailable",
            relative_error_context=context,
        )
    assert caught.value.code == "estimation.contrast.percent_lift_state"


_UNAVAILABLE = "estimation.contrast.percent_lift_unavailable"


def test_point_only_lift_must_equal_the_exact_point_over_control():
    # 2/11 is the exact additive point over the control level; 0.5 is wrong.
    context = {"reason": "zero_variance", "metric": "orders", "arm": "control"}
    row = _unit_t_row(
        estimate_value=2.0,
        dof=2.0,
        lift=Estimate(value=2.0 / 11.0),
        mean_control=11.0,
        relative_unavailable_reason="zero_variance",
        relative_error_code=_UNAVAILABLE,
        relative_error_context=context,
    )
    assert row.lift.value == 2.0 / 11.0
    with pytest.raises(CodedError) as caught:
        _unit_t_row(
            estimate_value=2.0,
            dof=2.0,
            lift=Estimate(value=0.5),
            mean_control=11.0,
            relative_unavailable_reason="zero_variance",
            relative_error_code=_UNAVAILABLE,
            relative_error_context=context,
        )
    assert caught.value.code == "estimation.contrast.percent_lift_state"


def test_zero_variance_point_refuses_bounds_even_when_the_point_is_exact():
    with pytest.raises(CodedError) as caught:
        _unit_t_row(
            estimate_value=2.0,
            dof=2.0,
            lift=Estimate(value=2.0 / 11.0, lb=0.1, ub=0.3, level=0.95, alpha=0.05),
            mean_control=11.0,
            relative_unavailable_reason="zero_variance",
            relative_error_code=_UNAVAILABLE,
            relative_error_context={
                "reason": "zero_variance",
                "metric": "orders",
                "arm": "control",
            },
        )
    assert caught.value.code == "estimation.contrast.percent_lift_state"


@pytest.mark.parametrize(
    ("code", "context"),
    [
        (_UNAVAILABLE, None),
        (None, {"reason": "not_recorded", "metric": "orders"}),
    ],
)
def test_not_recorded_rows_carry_no_code_or_context(code, context):
    with pytest.raises(CodedError) as caught:
        _unit_t_row(
            estimate_value=2.0,
            dof=2.0,
            relative_unavailable_reason="not_recorded",
            relative_error_code=code,
            relative_error_context=context,
        )
    assert caught.value.code == "estimation.contrast.percent_lift_state"


def test_context_arm_must_name_the_control_group():
    row = _unit_t_row(
        estimate_value=2.0,
        dof=2.0,
        mean_control=11.0,
        relative_unavailable_reason="zero_variance",
        relative_error_code=_UNAVAILABLE,
        relative_error_context={"reason": "zero_variance", "metric": "orders", "arm": "control"},
    )
    assert row.relative_error_context["arm"] == row.control_group
    with pytest.raises(CodedError) as caught:
        _unit_t_row(
            estimate_value=2.0,
            dof=2.0,
            mean_control=11.0,
            relative_unavailable_reason="zero_variance",
            relative_error_code=_UNAVAILABLE,
            relative_error_context={
                "reason": "zero_variance",
                "metric": "orders",
                "arm": "treatment",
            },
        )
    assert caught.value.code == "estimation.contrast.percent_lift_state"


def test_unsupported_construction_must_name_a_percent_lift_construction():
    context = {"reason": "unsupported_construction", "metric": "orders"}
    row = _unit_t_row(
        estimate_value=2.0,
        dof=2.0,
        relative_unavailable_reason="unsupported_construction",
        relative_error_code=_UNAVAILABLE,
        relative_error_context=context | {"construction": "forecast_adjusted"},
    )
    assert row.relative_unavailable_reason == "unsupported_construction"
    with pytest.raises(CodedError) as caught:
        _unit_t_row(
            estimate_value=2.0,
            dof=2.0,
            relative_unavailable_reason="unsupported_construction",
            relative_error_code=_UNAVAILABLE,
            relative_error_context=context | {"construction": "cuped"},
        )
    assert caught.value.code == "estimation.contrast.percent_lift_state"


def test_context_metric_must_be_the_row_metric():
    with pytest.raises(CodedError) as caught:
        _unit_t_row(
            estimate_value=2.0,
            dof=2.0,
            mean_control=11.0,
            relative_unavailable_reason="zero_variance",
            relative_error_code=_UNAVAILABLE,
            relative_error_context={
                "reason": "zero_variance",
                "metric": "revenue",
                "arm": "control",
            },
        )
    assert caught.value.code == "estimation.contrast.percent_lift_state"


@pytest.mark.parametrize("mean_control", [0.0, -11.0])
def test_relative_unrepresentable_needs_a_positive_control_level(mean_control):
    context = {"reason": "relative_unrepresentable", "metric": "orders"}
    row = _unit_t_row(
        estimate_value=2.0,
        dof=2.0,
        mean_control=11.0,
        relative_unavailable_reason="relative_unrepresentable",
        relative_error_code=_UNAVAILABLE,
        relative_error_context=context,
    )
    assert row.mean_control == 11.0
    with pytest.raises(CodedError) as caught:
        _unit_t_row(
            estimate_value=2.0,
            dof=2.0,
            mean_control=mean_control,
            relative_unavailable_reason="relative_unrepresentable",
            relative_error_code=_UNAVAILABLE,
            relative_error_context=context,
        )
    assert caught.value.code == "estimation.contrast.percent_lift_state"


def test_unbounded_set_is_kept_without_a_reason():
    # a = 2, c = 1, var_a = var_c = 1/3, cov = -1/6, df = 2.
    # c² − q²·var_c = 1 − 18.513/3 < 0, so the central set is disconnected: θ ≤ −1.7233 or θ ≥ −0.2436.
    reference = JointContrastReference(
        a=2.0, c=1.0, var_a=1 / 3, var_c=1 / 3, cov_ac=-1 / 6, kind="t", df=2.0
    )
    relative = relative_confidence_set(reference, alpha=0.05)
    row = _unit_t_row(
        estimate_value=2.0,
        dof=2.0,
        lift=relative.estimate(),
        mean_control=1.0,
        relative_confidence_set=relative,
    )
    assert row.relative_unavailable_reason is None
    assert relative.geometry == "disconnected"
    assert (row.lift.value, row.lift.lb, row.lift.ub) == (2.0, None, None)
    # A reason beside a kept set contradicts it.
    with pytest.raises(CodedError) as caught:
        _unit_t_row(
            estimate_value=2.0,
            dof=2.0,
            lift=Estimate(value=2.0),
            mean_control=1.0,
            relative_confidence_set=relative,
            relative_unavailable_reason="zero_variance",
        )
    assert caught.value.code == "estimation.contrast.percent_lift_state"


def test_a_row_without_percent_lift_keys_reads_as_not_recorded():
    payload = json.loads(_bounded_row().model_dump_json())
    for key in (
        "lift",
        "mean_control",
        "relative_confidence_set",
        "relative_unavailable_reason",
        "relative_error_code",
        "relative_error_context",
    ):
        payload.pop(key, None)
    row = ContrastResult.model_validate(payload)
    assert (row.relative_unavailable_reason, row.lift, row.mean_control) == (
        "not_recorded",
        None,
        None,
    )
    assert row.estimate is not None and row.estimate.value == 2.0
    # Written back exactly as read.
    assert json.loads(row.model_dump_json()) == payload


def test_switchback_frame_appends_percent_lift_columns():
    import narwhals as nw

    from increment.estimation.contrast_results import CONTRAST_FRAME_COLUMNS
    from tests.percent_lift_rows import bounded_row

    percent = ("lift", "lift_lb", "lift_ub", "mean_control", "relative_unavailable_reason")
    assert tuple(CONTRAST_FRAME_COLUMNS[-5:]) == percent
    frame = nw.from_native(
        ContrastResults([bounded_row()]).to_frame(backend="polars"), eager_only=True
    )
    assert list(frame.columns[: len(CONTRAST_FRAME_COLUMNS)]) == list(CONTRAST_FRAME_COLUMNS)
    values = frame.to_dict(as_series=False)
    assert values["lift"] == [2 / 11]
    assert values["mean_control"] == [11.0]
    assert values["estimate"] == [2.0]


def test_point_only_percent_lift_repr_shows_the_point_without_bounds():
    from tests.percent_lift_rows import point_only_row

    text = repr(point_only_row())
    assert "lift=2.0" in text
    assert "(None, None)" not in text


def test_shared_schedule_refuses_explicit_unit_reference_before_estimating():
    stats = ContrastStats(
        metric="orders",
        aggregation="any",
        probability_ct=0.8,
        randomization_law="shared_schedule",
        independence_grain="shared_block",
        carryover_order=0,
        observation_steps=3,
        retained_steps=3,
        control_group="control",
        treatment_group="treatment",
        n_units=100,
        n_cycles=300,
        n_blocks=3,
        ct_cycles=2,
        tc_cycles=1,
        reference_delta=0.2,
        mean_residual=0.1,
        m2_delta=0.03,
    )
    procedure = ContrastDecisionProcedure(
        reference=UnitCycleTApproximation(),
        metric="orders",
        role="secondary",
        alternative="greater",
        null_abs=0.0,
        alpha=0.025,
    )
    with pytest.raises(InvalidRequestError) as caught:
        estimate_contrast(stats, procedure)
    assert caught.value.code == "unit_cycle.reference_mismatch"
    assert caught.value.context["reason"] == "unit_reference_on_shared_schedule"
