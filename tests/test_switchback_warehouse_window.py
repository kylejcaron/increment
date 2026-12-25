"""Per-window coin-flip switchbacks on the warehouse route: parity with the frame route and refusals."""

from __future__ import annotations

import math
import warnings
from typing import Any

import pytest

from increment._binding import binding_for
from increment.errors import CodedError
from increment.estimation.multiplicity import row_multiplicity_status
from increment.semantics.assignment import SwitchbackWindow
from increment.workflows import health_check
from tests.analysis_factory import view_readout
from tests.parity_harness.matrix import WINDOW_LAW_SWITCHBACK_INTERACTIONS
from tests.test_switchback_warehouse_declaration import _definitions, _load, _switchback
from tests.test_switchback_window_frame import (
    A6,
    B6,
    B_ONE,
    S6,
    _covariate,
    _frame_experiment,
    _run_window_frame,
    _window_rows,
)

# Small fixtures make the thin-arm and left-out-unit warnings fire; their codes are asserted
# in test_readouts_switchback.py.
pytestmark = [
    pytest.mark.integration,
    pytest.mark.filterwarnings(
        r"ignore:switchback.+ arm has \d+ windows:increment.errors.IncrementWarning"
    ),
    pytest.mark.filterwarnings(
        "ignore:switchback.+estimate covers:increment.errors.IncrementWarning"
    ),
]

_WINDOW = SwitchbackWindow(washout_steps=0, observation_steps=1)
_BURNOUT_WINDOW = SwitchbackWindow(washout_steps=0, observation_steps=1, burnout_steps=1)

_CONVERSION = {
    "type": "conversion",
    "name": "orders",
    "entity": "store_id",
    "fact": "purchase",
}

_REVENUE = {
    "type": "mean",
    "name": "revenue",
    "entity": "store_id",
    "fact": "revenue",
    "aggregation": "sum",
}

_RATIO = {
    "type": "ratio",
    "name": "ratio_orders",
    "entity": "store_id",
    "numerator": {"fact": "purchase", "aggregation": "sum"},
    "denominator": {"fact": "session", "aggregation": "sum"},
}


_COLUMNS: dict[str, object] = {
    "unit": "store_id",
    "cycle": "cycle",
    "period": "period",
    "step": "step",
    "group": "arm",
}


def _window_declaration(
    *,
    independence: str,
    cycles: int,
    probability: float | dict[str, float] = 0.5,
    forecasts: bool = False,
    columns: dict[str, object] = _COLUMNS,
    window: SwitchbackWindow = _WINDOW,
) -> dict[str, object]:
    return _switchback(
        cycles=cycles,
        assignment={
            "sequence": {
                "scheme": "bernoulli_window",
                "probability_treated": probability,
                "independence_unit": independence,
            },
            "window": window.model_dump(),
        },
        columns=columns,
        **({"forecasts": "analytics.forecasts"} if forecasts else {}),
    )


def _load_window_tables(
    con,
    units: dict[str, Any],
    *,
    unobserved_revenue_windows=(),
    window: SwitchbackWindow = _WINDOW,
    discarded_factor: int = 1,
) -> None:
    """Write the frame fixture's windows as warehouse tables: one assignment per window and one
    outcome per step.

    ``unobserved_revenue_windows`` lists the (unit, cycle) windows whose revenue is NULL (unobserved);
    their orders and sessions stay.
    """
    rows = _window_rows(units, window=window, discarded_factor=discarded_factor)
    unobserved = set(unobserved_revenue_windows)
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store_id VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES " + ", ".join(f"('{unit}')" for unit in units))
    con.raw_sql(
        "CREATE TABLE analytics.assignments "
        "(store_id VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    con.raw_sql(
        "INSERT INTO analytics.assignments VALUES "
        + ", ".join(
            f"('{row['unit']}', {row['cycle']}, {row['period']}, '{row['group']}')"
            for row in rows
            if row["step"] == 0
        )
    )
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        "(store_id VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, "
        "purchase BIGINT, session BIGINT, revenue BIGINT)"
    )
    con.raw_sql(
        "INSERT INTO analytics.absent_outcomes VALUES "
        + ", ".join(
            f"('{row['unit']}', {row['cycle']}, {row['period']}, {row['step']}, "
            f"{int(row['orders'])}, {int(row['sessions'])}, "
            f"{'NULL' if (row['unit'], row['cycle']) in unobserved else int(row['revenue'])})"
            for row in rows
        )
    )


def _load_forecasts(con, units: dict[str, Any]) -> None:
    """Write the frame fixture's pre-assignment forecasts as the warehouse forecasts relation."""
    con.raw_sql(
        "CREATE TABLE analytics.forecasts (store_id VARCHAR, cycle INTEGER, period INTEGER, "
        "forecast_at DATE, assigned_at DATE, forecast DOUBLE)"
    )
    con.raw_sql(
        "INSERT INTO analytics.forecasts VALUES "
        + ", ".join(
            f"('{unit}', {cycle}, 0, DATE '2026-01-01', DATE '2026-01-02', {_covariate(unit, cycle)})"
            for unit, (arms, _) in units.items()
            for cycle in range(len(arms))
        )
    )


def _window_definitions(
    units: dict[str, Any],
    *,
    independence: str,
    probability: float | dict[str, float] = 0.5,
    allocation: dict[str, float] | None = None,
    omit_allocation: bool = False,
    metrics: list[dict[str, Any]] | None = None,
    primary: Any = None,
    forecasts: bool = False,
    columns: dict[str, object] = _COLUMNS,
    window: SwitchbackWindow = _WINDOW,
) -> dict[str, Any]:
    definitions: dict[str, Any] = _definitions(
        switchback=_window_declaration(
            independence=independence,
            cycles=len(next(iter(units.values()))[0]),
            probability=probability,
            forecasts=forecasts,
            columns=columns,
            window=window,
        ),
        metrics=metrics,
        primary=primary,
        allocation=allocation,
    )
    definitions["fact_sources"][0]["facts"].append({"name": "revenue", "column": "revenue"})
    if omit_allocation:
        definitions["experiments"][0].pop("allocation")
    return definitions


def _write_definitions(tmp_path, definitions: dict[str, Any]):
    import yaml

    path = tmp_path / "definitions.yaml"
    path.write_text(yaml.safe_dump(definitions))
    return path


def _drop_roles(con, roles: tuple[str, ...], *, forecasts: bool) -> None:
    """Drop the named role columns from each warehouse table that carries them."""
    tables = {
        "period": ["analytics.assignments", "analytics.absent_outcomes"],
        "step": ["analytics.absent_outcomes"],
    }
    for role in roles:
        for table in tables[role]:
            con.raw_sql(f"ALTER TABLE {table} DROP COLUMN {role}")
        if role == "period" and forecasts:
            con.raw_sql(f"ALTER TABLE analytics.forecasts DROP COLUMN {role}")


def _warehouse_rows(  # noqa: PLR0913
    tmp_path,
    units: dict[str, Any],
    *,
    independence: str,
    probability: float | dict[str, float] = 0.5,
    allocation: dict[str, float] | None = None,
    omit_allocation: bool = False,
    metrics: list[dict[str, Any]] | None = None,
    primary: Any = None,
    forecasts: bool = False,
    unobserved_revenue_windows=(),
    columns: dict[str, object] = _COLUMNS,
    missing_roles: tuple[str, ...] = (),
    window: SwitchbackWindow = _WINDOW,
    discarded_factor: int = 1,
) -> dict[str, Any]:
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    try:
        _load_window_tables(
            con,
            units,
            unobserved_revenue_windows=unobserved_revenue_windows,
            window=window,
            discarded_factor=discarded_factor,
        )
        if forecasts:
            _load_forecasts(con, units)
        _drop_roles(con, missing_roles, forecasts=forecasts)
        definitions = _window_definitions(
            units,
            independence=independence,
            probability=probability,
            allocation=allocation,
            omit_allocation=omit_allocation,
            metrics=metrics,
            primary=primary,
            forecasts=forecasts,
            columns=columns,
            window=window,
        )
        experiment, reader = _load(_write_definitions(tmp_path, definitions), con)
        try:
            return {row.metric: row for row in view_readout(experiment, reader)}
        finally:
            reader.close()
    finally:
        con.disconnect()


@pytest.mark.parametrize(
    ("independence", "window"),
    [
        ("unit_cycle", _WINDOW),
        ("shared_block", _WINDOW),
        ("unit_cycle", _BURNOUT_WINDOW),
    ],
    ids=["unit_cycle", "shared_block", "burnout"],
)
def test_warehouse_window_law_matches_frame_route(tmp_path, independence, window):
    # Burn-out outcomes are 1000 times the window's own, so keeping them would move the estimate.
    units = {"a": A6, "b": B6} if independence == "unit_cycle" else {"a": A6, "b": S6}
    logged: dict[str, Any] = {"window": window, "discarded_factor": 1000}
    warehouse = _warehouse_rows(tmp_path, units, independence=independence, **logged)["orders"]
    frame = _run_window_frame(units, independence_unit=independence, **logged)["orders"]
    observed = (warehouse.estimate.value, warehouse.standard_error, warehouse.dof)
    assert observed == pytest.approx(
        (frame.estimate.value, frame.standard_error, frame.dof), rel=1e-12
    )
    if independence == "unit_cycle":
        expected = (5 / 2, math.sqrt(17 / 24), 867 / 211)
    else:
        expected = (9 / 4, math.sqrt(109 / 48), 35643 / 34993)
    assert observed == pytest.approx(expected, rel=1e-12)
    fields = (
        "treated_windows",
        "control_windows",
        "assigned_treated_windows",
        "assigned_control_windows",
        "excluded_units",
        "n_units",
    )
    assert {name: getattr(warehouse, name) for name in fields} == {
        name: getattr(frame, name) for name in fields
    }


_ADJUSTED_PRIMARY: dict[str, Any] = {
    "metric": "orders",
    "decision_method": {
        "name": "cuped",
        "variance_reduction": "cuped",
        "covariates": [{"name": "forecast", "kind": "continuous", "missing": "refuse"}],
    },
}


@pytest.mark.parametrize("independence", ["unit_cycle", "shared_block"])
@pytest.mark.parametrize(
    ("frame_metric", "warehouse_metric", "options"),
    [
        ("orders", "orders", {}),
        ("orders_per_session", "ratio_orders", {"metrics": [_RATIO], "primary": "ratio_orders"}),
    ],
)
def test_warehouse_window_metrics_match_frame_route(
    tmp_path, independence, frame_metric, warehouse_metric, options
):
    units = {"a": A6, "b": B6} if independence == "unit_cycle" else {"a": A6, "b": S6}
    warehouse = _warehouse_rows(tmp_path, units, independence=independence, **options)[
        warehouse_metric
    ]
    frame = _run_window_frame(units, independence_unit=independence, metrics=(frame_metric,))[
        frame_metric
    ]
    assert warehouse.estimate is not None, warehouse.failure_context
    observed = (warehouse.estimate.value, warehouse.standard_error, warehouse.dof)
    assert observed == pytest.approx(
        (frame.estimate.value, frame.standard_error, frame.dof), rel=1e-12
    )


@pytest.mark.parametrize("independence", ["unit_cycle", "shared_block"])
def test_warehouse_window_forecast_adjusted_matches_frame_route(tmp_path, independence):
    # A6 has two treated windows; a shared schedule is one series, which needs three.
    units = (
        {"a": A6, "b": B6}
        if independence == "unit_cycle"
        else {"a": B6, "b": (B6[0], (6, 8, 9, 5, 4, 6))}
    )
    warehouse = _warehouse_rows(
        tmp_path,
        units,
        independence=independence,
        primary=_ADJUSTED_PRIMARY,
        forecasts=True,
    )["orders"]
    frame = _run_window_frame(units, independence_unit=independence, metrics=("orders_adj",))[
        "orders_adj"
    ]
    assert warehouse.estimate is not None, warehouse.failure_context
    observed = (warehouse.estimate.value, warehouse.standard_error, warehouse.dof)
    assert observed == pytest.approx(
        (frame.estimate.value, frame.standard_error, frame.dof), rel=1e-12
    )


def _window_health(tmp_path, units: dict[str, Any], *, independence: str = "unit_cycle") -> Any:
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    try:
        _load_window_tables(con, units)
        experiment, reader = _load(
            _write_definitions(tmp_path, _window_definitions(units, independence=independence)),
            con,
        )
        try:
            return health_check(experiment, reader)
        finally:
            reader.close()
    finally:
        con.disconnect()


@pytest.mark.parametrize("admitted", [True, False])
def test_warehouse_window_health_reads_window_law_without_outcomes(tmp_path, monkeypatch, admitted):
    from increment.query.switchback_source import SwitchbackWarehouseSource

    def _no_outcome_read(self, *args, **kwargs):
        raise AssertionError("health_check must not read outcome data")

    monkeypatch.setattr(
        SwitchbackWarehouseSource, "validate_observations_for_relations", _no_outcome_read
    )
    monkeypatch.setattr(SwitchbackWarehouseSource, "contrast_stats_for_relations", _no_outcome_read)
    original_pin_sources = SwitchbackWarehouseSource.pin_sources
    assignment_pins: list[bool] = []

    def _assignment_only_pins(self, metrics=(), *, assignment_only=False):
        assignment_pins.append(assignment_only and not metrics)
        if not assignment_only or metrics:
            raise AssertionError("health_check must pin the assignment relations only")
        return original_pin_sources(self, metrics, assignment_only=True)

    monkeypatch.setattr(SwitchbackWarehouseSource, "pin_sources", _assignment_only_pins)
    one_treated = ((True, False, False, False, False, False), A6[1])
    report = _window_health(
        tmp_path, {"a": A6, "b": B6} if admitted else {"a": one_treated, "b": one_treated}
    )
    assert assignment_pins, "health_check must pin the assignment relations"
    (check,) = [
        check
        for check in report.checks
        if check.check == "assigned_allocation" and check.analysis_population == "assigned"
    ]
    if admitted:
        assert check.availability == "available"
        assert check.conclusion == "not_rejected"
        assert check.context["observed"] == {"control": 7, "treatment": 5}
    else:
        assert (check.availability, check.code) == (
            "unavailable",
            "source.frame.switchback.schedule",
        )
        assert check.context["failing_unit_count"] == 2
        assert check.context["units"][0] == {
            "unit": "a",
            "treated_windows": 1,
            "control_windows": 5,
        }


def test_warehouse_window_health_raises_on_a_schedule_that_breaks_the_shared_order(tmp_path):
    with pytest.raises(CodedError) as raised:
        _window_health(tmp_path, {"a": A6, "b": B6}, independence="shared_block")
    assert (raised.value.code, raised.value.context["reason"]) == (
        "source.frame.switchback.schedule",
        "shared_block_order_mismatch",
    )


def _assert_window_expected_weights(context) -> None:
    """The window law's probability is 0.5, so each arm owes weight 0.5."""
    expected = (context["expected_control_weight"], context["expected_treatment_weight"])
    assert expected == (0.5, 0.5)


def test_warehouse_window_invalid_allocation_refuses_at_load(tmp_path):
    ibis = pytest.importorskip("ibis")
    units = {"a": A6, "b": B6}
    con = ibis.duckdb.connect()
    try:
        _load_window_tables(con, units)
        con.raw_sql(
            "UPDATE analytics.assignments SET arm = 'third' "
            "WHERE store_id = 'a' AND cycle = 0 AND period = 0"
        )
        con.raw_sql("DROP TABLE analytics.absent_outcomes")
        path = _write_definitions(
            tmp_path, _window_definitions(units, independence="unit_cycle", omit_allocation=True)
        )
        with pytest.raises(CodedError) as raised:
            _load(path, con)
    finally:
        con.disconnect()
    assert raised.value.code == "source.frame.switchback.identification"
    assert raised.value.context["reason"] == "invalid_allocation"
    _assert_window_expected_weights(raised.value.context)


def test_warehouse_window_refuses_when_schedule_has_no_treatment_arm(tmp_path):
    ibis = pytest.importorskip("ibis")
    units = {"a": A6, "b": B6}
    con = ibis.duckdb.connect()
    try:
        _load_window_tables(con, units)
        con.raw_sql("UPDATE analytics.assignments SET arm = 'control'")
        con.raw_sql("DROP TABLE analytics.absent_outcomes")
        path = _write_definitions(
            tmp_path, _window_definitions(units, independence="unit_cycle", omit_allocation=True)
        )
        with pytest.raises(CodedError) as raised:
            _load(path, con)
    finally:
        con.disconnect()
    assert raised.value.code == "source.frame.switchback.identification"
    assert raised.value.context["reason"] == "invalid_allocation"
    _assert_window_expected_weights(raised.value.context)


@pytest.mark.parametrize(
    ("independence", "units"),
    [("unit_cycle", {"a": B_ONE}), ("shared_block", {"a": B_ONE, "b": B_ONE})],
)
def test_warehouse_insufficient_windows_refuse_before_observation_read(
    tmp_path, monkeypatch, independence, units
):
    from increment.query.switchback_source import SwitchbackWarehouseSource

    def _no_observation_read(self, *args, **kwargs):
        raise AssertionError("observations must not be read before the schedule is admitted")

    monkeypatch.setattr(
        SwitchbackWarehouseSource, "validate_observations_for_relations", _no_observation_read
    )
    monkeypatch.setattr(
        SwitchbackWarehouseSource,
        "contrast_stats_for_relations",
        _no_observation_read,
    )
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    try:
        _load_window_tables(con, units)
        path = _write_definitions(tmp_path, _window_definitions(units, independence=independence))
        with pytest.raises(CodedError) as raised:
            experiment, reader = _load(path, con)
            try:
                view_readout(experiment, reader)
            finally:
                reader.close()
    finally:
        con.disconnect()
    assert (raised.value.code, raised.value.context["reason"]) == (
        "source.frame.switchback.schedule",
        "insufficient_windows_per_arm",
    )


def test_warehouse_unit_with_one_control_window_matches_frame_route(tmp_path):
    units = {"a": A6, "b": B_ONE}
    frame = _run_window_frame(units)["orders"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rows = _warehouse_rows(tmp_path, units, independence="unit_cycle")
    warehouse = rows["orders"]
    assert (warehouse.estimate.value, warehouse.standard_error, warehouse.dof) == pytest.approx(
        (frame.estimate.value, frame.standard_error, frame.dof), rel=1e-12
    )
    assert warehouse.excluded_units == frame.excluded_units == 1
    excluded = [
        item.message
        for item in caught
        if getattr(item.message, "code", None) == "readouts.switchback.excluded_units"
    ]
    assert [getattr(message, "context", None) for message in excluded] == [
        {"excluded_units": 1, "units": 2}
    ]


def test_warehouse_window_two_primaries_keep_their_own_decisions(tmp_path):
    rows = _warehouse_rows(
        tmp_path,
        {"a": A6, "b": B6},
        independence="unit_cycle",
        metrics=[_CONVERSION, _RATIO],
        primary=["orders", "ratio_orders"],
    )
    for name in ("orders", "ratio_orders"):
        assert rows[name].estimate is not None
        assert rows[name].alpha == pytest.approx(0.025)  # 0.05 split across the two primaries
        assert rows[name].role == "primary"
        assert row_multiplicity_status(rows[name]) == "declared_plan"


def test_warehouse_window_two_primaries_one_failing_keeps_each_decision(tmp_path):
    units = {"a": (B6[0], (10, 0, 7, 0, 8, 8)), "b": (B6[0], (6, 8, 9, 5, 4, 6))}
    metrics = [_CONVERSION, _REVENUE]
    primary = ["orders", "revenue"]
    healthy_dir = tmp_path / "healthy"
    failing_dir = tmp_path / "failing"
    healthy_dir.mkdir()
    failing_dir.mkdir()
    healthy = _warehouse_rows(
        healthy_dir, units, independence="shared_block", metrics=metrics, primary=primary
    )
    failing = _warehouse_rows(
        failing_dir,
        units,
        independence="shared_block",
        metrics=metrics,
        primary=primary,
        unobserved_revenue_windows=(("a", 1),),
    )
    assert healthy["orders"].estimate is not None
    assert (
        failing["orders"].estimate.value,
        failing["orders"].standard_error,
        failing["orders"].dof,
    ) == pytest.approx(
        (healthy["orders"].estimate.value, healthy["orders"].standard_error, healthy["orders"].dof),
        rel=1e-12,
    )
    assert (failing["orders"].treated_windows, failing["orders"].control_windows) == (
        healthy["orders"].treated_windows,
        healthy["orders"].control_windows,
    )
    assert failing["revenue"].estimate is None
    assert failing["revenue"].failure_context["reason"] == "unobserved_response"
    for name in primary:
        assert failing[name].role == "primary"
        assert failing[name].alpha == pytest.approx(0.025)  # 0.05 split across both primaries
        assert row_multiplicity_status(failing[name]) == "declared_plan"


_SEVERAL_ARM_LAW = {"probability_treated": {"B": 0.2, "C": 0.3}}

# Interaction -> the warehouse fields that request it. Codes come from the matrix record.
_WINDOW_LAW_REQUESTS: dict[str, dict[str, Any]] = {
    "cuped_without_forecasts": {"primary": _ADJUSTED_PRIMARY},
    "clustering": {"cluster": "randomization_id"},
    "sequential": {"inference": {"kind": "always_valid"}},
    "winsorization": {"winsorization": {"upper_value": 10}},
    "breakouts": {"breakouts": [{"property": "region"}]},
    "multiplicity_policy": {"q": 0.05},
    "contrast_references": {
        "contrast_references": {"orders": {"kind": "unit_cycle_residual_variance_v1"}}
    },
    "several_arms_per_arm_law": {"sequence": _SEVERAL_ARM_LAW},
    "several_arms_ratio": {
        "sequence": _SEVERAL_ARM_LAW,
        "metrics": [_RATIO],
        "primary": "ratio_orders",
    },
    "several_arms_forecast_adjusted": {
        "sequence": _SEVERAL_ARM_LAW,
        "forecasts": "analytics.forecasts",
        "primary": _ADJUSTED_PRIMARY,
    },
    "several_arms_shared_block": {
        "sequence": {
            "probability_treated": {"B": 0.2, "C": 0.2},
            "independence_unit": "shared_block",
        }
    },
    "several_arms_planning": {"sequence": _SEVERAL_ARM_LAW},
}


def _request_window_law_interaction(definitions: Any, interaction: str) -> None:
    """Add the warehouse fields that request *interaction* to the window-law declaration."""
    experiment = definitions["experiments"][0]
    for field, value in _WINDOW_LAW_REQUESTS[interaction].items():
        if field == "winsorization":
            definitions["metrics"][0][field] = value
        elif field == "metrics":
            definitions[field] = value
        elif field in ("inference", "q", "primary"):
            experiment["plan"][field] = value
        elif field in ("contrast_references", "forecasts"):
            experiment["design"][field] = value
        elif field == "sequence":
            experiment["design"]["assignment"]["sequence"].update(value)
        else:
            experiment[field] = value


def test_warehouse_window_law_refusal_requests_match_the_record():
    refusing = {
        name
        for name, interaction in WINDOW_LAW_SWITCHBACK_INTERACTIONS.items()
        if interaction.warehouse.code is not None
    }
    assert set(_WINDOW_LAW_REQUESTS) == refusing


@pytest.mark.parametrize("interaction", sorted(_WINDOW_LAW_REQUESTS))
def test_warehouse_window_law_interactions_refuse(tmp_path, interaction):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    try:
        _load_window_tables(con, {"a": A6, "b": B6})
        definitions: Any = _window_definitions({"a": A6, "b": B6}, independence="unit_cycle")
        _request_window_law_interaction(definitions, interaction)
        path = _write_definitions(tmp_path, definitions)
        with pytest.raises(CodedError) as raised:
            experiment_obj, reader = _load(path, con)
            try:
                view_readout(experiment_obj, reader)
            finally:
                reader.close()
    finally:
        con.disconnect()
    assert raised.value.code == WINDOW_LAW_SWITCHBACK_INTERACTIONS[interaction].warehouse.code
    if interaction == "contrast_references":
        assert raised.value.context["reason"] == "window_law_reference"


def test_warehouse_shared_block_invalid_allocation_refuses_at_load(tmp_path):
    ibis = pytest.importorskip("ibis")
    units = {"a": A6, "b": S6}
    con = ibis.duckdb.connect()
    try:
        _load_window_tables(con, units)
        con.raw_sql(
            "UPDATE analytics.assignments SET arm = 'third' "
            "WHERE store_id = 'a' AND cycle = 0 AND period = 0"
        )
        con.raw_sql("DROP TABLE analytics.absent_outcomes")
        path = _write_definitions(
            tmp_path, _window_definitions(units, independence="shared_block", omit_allocation=True)
        )
        with pytest.raises(CodedError) as raised:
            _load(path, con)
    finally:
        con.disconnect()
    assert raised.value.code == "source.frame.switchback.identification"
    assert raised.value.context["reason"] == "invalid_allocation"
    _assert_window_expected_weights(raised.value.context)


@pytest.mark.parametrize("interaction", ["sequential", "winsorization"])
def test_window_law_plan_refusal_precedes_schedule_identification(tmp_path, interaction):
    ibis = pytest.importorskip("ibis")
    units = {"a": A6, "b": B6}
    con = ibis.duckdb.connect()
    try:
        _load_window_tables(con, units)
        con.raw_sql(
            "UPDATE analytics.assignments SET arm = 'third' "
            "WHERE store_id = 'a' AND cycle = 0 AND period = 0"
        )
        con.raw_sql("DROP TABLE analytics.absent_outcomes")
        definitions: Any = _window_definitions(
            units, independence="unit_cycle", omit_allocation=True
        )
        _request_window_law_interaction(definitions, interaction)
        path = _write_definitions(tmp_path, definitions)
        with pytest.raises(CodedError) as raised:
            experiment, reader = _load(path, con)
            try:
                view_readout(experiment, reader)
            finally:
                reader.close()
    finally:
        con.disconnect()
    assert raised.value.code == WINDOW_LAW_SWITCHBACK_INTERACTIONS[interaction].warehouse.code


def _warehouse_envelope_allocation(tmp_path, units, *, probability: float):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    try:
        _load_window_tables(con, units)
        definitions = _window_definitions(
            units, independence="unit_cycle", probability=probability, omit_allocation=True
        )
        experiment, reader = _load(_write_definitions(tmp_path, definitions), con)
        try:
            envelope = binding_for(experiment, reader).source.context.study.identification
            return envelope.allocation
        finally:
            reader.close()
    finally:
        con.disconnect()


@pytest.mark.parametrize("probability", [0.3, 0.8])
def test_warehouse_window_derives_omitted_allocation(tmp_path, probability):
    units = {"a": A6, "b": B6}
    explicit_allocation = {"control": 1 - probability, "treatment": probability}
    derived = _warehouse_rows(
        tmp_path, units, independence="unit_cycle", probability=probability, omit_allocation=True
    )["orders"]
    explicit = _warehouse_rows(
        tmp_path,
        units,
        independence="unit_cycle",
        probability=probability,
        allocation=explicit_allocation,
    )["orders"]
    assert derived.estimate.value == pytest.approx(explicit.estimate.value, rel=1e-12)
    frame_experiment, frame_resolver = _frame_experiment(units, probability=probability)
    frame_envelope = binding_for(frame_experiment, frame_resolver).source.context.study
    warehouse_allocation = _warehouse_envelope_allocation(tmp_path, units, probability=probability)
    assert warehouse_allocation == frame_envelope.identification.allocation == explicit_allocation


def test_window_reducer_keeps_conversion_and_ratio_over_one_column_apart():
    from increment.estimation.contrast import WindowContrastStats
    from increment.estimation.switchback_windows import series_moments
    from increment.frame import MetricSpec
    from increment.semantics.assignment import BernoulliWindowOrder, SwitchbackWindow
    from increment.switchback import (
        RetainedPeriodSummaries,
        window_contrast_stats,
    )

    sequence = BernoulliWindowOrder(probability_treated=0.5, independence_unit="unit_cycle")
    units = ("a", "b")
    cycles = (0, 1, 2, 3)
    keys = tuple((unit, cycle, 0) for unit in units for cycle in cycles)
    arms = tuple(
        "treatment" if (unit_index + cycle) % 2 == 0 else "control"
        for unit_index in range(len(units))
        for cycle in cycles
    )
    conversions = [1, 0, 1, 1, 0, 1, 1, 0]
    numerators = [3.0, 0.0, 5.0, 2.0, 1.0, 4.0, 0.0, 2.0]
    denominators = [1.0, 2.0, 1.0, 2.0, 2.0, 1.0, 2.0, 1.0]
    summaries = RetainedPeriodSummaries(
        units=units,
        cycles=cycles,
        periods_per_cycle=1,
        keys=keys,
        arms=arms,
        control_group="control",
        treatment_group="treatment",
        values={"sales": conversions},
        window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        column_totals={"sales": numerators, "visits": denominators},
    )
    metadata = {
        "probability_ct": None,
        "randomization_law": "bernoulli_window",
        "independence_grain": "unit_cycle",
        "carryover_order": 0,
        "observation_steps": 1,
        "retained_steps": 1,
        "control_group": "control",
        "treatment_group": "treatment",
        "n_units": len(units),
        "n_cycles": len(keys),
        "periods_per_cycle": 1,
        "treatment_probability": 0.5,
    }
    conversion = MetricSpec(name="sales", type="conversion")
    ratio = MetricSpec(name="rate", type="ratio", numerator="sales", denominator="visits")

    combined = window_contrast_stats(
        summaries, (conversion, ratio), sequence, metadata, {}, summaries.column_totals
    )

    def series(stats):
        assert isinstance(stats, WindowContrastStats)
        return stats.series

    def per_unit(values):
        width = len(cycles)
        return [values[u * width : (u + 1) * width] for u in range(len(units))]

    treated = [[arm == "treatment" for arm in unit] for unit in per_unit(arms)]
    assert series(combined["sales"]) == tuple(
        series_moments(arm, ys) for arm, ys in zip(treated, per_unit(conversions), strict=True)
    )
    assert series(combined["rate"]) == tuple(
        series_moments(arm, ys, ds)
        for arm, ys, ds in zip(treated, per_unit(numerators), per_unit(denominators), strict=True)
    )


_OMITTED_METRICS: dict[str, dict[str, Any]] = {
    "orders": {},
    "orders_per_session": {"metrics": [_RATIO], "primary": "ratio_orders"},
    "orders_adj": {"forecasts": True, "primary": _ADJUSTED_PRIMARY},
}
_METRIC_KEY = {"orders": "orders", "orders_per_session": "ratio_orders", "orders_adj": "orders"}


def _units_for(metric, independence):
    if independence == "unit_cycle":
        return {"a": A6, "b": B6}
    # A shared schedule is one series, and forecast adjustment then needs three windows per arm.
    return (
        {"a": B6, "b": (B6[0], (6, 8, 9, 5, 4, 6))}
        if metric == "orders_adj"
        else {"a": A6, "b": S6}
    )


def _omitted_row(tmp_path, units, *, independence, metric, columns, missing_roles=()):
    options = _OMITTED_METRICS[metric]
    rows = _warehouse_rows(
        tmp_path,
        units,
        independence=independence,
        columns=columns,
        missing_roles=missing_roles,
        **options,
    )
    row = rows[_METRIC_KEY[metric]]
    return (row.estimate.value, row.standard_error, row.dof)


@pytest.mark.parametrize("independence", ["unit_cycle", "shared_block"])
@pytest.mark.parametrize("metric", ["orders", "orders_per_session", "orders_adj"])
def test_warehouse_without_period_equals_constant_zero_period(tmp_path, independence, metric):
    units = _units_for(metric, independence)
    without = _omitted_row(
        tmp_path,
        units,
        independence=independence,
        metric=metric,
        columns={**_COLUMNS, "period": None},
        missing_roles=("period",),
    )
    zero = _omitted_row(tmp_path, units, independence=independence, metric=metric, columns=_COLUMNS)
    assert without == zero


@pytest.mark.parametrize("independence", ["unit_cycle", "shared_block"])
@pytest.mark.parametrize("metric", ["orders", "orders_per_session", "orders_adj"])
def test_warehouse_without_period_or_step_equals_constant_zero_columns(
    tmp_path, independence, metric
):
    units = _units_for(metric, independence)
    without = _omitted_row(
        tmp_path,
        units,
        independence=independence,
        metric=metric,
        columns={**_COLUMNS, "period": None, "step": None},
        missing_roles=("period", "step"),
    )
    zero = _omitted_row(tmp_path, units, independence=independence, metric=metric, columns=_COLUMNS)
    assert without == zero


def test_window_law_omitted_period_keeps_the_default_column(tmp_path):
    from increment.errors import CodedError

    columns = {key: value for key, value in _COLUMNS.items() if key != "period"}
    with pytest.raises(CodedError) as caught:
        _warehouse_rows(
            tmp_path,
            {"a": A6, "b": B6},
            independence="unit_cycle",
            columns=columns,
            missing_roles=("period",),
        )
    assert (caught.value.code, caught.value.context["reason"]) == (
        "source.frame.switchback.columns",
        "missing_columns",
    )


def test_null_period_does_not_stand_in_for_a_declared_group_column(tmp_path):
    from increment.errors import CodedError

    columns = {**_COLUMNS, "period": None, "group": "period"}
    with pytest.raises(CodedError) as caught:
        _warehouse_rows(
            tmp_path,
            {"a": A6, "b": B6},
            independence="unit_cycle",
            columns=columns,
            missing_roles=("period",),
        )
    assert (caught.value.code, caught.value.context["reason"]) == (
        "source.frame.switchback.columns",
        "missing_columns",
    )


def test_null_period_does_not_stand_in_for_a_forecast_column(tmp_path):
    from increment.errors import CodedError

    primary = {
        "metric": "orders",
        "decision_method": {
            "name": "cuped",
            "variance_reduction": "cuped",
            "covariates": [{"name": "period", "kind": "continuous", "missing": "refuse"}],
        },
    }
    with pytest.raises(CodedError) as caught:
        _warehouse_rows(
            tmp_path,
            {"b": B6},
            independence="unit_cycle",
            forecasts=True,
            primary=primary,
            columns={**_COLUMNS, "period": None},
            missing_roles=("period",),
        )
    assert (caught.value.code, caught.value.context["reason"]) == (
        "source.frame.switchback.metric",
        "forecast_columns",
    )


def test_warehouse_several_arm_window_law_refuses_before_reading(tmp_path):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    try:
        definitions: Any = _window_definitions({"a": A6, "b": B6}, independence="unit_cycle")
        sequence = definitions["experiments"][0]["design"]["assignment"]["sequence"]
        sequence["probability_treated"] = {"B": 0.2, "C": 0.3}
        path = _write_definitions(tmp_path, definitions)
        with pytest.raises(CodedError) as raised:
            _load(path, con)
        assert con.raw_sql("SELECT table_name FROM duckdb_tables()").fetchall() == []
    finally:
        con.disconnect()
    assert raised.value.code == "source.frame.switchback.assignment"
    assert raised.value.context["reason"] == "per_arm_probabilities"
    assert "from_switchback_frame" in str(raised.value.context["route"])


def test_warehouse_several_arm_shared_block_refuses_before_reading(tmp_path):
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    try:
        definitions: Any = _window_definitions({"a": A6, "b": B6}, independence="shared_block")
        sequence = definitions["experiments"][0]["design"]["assignment"]["sequence"]
        sequence["probability_treated"] = {"B": 0.2, "C": 0.2}
        path = _write_definitions(tmp_path, definitions)
        with pytest.raises(CodedError) as raised:
            _load(path, con)
    finally:
        con.disconnect()
    assert raised.value.code == "source.frame.switchback.assignment"
    assert raised.value.context["reason"] == "per_arm_probabilities"


def test_runnable_reports_several_arm_window_law_like_the_build(tmp_path):
    import json

    ibis = pytest.importorskip("ibis")
    from increment import Experiment
    from increment.kernel.resolver import runnable

    per_arm = {"B": 0.2, "C": 0.3}
    con = ibis.duckdb.connect()
    try:
        definitions = _window_definitions({"a": A6, "b": B6}, independence="unit_cycle")
        experiment, reader = _load(_write_definitions(tmp_path, definitions), con)
        reader.close()
        saved = json.loads(experiment.to_json())
        saved["design"]["assignment"]["sequence"]["probability_treated"] = per_arm
        saved["analysis_context"]["context"]["study"]["assignment"]["sequence"][
            "probability_treated"
        ] = per_arm
        edited = Experiment.from_json(json.dumps(saved))
        preflight = runnable(edited, "orders")["switchback.contrast"].static_refusals
    finally:
        con.disconnect()
    assert [(refusal.code, refusal.context["reason"]) for refusal in preflight] == [
        ("source.frame.switchback.assignment", "per_arm_probabilities")
    ]
    assert preflight[0].context["probability_treated"] == per_arm
