"""Per-window coin-flip switchbacks on the warehouse route: parity with the frame route and refusals."""

from __future__ import annotations

import math
from typing import Any

import pytest

from increment.errors import CodedError
from increment.semantics.assignment import SwitchbackWindow
from increment.workflows import health_check
from tests.analysis_factory import view_readout
from tests.test_switchback_warehouse_declaration import _definitions, _load, _switchback
from tests.test_switchback_window_frame import (
    A6,
    B6,
    S6,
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

_CONVERSION = {
    "type": "conversion",
    "name": "orders",
    "entity": "store_id",
    "fact": "purchase",
}
_RATIO = {
    "type": "ratio",
    "name": "ratio_orders",
    "entity": "store_id",
    "numerator": {"fact": "purchase", "aggregation": "sum"},
    "denominator": {"fact": "session", "aggregation": "sum"},
}


def _window_declaration(
    *, independence: str, cycles: int, probability: float = 0.5
) -> dict[str, object]:
    return _switchback(
        cycles=cycles,
        assignment={
            "sequence": {
                "scheme": "bernoulli_window",
                "probability_treated": probability,
                "independence_unit": independence,
            },
            "window": {"washout_steps": 0, "observation_steps": 1},
        },
        columns={
            "unit": "store_id",
            "cycle": "cycle",
            "period": "period",
            "step": "step",
            "group": "arm",
        },
    )


def _load_window_tables(con, units: dict[str, Any]) -> None:
    """Write the frame fixture's windows as warehouse tables: one assignment and one outcome each."""
    rows = list(_window_rows(units, window=_WINDOW))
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
            f"('{row['unit']}', {row['cycle']}, {row['period']}, '{row['group']}')" for row in rows
        )
    )
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        "(store_id VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, "
        "purchase BIGINT, session BIGINT)"
    )
    con.raw_sql(
        "INSERT INTO analytics.absent_outcomes VALUES "
        + ", ".join(
            f"('{row['unit']}', {row['cycle']}, {row['period']}, {row['step']}, "
            f"{int(row['orders'])}, {int(row['sessions'])})"
            for row in rows
        )
    )


def _window_definitions(
    units: dict[str, Any],
    *,
    independence: str,
    probability: float = 0.5,
    allocation: dict[str, float] | None = None,
    omit_allocation: bool = False,
    metrics: list[dict[str, Any]] | None = None,
    primary: Any = None,
) -> dict[str, Any]:
    definitions: dict[str, Any] = _definitions(
        switchback=_window_declaration(
            independence=independence,
            cycles=len(next(iter(units.values()))[0]),
            probability=probability,
        ),
        metrics=metrics,
        primary=primary,
        allocation=allocation,
    )
    if omit_allocation:
        definitions["experiments"][0].pop("allocation")
    return definitions


def _write_definitions(tmp_path, definitions: dict[str, Any]):
    import yaml

    path = tmp_path / "definitions.yaml"
    path.write_text(yaml.safe_dump(definitions))
    return path


def _warehouse_rows(
    tmp_path,
    units: dict[str, Any],
    *,
    independence: str,
    probability: float = 0.5,
    allocation: dict[str, float] | None = None,
    omit_allocation: bool = False,
    metrics: list[dict[str, Any]] | None = None,
    primary: Any = None,
) -> dict[str, Any]:
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    try:
        _load_window_tables(con, units)
        definitions = _window_definitions(
            units,
            independence=independence,
            probability=probability,
            allocation=allocation,
            omit_allocation=omit_allocation,
            metrics=metrics,
            primary=primary,
        )
        experiment, reader = _load(_write_definitions(tmp_path, definitions), con)
        try:
            return {row.metric: row for row in view_readout(experiment, reader)}
        finally:
            reader.close()
    finally:
        con.disconnect()


@pytest.mark.parametrize("independence", ["unit_cycle", "shared_block"])
def test_warehouse_window_law_matches_frame_route(tmp_path, independence):
    units = {"a": A6, "b": B6} if independence == "unit_cycle" else {"a": A6, "b": S6}
    warehouse = _warehouse_rows(tmp_path, units, independence=independence)["orders"]
    frame = _run_window_frame(units, independence_unit=independence)["orders"]
    observed = (warehouse.estimate.value, warehouse.standard_error, warehouse.dof)
    assert observed == pytest.approx(
        (frame.estimate.value, frame.standard_error, frame.dof), rel=1e-12
    )
    if independence == "unit_cycle":
        expected = (5 / 2, math.sqrt(17 / 24), 867 / 211)
    else:
        expected = (9 / 4, math.sqrt(109 / 48), 35643 / 34993)
    assert observed == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("independence", ["unit_cycle", "shared_block"])
def test_warehouse_window_counts_match_frame_route(tmp_path, independence):
    units = {"a": A6, "b": B6} if independence == "unit_cycle" else {"a": A6, "b": S6}
    warehouse = _warehouse_rows(tmp_path, units, independence=independence)["orders"]
    frame = _run_window_frame(units, independence_unit=independence)["orders"]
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


def test_warehouse_conversion_and_ratio_over_one_column_keep_values_apart(tmp_path):
    units = {"a": A6, "b": B6}
    together = _warehouse_rows(
        tmp_path,
        units,
        independence="unit_cycle",
        metrics=[_CONVERSION, _RATIO],
        primary=["orders", "ratio_orders"],
    )
    conversion = _warehouse_rows(tmp_path, units, independence="unit_cycle", metrics=[_CONVERSION])[
        "orders"
    ]
    ratio = _warehouse_rows(
        tmp_path,
        units,
        independence="unit_cycle",
        metrics=[_RATIO],
        primary="ratio_orders",
    )["ratio_orders"]
    assert together["orders"].estimate.value == pytest.approx(conversion.estimate.value, rel=1e-12)
    assert together["ratio_orders"].estimate.value == pytest.approx(ratio.estimate.value, rel=1e-12)
    assert together["orders"].estimate.value != pytest.approx(
        together["ratio_orders"].estimate.value
    )


def test_warehouse_window_health_reports_unavailable_without_raising(tmp_path):
    ibis = pytest.importorskip("ibis")
    units = {"a": A6, "b": B6}
    con = ibis.duckdb.connect()
    try:
        _load_window_tables(con, units)
        experiment, reader = _load(
            _write_definitions(tmp_path, _window_definitions(units, independence="unit_cycle")),
            con,
        )
        try:
            report = health_check(experiment, reader)
        finally:
            reader.close()
    finally:
        con.disconnect()
    (check,) = [
        check
        for check in report.checks
        if check.check == "assigned_allocation" and check.analysis_population == "assigned"
    ]
    assert check.availability == "unavailable"
    assert check.code == "integrity.switchback_window_capture"


def test_warehouse_window_health_does_not_read_observations(tmp_path):
    ibis = pytest.importorskip("ibis")
    units = {"a": A6, "b": B6}
    con = ibis.duckdb.connect()
    try:
        _load_window_tables(con, units)
        experiment, reader = _load(
            _write_definitions(tmp_path, _window_definitions(units, independence="unit_cycle")),
            con,
        )
        try:
            con.raw_sql("DROP TABLE analytics.absent_outcomes")
            report = health_check(experiment, reader)
        finally:
            reader.close()
    finally:
        con.disconnect()
    assert any(check.check == "assigned_allocation" for check in report.checks)


def test_warehouse_window_invalid_allocation_refuses_at_load(tmp_path):
    from increment._study import SWITCHBACK_IDENTIFICATION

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
    assert raised.value.code == SWITCHBACK_IDENTIFICATION.code
    assert raised.value.context["reason"] == "invalid_allocation"


def test_warehouse_window_refuses_when_schedule_has_no_treatment_arm(tmp_path):
    from increment._study import SWITCHBACK_IDENTIFICATION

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
    assert raised.value.code == SWITCHBACK_IDENTIFICATION.code
    assert raised.value.context["reason"] == "invalid_allocation"


@pytest.mark.parametrize("probability", [0.5, 0.8])
def test_warehouse_window_derives_omitted_allocation(tmp_path, probability):
    units = {"a": A6, "b": B6}
    derived = _warehouse_rows(
        tmp_path, units, independence="unit_cycle", probability=probability, omit_allocation=True
    )["orders"]
    explicit = _warehouse_rows(
        tmp_path,
        units,
        independence="unit_cycle",
        probability=probability,
        allocation={"control": 1 - probability, "treatment": probability},
    )["orders"]
    assert derived.estimate.value == pytest.approx(explicit.estimate.value, rel=1e-12)


def test_window_reducer_keeps_conversion_and_ratio_over_one_column_apart():
    from increment.estimation.contrast import WindowContrastStats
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
    conversion_only = window_contrast_stats(
        summaries, (conversion,), sequence, metadata, {}, summaries.column_totals
    )
    ratio_only = window_contrast_stats(
        summaries, (ratio,), sequence, metadata, {}, summaries.column_totals
    )

    def series(stats):
        assert isinstance(stats, WindowContrastStats)
        return stats.series

    assert series(combined["sales"]) == series(conversion_only["sales"])
    assert series(combined["rate"]) == series(ratio_only["rate"])
    assert series(combined["rate"]) != series(combined["sales"])
