"""Dataframe and warehouse switchback routes report the same percent-lift fields."""

from __future__ import annotations

import warnings
from typing import Any, Literal

import pytest

from increment.errors import CodedError, IncrementWarning
from tests._switchback_lift_agreement import assert_lift_agrees
from tests.parity_harness.matrix import SWITCHBACK_PERCENT_LIFT
from tests.test_switchback_window_frame import A6, B6, S6

pytestmark = pytest.mark.integration

_LAWS = ("independent", "shared", "fixed_count_unit", "fixed_count_shared")
_METRIC_TYPES: tuple[Literal["mean", "conversion"], ...] = ("mean", "conversion")

# Units, cycles and periods per cycle for each assignment law.
_SHAPE: dict[str, tuple[tuple[str, ...], int, int]] = {
    "independent": (("a", "b", "c", "d"), 3, 2),
    "shared": (("a", "b", "c"), 4, 2),
    "fixed_count_unit": (("a", "b", "c"), 2, 3),
    "fixed_count_shared": (("a", "b", "c"), 3, 3),
    "window_unit_cycle": (("a", "b"), 6, 1),
    "window_shared_block": (("a", "b"), 6, 1),
}
_SHARED_TREATED = (1, 0, 0, 1)
_DECLARED_SEQUENCE: dict[str, dict[str, object]] = {
    "independent": {"scheme": "independent_bernoulli_order", "probability_ct": 0.5},
    "shared": {"scheme": "shared_schedule", "probability_ct": 0.5},
    "fixed_count_unit": {
        "scheme": "fixed_count",
        "treated_periods": 1,
        "independence_unit": "unit_cycle",
    },
    "fixed_count_shared": {
        "scheme": "fixed_count",
        "treated_periods": 1,
        "independence_unit": "shared_block",
    },
    "window_unit_cycle": {
        "scheme": "bernoulli_window",
        "probability_treated": 0.5,
        "independence_unit": "unit_cycle",
    },
    "window_shared_block": {
        "scheme": "bernoulli_window",
        "probability_treated": 0.5,
        "independence_unit": "shared_block",
    },
}


def _treated_period(law: str, unit_index: int, cycle: int) -> int:
    if law == "independent":
        # Both orders CT and TC are realized across units and cycles.
        return 1 if (unit_index + cycle) % 2 == 0 else 0
    if law == "shared":
        return _SHARED_TREATED[cycle]
    if law == "fixed_count_unit":
        return (unit_index + cycle) % 3
    return cycle % 3


def _value(metric_type: str, unit_index: int, cycle: int, period: int, treated: bool) -> int:
    if metric_type == "mean":
        return 10 + 2 * unit_index + cycle + period + (4 if treated else 0)
    return int((2 * unit_index + 4 * cycle + 3 * period + (2 if treated else 0) + 3) % 5 < 3)


def _rows(law: str, metric_type: str) -> list[dict[str, Any]]:
    units, cycles, periods = _SHAPE[law]
    rows: list[dict[str, Any]] = []
    for unit_index, unit in enumerate(units):
        for cycle in range(cycles):
            treated = _treated_period(law, unit_index, cycle)
            for period in range(periods):
                is_treated = period == treated
                rows.append(
                    {
                        "store": unit,
                        "cycle": cycle,
                        "period": period,
                        "step": 0,
                        "arm": "treatment" if is_treated else "control",
                        "purchase": _value(metric_type, unit_index, cycle, period, is_treated),
                        "session": 1 + unit_index + period,
                    }
                )
    return rows


def _fixed_count_hand_rows() -> list[dict[str, Any]]:
    """K = 3, m = 1, unit-cycle, one cycle: a (T12, C10, C11), b (C8, T9, C7), c (C6, C8, T10)."""
    table = {
        "a": (("treatment", 12), ("control", 10), ("control", 11)),
        "b": (("control", 8), ("treatment", 9), ("control", 7)),
        "c": (("control", 6), ("control", 8), ("treatment", 10)),
    }
    return [
        {
            "store": unit,
            "cycle": 0,
            "period": period,
            "step": 0,
            "arm": arm,
            "purchase": value,
            "session": 1,
        }
        for unit, cells in table.items()
        for period, (arm, value) in enumerate(cells)
    ]


def _net_revenue_rows() -> list[dict[str, Any]]:
    """Every control total is negative, so the control mean is not positive."""
    return [{**row, "purchase": -row["purchase"]} for row in _rows("independent", "mean")]


def _no_control_events_rows() -> list[dict[str, Any]]:
    """Control never converts, so the control conversion rate is zero."""
    return [
        {**row, "purchase": 0 if row["arm"] == "control" else row["purchase"]}
        for row in _rows("shared", "conversion")
    ]


def _window_rows(independence: str, metric_type: str) -> list[dict[str, Any]]:
    """Two stores over six one-window cycles from the window-law fixtures.

    unit_cycle uses A6 and B6 (distinct orders). shared_block uses A6 and S6, which share one
    order, so the roster mean is the window series. Conversion marks a window when its outcome
    mod 4 is 0 or 1, which keeps both arms mixed.
    """
    series = {"a": A6, "b": B6} if independence == "unit_cycle" else {"a": A6, "b": S6}
    rows: list[dict[str, Any]] = []
    for unit, (arms, outcomes) in series.items():
        for cycle, (treated, y) in enumerate(zip(arms, outcomes, strict=True)):
            rows.append(
                {
                    "store": unit,
                    "cycle": cycle,
                    "period": 0,
                    "step": 0,
                    "arm": "treatment" if treated else "control",
                    "purchase": y if metric_type == "mean" else int(y % 4 < 2),
                    "session": 1,
                }
            )
    return rows


def _create_tables(con: Any, rows: list[dict[str, Any]]) -> None:
    units = list(dict.fromkeys(row["store"] for row in rows))
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES " + ", ".join(f"('{u}')" for u in units))
    con.raw_sql(
        "CREATE TABLE analytics.assignments (store VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    assignments = ", ".join(
        f"('{row['store']}', {row['cycle']}, {row['period']}, '{row['arm']}')" for row in rows
    )
    con.raw_sql(f"INSERT INTO analytics.assignments VALUES {assignments}")
    con.raw_sql(
        "CREATE TABLE analytics.absent_outcomes "
        "(store VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, purchase BIGINT, "
        "session BIGINT)"
    )
    observations = ", ".join(
        f"('{row['store']}', {row['cycle']}, {row['period']}, 0, {row['purchase']}, "
        f"{row['session']})"
        for row in rows
    )
    con.raw_sql(f"INSERT INTO analytics.absent_outcomes VALUES {observations}")


def _definitions(
    law: str,
    metric_type: str,
    rows: list[dict[str, Any]],
    primary: Any,
    design_extra: dict[str, Any] | None = None,
) -> dict:
    periods_per_cycle = _SHAPE[law][2]
    allocation = (
        {"control": 2 / 3, "treatment": 1 / 3}
        if law.startswith("fixed_count")
        else {"control": 0.5, "treatment": 0.5}
    )
    metrics_by_type: dict[str, dict[str, Any]] = {
        "mean": {
            "type": "mean",
            "name": "orders",
            "entity": "store_id",
            "fact": "purchase",
            "aggregation": "sum",
        },
        "conversion": {
            "type": "conversion",
            "name": "orders",
            "entity": "store_id",
            "fact": "purchase",
        },
        "ratio": {
            "type": "ratio",
            "name": "orders",
            "entity": "store_id",
            "numerator": {"fact": "purchase", "aggregation": "sum"},
            "denominator": {"fact": "session", "aggregation": "sum"},
        },
    }
    metric = metrics_by_type[metric_type]
    definitions: dict[str, Any] = {
        "dialect": "duckdb",
        "fact_sources": [
            {
                "name": "events",
                "sql": "SELECT * FROM absent_outcomes",
                "timestamp_column": "event_at",
                "entities": ["store_id"],
                "facts": [
                    {"name": "exposure", "column": None},
                    {"name": "purchase", "column": "purchase"},
                    {"name": "session", "column": "session"},
                ],
            }
        ],
        "exposures": [{"name": "assignment", "fact": "exposure"}],
        "metrics": [metric],
        "experiments": [
            {
                "name": "exp",
                "exposure": "assignment",
                "unit": "store_id",
                "start": "2026-01-01",
                "end": "2026-01-07",
                "control_group": "control",
                "allocation": allocation,
                "plan": {"primary": primary or "orders"},
                "design": {
                    "mechanism": "switchback",
                    "assignment": {
                        "periods_per_cycle": periods_per_cycle,
                        "sequence": _DECLARED_SEQUENCE[law],
                        "window": {"washout_steps": 0, "observation_steps": 1},
                    },
                    "cycles": 1 + max(row["cycle"] for row in rows),
                    "roster": "analytics.roster",
                    "schedule": "analytics.assignments",
                    "observations": "analytics.absent_outcomes",
                    "columns": {
                        "unit": "store",
                        "cycle": "cycle",
                        "period": "period",
                        "step": "step",
                        "group": "arm",
                    },
                },
            }
        ],
    }
    definitions["experiments"][0]["design"].update(design_extra or {})
    return definitions


class _RunRefusal(Exception):
    """A CodedError raised while running a built experiment, not while loading its design."""

    def __init__(self, error: CodedError):
        super().__init__(error)
        self.error = error


def _readout(experiment: Any, reader: Any):
    """The first readout. A refusal raised while running is wrapped so the record test can tell
    it from a load-time refusal."""
    from increment import run

    try:
        return run(experiment, reader).readout()[0]
    except CodedError as err:
        raise _RunRefusal(err) from err


def _warehouse_result(
    tmp_path: Any,
    con: Any,
    law: str,
    metric_type: str,
    rows: list[dict[str, Any]],
    primary: Any = None,
    design_extra: dict[str, Any] | None = None,
):
    import yaml

    from increment.builders import from_definitions

    path = tmp_path / "definitions.yaml"
    path.write_text(yaml.safe_dump(_definitions(law, metric_type, rows, primary, design_extra)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IncrementWarning)
        experiment, reader = from_definitions(path, con, experiment_name="exp")
    try:
        return _readout(experiment, reader)
    finally:
        reader.close()


def _frame_result(
    law: str,
    metric_type: Literal["mean", "conversion", "ratio"],
    rows: list[dict[str, Any]],
    plan: Any = None,
    reference: Any = None,
    washout_steps: int = 0,
    burnout_steps: int = 0,
):
    import polars as pl

    from increment import MetricSpec, from_switchback_frame
    from increment.semantics.assignment import (
        BernoulliWindowOrder,
        FixedCountOrder,
        IndependentBernoulliOrder,
        SharedScheduleOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )
    from increment.semantics.design import Randomized
    from increment.semantics.unit_cycle import UnitCycleTApproximation

    sequence = {
        "independent": IndependentBernoulliOrder(probability_ct=0.5),
        "shared": SharedScheduleOrder(probability_ct=0.5),
        "fixed_count_unit": FixedCountOrder(treated_periods=1, independence_unit="unit_cycle"),
        "fixed_count_shared": FixedCountOrder(treated_periods=1, independence_unit="shared_block"),
        "window_unit_cycle": BernoulliWindowOrder(
            probability_treated=0.5, independence_unit="unit_cycle"
        ),
        "window_shared_block": BernoulliWindowOrder(
            probability_treated=0.5, independence_unit="shared_block"
        ),
    }[law]
    allocation = (
        {"control": 2 / 3, "treatment": 1 / 3}
        if law.startswith("fixed_count")
        else {"control": 0.5, "treatment": 0.5}
    )
    experiment, reader = from_switchback_frame(
        pl.DataFrame(rows),
        unit="store",
        cycle="cycle",
        period="period",
        step="step",
        group="arm",
        metrics=(
            MetricSpec(name="orders", type="ratio", numerator="purchase", denominator="session")
            if metric_type == "ratio"
            else MetricSpec(name="orders", type=metric_type, value_column="purchase"),
        ),
        identification=Randomized(control_group="control", allocation=allocation),
        assignment=SwitchbackAssignment(
            periods_per_cycle=_SHAPE[law][2],
            sequence=sequence,
            window=SwitchbackWindow(
                washout_steps=washout_steps, observation_steps=1, burnout_steps=burnout_steps
            ),
        ),
        contrast_references=(
            {"orders": reference if reference is not None else UnitCycleTApproximation()}
            if law == "independent" and metric_type != "ratio"
            else None
        ),
        plan=plan,
    )
    try:
        return _readout(experiment, reader)
    finally:
        reader.close()


def _both_routes(
    tmp_path: Any,
    *,
    law: str,
    metric_type: Literal["mean", "conversion"],
    rows: list[dict[str, Any]],
):
    """Return (warehouse, frame) ContrastResults for the same rows."""
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    try:
        _create_tables(con, rows)
        warehouse = _warehouse_result(tmp_path, con, law, metric_type, rows)
    finally:
        con.disconnect()
    frame = _frame_result(law, metric_type, rows)
    return warehouse, frame


def _route_result(
    tmp_path: Any,
    route: str,
    *,
    law: str,
    metric_type: Literal["mean", "conversion", "ratio"],
    rows: list[dict[str, Any]],
    reference: Any = None,
    design_extra: dict[str, Any] | None = None,
):
    """One route's ContrastResult. ``reference`` applies to the frame route and ``design_extra``
    to the warehouse route; a refusal propagates as the CodedError it raises."""
    if route == "frame":
        return _frame_result(law, metric_type, rows, reference=reference)
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    try:
        _create_tables(con, rows)
        return _warehouse_result(tmp_path, con, law, metric_type, rows, design_extra=design_extra)
    finally:
        con.disconnect()


@pytest.mark.parametrize("metric_type", _METRIC_TYPES)
@pytest.mark.parametrize("law", _LAWS)
def test_warehouse_and_frame_percent_lift_agree(tmp_path, law, metric_type):
    warehouse, frame = _both_routes(
        tmp_path, law=law, metric_type=metric_type, rows=_rows(law, metric_type)
    )
    assert warehouse.estimate == frame.estimate
    assert warehouse.mean_control == frame.mean_control
    assert warehouse.relative_unavailable_reason == frame.relative_unavailable_reason
    for result in (warehouse, frame):
        assert result.relative_unavailable_reason is None
        assert result.lift is not None
        assert result.lift.lb is not None and result.lift.ub is not None
    assert_lift_agrees(warehouse, frame)


@pytest.mark.filterwarnings("ignore:.*windows in the estimate")
@pytest.mark.parametrize("law", ["independent", "shared", "fixed_count_unit", "window_unit_cycle"])
def test_discarded_steps_leave_percent_lift_unchanged(law):
    rows = _window_rows("unit_cycle", "mean") if law.startswith("window") else _rows(law, "mean")
    # Step 1 is retained; washout and burn-out outcomes would scale both levels if kept.
    logged = [
        {**row, "step": step, "purchase": row["purchase"] * factor}
        for row in rows
        for step, factor in enumerate((100, 1, 1000))
    ]
    expected = _frame_result(law, "mean", rows)
    actual = _frame_result(law, "mean", logged, washout_steps=1, burnout_steps=1)
    assert expected.lift is not None
    assert (actual.mean_control, actual.lift) == (expected.mean_control, expected.lift)


def test_fixed_count_percent_lift_matches_hand_value(tmp_path):
    # K = 3, m = 1, units a, b, c, one cycle.
    # D = (1.5, 1.5, 3), Δ̂ = 2, μ̂_C = 25/3, θ̂ = 2 / (25/3) = 0.24.
    warehouse, frame = _both_routes(
        tmp_path, law="fixed_count_unit", metric_type="mean", rows=_fixed_count_hand_rows()
    )
    for result in (warehouse, frame):
        assert result.estimate.value == pytest.approx(2.0, rel=1e-15)
        assert result.mean_control == pytest.approx(25 / 3, rel=1e-15)
        assert result.lift.value == pytest.approx(0.24, rel=1e-15)


def test_negative_control_level_matches_across_routes(tmp_path):
    warehouse, frame = _both_routes(
        tmp_path, law="independent", metric_type="mean", rows=_net_revenue_rows()
    )
    for result in (warehouse, frame):
        assert result.mean_control < 0
        assert result.lift is None
        assert result.relative_unavailable_reason == "nonpositive_arm_mean"
    assert warehouse.mean_control == frame.mean_control
    assert warehouse.estimate == frame.estimate


def test_conversion_without_control_events_has_zero_denominator_on_both_routes(tmp_path):
    warehouse, frame = _both_routes(
        tmp_path, law="shared", metric_type="conversion", rows=_no_control_events_rows()
    )
    for result in (warehouse, frame):
        assert result.lift is None
        assert result.mean_control == 0.0
        assert result.relative_unavailable_reason == "zero_denominator"
    assert warehouse.estimate == frame.estimate


# Six-window fixtures leave the thin-arm and interval warnings on; their codes are asserted elsewhere.
@pytest.mark.filterwarnings(
    r"ignore:switchback.+ arm has \d+ windows:increment.errors.IncrementWarning"
)
@pytest.mark.filterwarnings("ignore:switchback.+estimate covers:increment.errors.IncrementWarning")
@pytest.mark.parametrize("independence", ["unit_cycle", "shared_block"])
@pytest.mark.parametrize("metric_type", _METRIC_TYPES)
def test_window_percent_lift_matches_across_routes(tmp_path, independence, metric_type):
    warehouse, frame = _both_routes(
        tmp_path,
        law=f"window_{independence}",
        metric_type=metric_type,
        rows=_window_rows(independence, metric_type),
    )
    for result in (warehouse, frame):
        assert result.relative_unavailable_reason is None
        assert result.lift is not None
    # Six windows of binary conversion can give a disconnected or unbounded relative set,
    # so bounds are required only for the mean fixtures; parity covers every case.
    if metric_type == "mean":
        for result in (warehouse, frame):
            assert result.lift.lb is not None and result.lift.ub is not None
    assert warehouse.mean_control == frame.mean_control
    assert warehouse.relative_confidence_set.geometry == frame.relative_confidence_set.geometry
    assert_lift_agrees(warehouse, frame)
    if (independence, metric_type) == ("unit_cycle", "mean"):
        # Hand values: mu_C = 13/2, theta = 5/13.
        assert warehouse.mean_control == pytest.approx(13 / 2, rel=1e-15)
        assert warehouse.lift.value == pytest.approx(5 / 13, rel=1e-15)
    if (independence, metric_type) == ("shared_block", "mean"):
        # Roster mean of the shared-block control windows (7, 6.5, 7, 6.5), so mu_C = 27/4.
        # Treated roster means (7.5, 10.5) give delta = 9/4 and theta = 1/3.
        assert warehouse.mean_control == pytest.approx(27 / 4, rel=1e-15)
        assert warehouse.lift.value == pytest.approx(1 / 3, rel=1e-15)


def _load_with_margin(tmp_path: Any, route: str, margin: float) -> CodedError:
    rows = _rows("independent", "mean")
    if route == "frame":
        from increment.semantics.models import AnalysisPlan, ExperimentMetric

        plan = AnalysisPlan(primary=ExperimentMetric(metric="orders", margin=margin))
        with pytest.raises(CodedError) as raised:
            _frame_result("independent", "mean", rows, plan=plan)
        return raised.value
    ibis = pytest.importorskip("ibis")
    con = ibis.duckdb.connect()
    try:
        _create_tables(con, rows)
        with pytest.raises(CodedError) as raised:
            _warehouse_result(
                tmp_path,
                con,
                "independent",
                "mean",
                rows,
                primary={"metric": "orders", "margin": margin},
            )
        return raised.value
    finally:
        con.disconnect()


@pytest.mark.parametrize("route", ("frame", "warehouse"))
def test_relative_margin_is_refused_on_both_routes(tmp_path, route):
    err = _load_with_margin(tmp_path, route, margin=0.05)
    assert (err.code, err.context["reason"]) == ("source.frame.switchback.plan", "relative_margin")


def _window_cuped(tmp_path: Any, route: str):
    """The CUPED-adjusted mean of one window series with its pre-assignment forecasts. One series
    keeps three treated and three control windows, the least forecast adjustment accepts."""
    from tests.test_switchback_warehouse_window import _ADJUSTED_PRIMARY, _warehouse_rows
    from tests.test_switchback_window_frame import _frame_experiment

    if route == "frame":
        experiment, reader = _frame_experiment(
            {"b": B6}, metrics=("orders_adj",), independence_unit="unit_cycle"
        )
        return _readout(experiment, reader)
    return _warehouse_rows(
        tmp_path, {"b": B6}, independence="unit_cycle", primary=_ADJUSTED_PRIMARY, forecasts=True
    )["orders"]


def _window_several_arms(tmp_path: Any, route: str):
    """The first of two arm comparisons of a coin flip, after checking the second's percent."""
    from tests.test_switchback_warehouse_window import _warehouse_rows
    from tests.test_switchback_window_frame import _labelled_units, _three_arm_rows

    if route == "warehouse":
        return _warehouse_rows(
            tmp_path, {"b": B6}, independence="unit_cycle", probability={"B": 0.3, "C": 0.3}
        )
    rows = _three_arm_rows(_labelled_units())
    second = rows[("C", "orders")]
    assert second.relative_unavailable_reason is None
    assert second.lift.lb is not None
    return rows[("B", "orders")]


def _several_arms(tmp_path: Any, route: str):
    """The first of two arm comparisons, after checking that both report percent lift."""
    from tests.analysis_factory import contrast_rows, view_readout
    from tests.parity_harness.matrix_cases import _three_arm_declaration, _three_arm_rows
    from tests.test_switchback_warehouse_declaration import (
        _MEAN_ORDERS,
        _THREE_ARM_ALLOCATION,
        _THREE_ARM_CYCLES,
        _bind,
        _create_outcome_table,
        _create_schedule_tables,
        _three_arm_frame,
    )

    rows = _three_arm_rows("A1", "unit_cycle", _THREE_ARM_CYCLES)
    con = None
    if route == "frame":
        experiment, reader = _three_arm_frame(
            rows, "A1", "unit_cycle", _THREE_ARM_CYCLES, _THREE_ARM_ALLOCATION
        )
    else:
        con = pytest.importorskip("ibis").duckdb.connect()
        _create_schedule_tables(con, rows)
        _create_outcome_table(con, rows)
        experiment, reader = _bind(
            tmp_path,
            con,
            _three_arm_declaration("A1", "unit_cycle", _THREE_ARM_CYCLES),
            metrics=[_MEAN_ORDERS],
            primary=["orders"],
            allocation=_THREE_ARM_ALLOCATION,
        )
    try:
        results = contrast_rows(view_readout(experiment, reader))
    finally:
        reader.close()
        if con is not None:
            con.disconnect()
    assert [result.treatment_group for result in results] == ["B", "C"]
    for result in results:
        assert result.estimate is not None and result.estimate.lb is not None
        assert result.lift is not None and result.lift.lb is not None
        assert result.mean_control is not None
        assert result.relative_unavailable_reason is None
    return results[0]


def _outcome(tmp_path: Any, key: str, route: str):
    """The outcome of one recorded percent-lift case on one route: a ContrastResult, or the
    CodedError the route raises."""
    from tests.estimation.test_unit_cycle_envelope import envelope
    from tests.test_switchback_warehouse_declaration import _cuped_routes

    try:
        if key in ("unadjusted_mean", "conversion"):
            metric_type = "mean" if key == "unadjusted_mean" else "conversion"
            law = "independent" if metric_type == "mean" else "shared"
            rows = _rows(law, metric_type)
            return _route_result(tmp_path, route, law=law, metric_type=metric_type, rows=rows)
        if key == "ratio":
            rows = _rows("independent", "mean")
            return _route_result(tmp_path, route, law="independent", metric_type="ratio", rows=rows)
        if key == "cuped":
            try:
                warehouse, frame = _cuped_routes(
                    tmp_path, law="shared_schedule", forecast_type="DOUBLE"
                )
            except CodedError as err:
                # CUPED is recorded as a returned row on both routes, so any refusal from the
                # build or the run is a mismatch with that record and is reported as request.
                raise _RunRefusal(err) from err
            return (warehouse if route == "warehouse" else frame)["orders_adj"]
        if key in ("window_mean", "window_conversion"):
            metric_type = "mean" if key == "window_mean" else "conversion"
            return _route_result(
                tmp_path,
                route,
                law="window_unit_cycle",
                metric_type=metric_type,
                rows=_window_rows("unit_cycle", metric_type),
            )
        if key == "window_ratio":
            return _route_result(
                tmp_path,
                route,
                law="window_unit_cycle",
                metric_type="ratio",
                rows=_window_rows("unit_cycle", "mean"),
            )
        if key == "window_cuped":
            return _window_cuped(tmp_path, route)
        if key == "several_arms":
            return _several_arms(tmp_path, route)
        if key == "window_several_arms":
            return _window_several_arms(tmp_path, route)
        if key == "contrast_references":
            return _route_result(
                tmp_path,
                route,
                law="independent",
                metric_type="mean",
                rows=_rows("independent", "mean"),
                reference=envelope(p=0.5, cycles=3, metric="orders"),
                design_extra={
                    "contrast_references": {"orders": {"kind": "unit_cycle_residual_variance_v1"}}
                },
            )
        if key == "relative_margin":
            return _load_with_margin(tmp_path, route, margin=0.05)
    except CodedError as err:
        return err
    raise KeyError(key)


def _run_case(tmp_path: Any, key: str, route: str) -> tuple[str, Any]:
    """(stage, outcome). The stage is "request" when the run refused or returned a result, and
    "declaration" when the route refused while loading the design."""
    try:
        outcome = _outcome(tmp_path, key, route)
    except _RunRefusal as err:
        return "request", err.error
    if isinstance(outcome, CodedError):
        return "declaration", outcome
    return "request", outcome


# The construction named in `relative_error_context` for each unsupported cell that reaches a row.
_UNSUPPORTED_CONSTRUCTION = {
    "ratio": "ratio",
    "cuped": "forecast_adjusted",
    "contrast_references": "variance_envelope",
    "window_ratio": "ratio",
    "window_cuped": "forecast_adjusted",
}


# Window fixtures are thin by design; their thin-arm and interval warnings are asserted elsewhere.
@pytest.mark.filterwarnings(
    r"ignore:switchback.+ arm has \d+ windows:increment.errors.IncrementWarning"
)
@pytest.mark.filterwarnings("ignore:switchback.+estimate covers:increment.errors.IncrementWarning")
@pytest.mark.parametrize("key", sorted(SWITCHBACK_PERCENT_LIFT))
@pytest.mark.parametrize("route", ("frame", "warehouse"))
def test_percent_lift_record_matches_measured_behaviour(tmp_path, key, route):
    interaction = SWITCHBACK_PERCENT_LIFT[key]
    verdict = interaction.warehouse if route == "warehouse" else interaction.frame
    assert verdict is not None
    stage, outcome = _run_case(tmp_path, key, route)
    assert verdict.stage == stage
    if verdict.status == "supported":
        assert outcome.relative_unavailable_reason is None
        assert outcome.lift.lb is not None
    elif isinstance(outcome, CodedError):
        assert outcome.code == verdict.code
    else:
        assert outcome.relative_error_code == verdict.code
        assert outcome.relative_unavailable_reason == "unsupported_construction"
        assert outcome.relative_error_context["construction"] == _UNSUPPORTED_CONSTRUCTION[key]
