"""DuckDB analyst journey for warehouse-backed switchback analysis."""

from __future__ import annotations

import warnings

import pytest

from increment.errors import CodedError, IncrementWarning

pytestmark = pytest.mark.integration


def _definitions(switchback: dict[str, object]) -> dict[str, object]:
    assignment = switchback.get("assignment")
    sequence = assignment.get("sequence") if isinstance(assignment, dict) else None
    fixed_count = isinstance(sequence, dict) and sequence.get("scheme") == "fixed_count"
    return {
        "dialect": "duckdb",
        "fact_sources": [
            {
                "name": "orders",
                "sql": """SELECT store_id,
                    CAST(floor(date_diff('hour', TIMESTAMP '2026-01-01 00:00:00', event_at) / 48) AS INTEGER) AS cycle,
                    CAST(floor(date_diff('hour', TIMESTAMP '2026-01-01 00:00:00', event_at) / 24) % 2 AS INTEGER) AS period,
                    CAST(0 AS INTEGER) AS step, CAST(count(*) AS BIGINT) AS order_count
                    FROM analytics.raw_orders
                    WHERE event_at >= TIMESTAMP '2026-01-01 00:00:00'
                      AND event_at < TIMESTAMP '2026-01-07 00:00:00'
                    GROUP BY store_id, cycle, period""",
                "timestamp_column": "event_at",
                "entities": ["store_id"],
                "facts": [
                    {"name": "exposure", "column": None},
                    {"name": "purchase", "column": "order_count"},
                ],
            }
        ],
        "exposures": [{"name": "assignment", "fact": "exposure"}],
        "metrics": [
            {
                "type": "mean",
                "name": "orders",
                "entity": "store_id",
                "fact": "purchase",
                "aggregation": "sum",
            }
        ],
        "experiments": [
            {
                "name": "orders-test",
                "exposure": "assignment",
                "unit": "store_id",
                "start": "2026-01-01",
                "end": "2026-01-06",
                "control_group": "control",
                "allocation": {"control": 2 / 3, "treatment": 1 / 3}
                if fixed_count
                else {"control": 0.5, "treatment": 0.5},
                "plan": {"primary": "orders"},
                "design": switchback,
            }
        ],
    }


def _switchback(*, roster: str = "analytics.roster", complete: bool = False):
    declaration: dict[str, object] = {
        "mechanism": "switchback",
        "assignment": {
            "sequence": {"scheme": "independent_bernoulli_order", "probability_ct": 0.5},
            "window": {"washout_steps": 0, "observation_steps": 1},
        },
        "cycles": 3,
        "roster": roster,
        "schedule": "analytics.assignments",
        "observations": "analytics.order_steps",
        "columns": {
            "unit": "store_id",
            "cycle": "cycle",
            "period": "period",
            "step": "step",
            "group": "arm",
        },
    }
    if complete:
        declaration["complete_event_metrics"] = ["orders"]
    return declaration


def _write_definitions(tmp_path, con, declaration, *, suffix=""):
    import yaml

    path = tmp_path / f"orders-definitions{suffix}.yaml"
    path.write_text(yaml.safe_dump(_definitions(declaration)))
    from increment.builders import from_definitions

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IncrementWarning)
        return from_definitions(path, con, experiment_name="orders-test")


def _schedule_and_orders(con, stores):
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store_id VARCHAR)")
    con.raw_sql(
        "INSERT INTO analytics.roster VALUES " + ", ".join(f"('{store}')" for store in stores)
    )
    con.raw_sql(
        "CREATE TABLE analytics.assignments "
        "(store_id VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    assignments = []
    orders = []
    for store_index, store in enumerate(stores):
        for cycle in range(3):
            for period in range(2):
                treated = (store_index + cycle) % 2 == period
                arm = "treatment" if treated else "control"
                assignments.append(f"('{store}', {cycle}, {period}, '{arm}')")
                # Half-open day-long steps: include events at each step's start.
                quantity = 1 + store_index + cycle + 2 * period + 3 * treated
                for order in range(quantity):
                    day = 2 * cycle + period
                    orders.append(
                        f"('{store}', TIMESTAMP '2026-01-01 00:00:00' "
                        f"+ INTERVAL '{day}' DAY + INTERVAL '{order}' HOUR)"
                    )
    con.raw_sql("INSERT INTO analytics.assignments VALUES " + ", ".join(assignments))
    con.raw_sql("CREATE TABLE analytics.raw_orders (store_id VARCHAR, event_at TIMESTAMP)")
    con.raw_sql("INSERT INTO analytics.raw_orders VALUES " + ", ".join(orders))
    con.raw_sql(
        "CREATE VIEW analytics.order_steps AS SELECT a.store_id, a.cycle, a.period, "
        "CAST(0 AS INTEGER) AS step, a.arm, CAST(count(o.event_at) AS BIGINT) AS purchase "
        "FROM analytics.assignments a LEFT JOIN analytics.raw_orders o "
        "ON o.store_id = a.store_id "
        "AND o.event_at >= TIMESTAMP '2026-01-01 00:00:00' + INTERVAL (a.cycle * 2 + a.period) DAY "
        "AND o.event_at < TIMESTAMP '2026-01-01 00:00:00' + INTERVAL (a.cycle * 2 + a.period + 1) DAY "
        "GROUP BY a.store_id, a.cycle, a.period, a.arm"
    )


def test_orders_journey_matches_dataframe_route(tmp_path):
    """Raw order timestamps are mapped to declared steps in admitted SQL before analysis."""
    ibis = pytest.importorskip("ibis")
    import polars as pl

    from increment import MetricSpec, from_switchback_frame, run
    from increment.estimation.contrast_results import ContrastResult
    from increment.semantics.assignment import (
        IndependentBernoulliOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )
    from increment.semantics.design import Randomized

    stores = ("s1", "s2", "s3", "s4")
    con = ibis.duckdb.connect()
    _schedule_and_orders(con, stores)
    experiment, reader = _write_definitions(tmp_path, con, _switchback())
    frame_rows = []
    for store_index, store in enumerate(stores):
        for cycle in range(3):
            for period in range(2):
                treated = (store_index + cycle) % 2 == period
                frame_rows.append(
                    {
                        "store_id": store,
                        "cycle": cycle,
                        "period": period,
                        "step": 0,
                        "arm": "treatment" if treated else "control",
                        "order_count": 1 + store_index + cycle + 2 * period + 3 * treated,
                    }
                )
    frame_experiment, frame_reader = from_switchback_frame(
        pl.DataFrame(frame_rows),
        unit="store_id",
        cycle="cycle",
        period="period",
        step="step",
        group="arm",
        metrics=(MetricSpec(name="orders", type="mean", value_column="order_count"),),
        identification=Randomized(
            control_group="control", allocation={"control": 0.5, "treatment": 0.5}
        ),
        assignment=SwitchbackAssignment(
            sequence=IndependentBernoulliOrder(probability_ct=0.5),
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        ),
    )
    try:
        warehouse_result = run(experiment, reader)
        frame_result = run(frame_experiment, frame_reader)
        warehouse_cell, frame_cell = warehouse_result.cells[0], frame_result.cells[0]
        assert warehouse_cell.summary is not None and frame_cell.summary is not None
        for field in ("point", "lower", "upper"):
            assert getattr(warehouse_cell.summary, field) == pytest.approx(
                getattr(frame_cell.summary, field)
            )
        warehouse_stats, frame_stats = warehouse_result.readout()[0], frame_result.readout()[0]
        assert isinstance(warehouse_stats, ContrastResult)
        assert isinstance(frame_stats, ContrastResult)
        for field in (
            "alternative",
            "preferred_direction",
            "residual_side",
            "residual_p_value",
            "inference",
            "reference",
            "decision_scope_complete",
            "n_units",
            "n_cycles",
        ):
            assert getattr(warehouse_stats, field) == getattr(frame_stats, field)
        assert warehouse_stats.n_cycles == 12
    finally:
        frame_reader.close()
        reader.close()
        con.disconnect()


def test_shared_block_roster_copy_does_not_gain_precision(tmp_path):
    """Copying members inside fixed shared blocks leaves the estimate and interval unchanged."""
    ibis = pytest.importorskip("ibis")
    import polars as pl

    from increment import (
        MetricSpec,
        SwitchbackObservationSchedule,
        from_switchback_frame,
        run,
    )
    from increment.semantics.assignment import (
        FixedCountOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )
    from increment.semantics.design import Randomized

    def evaluate(stores, suffix):
        con = ibis.duckdb.connect()
        con.raw_sql("CREATE SCHEMA analytics")
        con.raw_sql("CREATE TABLE analytics.roster (store_id VARCHAR)")
        con.raw_sql("INSERT INTO analytics.roster VALUES " + ", ".join(f"('{s}')" for s in stores))
        con.raw_sql(
            "CREATE TABLE analytics.assignments (store_id VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
        )
        con.raw_sql(
            "CREATE TABLE analytics.order_steps "
            "(store_id VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, arm VARCHAR, purchase BIGINT)"
        )
        con.raw_sql("CREATE TABLE analytics.raw_orders (store_id VARCHAR, event_at TIMESTAMP)")
        assignments, observations, frame_rows = [], [], []
        for index, store in enumerate(stores):
            for cycle in range(3):
                for period in range(3):
                    treated = period == cycle
                    arm = "treatment" if treated else "control"
                    value = 8 + index % 2 + cycle + 3 * treated
                    assignments.append(f"('{store}', {cycle}, {period}, '{arm}')")
                    observations.append(f"('{store}', {cycle}, {period}, 0, '{arm}', {value})")
                    frame_rows.append(
                        {
                            "store_id": store,
                            "cycle": cycle,
                            "period": period,
                            "step": 0,
                            "arm": arm,
                            "value": value,
                        }
                    )
        con.raw_sql("INSERT INTO analytics.assignments VALUES " + ", ".join(assignments))
        con.raw_sql("INSERT INTO analytics.order_steps VALUES " + ", ".join(observations))
        design = {
            **_switchback(),
            "assignment": {
                "periods_per_cycle": 3,
                "sequence": {
                    "scheme": "fixed_count",
                    "treated_periods": 1,
                    "independence_unit": "shared_block",
                },
                "window": {"washout_steps": 0, "observation_steps": 1},
            },
        }
        experiment, reader = _write_definitions(tmp_path, con, design, suffix=suffix)
        assignments_frame = pl.DataFrame(
            [
                {
                    "store_id": store,
                    "cycle": cycle,
                    "period": period,
                    "arm": "treatment" if period == cycle else "control",
                }
                for store in stores
                for cycle in range(3)
                for period in range(3)
            ]
        )
        schedule = SwitchbackObservationSchedule(
            assignments=assignments_frame,
            units=stores,
            cycles=3,
        )
        frame_experiment, frame_reader = from_switchback_frame(
            pl.DataFrame(frame_rows),
            unit="store_id",
            cycle="cycle",
            period="period",
            step="step",
            group="arm",
            metrics=(MetricSpec(name="orders", type="mean", value_column="value"),),
            identification=Randomized(
                control_group="control", allocation={"control": 2 / 3, "treatment": 1 / 3}
            ),
            assignment=SwitchbackAssignment(
                periods_per_cycle=3,
                sequence=FixedCountOrder(treated_periods=1, independence_unit="shared_block"),
                window=SwitchbackWindow(washout_steps=0, observation_steps=1),
            ),
            schedule=schedule,
        )
        try:
            result, frame_result = run(experiment, reader), run(frame_experiment, frame_reader)
            return result.cells[0].summary, frame_result.cells[0].summary
        finally:
            frame_reader.close()
            reader.close()
            con.disconnect()

    baseline, baseline_frame = evaluate(("s1", "s2"), "-baseline")
    copied, copied_frame = evaluate(("s1", "s2", "s3", "s4"), "-copied")
    for original, expanded in ((baseline, copied), (baseline_frame, copied_frame)):
        assert original is not None and expanded is not None
        assert expanded.point == pytest.approx(original.point)
        assert expanded.lower == pytest.approx(original.lower)
        assert expanded.upper == pytest.approx(original.upper)


def test_final_cycle_removed_without_orders_refuses_on_both_routes(tmp_path):
    """A declared horizon keeps a missing final assignment cycle detectable without responses."""
    ibis = pytest.importorskip("ibis")
    import polars as pl

    from increment import (
        MetricSpec,
        SwitchbackObservationSchedule,
        from_switchback_frame,
        run,
    )
    from increment.semantics.assignment import (
        IndependentBernoulliOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )
    from increment.semantics.design import Randomized

    con = ibis.duckdb.connect()
    con.raw_sql("CREATE SCHEMA analytics")
    con.raw_sql("CREATE TABLE analytics.roster (store_id VARCHAR)")
    con.raw_sql("INSERT INTO analytics.roster VALUES ('s1'), ('s2')")
    con.raw_sql(
        "CREATE TABLE analytics.assignments (store_id VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    con.raw_sql(
        "INSERT INTO analytics.assignments VALUES "
        "('s1', 0, 0, 'control'), ('s1', 0, 1, 'treatment'), "
        "('s2', 0, 0, 'treatment'), ('s2', 0, 1, 'control')"
    )
    con.raw_sql(
        "CREATE TABLE analytics.order_steps "
        "(store_id VARCHAR, cycle INTEGER, period INTEGER, step INTEGER, arm VARCHAR, purchase BIGINT)"
    )
    con.raw_sql("CREATE TABLE analytics.raw_orders (store_id VARCHAR, event_at TIMESTAMP)")
    declaration = _switchback()
    declaration["cycles"] = 2
    experiment, reader = _write_definitions(tmp_path, con, declaration)
    assignments = pl.DataFrame(
        [
            {"store_id": store, "cycle": 0, "period": period, "arm": arm}
            for store, arms in (("s1", ("control", "treatment")), ("s2", ("treatment", "control")))
            for period, arm in enumerate(arms)
        ]
    )
    with pytest.raises(CodedError) as frame_error:
        from_switchback_frame(
            pl.DataFrame(
                schema={
                    "store_id": pl.String,
                    "cycle": pl.Int64,
                    "period": pl.Int64,
                    "step": pl.Int64,
                    "arm": pl.String,
                    "value": pl.Int64,
                }
            ),
            unit="store_id",
            cycle="cycle",
            period="period",
            step="step",
            group="arm",
            metrics=(MetricSpec(name="orders", type="mean", value_column="value"),),
            identification=Randomized(
                control_group="control", allocation={"control": 0.5, "treatment": 0.5}
            ),
            assignment=SwitchbackAssignment(
                sequence=IndependentBernoulliOrder(probability_ct=0.5),
                window=SwitchbackWindow(washout_steps=0, observation_steps=1),
            ),
            schedule=SwitchbackObservationSchedule(
                assignments=assignments, units=("s1", "s2"), cycles=2
            ),
        )
    assert frame_error.value.code == "source.frame.switchback.assignment_unrecorded"
    try:
        with pytest.raises(CodedError) as raised:
            run(experiment, reader)
        assert raised.value.code == "source.frame.switchback.assignment_unrecorded"
        assert raised.value.context["cycle"] == 1
    finally:
        reader.close()
        con.disconnect()
