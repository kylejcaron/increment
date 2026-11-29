"""DuckDB analyst journey for warehouse-backed switchback analysis."""

from __future__ import annotations

import warnings

import pytest

from increment.errors import IncrementWarning

pytestmark = pytest.mark.integration


def _definitions(switchback: dict[str, object]) -> dict[str, object]:
    assignment = switchback.get("assignment")
    sequence = assignment.get("sequence") if isinstance(assignment, dict) else None
    fixed_count = isinstance(sequence, dict) and sequence.get("scheme") == "fixed_count"
    return {
        "fact_sources": [
            {
                "name": "orders",
                "sql": "SELECT store_id, event_at, CAST(1 AS BIGINT) AS order_count FROM analytics.raw_orders",
                "timestamp_column": "event_at",
                "entities": ["store_id"],
                "facts": [
                    {"name": "exposure", "column": None},
                    {"name": "purchase", "column": "purchase"},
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
    """An analyst-written observations view maps raw order timestamps to declared steps; the warehouse route matches the dataframe route."""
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
                    value = 8 + index % 2 + cycle + (2 + cycle**2) * treated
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
            from increment.estimation.contrast_results import ContrastResult

            result, frame_result = run(experiment, reader), run(frame_experiment, frame_reader)
            warehouse_stats, frame_stats = result.readout()[0], frame_result.readout()[0]
            assert isinstance(warehouse_stats, ContrastResult)
            assert isinstance(frame_stats, ContrastResult)
            return (
                result.cells[0].summary,
                frame_result.cells[0].summary,
                warehouse_stats.n_blocks,
                frame_stats.n_blocks,
            )
        finally:
            frame_reader.close()
            reader.close()
            con.disconnect()

    baseline, baseline_frame, baseline_blocks, baseline_frame_blocks = evaluate(
        ("s1", "s2"), "-baseline"
    )
    copied, copied_frame, copied_blocks, copied_frame_blocks = evaluate(
        ("s1", "s2", "s3", "s4"), "-copied"
    )
    for original, expanded, blocks, copied_count in (
        (baseline, copied, baseline_blocks, copied_blocks),
        (baseline_frame, copied_frame, baseline_frame_blocks, copied_frame_blocks),
    ):
        assert original is not None and expanded is not None
        assert original.point == pytest.approx(11 / 3)
        assert original.lower is not None
        assert blocks == copied_count == 3
        assert expanded.point == pytest.approx(original.point)
        assert expanded.lower == pytest.approx(original.lower)
        assert expanded.upper == pytest.approx(original.upper)


class _CountingCursor:
    """A raw-SQL cursor that adds every fetched row to its transfer log."""

    def __init__(self, cursor, log):
        self._cursor, self._log = cursor, log

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def fetchone(self):
        row = self._cursor.fetchone()
        self._log.append(0 if row is None else 1)
        return row

    def fetchall(self):
        rows = self._cursor.fetchall()
        self._log.append(len(rows))
        return rows

    def fetchmany(self, *args):
        rows = self._cursor.fetchmany(*args)
        self._log.append(len(rows))
        return rows

    def fetch_arrow_table(self, *args, **kwargs):
        table = self._cursor.fetch_arrow_table(*args, **kwargs)
        self._log.append(table.num_rows)
        return table

    def to_arrow_table(self, *args, **kwargs):
        table = self._cursor.to_arrow_table(*args, **kwargs)
        self._log.append(table.num_rows)
        return table

    def fetchdf(self, *args, **kwargs):
        frame = self._cursor.fetchdf(*args, **kwargs)
        self._log.append(len(frame))
        return frame

    def __getattr__(self, name):
        return getattr(self._cursor, name)


def _count_transfers(con, monkeypatch) -> list[int]:
    """Record the row count of every result the client receives from *con*."""
    import pyarrow as pa

    log: list[int] = []

    def counted(name):
        original = getattr(con, name)

        def call(*args, **kwargs):
            result = original(*args, **kwargs)
            shape = getattr(result, "shape", ())
            log.append(shape[0] if shape else 1)
            return result

        monkeypatch.setattr(con, name, call)

    for name in ("execute", "to_pyarrow", "to_polars", "to_pandas"):
        counted(name)
    original_batches = con.to_pyarrow_batches

    def batches(*args, **kwargs):
        table = original_batches(*args, **kwargs).read_all()
        log.append(table.num_rows)
        return pa.RecordBatchReader.from_batches(table.schema, table.to_batches())

    monkeypatch.setattr(con, "to_pyarrow_batches", batches)
    original_raw_sql = con.raw_sql
    monkeypatch.setattr(
        con,
        "raw_sql",
        lambda *args, **kwargs: _CountingCursor(original_raw_sql(*args, **kwargs), log),
    )
    return log


_STORES = ("s1", "s2", "s3", "s4")
_SCHEDULED_PERIODS = len(_STORES) * 3 * 2
# Catalog metadata and single-row validation probes; independent of the raw feed.
_DIAGNOSTIC_ROWS = 16


def _order_events(con) -> None:
    """One observation row per raw order, keyed to its half-open day-long step."""
    con.raw_sql(
        "CREATE VIEW analytics.order_events AS SELECT a.store_id, a.cycle, a.period, "
        "CAST(0 AS INTEGER) AS step, a.arm, CAST(1 AS BIGINT) AS purchase "
        "FROM analytics.assignments a JOIN analytics.raw_orders o "
        "ON o.store_id = a.store_id "
        "AND o.event_at >= TIMESTAMP '2026-01-01 00:00:00' + INTERVAL (a.cycle * 2 + a.period) DAY "
        "AND o.event_at < TIMESTAMP '2026-01-01 00:00:00' + INTERVAL (a.cycle * 2 + a.period + 1) DAY"
    )


def test_period_summary_transfers_do_not_grow_with_raw_orders(tmp_path, monkeypatch):
    """Duplicating every raw order doubles the contrast while the client receives the same rows."""
    ibis = pytest.importorskip("ibis")
    from increment import run

    con = ibis.duckdb.connect()
    _schedule_and_orders(con, _STORES)
    _order_events(con)
    experiment, reader = _write_definitions(
        tmp_path, con, {**_switchback(), "observations": "analytics.order_events"}
    )
    transfers = _count_transfers(con, monkeypatch)
    try:
        base = run(experiment, reader).cells[0].summary
        base_rows = sum(transfers)
        transfers.clear()
        con.raw_sql("INSERT INTO analytics.raw_orders SELECT * FROM analytics.raw_orders")
        doubled = run(experiment, reader).cells[0].summary
        doubled_rows = sum(transfers)
        [(raw_orders,)] = con.con.execute("SELECT count(*) FROM analytics.raw_orders").fetchall()
    finally:
        reader.close()
        con.disconnect()
    assert base is not None and doubled is not None
    for field in ("point", "lower", "upper"):
        assert getattr(doubled, field) == pytest.approx(2 * getattr(base, field))
    # Roster, schedule validation and one period summary per scheduled period; bounded diagnostics.
    floor = len(_STORES) + 2 * _SCHEDULED_PERIODS
    bound = len(_STORES) + 2 * _SCHEDULED_PERIODS + _DIAGNOSTIC_ROWS
    assert floor <= doubled_rows == base_rows <= bound < raw_orders


def test_incomplete_assignment_refuses_within_validation_transfer_bound(tmp_path, monkeypatch):
    """A missing logged position refuses after transferring only roster and schedule rows."""
    ibis = pytest.importorskip("ibis")
    from increment import run
    from increment.errors import CodedError

    con = ibis.duckdb.connect()
    _schedule_and_orders(con, _STORES)
    _order_events(con)
    con.raw_sql(
        "DELETE FROM analytics.assignments WHERE store_id = 's2' AND cycle = 1 AND period = 0"
    )
    con.raw_sql("INSERT INTO analytics.raw_orders SELECT * FROM analytics.raw_orders")
    experiment, reader = _write_definitions(
        tmp_path, con, {**_switchback(), "observations": "analytics.order_events"}
    )
    transfers = _count_transfers(con, monkeypatch)
    try:
        with pytest.raises(CodedError) as raised:
            run(experiment, reader)
    finally:
        reader.close()
        con.disconnect()
    assert raised.value.code == "source.frame.switchback.assignment_unrecorded"
    # Roster and the remaining schedule rows; no period summary is fetched.
    floor = len(_STORES) + _SCHEDULED_PERIODS - 1
    assert floor <= sum(transfers) <= len(_STORES) + _SCHEDULED_PERIODS + _DIAGNOSTIC_ROWS
