"""Numeric snapshot of the public behaviour of the warehouse source for switchbacks in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as
``pilot/cases/sb_warehouse_old.json.xz``; a path ending in ``.xz`` is written and read
compressed. Recording, comparing and the command line are shared with the other reference
scripts: ``_record.py`` beside this file.

    python sb_warehouse_old.py write <path.json>    record every call's public output
    python sb_warehouse_old.py compare <path>       recompute and print every difference; exit 1 if any
    python sb_warehouse_old.py list                 print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

A switchback is declared as an experiment's ``design`` in warehouse definitions and bound
with ``increment.from_definitions`` on an in-memory DuckDB connection, as the guide's
examples do. Only public entry points are imported: ``increment``, ``increment.estimators``,
``increment.tables`` and ``increment.workflows``. Inputs are literal or seeded; the only
files are the definitions (and one database file) written to a temporary directory. Every
connection is opened with ``threads=1``: one located-overflow context was seen to differ
under DuckDB's default thread count. A loader refusal carries the path it read, so the
temporary directory's name is recorded as ``<definitions>``.

The per-unit data of the ``same.*`` and most other calls come from the generators of
``switchback_old.py`` (its saved dataframe analyses): the same rows go through
``from_switchback_frame`` and through the warehouse, and ``agreement`` records how the two
readouts compare. The warehouse holds outcomes as DECIMAL(18,3), integers and booleans, because
it refuses floating-point facts; the dataframe route reads the generators' floats.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import copy
import json
import math
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import Any

import ibis
import polars as pl

from increment import (
    AnalysisPlan,
    Experiment,
    Method,
    MetricSpec,
    Randomized,
    SwitchbackObservationSchedule,
    draw_switchback_schedule,
    from_definitions,
    from_switchback_frame,
    run,
)
from increment.estimators import (
    BernoulliWindowOrder,
    FixedCountOrder,
    IndependentBernoulliOrder,
    SharedScheduleOrder,
    SwitchbackAssignment,
    SwitchbackCalendar,
    SwitchbackWindow,
)
from increment.workflows import assignment_diagnostic, health_check, planning_baseline

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

# Pure row generators of the saved dataframe analyses; none of them calls the package.
from switchback_old import flips, paired_orders, rows_for, shuffled

CALLS, call = registry()


# --------------------------------------------------------------------------------------
# An in-memory warehouse: typed tables written as SQL literals
# --------------------------------------------------------------------------------------

SCHEMA = "analytics"


def literal(value: Any) -> str:
    """One value as a DuckDB literal."""
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, float):
        if math.isnan(value):
            return "'NaN'::DOUBLE"
        if math.isinf(value):
            return f"'{'-' if value < 0 else ''}Infinity'::DOUBLE"
        return repr(value)
    if isinstance(value, (int, Decimal)):
        return str(value)
    if isinstance(value, datetime):
        return f"'{value.isoformat(sep=' ')}'"
    if isinstance(value, date):
        return f"'{value.isoformat()}'"
    return "'" + str(value).replace("'", "''") + "'"


def column_type(values: Iterable[Any]) -> str:
    """The column type the generators' values imply; floats are stored as exact decimals."""
    values = list(values)
    seen = {type(value) for value in values if value is not None}
    if seen <= {bool} and seen:
        return "BOOLEAN"
    if seen <= {int} and seen:
        return "BIGINT"
    if seen <= {int, float, Decimal} and seen:
        return "DECIMAL(18,3)"
    if seen <= {datetime} and seen:
        aware = any(isinstance(value, datetime) and value.tzinfo for value in values)
        return "TIMESTAMPTZ" if aware else "TIMESTAMP"
    if seen <= {date} and seen:
        return "DATE"
    return "VARCHAR"


@dataclass(frozen=True)
class Table:
    """Rows of one relation; ``types`` overrides the type inferred for a column."""

    rows: Sequence[Mapping[str, Any]]
    types: Mapping[str, str] = field(default_factory=dict)
    columns: tuple[str, ...] | None = None

    def create(self, con: Any, name: str) -> None:
        columns = self.columns or tuple(self.rows[0])
        types = {
            column: self.types.get(column) or column_type(row.get(column) for row in self.rows)
            for column in columns
        }
        declared = ", ".join(f'"{column}" {kind}' for column, kind in types.items())
        con.raw_sql(f'CREATE TABLE {SCHEMA}."{name}" ({declared})')
        for start in range(0, len(self.rows), 500):
            values = ", ".join(
                "(" + ", ".join(literal(row.get(column)) for column in columns) + ")"
                for row in self.rows[start : start + 500]
            )
            con.raw_sql(f'INSERT INTO {SCHEMA}."{name}" VALUES {values}')


@contextmanager
def warehouse(tables: Mapping[str, Any], *statements: str) -> Iterator[Any]:
    """A fresh DuckDB database holding ``tables`` (a ``Table``, or anything ibis can load)."""
    con = ibis.duckdb.connect(threads=1)
    try:
        con.raw_sql(f"CREATE SCHEMA {SCHEMA}")
        for name, table in tables.items():
            if isinstance(table, Table):
                table.create(con, name)
            else:
                con.create_table(name, table, database=SCHEMA)
        for statement in statements:
            con.raw_sql(statement)
        yield con
    finally:
        con.disconnect()


# --------------------------------------------------------------------------------------
# Reading: what a user reads after binding warehouse definitions
# --------------------------------------------------------------------------------------


def bound(con: Any, definitions: Mapping[str, Any] | str, directory: str, **options: Any) -> Any:
    """Write the definitions (YAML text, or a mapping as JSON, which YAML reads) and bind them."""
    text = definitions if isinstance(definitions, str) else json.dumps(definitions, indent=1)
    Path(directory, "definitions.yaml").write_text(text, encoding="utf-8")
    return from_definitions(directory, con, **{"experiment_name": "exp", **options})


def refusal(error: BaseException, directory: str) -> dict[str, Any]:
    """The error as recorded, with the temporary definitions directory written ``<definitions>``.

    A loader refusal carries the path it read; the directory's name differs on every run.
    """
    names = {directory, str(Path(directory).resolve())}

    def scrub(value: Any) -> Any:
        if isinstance(value, str):
            for name in names:
                value = value.replace(name, "<definitions>")
            return value
        if isinstance(value, dict):
            return {key: scrub(item) for key, item in value.items()}
        if isinstance(value, list):
            return [scrub(item) for item in value]
        return value

    return {"$raised": scrub(raised(error))}


def read(
    con: Any,
    definitions: Mapping[str, Any] | str,
    *,
    pilots: tuple[str, ...] = (),
    backend: str = "polars",
    cells: bool = False,
    health: bool = False,
    full: bool = False,
    run_options: Mapping[str, Any] | None = None,
    bind_options: Mapping[str, Any] | None = None,
    then: Callable[[Any, Any], Any] | None = None,
) -> dict[str, Any]:
    """Bind, run and record the readout rows and the schedule diagnostic.

    ``full`` adds the effects, decisions and metadata of the result; ``then(experiment,
    reader)`` adds whatever else the call reads while the reader is open.
    """
    out: dict[str, Any] = {}
    with TemporaryDirectory() as directory:
        try:
            experiment, reader = bound(con, definitions, directory, **dict(bind_options or {}))
        except Exception as error:
            return {"bind": refusal(error, directory)}
        with reader:
            try:
                result = run(experiment, reader, **dict(run_options or {}))
            except Exception as error:
                out["run"] = {"$raised": raised(error)}
            else:
                out["readout"] = attempt(lambda: result.readout().to_frame(backend=backend))
                if full:
                    out["effects"] = attempt(lambda: result.effects)
                    out["decisions"] = attempt(lambda: result.decisions)
                    out["metadata"] = attempt(lambda: result.metadata)
                if cells:
                    out["cells"] = attempt(lambda: result.cells)
                    out["result_frame"] = attempt(lambda: result.to_frame(backend=backend))
            out["diagnostic"] = attempt(lambda: assignment_diagnostic(experiment, reader))
            if health:
                out["health"] = attempt(lambda: health_check(experiment, reader).checks)
            for metric in pilots:
                out[f"pilot:{metric}"] = attempt(
                    lambda m=metric: planning_baseline(experiment, reader, m)
                )
            if then is not None:
                out["then"] = attempt(lambda: then(experiment, reader))
    return out


def frame_readout(frame: Any, **binding: Any) -> Any:
    """The dataframe route's readout rows for the same data, or the error it raised."""
    try:
        experiment, reader = from_switchback_frame(frame, **binding)
        with reader:
            return run(experiment, reader).readout().to_frame(backend="polars")
    except Exception as error:
        return error


# Readout columns that name the route or its capture, not the analysis.
ROUTE_COLUMNS = frozenset(
    {
        "source_snapshot_id",
        "coherence",
        "effective_modes",
        "roster_source",
        "roster_complete",
        "provenance",
    }
)


def _same(left: Any, right: Any) -> bool:
    if isinstance(left, float) and isinstance(right, float):
        return left == right or (math.isnan(left) and math.isnan(right))
    return type(left) is type(right) and left == right


def _relative(left: Any, right: Any) -> float | None:
    if isinstance(left, float) and isinstance(right, float) and not isinstance(left, bool):
        if math.isfinite(left) and math.isfinite(right):
            return abs(left - right) / max(abs(left), abs(right), 1e-300)
    return None


def agreement(read_out: Mapping[str, Any], other: Any) -> dict[str, Any]:
    """How the warehouse readout compares with the dataframe route's on the same data.

    Rows are matched by metric and treatment arm. ``unequal`` counts, by column, the cells that
    are not identical; ``beyond_1e-9`` lists those that are not floats within 1e-9 relative.
    When either route refused, the two refusals are named instead.
    """
    mine = read_out.get("readout")
    refused_here = next(
        (
            read_out[key]["$raised"]
            for key in ("bind", "run", "readout")
            if isinstance(read_out.get(key), dict) and "$raised" in read_out[key]
        ),
        None,
    )
    if refused_here is not None or isinstance(other, Exception):
        there = raised(other) if isinstance(other, Exception) else None
        return {
            "warehouse_refusal": None if refused_here is None else refused_here.get("code"),
            "frame_refusal": None if there is None else there.get("code", there["class"]),
            "frame_reason": None if there is None else there.get("context", {}).get("reason"),
        }
    assert isinstance(mine, dict)
    theirs = norm(other)
    key = lambda row: (row["metric"], row["treatment_group"])  # noqa: E731
    left = {key(row): row for row in mine["$rows"]}
    right = {key(row): row for row in theirs["$rows"]}
    shared = [name for name in mine["$columns"] if name in theirs["$columns"]]
    compared = [name for name in shared if name not in ROUTE_COLUMNS]
    unequal: dict[str, int] = {}
    beyond: set[str] = set()
    worst = 0.0
    for row_key in left.keys() & right.keys():
        for name in compared:
            a, b = flatten(left[row_key][name], name), flatten(right[row_key][name], name)
            for path in a.keys() | b.keys():
                x, y = a.get(path, "<absent>"), b.get(path, "<absent>")
                if x == y:
                    continue
                unequal[path] = unequal.get(path, 0) + 1
                numbers = [
                    float(v[6:]) if isinstance(v, str) and v.startswith("float:") else None
                    for v in (x, y)
                ]
                gap = None if None in numbers else _relative(*numbers)
                if gap is None or gap > 1e-9:
                    beyond.add(path)
                else:
                    worst = max(worst, gap)
    return {
        "rows_matched": len(left.keys() & right.keys()),
        "rows_only_warehouse": sorted(map(list, left.keys() - right.keys())),
        "rows_only_frame": sorted(map(list, right.keys() - left.keys())),
        "columns_compared": len(compared),
        "columns_only_warehouse": [n for n in mine["$columns"] if n not in theirs["$columns"]],
        "columns_only_frame": [n for n in theirs["$columns"] if n not in mine["$columns"]],
        "unequal": dict(sorted(unequal.items())),
        "beyond_1e-9": sorted(beyond),
        "largest_relative_gap_within_1e-9": worst,
    }


# --------------------------------------------------------------------------------------
# One study, two routes: the generators' rows as warehouse relations and as dataframes
# --------------------------------------------------------------------------------------

FACTS = (
    {"name": "exposure", "column": None},
    {"name": "sale", "column": "sales"},
    {"name": "conversion", "column": "converted"},
    {"name": "revenue", "column": "revenue"},
    {"name": "visit", "column": "visits"},
)
METRICS: dict[str, dict[str, Any]] = {
    "sales": {"type": "mean", "entity": "unit", "fact": "sale", "aggregation": "sum"},
    "converted": {"type": "conversion", "entity": "unit", "fact": "conversion"},
    "revenue_per_visit": {
        "type": "ratio",
        "entity": "unit",
        "numerator": {"fact": "revenue", "aggregation": "sum"},
        "denominator": {"fact": "visit", "aggregation": "sum"},
    },
    "adjusted_sales": {"type": "mean", "entity": "unit", "fact": "sale", "aggregation": "sum"},
}
CUPED = {
    "name": "cuped",
    "variance_reduction": "cuped",
    "covariates": [{"name": "forecast", "kind": "continuous"}],
}
FULL_NAMES = ("sales", "converted", "revenue_per_visit", "adjusted_sales")
SPECS = {
    "sales": {"name": "sales"},
    "converted": {"name": "converted", "type": "conversion"},
    "revenue_per_visit": {
        "name": "revenue_per_visit",
        "type": "ratio",
        "numerator": "revenue",
        "denominator": "visits",
    },
    "adjusted_sales": {"name": "adjusted_sales", "value_column": "sales"},
}
HALF = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
FORECAST_AT, ASSIGNED_AT = date(2025, 1, 1), date(2025, 1, 2)


def window(washout: int = 0, observation: int = 1, carryover: int = 0, burnout: int = 0) -> Any:
    return SwitchbackWindow(
        washout_steps=washout,
        observation_steps=observation,
        carryover_order=carryover,
        burnout_steps=burnout,
    )


def independent(p_ct: float = 0.5, **win: int) -> Any:
    return SwitchbackAssignment(
        sequence=IndependentBernoulliOrder(probability_ct=p_ct), window=window(**win)
    )


def shared_order(p_ct: float = 0.5, **win: int) -> Any:
    return SwitchbackAssignment(
        sequence=SharedScheduleOrder(probability_ct=p_ct), window=window(**win)
    )


def fixed_count(periods: int, treated: Any, grain: str, **win: int) -> Any:
    return SwitchbackAssignment(
        periods_per_cycle=periods,
        sequence=FixedCountOrder(treated_periods=treated, independence_unit=grain),
        window=window(**win),
    )


def coin(probability: Any, grain: str, **win: int) -> Any:
    return SwitchbackAssignment(
        sequence=BernoulliWindowOrder(probability_treated=probability, independence_unit=grain),
        window=window(**win),
    )


def allocation(control: str = "control", **shares: float) -> Any:
    return Randomized(
        control_group=control, allocation={control: 1.0 - sum(shares.values()), **shares}
    )


def plan_entries(names: Iterable[str]) -> list[Any]:
    """Plan entries as definitions write them: the forecast adjustment is a plan-entry method."""
    return [
        {"metric": name, "decision_method": CUPED} if name == "adjusted_sales" else name
        for name in names
    ]


def declaration(assignment: Any, cycles: int, **changes: Any) -> dict[str, Any]:
    """A switchback ``design`` block; the assignment is dumped as the guide says to copy it."""
    written = assignment if isinstance(assignment, Mapping) else assignment.model_dump(mode="json")
    return {
        "mechanism": "switchback",
        "assignment": written,
        "cycles": cycles,
        "roster": f"{SCHEMA}.roster",
        "schedule": f"{SCHEMA}.schedule",
        "observations": f"{SCHEMA}.observations",
        **changes,
    }


def definitions(
    design: Mapping[str, Any],
    identification: Any = HALF,
    *,
    metrics: Sequence[str] = ("sales",),
    plan: Mapping[str, Any] | None = None,
    experiment: Mapping[str, Any] | None = None,
    facts: Sequence[Mapping[str, Any]] = FACTS,
    metric_changes: Mapping[str, Mapping[str, Any]] | None = None,
    entity: str = "unit",
) -> dict[str, Any]:
    """Warehouse definitions with one experiment ``exp`` whose design is ``design``."""
    declared = [
        {
            "name": name,
            **METRICS[name],
            "entity": entity,
            **dict((metric_changes or {}).get(name, {})),
        }
        for name in metrics
    ]
    study: dict[str, Any] = {
        "name": "exp",
        "exposure": "assignment",
        "unit": entity,
        "start": "2026-01-01",
        "end": "2026-03-01",
        "control_group": identification.control_group,
        "plan": {"primary": plan_entries(metrics)} if plan is None else dict(plan),
        "design": dict(design),
    }
    if identification.allocation is not None:
        study["allocation"] = dict(identification.allocation)
    study.update(experiment or {})
    # A deep copy: callers edit what they get, and the tables above are shared by every call.
    return copy.deepcopy(
        {
            "dialect": "duckdb",
            "fact_sources": [
                {
                    "name": "events",
                    "sql": f"SELECT * FROM {SCHEMA}.observations",
                    "timestamp_column": "event_at",
                    "entities": [entity],
                    "facts": [dict(fact) for fact in facts],
                }
            ],
            "exposures": [{"name": "assignment", "fact": "exposure"}],
            "metrics": declared,
            "experiments": [study],
        }
    )


@dataclass(frozen=True)
class Study:
    """Dense generator rows with their order law; both routes are built from these rows only."""

    assignment: Any
    identification: Any
    rows: Sequence[Mapping[str, Any]]
    metrics: tuple[str, ...] = FULL_NAMES
    complete: tuple[str, ...] = ()
    # Changes to the warehouse relations and declaration, and to the dataframe binding.
    types: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    design: Mapping[str, Any] = field(default_factory=dict)
    options: Mapping[str, Any] = field(default_factory=dict)
    binding: Mapping[str, Any] = field(default_factory=dict)
    # Statements run on the warehouse after its tables are loaded; the dataframes never see them.
    sql: tuple[str, ...] = ()
    # Events as the feed holds them before any are dropped: on a calendar, extra rows of
    # ``unit``, ``event_at`` and values that both routes receive.
    events: Sequence[Mapping[str, Any]] = ()

    @property
    def keys(self) -> tuple[str, ...]:
        return ("unit", "cycle", "period") if "period" in self.rows[0] else ("unit", "cycle")

    @property
    def units(self) -> tuple[str, ...]:
        return tuple(sorted({row["unit"] for row in self.rows}))

    @property
    def cycles(self) -> int:
        return 1 + max(row["cycle"] for row in self.rows)

    def log(self) -> list[dict[str, Any]]:
        seen = {tuple(row[key] for key in self.keys): row["group"] for row in self.rows}
        return [
            {**dict(zip(self.keys, key, strict=True)), "group": arm} for key, arm in seen.items()
        ]

    def observations(self) -> list[dict[str, Any]]:
        """Response rows; on a calendar each row is an event at the middle of its step."""
        dropped = {"group", "forecast", "$absent"}
        rows = [
            {key: value for key, value in row.items() if key not in dropped}
            for row in self.rows
            if not row.get("$absent")
        ]
        if self.assignment.calendar is None:
            return rows
        events = []
        for row in rows:
            values = {k: v for k, v in row.items() if k not in ("cycle", "period", "step")}
            events.append({"unit": values.pop("unit"), "event_at": self.moment(row), **values})
        return [*events, *(dict(event) for event in self.events)]

    def moment(self, row: Mapping[str, Any]) -> datetime:
        """The middle of the calendar step that holds ``row``."""
        calendar = self.assignment.calendar
        steps = self.assignment.window.steps_per_period
        periods = self.assignment.periods_per_cycle
        index = (row["cycle"] * periods + row.get("period", 0)) * steps + row["step"]
        return calendar.start + calendar.step * index + calendar.step / 2

    def forecasts(self) -> list[dict[str, Any]]:
        return [
            {
                **{key: row[key] for key in self.keys},
                "forecast": row["forecast"],
                "forecast_at": FORECAST_AT,
                "assigned_at": ASSIGNED_AT,
            }
            for row in self.rows
            if row["step"] == 0
        ]

    @property
    def adjusted(self) -> bool:
        return "adjusted_sales" in self.metrics

    def tables(self) -> dict[str, Table]:
        tables = {
            "roster": Table([{"unit": unit} for unit in self.units]),
            "schedule": Table(self.log(), self.types.get("schedule", {})),
            "observations": Table(self.observations(), self.types.get("observations", {})),
        }
        if self.adjusted:
            types = {"forecast": "DOUBLE", **self.types.get("forecasts", {})}
            tables["forecasts"] = Table(self.forecasts(), types)
        return tables

    def definitions(self, **options: Any) -> dict[str, Any]:
        design: dict[str, Any] = {}
        columns: dict[str, Any] = {}
        if "period" not in self.keys:
            steps = self.assignment.window.steps_per_period
            columns = {"period": None, **({"step": None} if steps == 1 else {})}
        if self.assignment.calendar is not None:
            columns = {k: v for k, v in columns.items() if k != "step"} | {"timestamp": "event_at"}
        if columns:
            design["columns"] = columns
        if self.adjusted:
            design["forecasts"] = f"{SCHEMA}.forecasts"
        if self.complete:
            design["complete_event_metrics"] = list(self.complete)
        design.update(self.design)
        return definitions(
            declaration(self.assignment, self.cycles, **design),
            self.identification,
            **{"metrics": self.metrics, **self.options, **options},
        )

    def frame_binding(self) -> dict[str, Any]:
        """The same rows for ``from_switchback_frame``: responses, a separate log, forecasts."""
        specs = [
            MetricSpec(**SPECS[name], **({"missing": "zero"} if name in self.complete else {}))
            for name in self.metrics
        ]
        if self.adjusted:
            specs[self.metrics.index("adjusted_sales")] = MetricSpec(
                **SPECS["adjusted_sales"], decision_method=Method.cuped(covariates="forecast")
            )
        clock = {"step": "step"} if self.assignment.calendar is None else {"timestamp": "event_at"}
        binding: dict[str, Any] = {
            "unit": "unit",
            "cycle": "cycle",
            "period": "period" if "period" in self.keys else None,
            **clock,
            "group": "group",
            "metrics": specs,
            "identification": self.identification,
            "assignment": self.assignment,
            "plan": AnalysisPlan(primary=list(self.metrics)),
            "schedule": SwitchbackObservationSchedule(
                assignments=pl.DataFrame(self.log()),
                units=self.units,
                cycles=self.cycles,
                complete_event_metrics=self.complete,
            ),
        }
        if self.adjusted:
            binding["pre_assignment_forecasts"] = pl.DataFrame(self.forecasts())
        return {**binding, **self.binding}

    def frame(self) -> Any:
        return frame_readout(pl.DataFrame(self.observations()), **self.frame_binding())

    def in_warehouse(self, **reading: Any) -> dict[str, Any]:
        """The warehouse route alone."""
        with warehouse(self.tables(), *self.sql) as con:
            return read(con, self.definitions(), **reading)

    def both(self, **reading: Any) -> dict[str, Any]:
        """The warehouse route's reading, and its agreement with the dataframe route."""
        out = self.in_warehouse(**reading)
        return {**out, "agreement": agreement(out, self.frame())}


# --------------------------------------------------------------------------------------
# Documented examples (docs/guides/switchback.md, "Analyze a switchback from warehouse
# definitions"), with the guide's own data, SQL and YAML
# --------------------------------------------------------------------------------------

DOC_STORES = tuple(f"s{i}" for i in range(1, 7))
DOC_LAUNCH = datetime(2026, 3, 2)
ORDER_STEPS = """
CREATE OR REPLACE VIEW analytics.order_steps AS
SELECT o.store_id, s.cycle, s.period, 0 AS step, CAST(1 AS BIGINT) AS order_count
FROM analytics.orders AS o
JOIN analytics.switchback_log AS s
  ON o.store_id = s.store_id
 AND o.ordered_at >= TIMESTAMP '2026-03-02' + INTERVAL (2 * s.cycle + s.period) DAY
 AND o.ordered_at < TIMESTAMP '2026-03-02' + INTERVAL (2 * s.cycle + s.period + 1) DAY
"""
DOC_DEFINITIONS = """\
dialect: duckdb
fact_sources:
  - name: orders
    sql: SELECT * FROM analytics.orders
    timestamp_column: ordered_at
    entities: [store_id]
    facts:
      - {name: fee_switch, column: null}
      - {name: order, column: order_count}
exposures:
  - {name: fee_switch, fact: fee_switch}
metrics:
  - {name: orders, type: mean, entity: store_id, fact: order, aggregation: sum}
experiments:
  - name: delivery_fee
    exposure: fee_switch
    unit: store_id
    start: 2026-03-02
    end: 2026-03-09
    control_group: control
    allocation: {control: 0.5, treatment: 0.5}
    plan: {primary: orders}
    design:
      mechanism: switchback
      assignment:
        sequence: {scheme: independent_bernoulli_order, probability_ct: 0.5}
        window: {washout_steps: 0, observation_steps: 1}
      cycles: 4
      roster: analytics.stores
      schedule: analytics.switchback_log
      observations: analytics.order_steps
      columns: {unit: store_id, group: arm}
      complete_event_metrics: [orders]
"""
DOC_CALENDAR_DEFINITIONS = """\
dialect: duckdb
fact_sources:
  - name: orders
    sql: SELECT * FROM analytics.orders
    timestamp_column: ordered_at
    entities: [store_id]
    facts:
      - {name: fee_switch, column: null}
      - {name: order, column: null}
exposures:
  - {name: fee_switch, fact: fee_switch}
metrics:
  - {name: orders, type: mean, entity: store_id, fact: order, aggregation: count}
experiments:
  - name: delivery_fee
    exposure: fee_switch
    unit: store_id
    start: 2026-03-02
    end: 2026-03-10
    control_group: control
    allocation: {control: 0.5, treatment: 0.5}
    plan: {primary: orders}
    design:
      mechanism: switchback
      assignment:
        sequence: {scheme: independent_bernoulli_order, probability_ct: 0.5}
        window: {washout_steps: 0, observation_steps: 1}
        calendar: {start: "2026-03-02T00:00:00Z", step: P1D}
      cycles: 4
      roster: analytics.stores
      schedule: analytics.switchback_log
      observations: analytics.orders
      columns: {unit: store_id, group: arm, timestamp: ordered_at}
      complete_event_metrics: [orders]
"""
DOC_ADJUSTED_DEFINITIONS = DOC_DEFINITIONS.replace(
    "    plan: {primary: orders}\n",
    """    plan:
      primary:
        metric: orders
        decision_method:
          name: cuped
          variance_reduction: cuped
          covariates: [{name: forecast, kind: continuous}]
""",
).replace(
    "      complete_event_metrics: [orders]\n",
    "      forecasts: analytics.order_forecasts\n      complete_event_metrics: [orders]\n",
)
DOC_GAPS = (
    "CREATE TABLE analytics.order_feed_gaps (store_id VARCHAR, cycle INTEGER, period INTEGER)",
    "INSERT INTO analytics.order_feed_gaps VALUES ('s3', 1, 0)",
    ORDER_STEPS
    + """
UNION ALL
SELECT store_id, cycle, period, 0 AS step, CAST(NULL AS BIGINT) AS order_count
FROM analytics.order_feed_gaps
""",
)
DOC_DELETE = (
    "DELETE FROM analytics.orders WHERE store_id = 's3' AND ordered_at::DATE = DATE '2026-03-04'"
)


def doc_tables() -> dict[str, Any]:
    """The guide's stores, assignment log, raw orders and forecasts, as it builds them."""
    coin_flip = Random(7)
    log, raw_orders = [], []
    for rank, store in enumerate(DOC_STORES):
        for cycle in range(4):
            treated_period = coin_flip.randrange(2)
            for period in range(2):
                arm = "treatment" if period == treated_period else "control"
                log.append({"store_id": store, "cycle": cycle, "period": period, "arm": arm})
                day = 2 * cycle + period
                count = 20 + 2 * rank + period + day % 3 + 3 * (arm == "treatment")
                opens = DOC_LAUNCH + timedelta(days=day)
                raw_orders += [
                    {"store_id": store, "ordered_at": opens + timedelta(minutes=10 * k)}
                    for k in range(count)
                ]
    error = Random(3)
    forecast_rows = [
        {
            "store_id": store,
            "cycle": cycle,
            "period": period,
            "forecast_at": date(2026, 2, 27),
            "assigned_at": (DOC_LAUNCH + timedelta(days=2 * cycle + period)).date(),
            "forecast": 20 + 2 * rank + period + error.randrange(-3, 4),
        }
        for rank, store in enumerate(DOC_STORES)
        for cycle in range(4)
        for period in range(2)
    ]
    return {
        "stores": pl.DataFrame([{"store_id": store} for store in DOC_STORES]).to_arrow(),
        "switchback_log": pl.DataFrame(log).to_arrow(),
        "orders": pl.DataFrame(raw_orders).to_arrow(),
        "order_forecasts": pl.DataFrame(forecast_rows).to_arrow(),
    }


def doc_read(text: str, *statements: str, **reading: Any) -> dict[str, Any]:
    with warehouse(doc_tables(), ORDER_STEPS, *statements) as con:
        return read(con, text, bind_options={"experiment_name": "delivery_fee"}, **reading)


EVERYTHING = {"cells": True, "health": True, "full": True}


@call("doc.orders_from_a_view", "Guide: orders mapped to steps by a view; complete event feed")
def _() -> Any:
    return doc_read(DOC_DEFINITIONS, pilots=("orders",), **EVERYTHING)


@call("doc.calendar_skips_the_view", "Guide: a declared calendar places the raw orders itself")
def _() -> Any:
    return doc_read(DOC_CALENDAR_DEFINITIONS, **EVERYTHING)


@call("doc.forecast_adjusted_orders", "Guide: orders adjusted by a forecasts relation (CUPED)")
def _() -> Any:
    return doc_read(DOC_ADJUSTED_DEFINITIONS, **EVERYTHING)


@call(
    "doc.no_orders_or_no_measurement", "Guide: a day with no rows is zero; a recorded null is not"
)
def _() -> Any:
    return {
        "no_orders_counted_as_zero": doc_read(DOC_DEFINITIONS, DOC_DELETE),
        "recorded_gap": doc_read(DOC_DEFINITIONS, DOC_DELETE, *DOC_GAPS),
        "calendar_no_orders": doc_read(DOC_CALENDAR_DEFINITIONS, DOC_DELETE),
        "absent_without_complete_event_metrics": doc_read(
            DOC_DEFINITIONS.replace("      complete_event_metrics: [orders]\n", ""), DOC_DELETE
        ),
    }


DOC_ARMS = ("A", "A", "B", "B", "C", "C")
DOC_ARM_EFFECT = {"A": 0.0, "B": 2.0, "C": 4.0}
DOC_ARM_DEFINITIONS = """\
dialect: duckdb
fact_sources:
  - name: steps
    sql: SELECT * FROM analytics.order_steps
    timestamp_column: step_at
    entities: [store_id]
    facts:
      - {name: exposure, column: null}
      - {name: order, column: order_count}
exposures:
  - {name: assignment, fact: exposure}
metrics:
  - {name: orders, type: mean, entity: store_id, fact: order, aggregation: sum}
experiments:
  - name: delivery_fee
    exposure: assignment
    unit: store_id
    start: 2026-03-02
    end: 2026-05-26
    control_group: A
    plan: {primary: orders, alpha: 0.05}
    design:
      mechanism: switchback
      assignment:
        sequence:
          scheme: fixed_count
          treated_periods: {B: 2, C: 2}
          independence_unit: unit_cycle
        window: {washout_steps: 1, observation_steps: 1}
        periods_per_cycle: 6
      cycles: 14
      roster: analytics.stores
      schedule: analytics.switchback_log
      observations: analytics.order_steps
      columns: {unit: store_id, group: arm}
"""


def doc_arm_tables() -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    schedule, steps = [], []
    for store in range(4):
        for cycle in range(14):
            for period in range(6):
                arm = DOC_ARMS[(period + cycle + store) % 6]
                schedule.append(
                    {"store_id": f"store_{store}", "cycle": cycle, "period": period, "arm": arm}
                )
                for step in range(2):
                    steps.append(
                        {
                            "store_id": f"store_{store}",
                            "cycle": cycle,
                            "period": period,
                            "step": step,
                            "step_at": datetime(2026, 3, 2)
                            + timedelta(days=6 * cycle + period, hours=12 * step),
                            "order_count": 10
                            + period
                            + cycle
                            + store
                            + int(DOC_ARM_EFFECT[arm])
                            + step,
                        }
                    )
    tables = {
        "stores": pl.DataFrame([{"store_id": f"store_{i}"} for i in range(4)]).to_arrow(),
        "switchback_log": pl.DataFrame(schedule).to_arrow(),
        "order_steps": pl.DataFrame(steps).to_arrow(),
    }
    return tables, schedule, steps


@call("doc.several_arms_fixed_count", "Guide: three arms from definitions, as its dataframe twin")
def _() -> Any:
    tables, schedule, steps = doc_arm_tables()
    with warehouse(tables) as con:
        out = read(
            con, DOC_ARM_DEFINITIONS, bind_options={"experiment_name": "delivery_fee"}, **EVERYTHING
        )
    twin = frame_readout(
        pl.DataFrame(steps).drop("step_at"),
        unit="store_id",
        cycle="cycle",
        period="period",
        step="step",
        group="arm",
        metrics=[MetricSpec(name="orders", value_column="order_count")],
        identification=Randomized(control_group="A"),
        assignment=fixed_count(6, {"B": 2, "C": 2}, "unit_cycle", washout=1, observation=1),
        plan=AnalysisPlan(primary=["orders"], alpha=0.05),
        schedule=SwitchbackObservationSchedule(
            assignments=pl.DataFrame(schedule),
            units=tuple(f"store_{i}" for i in range(4)),
            cycles=14,
        ),
    )
    return {**out, "agreement": agreement(out, twin)}


def doc_window_study() -> Study:
    """The guide's ten stores by ten coin-flip windows, as a warehouse would hold them."""
    rng = Random(2)
    rows = [
        {
            "unit": store,
            "cycle": index,
            "step": 0,
            "group": "treatment" if rng.random() < 0.5 else "control",
            "sales": round(10 + 4 * rng.random(), 2),
        }
        for store in "abcdefghij"
        for index in range(10)
    ]
    return Study(
        coin(0.5, "unit_cycle"),
        Randomized(control_group="control"),
        rows,
        metrics=("sales",),
        types={"observations": {"sales": "DECIMAL(10,2)"}},
    )


@call("doc.window_law_null_period_and_step", "Guide: coin per window, period and step null")
def _() -> Any:
    study = doc_window_study()
    one_series = replace(study, rows=[row for row in study.rows if row["unit"] == "a"])
    return {
        "ten_stores": study.both(pilots=("sales",), **EVERYTHING),
        "omitted_columns_mean_named_columns": replace(study, design={"columns": {}}).both(),
        "one_store_too_few_windows": one_series.both(health=True),
    }


# --------------------------------------------------------------------------------------
# The saved dataframe analyses (switchback_old.py ``law.*``), through the warehouse
# --------------------------------------------------------------------------------------


def law_study(assignment: Any, arms: Any, design: Any, effects: Any = None, **more: Any) -> Study:
    return Study(assignment, design, rows_for(assignment, arms, effects), **more)


def without_period(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{key: value for key, value in row.items() if key != "period"} for row in rows]


@call("same.independent_p50", "Independent CT/TC coin at 0.5: mean, conversion, ratio, adjusted")
def _() -> Any:
    assignment = independent(0.5, washout=1, observation=2)
    study = law_study(assignment, paired_orders(6, 4, shared=False), HALF)
    return study.both(pilots=FULL_NAMES, **EVERYTHING)


@call("same.independent_p75", "Independent order with 75% CT: inverse-probability weights")
def _() -> Any:
    assignment = independent(0.75, washout=0, observation=1)
    return law_study(assignment, paired_orders(8, 3, shared=False, flip=4), HALF).both()


@call("same.independent_carryover1", "Independent order, carryover order 1 discards a step")
def _() -> Any:
    assignment = independent(0.5, washout=1, observation=3, carryover=1)
    return law_study(assignment, paired_orders(5, 4, shared=False), HALF).both()


@call("same.independent_carryover2_burnout", "Independent order, carryover 2 and a burn-out step")
def _() -> Any:
    assignment = independent(0.5, washout=1, observation=3, carryover=2, burnout=1)
    return law_study(assignment, paired_orders(5, 4, shared=False), HALF).both()


@call("same.shared_p50", "Shared CT/TC order per block at 0.5: block-level inference")
def _() -> Any:
    assignment = shared_order(0.5, washout=1, observation=1)
    study = law_study(assignment, paired_orders(3, 10, shared=True, flip=2), HALF)
    return study.both(**EVERYTHING)


@call("same.shared_p75_carryover", "Shared order with 75% CT and carryover order 1")
def _() -> Any:
    assignment = shared_order(0.75, washout=1, observation=2, carryover=1)
    return law_study(assignment, paired_orders(4, 12, shared=True, flip=4), HALF).both()


@call("same.fixed_count_unit_cycle", "Two-arm fixed count 2 of 4, a draw per unit-cycle")
def _() -> Any:
    assignment = fixed_count(4, 2, "unit_cycle", washout=1, observation=1)
    pattern = ("control", "control", "treatment", "treatment")
    arms = shuffled(5, 6, pattern, seed=11, shared=False)
    return law_study(assignment, arms, allocation(treatment=0.5)).both(**EVERYTHING)


@call("same.fixed_count_shared_block", "Two-arm fixed count 1 of 3, one draw per shared block")
def _() -> Any:
    assignment = fixed_count(3, 1, "shared_block", washout=0, observation=2, carryover=1)
    arms = shuffled(3, 14, ("control", "control", "treatment"), seed=12, shared=True)
    return law_study(assignment, arms, allocation(treatment=1 / 3)).both(health=True)


@call("same.window_unit_steps", "Coin per window per unit at 0.4, multi-step windows, no period")
def _() -> Any:
    assignment = coin(0.4, "unit_cycle", washout=1, observation=2, burnout=1)
    rows = rows_for(assignment, flips(6, 12, {"treatment": 0.4}, control="control", shared=False))
    study = Study(assignment, Randomized(control_group="control"), without_period(rows))
    return study.both(**EVERYTHING)


@call("same.window_shared", "Coin per window shared by the roster at 0.5")
def _() -> Any:
    assignment = coin(0.5, "shared_block", washout=0, observation=1)
    arms = flips(3, 20, {"treatment": 0.5}, control="control", shared=True)
    return law_study(assignment, arms, allocation(treatment=0.5)).both(health=True)


@call("same.window_several_arms", "Coin per window with a probability per arm: refused here")
def _() -> Any:
    unit = coin({"B": 0.25, "C": 0.25}, "unit_cycle", washout=0, observation=1)
    block = coin({"B": 0.3, "C": 0.2}, "shared_block", washout=1, observation=1)
    effects = {"B": 1.5, "C": -1.0}
    design = Randomized(control_group="A")
    return {
        "unit_cycle": law_study(
            unit, flips(5, 40, {"B": 0.25, "C": 0.25}, control="A", shared=False), design, effects
        ).both(),
        "shared_block": law_study(
            block, flips(3, 48, {"B": 0.3, "C": 0.2}, control="A", shared=True), design, effects
        ).both(),
    }


@call("same.several_arms_fixed_unit", "Three arms 1+1+1 per unit-cycle, all metric kinds")
def _() -> Any:
    assignment = fixed_count(3, {"B": 1, "C": 1}, "unit_cycle", washout=1, observation=1)
    arms = shuffled(4, 14, ("A", "B", "C"), seed=21, shared=False)
    study = law_study(assignment, arms, Randomized(control_group="A"), {"B": 2.0, "C": -1})
    return study.both(**EVERYTHING)


@call("same.several_arms_fixed_shared", "Three arms 2+1+1 per shared block, all metric kinds")
def _() -> Any:
    assignment = fixed_count(4, {"B": 1, "C": 1}, "shared_block", washout=0, observation=1)
    arms = shuffled(3, 16, ("A", "A", "B", "C"), seed=22, shared=True)
    design = Randomized(control_group="A", allocation={"A": 0.5, "B": 0.25, "C": 0.25})
    return law_study(assignment, arms, design, {"B": 2.0, "C": -1.0}).both(health=True)


@call("same.several_arms_few_repeats", "Three arms on ten shared blocks: the few-repeats advisory")
def _() -> Any:
    assignment = fixed_count(3, {"B": 1, "C": 1}, "shared_block", washout=0, observation=1)
    arms = shuffled(4, 10, ("A", "B", "C"), seed=23, shared=True)
    design = Randomized(control_group="A")
    study = law_study(
        assignment, arms, design, {"B": 2.0, "C": -1.0}, metrics=("sales", "converted")
    )
    return study.both()


@call("same.several_arms_unsupported_pair", "Arm B never holds position 0: only its pair is lost")
def _() -> Any:
    repeated = (
        ("A", "C", "C", "B", "B", "A"),
        ("C", "A", "B", "A", "C", "B"),
        ("A", "B", "C", "C", "A", "B"),
        ("C", "B", "A", "B", "A", "C"),
    )
    assignment = fixed_count(6, {"B": 2, "C": 2}, "unit_cycle", washout=1, observation=1)
    arms = {(f"u{u:02d}", c): repeated[(c + u) % 4] for u in range(4) for c in range(14)}
    design = Randomized(control_group="A", allocation={"A": 1 / 3, "B": 1 / 3, "C": 1 / 3})
    return law_study(assignment, arms, design, {"B": 2.0, "C": -1.0}).both()


# --------------------------------------------------------------------------------------
# Small studies for one option at a time
# --------------------------------------------------------------------------------------


def small(
    assignment: Any = None,
    identification: Any = HALF,
    *,
    units: int = 4,
    cycles: int = 4,
    arms: Any = None,
    effects: Any = None,
    metrics: tuple[str, ...] = ("sales",),
    **more: Any,
) -> Study:
    """A few units on the independent order unless told otherwise; one mean metric."""
    law = independent(0.5) if assignment is None else assignment
    orders = paired_orders(units, cycles, shared=False) if arms is None else arms
    return Study(law, identification, rows_for(law, orders, effects), metrics=metrics, **more)


def tried(thunk: Callable[[], Any]) -> Any:
    """A sub-result whose inputs today's package may refuse to build."""
    try:
        return thunk()
    except Exception as error:
        return {"built": {"$raised": raised(error)}}


def reversed_orders(orders: Mapping[Any, tuple[str, ...]]) -> dict[Any, tuple[str, ...]]:
    """Every cycle's order turned round: CT becomes TC."""
    return {key: tuple(reversed(order)) for key, order in orders.items()}


def whole(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The generators' rows with whole-number outcomes, so both routes hold the same integers."""
    return [
        {
            **row,
            "sales": round(row["sales"]),
            "revenue": round(row["revenue"]),
            "forecast": round(row["forecast"]),
            "converted": int(row["converted"]),
        }
        for row in rows
    ]


def declared(study: Study, design: Mapping[str, Any], **options: Any) -> dict[str, Any]:
    """Bind a hand-written ``design`` over the study's relations; what the declaration allows."""
    with warehouse(study.tables(), *study.sql) as con:
        return read(con, definitions(design, study.identification, **options))


def with_plan(plan: Mapping[str, Any], study: Study | None = None, **reading: Any) -> Any:
    """The study with ``plan`` written into the experiment, in the warehouse only."""
    chosen = small() if study is None else study
    return replace(chosen, options={**chosen.options, "plan": dict(plan)}).in_warehouse(**reading)


THREE_ARMS = Randomized(control_group="A")


def three_arm_study(**more: Any) -> Study:
    assignment = fixed_count(3, {"B": 1, "C": 1}, "unit_cycle")
    arms = shuffled(4, 8, ("A", "B", "C"), seed=5, shared=False)
    return small(assignment, THREE_ARMS, arms=arms, effects={"B": 2.0, "C": -1.0}, **more)


# --------------------------------------------------------------------------------------
# Plans: level, side and roles, as the experiment's ``plan`` declares them
# --------------------------------------------------------------------------------------


@call("option.plan_alpha", "Test level: default, typical, both ends, just outside each end")
def _() -> Any:
    study = small()
    out = {
        "default": study.both(),
        "0.1": replace(
            study,
            options={"plan": {"primary": "sales", "alpha": 0.1}},
            binding={"plan": AnalysisPlan(primary="sales", alpha=0.1)},
        ).both(),
    }
    for name, alpha in (
        ("1e-12", 1e-12),
        ("0.999999", 0.999999),
        ("zero", 0),
        ("one", 1),
        ("negative", -0.05),
        ("above_one", 1.5),
        ("text", "0.05"),
        ("true", True),
    ):
        out[name] = with_plan({"primary": "sales", "alpha": alpha}, study)
    return out


@call("option.plan_alpha_split", "Level split over metrics and arms, and acting alone")
def _() -> Any:
    two_metrics = ("sales", "converted")
    return {
        "one_metric_one_arm": with_plan({"primary": "sales", "alpha": 0.1}),
        "two_metrics": with_plan(
            {"primary": list(two_metrics), "alpha": 0.1}, small(metrics=two_metrics)
        ),
        "one_metric_two_arms": with_plan({"primary": "sales", "alpha": 0.1}, three_arm_study()),
        "two_metrics_two_arms": with_plan(
            {"primary": list(two_metrics), "alpha": 0.1}, three_arm_study(metrics=two_metrics)
        ),
        "primary_and_guardrail": with_plan(
            {
                "primary": "sales",
                "guardrails": [{"metric": "converted", "margin_abs": 0.2}],
                "alpha": 0.1,
            },
            small(
                metrics=two_metrics,
                options={"metric_changes": {"converted": {"preferred_direction": "increase"}}},
            ),
        ),
    }


@call("option.plan_alternative", "Each side of the test on a mean and a conversion")
def _() -> Any:
    study = small(metrics=("sales", "converted"))
    out = {}
    for side in ("two-sided", "greater", "less"):
        plan = {"primary": ["sales", "converted"], "alternative": side}
        out[side] = replace(
            study,
            options={"plan": plan},
            binding={"plan": AnalysisPlan(primary=["sales", "converted"], alternative=side)},
        ).both(full=True)
    out["unknown_side"] = with_plan({"primary": "sales", "alternative": "both"}, study)
    return out


@call("option.plan_roles", "Primaries, guardrails with margins, directions; roles not offered")
def _() -> Any:
    names = ("sales", "converted", "revenue_per_visit", "adjusted_sales")
    directions = {
        "sales": {"preferred_direction": "increase"},
        "converted": {"preferred_direction": "increase"},
        "revenue_per_visit": {"preferred_direction": "decrease"},
        "adjusted_sales": {"preferred_direction": "increase"},
    }
    study = small(units=6, metrics=names, options={"metric_changes": directions})
    adjusted = {"metric": "adjusted_sales", "decision_method": CUPED, "margin_abs": 1.0}
    mean_only = small(options={"metric_changes": directions})
    return {
        "guardrails_with_absolute_margins": with_plan(
            {
                "primary": "sales",
                "guardrails": [
                    {"metric": "revenue_per_visit", "margin_abs": 0.5},
                    adjusted,
                    {"metric": "converted", "margin_abs": 0.2},
                ],
            },
            study,
            full=True,
        ),
        "margin_on_the_metric": with_plan(
            {"primary": "sales", "guardrails": ["converted"]},
            small(
                metrics=("sales", "converted"),
                options={
                    "metric_changes": {
                        "converted": {"preferred_direction": "increase", "margin_abs": 0.2}
                    }
                },
            ),
        ),
        "direction_with_matching_side": with_plan(
            {"primary": "sales", "alternative": "greater"}, mean_only, full=True
        ),
        "direction_against_side": with_plan({"primary": "sales", "alternative": "less"}, mean_only),
        "guardrail_without_margin": with_plan(
            {"primary": "sales", "guardrails": ["converted"]},
            small(metrics=("sales", "converted"), options={"metric_changes": directions}),
        ),
        "guardrail_without_direction": with_plan(
            {"primary": "sales", "guardrails": [{"metric": "converted", "margin_abs": 0.2}]},
            small(metrics=("sales", "converted")),
        ),
        "relative_margin": with_plan(
            {"primary": "sales", "guardrails": [{"metric": "converted", "margin": 0.1}]},
            small(metrics=("sales", "converted"), options={"metric_changes": directions}),
        ),
        "secondaries": with_plan(
            {"primary": "sales", "secondaries": ["converted"]},
            small(metrics=("sales", "converted")),
        ),
        "no_primary": with_plan(
            {"guardrails": [{"metric": "sales", "margin_abs": 1.0}]}, mean_only
        ),
        "empty_plan": with_plan({}),
        "undeclared_metric": with_plan({"primary": "other"}),
        "metric_twice": with_plan({"primary": ["sales", "sales"]}),
    }


# --------------------------------------------------------------------------------------
# The declared design: order law, window, horizon, columns, relations, event coverage
# --------------------------------------------------------------------------------------


def window_design(**steps: int) -> dict[str, Any]:
    """An independent-order design with the window written as given, valid or not."""
    return declaration(
        {"sequence": {"scheme": "independent_bernoulli_order"}, "window": steps}, cycles=4
    )


@call("option.window_steps", "Washout, observation, carryover and burn-out: ends and just outside")
def _() -> Any:
    out = {}
    for name, win in (
        ("defaults", {}),
        ("washout_3", {"washout": 3}),
        ("observation_4", {"observation": 4}),
        ("carryover_at_its_largest", {"observation": 3, "carryover": 2}),
        ("burnout_2", {"burnout": 2}),
        ("everything", {"washout": 2, "observation": 3, "carryover": 1, "burnout": 1}),
    ):
        out[name] = small(independent(0.5, **win)).both()
    study = small()
    for name, steps in (
        ("observation_zero", {"washout_steps": 0, "observation_steps": 0}),
        (
            "carryover_equals_observation",
            {"washout_steps": 0, "observation_steps": 2, "carryover_order": 2},
        ),
        ("washout_negative", {"washout_steps": -1, "observation_steps": 1}),
        ("burnout_negative", {"washout_steps": 0, "observation_steps": 1, "burnout_steps": -1}),
        ("carryover_negative", {"washout_steps": 0, "observation_steps": 1, "carryover_order": -1}),
        ("washout_fraction", {"washout_steps": 0.5, "observation_steps": 1}),
        ("observation_omitted", {"washout_steps": 0}),
        ("window_omitted", {}),
        ("unknown_window_field", {"washout_steps": 0, "observation_steps": 1, "cooldown": 1}),
    ):
        out[name] = declared(study, window_design(**steps))
    return out


def law_design(sequence: Mapping[str, Any], cycles: int = 4, **assignment: Any) -> dict[str, Any]:
    window_steps = {"washout_steps": 0, "observation_steps": 1}
    return declaration({"sequence": dict(sequence), "window": window_steps, **assignment}, cycles)


@call("option.order_probability", "probability_ct: default, typical, near both ends, outside")
def _() -> Any:
    mostly_ct = paired_orders(6, 4, shared=False, flip=4)
    all_ct = dict.fromkeys(mostly_ct, ("control", "treatment"))
    out = {
        "independent_0.25": small(
            independent(0.25), arms=reversed_orders(mostly_ct), units=6
        ).both(),
        "independent_0.9": small(independent(0.9), arms=mostly_ct, units=6).both(),
        "independent_0.999_every_cycle_ct": small(independent(0.999), arms=all_ct, units=6).both(),
        "independent_0.5_every_cycle_ct": small(independent(0.5), arms=all_ct, units=6).both(),
    }
    out["shared_0.3"] = small(
        shared_order(0.3), arms=paired_orders(3, 10, shared=True, flip=2), units=3
    ).both()
    study = small()
    for scheme in ("independent_bernoulli_order", "shared_schedule"):
        for name, value in (
            ("omitted", None),
            ("zero", 0),
            ("one", 1),
            ("negative", -0.1),
            ("above_one", 1.2),
            ("text", "half"),
        ):
            sequence = {"scheme": scheme, **({} if value is None else {"probability_ct": value})}
            out[f"{scheme}.{name}"] = declared(study, law_design(sequence))
    return out


@call("option.fixed_counts", "periods_per_cycle and treated_periods: ends and outside")
def _() -> Any:
    def counted(periods: int, treated: int, grain: str) -> Any:
        pattern = ("treatment",) * treated + ("control",) * (periods - treated)
        arms = shuffled(4, 8, pattern, seed=31 + periods, shared=grain == "shared_block")
        design = allocation(treatment=treated / periods)
        return tried(
            lambda: small(fixed_count(periods, treated, grain), design, arms=arms).both(health=True)
        )

    out = {
        "1_of_3_unit_cycle": counted(3, 1, "unit_cycle"),
        "4_of_5_unit_cycle": counted(5, 4, "unit_cycle"),
        "1_of_5_shared_block": counted(5, 1, "shared_block"),
        "3_of_6_shared_block": counted(6, 3, "shared_block"),
    }
    study = small()
    out["two_periods"] = declared(
        study,
        law_design(
            {"scheme": "fixed_count", "treated_periods": 1, "independence_unit": "unit_cycle"},
            periods_per_cycle=2,
        ),
    )
    for name, sequence, periods in (
        ("treated_zero", {"treated_periods": 0}, 3),
        ("treated_all", {"treated_periods": 3}, 3),
        ("treated_more_than_periods", {"treated_periods": 4}, 3),
        ("treated_fraction", {"treated_periods": 1.5}, 3),
        ("treated_omitted", {}, 3),
        ("one_period", {"treated_periods": 1}, 1),
        ("periods_omitted", {"treated_periods": 1}, None),
        ("independence_unit_unknown", {"treated_periods": 1, "independence_unit": "store"}, 3),
        ("independence_unit_omitted", {"treated_periods": 1}, 3),
        ("per_arm_one_arm", {"treated_periods": {"B": 1}}, 3),
        ("per_arm_no_control_period", {"treated_periods": {"B": 2, "C": 1}}, 3),
        ("per_arm_zero_count", {"treated_periods": {"B": 0, "C": 1}}, 3),
    ):
        more = {} if periods is None else {"periods_per_cycle": periods}
        full = {"independence_unit": "unit_cycle", **sequence}
        if name == "independence_unit_omitted":
            del full["independence_unit"]
        out[name] = declared(study, law_design({"scheme": "fixed_count", **full}, **more))
    return out


@call("option.window_probability", "Coin per window: probability_treated ends and outside")
def _() -> Any:
    def flipped(probability: float, grain: str, *, declared_allocation: bool) -> Any:
        arms = flips(
            5, 16, {"treatment": probability}, control="control", shared=grain == "shared_block"
        )
        design = (
            allocation(treatment=probability)
            if declared_allocation
            else Randomized(control_group="control")
        )
        return small(coin(probability, grain), design, arms=arms).both(health=True)

    out = {
        "0.5_unit_derived_allocation": flipped(0.5, "unit_cycle", declared_allocation=False),
        "0.3_unit_declared_allocation": flipped(0.3, "unit_cycle", declared_allocation=True),
        "0.7_shared_derived_allocation": flipped(0.7, "shared_block", declared_allocation=False),
    }
    study = small(
        coin(0.5, "unit_cycle"),
        Randomized(control_group="control"),
        arms=flips(4, 12, {"treatment": 0.5}, control="control", shared=False),
    )
    for name, sequence in (
        ("omitted", {}),
        ("zero", {"probability_treated": 0}),
        ("one", {"probability_treated": 1}),
        ("above_one", {"probability_treated": 1.5}),
        ("per_arm", {"probability_treated": {"B": 0.2, "C": 0.2}}),
        ("per_arm_one_arm", {"probability_treated": {"B": 0.2}}),
        ("per_arm_total_one", {"probability_treated": {"B": 0.5, "C": 0.5}}),
    ):
        out[name] = declared(
            study,
            law_design(
                {"scheme": "bernoulli_window", "independence_unit": "unit_cycle", **sequence},
                cycles=12,
            ),
        )
    out["allocation_disagrees_with_probability"] = replace(
        study, identification=allocation(treatment=0.3)
    ).in_warehouse()
    out["schedule_logs_two_treatment_arms"] = replace(
        study, sql=("UPDATE analytics.schedule SET \"group\" = 'other' WHERE cycle = 3",)
    ).in_warehouse()
    out["schedule_logs_only_control"] = replace(
        study, sql=("UPDATE analytics.schedule SET \"group\" = 'control'",)
    ).in_warehouse()
    return out


@call("option.cycles", "Declared horizon against the logged cycles; values that are no horizon")
def _() -> Any:
    study = small(cycles=4)
    one = small(cycles=1, units=6)
    out = {
        "as_logged": study.both(),
        "one_cycle": one.both(),
        "more_than_logged": declared(study, declaration(study.assignment, 5)),
        "fewer_than_logged": declared(study, declaration(study.assignment, 3)),
    }
    for name, cycles in (
        ("zero", 0),
        ("negative", -1),
        ("true", True),
        ("float", 4.0),
        ("text", "4"),
        ("null", None),
    ):
        out[name] = declared(study, declaration(study.assignment, cycles))
    design = declaration(study.assignment, 4)
    del design["cycles"]
    out["omitted"] = declared(study, design)
    return out


RENAMED = {
    "unit": "store_id",
    "cycle": "block",
    "period": "position",
    "step": "tick",
    "group": "arm",
}


def renamed(study: Study, names: Mapping[str, str] = RENAMED) -> tuple[str, ...]:
    """Statements that rename the role columns of every relation of ``study``."""
    tables = {
        "roster": ("unit",),
        "schedule": ("unit", "cycle", "period", "group"),
        "observations": ("unit", "cycle", "period", "step"),
        "forecasts": ("unit", "cycle", "period"),
    }
    return tuple(
        f'ALTER TABLE {SCHEMA}.{table} RENAME COLUMN "{role}" TO "{names[role]}"'
        for table, roles in tables.items()
        if table != "forecasts" or study.adjusted
        for role in roles
        if role in names
    )


@call("option.columns", "Role columns: defaults, renamed, partly renamed, null roles, overlaps")
def _() -> Any:
    study = small(independent(0.5, washout=1, observation=1), metrics=FULL_NAMES, units=6)
    design = declaration(study.assignment, 4, forecasts=f"{SCHEMA}.forecasts")
    everything = {"metrics": FULL_NAMES}

    def named(columns: Any, names: Mapping[str, str], **options: Any) -> Any:
        moved = replace(study, sql=renamed(study, names))
        return declared(moved, {**design, "columns": columns}, **everything, **options)

    partly = {"unit": "store_id", "group": "arm"}
    out = {
        "defaults_omitted": study.both(),
        "all_renamed": named(RENAMED, RENAMED, entity="store_id"),
        "unit_and_group_renamed": named(partly, partly),
        "empty_mapping": named({}, {}),
        "columns_null": named(None, {}),
        "renamed_but_not_declared": named({}, partly),
        "declared_but_not_renamed": named(partly, {}),
        "two_roles_one_column": named({"cycle": "period"}, {}),
        "group_named_like_unit": named({"group": "unit"}, {}),
        "unknown_role": named({"arm": "group"}, {}),
        "period_null_on_an_order_law": named({"period": None}, {}),
        "step_null_on_a_two_step_window": named({"step": None}, {}),
        "timestamp_without_calendar": named({"timestamp": "event_at"}, {}),
        "role_not_text": named({"unit": 3}, {}),
        "unit_null": named({"unit": None}, {}),
    }
    windows = small(
        coin(0.5, "unit_cycle"),
        Randomized(control_group="control"),
        arms=flips(4, 12, {"treatment": 0.5}, control="control", shared=False),
    )
    flat = replace(windows, rows=without_period(windows.rows))
    held = declaration(flat.assignment, 12)
    out["window_law.period_and_step_null"] = flat.both()
    out["window_law.period_null_step_declared"] = declared(
        flat, {**held, "columns": {"period": None}}
    )
    out["window_law.period_column_all_zero"] = windows.both()
    out["window_law.period_null_but_a_period_column_exists"] = declared(
        windows, {**held, "columns": {"period": None, "step": None}}
    )
    two_step = small(
        coin(0.5, "unit_cycle", washout=1, observation=1),
        Randomized(control_group="control"),
        arms=flips(4, 12, {"treatment": 0.5}, control="control", shared=False),
    )
    out["window_law.step_null_with_washout"] = declared(
        replace(two_step, rows=without_period(two_step.rows)),
        {**declaration(two_step.assignment, 12), "columns": {"period": None, "step": None}},
    )
    return out


@call("option.relations", "Relation names: one to three parts, a mapping, views, odd names")
def _() -> Any:
    study = small()
    views = (
        "CREATE VIEW main.roster AS SELECT * FROM analytics.roster",
        'CREATE VIEW analytics."Order Steps" AS SELECT * FROM analytics.observations',
        "CREATE VIEW analytics.doubled AS "
        "SELECT * FROM analytics.observations UNION ALL SELECT * FROM analytics.observations",
    )
    held = replace(study, sql=views)

    def located(**relations: Any) -> Any:
        return declared(held, declaration(study.assignment, 4, **relations))

    return {
        "two_part": located(),
        "one_part_default_schema": located(roster="roster"),
        "three_part": located(roster="memory.analytics.roster"),
        "mapping": located(roster={"name": "roster", "schema": "analytics"}),
        "mapping_with_catalog": located(
            roster={"name": "roster", "schema": "analytics", "catalog": "memory"}
        ),
        "name_with_a_space_in_a_mapping": located(
            observations={"name": "Order Steps", "schema": "analytics"}
        ),
        "a_view_that_repeats_every_row": located(observations="analytics.doubled"),
        "four_parts": located(roster="a.b.c.d"),
        "empty_name": located(roster=""),
        "unknown_table": located(roster="analytics.absent"),
        "unknown_schema": located(schedule="elsewhere.schedule"),
        "unknown_mapping_field": located(roster={"name": "roster", "database": "analytics"}),
        "not_a_name": located(roster=3),
        "roster_omitted": located(roster=None),
        "sql_in_place_of_a_name": located(roster="SELECT unit FROM analytics.roster"),
    }


@call("option.complete_event_metrics", "Which metrics count an absent step as zero")
def _() -> Any:
    names = ("sales", "converted", "revenue_per_visit")
    base = small(units=6, metrics=names)
    gap = [
        {**row, "$absent": (row["unit"], row["cycle"], row["period"]) == ("u01", 2, 1)}
        for row in whole(base.rows)
    ]
    sparse = replace(base, rows=gap)
    out = {
        "none_declared": sparse.both(),
        "mean_only": replace(sparse, complete=("sales",)).both(),
        "mean_and_conversion": replace(sparse, complete=("sales", "converted")).both(),
        "ratio_named_too": replace(sparse, complete=names).in_warehouse(),
        "nothing_absent": replace(base, rows=whole(base.rows), complete=names).in_warehouse(),
    }
    study = small()
    design = declaration(study.assignment, 4)
    for name, listed in (
        ("metric_not_in_the_plan", ["converted"]),
        ("unknown_metric", ["other"]),
        ("same_metric_twice", ["sales", "sales"]),
        ("a_single_name", "sales"),
        ("not_names", [1]),
        ("empty", []),
    ):
        out[name] = declared(study, {**design, "complete_event_metrics": listed})
    return out


# --------------------------------------------------------------------------------------
# Column types of the facts, keys and forecasts
# --------------------------------------------------------------------------------------

COUNTED = ("sales", "converted", "revenue_per_visit")


def counts(metrics: tuple[str, ...] = COUNTED, *, units: int = 6, **more: Any) -> Study:
    """Whole-number outcomes on the independent order with a washout step."""
    base = small(independent(0.5, washout=1, observation=2), units=units, metrics=metrics)
    return replace(base, rows=whole(base.rows), **more)


def stored_as(study: Study, **types: str) -> Study:
    return replace(study, types={**study.types, "observations": types})


@call("metric.fact_types", "Exact fact column types accepted; floating and other types refused")
def _() -> Any:
    # Values below 100, discarded steps included, so the narrowest types hold them.
    wide = counts(("sales", "revenue_per_visit"))
    study = replace(
        wide,
        rows=[
            {**row, **{name: abs(row[name]) % 90 for name in ("sales", "revenue", "visits")}}
            for row in wide.rows
        ],
    )
    out = {}
    for kind in (
        "TINYINT",
        "SMALLINT",
        "INTEGER",
        "BIGINT",
        "HUGEINT",
        "UTINYINT",
        "USMALLINT",
        "UINTEGER",
        "UBIGINT",
        "DECIMAL(9,0)",
        "DECIMAL(18,3)",
        "DECIMAL(38,10)",
    ):
        out[kind] = stored_as(study, sales=kind, revenue=kind, visits=kind).both()
    mean = replace(study, metrics=("sales",))
    for kind in ("FLOAT", "DOUBLE", "VARCHAR", "BOOLEAN"):
        out[f"mean_{kind}"] = stored_as(mean, sales=kind).in_warehouse()
    out["ratio_numerator_DOUBLE"] = stored_as(study, revenue="DOUBLE").in_warehouse()
    out["ratio_denominator_FLOAT"] = stored_as(study, visits="FLOAT").in_warehouse()
    out["float_fact_of_a_metric_not_in_the_plan"] = stored_as(
        replace(study, metrics=("sales",)), revenue="DOUBLE"
    ).in_warehouse()
    return out


def converting(values: Mapping[bool, Any], kind: str, *, frame: bool = True) -> Any:
    """A conversion fact holding ``values[False]`` and ``values[True]`` in a ``kind`` column."""
    study = counts(("converted",))
    rows = [{**row, "converted": values[bool(row["converted"])]} for row in study.rows]
    held = stored_as(replace(study, rows=rows), converted=kind)
    return held.both() if frame else held.in_warehouse()


@call("metric.conversion_types", "Conversion facts: boolean, 0/1, other numbers, decimals")
def _() -> Any:
    return {
        "BOOLEAN": converting({False: False, True: True}, "BOOLEAN"),
        "TINYINT_0_1": converting({False: 0, True: 1}, "TINYINT"),
        "BIGINT_0_1": converting({False: 0, True: 1}, "BIGINT"),
        "BIGINT_0_3": converting({False: 0, True: 3}, "BIGINT"),
        "BIGINT_negative": converting({False: 0, True: -1}, "BIGINT"),
        "BIGINT_1_2": converting({False: 1, True: 2}, "BIGINT"),
        "DECIMAL_0_1": converting({False: Decimal(0), True: Decimal(1)}, "DECIMAL(5,2)"),
        "DECIMAL_half": converting({False: Decimal(0), True: Decimal("0.5")}, "DECIMAL(5,2)"),
        "DOUBLE": converting({False: 0.0, True: 1.0}, "DOUBLE", frame=False),
        "VARCHAR": converting({False: "no", True: "yes"}, "VARCHAR", frame=False),
    }


@call("metric.forecast_types", "Forecast value and clock column types")
def _() -> Any:
    study = counts(("sales", "adjusted_sales"))
    stamp = datetime(2025, 1, 1, 12)
    later = datetime(2025, 1, 2, 12)
    out = {}
    for kind in ("BIGINT", "DECIMAL(12,2)", "DOUBLE", "FLOAT", "HUGEINT", "SMALLINT"):
        out[kind] = replace(study, types={"forecasts": {"forecast": kind}}).both()
    for kind in ("VARCHAR", "BOOLEAN"):
        out[kind] = replace(study, types={"forecasts": {"forecast": kind}}).in_warehouse()
    clocks = {
        "TIMESTAMP": (stamp, later),
        "TIMESTAMPTZ": (stamp.replace(tzinfo=UTC), later.replace(tzinfo=UTC)),
    }
    for kind, (before, after) in clocks.items():
        swapped = replace(
            study,
            sql=(
                "ALTER TABLE analytics.forecasts ALTER forecast_at TYPE "
                f"{kind} USING {literal(before)}::{kind}",
                "ALTER TABLE analytics.forecasts ALTER assigned_at TYPE "
                f"{kind} USING {literal(after)}::{kind}",
            ),
        )
        out[f"clocks_{kind}"] = swapped.in_warehouse()
    out["clocks_DATE_and_TIMESTAMP"] = replace(
        study, sql=("ALTER TABLE analytics.forecasts ALTER assigned_at TYPE TIMESTAMP",)
    ).in_warehouse()
    out["clocks_TIMESTAMP_and_TIMESTAMPTZ"] = replace(
        study,
        sql=(
            "ALTER TABLE analytics.forecasts ALTER forecast_at TYPE TIMESTAMP",
            "ALTER TABLE analytics.forecasts ALTER assigned_at TYPE TIMESTAMPTZ",
        ),
    ).in_warehouse()
    out["clocks_VARCHAR"] = replace(
        study,
        sql=(
            "ALTER TABLE analytics.forecasts ALTER forecast_at TYPE VARCHAR",
            "ALTER TABLE analytics.forecasts ALTER assigned_at TYPE VARCHAR",
        ),
    ).in_warehouse()
    return out


@call("metric.key_types", "Cycle, period, step and unit column types in each relation")
def _() -> Any:
    study = counts(("sales", "adjusted_sales"))

    def retyped(table: str, column: str, kind: str) -> Any:
        statement = f'ALTER TABLE analytics.{table} ALTER "{column}" TYPE {kind}'
        return replace(study, sql=(statement,)).in_warehouse()

    out = {}
    for table, columns in (
        ("schedule", ("cycle", "period")),
        ("observations", ("cycle", "period", "step")),
        ("forecasts", ("cycle", "period")),
    ):
        for column in columns:
            for kind in ("SMALLINT", "HUGEINT", "DECIMAL(9,0)", "DOUBLE", "VARCHAR", "BOOLEAN"):
                out[f"{table}.{column}.{kind}"] = retyped(table, column, kind)
    numbered = tuple(
        f"UPDATE analytics.{table} SET unit = substr(unit, 2)"
        for table in ("roster", "schedule", "observations", "forecasts")
    )
    for table in ("roster", "schedule", "observations", "forecasts"):
        out[f"{table}.unit.INTEGER"] = replace(
            study,
            sql=(*numbered, f"ALTER TABLE analytics.{table} ALTER unit TYPE INTEGER"),
        ).in_warehouse()
    out["every_unit_INTEGER"] = replace(
        study,
        sql=(
            *numbered,
            *(
                f"ALTER TABLE analytics.{table} ALTER unit TYPE INTEGER"
                for table in ("roster", "schedule", "observations", "forecasts")
            ),
        ),
    ).in_warehouse()
    out["schedule.group.INTEGER"] = replace(
        study,
        sql=(
            "UPDATE analytics.schedule SET \"group\" = CASE \"group\" WHEN 'control' THEN '0' "
            "ELSE '1' END",
            'ALTER TABLE analytics.schedule ALTER "group" TYPE INTEGER',
        ),
    ).in_warehouse()
    return out


# --------------------------------------------------------------------------------------
# Numeric edges: no variance, exact large values, overflow, row order
# --------------------------------------------------------------------------------------


def remade(study: Study, **columns: Callable[[Mapping[str, Any]], Any]) -> Study:
    """The study with outcome columns recomputed from each row."""
    return replace(
        study,
        rows=[{**row, **{name: make(row) for name, make in columns.items()}} for row in study.rows],
    )


def treated(row: Mapping[str, Any]) -> int:
    return int(row["group"] != "control")


@call("numeric.zero_variance", "Constant effects: a point with no standard error or test")
def _() -> Any:
    study = counts(COUNTED)
    constant = remade(
        study,
        sales=lambda row: 10 + 2 * treated(row),
        converted=lambda row: treated(row),
        revenue=lambda row: 6 + 2 * treated(row),
        visits=lambda row: 2,
    )
    by_unit = remade(study, sales=lambda row: 10 + 5 * int(row["unit"][1:]) + 2 * treated(row))
    return {
        "everything_constant": constant.both(),
        "constant_effect_units_differ": replace(by_unit, metrics=("sales",)).both(),
        "no_effect_no_spread": replace(
            remade(study, sales=lambda row: 7, converted=lambda row: 0),
            metrics=("sales", "converted"),
        ).both(),
        "everyone_converts": replace(
            remade(study, converted=lambda row: 1), metrics=("converted",)
        ).both(),
    }


@call("numeric.large_integers", "Neighbouring integers above 2**53 and beyond 64 bits")
def _() -> Any:
    study = counts(("sales",))
    above = remade(study, sales=lambda row: 2**53 + 1 + row["sales"] + 2 * treated(row))
    wide = remade(study, sales=lambda row: 2**100 + row["sales"] + 2 * treated(row))
    return {
        "BIGINT_above_2_53": stored_as(above, sales="BIGINT").both(),
        "HUGEINT_above_2_53": stored_as(above, sales="HUGEINT").in_warehouse(),
        "DECIMAL_above_2_53": stored_as(above, sales="DECIMAL(38,0)").in_warehouse(),
        "HUGEINT_above_2_100": stored_as(wide, sales="HUGEINT").in_warehouse(),
        "BIGINT_near_its_largest": stored_as(
            remade(study, sales=lambda row: 2**62 - row["sales"] + treated(row)), sales="BIGINT"
        ).in_warehouse(),
        "UBIGINT_near_its_largest": stored_as(
            remade(study, sales=lambda row: 2**64 - 1 - row["sales"]), sales="UBIGINT"
        ).in_warehouse(),
    }


@call("numeric.decimals_and_offsets", "Fine decimals, large offsets and negative outcomes")
def _() -> Any:
    study = counts(("sales", "revenue_per_visit"))
    tenth = Decimal("0.0000000001")
    fine = remade(study, sales=lambda row: Decimal(row["sales"]) * tenth)
    offset = remade(study, sales=lambda row: Decimal(10**12) + Decimal(row["sales"]) / 1000)
    negative = remade(study, sales=lambda row: -row["sales"], revenue=lambda row: -row["revenue"])
    thirds = small(independent(0.5, washout=1, observation=2), units=6, metrics=FULL_NAMES)
    return {
        "DECIMAL_38_10_fine_steps": stored_as(fine, sales="DECIMAL(38,10)").both(),
        "DECIMAL_18_3_offset_1e12": stored_as(offset, sales="DECIMAL(18,3)").both(),
        "DECIMAL_20_6_offset_1e12": stored_as(offset, sales="DECIMAL(20,6)").in_warehouse(),
        "negative_outcomes": negative.both(),
        "generator_values_as_DECIMAL_18_3": thirds.both(),
        "generator_values_as_DECIMAL_9_3": stored_as(
            thirds, sales="DECIMAL(9,3)", revenue="DECIMAL(9,3)"
        ).in_warehouse(),
        "rounded_to_DECIMAL_18_1": stored_as(thirds, sales="DECIMAL(18,1)").in_warehouse(),
    }


@call("numeric.overflow", "Period totals too large for the warehouse's sum, located by period")
def _() -> Any:
    study = counts(("sales", "revenue_per_visit"), units=4)
    huge = 10**38 - 1

    def spiked(column: str, kind: str, first: int, second: int | None = None, **where: Any) -> Any:
        """One period whose two retained steps hold ``first`` and ``second`` (the same if omitted)."""
        target = {"unit": "u02", "cycle": 1, "period": 1, **where}
        steps = {1: first, 2: first if second is None else second}

        def make(row: Mapping[str, Any]) -> Any:
            hit = all(row[key] == wanted for key, wanted in target.items()) and row["step"] >= 1
            return steps[row["step"]] if hit else row[column]

        return stored_as(remade(study, **{column: make}), **{column: kind}).in_warehouse()

    return {
        "DECIMAL_38_0_two_steps_exceed_38_digits": spiked("sales", "DECIMAL(38,0)", huge),
        "DECIMAL_38_0_total_at_38_digits": spiked("sales", "DECIMAL(38,0)", huge, 0),
        "DECIMAL_18_3_two_steps_exceed_18_digits": spiked("sales", "DECIMAL(18,3)", 10**15 - 1),
        "BIGINT_two_steps_exceed_64_bits": spiked("sales", "BIGINT", 2**63 - 1),
        "HUGEINT_total_below_1e36": spiked("sales", "HUGEINT", 2**118),
        "HUGEINT_total_above_1e36": spiked("sales", "HUGEINT", 2**119),
        "HUGEINT_two_steps_exceed_127_bits": spiked("sales", "HUGEINT", 2**126),
        "HUGEINT_largest_value_in_one_row": spiked("sales", "HUGEINT", 2**127 - 1, 0),
        "ratio_numerator_exceeds_38_digits": spiked("revenue", "DECIMAL(38,0)", huge),
        "ratio_numerator_above_1e36": spiked("revenue", "HUGEINT", 2**119),
        "ratio_denominator_exceeds_127_bits": spiked("visits", "HUGEINT", 2**126),
        "overflow_only_in_a_discarded_step": stored_as(
            remade(study, sales=lambda row: 2**126 if row["step"] == 0 else row["sales"]),
            sales="HUGEINT",
        ).in_warehouse(),
        "two_units_overflow_first_in_roster_order": stored_as(
            remade(
                study,
                sales=lambda row: 2**119 if row["unit"] in ("u03", "u01") else row["sales"],
            ),
            sales="HUGEINT",
        ).in_warehouse(),
    }


@call("numeric.row_order", "Rows, log and roster stored in another order give the same readout")
def _() -> Any:
    study = counts(FULL_NAMES)
    mixed = Random(4)

    def reordered(table: str) -> str:
        key = mixed.randrange(1, 1000)
        return (
            f"CREATE OR REPLACE TABLE analytics.{table} AS SELECT * FROM analytics.{table} "
            f"ORDER BY hash(unit, {key}), hash(rowid, {key})"
        )

    tables = ("roster", "schedule", "observations", "forecasts")
    sorted_out = study.in_warehouse()
    shuffled_out = replace(study, sql=tuple(reordered(table) for table in tables)).in_warehouse()
    return {
        "as_generated": sorted_out,
        "reordered": shuffled_out,
        "readouts_identical": flatten(sorted_out["readout"]) == flatten(shuffled_out["readout"]),
    }


@call("numeric.ratio_denominators", "Ratio with a zero, weak or negative denominator")
def _() -> Any:
    study = counts(("revenue_per_visit",))
    return {
        "zero_in_treatment": remade(
            study, visits=lambda row: 0 if treated(row) else row["visits"]
        ).both(),
        "zero_everywhere": remade(study, visits=lambda row: 0).both(),
        "zero_in_one_unit": remade(
            study, visits=lambda row: 0 if row["unit"] == "u00" else row["visits"]
        ).both(),
        "weak_in_control": remade(
            study,
            visits=lambda row: (
                row["visits"]
                if treated(row)
                else (row["cycle"] % 2) * (1 + 40 * (row["unit"] == "u00"))
            ),
        ).both(),
        "negative_denominator": remade(study, visits=lambda row: -row["visits"]).both(),
        "zero_numerator": remade(study, revenue=lambda row: 0).both(),
    }


@call("numeric.rows_per_step", "Several rows in one step: summed, any for a conversion, one null")
def _() -> Any:
    study = counts(COUNTED)
    twice = (
        "INSERT INTO analytics.observations SELECT * FROM analytics.observations WHERE unit = 'u01'",
    )
    split_rows = (
        "INSERT INTO analytics.observations "
        "SELECT unit, cycle, period, step, 0, FALSE, 0, 0 FROM analytics.observations "
        "WHERE unit = 'u02'",
    )
    one_null = (
        "INSERT INTO analytics.observations "
        "SELECT unit, cycle, period, step, NULL, NULL, NULL, NULL FROM analytics.observations "
        "WHERE unit = 'u02' AND cycle = 1 AND period = 0 AND step = 1",
    )
    kinds = {"sales": "BIGINT", "converted": "BOOLEAN", "revenue": "BIGINT", "visits": "BIGINT"}
    held = stored_as(remade(study, converted=lambda row: bool(row["converted"])), **kinds)
    return {
        "one_row_per_step": held.in_warehouse(),
        "a_unit_repeated": replace(held, sql=twice).in_warehouse(),
        "extra_zero_rows": replace(held, sql=split_rows).in_warehouse(),
        "a_null_among_the_rows_of_a_step": replace(held, sql=one_null).in_warehouse(),
        "a_null_among_the_rows_of_a_complete_feed": replace(
            held, sql=one_null, complete=("sales", "converted")
        ).in_warehouse(),
    }


# --------------------------------------------------------------------------------------
# Unobserved responses and forecasts: every way a row comes back without a number
# --------------------------------------------------------------------------------------


def at(unit: str, cycle: int, period: int, step: int | None = None) -> Callable[[Any], bool]:
    def here(row: Mapping[str, Any]) -> bool:
        key = (row["unit"], row["cycle"], row.get("period", 0))
        return key == (unit, cycle, period) and (step is None or row["step"] == step)

    return here


def absent(study: Study, *where: Callable[[Any], bool]) -> Study:
    return replace(
        study,
        rows=[{**row, "$absent": any(test(row) for test in where)} for row in study.rows],
    )


def nulled(study: Study, columns: tuple[str, ...], *where: Callable[[Any], bool]) -> Study:
    blank = dict.fromkeys(columns)
    return replace(
        study,
        rows=[{**row, **blank} if any(test(row) for test in where) else row for row in study.rows],
    )


@call("missing.absent_steps", "Absent rows: retained or discarded, complete feed or not, counts")
def _() -> Any:
    study = counts(COUNTED)
    retained, washout = at("u01", 2, 1, 1), at("u01", 2, 1, 0)
    several = (at("u03", 0, 0), at("u01", 2, 1, 2), at("u01", 3, 0, 1))
    feed = ("sales", "converted")
    return {
        "one_retained_step": absent(study, retained).both(),
        "one_retained_step_complete_feed": replace(absent(study, retained), complete=feed).both(),
        "a_discarded_step": absent(study, washout).both(),
        "a_whole_period": absent(study, at("u01", 2, 1)).both(),
        "several_periods_first_key_and_count": absent(study, *several).both(),
        "several_periods_complete_feed": replace(absent(study, *several), complete=feed).both(),
        "a_whole_unit": absent(study, lambda row: row["unit"] == "u04").both(),
        "a_whole_unit_complete_feed": replace(
            absent(study, lambda row: row["unit"] == "u04"), complete=feed
        ).both(),
        "every_retained_step_complete_feed": replace(
            absent(study, lambda row: row["step"] >= 1), complete=feed
        ).in_warehouse(),
        "no_rows_at_all": replace(
            study, sql=("DELETE FROM analytics.observations",)
        ).in_warehouse(),
        "no_rows_at_all_complete_feed": replace(
            study, sql=("DELETE FROM analytics.observations",), complete=feed
        ).in_warehouse(),
    }


@call("missing.recorded_nulls", "A recorded null is unknown: by metric kind, step and feed")
def _() -> Any:
    study = counts(COUNTED)
    retained, washout = at("u01", 2, 1, 1), at("u01", 2, 1, 0)
    feed = ("sales", "converted")
    every = ("sales", "converted", "revenue", "visits")
    return {
        "null_sales": nulled(study, ("sales",), retained).both(),
        "null_sales_complete_feed": replace(
            nulled(study, ("sales",), retained), complete=feed
        ).both(),
        "null_conversion": nulled(study, ("converted",), retained).both(),
        "null_numerator": nulled(study, ("revenue",), retained).both(),
        "null_denominator": nulled(study, ("visits",), retained).both(),
        "null_in_a_discarded_step": nulled(study, every, washout).both(),
        "nulls_in_two_arms_first_key_and_count": nulled(
            study, every, retained, at("u00", 0, 0, 2), at("u03", 1, 1)
        ).both(),
        "null_and_absent_together_complete_feed": replace(
            absent(nulled(study, every, retained), at("u02", 0, 0, 1)), complete=feed
        ).both(),
        "every_value_null": stored_as(
            nulled(study, every, lambda row: True), **dict.fromkeys(every, "BIGINT")
        ).in_warehouse(),
    }


@call("missing.several_arms", "Three arms: an unobserved response loses only its own pairs")
def _() -> Any:
    base = three_arm_study(metrics=COUNTED)
    study = replace(base, rows=whole(base.rows))
    arm = {(row["unit"], row["cycle"], row["period"]): row["group"] for row in study.rows}
    first = {
        label: next(key for key, value in sorted(arm.items()) if value == label)
        for label in ("A", "B", "C")
    }
    every = ("sales", "converted", "revenue", "visits")
    return {
        "null_in_arm_B": nulled(study, every, at(*first["B"])).both(),
        "null_in_control": nulled(study, every, at(*first["A"])).both(),
        "absent_in_arm_C": absent(study, at(*first["C"])).both(),
        "absent_in_arm_C_complete_feed": replace(
            absent(study, at(*first["C"])), complete=("sales", "converted")
        ).both(),
        "nulls_in_B_and_C": nulled(study, every, at(*first["B"]), at(*first["C"])).both(),
        "null_denominator_in_arm_B": nulled(study, ("visits",), at(*first["B"])).both(),
    }


@call("missing.forecasts", "A missing forecast value withholds only the metrics that use it")
def _() -> Any:
    study = counts(("sales", "adjusted_sales"))
    here = "unit = 'u01' AND cycle = 2 AND period = 1"
    base = three_arm_study(metrics=("sales", "adjusted_sales"))
    arms = replace(base, rows=whole(base.rows))
    return {
        "null_forecast": nulled(study, ("forecast",), at("u01", 2, 1)).both(),
        "nan_in_a_DOUBLE_forecast": replace(
            study, sql=(f"UPDATE analytics.forecasts SET forecast = 'NaN' WHERE {here}",)
        ).in_warehouse(),
        "infinite_DOUBLE_forecast": replace(
            study, sql=(f"UPDATE analytics.forecasts SET forecast = 'Infinity' WHERE {here}",)
        ).in_warehouse(),
        "null_DECIMAL_forecast": replace(
            nulled(study, ("forecast",), at("u01", 2, 1)),
            types={"forecasts": {"forecast": "DECIMAL(12,2)"}},
        ).in_warehouse(),
        "every_forecast_null": nulled(study, ("forecast",), lambda row: True).in_warehouse(),
        "null_forecast_and_null_response": nulled(
            study, ("forecast", "sales"), at("u01", 2, 1)
        ).both(),
        "several_arms_null_forecast": nulled(arms, ("forecast",), at("u01", 2, 1)).both(),
        "constant_forecast": remade(study, forecast=lambda row: 5).both(),
    }


def shared_series(windows: int) -> Study:
    """One coin for the whole roster over ``windows`` alternating windows; an adjusted metric."""
    arms = {
        (f"u{unit:02d}", index): (("control", "treatment")[index % 2],)
        for unit in range(3)
        for index in range(windows)
    }
    base = small(
        coin(0.5, "shared_block"),
        Randomized(control_group="control"),
        arms=arms,
        metrics=("sales", "adjusted_sales"),
    )
    return replace(base, rows=whole(without_period(base.rows)))


@call("missing.window_law", "Coin per window: unobserved windows, forecast gaps, thin units")
def _() -> Any:
    names = ("sales", "converted", "adjusted_sales")
    base = small(
        coin(0.5, "unit_cycle", washout=1, observation=1),
        Randomized(control_group="control"),
        arms=flips(5, 16, {"treatment": 0.5}, control="control", shared=False),
        metrics=names,
    )
    study = replace(base, rows=whole(without_period(base.rows)))
    one = at("u01", 3, 0, 1)
    lopsided = remade(
        study,
        group=lambda row: "control" if row["unit"] == "u00" and row["cycle"] else row["group"],
    )
    return {
        "complete": study.both(health=True),
        "one_window_absent": absent(study, one).both(),
        "one_window_absent_complete_feed": replace(
            absent(study, one), complete=("sales", "converted")
        ).both(),
        "one_window_null": nulled(study, ("sales", "converted"), one).both(),
        "one_forecast_null": nulled(study, ("forecast",), at("u01", 3, 0)).both(),
        "a_unit_with_one_treated_window": lopsided.both(health=True),
        "one_shared_series_two_windows_per_arm": shared_series(4).both(health=True),
        "one_shared_series_three_windows_per_arm": shared_series(6).both(),
        "no_unit_with_two_windows_per_arm": replace(
            study, rows=[row for row in study.rows if row["cycle"] < 2]
        ).both(health=True),
    }


# --------------------------------------------------------------------------------------
# Timestamped events on a declared calendar
# --------------------------------------------------------------------------------------

START = datetime(2026, 3, 2, tzinfo=UTC)
HOUR = timedelta(hours=1)
OCCURRENCE = {"name": "occurrence", "column": None}
EVENT_METRICS = {
    "events": {"type": "mean", "fact": "occurrence", "aggregation": "count"},
}
METRICS.update(EVENT_METRICS)
SPECS["events"] = {"name": "events", "value_column": "one"}


def on_calendar(assignment: Any, step: timedelta = HOUR, start: datetime = START) -> Any:
    return assignment.model_copy(update={"calendar": SwitchbackCalendar(start=start, step=step)})


def event_study(
    assignment: Any = None,
    identification: Any = HALF,
    *,
    metrics: tuple[str, ...] = COUNTED,
    units: int = 5,
    arms: Any = None,
    effects: Any = None,
    **more: Any,
) -> Study:
    """Whole-number events, one at the middle of each step; ``one`` is 1 on every event."""
    law = (
        on_calendar(independent(0.5, washout=1, observation=2))
        if assignment is None
        else assignment
    )
    base = small(law, identification, units=units, arms=arms, effects=effects, metrics=metrics)
    rows = [{**row, "one": 1} for row in whole(base.rows)]
    options = {"facts": (*FACTS, OCCURRENCE)}
    return replace(base, rows=rows, options=options, **more)


def busier(study: Study) -> Study:
    """Extra valueless events in some treated steps, so the number of events differs by arm."""
    nothing = {"sales": 0, "converted": 0, "visits": 0, "revenue": 0, "one": 1}
    extra = [
        {"unit": row["unit"], "event_at": study.moment(row) + timedelta(seconds=copy), **nothing}
        for row in study.rows
        if row["group"] != "control" and not row.get("$absent")
        for copy in range(1, 1 + (int(row["unit"][1:]) + row["cycle"] + row["step"]) % 3)
    ]
    return replace(study, events=(*study.events, *extra))


def horizon_end(study: Study) -> datetime:
    calendar, win = study.assignment.calendar, study.assignment.window
    steps = study.cycles * study.assignment.periods_per_cycle * win.steps_per_period
    return calendar.start + calendar.step * steps


def stray(study: Study, moment: datetime, unit: str = "u01", **values: Any) -> dict[str, Any]:
    """One more event of the feed at ``moment``, with large values that show if it is counted."""
    base = {"sales": 500, "converted": 1, "visits": 100, "revenue": 700, "one": 1}
    return {"unit": unit, "event_at": moment, **base, **values}


@call("calendar.event_placement", "Events placed in steps: column type and session time zone")
def _() -> Any:
    names = ("sales", "converted", "revenue_per_visit", "events", "adjusted_sales")
    study = busier(event_study(metrics=names))
    naive = replace(study, types={"observations": {"event_at": "TIMESTAMP"}})
    new_york = ("SET TimeZone = 'America/New_York'",)
    return {
        "timestamptz": study.both(health=True, full=True),
        "timestamp_read_as_utc": naive.in_warehouse(),
        "timestamptz_session_in_new_york": replace(study, sql=new_york).in_warehouse(),
        "timestamp_session_in_new_york": replace(naive, sql=new_york).in_warehouse(),
        "complete_feed": replace(study, complete=("sales", "converted", "events")).both(),
    }


@call("calendar.boundaries_and_horizon", "Events on step boundaries and outside the horizon")
def _() -> Any:
    study = busier(event_study(metrics=("sales", "events"), complete=("sales", "events")))
    end, tick = horizon_end(study), timedelta(microseconds=1)
    # Step 7 of unit u01: cycle 0 has two periods of three steps, so step 7 is cycle 1, period 0.
    seventh = START + 7 * HOUR
    inside = replace(
        study,
        events=(
            stray(study, START, sales=1),
            stray(study, seventh, sales=10),
            stray(study, seventh - tick, sales=100),
            stray(study, seventh + HOUR - tick, sales=1000),
            stray(study, end - tick, sales=10000),
        ),
    )
    outside = replace(
        study,
        events=(
            stray(study, START - tick),
            stray(study, START - timedelta(days=30), unit="u00"),
            stray(study, end),
            stray(study, end + timedelta(days=365), unit="u02"),
            stray(study, end + tick, unit="u02"),
        ),
    )
    quiet = event_study(metrics=("sales", "events"), complete=("sales", "events"))
    sparse = absent(quiet, at("u01", 2, 1, 1), at("u03", 0, 0))
    return {
        "on_boundaries_inside": inside.both(),
        "outside_the_horizon": outside.both(),
        "outside_the_horizon_timestamp_column": replace(
            outside, types={"observations": {"event_at": "TIMESTAMP"}}
        ).in_warehouse(),
        "steps_without_events_complete_feed": sparse.both(),
        "steps_without_events": replace(sparse, complete=()).both(),
        "steps_without_events_first_missing_key": replace(
            absent(quiet, at("u03", 3, 1, 2), at("u00", 1, 0, 1)), complete=()
        ).both(),
    }


@call(
    "calendar.occurrence_and_value_facts", "Counting events, summing values, any-event conversion"
)
def _() -> Any:
    study = busier(event_study(metrics=("events", "sales", "converted", "revenue_per_visit")))
    doubled = replace(
        study,
        events=tuple(
            {**event, "sales": 0, "converted": 0, "revenue": 0, "visits": 0}
            for event in study.observations()
            if event["unit"] == "u02"
        ),
    )
    named = replace(
        study,
        metrics=("events", "sales"),
        sql=('ALTER TABLE analytics.observations RENAME COLUMN sales TO "__events"',),
        options={
            "facts": (
                {"name": "exposure", "column": None},
                {"name": "sale", "column": "__events"},
                OCCURRENCE,
            )
        },
    )
    unread = replace(
        study,
        metrics=("events",),
        sql=('ALTER TABLE analytics.observations RENAME COLUMN sales TO "__events"',),
    )
    upper = replace(
        study,
        metrics=("events", "sales"),
        sql=('ALTER TABLE analytics.observations RENAME COLUMN sales TO "__EVENTS"',),
        options={
            "facts": (
                {"name": "exposure", "column": None},
                {"name": "sale", "column": "__EVENTS"},
                OCCURRENCE,
            )
        },
    )
    return {
        "more_events_in_treated_steps": study.both(),
        "every_event_of_one_unit_twice": doubled.both(),
        "count_alone": replace(study, metrics=("events",)).both(),
        "value_column_named___events": named.in_warehouse(),
        "undeclared_column_named___events": unread.in_warehouse(),
        "value_column_named___EVENTS": upper.in_warehouse(),
        "count_of_a_fact_with_a_column": replace(
            study,
            metrics=("sales",),
            options={**study.options, "metric_changes": {"sales": {"aggregation": "count"}}},
        ).in_warehouse(),
        "sum_of_a_fact_without_a_column": replace(
            study,
            metrics=("events",),
            options={**study.options, "metric_changes": {"events": {"aggregation": "sum"}}},
        ).in_warehouse(),
        "conversion_of_a_fact_without_a_column": replace(
            study,
            metrics=("converted",),
            options={
                **study.options,
                "metric_changes": {"converted": {"fact": "occurrence"}},
            },
        ).in_warehouse(),
    }


@call("calendar.order_laws", "Each order law on a calendar: steps of 30 minutes, an hour, a day")
def _() -> Any:
    half_hour, day = timedelta(minutes=30), timedelta(days=1)
    names = ("sales", "converted", "adjusted_sales")
    shared = on_calendar(shared_order(0.5, washout=1, observation=1), day)
    counted = on_calendar(fixed_count(3, 1, "unit_cycle"), half_hour)
    three = on_calendar(
        fixed_count(3, {"B": 1, "C": 1}, "unit_cycle", washout=1, observation=1, burnout=1),
        half_hour,
    )
    windows = on_calendar(coin(0.5, "unit_cycle", washout=1, observation=1), HOUR)
    flat = event_study(
        windows,
        Randomized(control_group="control"),
        metrics=names,
        arms=flips(5, 16, {"treatment": 0.5}, control="control", shared=False),
    )
    offset = on_calendar(
        independent(0.5),
        timedelta(minutes=45),
        datetime.fromisoformat("2026-03-01T22:30:00-03:30"),
    )
    return {
        "shared_order_daily": event_study(
            shared, arms=paired_orders(3, 10, shared=True, flip=2), metrics=names
        ).both(),
        "fixed_count_30_minutes": event_study(
            counted,
            allocation(treatment=1 / 3),
            arms=shuffled(4, 8, ("control", "control", "treatment"), seed=41, shared=False),
            metrics=names,
        ).both(),
        "three_arms_burnout_30_minutes": event_study(
            three,
            THREE_ARMS,
            arms=shuffled(4, 8, ("A", "B", "C"), seed=42, shared=False),
            effects={"B": 2.0, "C": -1.0},
            metrics=names,
        ).both(health=True),
        "coin_per_window_without_period": replace(flat, rows=without_period(flat.rows)).both(
            health=True
        ),
        "start_written_with_an_offset_45_minute_steps": event_study(offset, metrics=names).both(),
    }


def frame_outcome(outcome: Any) -> dict[str, Any]:
    """What the dataframe route did with the same input: its refusal, or its rows' availability."""
    if isinstance(outcome, Exception):
        return {"$raised": raised(outcome)}
    return {"failure_codes": outcome["failure_code"].to_list()}


def calendar_design(study: Study, calendar: Any, **changes: Any) -> dict[str, Any]:
    written = study.assignment.model_dump(mode="json")
    written["calendar"] = calendar
    columns = {"timestamp": "event_at"}
    return declaration(written, study.cycles, **{"columns": columns, **changes})


@call("calendar.declared_calendar", "How start and step may be written; calendars refused on load")
def _() -> Any:
    study = event_study(metrics=("sales", "events"))

    def written(calendar: Any, **changes: Any) -> Any:
        return declared(
            study,
            calendar_design(study, calendar, **changes),
            metrics=("sales", "events"),
            **study.options,
        )

    zulu = "2026-03-02T00:00:00Z"
    return {
        "zulu_and_iso_hour": written({"start": zulu, "step": "PT1H"}),
        "offset_spelling_of_the_same_instant": written(
            {"start": "2026-03-02T02:00:00+02:00", "step": "PT3600S"}
        ),
        "step_as_dumped_by_the_package": written({"start": zulu, "step": "PT3600S"}),
        "another_start_moves_every_event": written(
            {"start": "2026-03-02T00:30:00Z", "step": "PT1H"}
        ),
        "naive_start": written({"start": "2026-03-02T00:00:00", "step": "PT1H"}),
        "date_only_start": written({"start": "2026-03-02", "step": "PT1H"}),
        "numeric_start": written({"start": 0, "step": "PT1H"}),
        "numeric_step": written({"start": zulu, "step": 3600}),
        "zero_step": written({"start": zulu, "step": "PT0S"}),
        "negative_step": written({"start": zulu, "step": "-PT1H"}),
        "clock_text_step": written({"start": zulu, "step": "1:00:00"}),
        "step_omitted": written({"start": zulu}),
        "start_omitted": written({"step": "PT1H"}),
        "unknown_calendar_field": written({"start": zulu, "step": "PT1H", "zone": "UTC"}),
        "calendar_null": written(None),
        "step_role_with_a_calendar": written(
            {"start": zulu, "step": "PT1H"}, columns={"timestamp": "event_at", "step": "step"}
        ),
        "step_role_null_with_a_calendar": written(
            {"start": zulu, "step": "PT1H"}, columns={"timestamp": "event_at", "step": None}
        ),
        "timestamp_role_omitted_means_a_column_named_timestamp": written(
            {"start": zulu, "step": "PT1H"}, columns={}
        ),
        "columns_omitted": written({"start": zulu, "step": "PT1H"}, columns=None),
        "group_on_the_timestamp_column": written(
            {"start": zulu, "step": "PT1H"}, columns={"timestamp": "event_at", "group": "event_at"}
        ),
        "horizon_past_the_last_instant": declared(
            study,
            {**calendar_design(study, {"start": zulu, "step": "P1D"}), "cycles": 10**9},
            metrics=("sales", "events"),
            **study.options,
        ),
        "horizon_longer_than_the_log": declared(
            study,
            {**calendar_design(study, {"start": zulu, "step": "PT1H"}), "cycles": 5},
            metrics=("sales", "events"),
            **study.options,
        ),
    }


@call("calendar.unplaceable_events", "Null, untimed or out-of-horizon events; an empty feed")
def _() -> Any:
    study = event_study(metrics=("sales", "events"))
    end = horizon_end(study)
    feed = ("sales", "events")

    def after(*statements: str, **changes: Any) -> Any:
        return replace(study, sql=statements, **changes).in_warehouse(health=True)

    retype = "ALTER TABLE analytics.observations ALTER event_at TYPE"
    shift = "UPDATE analytics.observations SET event_at = event_at"
    return {
        "null_timestamp": after(
            "UPDATE analytics.observations SET event_at = NULL WHERE unit = 'u01' AND sales > 30"
        ),
        "every_timestamp_null": after("UPDATE analytics.observations SET event_at = NULL"),
        "date_column": after(f"{retype} DATE"),
        "text_column": after(f"{retype} VARCHAR"),
        "integer_column": after(f"{retype} BIGINT USING epoch(event_at)"),
        "time_column_missing": after("ALTER TABLE analytics.observations DROP event_at"),
        "every_event_before_the_start": after(f"{shift} - INTERVAL 30 DAY"),
        "every_event_after_the_end": after(f"{shift} + INTERVAL 30 DAY"),
        "events_before_and_after_none_inside": after(
            f"{shift} + INTERVAL 30 DAY WHERE unit < 'u02'",
            f"{shift} - INTERVAL 30 DAY WHERE unit >= 'u02'",
        ),
        "empty_feed": after("DELETE FROM analytics.observations"),
        "empty_feed_complete": after("DELETE FROM analytics.observations", complete=feed),
        "only_first_step_events_complete_feed": after(
            f"DELETE FROM analytics.observations WHERE event_at > {literal(START + HOUR)}",
            complete=feed,
        ),
        "dataframe_route.null_timestamp": frame_outcome(
            replace(study, events=({**stray(study, end), "event_at": None},)).frame()
        ),
        "dataframe_route.every_event_after_the_end": frame_outcome(
            frame_readout(
                pl.DataFrame(
                    [
                        {**event, "event_at": event["event_at"] + timedelta(days=30)}
                        for event in study.observations()
                    ]
                ),
                **study.frame_binding(),
            )
        ),
        "dataframe_route.empty_feed": frame_outcome(
            frame_readout(pl.DataFrame(study.observations()).clear(), **study.frame_binding())
        ),
    }


# --------------------------------------------------------------------------------------
# Refusals from the stored rows: roster, assignment log, responses, forecasts
# --------------------------------------------------------------------------------------


def spoiled(study: Study, *statements: str, **reading: Any) -> dict[str, Any]:
    """The study after ``statements`` changed its stored relations."""
    return replace(study, sql=(*study.sql, *statements)).in_warehouse(**reading)


LOG = "analytics.schedule"


@call("refuse.roster", "Rosters with a null, a repeat, no units, or units the log does not have")
def _() -> Any:
    study = counts(("sales",))
    return {
        "null_unit": spoiled(study, "INSERT INTO analytics.roster VALUES (NULL)"),
        "duplicate_unit": spoiled(study, "INSERT INTO analytics.roster VALUES ('u01'), ('u03')"),
        "empty": spoiled(study, "DELETE FROM analytics.roster"),
        "unit_without_assignments": spoiled(study, "INSERT INTO analytics.roster VALUES ('u99')"),
        "unit_left_out": spoiled(study, "DELETE FROM analytics.roster WHERE unit = 'u03'"),
        "one_unit": spoiled(
            study,
            "DELETE FROM analytics.roster WHERE unit <> 'u03'",
            f"DELETE FROM {LOG} WHERE unit <> 'u03'",
            "DELETE FROM analytics.observations WHERE unit <> 'u03'",
            health=True,
        ),
        "two_units": spoiled(
            study,
            "DELETE FROM analytics.roster WHERE unit > 'u01'",
            f"DELETE FROM {LOG} WHERE unit > 'u01'",
            "DELETE FROM analytics.observations WHERE unit > 'u01'",
        ),
        "units_sorted_by_repr_not_by_insertion": spoiled(
            study,
            *(
                f"UPDATE analytics.{table} SET unit = replace(replace(unit, 'u00', 'Z'), 'u05', 'a')"
                for table in ("roster", "schedule", "observations")
            ),
        ),
        "extra_roster_columns": spoiled(
            study, "ALTER TABLE analytics.roster ADD COLUMN region VARCHAR DEFAULT 'north'"
        ),
    }


@call("refuse.assignment_log", "Logs with cells missing, repeated, misplaced or mislabelled")
def _() -> Any:
    study = counts(("sales",))
    cell = "unit = 'u02' AND cycle = 1 AND period = 0"
    group = '"group"'
    return {
        "cell_missing": spoiled(study, f"DELETE FROM {LOG} WHERE {cell}"),
        "last_cycle_missing": spoiled(study, f"DELETE FROM {LOG} WHERE cycle = 3"),
        "unit_missing": spoiled(study, f"DELETE FROM {LOG} WHERE unit = 'u04'"),
        "empty_log": spoiled(study, f"DELETE FROM {LOG}"),
        "cell_repeated_same_arm": spoiled(
            study, f"INSERT INTO {LOG} SELECT * FROM {LOG} WHERE {cell}"
        ),
        "cell_repeated_other_arm": spoiled(
            study, f"INSERT INTO {LOG} VALUES ('u02', 1, 0, 'treatment'), ('u02', 1, 0, 'control')"
        ),
        "cycle_past_the_horizon": spoiled(
            study, f"INSERT INTO {LOG} VALUES ('u02', 4, 0, 'control')"
        ),
        "negative_cycle": spoiled(study, f"INSERT INTO {LOG} VALUES ('u02', -1, 0, 'control')"),
        "period_past_the_cycle": spoiled(
            study, f"INSERT INTO {LOG} VALUES ('u02', 1, 2, 'control')"
        ),
        "unit_outside_the_roster": spoiled(
            study, f"INSERT INTO {LOG} VALUES ('u99', 0, 0, 'control')"
        ),
        "null_unit": spoiled(study, f"INSERT INTO {LOG} VALUES (NULL, 0, 0, 'control')"),
        "null_cycle": spoiled(study, f"UPDATE {LOG} SET cycle = NULL WHERE {cell}"),
        "null_period": spoiled(study, f"UPDATE {LOG} SET period = NULL WHERE {cell}"),
        "null_arm": spoiled(study, f"UPDATE {LOG} SET {group} = NULL WHERE {cell}"),
        "empty_arm": spoiled(study, f"UPDATE {LOG} SET {group} = '' WHERE {cell}"),
        "third_arm": spoiled(study, f"UPDATE {LOG} SET {group} = 'other' WHERE {cell}"),
        "arm_in_another_case": spoiled(study, f"UPDATE {LOG} SET {group} = 'Control' WHERE {cell}"),
        "both_periods_control": spoiled(
            study, f"UPDATE {LOG} SET {group} = 'control' WHERE unit = 'u02' AND cycle = 1"
        ),
        "both_periods_treatment": spoiled(
            study, f"UPDATE {LOG} SET {group} = 'treatment' WHERE unit = 'u02' AND cycle = 1"
        ),
        "extra_log_columns": spoiled(
            study,
            f"ALTER TABLE {LOG} ADD COLUMN draw_seed BIGINT DEFAULT 7",
            f"ALTER TABLE {LOG} ADD COLUMN step INTEGER DEFAULT 0",
        ),
    }


@call("refuse.realized_schedules", "Logs that fit their cells but not their declared order law")
def _() -> Any:
    group = '"group"'
    counted = small(
        fixed_count(4, 2, "unit_cycle"),
        allocation(treatment=0.5),
        arms=shuffled(
            4, 6, ("control", "control", "treatment", "treatment"), seed=51, shared=False
        ),
    )
    three = three_arm_study()
    shared = small(shared_order(0.5), arms=paired_orders(3, 10, shared=True, flip=2), units=3)
    blocks = small(
        fixed_count(3, 1, "shared_block"),
        allocation(treatment=1 / 3),
        arms=shuffled(3, 12, ("control", "control", "treatment"), seed=52, shared=True),
        units=3,
    )
    windows = small(
        coin(0.5, "shared_block"),
        Randomized(control_group="control"),
        arms=flips(3, 20, {"treatment": 0.5}, control="control", shared=True),
        units=3,
    )
    first = "unit = 'u01' AND cycle = 2"
    return {
        "fixed_count_one_treated_too_many": spoiled(
            counted,
            f"UPDATE {LOG} SET {group} = 'treatment' WHERE {first} AND period = "
            f"(SELECT min(period) FROM {LOG} WHERE {first} AND {group} = 'control')",
        ),
        "fixed_count_none_treated": spoiled(
            counted, f"UPDATE {LOG} SET {group} = 'control' WHERE {first}"
        ),
        "per_arm_count_wrong_for_one_arm": spoiled(
            three, f"UPDATE {LOG} SET {group} = 'B' WHERE {first} AND {group} = 'C'"
        ),
        "per_arm_no_control_period": spoiled(
            three, f"UPDATE {LOG} SET {group} = 'B' WHERE {first} AND {group} = 'A'"
        ),
        "per_arm_unknown_arm": spoiled(
            three, f"UPDATE {LOG} SET {group} = 'D' WHERE {first} AND {group} = 'C'"
        ),
        "shared_order_differs_between_units": spoiled(
            shared,
            f"UPDATE {LOG} SET {group} = CASE {group} WHEN 'control' THEN 'treatment' "
            "ELSE 'control' END WHERE unit = 'u01' AND cycle = 4",
        ),
        "shared_order_every_block_ct": spoiled(
            shared,
            f"UPDATE {LOG} SET {group} = CASE period WHEN 0 THEN 'control' ELSE 'treatment' END",
        ),
        "shared_order_one_block": declared(
            replace(shared, rows=[row for row in shared.rows if row["cycle"] == 0]),
            declaration(shared.assignment, 1),
        ),
        "shared_block_differs_between_units": spoiled(
            blocks,
            f"UPDATE {LOG} AS s SET {group} = (SELECT o.{group} FROM {LOG} AS o WHERE o.unit = "
            "s.unit AND o.cycle = s.cycle AND o.period = (s.period + 1) % 3) "
            "WHERE s.unit = 'u02' AND s.cycle = 5",
        ),
        "shared_block_position_never_treated": spoiled(
            blocks,
            f"UPDATE {LOG} SET {group} = CASE period WHEN 0 THEN 'treatment' ELSE 'control' END",
        ),
        "shared_windows_differ_between_units": spoiled(
            windows,
            f"UPDATE {LOG} SET {group} = CASE {group} WHEN 'control' THEN 'treatment' "
            "ELSE 'control' END WHERE unit = 'u01' AND cycle = 7",
            health=True,
        ),
        "shared_windows_all_control_but_one": spoiled(
            windows,
            f"UPDATE {LOG} SET {group} = 'control' WHERE cycle > 0",
            f"UPDATE {LOG} SET {group} = 'treatment' WHERE cycle = 0",
            health=True,
        ),
        "independent_order_units_identical": spoiled(
            small(),
            f"UPDATE {LOG} SET {group} = CASE period WHEN 0 THEN 'control' "
            "ELSE 'treatment' END WHERE cycle < 2",
            f"UPDATE {LOG} SET {group} = CASE period WHEN 1 THEN 'control' "
            "ELSE 'treatment' END WHERE cycle >= 2",
        ),
    }


@call("refuse.response_rows", "Responses outside the log or the step range; null keys")
def _() -> Any:
    study = counts(("sales", "converted"))
    rows = "analytics.observations"
    values = "30, 1, 20, 3"
    cell = "unit = 'u02' AND cycle = 1 AND period = 0 AND step = 1"
    return {
        "unit_outside_the_roster": spoiled(
            study, f"INSERT INTO {rows} VALUES ('u99', 0, 0, 1, {values})"
        ),
        "cycle_past_the_horizon": spoiled(
            study, f"INSERT INTO {rows} VALUES ('u02', 4, 0, 1, {values})"
        ),
        "period_past_the_cycle": spoiled(
            study, f"INSERT INTO {rows} VALUES ('u02', 1, 2, 1, {values})"
        ),
        "negative_cycle": spoiled(study, f"INSERT INTO {rows} VALUES ('u02', -1, 0, 1, {values})"),
        "step_past_the_period": spoiled(
            study, f"INSERT INTO {rows} VALUES ('u02', 1, 0, 3, {values})"
        ),
        "negative_step": spoiled(study, f"INSERT INTO {rows} VALUES ('u02', 1, 0, -1, {values})"),
        "off_log_row_in_a_discarded_step": spoiled(
            study, f"INSERT INTO {rows} VALUES ('u99', 0, 0, 0, {values})"
        ),
        "two_misplaced_rows_first_reported": spoiled(
            study,
            f"INSERT INTO {rows} VALUES ('u05', 1, 0, 7, {values}), ('u00', 9, 0, 1, {values}), "
            f"('u00', 0, 0, 5, {values})",
        ),
        "null_step": spoiled(study, f"UPDATE {rows} SET step = NULL WHERE {cell}"),
        "null_cycle": spoiled(study, f"UPDATE {rows} SET cycle = NULL WHERE {cell}"),
        "null_period": spoiled(study, f"UPDATE {rows} SET period = NULL WHERE {cell}"),
        "null_unit": spoiled(study, f"UPDATE {rows} SET unit = NULL WHERE {cell}"),
        "fact_column_missing": spoiled(study, f"ALTER TABLE {rows} DROP converted"),
        "step_column_missing": spoiled(study, f"ALTER TABLE {rows} DROP step"),
        "extra_response_columns": spoiled(
            study, f"ALTER TABLE {rows} ADD COLUMN \"group\" VARCHAR DEFAULT 'treatment'"
        ),
        "diagnostic_ignores_bad_responses": spoiled(
            study, f"INSERT INTO {rows} VALUES ('u99', 0, 0, 1, {values})", health=True
        )["diagnostic"],
    }


@call("refuse.forecast_rows", "Forecast relations that are late, incomplete, repeated or misnamed")
def _() -> Any:
    study = counts(("sales", "adjusted_sales"))
    rows = "analytics.forecasts"
    cell = "unit = 'u02' AND cycle = 1 AND period = 0"
    clocks = "DATE '2025-01-01', DATE '2025-01-02'"

    def covariate(name: str, **more: Any) -> dict[str, Any]:
        method = {**CUPED, "covariates": [{"name": name, "kind": "continuous", **more}]}
        return {"primary": ["sales", {"metric": "adjusted_sales", "decision_method": method}]}

    def planned(name: str, *statements: str, **more: Any) -> Any:
        return replace(
            study, sql=statements, options={"plan": covariate(name, **more)}
        ).in_warehouse()

    return {
        "key_missing": spoiled(study, f"DELETE FROM {rows} WHERE {cell}"),
        "two_keys_missing_least_reported": spoiled(
            study, f"DELETE FROM {rows} WHERE {cell} OR (unit = 'u00' AND cycle = 3)"
        ),
        "key_repeated": spoiled(study, f"INSERT INTO {rows} SELECT * FROM {rows} WHERE {cell}"),
        "key_outside_the_log": spoiled(
            study, f"INSERT INTO {rows} VALUES ('u02', 9, 0, 5, {clocks})"
        ),
        "unit_outside_the_roster": spoiled(
            study, f"INSERT INTO {rows} VALUES ('u99', 0, 0, 5, {clocks})"
        ),
        "null_cycle": spoiled(study, f"UPDATE {rows} SET cycle = NULL WHERE {cell}"),
        "null_unit": spoiled(study, f"UPDATE {rows} SET unit = NULL WHERE {cell}"),
        "empty": spoiled(study, f"DELETE FROM {rows}"),
        "forecast_on_the_assignment_day": spoiled(
            study, f"UPDATE {rows} SET forecast_at = assigned_at WHERE {cell}"
        ),
        "forecast_after_another_rows_assignment": spoiled(
            study, f"UPDATE {rows} SET assigned_at = DATE '2024-12-31' WHERE {cell}"
        ),
        "null_forecast_at": spoiled(study, f"UPDATE {rows} SET forecast_at = NULL WHERE {cell}"),
        "null_assigned_at": spoiled(study, f"UPDATE {rows} SET assigned_at = NULL WHERE {cell}"),
        "forecast_column_missing": spoiled(study, f"ALTER TABLE {rows} DROP forecast"),
        "clock_column_missing": spoiled(study, f"ALTER TABLE {rows} DROP forecast_at"),
        "key_column_missing": spoiled(study, f"ALTER TABLE {rows} DROP period"),
        "relation_missing": spoiled(study, f"DROP TABLE {rows}"),
        "another_forecast_column": planned(
            "prediction", f"ALTER TABLE {rows} RENAME forecast TO prediction"
        ),
        "covariate_named_like_a_key": planned("cycle"),
        "covariate_named_like_a_clock": planned("forecast_at"),
        "covariate_not_in_the_relation": planned("prediction"),
        "extra_forecast_columns": spoiled(
            study, f"ALTER TABLE {rows} ADD COLUMN note VARCHAR DEFAULT 'x'"
        ),
        "diagnostic_ignores_bad_forecasts": spoiled(study, f"DELETE FROM {rows}", health=True)[
            "diagnostic"
        ],
    }


# --------------------------------------------------------------------------------------
# Refusals from the declaration, before any row is read
# --------------------------------------------------------------------------------------


def changed(
    mutate: Callable[[dict[str, Any]], Any], study: Study | None = None, **reading: Any
) -> dict[str, Any]:
    """The study's definitions after ``mutate`` edited them, bound over the study's relations."""
    chosen = small() if study is None else study
    written = chosen.definitions()
    mutate(written)
    with warehouse(chosen.tables(), *chosen.sql) as con:
        return read(con, written, **reading)


def exp(written: dict[str, Any]) -> dict[str, Any]:
    return written["experiments"][0]


def metric_of(written: dict[str, Any], name: str = "sales") -> dict[str, Any]:
    return next(metric for metric in written["metrics"] if metric["name"] == name)


def cuped_entry(metric: str = "sales", **method: Any) -> dict[str, Any]:
    return {"metric": metric, "decision_method": {**CUPED, **method}}


@call("refuse.methods", "Methods a switchback from definitions does not offer")
def _() -> Any:
    adjusted = small(metrics=("sales", "adjusted_sales"), units=6)
    forecasts = f"{SCHEMA}.forecasts"

    def planned(entry: Any, study: Study = adjusted) -> Any:
        return changed(lambda d: exp(d)["plan"].update(primary=entry), study)

    two = [{"name": "forecast", "kind": "continuous"}, {"name": "other", "kind": "continuous"}]
    return {
        "forecast_adjustment_without_a_forecasts_relation": planned(cuped_entry(), small()),
        "forecasts_relation_without_an_adjusted_metric": changed(
            lambda d: exp(d)["design"].update(forecasts=forecasts)
        ),
        "adjusted_ratio": planned(
            cuped_entry("revenue_per_visit"),
            replace(adjusted, metrics=("revenue_per_visit", "adjusted_sales")),
        ),
        "adjusted_conversion": planned(
            cuped_entry("converted"), replace(adjusted, metrics=("converted", "adjusted_sales"))
        ),
        "two_covariates": planned(cuped_entry("adjusted_sales", covariates=two)),
        "no_covariates": planned(cuped_entry("adjusted_sales", covariates=[])),
        "categorical_covariate": planned(
            cuped_entry("adjusted_sales", covariates=[{"name": "forecast", "kind": "categorical"}])
        ),
        "covariate_missing_policy": planned(
            cuped_entry(
                "adjusted_sales",
                covariates=[{"name": "forecast", "kind": "continuous", "missing": "impute"}],
            )
        ),
        "covariate_bound_to_a_property": planned(
            cuped_entry(
                "adjusted_sales",
                covariates=[{"name": "forecast", "kind": "continuous", "property": "region"}],
            )
        ),
        "multicovariate_adjustment": planned(
            cuped_entry(
                "adjusted_sales",
                name="cuped_multicovariate",
                variance_reduction="cuped_multicovariate",
            )
        ),
        "adjustment_under_another_name": planned(cuped_entry("adjusted_sales", name="unadjusted")),
        "unadjusted_decision_method": planned(
            {"metric": "sales", "decision_method": {"name": "unadjusted"}}, small()
        ),
        "sensitivity_methods": planned(
            {"metric": "sales", "sensitivity_methods": [{"name": "unadjusted"}]}, small()
        ),
        "prior": planned({"metric": "sales", "prior": {"mu": 0.0, "sigma": 0.02}}, small()),
        "pre_period_adjustment": changed(lambda d: exp(d).update(n_pre_periods=1)),
        "clustered_assignment": changed(lambda d: exp(d).update(cluster="region")),
        "sequential_inference": changed(
            lambda d: exp(d)["plan"].update(inference={"kind": "always_valid"})
        ),
        "winsorization": changed(lambda d: metric_of(d).update(winsorization={"upper_value": 10})),
        "breakouts": changed(lambda d: exp(d).update(breakouts=[{"property": "region"}])),
        "factors": changed(lambda d: exp(d).update(factors=[{"property": "region"}])),
        "trigger": changed(lambda d: exp(d).update(trigger="assignment")),
        "explicit_q": changed(lambda d: exp(d)["plan"].update(q=0.05)),
        "view_multiplicity": changed(
            lambda d: exp(d)["plan"].update(view_multiplicity={"correction": "bonferroni"})
        ),
    }


@call("refuse.contrast_references", "A declared contrast reference refuses for every order law")
def _() -> Any:
    study = small()
    envelope = {"sales": {"kind": "unit_cycle_residual_variance_v1"}}
    approximation = {"sales": {"kind": "unit_t_approximation"}}
    window = {"washout_steps": 0, "observation_steps": 1}

    def referenced(reference: Any, sequence: Mapping[str, Any] | None = None, **more: Any) -> Any:
        assignment = {
            "sequence": dict(sequence or {"scheme": "independent_bernoulli_order"}),
            "window": window,
            **more,
        }
        return declared(study, declaration(assignment, 4, contrast_references=reference))

    counted = {"scheme": "fixed_count", "independence_unit": "unit_cycle"}
    out = {
        "independent_envelope": referenced(envelope),
        "independent_t_approximation": referenced(approximation),
        "independent_list_of_names": referenced(["sales", "other", "sales"]),
        "independent_one_name": referenced("sales"),
        "independent_null": referenced(None),
        "independent_empty": referenced({}),
        "shared_schedule_envelope": referenced(
            envelope, {"scheme": "shared_schedule", "probability_ct": 0.5}
        ),
        "fixed_count_t_approximation": referenced(
            approximation, {**counted, "treated_periods": 1}, periods_per_cycle=3
        ),
        "window_law_envelope": referenced(envelope, {"scheme": "bernoulli_window"}),
        "window_law_null": referenced(None, {"scheme": "bernoulli_window"}),
    }
    for arms in (2, 3, 4):
        treated_periods = {f"T{index}": 1 for index in range(arms)}
        for kind, reference in (("t_approximation", approximation), ("envelope", envelope)):
            out[f"{arms}_treatment_arms_{kind}"] = referenced(
                reference,
                {**counted, "treated_periods": treated_periods},
                periods_per_cycle=arms + 1,
            )
    return out


@call("refuse.metric_options", "Metric kinds, measures and policies a switchback does not analyse")
def _() -> Any:
    def metric(**changes: Any) -> Any:
        return changed(lambda d: metric_of(d).update(changes))

    def measure(part: str, **changes: Any) -> Any:
        study = small(metrics=("revenue_per_visit",))
        return changed(lambda d: metric_of(d, "revenue_per_visit")[part].update(changes), study)

    def dropped(key: str) -> Any:
        return changed(lambda d: metric_of(d).pop(key))

    def fact(**changes: Any) -> Any:
        return changed(lambda d: d["fact_sources"][0]["facts"][1].update(changes))

    quantile = {
        "name": "sales",
        "type": "quantile",
        "entity": "unit",
        "fact": "sale",
        "quantile": 0.5,
    }
    retention = {
        "name": "sales",
        "type": "retention",
        "entity": "unit",
        "fact": "sale",
        "threshold_days": 1,
    }
    north = [{"property": "region", "op": "equals", "values": ["north"]}]
    region = [{"name": "region", "column": "unit", "dtype": "string"}]

    def filtered(place: Callable[[dict[str, Any]], dict[str, Any]], study: Study) -> Any:
        def mutate(written: dict[str, Any]) -> None:
            written["fact_sources"][0]["properties"] = region
            place(written)["filters"] = north

        return changed(mutate, study)

    return {
        "quantile_metric": changed(lambda d: d.update(metrics=[quantile])),
        "retention_metric": changed(lambda d: d.update(metrics=[retention])),
        "window_days": metric(window_days=7),
        "filters": filtered(metric_of, small()),
        "aggregation_mean": metric(aggregation="mean"),
        "aggregation_count": metric(aggregation="count"),
        "aggregation_max": metric(aggregation="max"),
        "aggregation_omitted": dropped("aggregation"),
        "ratio_numerator_aggregation_max": measure("numerator", aggregation="max"),
        "ratio_denominator_aggregation_count": measure("denominator", aggregation="count"),
        "ratio_numerator_filters": filtered(
            lambda d: metric_of(d, "revenue_per_visit")["numerator"],
            small(metrics=("revenue_per_visit",)),
        ),
        "aggregation_min": metric(aggregation="min"),
        "aggregation_count_distinct": metric(aggregation="count_distinct"),
        "metric_missing_zero": metric(missing="zero"),
        "fact_missing_zero": fact(missing="zero"),
        "fact_missing_skip": fact(missing="skip"),
        "fact_of_another_metric_missing_zero": changed(
            lambda d: d["fact_sources"][0]["facts"][2].update(missing="zero")
        ),
        "fact_without_a_column": fact(column=None),
        "fact_unknown": metric(fact="other"),
        "relative_margin_on_the_metric": metric(margin=0.1, preferred_direction="increase"),
        "rollout_cost": metric(rollout_cost=1.0),
        "metric_decision_method": metric(decision_method={"name": "unadjusted"}),
        "entity_other_than_the_unit": metric(entity="region"),
    }


@call("refuse.identification", "Control arm and allocation against the declared order law")
def _() -> Any:
    def allocated(allocation_: Any, study: Study | None = None, control: str | None = None) -> Any:
        def mutate(written: dict[str, Any]) -> None:
            if allocation_ is None:
                exp(written).pop("allocation", None)
            else:
                exp(written)["allocation"] = allocation_
            if control is not None:
                exp(written)["control_group"] = control

        return changed(mutate, study)

    counted = small(
        fixed_count(3, 1, "unit_cycle"),
        allocation(treatment=1 / 3),
        arms=shuffled(4, 8, ("control", "control", "treatment"), seed=61, shared=False),
    )
    three = three_arm_study()
    thirds = {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}
    return {
        "independent_order_without_allocation": allocated(None),
        "independent_order_unequal_allocation": allocated({"control": 0.3, "treatment": 0.7}),
        "independent_order_three_arms": allocated({"control": 0.5, "B": 0.25, "C": 0.25}),
        "allocation_does_not_total_one": allocated({"control": 0.5, "treatment": 0.4}),
        "control_not_in_the_allocation": allocated({"a": 0.5, "b": 0.5}),
        "control_named_differently_from_the_log": allocated(
            {"holdout": 0.5, "treatment": 0.5}, control="holdout"
        ),
        "treatment_named_differently_from_the_log": allocated({"control": 0.5, "variant": 0.5}),
        "one_arm": allocated({"control": 1.0}),
        "fixed_count_derived_allocation": allocated(None, counted),
        "fixed_count_matching_allocation": allocated(
            {"control": 2 / 3, "treatment": 1 / 3}, counted
        ),
        "fixed_count_disagreeing_allocation": allocated(
            {"control": 0.5, "treatment": 0.5}, counted
        ),
        "per_arm_counts_derived_allocation": allocated(None, three),
        "per_arm_counts_matching_allocation": allocated(thirds, three),
        "per_arm_counts_disagreeing_allocation": allocated({"A": 0.5, "B": 0.25, "C": 0.25}, three),
        "per_arm_counts_control_not_named_in_the_log": allocated(None, three, control="control"),
        "single_count_with_three_arm_allocation": allocated(thirds, counted, control="A"),
    }


@call("refuse.arguments", "Wrong arguments to from_definitions, run and the readers")
def _() -> Any:
    study = small()
    written = study.definitions()
    second = {**exp(written), "name": "other"}
    both_experiments = {**written, "experiments": [exp(written), second]}
    out: dict[str, Any] = {}
    with warehouse(study.tables()) as con, TemporaryDirectory() as directory:
        path = Path(directory, "definitions.yaml")
        path.write_text(json.dumps(written), encoding="utf-8")

        def binding(*args: Any, **options: Any) -> Any:
            try:
                experiment, reader = from_definitions(*args, **options)
            except Exception as error:
                return refusal(error, directory)
            with reader:
                return {"experiment": experiment.experiment_id, "closed": reader.closed}

        out["directory"] = binding(directory, con, experiment_name="exp")
        out["file"] = binding(str(path), con, experiment_name="exp")
        out["path_object"] = binding(path, con, experiment_name="exp")
        out["name_omitted_one_experiment"] = binding(directory, con)
        out["unknown_experiment"] = binding(directory, con, experiment_name="absent")
        out["missing_path"] = binding(str(Path(directory, "absent")), con, experiment_name="exp")
        out["path_none"] = binding(None, con, experiment_name="exp")
        out["connection_is_text"] = binding(directory, "duckdb://", experiment_name="exp")
        out["backend_pandas"] = binding(directory, con, experiment_name="exp", backend="pandas")
        out["backend_unknown"] = binding(directory, con, experiment_name="exp", backend="spark")
        out["store_unknown"] = binding(directory, con, experiment_name="exp", store="sometimes")
        out["mixed_assignment_unknown"] = binding(
            directory, con, experiment_name="exp", on_mixed_assignment="maybe"
        )
        path.write_text(json.dumps(both_experiments), encoding="utf-8")
        out["name_omitted_two_experiments"] = binding(directory, con)
        out["second_of_two_experiments"] = binding(directory, con, experiment_name="other")
        path.write_text("experiments: [", encoding="utf-8")
        out["not_yaml"] = binding(directory, con, experiment_name="exp")
        path.write_text(json.dumps({**written, "experiments": []}), encoding="utf-8")
        out["no_experiments"] = binding(directory, con, experiment_name="exp")
    for name, design in (
        ("design_is_text", "switchback"),
        ("design_is_a_list", [declaration(study.assignment, 4)]),
        ("mechanism_unknown", {**declaration(study.assignment, 4), "mechanism": "rotation"}),
        (
            "assignment_omitted",
            {k: v for k, v in declaration(study.assignment, 4).items() if k != "assignment"},
        ),
        ("assignment_is_parallel", declaration({"kind": "parallel"}, 4)),
        ("sequence_scheme_unknown", law_design({"scheme": "round_robin"})),
        ("unknown_design_field", {**declaration(study.assignment, 4), "units": ["u00"]}),
        (
            "position_probabilities",
            law_design(
                {
                    "scheme": "fixed_count",
                    "treated_periods": 1,
                    "independence_unit": "unit_cycle",
                    "position_probabilities": [0.5, 0.25, 0.25],
                },
                periods_per_cycle=3,
            ),
        ),
    ):
        out[name] = changed(lambda d, design=design: exp(d).update(design=design))
    return out


# --------------------------------------------------------------------------------------
# What else a user reads from a bound warehouse switchback
# --------------------------------------------------------------------------------------


def context_of(experiment: Any) -> dict[str, Any]:
    """The study an experiment carries, without the reader's operation tables."""
    saved = json.loads(experiment.to_json())
    context = saved["analysis_context"]["context"]
    return {
        "study": context["study"],
        "study_id": context["study_id"],
        "contrast_references": context["contrast_references"],
        "procedures": context["procedures"],
        "family": saved["analysis_context"]["family"],
        "top_level_keys": sorted(saved),
    }


@call(
    "read.experiment_as_bound", "The study each design binds: law, derived allocation, references"
)
def _() -> Any:
    def carried(study: Study) -> Any:
        out = study.in_warehouse(then=lambda experiment, reader: context_of(experiment))
        return out.get("then", out)

    windows = small(
        coin(0.3, "shared_block"),
        Randomized(control_group="control"),
        arms=flips(4, 16, {"treatment": 0.3}, control="control", shared=True),
    )
    return {
        "independent_all_metric_kinds": carried(small(metrics=FULL_NAMES, complete=("sales",))),
        "shared_order": carried(
            small(shared_order(0.5), arms=paired_orders(3, 10, shared=True, flip=2), units=3)
        ),
        "fixed_count_derived_allocation": carried(
            small(
                fixed_count(3, 1, "shared_block"),
                Randomized(control_group="control"),
                arms=shuffled(3, 12, ("control", "control", "treatment"), seed=52, shared=True),
                units=3,
            )
        ),
        "three_arms_derived_allocation": carried(three_arm_study()),
        "window_law_allocation_from_the_log": carried(windows),
        "calendar": carried(event_study(metrics=("sales", "events"))),
    }


@call("read.other_workflows", "Every increment.workflows reader and the views of other designs")
def _() -> Any:
    import increment.workflows as workflows
    from increment import View

    study = counts(("sales", "converted"))
    out: dict[str, Any] = {}
    with warehouse(study.tables()) as con, TemporaryDirectory() as directory:
        experiment, reader = bound(con, study.definitions(), directory)
        with reader:
            for name in (
                "allocation_history",
                "available_metrics",
                "breakout_summaries",
                "compiled_decision_plan",
                "experiment_definition",
                "factor_summaries",
                "materialize",
                "metrics",
                "sequential_snapshot",
                "srm",
                "trigger_rates",
                "unit_counts",
            ):
                out[name] = attempt(lambda name=name: getattr(workflows, name)(experiment, reader))
            out["capture_sequential"] = attempt(
                lambda: workflows.capture_sequential(experiment, reader, finalized=True)
            )
            out["export_moments"] = attempt(
                lambda: workflows.export_moments(
                    experiment, reader, str(Path(directory, "moments.json"))
                )
            )
            out["planning_baseline_unknown_metric"] = attempt(
                lambda: planning_baseline(experiment, reader, "other")
            )
            for view in ("run", "daily", "asof", "breakout"):
                out[f"view.{view}"] = attempt(
                    lambda view=view: (
                        run(experiment, reader, views=(View(view=view),))
                        .readout(View(view=view))
                        .to_frame(backend="polars")
                    )
                )
            out["view.switchback"] = attempt(
                lambda: (
                    run(experiment, reader, views=(View(view="switchback"),))
                    .readout()
                    .to_frame(backend="polars")
                    .height
                )
            )
            out["view.triggered"] = attempt(
                lambda: (
                    run(
                        experiment, reader, views=(View(view="switchback", population="triggered"),)
                    )
                    .readout()
                    .to_frame(backend="polars")
                )
            )
            out["views_declared"] = attempt(lambda: experiment.views)
    return out


@call("read.run_options", "run() options on a warehouse switchback: live reads, overrides, subsets")
def _() -> Any:
    study = counts(("sales", "converted"))

    def ran(**options: Any) -> Any:
        return study.in_warehouse(run_options=options)

    def metrics_read(**options: Any) -> Any:
        out = ran(**options)
        rows = out.get("readout", {}).get("$rows")
        return out if rows is None else {"metrics": [row["metric"] for row in rows]}

    return {
        "coherence_live": ran(coherence="live"),
        "coherence_captured": metrics_read(coherence="captured"),
        "coherence_unknown": ran(coherence="eventual"),
        "decision_method": ran(decision_method=Method.cuped(covariates="forecast")),
        "sensitivity_methods": ran(sensitivity_methods=[Method.cuped(covariates="forecast")]),
        "prior_none": ran(prior=None),
        "metrics_subset": metrics_read(metrics=["converted"]),
        "metrics_unknown": ran(metrics=["other"]),
        "exploratory_metrics": ran(exploratory_metrics=["converted"]),
        "estimands": ran(estimands=["lift"]),
        "value_scale": ran(value_scale={"sales": "relative"}),
        "population_assigned": metrics_read(population="assigned"),
        "population_triggered": ran(population="triggered"),
        "comparisons": ran(comparisons={}),
        "run_id": metrics_read(run_id="first"),
    }


@call(
    "backend.each_library_in_and_out", "Tables loaded from polars, pandas and pyarrow; readouts out"
)
def _() -> Any:
    import pandas as pd

    study = counts(FULL_NAMES)
    frames = {
        "roster": pl.DataFrame([{"unit": unit} for unit in study.units]),
        "schedule": pl.DataFrame(study.log()),
        "observations": pl.DataFrame(study.observations()),
        "forecasts": pl.DataFrame(study.forecasts()),
    }
    loaders: dict[str, Callable[[pl.DataFrame], Any]] = {
        "polars": lambda frame: frame,
        "pandas": lambda frame: frame.to_pandas(),
        "pyarrow": lambda frame: frame.to_arrow(),
    }
    out = {}
    for library, load in loaders.items():
        with warehouse({name: load(frame) for name, frame in frames.items()}) as con:
            out[library] = read(
                con,
                study.definitions(),
                backend=library,
                cells=True,
                bind_options={"backend": library},
            )
    with warehouse({name: pd.DataFrame(frame.to_dicts()) for name, frame in frames.items()}) as con:
        out["pandas_object_columns"] = read(con, study.definitions(), backend="pandas")
    with warehouse(frames) as con:
        out["unknown_backend"] = read(con, study.definitions(), backend="spark")
    reference = flatten(out["polars"].get("readout"))
    out["same_rows_as_polars"] = {
        library: flatten(out[library].get("readout")) == reference
        for library in ("pandas", "pyarrow")
    }
    return out


# --------------------------------------------------------------------------------------
# State between calls: the capture of a run, a reader's lifetime, the saved catalog
# --------------------------------------------------------------------------------------


def temporary_tables(con: Any) -> int:
    """How many TEMP tables the user's own connection holds."""
    return int(con.raw_sql("SELECT count(*) FROM duckdb_tables() WHERE temporary").fetchone()[0])


def step(con: Any, experiment: Any, reader: Any) -> dict[str, Any]:
    """One run and one diagnostic on a reader, with the capture's identity."""
    out: dict[str, Any] = {}
    try:
        frame = run(experiment, reader).readout().to_frame(backend="polars")
    except Exception as error:
        out["run"] = {"$raised": raised(error)}
    else:
        columns = ("metric", "estimate", "standard_error", "dof", "failure_code")
        out["rows"] = frame.select(columns).to_dicts()
        out["snapshot"] = frame["source_snapshot_id"].unique().to_list()
    out["diagnostic_cycles"] = attempt(lambda: assignment_diagnostic(experiment, reader).n_cycles)
    out["temporary_tables"] = attempt(lambda: temporary_tables(con))
    out["reader_closed"] = reader.closed
    return out


@call("state.runs_on_one_reader", "One reader over data that changes, breaks, heals, then closes")
def _() -> Any:
    study = counts(("sales",))
    out: dict[str, Any] = {}
    with warehouse(study.tables()) as con, TemporaryDirectory() as directory:
        experiment, reader = bound(con, study.definitions(), directory)
        out["0_bound_before_any_run"] = {"temporary_tables": temporary_tables(con)}
        out["1_first_run"] = step(con, experiment, reader)
        out["2_same_data_again"] = step(con, experiment, reader)
        con.raw_sql("UPDATE analytics.observations SET sales = sales + 10 WHERE unit = 'u01'")
        out["3_responses_changed"] = step(con, experiment, reader)
        con.raw_sql(
            "DELETE FROM analytics.schedule WHERE unit = 'u02' AND cycle = 3 AND period = 1"
        )
        out["4_log_row_deleted"] = step(con, experiment, reader)
        con.raw_sql("INSERT INTO analytics.schedule VALUES ('u02', 3, 1, 'control')")
        out["5_log_row_restored_other_arm"] = step(con, experiment, reader)
        con.raw_sql(
            "UPDATE analytics.schedule SET \"group\" = CASE period WHEN 0 THEN 'treatment' "
            "ELSE 'control' END WHERE unit = 'u02' AND cycle = 3"
        )
        out["6_order_of_that_cycle_set_to_tc"] = step(con, experiment, reader)
        con.raw_sql("ALTER TABLE analytics.observations ALTER sales TYPE DOUBLE")
        out["7_fact_became_floating"] = step(con, experiment, reader)
        con.raw_sql("ALTER TABLE analytics.observations ALTER sales TYPE BIGINT")
        out["8_fact_exact_again"] = step(con, experiment, reader)
        reader.close()
        out["9_after_close"] = step(con, experiment, reader)
        reader.close()
        out["10_closed_twice"] = {"reader_closed": reader.closed}
        again, second = bound(con, study.definitions(), directory)
        with second:
            out["11_bound_again"] = step(con, again, second)
            out["11_bound_again"]["same_experiment_hash"] = again.hash() == experiment.hash()
            out["12_first_experiment_second_reader"] = step(con, experiment, second)
        out["13_after_the_with_block"] = {
            "reader_closed": second.closed,
            "temporary_tables": temporary_tables(con),
        }
    return out


@call(
    "state.two_readers_one_connection", "Two bound switchbacks share a connection and its captures"
)
def _() -> Any:
    study = counts(("sales",))
    written = study.definitions()
    other = {**exp(written), "name": "wide"}
    other["design"] = {
        **exp(written)["design"],
        "assignment": independent(0.5, washout=2, observation=1).model_dump(mode="json"),
    }
    written["experiments"].append(other)
    out: dict[str, Any] = {}
    with warehouse(study.tables()) as con, TemporaryDirectory() as directory:
        first, reader_one = bound(con, written, directory)
        second, reader_two = bound(con, written, directory, experiment_name="wide")
        out["1_first"] = step(con, first, reader_one)
        out["2_second_other_window"] = step(con, second, reader_two)
        out["3_first_experiment_on_second_reader"] = step(con, first, reader_two)
        reader_one.close()
        out["4_second_after_first_closed"] = step(con, second, reader_two)
        out["5_first_after_its_close"] = step(con, first, reader_one)
        reader_two.close()
        out["6_both_closed"] = {"temporary_tables": temporary_tables(con)}
    return out


CATALOG = ".increment-kernel-catalog.json"


@call("state.saved_catalog", "The catalog a bind writes: reopened offline, stale, edited, missing")
def _() -> Any:
    study = counts(("sales",))
    out: dict[str, Any] = {}

    def offline(directory: str, **options: Any) -> Any:
        try:
            experiment, reader = from_definitions(directory, **options)
        except Exception as error:
            return refusal(error, directory)
        with reader:
            return {
                "hash": experiment.hash(),
                "study": context_of(experiment)["study"],
                "run": attempt(
                    lambda: run(experiment, reader).readout().to_frame(backend="polars")
                ),
                "diagnostic": attempt(lambda: assignment_diagnostic(experiment, reader)),
            }

    with warehouse(study.tables()) as con, TemporaryDirectory() as directory:
        path = Path(directory, "definitions.yaml")
        catalog = Path(directory, CATALOG)
        out["0_offline_before_any_bind"] = offline(directory)
        experiment, reader = bound(con, study.definitions(), directory)
        with reader:
            out["1_bound"] = {
                "hash": experiment.hash(),
                "files": sorted(item.name for item in Path(directory).iterdir()),
                "catalog_keys": sorted(json.loads(catalog.read_text())),
                "catalog_experiments": sorted(json.loads(catalog.read_text())["experiments"]),
            }
        out["2_offline_reopen"] = offline(directory)
        out["2_offline_reopen"]["same_hash_as_bound"] = (
            out["2_offline_reopen"].get("hash") == out["1_bound"]["hash"]
        )
        out["3_offline_named"] = {
            "known": "hash" in offline(directory, experiment_name="exp"),
            "unknown": offline(directory, experiment_name="absent"),
        }
        saved_text = path.read_text()
        path.write_text(saved_text + "\n", encoding="utf-8")
        out["4_definitions_edited_then_offline"] = offline(directory)
        with bound(con, saved_text + "\n", directory)[1]:
            pass
        out["5_bound_again_then_offline"] = {"reopens": "hash" in offline(directory)}
        saved_catalog = json.loads(catalog.read_text())
        edited = json.loads(json.dumps(saved_catalog))
        edited["experiments"]["exp"]["analysis_context"]["context"]["procedures"]["sales"][
            "alpha"
        ] = 0.2
        catalog.write_text(json.dumps(edited), encoding="utf-8")
        reopened = offline(directory)
        out["6_catalog_alpha_edited"] = {
            "refused": reopened.get("$raised"),
            "hash_changed": reopened.get("hash") not in (None, out["1_bound"]["hash"]),
        }
        catalog.write_text(json.dumps({**saved_catalog, "schema_version": -1}), encoding="utf-8")
        out["7_catalog_other_version"] = offline(directory)
        catalog.write_text("{", encoding="utf-8")
        out["8_catalog_not_json"] = offline(directory)
        catalog.unlink()
        out["9_catalog_deleted"] = offline(directory)
        elsewhere = str(Path(directory, "kept", "catalog.json"))
        Path(directory, "kept").mkdir()
        with from_definitions(directory, con, experiment_name="exp", catalog_path=elsewhere)[1]:
            pass
        out["10_catalog_elsewhere"] = {
            "files": sorted(item.name for item in Path(directory).iterdir()),
            "offline_with_the_path": "hash" in offline(directory, catalog_path=elsewhere),
            "offline_without_the_path": offline(directory),
        }
    return out


@call("state.saved_experiment", "An experiment saved as JSON, restored, edited, run on the reader")
def _() -> Any:
    study = counts(("sales", "converted"))
    other = counts(("sales",))
    out: dict[str, Any] = {}
    with warehouse(study.tables()) as con, TemporaryDirectory() as directory:
        experiment, reader = bound(con, study.definitions(), directory)
        with reader:
            saved = experiment.to_json()
            restored = Experiment.from_json(saved)
            out["1_original"] = step(con, experiment, reader)
            out["2_restored"] = step(con, restored, reader)
            out["2_restored"]["same_hash"] = restored.hash() == experiment.hash()
            out["2_restored"]["same_json"] = restored.to_json() == saved

            def edited(change: Callable[[dict[str, Any]], Any]) -> Any:
                payload = json.loads(saved)
                change(payload["analysis_context"]["context"])
                try:
                    changed_experiment = Experiment.from_json(json.dumps(payload))
                except Exception as error:
                    return {"from_json": {"$raised": raised(error)}}
                return {
                    **step(con, changed_experiment, reader),
                    "same_hash": changed_experiment.hash() == experiment.hash(),
                }

            envelope = {"kind": "unit_cycle_residual_variance_v1"}

            def with_reference(context: dict[str, Any]) -> None:
                context["contrast_references"]["sales"] = envelope
                context["procedures"]["sales"]["reference"] = envelope

            out["3_alpha_edited"] = edited(lambda c: c["procedures"]["sales"].update(alpha=0.2))
            out["4_envelope_reference_added"] = edited(with_reference)
            out["5_cycles_edited"] = edited(
                lambda c: c["study"]["observation_design"].update(cycles=3)
            )
            out["6_window_edited"] = edited(
                lambda c: c["study"]["assignment"]["window"].update(washout_steps=0)
            )
            out["7_metric_removed"] = edited(
                lambda c: (
                    c.update(metrics=[m for m in c["metrics"] if m["name"] == "sales"]),
                    c["procedures"].pop("converted"),
                    c["contrast_references"].pop("converted", None),
                )
            )
            out["8_original_after_the_edits"] = step(con, experiment, reader)
        with TemporaryDirectory() as elsewhere:
            foreign, foreign_reader = bound(con, other.definitions(), elsewhere)
            with foreign_reader:
                out["9_two_metric_experiment_on_a_one_metric_reader"] = step(
                    con, experiment, foreign_reader
                )
    return out


# --------------------------------------------------------------------------------------
# Combinations the guide makes: a drawn schedule stored as the log
# --------------------------------------------------------------------------------------


def drawn_study(assignment: Any, identification: Any, *, units: int, cycles: int, seed: int) -> Any:
    """Draw a schedule through the public seed, store its log, and build the responses on it."""
    names = tuple(f"u{index:02d}" for index in range(units))
    schedule = draw_switchback_schedule(
        assignment, identification, units=names, cycles=cycles, seed=seed, backend="polars"
    )
    log = schedule.assignments
    period = "period" in log.columns
    arms: dict[tuple[str, int], list[tuple[int, str]]] = {}
    for row in log.iter_rows(named=True):
        arms.setdefault((row["unit"], row["cycle"]), []).append(
            (row["period"] if period else 0, row["group"])
        )
    orders = {key: tuple(arm for _, arm in sorted(cells)) for key, cells in arms.items()}
    rows = whole(rows_for(assignment, orders, {"treatment": 2.0, "B": 2.0, "C": -1.0}))
    if not period:
        rows = without_period(rows)
    study = Study(assignment, identification, rows, metrics=("sales", "converted"))
    return schedule, study


def draw_facts(schedule: Any) -> dict[str, Any]:
    return {
        "seed": schedule.seed,
        "draw_attempts": schedule.draw_attempts,
        "procedure": schedule.procedure,
        "columns": schedule.columns,
        "log_columns": schedule.assignments.columns,
        "arms_of_the_first_unit": schedule.assignments.filter(pl.col("unit") == "u00")[
            "group"
        ].to_list(),
    }


def through_the_drawn_log(schedule: Any, study: Study, **reading: Any) -> dict[str, Any]:
    """Store the drawn log as it was drawn (draw columns included) and analyse on both routes."""
    tables = {**study.tables(), "schedule": schedule.assignments.to_arrow()}
    with warehouse(tables) as con:
        out = read(con, study.definitions(), **reading)
    binding = {
        key: value
        for key, value in study.frame_binding().items()
        if key not in ("assignment", "identification", "unit", "cycle", "period", "group")
    }
    twin = frame_readout(pl.DataFrame(study.observations()), **{**binding, "schedule": schedule})
    return {"draw": draw_facts(schedule), **out, "agreement": agreement(out, twin)}


@call("combo.drawn_schedules", "Schedules drawn with a seed, stored as the log, each order law")
def _() -> Any:
    draws = {
        "independent": (independent(0.5), HALF, 6, 6, 7),
        "shared_order": (shared_order(0.5), HALF, 3, 12, 8),
        "fixed_count_3_of_4": (
            fixed_count(4, 3, "unit_cycle", washout=1, observation=1),
            allocation(treatment=0.75),
            4,
            6,
            101,
        ),
        "three_arms": (fixed_count(3, {"B": 1, "C": 1}, "unit_cycle"), THREE_ARMS, 4, 10, 9),
        "coin_per_window": (coin(0.5, "unit_cycle"), allocation(treatment=0.5), 5, 16, 10),
        "calendar": (on_calendar(independent(0.5, washout=1, observation=1)), HALF, 5, 4, 11),
    }
    out = {}
    for name, (assignment, identification, units, cycles, seed) in draws.items():

        def drawn(name: str = name, arguments: Any = (assignment, identification)) -> Any:
            schedule, study = drawn_study(*arguments, units=units, cycles=cycles, seed=seed)  # noqa: B023
            return through_the_drawn_log(schedule, study, health=name == "coin_per_window")

        out[name] = tried(drawn)
    schedule, study = drawn_study(independent(0.5), HALF, units=6, cycles=6, seed=7)
    again, _ = drawn_study(independent(0.5), HALF, units=6, cycles=6, seed=7)
    another, _ = drawn_study(independent(0.5), HALF, units=6, cycles=6, seed=8)
    out["same_seed_same_log"] = schedule.assignments.equals(again.assignments)
    out["another_seed_another_log"] = not schedule.assignments.equals(another.assignments)
    mismatched = replace(study, assignment=independent(0.75))
    out["log_drawn_at_0.5_declared_at_0.75"] = through_the_drawn_log(schedule, mismatched)
    return out


# --------------------------------------------------------------------------------------
# docs/reference/capabilities-by-entry-point.md: every Definitions cell of the switchback
# rows, one sub-result per condition, named as the page names it
# --------------------------------------------------------------------------------------


def window_study(
    grain: str = "unit_cycle", metrics: tuple[str, ...] = ("sales",), **win: int
) -> Study:
    base = small(
        coin(0.5, grain, **win),
        Randomized(control_group="control"),
        arms=flips(5, 16, {"treatment": 0.5}, control="control", shared=grain == "shared_block"),
        metrics=metrics,
    )
    return replace(base, rows=whole(without_period(base.rows)))


def refused_methods(study: Study) -> dict[str, Any]:
    """The method conditions both switchback rows of the page refuse on load."""
    return {
        "Forecast adjustment without a forecasts relation": changed(
            lambda d: exp(d)["plan"].update(primary=cuped_entry()), study
        ),
        "Clustered assignment": changed(lambda d: exp(d).update(cluster="region"), study),
        "Sequential inference": changed(
            lambda d: exp(d)["plan"].update(inference={"kind": "always_valid"}), study
        ),
        "Winsorization": changed(
            lambda d: metric_of(d).update(winsorization={"upper_value": 10}), study
        ),
        "Breakouts": changed(lambda d: exp(d).update(breakouts=[{"property": "region"}]), study),
        "Explicit multiplicity policy": changed(lambda d: exp(d)["plan"].update(q=0.05), study),
    }


def with_reference(study: Study, kind: str) -> Any:
    return changed(
        lambda d: exp(d)["design"].update(contrast_references={"sales": {"kind": kind}}), study
    )


@call("entry.contrast_by_method", "Capability page: switchback contrast by method, Definitions")
def _() -> Any:
    study = replace(small(units=6), rows=whole(small(units=6).rows))
    three = replace(three_arm_study(), rows=whole(three_arm_study().rows))
    calendar_three = event_study(
        on_calendar(fixed_count(3, {"B": 1, "C": 1}, "unit_cycle")),
        THREE_ARMS,
        arms=shuffled(4, 8, ("A", "B", "C"), seed=5, shared=False),
        effects={"B": 2.0, "C": -1.0},
        metrics=("sales",),
    )
    return {
        "Mean, default Student-t reference": study.both(),
        "Ratio": replace(study, metrics=("revenue_per_visit",)).both(),
        "Forecast adjustment (CUPED)": replace(study, metrics=("adjusted_sales",)).both(),
        **refused_methods(study),
        "Several primary metrics": replace(study, metrics=("sales", "converted")).both(),
        "Prospective variance-envelope reference": with_reference(
            study, "unit_cycle_residual_variance_v1"
        ),
        "Several treatment arms, declared t-approximation reference": with_reference(
            three, "unit_t_approximation"
        ),
        "Several treatment arms, declared variance-envelope reference": with_reference(
            three, "unit_cycle_residual_variance_v1"
        ),
        "Events placed by clock time": event_study(metrics=("sales",)).both(),
        "Discard at the end of each period": replace(
            small(independent(0.5, burnout=1), units=6),
            rows=whole(small(independent(0.5, burnout=1), units=6).rows),
        ).both(),
        "Several treatment arms": three.both(),
        "Several treatment arms, order without a count or probability per arm": changed(
            lambda d: exp(d).update(allocation={"control": 1 / 3, "B": 1 / 3, "C": 1 / 3}), study
        ),
        "Several treatment arms on a clock-time calendar": calendar_three.both(),
        "Several treatment arms, ratio metric": replace(
            three, metrics=("revenue_per_visit",)
        ).both(),
        "Several treatment arms, forecast-adjusted (CUPED) metric": replace(
            three, metrics=("adjusted_sales",)
        ).both(),
    }


@call("entry.window_by_method", "Capability page: per-window coin-flip switchback by method")
def _() -> Any:
    study = window_study()
    several = replace(study, identification=THREE_ARMS)

    def per_arm(grain: str, metrics: tuple[str, ...] = ("sales",), **more: Any) -> Any:
        sequence = {
            "scheme": "bernoulli_window",
            "independence_unit": grain,
            "probability_treated": {"B": 0.2, "C": 0.2},
        }
        design = {**law_design(sequence, cycles=16), "columns": {"period": None, "step": None}}
        return declared(replace(several, metrics=metrics), {**design, **more}, metrics=metrics)

    calendar = on_calendar(coin(0.5, "unit_cycle", washout=1, observation=1))
    timed = event_study(
        calendar,
        Randomized(control_group="control"),
        arms=flips(5, 16, {"treatment": 0.5}, control="control", shared=False),
        metrics=("sales",),
    )
    return {
        "Unadjusted mean": {
            "unit_cycle": study.both(health=True),
            "shared_block": window_study("shared_block").both(health=True),
        },
        "Ratio metric": replace(study, metrics=("revenue_per_visit",)).both(),
        "Forecast-adjusted mean": replace(study, metrics=("adjusted_sales",)).both(),
        **refused_methods(study),
        "Several primary metrics": replace(study, metrics=("sales", "converted")).both(),
        "Declared contrast reference, for any number of arms": {
            "one_treatment_arm": with_reference(study, "unit_t_approximation"),
            "two_treatment_arms": per_arm(
                "unit_cycle", contrast_references={"sales": {"kind": "unit_t_approximation"}}
            ),
        },
        "Events placed by clock time": replace(timed, rows=without_period(timed.rows)).both(),
        "Discard at the end of each window": window_study(burnout=1).both(),
        "Several arms on shared blocks": per_arm("shared_block"),
        "Several arms with per-arm treated probabilities": per_arm("unit_cycle"),
        "Several arms, ratio metric": per_arm("unit_cycle", ("revenue_per_visit",)),
        "Several arms, forecast-adjusted (CUPED) mean": per_arm(
            "unit_cycle", ("adjusted_sales",), forecasts=f"{SCHEMA}.forecasts"
        ),
        "Several-arm window planning": per_arm("unit_cycle"),
    }


def percent(out: Mapping[str, Any]) -> Any:
    """The percent-of-control columns of each readout row, or the refusal."""
    rows = out.get("readout", {}).get("$rows") if isinstance(out.get("readout"), dict) else None
    if rows is None:
        return out
    keep = (
        "metric",
        "treatment_group",
        "estimate",
        "mean_control",
        "lift",
        "lift_lb",
        "lift_ub",
        "relative_unavailable_reason",
        "failure_code",
        "advisories",
    )
    return {
        "rows": [{name: row.get(name) for name in keep} for row in rows],
        **{key: value for key, value in out.items() if key == "agreement"},
    }


@call("entry.percent_of_control", "Capability page: percent of the control level, by method")
def _() -> Any:
    base = small(units=6)
    study = replace(base, rows=whole(base.rows))
    three = replace(three_arm_study(), rows=whole(three_arm_study().rows))
    windows = window_study()
    several = replace(windows, identification=THREE_ARMS)
    directions = {"metric_changes": {"sales": {"preferred_direction": "increase"}}}
    per_arm = {
        "scheme": "bernoulli_window",
        "independence_unit": "unit_cycle",
        "probability_treated": {"B": 0.2, "C": 0.2},
    }

    def of(study: Study, *metrics: str) -> Any:
        return percent(replace(study, metrics=metrics).both())

    return {
        "Percent of control: unadjusted mean": of(study, "sales"),
        "Percent of control: conversion": of(study, "converted"),
        "Percent of control: several treatment arms": of(three, "sales", "converted"),
        "Percent of control: ratio metric": of(study, "revenue_per_visit"),
        "Percent of control: CUPED-adjusted mean": of(study, "adjusted_sales"),
        "Percent of control: declared variance envelope": with_reference(
            study, "unit_cycle_residual_variance_v1"
        ),
        "Percent of control: margin": with_plan(
            {"primary": "converted", "guardrails": [{"metric": "sales", "margin": 0.1}]},
            replace(study, metrics=("sales", "converted"), options=directions),
        ),
        "Percent of control: per-window mean": of(windows, "sales"),
        "Percent of control: per-window conversion": of(windows, "converted"),
        "Percent of control: several treatment arms, per-window coin flip": declared(
            several,
            {**law_design(per_arm, cycles=16), "columns": {"period": None, "step": None}},
        ),
        "Percent of control: per-window ratio metric": of(windows, "revenue_per_visit"),
        "Percent of control: per-window CUPED-adjusted mean": of(windows, "adjusted_sales"),
        "beside the page: control level not positive": percent(
            remade(study, sales=lambda row: row["sales"] - 14).both()
        ),
        "beside the page: no control conversions": percent(
            replace(
                remade(study, converted=lambda row: treated(row) * row["converted"]),
                metrics=("converted",),
            ).both()
        ),
        "beside the page: control level too imprecise for bounds": percent(
            remade(
                study,
                sales=lambda row: (
                    (row["sales"] - 13) * (40 if row["unit"] == "u00" else 1) + 2 * treated(row)
                ),
            ).both()
        ),
    }


@call("entry.planning_baseline", "Capability page: the warehouse planning baseline refuses")
def _() -> Any:
    def pilots(study: Study) -> Any:
        out = study.in_warehouse(pilots=study.metrics)
        return {key: value for key, value in out.items() if key.startswith("pilot:")}

    return {
        "two_arms": pilots(small(metrics=FULL_NAMES, units=6)),
        "several_arms": pilots(three_arm_study()),
        "window_law": pilots(window_study()),
        "calendar": pilots(event_study(metrics=("sales", "events"))),
    }


# --------------------------------------------------------------------------------------
# Directed cases: behaviours that coverage or a planted change showed only one call saw
# --------------------------------------------------------------------------------------


@call("directed.null_labels", "A NULL unit or arm is read as NaN: which refusal each one meets")
def _() -> Any:
    windows = window_study()
    study = counts(("sales",))
    group = '"group"'
    here = "unit = 'u01' AND cycle = 3"
    return {
        "window_law_no_allocation.null_arm": spoiled(
            windows, f"UPDATE {LOG} SET {group} = NULL WHERE {here}"
        ),
        "window_law_no_allocation.empty_arm": spoiled(
            windows, f"UPDATE {LOG} SET {group} = '' WHERE {here}"
        ),
        "window_law_no_allocation.arm_column_missing": spoiled(
            windows, f"ALTER TABLE {LOG} RENAME {group} TO arm"
        ),
        "window_law_no_allocation.empty_log": spoiled(windows, f"DELETE FROM {LOG}"),
        "window_law_declared_allocation.null_arm": spoiled(
            replace(windows, identification=allocation(treatment=0.5)),
            f"UPDATE {LOG} SET {group} = NULL WHERE {here}",
        ),
        "roster_of_nulls": spoiled(study, "UPDATE analytics.roster SET unit = NULL"),
        "roster_of_one_null": spoiled(
            study, "DELETE FROM analytics.roster", "INSERT INTO analytics.roster VALUES (NULL)"
        ),
    }


@call(
    "directed.read_only_database", "A database file opened read-only still holds the run's capture"
)
def _() -> Any:
    study = counts(("sales",))
    with TemporaryDirectory() as directory:
        path = str(Path(directory, "warehouse.duckdb"))
        con = ibis.duckdb.connect(path, threads=1)
        con.raw_sql(f"CREATE SCHEMA {SCHEMA}")
        for name, table in study.tables().items():
            table.create(con, name)
        con.disconnect()
        con = ibis.duckdb.connect(path, read_only=True, threads=1)
        try:
            out = read(con, study.definitions(), health=True)
            out["temporary_tables_after_close"] = temporary_tables(con)
        finally:
            con.disconnect()
    return out


@call("directed.step_range_edges", "A response at the last step of a period, and one step past it")
def _() -> Any:
    one_step = replace(small(), rows=whole(small().rows))
    wide = small(independent(0.5, washout=1, observation=1, burnout=1))
    three_steps = replace(wide, rows=whole(wide.rows))
    values = "5, 1, 3, 4"

    def extra(study: Study, step: int) -> Any:
        row = f"INSERT INTO analytics.observations VALUES ('u01', 1, 0, {step}, {values})"
        return spoiled(study, row)

    return {
        "one_step_window.second_row_at_step_0": extra(one_step, 0),
        "one_step_window.step_1": extra(one_step, 1),
        "three_step_window.second_row_at_the_burnout_step": extra(three_steps, 2),
        "three_step_window.step_3": extra(three_steps, 3),
        "three_step_window.step_4": extra(three_steps, 4),
    }


@call("directed.conversion_values_by_law", "Conversion values other than 0 and 1 on other laws")
def _() -> Any:
    def valued(study: Study, converted: int) -> Study:
        return remade(
            replace(study, metrics=("converted",)),
            converted=lambda row: converted * row["converted"],
        )

    base = three_arm_study()
    three = replace(base, rows=whole(base.rows))
    return {
        "window_law_minus_2": valued(window_study(), -2).both(),
        "three_arms_7": valued(three, 7).both(),
        "calendar_5": valued(event_study(), 5).both(),
        "calendar_minus_3": valued(event_study(), -3).both(),
    }


@call("directed.ratio_absent_steps", "A ratio never counts an absent step as zero, on any law")
def _() -> Any:
    names = ("sales", "revenue_per_visit")
    base = three_arm_study(metrics=names)
    three = replace(base, rows=whole(base.rows))
    arm = {(row["unit"], row["cycle"], row["period"]): row["group"] for row in three.rows}
    in_b = next(key for key, label in sorted(arm.items()) if label == "B")
    windows = window_study(metrics=names)
    events = event_study(metrics=names)
    return {
        "three_arms_absent_in_B_both_named_complete": replace(
            absent(three, at(*in_b)), complete=names
        ).both(),
        "window_law_absent_window_both_named_complete": replace(
            absent(windows, at("u01", 3, 0)), complete=names
        ).both(),
        "calendar_absent_step_both_named_complete": replace(
            absent(events, at("u01", 2, 1, 1)), complete=names
        ).both(),
        "calendar_absent_step_ratio_alone_complete": replace(
            absent(events, at("u01", 2, 1, 1)),
            metrics=("revenue_per_visit",),
            complete=("revenue_per_visit",),
        ).both(),
    }


@call(
    "directed.forecast_clock_edges", "The last forecast against the first assignment, to the tick"
)
def _() -> Any:
    study = counts(("sales", "adjusted_sales"))
    rows = "analytics.forecasts"
    cell = "unit = 'u02' AND cycle = 1 AND period = 0"

    def clocks(kind: str, forecast_at: str, assigned_at: str) -> Any:
        return spoiled(
            study,
            f"ALTER TABLE {rows} ALTER forecast_at TYPE {kind} USING '2025-01-01 00:00:00'::{kind}",
            f"ALTER TABLE {rows} ALTER assigned_at TYPE {kind} USING '2025-01-02 00:00:00'::{kind}",
            f"UPDATE {rows} SET forecast_at = '{forecast_at}' WHERE {cell}",
            f"UPDATE {rows} SET assigned_at = '{assigned_at}' WHERE unit = 'u04'",
        )

    return {
        "dates_one_day_apart": spoiled(
            study,
            f"UPDATE {rows} SET forecast_at = DATE '2025-01-01', assigned_at = DATE '2025-01-02'",
        ),
        "dates_equal_in_one_row_only": spoiled(
            study, f"UPDATE {rows} SET forecast_at = DATE '2025-01-02' WHERE {cell}"
        ),
        "timestamps_one_microsecond_apart": clocks(
            "TIMESTAMP", "2025-01-01 11:59:59.999999", "2025-01-01 12:00:00"
        ),
        "timestamps_equal": clocks("TIMESTAMP", "2025-01-01 12:00:00", "2025-01-01 12:00:00"),
        "timestamps_one_microsecond_late": clocks(
            "TIMESTAMP", "2025-01-01 12:00:00.000001", "2025-01-01 12:00:00"
        ),
        "zoned_timestamps_equal_instants_written_in_two_zones": clocks(
            "TIMESTAMPTZ", "2025-01-01 12:00:00+00", "2025-01-01 14:00:00+02"
        ),
    }


@call("directed.few_repeats_threshold", "Several arms with 13, 14 and 15 independent repeats")
def _() -> Any:
    def blocks(count: int) -> Any:
        assignment = fixed_count(3, {"B": 1, "C": 1}, "shared_block")
        arms = shuffled(3, count, ("A", "B", "C"), seed=70 + count, shared=True)
        study = small(assignment, THREE_ARMS, arms=arms, effects={"B": 2.0, "C": -1.0})
        return replace(study, rows=whole(study.rows)).both()

    def unit_cycles(units: int, cycles: int) -> Any:
        assignment = fixed_count(3, {"B": 1, "C": 1}, "unit_cycle")
        arms = shuffled(units, cycles, ("A", "B", "C"), seed=80 + cycles, shared=False)
        study = small(assignment, THREE_ARMS, arms=arms, effects={"B": 2.0, "C": -1.0})
        return replace(study, rows=whole(study.rows)).both()

    return {
        "13_shared_blocks": blocks(13),
        "14_shared_blocks": blocks(14),
        "15_shared_blocks": blocks(15),
        "2_units_6_cycles": unit_cycles(2, 6),
        "2_units_7_cycles": unit_cycles(2, 7),
        "2_units_8_cycles": unit_cycles(2, 8),
    }


@call("directed.roster_order", "A roster stored in another order: which unit a refusal names first")
def _() -> Any:
    study = counts(("sales",))
    backwards = (
        "CREATE OR REPLACE TABLE analytics.roster AS "
        "SELECT * FROM analytics.roster ORDER BY unit DESC",
    )
    turned = replace(study, sql=backwards)
    gaps = (at("u04", 0, 0, 1), at("u01", 2, 1, 1))
    return {
        "as_generated.two_units_unobserved": absent(study, *gaps).in_warehouse(),
        "backwards.two_units_unobserved": absent(turned, *gaps).in_warehouse(),
        "as_generated.two_units_unassigned": spoiled(
            study, f"DELETE FROM {LOG} WHERE unit IN ('u04', 'u01') AND cycle = 3"
        ),
        "backwards.two_units_unassigned": spoiled(
            turned, f"DELETE FROM {LOG} WHERE unit IN ('u04', 'u01') AND cycle = 3"
        ),
    }


@call(
    "directed.overflow_by_design", "Totals past the warehouse's sum type on three arms and a ratio"
)
def _() -> Any:
    base = three_arm_study(metrics=("sales", "revenue_per_visit"))
    three = replace(base, rows=whole(base.rows))
    arm = {(row["unit"], row["cycle"], row["period"]): row["group"] for row in three.rows}
    in_c = next(key for key, label in sorted(arm.items()) if label == "C")

    def spiked(column: str, kind: str, value: int) -> Any:
        hit = at(*in_c)
        return stored_as(
            remade(three, **{column: lambda row: value if hit(row) else row[column]}),
            **{column: kind},
        ).in_warehouse()

    return {
        "HUGEINT_below_1e36": spiked("sales", "HUGEINT", 10**36 - 1),
        "HUGEINT_at_1e36": spiked("sales", "HUGEINT", 10**36),
        "DECIMAL_38_2_below_1e36": spiked("sales", "DECIMAL(38,2)", 10**35),
        "DECIMAL_20_0_at_20_digits": spiked("sales", "DECIMAL(20,0)", 10**20 - 1),
        "ratio_denominator_HUGEINT_at_1e36": spiked("visits", "HUGEINT", 10**36),
    }


@call(
    "directed.few_repeats_note",
    "Below 14 independent repeats a several-arm row says one thing more",
)
def _() -> Any:
    from increment.tables import contrast_results_to_readout

    def qualifications(count: int) -> list[Any]:
        assignment = fixed_count(3, {"B": 1, "C": 1}, "shared_block")
        arms = shuffled(3, count, ("A", "B", "C"), seed=70 + count, shared=True)
        study = small(assignment, THREE_ARMS, arms=arms, effects={"B": 2.0, "C": -1.0})

        def tabled(experiment: Any, reader: Any) -> Any:
            rows = contrast_results_to_readout(run(experiment, reader).readout())
            return [row.get("reference_qualification") for row in rows]

        return replace(study, rows=whole(study.rows)).in_warehouse(then=tabled)["then"]

    # The sentence itself is prose; only whether a row carries more than a large design's is kept.
    usual = qualifications(20)[0]
    return {
        "a_large_design_carries_a_note": usual is not None,
        **{
            f"{count}_shared_blocks_differ_from_20": [
                text != usual for text in qualifications(count)
            ]
            for count in (12, 13, 14, 15)
        },
    }


def counted_windows(control: int) -> Study:
    """Five units by sixteen windows, ``control`` of the eighty windows under control."""
    keys = [(f"u{unit:02d}", index) for index in range(16) for unit in range(5)]
    arms = {key: ("control" if place % 2 else "treatment",) for place, key in enumerate(keys)}
    spare = 40 - control
    for key in keys:
        if spare > 0 and arms[key] == ("control",):
            arms[key], spare = ("treatment",), spare - 1
        elif spare < 0 and arms[key] == ("treatment",):
            arms[key], spare = ("control",), spare + 1
    base = small(coin(0.5, "unit_cycle"), allocation(treatment=0.5), arms=arms)
    return replace(base, rows=whole(without_period(base.rows)))


# Coded warnings are recorded per call, so each side of the threshold is a call of its own.
@call("directed.windows_39_control_41_treated", "Fewer than 40 control windows: the coded warning")
def _() -> Any:
    return counted_windows(39).in_warehouse()


@call("directed.windows_41_control_39_treated", "Fewer than 40 treated windows: the coded warning")
def _() -> Any:
    return counted_windows(41).in_warehouse()


@call("directed.windows_40_in_each_arm", "Forty windows in each arm: no coded warning")
def _() -> Any:
    return counted_windows(40).in_warehouse()


@call("directed.weak_denominator_edge", "A ratio's control denominator on each side of too noisy")
def _() -> Any:
    study = counts(("revenue_per_visit",))

    def with_outlier(visits: int) -> Any:
        """One unit's control visits against 1000 everywhere else; the guard trips near 4820."""

        def make(row: Mapping[str, Any]) -> int:
            return visits if row["unit"] == "u00" and not treated(row) else 1000

        return remade(study, visits=make).both()

    return {str(visits): with_outlier(visits) for visits in (4800, 4840, 5400, 5500)}


@call(
    "directed.responses_change_between_runs", "One reader: which stored changes the next run shows"
)
def _() -> Any:
    study = counts(("sales",))
    rows = "analytics.observations"
    treated_rows = (
        f"FROM {LOG} AS s WHERE s.unit = o.unit AND s.cycle = o.cycle AND s.period = o.period "
        "AND s.\"group\" = 'treatment' AND o.unit = 'u01'"
    )
    changes = (
        ("1_as_stored", None),
        (
            "2_one_unit_ten_higher_everywhere",
            f"UPDATE {rows} SET sales = sales + 10 WHERE unit = 'u01'",
        ),
        (
            "3_and_six_higher_when_treated",
            f"UPDATE {rows} AS o SET sales = sales + 6 {treated_rows}",
        ),
        ("4_the_six_taken_back", f"UPDATE {rows} AS o SET sales = sales - 6 {treated_rows}"),
        ("5_the_ten_taken_back", f"UPDATE {rows} SET sales = sales - 10 WHERE unit = 'u01'"),
    )
    out: dict[str, Any] = {}
    with warehouse(study.tables()) as con, TemporaryDirectory() as directory:
        experiment, reader = bound(con, study.definitions(), directory)
        with reader:
            for name, statement in changes:
                if statement is not None:
                    con.raw_sql(statement)
                row = (
                    run(experiment, reader).readout().to_frame(backend="polars").row(0, named=True)
                )
                keep = ("estimate", "standard_error", "mean_control", "lift", "source_snapshot_id")
                out[name] = {column: row[column] for column in keep}
    first = out["1_as_stored"]
    for row in out.values():
        row["same_snapshot_as_first"] = row["source_snapshot_id"] == first["source_snapshot_id"]
    return out


@call("directed.catalog_after_an_edit", "The saved catalog after the definitions change in meaning")
def _() -> Any:
    study = counts(("sales",))
    written = study.definitions()
    louder = copy.deepcopy(written)
    exp(louder)["plan"]["alpha"] = 0.1
    out: dict[str, Any] = {}
    with warehouse(study.tables()) as con, TemporaryDirectory() as directory:
        path = Path(directory, "definitions.yaml")

        def offline() -> Any:
            try:
                experiment, reader = from_definitions(directory)
            except Exception as error:
                return refusal(error, directory)
            with reader:
                return {"alpha": context_of(experiment)["procedures"]["sales"]["alpha"]}

        with bound(con, written, directory)[1]:
            pass
        out["1_as_bound"] = offline()
        path.write_text(json.dumps(written, indent=4), encoding="utf-8")
        out["2_same_meaning_other_layout"] = offline()
        path.write_text(json.dumps(louder, indent=1), encoding="utf-8")
        out["3_another_test_level"] = offline()
        with bound(con, louder, directory)[1]:
            pass
        out["4_bound_again"] = offline()
        path.write_text(json.dumps(written, indent=1), encoding="utf-8")
        out["5_first_definitions_restored"] = offline()
    return out


# --------------------------------------------------------------------------------------
# Directed cases of the method note: rules that no call above reaches
# --------------------------------------------------------------------------------------


@call("directed.calendar_clock_types", "Event times in seconds, milliseconds and nanoseconds")
def _() -> Any:
    study = event_study(metrics=("sales", "events"), complete=("sales", "events"))
    retype = "ALTER TABLE analytics.observations ALTER event_at TYPE"
    end = horizon_end(study)
    late = replace(
        study,
        types={"observations": {"event_at": "TIMESTAMP_NS"}},
        events=(
            # One nanosecond before a step boundary, before the end, and on the end.
            stray(study, "2026-03-02 06:59:59.999999999", sales=100),
            stray(study, "2026-03-02 07:00:00.000000001", sales=1000),
            stray(study, end.strftime("%Y-%m-%d %H:%M:%S"), sales=10000),
            stray(study, "2026-03-01 23:59:59.999999999", sales=20000),
        ),
    )
    return {
        kind: replace(
            study,
            types={"observations": {"event_at": "TIMESTAMP"}},
            sql=(f"{retype} {kind}",),
        ).in_warehouse()
        for kind in ("TIMESTAMP_S", "TIMESTAMP_MS", "TIMESTAMP_NS")
    } | {"nanoseconds_beside_the_boundaries": late.in_warehouse()}


@call("directed.calendar_daylight_saving", "Daily steps from a New York midnight, over 8 March")
def _() -> Any:
    law = on_calendar(
        independent(0.5),
        timedelta(days=1),
        datetime.fromisoformat("2026-03-06T00:00:00-05:00"),
    )
    study = event_study(law, metrics=("sales", "events"), complete=("sales", "events"))
    new_york = ("SET TimeZone = 'America/New_York'",)
    # 00:30 New York time on 10 March is 04:30 UTC: the step that began on 9 March still runs.
    # 02:00 on 9 March is 06:00 UTC, an hour into its step; read without its zone it is a step early.
    after_the_change = replace(
        study,
        events=(
            stray(study, datetime.fromisoformat("2026-03-10T00:30:00-04:00"), sales=1000),
            stray(study, datetime.fromisoformat("2026-03-09T02:00:00-04:00"), sales=300),
        ),
    )
    wall_clock = replace(
        after_the_change,
        types={"observations": {"event_at": "TIMESTAMP"}},
        sql=(
            *new_york,
            "UPDATE analytics.observations SET event_at = "
            "(event_at AT TIME ZONE 'UTC') AT TIME ZONE 'America/New_York'",
        ),
    )
    return {
        "instants": after_the_change.both(),
        "instants_session_in_new_york": replace(after_the_change, sql=new_york).in_warehouse(),
        "local_wall_clock_without_a_zone": wall_clock.in_warehouse(),
    }


@call("directed.calendar_step_words", "Steps written as months, years, days and weeks")
def _() -> Any:
    study = event_study(metrics=("sales", "events"))

    def stretched(step: str, hours: int) -> Any:
        """Every event as far into its longer step as it was into its hour."""
        start = f"epoch_us(TIMESTAMPTZ {literal(START)})"
        longer = replace(
            study,
            sql=(
                "UPDATE analytics.observations SET event_at = "
                f"make_timestamptz({start} + (epoch_us(event_at) - {start}) * {hours})",
            ),
        )
        calendar = {"start": "2026-03-02T00:00:00Z", "step": step}
        return declared(
            longer, calendar_design(longer, calendar), metrics=longer.metrics, **longer.options
        )

    return {
        "P1M_is_30_days": stretched("P1M", 30 * 24),
        "P1Y_is_365_days": stretched("P1Y", 365 * 24),
        "P1W": stretched("P1W", 7 * 24),
        "1_day": stretched("1 day", 24),
        "1_days_12_hours": stretched("1 days 12:00:00", 36),
    }


@call("directed.calendar_name_clashes", "Value columns named like a role the calendar computes")
def _() -> Any:
    study = event_study(metrics=("sales",))

    def named(column: str, *statements: str) -> Any:
        return replace(
            study,
            sql=(f'ALTER TABLE analytics.observations RENAME COLUMN sales TO "{column}"',)
            + statements,
            options={"facts": (FACTS[0], {"name": "sale", "column": column}, OCCURRENCE)},
        ).in_warehouse()

    return {name: named(name) for name in ("cycle", "period", "step", "group", "Cycle", "STEP")} | {
        "unread_columns_named_like_roles": spoiled(
            study,
            "ALTER TABLE analytics.observations ADD COLUMN cycle BIGINT DEFAULT 7",
            "ALTER TABLE analytics.observations ADD COLUMN step BIGINT DEFAULT 9",
        )
    }


@call("directed.metric_reads_a_role", "Off a calendar: facts on a role column, or on one column")
def _() -> Any:
    study = counts(("sales",))

    def reading(column: str) -> Any:
        facts = (FACTS[0], {"name": "sale", "column": column})
        return replace(study, options={"facts": facts}).in_warehouse()

    ratio = replace(study, metrics=("revenue_per_visit",))
    same_fact = {"revenue_per_visit": {"denominator": {"fact": "revenue", "aggregation": "sum"}}}
    same_column = (FACTS[0], FACTS[3], {"name": "visit", "column": "revenue"})
    return {name: reading(name) for name in ("cycle", "period", "step", "unit")} | {
        "ratio_of_a_fact_to_itself": replace(
            ratio, options={"metric_changes": same_fact}
        ).in_warehouse(),
        "ratio_of_two_facts_on_one_column": replace(
            ratio, options={"facts": same_column}
        ).in_warehouse(),
    }


@call("directed.boolean_facts", "Boolean columns behind a ratio, an adjusted mean and a mean")
def _() -> Any:
    study = counts(("sales", "revenue_per_visit", "adjusted_sales"))
    flags = remade(
        study,
        sales=lambda row: row["sales"] % 3 == 0,
        revenue=lambda row: row["revenue"] % 2 == 0,
        visits=lambda row: row["visits"] % 4 != 0,
    )
    return {"every_fact_BOOLEAN": flags.in_warehouse()}


@call("directed.facts_without_a_sum", "Text and date columns behind each metric kind")
def _() -> Any:
    study = counts(COUNTED)
    dates = "ALTER TABLE analytics.observations ALTER {0} TYPE DATE USING DATE '2026-01-01'"
    texts = "ALTER TABLE analytics.observations ALTER {0} TYPE VARCHAR"

    def of(metric: str, statement: str, column: str) -> Any:
        return spoiled(replace(study, metrics=(metric,)), statement.format(column))

    return {
        "mean_of_dates": of("sales", dates, "sales"),
        "conversion_of_dates": of("converted", dates, "converted"),
        "ratio_with_a_text_denominator": of("revenue_per_visit", texts, "visits"),
        "text_fact_beside_a_misplaced_response": spoiled(
            replace(study, metrics=("sales",)), texts.format("sales"), *FAULTS["response_key"]
        ),
    }


@call("directed.events_off_the_schedule", "On a calendar: events of unknown units, in and out")
def _() -> Any:
    study = event_study(metrics=("sales", "events"))
    end = horizon_end(study)

    def with_events(*events: Mapping[str, Any]) -> Any:
        return replace(study, events=events).in_warehouse()

    return {
        "unknown_unit_inside": with_events(stray(study, START + 7 * HOUR, unit="u99")),
        "unknown_unit_outside": with_events(stray(study, end + HOUR, unit="u99")),
        "null_unit_inside": with_events(stray(study, START + 7 * HOUR, unit=None)),
        "null_unit_outside": with_events(stray(study, START - HOUR, unit=None)),
        "null_unit_and_null_time": with_events({**stray(study, end, unit=None), "event_at": None}),
        "null_time_beside_none_inside": spoiled(
            study,
            "UPDATE analytics.observations SET event_at = CASE WHEN unit = 'u01' THEN NULL "
            "ELSE event_at + INTERVAL 30 DAY END",
        ),
    }


@call("directed.unit_names", "Units whose text and quoted text sort differently")
def _() -> Any:
    study = counts(("sales",))
    names = {"u00": "m", "u01": "it's", "u02": "Z", "u03": "\u00e9t\u00e9", "u04": 'say "hi"'}
    rename = tuple(
        f"UPDATE analytics.{table} SET unit = {literal(new)} WHERE unit = '{old}'"
        for table in ("roster", "schedule", "observations")
        for old, new in names.items()
    )
    gaps = (at("u00", 0, 0, 1), at("u01", 2, 1, 1), at("u02", 1, 0, 2))
    return {
        "complete": replace(study, sql=rename).in_warehouse(),
        "three_units_unobserved": replace(absent(study, *gaps), sql=rename).in_warehouse(),
        "two_units_unassigned": spoiled(
            study,
            *rename,
            f"DELETE FROM {LOG} WHERE unit IN ({literal(names['u01'])}, 'm') AND cycle = 3",
        ),
        "blank_unit": spoiled(
            study,
            *(
                f"UPDATE analytics.{table} SET unit = '' WHERE unit = 'u02'"
                for table in ("roster", "schedule", "observations")
            ),
        ),
    }


@call(
    "directed.total_limits",
    "The largest period total by declared scale, and large cancelling steps",
)
def _() -> Any:
    study = counts(("sales",), units=4)

    def spiked(kind: str, first: Any, second: Any = 0) -> Any:
        steps = {1: first, 2: second}
        hit = at("u02", 1, 1)
        make = lambda row: steps[row["step"]] if hit(row) and row["step"] else row["sales"]  # noqa: E731
        return stored_as(remade(study, sales=make), sales=kind).in_warehouse()

    return {
        "DECIMAL_38_0_below_1e36": spiked("DECIMAL(38,0)", 10**36 - 1),
        "DECIMAL_38_0_at_1e36": spiked("DECIMAL(38,0)", 10**36),
        "DECIMAL_38_0_negative_at_1e36": spiked("DECIMAL(38,0)", -(10**36)),
        "DECIMAL_38_1_at_1e36": spiked("DECIMAL(38,1)", 10**36),
        "DECIMAL_38_4_below_1e34": spiked("DECIMAL(38,4)", 10**34 - 1),
        "DECIMAL_38_4_two_steps_at_1e34": spiked("DECIMAL(38,4)", 10**34 - 1, 1),
        "DECIMAL_38_0_steps_cancel": spiked("DECIMAL(38,0)", 9 * 10**37, -9 * 10**37),
        "HUGEINT_at_1e38": spiked("HUGEINT", 10**38, -(10**38)),
        "HUGEINT_just_below_1e38_cancel": spiked("HUGEINT", 10**38 - 1, -(10**38 - 1)),
        "BIGINT_two_steps_exceed_64_bits_negative": spiked("BIGINT", -(2**63), -(2**63)),
        # Four rows of one step: the running total passes 2**127, the total is what it was.
        "DECIMAL_38_0_rows_of_a_step_cancel": spoiled(
            stored_as(study, sales="DECIMAL(38,0)"),
            *(
                f"INSERT INTO analytics.observations VALUES ('u02', 1, 1, 1, {sign}{9 * 10**37}, "
                "0, 0, 0)"
                for sign in ("", "", "-", "-")
            ),
        ),
    }


@call(
    "directed.many_thin_units", "Twenty-five units without two windows per arm: how many are named"
)
def _() -> Any:
    arms = {
        (f"u{unit:02d}", w): (("control", "treatment")[w],) for unit in range(25) for w in (0, 1)
    }
    base = small(coin(0.5, "unit_cycle"), allocation(treatment=0.5), arms=arms)
    return replace(base, rows=whole(without_period(base.rows))).in_warehouse()


@call("directed.one_unit", "A roster of one unit by law and metric")
def _() -> Any:
    names = ("sales", "revenue_per_visit", "adjusted_sales")
    study = counts(names, units=1)
    single = replace(study, metrics=("sales",))
    windows = window_study(metrics=("sales", "revenue_per_visit"))
    alone = replace(windows, rows=[row for row in windows.rows if row["unit"] == "u01"])
    shared = small(shared_order(0.5), arms=paired_orders(1, 10, shared=True, flip=2), units=1)
    base = three_arm_study()
    three = replace(base, rows=[row for row in whole(base.rows) if row["unit"] == "u01"])
    control = next(row for row in three.rows if row["group"] == "A")
    treated_b = next(row for row in three.rows if row["group"] == "B")

    def lost(row: Mapping[str, Any]) -> Study:
        return absent(three, at(row["unit"], row["cycle"], row["period"]))

    return {
        "independent_order.mean": single.in_warehouse(),
        "independent_order.ratio": replace(study, metrics=("revenue_per_visit",)).in_warehouse(),
        "independent_order.adjusted_mean": replace(
            study, metrics=("adjusted_sales",)
        ).in_warehouse(),
        "independent_order.ratio_and_mean": replace(study, metrics=names[:2]).in_warehouse(),
        "independent_order.mean_unobserved": absent(single, at("u00", 1, 0, 1)).in_warehouse(),
        "shared_order.mean": replace(shared, rows=whole(shared.rows)).in_warehouse(),
        "coin_per_window": alone.in_warehouse(),
        "three_arms.every_pair_unobserved": lost(control).both(),
        "three_arms.one_pair_unobserved": lost(treated_b).both(),
    }


@call("directed.metrics_read_by_a_subset", "run(metrics=): what the other metrics can still refuse")
def _() -> Any:
    study = counts(("sales", "converted"))
    floating = stored_as(study, converted="DOUBLE")
    gone = replace(study, sql=("ALTER TABLE analytics.observations DROP converted",))
    only = {"run_options": {"metrics": ["sales"]}}
    return {
        "floating_fact_of_an_unread_metric": floating.in_warehouse(**only),
        "missing_fact_of_an_unread_metric": gone.in_warehouse(**only),
        "both_read": floating.in_warehouse(),
    }


@call("directed.column_name_case", "A declared column name in another case than the relation's")
def _() -> Any:
    study = counts(("sales",))
    design = declaration(study.assignment, 4)

    def named(design_changes: Mapping[str, Any], *statements: str, **options: Any) -> Any:
        return declared(replace(study, sql=statements), {**design, **design_changes}, **options)

    upper = (FACTS[0], {"name": "sale", "column": "SALES"})
    return {
        "unit_role": named({"columns": {"unit": "Unit"}}),
        "fact_column": named({}, facts=upper),
        "relation": named({"roster": "analytics.ROSTER"}),
        "log_missing_for_a_coin_without_shares": spoiled(
            window_study(), "DROP TABLE analytics.schedule"
        ),
        "stand_in_beside_the_same_name_in_capitals": replace(
            window_study(),
            sql=("ALTER TABLE analytics.observations ADD COLUMN PERIOD BIGINT DEFAULT 3",),
        ).in_warehouse(),
    }


# Statements that each break one thing; a run meets them in the order written here.
FAULTS = {
    "roster_column": ("ALTER TABLE analytics.roster RENAME unit TO store",),
    "log_column": ('ALTER TABLE analytics.schedule RENAME "group" TO arm',),
    "response_column": ("ALTER TABLE analytics.observations DROP step",),
    "floating_fact": ("ALTER TABLE analytics.observations ALTER sales TYPE DOUBLE",),
    "forecast_column": ("ALTER TABLE analytics.forecasts RENAME forecast TO prediction",),
    "roster_repeat": ("INSERT INTO analytics.roster VALUES ('u01')",),
    "log_repeat": (f"INSERT INTO {LOG} SELECT * FROM {LOG} LIMIT 1",),
    "log_gap": (f"DELETE FROM {LOG} WHERE unit = 'u02' AND cycle = 1",),
    "log_third_arm": (f"UPDATE {LOG} SET \"group\" = 'other' WHERE unit = 'u03' AND cycle = 0",),
    "log_quota": (f"UPDATE {LOG} SET \"group\" = 'control' WHERE unit = 'u04' AND cycle = 2",),
    "log_split": (
        f"UPDATE {LOG} SET \"group\" = CASE period WHEN 0 THEN 'control' ELSE 'treatment' END "
        "WHERE NOT (unit = 'u04' AND cycle = 2) AND \"group\" <> 'other'",
    ),
    "forecast_late": ("UPDATE analytics.forecasts SET forecast_at = assigned_at",),
    "forecast_gap": ("DELETE FROM analytics.forecasts WHERE unit = 'u05' AND cycle = 1",),
    "response_key": (
        "UPDATE analytics.observations SET cycle = 9 WHERE unit = 'u05' AND step = 1",
    ),
    "response_overflow": (
        "ALTER TABLE analytics.observations ALTER sales TYPE DECIMAL(38,0)",
        "UPDATE analytics.observations SET sales = 99999999999999999999999999999999999999 "
        "WHERE unit = 'u01' AND cycle = 0 AND period = 0 AND step = 1",
    ),
}


@call("directed.first_refusal", "Two faults at once in the stored rows: which one is reported")
def _() -> Any:
    study = counts(("sales", "adjusted_sales"))
    names = list(FAULTS)
    pairs = [*zip(names, names[1:], strict=False), ("roster_column", "forecast_column")]
    pairs += [("roster_repeat", "log_third_arm"), ("log_split", "response_key")]
    # The later fault is stored first, so the order of the statements decides nothing.
    clash = {("response_column", "response_key"), ("floating_fact", "response_overflow")}
    return {
        f"{first}+{second}": spoiled(study, *FAULTS[second], *FAULTS[first])
        for first, second in pairs
        if (first, second) not in clash
    }


@call("directed.first_refusal_on_a_calendar", "Two faults at once in a feed of timed events")
def _() -> Any:
    study = event_study(metrics=("sales", "events"))
    null_time = "UPDATE analytics.observations SET event_at = NULL WHERE unit = 'u01'"
    text_time = "ALTER TABLE analytics.observations ALTER event_at TYPE VARCHAR"
    floating = "ALTER TABLE analytics.observations ALTER sales TYPE DOUBLE"
    unknown = "UPDATE analytics.observations SET unit = 'u99' WHERE unit = 'u02'"
    gap = FAULTS["log_gap"][0]
    return {
        "text_time+floating_fact": spoiled(study, floating, text_time),
        "log_gap+null_time": spoiled(study, null_time, gap),
        "null_time+unknown_unit": spoiled(study, unknown, null_time),
    }


@call("directed.first_refusal_on_load", "Two faults at once in the declaration")
def _() -> Any:
    def design(d: dict[str, Any]) -> dict[str, Any]:
        return exp(d)["design"]

    faults: dict[str, Callable[[dict[str, Any]], Any]] = {
        "references": lambda d: design(d).update(contrast_references={"sales": "x"}),
        "washout": lambda d: design(d)["assignment"]["window"].update(washout_steps=-1),
        "carryover": lambda d: design(d)["assignment"]["window"].update(carryover_order=5),
        "cycles": lambda d: design(d).update(cycles=0),
        "overlap": lambda d: design(d).update(columns={"cycle": "period"}),
        "allocation": lambda d: exp(d)["allocation"].pop("control"),
        "cluster": lambda d: exp(d).update(cluster="region"),
        "breakouts": lambda d: exp(d).update(breakouts=[{"property": "region"}]),
        "winsorization": lambda d: metric_of(d).update(winsorization={"upper_value": 10}),
        "coverage": lambda d: design(d).update(complete_event_metrics=["other"]),
        "unknown_metric": lambda d: exp(d)["plan"].update(primary=["sales", "other"]),
        "q": lambda d: exp(d)["plan"].update(q=0.05),
        "inference": lambda d: exp(d)["plan"].update(inference={"kind": "always_valid"}),
        "secondary": lambda d: exp(d)["plan"].update(secondaries=["converted"]),
        "unequal": lambda d: exp(d).update(allocation={"control": 0.4, "treatment": 0.6}),
        "fact_missing": lambda d: d["fact_sources"][0]["facts"][1].update(missing="zero"),
    }
    names = list(faults)

    def both(first: str, second: str) -> Any:
        def mutate(written: dict[str, Any]) -> None:
            written["metrics"].append({"name": "converted", **METRICS["converted"]})
            faults[second](written)
            faults[first](written)

        return changed(mutate)

    pairs = [*zip(names, names[1:], strict=False), ("washout", "cycles"), ("washout", "cluster")]
    return {f"{a}+{b}": both(a, b) for a, b in pairs}


@call("directed.allocation_rules", "Written allocations beside each law's own shares")
def _() -> Any:
    three = three_arm_study()
    counted = small(
        fixed_count(3, 1, "unit_cycle"),
        allocation(treatment=1 / 3),
        arms=shuffled(4, 8, ("control", "control", "treatment"), seed=61, shared=False),
    )
    windows = small(
        coin(0.3, "unit_cycle"),
        allocation(treatment=0.3),
        arms=flips(5, 16, {"treatment": 0.3}, control="control", shared=False),
    )

    def shares(study: Study, written: Mapping[str, float], **more: Any) -> Any:
        return changed(lambda d: exp(d).update(allocation=dict(written), **more), study)

    third, up = 1 / 3, math.nextafter(1 / 3, 1)
    return {
        "paired.one_float_up": shares(
            small(), {"control": 0.5, "treatment": math.nextafter(0.5, 1)}
        ),
        "paired.total_past_one": shares(small(), {"control": 0.5, "treatment": 0.5 + 1e-11}),
        "paired.zero_share": shares(small(), {"control": 1.0, "treatment": 0.0}),
        "fixed_count.complement_share": shares(counted, {"control": 1 - third, "treatment": third}),
        "fixed_count.one_float_up": shares(counted, {"control": 2 / 3, "treatment": up}),
        "per_arm.one_float_up": shares(three, {"A": third, "B": up, "C": third}),
        "per_arm.two_floats_up": shares(
            three, {"A": third, "B": math.nextafter(up, 1), "C": third}
        ),
        "per_arm.an_arm_left_out": shares(three, {"A": 0.5, "B": 0.5}),
        "per_arm.control_has_a_count": changed(
            lambda d: (exp(d).pop("allocation", None), exp(d).update(control_group="B")), three
        ),
        "per_arm.control_has_a_count_and_a_share": shares(
            three, {"A": third, "B": third, "C": third}, control_group="B"
        ),
        "coin.shares_total_one_in_floats": shares(windows, {"control": 0.7, "treatment": 0.3}),
        "coin.one_float_up": shares(windows, {"control": 0.7, "treatment": math.nextafter(0.3, 1)}),
    }


@call("directed.declared_types", "Numbers written as text, flags and fractions in the design")
def _() -> Any:
    def edited(mutate: Callable[[dict[str, Any]], Any], study: Study | None = None) -> Any:
        return changed(lambda d: mutate(exp(d)["design"]["assignment"]), study)

    windows = window_study()
    return {
        "washout_true": edited(lambda a: a["window"].update(washout_steps=True)),
        "carryover_text": edited(lambda a: a["window"].update(carryover_order="0")),
        "carryover_true": edited(lambda a: a["window"].update(carryover_order=True)),
        "observation_text": edited(lambda a: a["window"].update(observation_steps="1")),
        "observation_whole_float": edited(lambda a: a["window"].update(observation_steps=1.0)),
        "probability_text": edited(lambda a: a["sequence"].update(probability_ct="0.5")),
        "paired_periods_4": edited(lambda a: a.update(periods_per_cycle=4)),
        "paired_periods_whole_float": edited(lambda a: a.update(periods_per_cycle=2.0)),
        "coin_periods_2": edited(lambda a: a.update(periods_per_cycle=2), windows),
    }


@call("directed.snapshot_id_by_metric", "Which metrics' responses move a result's snapshot id")
def _() -> Any:
    study = counts(FULL_NAMES)
    out: dict[str, Any] = {}
    with warehouse(study.tables()) as con, TemporaryDirectory() as directory:
        experiment, reader = bound(con, study.definitions(), directory)
        with reader:

            def ids() -> dict[str, tuple[Any, Any]]:
                found = {}
                for name in FULL_NAMES:
                    readout = run(experiment, reader, metrics=[name]).readout()
                    row = readout.to_frame(backend="polars").row(0, named=True)
                    found[name] = row["source_snapshot_id"], row["estimate"]
                return found

            before = ids()
            con.raw_sql(
                "UPDATE analytics.observations SET sales = sales + 1, revenue = revenue + 7, "
                "converted = 1 - converted WHERE unit = 'u01' AND period = 0"
            )
            after = ids()
    for name in FULL_NAMES:
        out[name] = {
            "estimate_changed": before[name][1] != after[name][1],
            "snapshot_id_changed": before[name][0] != after[name][0],
        }
    return out


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
