"""Compile generated warehouse SQL without reading or writing warehouse data."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from hashlib import sha1
from typing import TYPE_CHECKING
from uuid import uuid4

import ibis
import ibis.expr.datatypes as dt

if TYPE_CHECKING:
    from sqlglot import exp


@dataclass(frozen=True, slots=True)
class CompileCase:
    name: str
    schemas: dict[str, ibis.Schema]
    builder: Callable[[dict[str, str], str], object]
    table_names: dict[str, str]
    dialect: str

    def build(self, table_names: dict[str, str]):
        return self.builder(table_names, self.dialect)

    def compile(self, expression) -> str:
        if isinstance(expression, str):
            return expression
        return str(ibis.to_sql(expression, dialect=self.dialect))


@cache
def _shared_compile_table_name(dialect: str, schema_key: tuple) -> str:
    digest = sha1(repr(schema_key).encode()).hexdigest()[:12]
    return f"incr_compile_{dialect}_{digest}_{uuid4().hex[:8]}"


def _schema_key(schema: ibis.Schema) -> tuple:
    return tuple((name, str(dtype)) for name, dtype in schema.items())


@dataclass(frozen=True, slots=True)
class BigQueryCompileSession:
    client: object
    default_dataset: object
    query_config_factory: Callable[..., object]


class WarehouseCompileError(AssertionError):
    def __init__(self, dialect: str, statement_name: str, engine_message: str):
        self.dialect = dialect
        self.statement_name = statement_name
        self.engine_message = engine_message
        super().__init__(
            f"{dialect} compile failed for statement {statement_name}: {engine_message}"
        )


def _schema(fields):
    types = {
        "STRING": dt.string,
        "INT64": dt.int64,
        "FLOAT64": dt.float64,
        "DATE": dt.date,
        "TIMESTAMP_UTC_US": dt.Timestamp("UTC"),
        "BOOLEAN": dt.boolean,
    }
    return ibis.schema({name: types[tag] for name, tag, _nullable in fields})


def _digest_builder(key, stage, fields_override=None):
    def build(table_names, dialect):
        from increment.query.artifact_digest import (
            _BUCKET_HEX_LEN,
            _row_hash_relation,
            _row_token_expr,
            _sql_binary_hex_expr,
        )
        from increment.query.schemas import UNIT_DAY_ARTIFACT_RELATION_SCHEMAS

        fields = fields_override or UNIT_DAY_ARTIFACT_RELATION_SCHEMAS[key]
        table = ibis.table(_schema(fields), name=table_names[key])
        tags = {
            "STRING": (1, "string"),
            "INT64": (2, "int"),
            "FLOAT64": (3, "float"),
            "DATE": (4, "date"),
            "TIMESTAMP_UTC_US": (5, "timestamp"),
            "BOOLEAN": (6, "other"),
        }
        tagged = [(name, *tags[tag]) for name, tag, _nullable in fields]
        if stage == "row_token":
            return table.select(
                row_token=_row_token_expr(table, tagged, dialect=dialect, digest_format=4)
            )
        hashed = _row_hash_relation(table, tagged, dialect=dialect, digest_format=4)
        if stage == "row_hash":
            return hashed
        hex_hash = _sql_binary_hex_expr(hashed.h, dialect=dialect)
        if stage == "bucket":
            return hashed.select(bucket=hex_hash.substr(0, _BUCKET_HEX_LEN), row_hash=hex_hash)
        bucketed = hashed.select(bucket=hex_hash.substr(0, _BUCKET_HEX_LEN), row_hash=hex_hash)
        if stage == "bucket_digest":
            order = ibis.asc(bucketed.row_hash, nulls_first=dialect == "bigquery")
            return bucketed.group_by("bucket").aggregate(
                bucket_digest=bucketed.row_hash.group_concat(sep="", order_by=order),
                row_count=bucketed.count(),
            )
        if stage == "count":
            return table.aggregate(row_count=table.count())
        if stage == "validation":
            invalid = ibis.or_(
                *[table[name].isnull() for name, _tag, nullable in fields if not nullable]
            )
            return table.aggregate(row_count=table.count(), invalid_values=invalid.any())
        raise AssertionError(stage)

    return build


_CAPTURED_CUPED_EXPRESSIONS = None
_CAPTURED_CUPED_MATERIALIZATIONS = None
_CAPTURED_CUPED_SCHEMAS = {}
_CAPTURED_CUPED_EXPRESSION_SCHEMAS = []


def _capture_public_cuped_expressions():  # noqa: PLR0915
    """Capture DuckDB SQL emitted by public CUPED readouts and CTAS operations."""
    global _CAPTURED_CUPED_EXPRESSIONS, _CAPTURED_CUPED_MATERIALIZATIONS
    global _CAPTURED_CUPED_SCHEMAS, _CAPTURED_CUPED_EXPRESSION_SCHEMAS
    if _CAPTURED_CUPED_EXPRESSIONS is not None:
        return _CAPTURED_CUPED_EXPRESSIONS

    import datetime as py_datetime
    import tempfile
    import warnings
    from pathlib import Path

    import ibis.expr.types as ir
    import yaml

    from increment import View, from_definitions, run
    from increment.errors import IncrementWarning
    from tests.warehouse_cuped_cases import mixed_cuped_definitions_yaml, mixed_cuped_event_rows

    arms = ("control", "treatment", "third")
    rows = []
    for arm_index, arm in enumerate(arms):
        for index in range(30):
            rows.append(
                {
                    "user_id": f"{arm}-{index}",
                    "variant": arm,
                    "date": py_datetime.date(2025, 1, 10),
                    "revenue": float(4 + index % 7 + arm_index * 1.25 + index % 3 * 0.17),
                    "orders": float(1 + index % 4),
                    "pre_revenue": None if index % 9 == 0 else float(8 + index % 13 + arm_index),
                    "country": ("north", "south", "north")[index % 3],
                    "device": ("mobile", "desktop", "desktop")[index % 3],
                    "new_user": "new" if index % 4 == 0 else "existing",
                    "signups": float((index * 7 + arm_index) % 9),
                    "region": None if index % 6 == 0 else ("east", "west")[index % 2],
                }
            )
    materializations = []
    expressions = []
    con = ibis.duckdb.connect()
    event_name = "cuped_compile_events"
    con.create_table(event_name, obj=mixed_cuped_event_rows(rows), overwrite=True)
    _CAPTURED_CUPED_SCHEMAS = {event_name: con.table(event_name).schema()}
    backend_type = type(con)
    original_to_pyarrow = backend_type.to_pyarrow
    original_create_table = backend_type.create_table

    def capture_to_pyarrow(backend, expression, *args, **kwargs):
        if backend is con and isinstance(expression, ir.Expr):
            expressions.append(expression)
            _CAPTURED_CUPED_EXPRESSION_SCHEMAS.append(dict(_CAPTURED_CUPED_SCHEMAS))
        return original_to_pyarrow(backend, expression, *args, **kwargs)

    def capture_create_table(backend, name, obj=None, *args, **kwargs):
        if backend is con and isinstance(obj, ir.Table):
            materializations.append((obj, dict(_CAPTURED_CUPED_SCHEMAS)))
            _CAPTURED_CUPED_SCHEMAS[str(name)] = obj.schema()
        return original_create_table(backend, name, obj, *args, **kwargs)

    backend_type.to_pyarrow = capture_to_pyarrow
    backend_type.create_table = capture_create_table
    try:
        with tempfile.TemporaryDirectory() as directory:
            source = f'"{event_name}"'
            for route in ("cells", "qr"):
                config = yaml.safe_load(mixed_cuped_definitions_yaml(source, breakout=True))
                experiment = config["experiments"][0]
                experiment["allocation"] = dict.fromkeys(arms, 1 / 3)
                covariates = [
                    {
                        "name": name,
                        "kind": "categorical",
                        "property": name,
                        "source": "events",
                    }
                    for name in ("country", "device")
                ]
                if route == "qr":
                    covariates.insert(
                        0,
                        {
                            "name": "pre_revenue",
                            "kind": "continuous",
                            "property": "pre_revenue",
                            "source": "events",
                            "missing": "impute-indicator",
                        },
                    )
                for role in ("primary", "guardrails", "secondaries"):
                    entries = experiment["plan"].get(role, [])
                    if isinstance(entries, dict):
                        entries = [entries]
                    for entry in entries:
                        entry["decision_method"]["covariates"] = covariates
                path = Path(directory) / f"{route}.yaml"
                path.write_text(yaml.safe_dump(config, sort_keys=False))
                experiment, resolver = from_definitions(path, con, experiment_name="mixed_cuped")
                try:
                    run(experiment, resolver, metrics=["revenue", "rpo"])
                    breakout = View(view="breakout", grain="total")
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", IncrementWarning)
                        run(
                            experiment.with_views(breakout),
                            resolver,
                            views=(breakout,),
                            metrics=["revenue", "rpo"],
                        )
                finally:
                    resolver.close()
    finally:
        backend_type.to_pyarrow = original_to_pyarrow
        backend_type.create_table = original_create_table
        con.drop_table(event_name, force=True)
        con.disconnect()
    _CAPTURED_CUPED_EXPRESSIONS = tuple(expressions)
    _CAPTURED_CUPED_MATERIALIZATIONS = tuple(materializations)
    return _CAPTURED_CUPED_EXPRESSIONS


def _snowflake_nan_predicate(value_sql: str) -> exp.Expression:
    import sqlglot.expressions as sge

    return sge.Var(this=f"({value_sql}) = 'NaN'::FLOAT")


def _transpile_captured_raw_sql(expression, dialect):
    import sqlglot
    from ibis.expr import operations as ops
    from sqlglot import exp

    def transpile(query, description):
        if dialect in {"bigquery", "snowflake"}:
            statements = sqlglot.parse(query, read="duckdb")
            if len(statements) != 1:
                raise ValueError(f"captured CUPED SQL {description} must contain one query")
            statement = statements[0]
            for cte in statement.find_all(exp.CTE):
                cte.set("materialized", None)
            if dialect == "snowflake":
                for is_nan in tuple(statement.find_all(exp.IsNan)):
                    value = is_nan.this.sql(dialect=dialect)
                    is_nan.replace(_snowflake_nan_predicate(value))
                for is_inf in tuple(statement.find_all(exp.IsInf)):
                    infinity = exp.Cast(
                        this=exp.Literal.string("Inf"),
                        to=exp.DataType.build("DOUBLE"),
                    )
                    is_inf.replace(
                        exp.EQ(this=exp.Abs(this=is_inf.this.copy()), expression=infinity)
                    )
                return statement.sql(dialect=dialect)

            statements = sqlglot.transpile(
                statement.sql(dialect="duckdb"),
                read="duckdb",
                write=dialect,
            )
            if len(statements) != 1:
                raise ValueError(f"captured CUPED SQL {description} must contain one query")
            return statements[0]

        statements = sqlglot.transpile(query, read="duckdb", write=dialect)
        if len(statements) != 1:
            raise ValueError(f"captured CUPED SQL {description} must contain one query")
        return statements[0]

    root = expression.op()
    replacements = {}
    for operation in root.find(ops.SQLQueryResult):
        replacements[operation] = ops.SQLQueryResult(
            query=transpile(operation.query, "query result"),
            schema=operation.schema,
            source=operation.source,
        )
    for operation in root.find(ops.SQLStringView):
        replacements[operation] = ops.SQLStringView(
            parent=operation.parent,
            query=transpile(operation.query, "string view"),
            schema=operation.schema,
        )
    return root.replace(replacements).to_expr() if replacements else expression


def _compiler_sqlglot_query(expression, dialect):
    import ibis.backends.sql.compilers as compilers

    compiler = getattr(compilers, dialect).compiler
    queries = compiler.to_sqlglot(expression.unbind())
    if isinstance(queries, list):
        if len(queries) != 1:
            raise ValueError(f"captured expression must compile to one query, got {len(queries)}")
        return queries[0]
    return queries


def _portable_nonfinite_ast(query, dialect):
    if dialect != "snowflake":
        return query

    from sqlglot import exp

    for is_nan in tuple(query.find_all(exp.IsNan)):
        value = is_nan.this.sql(dialect=dialect)
        is_nan.replace(_snowflake_nan_predicate(value))
    for is_inf in tuple(query.find_all(exp.IsInf)):
        infinity = exp.Cast(this=exp.Literal.string("Inf"), to=exp.DataType.build("DOUBLE"))
        is_inf.replace(exp.EQ(this=exp.Abs(this=is_inf.this.copy()), expression=infinity))
    return query


def _captured_relation_schemas(expression, index, schema_snapshot, query):
    from ibis.expr import operations as ops
    from sqlglot import exp

    cte_names = {cte.alias_or_name for cte in query.find_all(exp.CTE)}
    if schema_snapshot is None:
        schema_snapshot = _CAPTURED_CUPED_EXPRESSION_SCHEMAS[index]
    relation_schemas = dict(schema_snapshot)
    relation_schemas.update(
        {
            relation.name: relation.schema
            for relation in expression.op().find(ops.DatabaseTable)
            if relation.name not in cte_names
        }
    )
    relation_schemas.update(
        {relation.name: relation.schema for relation in expression.op().find(ops.InMemoryTable)}
    )
    table_refs = {table.name for table in query.find_all(exp.Table) if table.name not in cte_names}
    return {name: relation_schemas[name] for name in sorted(table_refs)}


def _captured_statement_template(expression, dialect, index, schema_snapshot):
    from sqlglot import exp

    target_expression = _transpile_captured_raw_sql(expression, dialect)
    query = _portable_nonfinite_ast(_compiler_sqlglot_query(target_expression, dialect), dialect)
    schemas = _captured_relation_schemas(expression, index, schema_snapshot, query)
    schema_roles = {}
    relation_roles = {}
    table_roles = []
    for name in sorted(schemas):
        schema_key = _schema_key(schemas[name])
        placeholder = schema_roles.get(schema_key)
        if placeholder is None:
            placeholder = f"__INCREMENT_COMPILE_SOURCE_{len(schema_roles):04d}__"
            schema_roles[schema_key] = placeholder
            table_roles.append((placeholder, name))
        relation_roles[name] = placeholder
    for table in query.find_all(exp.Table):
        role = relation_roles.get(table.name)
        if role is None:
            continue
        table.set("this", exp.to_identifier(role, quoted=True))
        table.set("db", None)
        table.set("catalog", None)
    return query.sql(dialect=dialect), schemas, tuple(table_roles)


def _captured_statement_case(
    expression,
    dialect,
    index,
    *,
    schema_snapshot=None,
    statement_kind="readout",
    family="cuped",
):
    template, schemas, table_roles = _captured_statement_template(
        expression, dialect, index, schema_snapshot
    )
    table_names = {
        name: _shared_compile_table_name(dialect, _schema_key(schema))
        for name, schema in schemas.items()
    }

    def build(requested_table_names, _dialect):
        statement = template
        for placeholder, name in table_roles:
            statement = statement.replace(
                placeholder, requested_table_names.get(name, table_names[name])
            )
        return statement

    return CompileCase(
        f"{family}.{statement_kind}.{index:04d}",
        schemas,
        build,
        table_names,
        dialect,
    )


_SWITCHBACK_DEFINITIONS = """
dialect: duckdb
fact_sources:
  - name: steps
    sql: SELECT * FROM main.sb_observations
    timestamp_column: event_at
    entities: [store_id]
    facts:
      - {name: exposure, column: null}
      - {name: purchase, column: purchase}
      - {name: revenue, column: revenue}
      - {name: session, column: session}
      - {name: converted, column: converted}
exposures: [{name: assignment, fact: exposure}]
metrics:
  - {type: mean, name: orders, entity: store_id, fact: purchase, aggregation: sum}
  - {type: mean, name: adjusted_orders, entity: store_id, fact: purchase, aggregation: sum}
  - {type: mean, name: revenue, entity: store_id, fact: revenue, aggregation: sum}
  - {type: conversion, name: converted, entity: store_id, fact: converted}
  - type: ratio
    name: orders_per_session
    entity: store_id
    numerator: {fact: purchase, aggregation: sum}
    denominator: {fact: session, aggregation: sum}
experiments:
  - name: switchback
    exposure: assignment
    unit: store_id
    start: "2026-01-01"
    end: "2026-01-07"
    control_group: control
    allocation: {control: 0.5, treatment: 0.5}
    plan: {primary: [orders, revenue, converted, orders_per_session, {metric: adjusted_orders, decision_method: {name: cuped, variance_reduction: cuped, covariates: [{name: forecast, kind: continuous}]}}]}
    design:
      mechanism: switchback
      assignment:
        sequence: {scheme: independent_bernoulli_order}
        window: {washout_steps: 1, observation_steps: 1}
      cycles: 2
      roster: main.sb_roster
      schedule: main.sb_assignments
      observations: main.sb_observations
      forecasts: main.sb_forecasts
      columns: {unit: store_id, cycle: cycle, period: period, step: step, group: arm}
"""

_SWITCHBACK_CALENDAR_DEFINITIONS = """
dialect: duckdb
fact_sources:
  - name: events
    sql: SELECT * FROM main.sb_events
    timestamp_column: event_at
    entities: [store_id]
    facts:
      - {name: exposure, column: null}
      - {name: purchase, column: purchase}
      - {name: converted, column: converted}
exposures: [{name: assignment, fact: exposure}]
metrics:
  - {type: mean, name: orders, entity: store_id, fact: purchase, aggregation: sum}
  - {type: mean, name: visits, entity: store_id, fact: exposure, aggregation: count}
  - {type: conversion, name: converted, entity: store_id, fact: converted}
experiments:
  - name: switchback_calendar
    exposure: assignment
    unit: store_id
    start: "2026-01-01"
    end: "2026-01-07"
    control_group: control
    allocation: {control: 0.5, treatment: 0.5}
    plan: {primary: [orders, visits, converted]}
    design:
      mechanism: switchback
      assignment:
        sequence: {scheme: independent_bernoulli_order}
        window: {washout_steps: 0, observation_steps: 1}
        calendar: {start: "2026-01-01T00:00:00Z", step: PT1H}
      cycles: 2
      roster: main.sb_roster
      schedule: main.sb_assignments
      observations: main.sb_events
      columns: {unit: store_id, cycle: cycle, period: period, group: arm, timestamp: event_at}
"""


def _create_calendar_events(con) -> None:
    """Create ``sb_events``: hourly UTC events per store, two extra in store b's hour two."""
    con.raw_sql(
        "CREATE TABLE sb_events (store_id VARCHAR, event_at TIMESTAMP, "
        "purchase BIGINT, converted BIGINT)"
    )
    events = []
    for unit_index, unit in enumerate(("a", "b", "c")):
        for hour in range(4):
            value = 1 + unit_index + hour
            stamp = f"TIMESTAMP '2026-01-01 {hour:02d}:30:00'"
            events.append(f"('{unit}', {stamp}, {value}, {value % 2})")
            if (unit, hour) == ("b", 2):
                events.append("('b', TIMESTAMP '2026-01-01 02:10:00', 2, 0)")
                events.append("('b', TIMESTAMP '2026-01-01 02:50:00', 3, 1)")
    con.raw_sql("INSERT INTO sb_events VALUES " + ", ".join(events))


@cache
def _capture_switchback_expressions():
    """Capture the DuckDB expressions a warehouse switchback run transfers to the client.

    One retained response is absent, so the first-missing-step query is captured too.
    """
    import tempfile
    import warnings
    from datetime import date, timedelta
    from pathlib import Path

    import ibis.expr.types as ir

    from increment import from_definitions, run
    from increment.errors import IncrementWarning

    con = ibis.duckdb.connect()
    con.raw_sql("CREATE TABLE sb_roster (store_id VARCHAR)")
    con.raw_sql("INSERT INTO sb_roster VALUES ('a'), ('b'), ('c')")
    con.raw_sql(
        "CREATE TABLE sb_assignments (store_id VARCHAR, cycle INTEGER, period INTEGER, arm VARCHAR)"
    )
    con.raw_sql(
        "CREATE TABLE sb_observations (store_id VARCHAR, cycle INTEGER, period INTEGER, "
        "step INTEGER, purchase BIGINT, revenue DECIMAL(12, 2), session BIGINT, converted BIGINT)"
    )
    con.raw_sql(
        "CREATE TABLE sb_forecasts (store_id VARCHAR, cycle INTEGER, period INTEGER, "
        "forecast_at DATE, assigned_at DATE, forecast DECIMAL(12, 2))"
    )
    assignments, observations = [], []
    for unit_index, unit in enumerate(("a", "b", "c")):
        for cycle in range(2):
            for period in range(2):
                arm = "treatment" if (unit_index + cycle) % 2 == period else "control"
                assignments.append(f"('{unit}', {cycle}, {period}, '{arm}')")
                for step in range(2):
                    if (unit, cycle, period, step) == ("b", 1, 0, 1):
                        continue
                    value = 1 + unit_index + cycle + period + step
                    observations.append(
                        f"('{unit}', {cycle}, {period}, {step}, {value}, {value}.25, "
                        f"{value + 2}, {value % 2})"
                    )
    con.raw_sql("INSERT INTO sb_assignments VALUES " + ", ".join(assignments))
    con.raw_sql("INSERT INTO sb_observations VALUES " + ", ".join(observations))
    forecasts = []
    for unit_index, unit in enumerate(("a", "b", "c")):
        for cycle in range(2):
            for period in range(2):
                assigned_at = date(2026, 1, 1) + timedelta(days=2 * cycle + period)
                forecasts.append(
                    f"('{unit}', {cycle}, {period}, DATE '2025-12-31', DATE '{assigned_at}', "
                    f"{1.0 + unit_index + 0.5 * cycle + 0.25 * period})"
                )
    con.raw_sql("INSERT INTO sb_forecasts VALUES " + ", ".join(forecasts))
    _create_calendar_events(con)
    expressions = []
    backend_type = type(con)
    originals = {name: getattr(backend_type, name) for name in ("execute", "to_pyarrow")}

    def capturing(original):
        def capture(backend, expression, *args, **kwargs):
            if backend is con and isinstance(expression, ir.Expr):
                expressions.append(expression)
            return original(backend, expression, *args, **kwargs)

        return capture

    for name, original in originals.items():
        setattr(backend_type, name, capturing(original))
    try:
        with tempfile.TemporaryDirectory() as directory:
            for name, text in (
                ("switchback", _SWITCHBACK_DEFINITIONS),
                ("switchback_calendar", _SWITCHBACK_CALENDAR_DEFINITIONS),
            ):
                path = Path(directory) / f"{name}.yaml"
                path.write_text(text)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", IncrementWarning)
                    experiment, reader = from_definitions(path, con, experiment_name=name)
                try:
                    run(experiment, reader)
                finally:
                    reader.close()
    finally:
        for name, original in originals.items():
            setattr(backend_type, name, original)
        con.disconnect()
    unique = {
        str(ibis.to_sql(expression, dialect="duckdb")): expression for expression in expressions
    }
    return tuple(unique.values())


def _switchback_statement_cases(dialect: str) -> list[CompileCase]:
    return [
        _captured_statement_case(
            expression, dialect, index, schema_snapshot={}, family="switchback"
        )
        for index, expression in enumerate(_capture_switchback_expressions())
    ]


def _serialize_compile_schema(schema):
    return tuple((name, str(dtype), dtype.nullable) for name, dtype in schema.items())


def _restore_compile_schema(fields):
    return ibis.schema(
        {name: dt.dtype(type_name).copy(nullable=nullable) for name, type_name, nullable in fields}
    )


def _build_cached_captured_compile_data(dialect):
    import sys
    from time import perf_counter

    started = perf_counter()
    expressions = _capture_public_cuped_expressions()
    captured = [
        (expression, index, None, "readout") for index, expression in enumerate(expressions)
    ]
    captured.extend(
        (expression, index, schema_snapshot, "materialize")
        for index, (expression, schema_snapshot) in enumerate(_CAPTURED_CUPED_MATERIALIZATIONS)
    )
    cases = []
    for expression, index, schema_snapshot, kind in captured:
        template, schemas, table_roles = _captured_statement_template(
            expression, dialect, index, schema_snapshot
        )
        cases.append(
            (
                f"cuped.{kind}.{index:04d}",
                tuple(
                    (name, _serialize_compile_schema(schema)) for name, schema in schemas.items()
                ),
                template,
                table_roles,
            )
        )
    print(
        f"warehouse compile registry dialect={dialect} cases={len(cases)} "
        f"build_seconds={perf_counter() - started:.3f}",
        file=sys.stderr,
        flush=True,
    )
    return tuple(cases)


@cache
def _captured_compile_cache_key(dialect, root=None):
    from pathlib import Path

    from tests._shared_cache import fixture_cache_key

    root = Path(root or Path(__file__).resolve().parents[2]).resolve()
    dependencies = root / "integration" / "warehouse_execution" / "_compile_dependencies.txt"
    # The recorded list and its checker are inputs too: CI skips the dependency
    # trace on an exact cache hit, so any change to either must miss the cache.
    source_paths = (
        root / "integration" / "warehouse_execution" / "_compile.py",
        root / "tests" / "warehouse_cuped_cases.py",
        dependencies,
        root / "scripts" / "trace_compile_dependencies.py",
    )
    package_modules = None
    if dependencies.is_file():
        package_modules = {
            line
            for line in dependencies.read_text().splitlines()
            if line and not line.startswith("#")
        }
    return f"{dialect}-{fixture_cache_key(root, *source_paths, package_modules=package_modules)}"


@cache
def _captured_compile_data(dialect):
    from pathlib import Path

    from scripts.trace_compile_dependencies import (
        _build_and_record,
        _write_dependency_record,
    )
    from tests._shared_cache import get_or_build

    root = Path(__file__).resolve().parents[2]
    cache_root = root / ".pytest_cache" / "warehouse_compile_registry"
    cache_key = _captured_compile_cache_key(dialect)

    def build():
        records, modules = _build_and_record(root, dialect)
        _write_dependency_record(root, cache_key, modules)
        return records

    return get_or_build(cache_root, cache_key, build)


def _restore_cached_captured_case(record, dialect):
    name, schema_data, template, table_roles = record
    schemas = {relation: _restore_compile_schema(fields) for relation, fields in schema_data}
    table_names = {
        relation: _shared_compile_table_name(dialect, _schema_key(schema))
        for relation, schema in schemas.items()
    }

    def build(requested_table_names, _dialect):
        statement = template
        for placeholder, relation in table_roles:
            statement = statement.replace(
                placeholder, requested_table_names.get(relation, table_names[relation])
            )
        return statement

    return CompileCase(name, schemas, build, table_names, dialect)


@cache
def _captured_cuped_statement_cases(dialect, shard=None):
    """Load cached rendered cases and optionally select a disjoint shard."""
    records = _captured_compile_data(dialect)
    if shard is not None:
        offset, count = shard
        records = records[offset::count]
    return [_restore_cached_captured_case(record, dialect) for record in records]


def _captured_cuped_case_names(dialect):
    return [record[0] for record in _captured_compile_data(dialect)]


def _register(cases, dialect, name, schemas, builder):
    names = {
        key: _shared_compile_table_name(dialect, _schema_key(schema))
        for key, schema in schemas.items()
    }
    cases.append(CompileCase(name, schemas, builder, names, dialect))


def compile_negative_control(dialect: str) -> CompileCase:
    if dialect not in {"snowflake", "bigquery"}:
        raise ValueError(f"unsupported compile dialect {dialect!r}")
    if dialect == "bigquery":

        def builder(_tables, _dialect):
            return "SELECT CAST(1 AS VARCHAR)"

        schemas = {}
        name = "negative_control.bigquery_unsupported_type"
    else:
        schemas = {"negative": ibis.schema({"present": "int64"})}

        def builder(table_names, _dialect):
            table_name = _identifier("snowflake", table_names["negative"])
            return f'SELECT "definitely_missing_column" FROM {table_name}'

        name = "negative_control.snowflake_missing_column"
    cases = []
    _register(cases, dialect, name, schemas, builder)
    return cases[0]


def _adoption_validation_builder(kind):
    def build(table_names, dialect):
        import datetime as dt
        from types import SimpleNamespace

        if kind == "publication_stats":
            import pyarrow as pa

            from increment.query.artifact_publish import ArtifactPublisher

            stats = ibis.table(_schema(_STATS_SCHEMA), name=table_names["measure_stats"])
            captured = []
            publisher = SimpleNamespace(
                _con=SimpleNamespace(
                    to_pyarrow=lambda expression: (
                        captured.append(expression),
                        pa.table({"last_ds": [None], "invalid_count": [0]}),
                    )[1]
                )
            )
            ArtifactPublisher._validate_stats_relation(publisher, stats)
            return captured[0]

        import increment.query.artifact_reader as reader

        exposures = ibis.table(_schema(_EXPOSURES_SCHEMA), name=table_names["exposures"])
        manifest = SimpleNamespace(
            experiment_id="compile-check",
            day_boundary="UTC",
            first_ds=dt.date(2024, 1, 1),
            last_ds=dt.date(2024, 1, 3),
            measures=(SimpleNamespace(measure_key="outcome"),),
        )
        captured = []
        saved_rows = reader._rows
        reader._rows = lambda _value: [_VALIDATION_RESULT]
        try:
            if kind == "exposures":
                reader._validate_exposures_sql(
                    exposures, manifest, lambda expr: captured.append(expr) or expr
                )
            else:
                stats = ibis.table(_schema(_STATS_SCHEMA), name=table_names["measure_stats"])
                reader._validate_stats_sql(
                    stats, exposures, manifest, lambda expr: captured.append(expr) or expr
                )
        finally:
            reader._rows = saved_rows
        return captured[0]

    return build


_EXPOSURES_SCHEMA = (
    ("experiment_id", "STRING", False),
    ("unit_id", "STRING", False),
    ("group_id", "STRING", False),
    ("first_exposure_ts", "TIMESTAMP_UTC_US", False),
    ("first_exposure_date", "DATE", False),
)
_STATS_SCHEMA = (
    ("experiment_id", "STRING", False),
    ("unit_id", "STRING", False),
    ("ds", "DATE", False),
    ("measure_key", "STRING", False),
    ("n_events", "INT64", False),
    ("sum_value", "FLOAT64", False),
    ("min_value", "FLOAT64", False),
    ("max_value", "FLOAT64", False),
)
_VALIDATION_RESULT = {
    "n_rows": 0,
    "n_distinct": 0,
    **dict.fromkeys(
        (
            "bad_experiment_id",
            "bad_identity",
            "bad_timestamp",
            "bad_day_boundary",
            "bad_exposure_match",
            "bad_measure_key_type",
            "bad_unit_id_type",
            "bad_undeclared_measure",
            "bad_ds_type",
            "bad_ds_domain",
            "bad_n_events_range",
            "bad_sum_value",
            "bad_min_value",
            "bad_max_value",
            "bad_min_max_order",
            "bad_sum_extrema",
            "bad_single_event_identity",
        ),
        False,
    ),
}


def _uptake_validation_builder(table_names, dialect):
    from types import SimpleNamespace

    import increment.query.artifact_contract as contract
    import increment.query.artifact_reader as reader

    relation = ibis.table(
        {
            "experiment_id": "string",
            "unit_id": "string",
            "uptake": "boolean",
            "first_uptake_ts": dt.Timestamp("UTC"),
        },
        name=table_names["encouragement_uptake"],
    )
    exposures = ibis.table(_schema(_EXPOSURES_SCHEMA), name=table_names["exposures"])
    request = SimpleNamespace(kind="encouragement_uptake")
    entry = SimpleNamespace(
        request=request,
        definition_sha256="definition",
        source_provenance_sha256="source",
    )
    extension = SimpleNamespace(
        kind="encouragement_uptake",
        extension_version=2,
        definition_sha256="definition",
        source_provenance_sha256="source",
        uptake_name="uptake",
        window_days=7,
        one_sided=False,
        relation=SimpleNamespace(row_count=0),
    )
    context = SimpleNamespace(cluster=None, design=None)
    manifest = SimpleNamespace(
        experiment_id="compile-check", extensions=(extension,), context=context
    )
    design = SimpleNamespace(control_group="control", uptake=SimpleNamespace(window_days=7))
    captured = []
    snapshot = SimpleNamespace(
        verify_relation=lambda *_args, **_kwargs: relation,
        execute=lambda expression: captured.append(expression) or expression,
    )
    fake_reader = SimpleNamespace(
        _manifest=manifest,
        context=context,
        _snapshot=snapshot,
        _verified_tables={},
        _ensure=lambda _role: exposures,
    )
    saved = (
        contract.unit_day_artifact_extension_catalog,
        reader.ComplianceSummary,
        reader.validate_compliance_design_match,
        reader._rows,
    )
    contract.unit_day_artifact_extension_catalog = lambda _context: (entry,)
    reader.ComplianceSummary = lambda **kwargs: kwargs
    reader.validate_compliance_design_match = lambda *_args: None
    reader._rows = lambda _value: [{"n": 0, "invalid": False, "unique": 0, "enrolled": 0}]
    try:
        reader.ArtifactMomentSource._uptake_relation(fake_reader, design)
    finally:
        (
            contract.unit_day_artifact_extension_catalog,
            reader.ComplianceSummary,
            reader.validate_compliance_design_match,
            reader._rows,
        ) = saved
    return captured[0]


_UPTAKE_SCHEMA = (
    ("experiment_id", "STRING", False),
    ("unit_id", "STRING", False),
    ("uptake", "BOOLEAN", False),
    ("first_uptake_ts", "TIMESTAMP_UTC_US", True),
)

_CALENDAR_EVENTS_SCHEMA = (
    ("ts", "TIMESTAMP_UTC_US", False),
    ("value", "FLOAT64", False),
)


def _calendar_builder(week_start):
    def build(table_names, dialect):
        import datetime as dt

        from increment.query.calendar import calendar_periods, total_period_values

        events = ibis.table(_schema(_CALENDAR_EVENTS_SCHEMA), name=table_names["events"])
        start = dt.date(2025, 1, 6)
        end_edge = dt.date(2025, 1, 12)
        periods = calendar_periods(
            start,
            end_edge=end_edge,
            data_horizon=ibis.literal(end_edge),
            grain="week",
            week_start=week_start,
        )
        return total_period_values(
            events,
            periods,
            aggregation="avg_calendar_day",
            grain="week",
            week_start=week_start,
            start=start,
            end_edge=end_edge,
        )

    return build


def compile_statement_cases(
    dialect: str, shard: tuple[int, int] | None = None
) -> list[CompileCase]:
    """Return named production-generated SQL expressions for one SQL dialect.

    ``shard=(k, n)`` renders only the k-th of n disjoint slices; the fixed cases
    belong to slice 0. The union over k equals the unsharded registry.
    """
    if shard is None:
        return [*fixed_compile_cases(dialect), *_captured_cuped_statement_cases(dialect)]
    fixed = fixed_compile_cases(dialect) if shard[0] == 0 else []
    return [*fixed, *_captured_cuped_statement_cases(dialect, shard)]


def compile_case_names(dialect: str) -> list[str]:
    """Return registered case names."""
    return [case.name for case in fixed_compile_cases(dialect)] + _captured_cuped_case_names(
        dialect
    )


@cache
def fixed_compile_cases(dialect: str) -> tuple[CompileCase, ...]:
    """Return the hand-registered digest, adoption and publication cases.

    Also returns the switchback readout cases captured from a DuckDB warehouse run.
    """
    if dialect not in {"snowflake", "bigquery"}:
        raise ValueError(f"unsupported compile dialect {dialect!r}")
    from increment.query.schemas import UNIT_DAY_ARTIFACT_RELATION_SCHEMAS

    cases = []
    for role, fields in UNIT_DAY_ARTIFACT_RELATION_SCHEMAS.items():
        source = {role: _schema(fields)}
        for stage in ("row_token", "row_hash", "bucket", "bucket_digest", "count", "validation"):
            _register(
                cases, dialect, f"digest.{role}.{stage}", source, _digest_builder(role, stage)
            )
    from tests.test_unit_day_artifact_digest_v2 import _PORTABLE_SCHEMA

    portable = tuple(
        (name, str(type_tag).upper(), nullable) for name, type_tag, nullable in _PORTABLE_SCHEMA
    )
    for stage in ("row_token", "row_hash", "bucket", "bucket_digest", "count", "validation"):
        _register(
            cases,
            dialect,
            f"digest.portable.{stage}",
            {"portable": _schema(portable)},
            _digest_builder("portable", stage, portable),
        )
    validation_schemas = {
        "exposures": _schema(_EXPOSURES_SCHEMA),
        "measure_stats": _schema(_STATS_SCHEMA),
    }
    for kind, source_keys in (
        ("exposures", ("exposures",)),
        ("stats", ("exposures", "measure_stats")),
    ):
        _register(
            cases,
            dialect,
            f"adoption.{kind}_validation",
            {key: validation_schemas[key] for key in source_keys},
            _adoption_validation_builder(kind),
        )
    _register(
        cases,
        dialect,
        "publication.stats_validation",
        {"measure_stats": validation_schemas["measure_stats"]},
        _adoption_validation_builder("publication_stats"),
    )
    _register(
        cases,
        dialect,
        "adoption.encouragement_uptake_validation",
        {
            "exposures": validation_schemas["exposures"],
            "encouragement_uptake": _schema(_UPTAKE_SCHEMA),
        },
        _uptake_validation_builder,
    )
    for week_start in ("monday", "sunday"):
        _register(
            cases,
            dialect,
            f"calendar.{week_start}",
            {"events": _schema(_CALENDAR_EVENTS_SCHEMA)},
            _calendar_builder(week_start),
        )
    cases.extend(_switchback_statement_cases(dialect))
    return tuple(cases)


def _ddl_type(dialect: str, data_type: dt.DataType) -> str:
    if data_type.is_string():
        return "STRING" if dialect == "bigquery" else "VARCHAR"
    if data_type.is_integer():
        return "INT64" if dialect == "bigquery" else "NUMBER(38, 0)"
    if data_type.is_floating() or data_type.is_decimal():
        return "FLOAT64" if dialect == "bigquery" else "FLOAT"
    if data_type.is_date():
        return "DATE"
    if data_type.is_timestamp():
        return "TIMESTAMP" if dialect == "bigquery" else "TIMESTAMP_NTZ"
    if data_type.is_boolean():
        return "BOOL" if dialect == "bigquery" else "BOOLEAN"
    raise TypeError(f"unsupported compile schema type: {data_type}")


def _identifier(dialect: str, identifier: str) -> str:
    if dialect == "bigquery":
        return f"`{identifier}`"
    return f'"{identifier}"'


def _schema_only_ddl(case: CompileCase, key: str, table_name: str) -> str:
    columns = ", ".join(
        f"{_identifier(case.dialect, column)} {_ddl_type(case.dialect, case.schemas[key][column])}"
        for column in case.schemas[key].names
    )
    return f"CREATE TABLE {_identifier(case.dialect, table_name)} ({columns})"


def _inline_empty_ctes(statement: str, case: CompileCase) -> str:
    import sqlglot
    from sqlglot import exp

    query = sqlglot.parse_one(statement, read=case.dialect)
    ctes = []
    for key, table_name in case.table_names.items():
        projections = [
            exp.alias_(
                exp.Cast(
                    this=exp.Null(),
                    to=exp.DataType.build(
                        _ddl_type(case.dialect, case.schemas[key][column]), dialect=case.dialect
                    ),
                ),
                column,
                quoted=True,
            )
            for column in case.schemas[key].names
        ]
        source = exp.select(*projections).where(exp.false())
        ctes.append(
            exp.CTE(
                this=source,
                alias=exp.TableAlias(this=exp.to_identifier(table_name, quoted=True)),
            )
        )
    with_clause = query.args.get("with_")
    if with_clause is None:
        query.set("with_", exp.With(expressions=ctes))
    else:
        with_clause.set("expressions", [*ctes, *with_clause.expressions])
    return query.sql(dialect=case.dialect)


def _execute_sql(connection, dialect: str, statement: str, *, dry_run: bool = False):
    if dialect == "snowflake":
        cursor = connection.cursor()
        try:
            return cursor.execute(statement)
        finally:
            cursor.close()
    session = connection
    config = session.query_config_factory(
        default_dataset=session.default_dataset,
        dry_run=dry_run,
        use_query_cache=False,
    )
    job = session.client.query(statement, job_config=config)
    if not dry_run:
        job.result()
    return job


@dataclass(slots=True)
class CompileSourceTables:
    created: list[str]
    unavailable: set[str]


def _create_shared_source_tables(
    connection, case: CompileCase, source_tables: CompileSourceTables
) -> None:
    known = set(source_tables.created) | source_tables.unavailable
    for key, table_name in case.table_names.items():
        if table_name in known:
            continue
        try:
            _execute_sql(
                connection,
                case.dialect,
                _schema_only_ddl(case, key, table_name),
            )
        except Exception:
            source_tables.unavailable.add(table_name)
        else:
            source_tables.created.append(table_name)
            known.add(table_name)


def drop_compile_source_tables(
    connection, dialect: str, source_tables: CompileSourceTables
) -> None:
    for table_name in reversed(source_tables.created):
        try:
            _execute_sql(
                connection,
                dialect,
                f"DROP TABLE IF EXISTS {_identifier(dialect, table_name)}",
            )
        except Exception:
            pass


def _create_schema_only(connection, case: CompileCase, created: list[str]) -> None:
    for key, table_name in case.table_names.items():
        _execute_sql(connection, case.dialect, _schema_only_ddl(case, key, table_name))
        created.append(table_name)


def _drop_schema_only(connection, case: CompileCase, table_names) -> None:
    for table_name in reversed(table_names):
        try:
            _execute_sql(
                connection,
                case.dialect,
                f"DROP TABLE IF EXISTS {_identifier(case.dialect, table_name)}",
            )
        except Exception:
            pass


def _submit_compile(connection, dialect: str, statement: str) -> None:
    if dialect == "snowflake":
        _execute_sql(connection, dialect, f"EXPLAIN USING TEXT {statement}")
    else:
        _execute_sql(connection, dialect, statement, dry_run=True)


def run_compile_case(
    connection, case: CompileCase, *, shared_tables: CompileSourceTables | None = None
) -> str:
    """Compile one expression against empty typed relations; never execute a query."""
    created = []
    try:
        expression = case.build(case.table_names)
        statement = case.compile(expression)
    except Exception as exc:
        raise WarehouseCompileError(case.dialect, case.name, str(exc)) from exc

    try:
        if case.schemas:
            if shared_tables is not None:
                _create_shared_source_tables(connection, case, shared_tables)
                if set(case.table_names.values()) & shared_tables.unavailable:
                    statement = _inline_empty_ctes(statement, case)
                    route = "inline empty typed CTEs"
                else:
                    route = "shared schema-only tables"
            else:
                try:
                    _create_schema_only(connection, case, created)
                    route = "empty schema-only tables"
                except Exception:
                    _drop_schema_only(connection, case, created)
                    created.clear()
                    statement = _inline_empty_ctes(statement, case)
                    route = "inline empty typed CTEs"
        else:
            route = "inline statement without source tables"
        print(f"{case.dialect} {case.name}: {route}")
        _submit_compile(connection, case.dialect, statement)
        return route
    except Exception as exc:
        raise WarehouseCompileError(case.dialect, case.name, str(exc)) from exc
    finally:
        if shared_tables is None:
            _drop_schema_only(connection, case, created)
