"""Snapshot of the public behaviour of warehouse definitions in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as
``pilot/cases/warehouse_defs_old.json.xz``; a path ending in ``.xz`` is written and read
compressed. Recording, comparing and the command line are shared with the other reference
scripts: ``_record.py`` beside this file.

    python warehouse_defs_old.py write <path.json>   record every call's public output
    python warehouse_defs_old.py compare <path>      recompute and print every difference; exit 1 if any
    python warehouse_defs_old.py list                print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

Scope: definitions in YAML (loading, binding, fact and dimension resolution) and the panel
built in SQL, on an in-memory DuckDB database. Only public entry points are imported:
``increment``, ``increment.query``, ``increment.workflows`` and ``increment.artifacts`` (for
``SourceSnapshotEvidence``). Inputs are literal or built by fixed arithmetic; the reference
page's complete example draws its rows with ``random.seed(11)`` as written there. Every
definitions directory and catalog lives in a temporary directory whose path is replaced by
``<tmp>`` in what is recorded. Nothing touches the network or a warehouse outside the process.
DuckDB runs on one thread: with more, today's float sums change in their last digits from run
to run.

Four things are reshaped before recording, because the shared recorder would pin text that is
free to change: SQL text returned by ``panel_sql`` and ``summary_sql`` is executed and its
rows recorded in a canonical order; relations returned by ``build_panel_for_metric`` are
executed the same way; free text inside a refusal's context (``error``, ``detail``,
``reason``, ``parse_exc``, ``route``, ``finding`` and the text half of ``errors`` pairs) is
recorded as present; and names of TEMP tables are reduced to their role.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import warnings
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import ibis
import polars as pl
import pyarrow as pa
import yaml

import increment
from increment import (
    Definitions,
    ExperimentDefinition,
    MetricSpec,
    View,
    from_definitions,
    from_frame,
    load_definitions,
    query,
    run,
    workflows,
)
from increment.artifacts import SourceSnapshotEvidence

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()


# --------------------------------------------------------------------------------------
# Shared helpers: temporary definitions, an in-memory warehouse, and what a user reads.
# --------------------------------------------------------------------------------------

TMP = "<tmp>"
# Third-party or free-form text carried inside a refusal's context.
_CONTEXT_PROSE = frozenset({"error", "detail", "reason", "parse_exc", "route", "finding"})
_TEMP_SUFFIX = re.compile(r"_[0-9a-f]{12}$")
_HASHED_NAME = re.compile(r"^cr_[0-9a-f]{24}$")


def _clean(value: Any, needles: Sequence[str], *, in_context: bool = False) -> Any:
    if isinstance(value, str):
        for needle in needles:
            value = value.replace(needle, TMP)
        return value
    if isinstance(value, list):
        return [_clean(item, needles, in_context=in_context) for item in value]
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            inside = in_context or key == "context"
            if inside and key in _CONTEXT_PROSE:
                out[key] = None if item is None else "<prose present>"
            elif inside and key == "errors" and _code_text_pairs(item):
                # (code, text) pairs of a consistency refusal: the code is kept, the text is prose.
                out[key] = [[pair[0], "<prose present>"] for pair in item]
            else:
                out[_clean(key, needles)] = _clean(item, needles, in_context=inside)
        return out
    return value


def _code_text_pairs(value: Any) -> bool:
    return isinstance(value, list) and all(
        isinstance(pair, list) and len(pair) == 2 and all(isinstance(part, str) for part in pair)
        for pair in value
    )


def in_tmp(body: Callable[[Path], Any]) -> Any:
    """Record ``body(root)`` on a fresh temporary directory, with its path replaced by ``<tmp>``."""
    with TemporaryDirectory() as name:
        root = Path(name).resolve()
        needles = sorted({str(root), name, os.path.realpath(name)}, key=len, reverse=True)
        return _clean(attempt(lambda: body(root)), needles)


def write_definitions(directory: Path, files: Mapping[str, Any]) -> Path:
    """Write ``{relative name: YAML text, or a mapping dumped as YAML}`` and return the directory."""
    for name, content in files.items():
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        text = content if isinstance(content, str) else yaml.safe_dump(content, sort_keys=False)
        target.write_text(text, encoding="utf-8")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def duckdb() -> Any:
    """An in-memory DuckDB connection limited to one thread.

    Today's package sums in whatever order DuckDB's threads deliver rows, so with the default
    thread count one call differs between two runs in the last digits of its floats. One thread
    makes every call repeat exactly.
    """
    con = ibis.duckdb.connect()
    con.raw_sql("SET threads = 1")
    return con


def warehouse(tables: Mapping[str, Any]) -> Any:
    """An in-memory DuckDB connection holding ``{name: rows or Arrow table}``.

    A dotted name places the table in that database, created on first use.
    """
    con = duckdb()
    made: set[str] = set()
    for name, rows in tables.items():
        data = rows if isinstance(rows, pa.Table) else pa.Table.from_pylist(rows)
        database, _, table = name.rpartition(".")
        if database and database not in made:
            con.create_database(database)
            made.add(database)
        con.create_table(table, data, database=database or None)
    return con


def rows_of(relation: Any, con: Any = None) -> dict[str, Any]:
    """The rows of an Ibis relation, or of SQL text run on ``con``, in a canonical order."""
    if hasattr(relation, "to_pyarrow"):
        table = relation.to_pyarrow()
    else:
        table = con.sql(str(relation)).to_pyarrow()
    rows = [norm(row) for row in table.to_pylist()]
    rows.sort(key=lambda row: json.dumps(row, sort_keys=True))
    return {"$columns": list(table.column_names), "$rows": rows}


def executed(statements: Mapping[str, Any], con: Any) -> dict[str, Any]:
    """Every SQL preview of a mapping, run on the connection it was written for."""
    return {key: attempt(lambda s=sql: rows_of(s, con)) for key, sql in statements.items()}


PANEL_PARTS = ("panel", "spine", "stats", "events", "den_events", "fact", "value_column", "as_of")


def metric_named(experiment: Any, reader: Any, name: str) -> Any:
    return next(m for m in workflows.metrics(experiment, reader) if m.name == name)


def panel_of(
    experiment: Any,
    reader: Any,
    metric: str,
    *,
    parts: Sequence[str] = ("panel", "value_column", "as_of"),
    **options: Any,
) -> dict[str, Any]:
    """The named parts of ``build_panel_for_metric``'s tuple for one declared metric."""
    built = query.build_panel_for_metric(
        experiment, reader, metric_named(experiment, reader, metric), **options
    )
    out: dict[str, Any] = {}
    for part, value in zip(PANEL_PARTS, built, strict=True):
        if part not in parts:
            continue
        if part == "as_of":
            out[part] = attempt(lambda v=value: v.to_pyarrow().as_py())
        elif value is None or isinstance(value, str):
            out[part] = value
        else:
            out[part] = attempt(lambda v=value: rows_of(v))
    return out


def read(
    experiment: Any,
    reader: Any,
    con: Any,
    *,
    run_options: Mapping[str, Any] | None = None,
    backend: str = "polars",
    views: Sequence[Any] = (),
    metadata: bool = False,
    sql: Sequence[str] = ("summary",),
    breakouts: list[Any] | None = None,
    panels: Sequence[str] = (),
    parts: Sequence[str] = ("panel", "value_column", "as_of"),
    then: Callable[[Any, Any, Any], Any] | None = None,
) -> dict[str, Any]:
    """Run the experiment and record the readout, effects, decisions and the SQL previews.

    ``then(experiment, reader, con)`` adds whatever else the call reads while the reader is open.
    """
    out: dict[str, Any] = {}
    try:
        result = run(experiment, reader, **dict(run_options or {}))
    except Exception as error:
        out["run"] = {"$raised": raised(error)}
    else:
        out["readout"] = attempt(lambda: result.readout().to_frame(backend=backend))
        for index, view in enumerate(views):
            out[f"readout:{index}"] = attempt(
                lambda v=view: result.readout(v).to_frame(backend=backend)
            )
        out["effects"] = attempt(lambda: result.effects)
        out["decisions"] = attempt(lambda: result.decisions)
        if metadata:
            out["metadata"] = attempt(lambda: result.metadata)
    if "summary" in sql:
        out["summary_sql"] = attempt(
            lambda: executed(query.summary_sql(experiment, reader, breakouts), con)
        )
    if "panel" in sql:
        out["panel_sql"] = attempt(
            lambda: executed(query.panel_sql(experiment, reader, breakouts), con)
        )
    for name in panels:
        out[f"panel:{name}"] = attempt(lambda n=name: panel_of(experiment, reader, n, parts=parts))
    if then is not None:
        out["then"] = attempt(lambda: then(experiment, reader, con))
    return out


def bound(
    files: Mapping[str, Any],
    tables: Mapping[str, Any],
    body: Callable[[Any, Any, Any, Path], Any],
    **binding: Any,
) -> Any:
    """Bind definitions to a fresh warehouse and record ``body(experiment, reader, con, path)``."""

    def inside(root: Path) -> Any:
        path = write_definitions(root / "definitions", files)
        con = warehouse(tables)
        try:
            experiment, reader = from_definitions(path, con, **binding)
            with reader:
                return body(experiment, reader, con, path)
        finally:
            con.disconnect()

    return in_tmp(inside)


def study(
    files: Mapping[str, Any],
    tables: Mapping[str, Any],
    *,
    binding: Mapping[str, Any] | None = None,
    **reading: Any,
) -> Any:
    """Bind, run and read: the readout and SQL previews of one experiment on one warehouse."""
    return bound(
        files,
        tables,
        lambda experiment, reader, con, _path: read(experiment, reader, con, **reading),
        **dict(binding or {}),
    )


def loaded(files: Mapping[str, Any], *, target: str | None = None) -> Any:
    """``load_definitions`` on a temporary directory, or on one file of it when ``target`` names it."""

    def inside(root: Path) -> Any:
        directory = write_definitions(root / "definitions", files)
        return load_definitions(directory if target is None else directory / target)

    return in_tmp(inside)


def temp_roles(names: Sequence[str]) -> list[str]:
    """TEMP table names with their generated suffix removed; a hashed name keeps only its form."""
    return sorted(
        "cr_<hash>" if _HASHED_NAME.match(name) else _TEMP_SUFFIX.sub("", name) for name in names
    )


def advised(thunk: Callable[[], Any]) -> dict[str, Any]:
    """A sub-result together with the coded warnings it alone raised."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        outcome = attempt(thunk)
    coded = sorted(
        {
            (type(item.message).__name__, str(getattr(item.message, "code", "")))
            for item in caught
            if type(item.message).__module__.startswith("increment")
        }
    )
    return {"outcome": outcome, "warned": [list(item) for item in coded]}


def check(definition: Any, *, name: str = "shop.yaml") -> Any:
    """``accepted`` when one definitions file loads, else the refusal it raised."""

    def inside(root: Path) -> Any:
        load_definitions(write_definitions(root / "definitions", {name: definition}))
        return "accepted"

    return in_tmp(inside)


def check_files(files: Mapping[str, Any], *, target: str | None = None) -> Any:
    """``accepted`` when a definitions directory (or one file of it) loads, else the refusal."""

    def inside(root: Path) -> Any:
        directory = write_definitions(root / "definitions", files)
        load_definitions(directory if target is None else directory / target)
        return "accepted"

    return in_tmp(inside)


def each(cases: Mapping[str, Callable[[], Any]]) -> dict[str, Any]:
    """Every named sub-result of a call, each recorded on its own."""
    return {name: attempt(thunk) for name, thunk in cases.items()}


def agreement(first: Any, second: Any) -> dict[str, bool]:
    """Whether two recorded results agree: exactly, and to 1e-9 on every number.

    Numbers are compared relative to the larger of 1 and their magnitudes, so a centred sum
    that is rounding noise around zero does not count as a disagreement.
    """
    left, right = flatten(norm(first)), flatten(norm(second))
    close = left.keys() == right.keys()
    for key in left.keys() & right.keys():
        a, b = left[key], right[key]
        if a == b:
            continue
        if not (isinstance(a, str) and isinstance(b, str) and a[:6] == b[:6] == "float:"):
            close = False
        else:
            x, y = float(a[6:]), float(b[6:])
            close = close and abs(x - y) <= 1e-9 * max(1.0, abs(x), abs(y))
    return {"identical": left == right, "within_1e-9": close}


# --------------------------------------------------------------------------------------
# The shop fixture: one event table, built by fixed arithmetic, and its definitions.
# --------------------------------------------------------------------------------------

DAY0 = datetime(2025, 1, 6, 9, 0)
COUNTRIES = ("US", "GB", "DE")
EVENT_SCHEMA = pa.schema(
    [
        ("user_id", pa.string()),
        ("store_id", pa.string()),
        ("experiment_id", pa.string()),
        ("group_id", pa.string()),
        ("ts", pa.timestamp("us")),
        ("event", pa.string()),
        ("revenue", pa.float64()),
        ("duration", pa.int64()),
        ("country", pa.string()),
        ("tier", pa.int64()),
        ("score", pa.float64()),
        ("is_new", pa.bool_()),
        ("signup", pa.date32()),
    ]
)


def shop_rows(
    units: int = 12,
    *,
    arms: Sequence[str] = ("control", "treatment"),
    experiment: str | None = "shop",
    loaded_through: datetime | None = datetime(2025, 1, 31, 12),
) -> list[dict[str, Any]]:
    """Events of ``units`` users: one enrolling page view each, then purchases and sessions.

    Unit ``i`` is exposed on day ``i % 3`` of the window, at 09:00 plus ``i`` minutes. Its
    purchases fall on days 0, 1 and 3 after exposure (units 4, 7 and 9 buy nothing), its
    sessions on days 0 to 2. Even units bought once three days before exposure, unit 2 also
    bought at its exposure instant, and unit 1 saw the page again a day later. A background
    user outside every experiment carries one event of each kind at ``loaded_through``, so
    each fact is loaded through that date.
    """
    rows: list[dict[str, Any]] = []

    def add(i: int, at: datetime, event: str, **values: Any) -> None:
        rows.append(
            {
                "user_id": f"u{i:02d}",
                "store_id": f"s{i % 6}",
                "experiment_id": experiment,
                "group_id": arms[i % len(arms)],
                "ts": at,
                "event": event,
                "revenue": None,
                "duration": None,
                "country": COUNTRIES[i % 3],
                "tier": 1 + (i // 2) % 3,
                "score": i / 8,
                "is_new": i % 4 < 2,
                "signup": date(2024, 12, 1) + timedelta(days=i),
                **values,
            }
        )

    for i in range(units):
        exposed = DAY0 + timedelta(days=i % 3, minutes=i)
        add(i, exposed, "page_view")
        if i == 1:
            add(i, exposed + timedelta(days=1), "page_view")
        if i == 2:
            add(i, exposed, "purchase", revenue=100.0)
        if i % 2 == 0:
            add(i, exposed - timedelta(days=3), "purchase", revenue=2.0 + i)
        for j in range(0 if i in (4, 7, 9) else 1 + i % 3):
            add(
                i,
                exposed + timedelta(days=(0, 1, 3)[j], hours=3 + j),
                "purchase",
                revenue=10.0 + ((i * 7 + j * 3) % 9) * 0.5,
            )
        for j in range((i + i // 3) % 3 + 1):
            add(
                i,
                exposed + timedelta(days=j, hours=1),
                "session",
                duration=30 + 10 * ((i + j) % 5),
            )
    if loaded_through is not None:
        for event, values in (
            ("page_view", {}),
            ("purchase", {"revenue": 1.0}),
            ("session", {"duration": 5}),
        ):
            rows.append(
                {
                    "user_id": "background",
                    "store_id": None,
                    "experiment_id": None,
                    "group_id": None,
                    "ts": loaded_through,
                    "event": event,
                    "revenue": None,
                    "duration": None,
                    "country": None,
                    "tier": None,
                    "score": None,
                    "is_new": None,
                    "signup": None,
                    **values,
                }
            )
    return rows


def events(rows: Sequence[Mapping[str, Any]], schema: pa.Schema = EVENT_SCHEMA) -> pa.Table:
    """Rows as an Arrow table with the fixture's column types, so an all-NULL column keeps its type."""
    return pa.Table.from_pylist(list(rows), schema=schema)


def shop_tables(**options: Any) -> dict[str, Any]:
    return {"events": events(shop_rows(**options))}


PROPERTIES = [
    {"name": "country", "column": "country", "dtype": "string", "as_of": "static"},
    {"name": "tier", "column": "tier", "dtype": "int", "as_of": "static"},
    {"name": "score", "column": "score", "dtype": "float", "as_of": "static"},
    {"name": "is_new", "column": "is_new", "dtype": "bool", "as_of": "static"},
    {"name": "signup", "column": "signup", "dtype": "date", "as_of": "static"},
]
METRICS: dict[str, dict[str, Any]] = {
    "revenue": {"type": "mean", "fact": "purchase", "aggregation": "sum", "window_days": 4},
    "orders": {"type": "mean", "fact": "purchase", "aggregation": "count", "window_days": 4},
    "purchased": {"type": "conversion", "fact": "purchase", "window_days": 4},
    "returned": {"type": "retention", "fact": "session", "threshold_days": [1, 3]},
    "order_value": {
        "type": "ratio",
        "numerator": {"fact": "purchase", "aggregation": "sum", "window_days": 4},
        "denominator": {"fact": "purchase", "aggregation": "count", "window_days": 4},
    },
    "minutes": {"type": "mean", "fact": "session", "aggregation": "sum", "window_days": 4},
}
ALL_KINDS = ("revenue", "orders", "purchased", "returned", "order_value")


def metric(name: str, **overrides: Any) -> dict[str, Any]:
    """A metric declaration of the shop catalogue, by name, with fields replaced or added."""
    return {"name": name, "entity": "user_id", **METRICS.get(name, {}), **overrides}


def shop(
    metrics: Sequence[str | Mapping[str, Any]] = ("revenue",),
    *,
    plan: Mapping[str, Any] | None = None,
    source: Mapping[str, Any] | None = None,
    experiment: Mapping[str, Any] | None = None,
    exposure: Mapping[str, Any] | None = None,
    drop: Sequence[str] = (),
    **top: Any,
) -> dict[str, Any]:
    """Definitions over the shop events, as one mapping; keyword arguments replace its parts."""
    declared = [metric(m) if isinstance(m, str) else dict(m) for m in metrics]
    definition: dict[str, Any] = {
        "name": "shop",
        "exposure": "enrolled",
        "unit": "user_id",
        "start": "2025-01-06",
        "end": "2025-01-08",
        "observation_end": "2025-01-14",
        "control_group": "control",
        "plan": dict(plan) if plan is not None else {"primary": [m["name"] for m in declared]},
    }
    for key in drop:
        definition.pop(key, None)
    definition.update(experiment or {})
    return {
        "dialect": "duckdb",
        "fact_sources": [
            {
                "name": "events",
                "sql": "SELECT * FROM events",
                "timestamp_column": "ts",
                "entities": ["user_id"],
                "facts": [
                    {"name": "page_view", "column": None},
                    {"name": "purchase", "column": "revenue"},
                    {"name": "session", "column": "duration"},
                ],
                "properties": [dict(item) for item in PROPERTIES],
                **dict(source or {}),
            }
        ],
        "exposures": [{"name": "enrolled", "fact": "page_view", **dict(exposure or {})}],
        "metrics": declared,
        "experiments": [definition],
        **top,
    }


def shop_study(
    metrics: Sequence[str | Mapping[str, Any]] = ("revenue",),
    *,
    rows: Mapping[str, Any] | None = None,
    tables: Mapping[str, Any] | None = None,
    binding: Mapping[str, Any] | None = None,
    reading: Mapping[str, Any] | None = None,
    **definition: Any,
) -> Any:
    """The shop definitions bound to the shop events, run and read."""
    return study(
        {"shop.yaml": shop(metrics, **definition)},
        dict(tables) if tables is not None else shop_tables(**dict(rows or {})),
        binding=binding,
        **dict(reading or {}),
    )


# --------------------------------------------------------------------------------------
# Documented examples: docs/guides/data-model.md
# --------------------------------------------------------------------------------------

GUIDE_YAML = """\
dialect: duckdb
fact_sources:
  - name: demo_events
    sql: SELECT * FROM demo_events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - {name: page_view, column: null}
      - {name: purchase, column: revenue}
exposures:
  - {name: enrolled, fact: page_view}
metrics:
  - {name: revenue, type: mean, entity: user_id, fact: purchase, aggregation: sum, window_days: 1}
experiments:
  - name: demo
    exposure: enrolled
    unit: user_id
    start: 2025-01-01
    end: 2025-01-01
    observation_end: 2025-01-02
    control_group: control
    plan: {primary: revenue}
"""


def guide_rows() -> list[dict[str, Any]]:
    """The event table of the guide's first example."""
    rows = []
    for i, revenue in enumerate([1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0]):
        for event in ["page_view", "purchase"]:
            rows.append(
                {
                    "user_id": f"u{i}",
                    "group_id": "control" if i < 4 else "treatment",
                    "experiment_id": "demo",
                    "ts": datetime(2025, 1, 1, 12, 1 if event == "purchase" else 0),
                    "event": event,
                    "revenue": revenue if event == "purchase" else None,
                }
            )
    rows.append(
        {
            "user_id": "background",
            "group_id": None,
            "experiment_id": None,
            "ts": datetime(2025, 1, 3, 12),
            "event": "purchase",
            "revenue": 1.0,
        }
    )
    return rows


def guide_tables() -> dict[str, Any]:
    return {"demo_events": pl.DataFrame(guide_rows()).to_arrow()}


@call("guide.first_example", "the guide's first example as written: load, bind with a catalog, run")
def guide_first_example() -> Any:
    def inside(root: Path) -> Any:
        definitions = write_definitions(root / "definitions", {"demo.yaml": GUIDE_YAML})
        catalog = root / "cache" / "experiments.json"
        catalog.parent.mkdir()
        con = warehouse(guide_tables())
        out: dict[str, Any] = {}
        declared = load_definitions(definitions)
        out["declared"] = [(item.name, item.metric_names) for item in declared.experiments]
        out["definitions"] = declared
        experiment, reader = from_definitions(
            definitions, con, experiment_name="demo", catalog_path=catalog
        )
        with reader:
            out.update(read(experiment, reader, con, metadata=True, sql=("summary", "panel")))
            out["rows"] = attempt(
                lambda: [
                    (row.metric, row.group_id, row.lift)
                    for row in run(experiment, reader).readout()
                ]
            )
        offline, offline_reader = from_definitions(
            definitions, experiment_name="demo", catalog_path=catalog
        )
        out["hash"] = experiment.hash()
        out["offline_hash_equal"] = offline.hash() == experiment.hash()
        out["offline_run"] = attempt(lambda: run(offline, offline_reader))
        out["files_beside_catalog"] = sorted(item.name for item in catalog.parent.iterdir())
        out["files_beside_definitions"] = sorted(item.name for item in definitions.iterdir())
        out["tables_after_close"] = con.list_tables()
        return out

    return in_tmp(inside)


# --------------------------------------------------------------------------------------
# Loading: layout of files, YAML, duplicate names, SQL admission
# --------------------------------------------------------------------------------------

SECTIONS = ("fact_sources", "dim_sources", "exposures", "metrics", "experiments")


def split(definition: Mapping[str, Any]) -> dict[str, Any]:
    """A definitions mapping in the directory convention: one file per section."""
    files: dict[str, Any] = {
        f"{section}.yaml": {section: definition[section]}
        for section in SECTIONS
        if section in definition
    }
    scalars = {key: value for key, value in definition.items() if key not in SECTIONS}
    files["fact_sources.yaml"] = {**scalars, **files["fact_sources.yaml"]}
    return files


def same_as_one_file(
    definition: Mapping[str, Any], files: Mapping[str, Any], *, target: str | None = None
) -> Any:
    """Whether ``files`` load to the same definitions as ``definition`` in a single file."""

    def inside(root: Path) -> Any:
        directory = write_definitions(root / "definitions", files)
        got = load_definitions(directory if target is None else directory / target)
        reference = write_definitions(root / "reference", {"shop.yaml": definition})
        return got == load_definitions(reference / "shop.yaml")

    return in_tmp(inside)


@call("load.layout", "one file, a directory, nested folders and both extensions; what is merged")
def load_layout() -> Any:
    base = shop(ALL_KINDS)
    parts = split(base)
    return each(
        {
            "single_file": lambda: loaded({"shop.yaml": base}, target="shop.yaml"),
            "directory_of_one": lambda: same_as_one_file(base, {"shop.yaml": base}),
            "split_by_section": lambda: same_as_one_file(base, parts),
            "nested_and_yml": lambda: same_as_one_file(
                base,
                {f"deep/er/{name.replace('.yaml', '.yml')}": text for name, text in parts.items()},
            ),
            "other_files_ignored": lambda: same_as_one_file(
                base, {"shop.yaml": base, "notes.txt": "not: [yaml", "data.json": "{"}
            ),
            "file_of_any_extension": lambda: same_as_one_file(
                base, {"shop.txt": base}, target="shop.txt"
            ),
            "string_path": lambda: in_tmp(
                lambda root: (
                    load_definitions(str(write_definitions(root / "d", {"shop.yaml": base})))
                    == load_definitions(root / "d")
                )
            ),
            "merge_order_follows_file_names": lambda: in_tmp(
                lambda root: [
                    item.name
                    for item in load_definitions(
                        write_definitions(
                            root / "d",
                            {
                                "b.yaml": {"metrics": [metric("orders"), metric("purchased")]},
                                "a.yaml": {
                                    **{k: v for k, v in shop().items() if k != "experiments"},
                                },
                                "sub/c.yaml": {"metrics": [metric("minutes")]},
                            },
                        )
                    ).metrics
                ]
            ),
            "scalars_only": lambda: loaded(
                {"a.yaml": {"dialect": "duckdb", "week_start": "sunday"}}
            ),
            "empty_directory": lambda: advised(lambda: loaded({})),
            "empty_file": lambda: check(""),
            "comment_only_file": lambda: check("# nothing here\n"),
            "empty_file_beside_valid": lambda: check_files({"shop.yaml": base, "blank.yaml": ""}),
            "missing_path": lambda: in_tmp(lambda root: load_definitions(root / "absent")),
            "missing_file": lambda: in_tmp(lambda root: load_definitions(root / "absent.yaml")),
        }
    )


ANCHORED = """\
dialect: duckdb
fact_sources:
  - &source
    name: events
    sql: SELECT * FROM events
    timestamp_column: ts
    entities: [user_id]
    facts: [{name: page_view, column: null}]
  - <<: *source
    name: more_events
    facts: [{name: other_view, column: null}]
"""
TWO_ANCHORS = """\
dialect: duckdb
fact_sources:
  - name: events
    sql: SELECT * FROM events
    <<: [&keys {timestamp_column: ts}, &units {entities: [user_id]}]
    facts: [{name: page_view, column: null}]
"""
TWO_MERGE_KEYS = """\
dialect: duckdb
fact_sources:
  - name: events
    sql: SELECT * FROM events
    <<: &keys {timestamp_column: ts}
    <<: &units {entities: [user_id]}
    facts: [{name: page_view, column: null}]
"""


@call("load.yaml", "YAML that does not parse, repeats a key, or has the wrong shape")
def load_yaml() -> Any:
    return each(
        {
            "syntax": lambda: check("fact_sources: [\n"),
            "syntax_position": lambda: check("dialect: duckdb\nmetrics:\n  - name: a\n   bad: 1\n"),
            "duplicate_key": lambda: check("dialect: duckdb\ndialect: postgres\n"),
            "duplicate_key_same_value": lambda: check("dialect: duckdb\ndialect: duckdb\n"),
            "duplicate_nested_key": lambda: check(
                "fact_sources:\n  - name: a\n    sql: SELECT 1\n    sql: SELECT 2\n"
            ),
            "one_merge_key": lambda: check(ANCHORED),
            "merge_key_with_two_anchors": lambda: check(TWO_ANCHORS),
            "two_merge_keys": lambda: check(TWO_MERGE_KEYS),
            "unhashable_key": lambda: check("? [a, b]\n: 1\n"),
            "root_list": lambda: check("- a\n- b\n"),
            "root_scalar": lambda: check("just text\n"),
            "root_null": lambda: check("~\n"),
            "section_mapping": lambda: check("metrics: {name: revenue}\n"),
            "section_null": lambda: check("metrics:\n"),
            "section_scalar": lambda: check("experiments: none\n"),
            "item_scalar": lambda: check("metrics: [revenue]\n"),
            "item_null": lambda: check("exposures: [~]\n"),
            "fact_sql_number": lambda: check(shop(source={"sql": 5})),
            "fact_sql_list": lambda: check(shop(source={"sql": ["SELECT 1"]})),
            "exposure_sql_mapping": lambda: check(shop(exposure={"fact": None, "sql": {"a": 1}})),
            "unknown_tag": lambda: check("dialect: !!python/object:os.system duckdb\n"),
        }
    )


def two_sources(**second: Any) -> dict[str, Any]:
    """The shop definitions with a second fact source appended."""
    definition = shop()
    definition["fact_sources"].append(
        {
            "name": "more_events",
            "sql": "SELECT * FROM events",
            "timestamp_column": "ts",
            "entities": ["user_id"],
            "facts": [{"name": "other_view", "column": None}],
            **second,
        }
    )
    return definition


@call("load.duplicates", "a name declared twice, in one file or across files, for every kind")
def load_duplicates() -> Any:
    base = shop()
    dim = {
        "name": "users",
        "sql": "SELECT user_id, region FROM users",
        "entity": "user_id",
        "properties": [{"name": "region", "column": "region", "as_of": "static"}],
    }

    def twice(section: str, item: Mapping[str, Any] | None = None) -> dict[str, Any]:
        entry = base[section][0] if item is None else item
        return {**base, section: [*base.get(section, []), entry]}

    def across(section: str, item: Mapping[str, Any] | None = None) -> dict[str, Any]:
        entry = base[section][0] if item is None else item
        return {
            "a.yaml": {**base, section: [*base.get(section, []), entry][:-1] or [entry]},
            "b.yaml": {section: [entry]},
        }

    return each(
        {
            "fact_source_same_file": lambda: check(twice("fact_sources")),
            "fact_source_across_files": lambda: check_files(across("fact_sources")),
            "dim_source_same_file": lambda: check({**base, "dim_sources": [dim, dim]}),
            "dim_source_across_files": lambda: check_files(
                {"a.yaml": {**base, "dim_sources": [dim]}, "b.yaml": {"dim_sources": [dim]}}
            ),
            "exposure_same_file": lambda: check(twice("exposures")),
            "exposure_across_files": lambda: check_files(across("exposures")),
            "metric_same_file": lambda: check(twice("metrics")),
            "metric_across_files": lambda: check_files(across("metrics")),
            "metric_same_name_other_type": lambda: check(
                twice("metrics", metric("revenue", type="conversion", aggregation=None))
            ),
            "experiment_same_file": lambda: check(twice("experiments")),
            "experiment_across_files": lambda: check_files(across("experiments")),
            "fact_name_in_two_sources": lambda: check(
                two_sources(facts=[{"name": "purchase", "column": "revenue"}])
            ),
            "property_twice_in_a_source": lambda: check(
                shop(source={"properties": [PROPERTIES[0], PROPERTIES[0]]})
            ),
            "property_in_two_sources": lambda: check(two_sources(properties=[PROPERTIES[0]])),
            "fact_named_like_a_property": lambda: check(
                shop(source={"properties": [{"name": "purchase", "column": "country"}]})
            ),
            "fact_named_like_another_source": lambda: check(
                two_sources(facts=[{"name": "events", "column": None}])
            ),
            "property_named_like_another_source": lambda: check(
                two_sources(properties=[{"name": "events", "column": "country"}])
            ),
            "scalar_in_two_files": lambda: check_files(
                {"a.yaml": base, "b.yaml": {"dialect": "duckdb"}}
            ),
            "other_scalar_in_two_files": lambda: check_files(
                {"a.yaml": {**base, "week_start": "monday"}, "b.yaml": {"week_start": "sunday"}}
            ),
            "several_at_once": lambda: check(
                {**base, "metrics": base["metrics"] * 2, "exposures": base["exposures"] * 2}
            ),
        }
    )


@call("load.migrated_fields", "metrics or guardrails declared on the experiment, not under plan")
def load_migrated_fields() -> Any:
    return each(
        {
            "metrics": lambda: check(shop(experiment={"metrics": ["revenue"]})),
            "guardrails": lambda: check(shop(experiment={"guardrails": ["revenue"]})),
            "both": lambda: check(
                shop(experiment={"metrics": ["revenue"], "guardrails": ["revenue"]})
            ),
            "metrics_empty": lambda: check(shop(experiment={"metrics": []})),
        }
    )


SQL_CASES: dict[str, str] = {
    "select": "SELECT * FROM events",
    "select_trailing_semicolon": "SELECT * FROM events;",
    "with_query": "WITH e AS (SELECT * FROM events) SELECT * FROM e",
    "union": "SELECT * FROM events UNION ALL SELECT * FROM events",
    "comment_then_select": "-- events\nSELECT * FROM events",
    "two_statements": "SELECT * FROM events; SELECT 1",
    "statement_then_empty": "SELECT * FROM events;;",
    "only_semicolon": ";",
    "only_comment": "-- nothing",
    "parse_error": "SELECT * FROM (",
    "not_sql": "SELEC * FRM events",
    "insert": "INSERT INTO events SELECT * FROM events",
    "update": "UPDATE events SET revenue = 0",
    "delete": "DELETE FROM events",
    "merge": "MERGE INTO events t USING events s ON t.user_id = s.user_id "
    "WHEN MATCHED THEN UPDATE SET revenue = 0",
    "create_table_as": "CREATE TABLE copy AS SELECT * FROM events",
    "drop": "DROP TABLE events",
    "alter": "ALTER TABLE events ADD COLUMN x INT",
    "command": "VACUUM",
    "begin": "BEGIN",
    "commit": "COMMIT",
    "rollback": "ROLLBACK",
    "set": "SET search_path = public",
    "select_into": "SELECT * INTO copy FROM events",
    "for_update": "SELECT * FROM events FOR UPDATE",
    "writing_cte": "WITH gone AS (DELETE FROM events RETURNING *) SELECT * FROM gone",
    "sleep_function": "SELECT *, pg_sleep(1) FROM events",
    "sequence_function": "SELECT *, nextval('s') AS n FROM events",
    "file_function": "SELECT * FROM events WHERE write_csv(revenue) IS NULL",
    "lock_function_nested": "SELECT * FROM (SELECT *, pg_advisory_lock(1) AS l FROM events) AS e",
    "harmless_function": "SELECT *, lower(event) AS e2 FROM events",
}


@call("load.sql_admission", "source SQL by statement kind: one read-only query or a refusal")
def load_sql_admission() -> Any:
    out = each(
        {
            name: (lambda text=text: check(shop(source={"sql": text})))
            for name, text in SQL_CASES.items()
        }
    )
    out.update(
        each(
            {
                "blank": lambda: check(shop(source={"sql": ""})),
                "whitespace": lambda: check(shop(source={"sql": "  \n "})),
                "missing_sql": lambda: check(shop(source={"sql": None})),
                "tsql_lock_hint": lambda: check(
                    shop(source={"sql": "SELECT * FROM events WITH (HOLDLOCK)"}, dialect="tsql")
                ),
                "tsql_nolock_hint": lambda: check(
                    shop(source={"sql": "SELECT * FROM events WITH (NOLOCK)"}, dialect="tsql")
                ),
                "unknown_dialect": lambda: check(shop(dialect="klingon")),
                "unknown_dialect_blank_sql": lambda: check(
                    shop(source={"sql": " "}, dialect="klingon")
                ),
                "dialect_specific_syntax": lambda: check(
                    shop(source={"sql": "SELECT * EXCLUDE (score) FROM events"})
                ),
                "dialect_specific_other_dialect": lambda: check(
                    shop(source={"sql": "SELECT TOP 5 * FROM events"}, dialect="postgres")
                ),
            }
        )
    )
    return out


@call("load.sql_admission.no_dialect", "SQL checked with no declared dialect, and its advice")
def load_sql_no_dialect() -> Any:
    def undeclared(text: str) -> Any:
        definition = shop(source={"sql": text})
        del definition["dialect"]
        return advised(lambda: check(definition))

    out = {
        name: undeclared(SQL_CASES[name])
        for name in ("select", "parse_error", "not_sql", "delete", "two_statements", "for_update")
    }
    # Valid on the DuckDB connection the definitions are written for, not in the generic parser.
    out["duckdb_only_operator"] = undeclared("SELECT * FROM events WHERE event !~ 'x'")
    out["duckdb_only_operator_declared"] = advised(
        lambda: check(shop(source={"sql": "SELECT * FROM events WHERE event !~ 'x'"}))
    )
    return out


@call("load.sql_admission.where", "the same checks on dimension, exposure and ledger SQL")
def load_sql_where() -> Any:
    dim = {
        "name": "users",
        "entity": "user_id",
        "properties": [{"name": "region", "column": "region", "as_of": "static"}],
    }
    ledger = {"roles": {"unit": "user_id"}}
    texts = {
        name: SQL_CASES[name] for name in ("select", "delete", "parse_error", "two_statements")
    }
    texts["blank"] = " "
    return each(
        {
            f"{where}:{name}": thunk
            for name, text in texts.items()
            for where, thunk in (
                ("dim_source", lambda t=text: check(shop(dim_sources=[{**dim, "sql": t}]))),
                ("exposure", lambda t=text: check(shop(exposure={"fact": None, "sql": t}))),
                (
                    "assignment_ledger",
                    lambda t=text: check(
                        shop(experiment={"assignment_ledger": {**ledger, "sql": t}})
                    ),
                ),
            )
        }
    )


# --------------------------------------------------------------------------------------
# Loading: fields, sources, dimensions, filters, exposures, metrics, experiments
# --------------------------------------------------------------------------------------

DIM_USERS: dict[str, Any] = {
    "name": "users",
    "sql": "SELECT user_id, region FROM users",
    "entity": "user_id",
    "properties": [{"name": "region", "column": "region", "dtype": "string", "as_of": "static"}],
}
DIM_PLANS: dict[str, Any] = {
    "name": "plans",
    "sql": "SELECT user_id, plan, valid_from, valid_to FROM plans",
    "entity": "user_id",
    "validity": {"valid_from": "valid_from", "valid_to": "valid_to"},
    "properties": [{"name": "plan", "column": "plan", "dtype": "string", "as_of": "pre_exposure"}],
}
DIM_CHANGES: dict[str, Any] = {
    "name": "plan_changes",
    "sql": "SELECT user_id, plan, changed_at FROM plan_changes",
    "entity": "user_id",
    "validity": {"changed_at": "changed_at"},
    "properties": [{"name": "plan", "column": "plan", "dtype": "string", "as_of": "pre_exposure"}],
}


def with_dims(*dims: Mapping[str, Any], names: Sequence[str] | None = None, **parts: Any) -> Any:
    """The shop definitions with dimension sources declared and joined to the events."""
    source = {
        "dims": list(names) if names is not None else [dim["name"] for dim in dims],
        **dict(parts.pop("source", {})),
    }
    return shop(source=source, dim_sources=[dict(dim) for dim in dims], **parts)


@call("load.unknown_fields", "a field that is not part of the model, at every level")
def load_unknown_fields() -> Any:
    extra = {"surprise": 1}
    return each(
        {
            "top_level": lambda: check(shop(**extra)),
            "fact_source": lambda: check(shop(source=extra)),
            "fact": lambda: check(
                shop(source={"facts": [{"name": "page_view", "column": None, **extra}]})
            ),
            "property": lambda: check(shop(source={"properties": [{**PROPERTIES[0], **extra}]})),
            "dim_source": lambda: check(with_dims({**DIM_USERS, **extra})),
            "dim_validity": lambda: check(
                with_dims({**DIM_PLANS, "validity": {**DIM_PLANS["validity"], **extra}})
            ),
            "exposure": lambda: check(shop(exposure=extra)),
            "exposure_filter": lambda: check(
                shop(
                    exposure={
                        "filters": [
                            {"property": "country", "op": "equals", "values": ["US"], **extra}
                        ]
                    }
                )
            ),
            "metric": lambda: check(shop([metric("revenue", **extra)])),
            "ratio_part": lambda: check(
                shop(
                    [
                        metric(
                            "order_value",
                            numerator={"fact": "purchase", "aggregation": "sum", **extra},
                        )
                    ]
                )
            ),
            "experiment": lambda: check(shop(experiment=extra)),
            "plan": lambda: check(shop(plan={"primary": "revenue", **extra})),
            "breakout": lambda: check(
                shop(experiment={"breakouts": [{"property": "country", **extra}]})
            ),
            "two_at_once": lambda: check(shop([metric("revenue", **extra)], experiment=extra)),
            "across_files": lambda: check_files(
                {
                    "a.yaml": {k: v for k, v in shop().items() if k != "metrics"},
                    "b.yaml": {"metrics": [metric("orders"), metric("revenue", **extra)]},
                }
            ),
        }
    )


@call("load.required_and_types", "a required field missing, or a value of the wrong type")
def load_required_and_types() -> Any:
    def without(section: str, key: str) -> dict[str, Any]:
        definition = shop()
        del definition[section][0][key]
        return definition

    return each(
        {
            "fact_source_no_name": lambda: check(without("fact_sources", "name")),
            "fact_source_no_sql": lambda: check(without("fact_sources", "sql")),
            "fact_source_no_timestamp": lambda: check(without("fact_sources", "timestamp_column")),
            "fact_source_no_entities": lambda: check(without("fact_sources", "entities")),
            "fact_source_empty_entities": lambda: check(shop(source={"entities": []})),
            "fact_source_no_facts": lambda: check(without("fact_sources", "facts")),
            "exposure_no_name": lambda: check(without("exposures", "name")),
            "metric_no_name": lambda: check(without("metrics", "name")),
            "metric_no_type": lambda: check(without("metrics", "type")),
            "metric_unknown_type": lambda: check(shop([metric("revenue", type="median")])),
            "metric_no_entity": lambda: check(without("metrics", "entity")),
            "metric_no_fact": lambda: check(without("metrics", "fact")),
            "experiment_no_name": lambda: check(without("experiments", "name")),
            "experiment_no_exposure": lambda: check(without("experiments", "exposure")),
            "experiment_no_unit": lambda: check(without("experiments", "unit")),
            "experiment_no_start": lambda: check(without("experiments", "start")),
            "experiment_no_control_group": lambda: check(without("experiments", "control_group")),
            "experiment_no_plan": lambda: check(without("experiments", "plan")),
            "experiment_no_end": lambda: check(shop(drop=("end", "observation_end"))),
            "name_number": lambda: check(shop(experiment={"name": 7})),
            "entities_string": lambda: check(shop(source={"entities": "user_id"})),
            "control_group_number": lambda: check(shop(experiment={"control_group": 0})),
            "unknown_aggregation": lambda: check(shop([metric("revenue", aggregation="median")])),
            "unknown_week_start": lambda: check(shop(week_start="saturday")),
            "week_start_sunday": lambda: check(shop(week_start="sunday")),
            "dialect_number": lambda: check(shop(dialect=5)),
        }
    )


@call(
    "load.fact_sources",
    "fact-source columns: facts, the NULL policy, properties and reserved names",
)
def load_fact_sources() -> Any:
    def facts(*items: Mapping[str, Any]) -> dict[str, Any]:
        return shop(source={"facts": [*items, {"name": "purchase", "column": "revenue"}]})

    def properties(*items: Mapping[str, Any]) -> dict[str, Any]:
        return shop(source={"properties": list(items)})

    out = each(
        {
            f"missing:{policy}": (
                lambda p=policy: (
                    loaded(
                        {
                            "shop.yaml": shop(
                                source={
                                    "facts": [
                                        {"name": "page_view", "column": None},
                                        {"name": "purchase", "column": "revenue", "missing": p},
                                    ],
                                    "properties": [],
                                }
                            )
                        }
                    )
                    if p != "impute"
                    else check(facts({"name": "page_view", "column": None, "missing": p}))
                )
            )
            for policy in ("error", "skip", "zero", "impute")
        }
    )
    out.update(
        each(
            {
                f"dtype:{dtype}": (lambda d=dtype: check(properties({**PROPERTIES[0], "dtype": d})))
                for dtype in ("string", "int", "float", "bool", "date", "timestamp")
            }
        )
    )
    out.update(
        each(
            {
                f"as_of:{as_of}": (lambda a=as_of: check(properties({**PROPERTIES[0], "as_of": a})))
                for as_of in ("event_time", "pre_exposure", "static", "post_exposure")
            }
        )
    )
    out.update(
        each(
            {
                "defaults": lambda: loaded(
                    {"shop.yaml": properties({"name": "country", "column": "country"})}
                ),
                "no_facts_property_only": lambda: check(
                    {
                        **shop(),
                        "fact_sources": [
                            *shop()["fact_sources"],
                            {
                                "name": "profiles",
                                "sql": "SELECT * FROM events",
                                "timestamp_column": "ts",
                                "entities": ["user_id"],
                                "facts": [],
                                "properties": [{"name": "segment", "column": "country"}],
                            },
                        ],
                    }
                ),
                "occurrence_fact_with_policy": lambda: check(
                    facts({"name": "page_view", "column": None, "missing": "skip"})
                ),
                "fact_without_column_key": lambda: check(facts({"name": "page_view"})),
                "two_facts_one_column": lambda: check(
                    facts(
                        {"name": "page_view", "column": None},
                        {"name": "refund", "column": "revenue"},
                    )
                ),
                **{
                    f"reserved_property:{name}": (
                        lambda n=name: check(properties({"name": n, "column": "country"}))
                    )
                    for name in ("ts", "unit_id", "event", "experiment_id", "group_id", "user_id")
                },
                "two_reserved_properties": lambda: check(
                    properties(
                        {"name": "ts", "column": "country"}, {"name": "event", "column": "tier"}
                    )
                ),
                "property_renamed_onto_value_column": lambda: check(
                    properties({"name": "revenue", "column": "score"})
                ),
                "value_column_renamed_away": lambda: check(
                    properties({"name": "amount", "column": "revenue"})
                ),
                "value_column_as_property_same_name": lambda: check(
                    properties({"name": "revenue", "column": "revenue"})
                ),
                "property_reads_timestamp": lambda: check(
                    properties({"name": "when", "column": "ts"})
                ),
                "property_reads_entity": lambda: check(
                    properties({"name": "who", "column": "user_id"})
                ),
                "two_entities": lambda: check(shop(source={"entities": ["user_id", "store_id"]})),
                "description_fields": lambda: check(
                    shop(
                        source={
                            "facts": [
                                {"name": "page_view", "column": None, "description": "A view"},
                                {"name": "purchase", "column": "revenue", "description": "x"},
                            ],
                            "properties": [{**PROPERTIES[0], "description": "Country"}],
                        }
                    )
                ),
            }
        )
    )
    return out


@call("load.dim_sources", "dimension declarations: the three shapes and what each refuses")
def load_dim_sources() -> Any:
    def region(**changes: Any) -> dict[str, Any]:
        return {**DIM_USERS["properties"][0], **changes}

    def plan(**changes: Any) -> dict[str, Any]:
        return {**DIM_PLANS["properties"][0], **changes}

    return each(
        {
            "plain": lambda: loaded({"shop.yaml": with_dims(DIM_USERS)}),
            "ranges": lambda: check(with_dims(DIM_PLANS)),
            "changelog": lambda: check(with_dims(DIM_CHANGES)),
            "plain_and_ranges": lambda: check(with_dims(DIM_USERS, DIM_PLANS)),
            "declared_not_joined": lambda: check(with_dims(DIM_USERS, names=[])),
            "split_into_dim_sources_file": lambda: check_files(
                {
                    "shop.yaml": {
                        k: v for k, v in with_dims(DIM_USERS).items() if k != "dim_sources"
                    },
                    "dim_sources.yaml": {"dim_sources": [DIM_USERS]},
                }
            ),
            "both_encodings": lambda: check(
                with_dims({**DIM_PLANS, "validity": {**DIM_PLANS["validity"], "changed_at": "c"}})
            ),
            "only_valid_from": lambda: check(
                with_dims({**DIM_PLANS, "validity": {"valid_from": "valid_from"}})
            ),
            "only_valid_to": lambda: check(
                with_dims({**DIM_PLANS, "validity": {"valid_to": "valid_to"}})
            ),
            "empty_validity": lambda: check(with_dims({**DIM_PLANS, "validity": {}})),
            "same_column_both_bounds": lambda: check(
                with_dims({**DIM_PLANS, "validity": {"valid_from": "at", "valid_to": "at"}})
            ),
            "no_properties": lambda: check(with_dims({**DIM_USERS, "properties": []})),
            "plain_default_as_of": lambda: check(
                with_dims({**DIM_USERS, "properties": [{"name": "region", "column": "region"}]})
            ),
            "plain_pre_exposure": lambda: check(
                with_dims({**DIM_USERS, "properties": [region(as_of="pre_exposure")]})
            ),
            "versioned_static": lambda: check(
                with_dims({**DIM_PLANS, "properties": [plan(as_of="static")]})
            ),
            "versioned_event_time": lambda: check(
                with_dims({**DIM_PLANS, "properties": [plan(as_of="event_time")]})
            ),
            "changelog_static": lambda: check(
                with_dims({**DIM_CHANGES, "properties": [plan(as_of="static")]})
            ),
            "duplicate_property_in_dim": lambda: check(
                with_dims({**DIM_USERS, "properties": [region(), region(column="other")]})
            ),
            "unknown_dim": lambda: check(with_dims(DIM_USERS, names=["users", "nobody"])),
            "entity_not_in_source": lambda: check(with_dims({**DIM_USERS, "entity": "store_id"})),
            "entity_second_of_two": lambda: check(
                with_dims(
                    {**DIM_USERS, "entity": "store_id"},
                    source={"entities": ["user_id", "store_id"]},
                )
            ),
            **{
                f"reserved_property:{name}": (
                    lambda n=name: check(with_dims({**DIM_USERS, "properties": [region(name=n)]}))
                )
                for name in ("ts", "unit_id", "event", "experiment_id", "valid_from", "valid_to")
            },
            "reserved_but_not_joined": lambda: check(
                with_dims({**DIM_USERS, "properties": [region(name="ts")]}, names=[])
            ),
            "collides_with_inline_property": lambda: check(
                with_dims({**DIM_USERS, "properties": [region(name="country")]})
            ),
            "collides_between_dims": lambda: check(with_dims(DIM_PLANS, DIM_CHANGES)),
            "same_column_two_names": lambda: check(
                with_dims(
                    DIM_USERS,
                    {
                        **DIM_USERS,
                        "name": "sellers",
                        "properties": [region(name="seller_region")],
                    },
                )
            ),
            "dim_listed_twice": lambda: check(with_dims(DIM_USERS, names=["users", "users"])),
            "dim_joined_by_two_sources": lambda: check(
                {
                    **two_sources(dims=["users"]),
                    "dim_sources": [DIM_USERS],
                    "fact_sources": [
                        {**two_sources()["fact_sources"][0], "dims": ["users"]},
                        {**two_sources()["fact_sources"][1], "dims": ["users"]},
                    ],
                }
            ),
        }
    )


FILTER_OPS = ("equals", "not_equals", "in", "not_in", "gt", "gte", "lt", "lte", "between")


@call("load.filters", "filter operators, their value counts, and values against the property type")
def load_filters() -> Any:
    def on_metric(**flt: Any) -> Any:
        return check(shop([metric("revenue", filters=[flt])]))

    out = each(
        {
            f"{op}:{count}_values": (
                lambda o=op, c=count: on_metric(property="tier", op=o, values=[1, 2, 3][:c])
            )
            for op in FILTER_OPS
            for count in (0, 1, 2, 3)
        }
    )
    values_by_dtype: dict[str, dict[str, Any]] = {
        "country": {"text": "US", "int": 1, "float": 1.5, "bool": True, "date_text": "2025-01-01"},
        "tier": {"int": 1, "text": "1", "float": 1.5, "bool": True, "whole_float": 1.0},
        "score": {"float": 0.5, "int": 1, "text": "0.5", "bool": False},
        "is_new": {"bool": True, "int": 1, "text": "true", "float": 0.0},
        "signup": {
            "iso_date": "2024-12-05",
            "other_date": "05/12/2024",
            "int": 20241205,
            "bool": True,
            "iso_datetime": "2024-12-05T00:00:00",
        },
    }
    out.update(
        each(
            {
                f"{name}_property:{kind}_value": (
                    lambda n=name, v=value: on_metric(property=n, op="equals", values=[v])
                )
                for name, values in values_by_dtype.items()
                for kind, value in values.items()
            }
        )
    )
    out.update(
        each(
            {
                "unknown_operator": lambda: on_metric(property="tier", op="like", values=[1]),
                "unknown_property": lambda: on_metric(property="colour", op="equals", values=["x"]),
                "between_reversed": lambda: on_metric(property="tier", op="between", values=[3, 1]),
                "between_equal": lambda: on_metric(property="tier", op="between", values=[2, 2]),
                "between_mixed_types": lambda: on_metric(
                    property="country", op="between", values=["a", 1]
                ),
                "between_strings": lambda: on_metric(
                    property="country", op="between", values=["DE", "GB"]
                ),
                "infinite_value": lambda: on_metric(
                    property="score", op="lt", values=[float("inf")]
                ),
                "nan_value": lambda: on_metric(
                    property="score", op="equals", values=[float("nan")]
                ),
                "null_value": lambda: on_metric(property="tier", op="equals", values=[None]),
                "values_scalar": lambda: on_metric(property="tier", op="equals", values=1),
                "mixed_in_list": lambda: on_metric(property="tier", op="in", values=[1, "2"]),
                "two_filters": lambda: check(
                    shop(
                        [
                            metric(
                                "revenue",
                                filters=[
                                    {"property": "tier", "op": "gte", "values": [2]},
                                    {"property": "country", "op": "in", "values": ["US", "GB"]},
                                ],
                            )
                        ]
                    )
                ),
                "on_exposure": lambda: check(
                    shop(
                        exposure={
                            "filters": [{"property": "country", "op": "equals", "values": ["US"]}]
                        }
                    )
                ),
                "on_exposure_unknown_property": lambda: check(
                    shop(
                        exposure={
                            "filters": [{"property": "colour", "op": "equals", "values": ["x"]}]
                        }
                    )
                ),
                "on_ratio_part_wrong_type": lambda: check(
                    shop(
                        [
                            metric(
                                "order_value",
                                denominator={
                                    "fact": "purchase",
                                    "aggregation": "count",
                                    "window_days": 4,
                                    "filters": [{"property": "tier", "op": "gt", "values": ["a"]}],
                                },
                            )
                        ]
                    )
                ),
                "on_event_time_property": lambda: check(
                    shop(
                        [
                            metric(
                                "revenue",
                                filters=[{"property": "country", "op": "equals", "values": ["US"]}],
                            )
                        ],
                        source={"properties": [{"name": "country", "column": "country"}]},
                    )
                ),
                "on_dim_property": lambda: check(
                    with_dims(
                        DIM_USERS,
                        metrics=[
                            metric(
                                "revenue",
                                filters=[{"property": "region", "op": "equals", "values": ["EU"]}],
                            )
                        ],
                    )
                ),
            }
        )
    )
    return out


@call("load.exposures", "an exposure names one fact or one query, never both or neither")
def load_exposures() -> Any:
    query_text = "SELECT user_id AS unit_id, ts, group_id FROM events"
    return each(
        {
            "fact": lambda: check(shop()),
            "sql": lambda: loaded({"shop.yaml": shop(exposure={"fact": None, "sql": query_text})}),
            "both": lambda: check(shop(exposure={"sql": query_text})),
            "neither": lambda: check(shop(exposure={"fact": None})),
            "fact_and_empty_sql": lambda: check(shop(exposure={"sql": ""})),
            "only_empty_sql": lambda: check(shop(exposure={"fact": None, "sql": ""})),
            "only_blank_sql": lambda: check(shop(exposure={"fact": None, "sql": "   "})),
            "sql_with_filters": lambda: check(
                shop(
                    exposure={
                        "fact": None,
                        "sql": query_text,
                        "filters": [{"property": "country", "op": "equals", "values": ["US"]}],
                    }
                )
            ),
            "unknown_fact": lambda: check(shop(exposure={"fact": "impression"})),
            "empty_fact_name": lambda: check(shop(exposure={"fact": ""})),
            "value_fact": lambda: check(shop(exposure={"fact": "purchase"})),
            "description": lambda: check(shop(exposure={"description": "First page view"})),
            "unit_not_an_entity": lambda: check(shop(experiment={"unit": "store_id"})),
            "second_exposure_unused": lambda: check(
                {
                    **shop(),
                    "exposures": [*shop()["exposures"], {"name": "bought", "fact": "purchase"}],
                }
            ),
        }
    )


AGGREGATIONS = ("sum", "count", "count_distinct", "avg_event", "avg_calendar_day", "min", "max")


@call(
    "load.metrics", "each metric type, its aggregations, windows and bands, and what each refuses"
)
def load_metrics() -> Any:
    def one(name: str, **overrides: Any) -> Any:
        return check(shop([metric(name, **overrides)]))

    out = each(
        {
            f"mean:{aggregation}": (lambda a=aggregation: one("revenue", aggregation=a))
            for aggregation in AGGREGATIONS
        }
    )
    out.update(
        each(
            {
                f"mean_on_occurrence_fact:{aggregation}": (
                    lambda a=aggregation: one("revenue", fact="page_view", aggregation=a)
                )
                for aggregation in AGGREGATIONS
            }
        )
    )
    out.update(
        each(
            {
                f"window_days:{label}": (lambda v=value: one("revenue", window_days=v))
                for label, value in {
                    "none": None,
                    "zero": 0,
                    "one": 1,
                    "typical": 14,
                    "large": 100000,
                    "negative": -1,
                    "true": True,
                    "fraction": 1.5,
                    "whole_float": 2.0,
                    "text": "7",
                    "words": "week",
                }.items()
            }
        )
    )
    out.update(
        each(
            {
                f"retention:{label}": (
                    lambda v=value: check(
                        shop(
                            [
                                {
                                    "name": "returned",
                                    "entity": "user_id",
                                    "type": "retention",
                                    "fact": "session",
                                    **v,
                                }
                            ]
                        )
                    )
                )
                for label, value in {
                    "day": {"threshold_days": 7},
                    "day_zero": {"threshold_days": 0},
                    "day_negative": {"threshold_days": -1},
                    "band": {"threshold_days": [1, 3]},
                    "band_from_zero": {"threshold_days": [0, 1]},
                    "band_empty": {"threshold_days": [3, 3]},
                    "band_reversed": {"threshold_days": [3, 1]},
                    "band_negative_start": {"threshold_days": [-1, 3]},
                    "band_three_edges": {"threshold_days": [1, 2, 3]},
                    "band_one_edge": {"threshold_days": [1]},
                    "threshold_true": {"threshold_days": True},
                    "band_with_true": {"threshold_days": [True, 3]},
                    "threshold_text": {"threshold_days": "7"},
                    "threshold_fraction": {"threshold_days": 1.5},
                    "no_threshold": {},
                    "with_window_days": {"threshold_days": 7, "window_days": 14},
                    "with_window_days_zero": {"threshold_days": [1, 3], "window_days": 0},
                    "with_aggregation": {"threshold_days": 7, "aggregation": "count"},
                }.items()
            }
        )
    )

    def ratio(**parts: Any) -> Any:
        return check(shop([metric("order_value", **parts)]))

    def part(aggregation: str, window: int | None = 4, **more: Any) -> dict[str, Any]:
        return {"fact": "purchase", "aggregation": aggregation, "window_days": window, **more}

    out.update(
        each(
            {
                "conversion": lambda: one("purchased"),
                "conversion_with_aggregation": lambda: one("purchased", aggregation="sum"),
                "conversion_on_value_fact_filtered": lambda: one(
                    "purchased", filters=[{"property": "tier", "op": "gte", "values": [2]}]
                ),
                "ratio": lambda: ratio(),
                "ratio_identical_parts": lambda: ratio(denominator=part("sum")),
                "ratio_identical_but_filter_order": lambda: ratio(
                    numerator=part(
                        "sum",
                        filters=[
                            {"property": "tier", "op": "gte", "values": [2]},
                            {"property": "country", "op": "equals", "values": ["US"]},
                        ],
                    ),
                    denominator=part(
                        "sum",
                        filters=[
                            {"property": "country", "op": "equals", "values": ["US"]},
                            {"property": "tier", "op": "gte", "values": [2]},
                        ],
                    ),
                ),
                "ratio_differs_only_by_filter": lambda: ratio(
                    denominator=part(
                        "sum", filters=[{"property": "tier", "op": "gte", "values": [2]}]
                    )
                ),
                "ratio_window_mismatch": lambda: ratio(denominator=part("count", 7)),
                "ratio_one_window_missing": lambda: ratio(denominator=part("count", None)),
                "ratio_no_windows": lambda: ratio(
                    numerator=part("sum", None), denominator=part("count", None)
                ),
                "ratio_numerator_calendar_day": lambda: ratio(numerator=part("avg_calendar_day")),
                "ratio_denominator_calendar_day": lambda: ratio(
                    denominator=part("avg_calendar_day")
                ),
                "ratio_avg_event": lambda: ratio(numerator=part("avg_event")),
                "ratio_two_facts": lambda: ratio(
                    denominator={"fact": "session", "aggregation": "count", "window_days": 4}
                ),
                "ratio_unknown_fact": lambda: ratio(
                    denominator={"fact": "refund", "aggregation": "count", "window_days": 4}
                ),
                "ratio_value_aggregation_on_occurrence_fact": lambda: ratio(
                    denominator={"fact": "page_view", "aggregation": "sum", "window_days": 4}
                ),
                "ratio_top_level_fact": lambda: ratio(fact="purchase"),
                "ratio_missing_denominator": lambda: check(
                    shop([{k: v for k, v in metric("order_value").items() if k != "denominator"}])
                ),
                "quantile": lambda: one("revenue", type="quantile", quantile=0.5),
                "quantile_low_edge": lambda: one("revenue", type="quantile", quantile=0.0),
                "quantile_just_inside": lambda: one("revenue", type="quantile", quantile=1e-9),
                "quantile_high_edge": lambda: one("revenue", type="quantile", quantile=1.0),
                "quantile_missing": lambda: one("revenue", type="quantile"),
                "quantile_calendar_day": lambda: one(
                    "revenue", type="quantile", quantile=0.9, aggregation="avg_calendar_day"
                ),
                "total_outside_experiments": lambda: check(
                    {
                        **shop(),
                        "metrics": [
                            metric("revenue"),
                            {
                                "name": "gmv",
                                "type": "total",
                                "fact": "purchase",
                                "aggregation": "sum",
                            },
                        ],
                    }
                ),
                "total_with_window": lambda: check(
                    {
                        **shop(),
                        "metrics": [
                            metric("revenue"),
                            {
                                "name": "gmv",
                                "type": "total",
                                "fact": "purchase",
                                "aggregation": "sum",
                                "window_days": 7,
                            },
                        ],
                    }
                ),
                "total_calendar_day": lambda: check(
                    {
                        **shop(),
                        "metrics": [
                            metric("revenue"),
                            {
                                "name": "gmv",
                                "type": "total",
                                "fact": "purchase",
                                "aggregation": "avg_calendar_day",
                            },
                        ],
                    }
                ),
                "total_with_entity": lambda: check(
                    {
                        **shop(),
                        "metrics": [
                            metric("revenue"),
                            {
                                "name": "gmv",
                                "type": "total",
                                "fact": "purchase",
                                "aggregation": "sum",
                                "entity": "user_id",
                            },
                        ],
                    }
                ),
                "total_in_experiment": lambda: check(
                    shop(
                        [{"name": "gmv", "type": "total", "fact": "purchase", "aggregation": "sum"}]
                    )
                ),
                "active_outside_experiments": lambda: check(
                    {
                        **shop(),
                        "metrics": [
                            metric("revenue"),
                            {
                                "name": "buyers",
                                "type": "active",
                                "entity": "user_id",
                                "fact": "purchase",
                            },
                        ],
                    }
                ),
                "active_with_window": lambda: check(
                    {
                        **shop(),
                        "metrics": [
                            metric("revenue"),
                            {
                                "name": "buyers",
                                "type": "active",
                                "entity": "user_id",
                                "fact": "purchase",
                                "window_days": 7,
                            },
                        ],
                    }
                ),
                "active_in_experiment": lambda: check(
                    shop(
                        [
                            {
                                "name": "buyers",
                                "type": "active",
                                "entity": "user_id",
                                "fact": "purchase",
                            }
                        ]
                    )
                ),
                "unknown_fact": lambda: one("revenue", fact="refund"),
                "entity_differs_from_unit": lambda: one("revenue", entity="store_id"),
                "unused_metric_other_entity": lambda: check(
                    {**shop(), "metrics": [metric("revenue"), metric("orders", entity="store_id")]}
                ),
                "direction_decrease": lambda: one("revenue", preferred_direction="decrease"),
                "direction_neutral": lambda: one("revenue", preferred_direction="neutral"),
                "direction_unknown": lambda: one("revenue", preferred_direction="sideways"),
                "description": lambda: one("revenue", description="Revenue per user"),
            }
        )
    )
    return out


@call("load.metric_declarations", "what a loaded metric of each type carries, defaults included")
def load_metric_declarations() -> Any:
    declared = [
        *(metric(name) for name in (*ALL_KINDS, "minutes")),
        {"name": "counted", "entity": "user_id", "type": "mean", "fact": "purchase"},
        metric("median_revenue", type="quantile", fact="purchase", aggregation="sum", quantile=0.5),
        {"name": "gmv", "type": "total", "fact": "purchase", "aggregation": "sum"},
        {"name": "buyers", "type": "active", "entity": "user_id", "fact": "purchase"},
        {
            "name": "capped",
            "entity": "user_id",
            "type": "mean",
            "fact": "purchase",
            "aggregation": "sum",
            "window_days": 4,
            "winsorization": {"upper_value": 25.0},
        },
        {
            "name": "late",
            "entity": "user_id",
            "type": "retention",
            "fact": "session",
            "threshold_days": 2,
        },
    ]

    def inside(root: Path) -> Any:
        path = write_definitions(
            root / "definitions",
            {"shop.yaml": {**shop(ALL_KINDS), "metrics": declared}},
        )
        definitions = load_definitions(path)
        return {
            "metrics": definitions.metrics,
            "bands": {
                item.name: item.band for item in definitions.metrics if item.type == "retention"
            },
            "lookup": definitions.metric("revenue") == definitions.metrics[0],
            "lookup_unknown": definitions.metric("nope"),
        }

    return advised(lambda: in_tmp(inside))


SCHEDULES: dict[str, dict[str, Any]] = {
    "dates": {"start": "2025-01-06", "end": "2025-01-08", "observation_end": "2025-01-14"},
    "same_day": {"start": "2025-01-06", "end": "2025-01-06", "observation_end": "2025-01-06"},
    "end_before_start": {"start": "2025-01-08", "end": "2025-01-06", "observation_end": None},
    "end_before_start_same_day": {
        "start": "2025-01-06T12:00:00",
        "end": "2025-01-06T08:00:00",
        "observation_end": None,
    },
    "observation_before_end": {
        "start": "2025-01-06",
        "end": "2025-01-08",
        "observation_end": "2025-01-07",
    },
    "observation_same_day_earlier_hour": {
        "start": "2025-01-06",
        "end": "2025-01-08T18:00:00",
        "observation_end": "2025-01-08T06:00:00",
    },
    "observation_without_end": {
        "start": "2025-01-06",
        "end": None,
        "observation_end": "2025-01-14",
    },
    "running": {"start": "2025-01-06", "end": None, "observation_end": None},
    "datetimes": {
        "start": "2025-01-06T09:00:00",
        "end": "2025-01-08T17:30:00",
        "observation_end": "2025-01-14T00:00:00",
    },
    "all_aware": {
        "start": "2025-01-06T00:00:00Z",
        "end": "2025-01-08T00:00:00+00:00",
        "observation_end": "2025-01-14T00:00:00-05:00",
    },
    "aware_start_naive_end": {
        "start": "2025-01-06T00:00:00Z",
        "end": "2025-01-08",
        "observation_end": None,
    },
    "naive_start_aware_observation": {
        "start": "2025-01-06",
        "end": "2025-01-08",
        "observation_end": "2025-01-14T00:00:00Z",
    },
    "start_number": {"start": 20250106, "end": None, "observation_end": None},
    "start_epoch_float": {"start": 1736121600.0, "end": None, "observation_end": None},
    "start_true": {"start": True, "end": None, "observation_end": None},
    "start_text": {"start": "next monday", "end": None, "observation_end": None},
    "start_numeric_text": {"start": "20250106", "end": None, "observation_end": None},
    "end_number": {"start": "2025-01-06", "end": 20250108, "observation_end": None},
}


def scheduled(schedule: Mapping[str, Any], **experiment: Any) -> dict[str, Any]:
    """The shop definitions with the three window edges replaced; ``None`` omits an edge."""
    declared = {key: value for key, value in schedule.items() if value is not None}
    return shop(drop=("start", "end", "observation_end"), experiment={**declared, **experiment})


def window_edges(definition: Mapping[str, Any]) -> Any:
    """The declared edges of the first experiment and the days they resolve to."""

    def inside(root: Path) -> Any:
        loaded_ = load_definitions(write_definitions(root / "d", {"shop.yaml": definition}))
        item = loaded_.experiments[0]
        return {
            "start": item.start,
            "end": item.end,
            "observation_end": item.observation_end,
            "day_boundary": item.day_boundary,
            "day_boundary_offset": item.day_boundary_offset,
            "start_day": item.start_day,
            "end_day": item.end_day,
            "observation_horizon": item.observation_horizon,
            "observation_horizon_day": item.observation_horizon_day,
        }

    return in_tmp(inside)


@call("load.schedules", "window edges: dates, datetimes, zones, order, and what is not a date")
def load_schedules() -> Any:
    return each(
        {
            name: (lambda s=schedule: window_edges(scheduled(s)))
            for name, schedule in SCHEDULES.items()
        }
    )


DAY_BOUNDARIES = (
    "UTC",
    "UTC+00:00",
    "UTC-05:00",
    "UTC+05:30",
    "UTC+05:45",
    "UTC+12:00",
    "UTC+14:00",
    "UTC-14:00",
    "UTC+14:15",
    "UTC-14:15",
    "UTC+05:20",
    "UTC+5:00",
    "UTC-0500",
    "utc",
    "America/New_York",
    "EST",
    "+05:00",
    "",
)


@call("load.day_boundary", "the day boundary: grammar, both ends of its range, and inheritance")
def load_day_boundary() -> Any:
    out = each(
        {
            f"experiment:{value or 'empty'}": (
                lambda v=value: window_edges(shop(experiment={"day_boundary": v}))
            )
            for value in DAY_BOUNDARIES
        }
    )
    out.update(
        each(
            {
                "top_level_inherited": lambda: window_edges(shop(day_boundary="UTC-05:00")),
                "top_level_invalid": lambda: window_edges(shop(day_boundary="Europe/Paris")),
                "experiment_overrides_top_level": lambda: window_edges(
                    shop(day_boundary="UTC-05:00", experiment={"day_boundary": "UTC+09:00"})
                ),
                "experiment_declares_utc_under_other_default": lambda: window_edges(
                    shop(day_boundary="UTC-05:00", experiment={"day_boundary": "UTC"})
                ),
                "number": lambda: window_edges(shop(experiment={"day_boundary": 5})),
                "null": lambda: window_edges(shop(experiment={"day_boundary": None})),
                # The reference page's table: four spellings of ``start`` at UTC-05:00.
                **{
                    f"documented_start:{start}": (
                        lambda s=start: window_edges(
                            scheduled(
                                {"start": s, "end": None, "observation_end": None},
                                day_boundary="UTC-05:00",
                            )
                        )
                    )
                    for start in (
                        "2025-01-15",
                        "2025-01-15T00:00:00-05:00",
                        "2025-01-15T05:00:00Z",
                        "2025-01-15T00:00:00Z",
                    )
                },
                "aware_edges_cross_the_boundary": lambda: window_edges(
                    scheduled(
                        {
                            "start": "2025-01-06T02:00:00Z",
                            "end": "2025-01-08T02:00:00Z",
                            "observation_end": "2025-01-14T02:00:00Z",
                        },
                        day_boundary="UTC-05:00",
                    )
                ),
                "end_before_start_only_at_the_boundary": lambda: window_edges(
                    scheduled(
                        {
                            "start": "2025-01-06T23:00:00Z",
                            "end": "2025-01-06T01:00:00-11:00",
                            "observation_end": None,
                        },
                        day_boundary="UTC+12:00",
                    )
                ),
            }
        )
    )
    return out


@call("load.experiments", "experiment fields: grain, pre-period, plan roles and references")
def load_experiments() -> Any:
    def exp(metrics: Sequence[Any] = ("revenue",), **experiment: Any) -> Any:
        return check(shop(metrics, experiment=experiment))

    return each(
        {
            "description": lambda: exp(description="A redesign"),
            "unknown_exposure": lambda: exp(exposure="nobody"),
            "unknown_exposure_no_exposures": lambda: check({**shop(), "exposures": []}),
            "unknown_metric": lambda: check(shop(plan={"primary": "missing"})),
            "unknown_metric_no_metrics": lambda: check({**shop(), "metrics": []}),
            "unknown_guardrail": lambda: check(
                shop(plan={"primary": "revenue", "guardrails": ["missing"]})
            ),
            "roles": lambda: check(
                shop(
                    ALL_KINDS,
                    plan={
                        "primary": "revenue",
                        "secondaries": ["orders", "purchased"],
                        "guardrails": ["returned", "order_value"],
                    },
                )
            ),
            "primary_list": lambda: check(shop(ALL_KINDS, plan={"primary": ["revenue", "orders"]})),
            "only_secondaries": lambda: check(shop(plan={"secondaries": ["revenue"]})),
            "only_guardrails": lambda: check(shop(plan={"guardrails": ["revenue"]})),
            "empty_plan": lambda: check(shop(plan={})),
            "metric_in_two_roles": lambda: check(
                shop(plan={"primary": "revenue", "secondaries": ["revenue"]})
            ),
            "metric_twice_in_a_role": lambda: check(
                shop(plan={"secondaries": ["revenue", "revenue"]})
            ),
            "declared_metric_not_in_plan": lambda: check(
                shop(("revenue", "orders"), plan={"primary": "revenue"})
            ),
            "binding_entry": lambda: check(
                shop(
                    ("revenue", "orders"),
                    plan={
                        "secondaries": [
                            {"metric": "revenue", "decision_method": {"name": "unadjusted"}},
                            "orders",
                        ]
                    },
                )
            ),
            "alpha_low_edge": lambda: check(shop(plan={"primary": "revenue", "alpha": 0.0})),
            "alpha_just_inside": lambda: check(shop(plan={"primary": "revenue", "alpha": 1e-12})),
            "alpha_typical": lambda: check(shop(plan={"primary": "revenue", "alpha": 0.1})),
            "alpha_high_edge": lambda: check(shop(plan={"primary": "revenue", "alpha": 1.0})),
            "q_low_edge": lambda: check(shop(plan={"secondaries": ["revenue"], "q": 0.0})),
            "q_typical": lambda: check(shop(plan={"secondaries": ["revenue"], "q": 0.2})),
            "q_high_edge": lambda: check(shop(plan={"secondaries": ["revenue"], "q": 1.0})),
            "pre_periods_zero": lambda: exp(n_pre_periods=0),
            "pre_periods_typical": lambda: exp(n_pre_periods=14),
            "pre_periods_negative": lambda: exp(n_pre_periods=-1),
            "pre_periods_true": lambda: exp(n_pre_periods=True),
            "pre_periods_fraction": lambda: exp(n_pre_periods=1.5),
            "cluster": lambda: exp(cluster="store_id"),
            "cluster_same_as_unit": lambda: exp(cluster="user_id"),
            "cluster_with_breakouts": lambda: exp(
                cluster="store_id", breakouts=[{"property": "country"}]
            ),
            "cluster_intervention_grain": lambda: exp(
                cluster="store_id", intervention_grain="cluster"
            ),
            "intervention_grain_without_cluster": lambda: exp(intervention_grain="cluster"),
            "intervention_grain_unknown": lambda: exp(intervention_grain="store"),
            "trigger": lambda: check(
                {
                    **shop(experiment={"trigger": "bought"}),
                    "exposures": [*shop()["exposures"], {"name": "bought", "fact": "purchase"}],
                }
            ),
            "trigger_unknown": lambda: exp(trigger="nobody"),
            "trigger_is_exposure": lambda: exp(trigger="enrolled"),
            "allocation": lambda: exp(allocation={"control": 0.5, "treatment": 0.5}),
            "allocation_not_summing": lambda: exp(allocation={"control": 0.5, "treatment": 0.4}),
            "allocation_without_control": lambda: exp(allocation={"a": 0.5, "b": 0.5}),
            "two_experiments_one_catalogue": lambda: check(
                {
                    **shop(("revenue", "orders")),
                    "experiments": [
                        shop(("revenue",))["experiments"][0],
                        {**shop(("orders",))["experiments"][0], "name": "second"},
                    ],
                }
            ),
        }
    )


@call("load.breakouts", "declared breakouts: source resolution, property timing and type")
def load_breakouts() -> Any:
    def broken(*breakouts: Mapping[str, Any], **parts: Any) -> Any:
        return check(shop(experiment={"breakouts": list(breakouts)}, **parts))

    event_time = [{"name": "country", "column": "country"}]
    pre = [{"name": "country", "column": "country", "as_of": "pre_exposure"}]
    return each(
        {
            "static": lambda: broken({"property": "country"}),
            "pre_exposure": lambda: broken({"property": "country"}, source={"properties": pre}),
            "event_time": lambda: broken(
                {"property": "country"}, source={"properties": event_time}
            ),
            "int": lambda: broken({"property": "tier"}),
            "bool": lambda: broken({"property": "is_new"}),
            "float": lambda: broken({"property": "score"}),
            "date": lambda: broken({"property": "signup"}),
            "two": lambda: broken({"property": "country"}, {"property": "tier"}),
            "duplicate": lambda: broken({"property": "country"}, {"property": "country"}),
            "duplicate_named_and_inferred": lambda: broken(
                {"property": "country"}, {"property": "country", "source": "events"}
            ),
            "named_source": lambda: broken({"property": "country", "source": "events"}),
            "unknown_source": lambda: broken({"property": "country", "source": "nowhere"}),
            "unknown_property": lambda: broken({"property": "colour"}),
            "property_not_on_named_source": lambda: check(
                {
                    **two_sources(),
                    "experiments": [
                        {
                            **shop()["experiments"][0],
                            "breakouts": [{"property": "country", "source": "more_events"}],
                        }
                    ],
                }
            ),
            "ambiguous_source": lambda: check(
                {
                    **two_sources(properties=[PROPERTIES[0]]),
                    "experiments": [
                        {**shop()["experiments"][0], "breakouts": [{"property": "country"}]}
                    ],
                }
            ),
            "named_among_two_but_metric_source_lacks_it": lambda: check(
                {
                    **two_sources(properties=[{**PROPERTIES[0], "name": "market"}]),
                    "experiments": [
                        {
                            **shop()["experiments"][0],
                            "breakouts": [{"property": "market", "source": "more_events"}],
                        }
                    ],
                }
            ),
            "skip_missing": lambda: check(
                {
                    **two_sources(properties=[{**PROPERTIES[0], "name": "market"}]),
                    "experiments": [
                        {
                            **shop()["experiments"][0],
                            "breakouts": [
                                {
                                    "property": "market",
                                    "source": "more_events",
                                    "skip_missing": True,
                                }
                            ],
                        }
                    ],
                }
            ),
            "source_without_the_unit": lambda: check(
                {
                    **two_sources(
                        entities=["store_id"], properties=[{**PROPERTIES[0], "name": "market"}]
                    ),
                    "experiments": [
                        {
                            **shop()["experiments"][0],
                            "breakouts": [{"property": "market", "source": "more_events"}],
                        }
                    ],
                }
            ),
            "from_dim": lambda: check(
                with_dims(DIM_USERS, experiment={"breakouts": [{"property": "region"}]})
            ),
            "from_versioned_dim": lambda: check(
                with_dims(DIM_PLANS, experiment={"breakouts": [{"property": "plan"}]})
            ),
            "factor": lambda: check(shop(experiment={"factors": [{"property": "country"}]})),
            "factor_duplicate": lambda: check(
                shop(experiment={"factors": [{"property": "country"}, {"property": "country"}]})
            ),
            "factor_event_time": lambda: check(
                shop(
                    experiment={"factors": [{"property": "country"}]},
                    source={"properties": event_time},
                )
            ),
            "factor_float": lambda: check(shop(experiment={"factors": [{"property": "score"}]})),
        }
    )


@call("load.several_errors", "one refusal carries every inconsistency, each with its file")
def load_several_errors() -> Any:
    broken = shop(
        [metric("revenue", fact="refund"), metric("orders", entity="store_id")],
        plan={"primary": "revenue", "secondaries": ["orders", "missing"]},
        exposure={"fact": "impression"},
        experiment={"trigger": "nobody", "breakouts": [{"property": "colour"}]},
    )
    return each(
        {
            "one_file": lambda: check(broken),
            "split_files": lambda: check_files(split(broken)),
            "single_split_file_alone": lambda: check_files(split(broken), target="metrics.yaml"),
            "model_validate": lambda: Definitions.model_validate(broken),
        }
    )


@call("load.advice", "advice at load: a mean or conversion without a declared window")
def load_advice() -> Any:
    def advice(*metrics: Mapping[str, Any]) -> Any:
        return advised(lambda: check(shop(list(metrics))))

    no_window = {k: v for k, v in metric("revenue").items() if k != "window_days"}
    conversion = {k: v for k, v in metric("purchased").items() if k != "window_days"}
    return {
        "mean_without_window": advice(no_window),
        "mean_with_null_window": advice(metric("revenue", window_days=None)),
        "mean_with_window": advice(metric("revenue")),
        "conversion_without_window": advice(conversion),
        "retention": advice(metric("returned")),
        "ratio_without_windows": advice(
            metric(
                "order_value",
                numerator={"fact": "purchase", "aggregation": "sum"},
                denominator={"fact": "purchase", "aggregation": "count"},
            )
        ),
        "quantile_without_window": advice({**no_window, "type": "quantile", "quantile": 0.5}),
        "unused_metric_without_window": advised(
            lambda: check(
                {**shop(), "metrics": [metric("revenue"), {**no_window, "name": "spare"}]}
            )
        ),
        "model_validate_does_not_advise": advised(
            lambda: Definitions.model_validate(shop([no_window])).metrics[0].window_days
        ),
    }


# --------------------------------------------------------------------------------------
# The public models used directly
# --------------------------------------------------------------------------------------


@call("models.window_edges_example", "the reference page's ExperimentDefinition example as written")
def models_window_edges_example() -> Any:
    definition = ExperimentDefinition.model_validate(
        {
            "name": "demo",
            "exposure": "enrolled",
            "unit": "user_id",
            "start": "2025-01-15T00:00:00Z",
            "end": "2025-01-20T00:00:00Z",
            "control_group": "control",
            "day_boundary": "UTC-05:00",
            "plan": {"primary": "conversion"},
        }
    )
    return {
        "start_day": definition.start_day,
        "start_day_is_documented": definition.start_day == date(2025, 1, 14),
        "end_day": definition.end_day,
        "observation_horizon_day": definition.observation_horizon_day,
        "metric_names": definition.metric_names,
        "guardrail_names": definition.guardrail_names,
        "definition": definition,
        "repr_name": repr(definition).split("(")[0],
    }


@call("models.definitions", "Definitions built in Python: lookups, and the same checks as a load")
def models_definitions() -> Any:
    declared = with_dims(DIM_USERS, DIM_PLANS, metrics=ALL_KINDS)
    definitions = Definitions.model_validate(declared)
    source = definitions.fact_sources[0]
    return each(
        {
            "equals_loaded": lambda: in_tmp(
                lambda root: (
                    load_definitions(write_definitions(root / "d", {"shop.yaml": declared}))
                    == definitions
                )
            ),
            "experiment": lambda: definitions.experiment("shop") == definitions.experiments[0],
            "experiment_unknown": lambda: definitions.experiment("nope"),
            "metric": lambda: definitions.metric("order_value").type,
            "metric_unknown": lambda: definitions.metric("nope"),
            "fact_source_for_source": lambda: definitions.fact_source_for("events").name,
            "fact_source_for_fact": lambda: definitions.fact_source_for("purchase").name,
            "fact_source_for_property": lambda: definitions.fact_source_for("country").name,
            "fact_source_for_dim_property": lambda: definitions.fact_source_for("plan").name,
            "fact_source_for_unknown": lambda: definitions.fact_source_for("nope"),
            "properties_of": lambda: [
                (item.name, item.dtype, item.as_of) for item in definitions.properties_of(source)
            ],
            "frozen": lambda: setattr(definitions, "dialect", "postgres"),
            "duplicate_dim_source": lambda: Definitions.model_validate(
                {**declared, "dim_sources": [DIM_USERS, DIM_USERS]}
            ),
            "duplicate_fact_source": lambda: Definitions.model_validate(
                {**declared, "fact_sources": declared["fact_sources"] * 2}
            ),
            "duplicate_metric": lambda: Definitions.model_validate(
                {**declared, "metrics": [metric("revenue"), metric("revenue")]}
            ),
            "duplicate_exposure": lambda: Definitions.model_validate(
                {**declared, "exposures": declared["exposures"] * 2}
            ),
            "duplicate_experiment": lambda: Definitions.model_validate(
                {**declared, "experiments": declared["experiments"] * 2}
            ),
            "duplicate_fact_name": lambda: Definitions.model_validate(
                two_sources(facts=[{"name": "purchase", "column": "revenue"}])
            ),
            "duplicate_property": lambda: Definitions.model_validate(
                shop(source={"properties": [PROPERTIES[0], PROPERTIES[0]]})
            ),
            "sql_is_not_checked": lambda: (
                Definitions.model_validate(shop(source={"sql": "DELETE FROM events"}))
                .fact_sources[0]
                .sql
            ),
            "blank_sql": lambda: Definitions.model_validate(shop(source={"sql": " "})),
            "unknown_field": lambda: Definitions.model_validate(shop(surprise=1)),
            "empty": lambda: Definitions(),
            "metric_union_types": lambda: sorted(
                item.__name__ for item in increment.Metric.__args__[0].__args__
            ),
        }
    )


# --------------------------------------------------------------------------------------
# Binding: from_definitions, its options, the catalog and the offline reader
# --------------------------------------------------------------------------------------


def two_experiments() -> dict[str, Any]:
    """The shop definitions with a second experiment over the same events."""
    definition = shop(("revenue", "orders"), plan={"primary": "revenue"})
    definition["experiments"].append(
        {**definition["experiments"][0], "name": "second", "plan": {"primary": "orders"}}
    )
    return definition


def two_experiment_tables() -> dict[str, Any]:
    """Events of both experiments: the same users, keyed to ``shop`` and to ``second``."""
    return {"events": events(shop_rows() + shop_rows(8, experiment="second", loaded_through=None))}


def binds(
    files: Mapping[str, Any],
    tables: Mapping[str, Any] | None = None,
    *,
    reads: bool = True,
    **binding: Any,
) -> Any:
    """What binding gives: the experiment's identity, and whether a run then works."""

    def body(experiment: Any, reader: Any, _con: Any, _path: Path) -> Any:
        out = {
            "experiment_id": experiment.experiment_id,
            "metrics": [item.name for item in workflows.metrics(experiment, reader)],
        }
        if reads:
            out["run"] = attempt(
                lambda: [
                    (row.metric, row.group_id, row.n_control, row.n_treat)
                    for row in run(experiment, reader).readout()
                ]
            )
        return out

    return bound(files, shop_tables() if tables is None else tables, body, **binding)


@call("bind.experiment_name", "choosing the experiment: named, the only one, missing or unknown")
def bind_experiment_name() -> Any:
    one = {"shop.yaml": shop()}
    two = {"shop.yaml": two_experiments()}
    return each(
        {
            "named": lambda: binds(one, experiment_name="shop"),
            "only_one_declared": lambda: binds(one),
            "none_of_two": lambda: binds(two),
            "second_of_two": lambda: binds(two, two_experiment_tables(), experiment_name="second"),
            "first_of_two": lambda: binds(two, two_experiment_tables(), experiment_name="shop"),
            "second_without_its_rows": lambda: binds(two, experiment_name="second"),
            "unknown": lambda: binds(two, experiment_name="third"),
            "unknown_single": lambda: binds(one, experiment_name="Shop"),
            "no_experiments": lambda: binds({"shop.yaml": {**shop(), "experiments": []}}),
            "no_experiments_named": lambda: binds(
                {"shop.yaml": {**shop(), "experiments": []}}, experiment_name="shop"
            ),
            "name_number": lambda: binds(one, experiment_name=7),
        }
    )


def mixed_rows() -> list[dict[str, Any]]:
    """The shop events with units 3 and 7 also seen in control and unit 5 also seen with no arm."""
    rows = shop_rows()
    extra = []
    for row in rows:
        if row["event"] == "page_view" and row["user_id"] in ("u03", "u05", "u07"):
            extra.append(
                {
                    **row,
                    "ts": row["ts"] + timedelta(hours=2),
                    "group_id": None if row["user_id"] == "u05" else "control",
                }
            )
    return rows + extra


@call("bind.on_mixed_assignment", "units seen in two arms or with no arm, under each policy")
def bind_on_mixed_assignment() -> Any:
    files = {"shop.yaml": shop(("revenue", "purchased"))}
    mixed = {"events": events(mixed_rows())}

    def under(policy: Any, tables: Mapping[str, Any]) -> Any:
        return advised(
            lambda: study(files, tables, binding={"on_mixed_assignment": policy}, sql=())
        )

    out = {f"mixed:{policy}": under(policy, mixed) for policy in ("error", "warn", "exclude")}
    out.update({f"clean:{policy}": under(policy, shop_tables()) for policy in ("warn", "exclude")})
    out["mixed:default"] = advised(lambda: study(files, mixed, sql=()))
    out["unknown_policy"] = under("ignore", mixed)
    out["policy_none"] = under(None, mixed)
    return out


@call("bind.store", "the store policy: its three values, what each materializes, and others")
def bind_store() -> Any:
    files = {"shop.yaml": shop(("revenue", "purchased"))}

    def under(policy: Any) -> Any:
        def body(experiment: Any, reader: Any, con: Any, _path: Path) -> Any:
            out: dict[str, Any] = {"tables_at_bind": temp_roles(con.list_tables())}
            out["materialize"] = attempt(lambda: workflows.materialize(experiment, reader))
            out["tables_after_materialize"] = temp_roles(con.list_tables())
            out["rows"] = attempt(
                lambda: [
                    (row.metric, row.group_id, row.n_control, row.mean_control, row.mean_treat)
                    for row in run(experiment, reader).readout()
                ]
            )
            out["tables_after_run"] = temp_roles(con.list_tables())
            out["materialize_again"] = attempt(lambda: workflows.materialize(experiment, reader))
            out["tables_after_second"] = temp_roles(con.list_tables())
            reader.close()
            out["tables_after_close"] = temp_roles(con.list_tables())
            return out

        return bound(files, shop_tables(), body, store=policy)

    def long_names() -> Any:
        """Metric names long enough that a TEMP table name passes 63 bytes and is hashed."""
        name = "revenue_" + "x" * 60

        def body(experiment: Any, reader: Any, con: Any, _path: Path) -> Any:
            workflows.materialize(experiment, reader)
            return {
                "tables": temp_roles(con.list_tables()),
                "rows": attempt(lambda: first_rows(experiment, reader)),
            }

        return bound({"shop.yaml": shop([metric(name, **METRICS["revenue"])])}, shop_tables(), body)

    out = {str(policy): under(policy) for policy in ("auto", "always", "none", "sometimes", None)}
    out["long_metric_name"] = long_names()
    return out


@call("bind.snapshot_evidence", "the snapshot evidence a bind can carry: what it accepts")
def bind_snapshot_evidence() -> Any:
    aware = datetime(2025, 1, 31, 12, tzinfo=UTC)
    naive = datetime(2025, 1, 31, 12)
    return each(
        {
            "aware": lambda: SourceSnapshotEvidence(
                observation_cutoff_ts=aware, complete_through_by_feed={"events": aware}
            ),
            "other_zone_is_normalised": lambda: SourceSnapshotEvidence(
                observation_cutoff_ts=datetime.fromisoformat("2025-01-31T07:00:00-05:00"),
                complete_through_by_feed={"events": None},
            ),
            "no_feeds": lambda: SourceSnapshotEvidence(observation_cutoff_ts=aware),
            "naive_cutoff": lambda: SourceSnapshotEvidence(observation_cutoff_ts=naive),
            "naive_watermark": lambda: SourceSnapshotEvidence(
                observation_cutoff_ts=aware, complete_through_by_feed={"events": naive}
            ),
            "empty_feed_name": lambda: SourceSnapshotEvidence(
                observation_cutoff_ts=aware, complete_through_by_feed={"": aware}
            ),
            "feed_name_number": lambda: SourceSnapshotEvidence(
                observation_cutoff_ts=aware, complete_through_by_feed={7: aware}
            ),
            "cutoff_before_the_data": lambda: binds(
                {"shop.yaml": shop(("revenue",))},
                source_snapshot_evidence=SourceSnapshotEvidence(
                    observation_cutoff_ts=datetime(2025, 1, 7, 12, tzinfo=UTC),
                    complete_through_by_feed={"events": datetime(2025, 1, 7, 12, tzinfo=UTC)},
                ),
            ),
        }
    )


@call("bind.arguments", "from_definitions given a path, connection or backend of the wrong kind")
def bind_arguments() -> Any:
    files = {"shop.yaml": shop()}

    def given(make: Callable[[Path, Any], Any]) -> Any:
        def inside(root: Path) -> Any:
            path = write_definitions(root / "definitions", files)
            con = warehouse(shop_tables())
            try:
                experiment, reader = make(path, con)
                with reader:
                    return [
                        (row.metric, row.group_id, row.n_control)
                        for row in run(experiment, reader).readout()
                    ]
            finally:
                con.disconnect()

        return in_tmp(inside)

    return each(
        {
            "path_object": lambda: given(lambda path, con: from_definitions(path, con)),
            "path_string": lambda: given(lambda path, con: from_definitions(str(path), con)),
            "single_file": lambda: given(
                lambda path, con: from_definitions(path / "shop.yaml", con)
            ),
            "missing_path": lambda: given(lambda path, con: from_definitions(path / "nope", con)),
            "path_number": lambda: given(lambda path, con: from_definitions(5, con)),
            "path_none": lambda: given(lambda path, con: from_definitions(None, con)),
            "connection_text": lambda: given(lambda path, con: from_definitions(path, "duckdb://")),
            "connection_raw_duckdb": lambda: given(
                lambda path, con: from_definitions(path, con.con)
            ),
            "connection_positional_keyword": lambda: given(
                lambda path, con: from_definitions(definitions_path=path, con=con)
            ),
            "backend_named": lambda: given(
                lambda path, con: from_definitions(path, con, backend="duckdb")
            ),
            "backend_other_dialect": lambda: given(
                lambda path, con: from_definitions(path, con, backend="postgres")
            ),
            "backend_unknown": lambda: given(
                lambda path, con: from_definitions(path, con, backend="klingon")
            ),
            "backend_number": lambda: given(
                lambda path, con: from_definitions(path, con, backend=5)
            ),
            "invalid_definitions": lambda: in_tmp(
                lambda root: from_definitions(
                    write_definitions(
                        root / "d", {"shop.yaml": shop(experiment={"exposure": "x"})}
                    ),
                    warehouse({}),
                )
            ),
        }
    )


@call("bind.source_columns", "source SQL that does not resolve or lacks a declared column")
def bind_source_columns() -> Any:
    def sourced(sql: str, **parts: Any) -> Any:
        return binds(
            {"shop.yaml": shop(source={"sql": sql, **dict(parts.pop("source", {}))}, **parts)}
        )

    keep = "user_id, experiment_id, group_id, ts, event, revenue, duration"
    properties = "country, tier, score, is_new, signup"
    return each(
        {
            "complete": lambda: sourced(f"SELECT {keep}, {properties} FROM events"),
            "unknown_table": lambda: sourced("SELECT * FROM nowhere"),
            "unknown_column_in_sql": lambda: sourced("SELECT *, colour FROM events"),
            "unknown_function": lambda: sourced("SELECT *, frobnicate(ts) AS f FROM events"),
            "no_event_column": lambda: sourced(
                f"SELECT {keep.replace(' event,', '')}, {properties} FROM events"
            ),
            "no_timestamp_column": lambda: sourced(
                f"SELECT {keep.replace(' ts,', '')}, {properties} FROM events"
            ),
            "no_entity_column": lambda: sourced(
                f"SELECT {keep.replace('user_id, ', '')}, {properties} FROM events"
            ),
            "no_value_column": lambda: sourced(
                f"SELECT {keep.replace(', revenue', '')}, {properties} FROM events"
            ),
            "no_unused_value_column": lambda: sourced(
                f"SELECT {keep.replace(', duration', '')}, {properties} FROM events"
            ),
            "no_property_column": lambda: sourced(
                f"SELECT {keep}, {properties.replace('tier, ', '')} FROM events"
            ),
            "two_columns_missing": lambda: sourced(
                f"SELECT {keep.replace(', revenue', '')}, {properties.replace('tier, ', '')} FROM events"
            ),
            "no_group_column": lambda: sourced(
                f"SELECT {keep.replace(' group_id,', '')}, {properties} FROM events"
            ),
            "no_experiment_column": lambda: sourced(
                f"SELECT {keep.replace(' experiment_id,', '')}, {properties} FROM events"
            ),
            "extra_columns": lambda: sourced("SELECT *, 1 AS spare FROM events"),
            "upper_case_columns": lambda: sourced(
                'SELECT user_id AS "USER_ID", experiment_id, group_id, ts, event, revenue, '
                f"duration, {properties} FROM events"
            ),
            "timestamp_is_text": lambda: sourced(
                f"SELECT {keep.replace(' ts,', ' CAST(ts AS VARCHAR) AS ts,')}, {properties} "
                "FROM events"
            ),
            "timestamp_is_date": lambda: sourced(
                f"SELECT {keep.replace(' ts,', ' CAST(ts AS DATE) AS ts,')}, {properties} FROM events"
            ),
            "value_is_text": lambda: sourced(
                f"SELECT {keep.replace(', revenue', ', CAST(revenue AS VARCHAR) AS revenue')}, "
                f"{properties} FROM events"
            ),
            "property_only_source_without_event": lambda: binds(
                {
                    "shop.yaml": {
                        **shop(),
                        "fact_sources": [
                            *shop()["fact_sources"],
                            {
                                "name": "profiles",
                                "sql": "SELECT user_id, ts, country AS segment FROM events",
                                "timestamp_column": "ts",
                                "entities": ["user_id"],
                                "facts": [],
                                "properties": [
                                    {"name": "segment", "column": "segment", "as_of": "static"}
                                ],
                            },
                        ],
                    }
                }
            ),
            "second_source_unresolved_but_unused": lambda: binds(
                {"shop.yaml": two_sources(sql="SELECT * FROM nowhere")}
            ),
            # Accepted at load; the query layer finds what the rename onto unit_id or event loses.
            "property_reads_the_unit_column": lambda: binds(
                {"shop.yaml": shop(source={"properties": [{"name": "who", "column": "user_id"}]})}
            ),
            "property_reads_the_event_column": lambda: binds(
                {"shop.yaml": shop(source={"properties": [{"name": "kind", "column": "event"}]})}
            ),
            "property_reads_the_experiment_key": lambda: binds(
                {
                    "shop.yaml": shop(
                        source={"properties": [{"name": "study", "column": "experiment_id"}]}
                    )
                }
            ),
            "second_source_unresolved_and_used": lambda: binds(
                {
                    "shop.yaml": {
                        **two_sources(sql="SELECT * FROM nowhere"),
                        "metrics": [
                            metric("revenue"),
                            {
                                "name": "others",
                                "entity": "user_id",
                                "type": "conversion",
                                "fact": "other_view",
                                "window_days": 4,
                            },
                        ],
                        "experiments": [
                            {**shop()["experiments"][0], "plan": {"primary": ["revenue", "others"]}}
                        ],
                    }
                }
            ),
        }
    )


@call("bind.undeclared_dialect", "no declared dialect: SQL is checked again for the connection")
def bind_undeclared_dialect() -> Any:
    def undeclared(sql: str) -> Any:
        definition = shop(source={"sql": sql})
        del definition["dialect"]
        return advised(lambda: binds({"shop.yaml": definition}))

    def all_kinds_of_sql() -> Any:
        definition = with_dims(
            DIM_USERS,
            exposure={"fact": None, "sql": SQL_EXPOSURE.format(extra="", where="")},
        )
        del definition["dialect"]
        return binds({"shop.yaml": definition}, dim_tables(12))

    return {
        "fact_dimension_and_exposure_sql": advised(all_kinds_of_sql),
        "select": undeclared("SELECT * FROM events"),
        "duckdb_only_syntax": undeclared("SELECT * EXCLUDE (score), score FROM events"),
        "generic_only_syntax": undeclared("SELECT * FROM events LIMIT 1000000 OFFSET 0 ROWS"),
        "sleep_function": undeclared("SELECT *, pg_sleep(0) FROM events"),
        "declared_other_dialect": advised(lambda: binds({"shop.yaml": shop(dialect="postgres")})),
        "declared_other_dialect_cast": advised(
            lambda: binds(
                {
                    "shop.yaml": shop(
                        source={"sql": "SELECT e.*, revenue::numeric AS amount FROM events e"},
                        dialect="postgres",
                    )
                }
            )
        ),
    }


def catalog_summary(path: Path) -> Any:
    """What a catalog file holds, without the experiment payloads."""
    if not path.exists():
        return "absent"
    content = json.loads(path.read_text(encoding="utf-8"))
    return {
        "keys": sorted(content),
        "schema_version": content.get("schema_version"),
        "definitions_digest": content.get("definitions_digest"),
        "experiments": sorted(content.get("experiments", {})),
        "recorded_schema": {
            name: [reference.get("schema") for reference in payload.get("source_refs", [])]
            for name, payload in content.get("experiments", {}).items()
        },
    }


def listing(directory: Path) -> list[str]:
    return sorted(str(item.relative_to(directory)) for item in directory.rglob("*"))


def identity(experiment: Any) -> dict[str, Any]:
    return {
        "experiment_id": experiment.experiment_id,
        "hash": experiment.hash(),
        "analysis_spec_hash": experiment.analysis_spec_hash,
        "execution_identity_hash": experiment.execution_identity_hash,
    }


def first_rows(experiment: Any, reader: Any) -> Any:
    return [
        (row.metric, row.group_id, row.n_control, row.n_treat, row.mean_control, row.mean_treat)
        for row in run(experiment, reader).readout()
    ]


@call("catalog.locations", "where the catalog and its lock are written, by default and by path")
def catalog_locations() -> Any:
    def placed(target: str | None, *, single_file: bool = False, name: str | None = "shop") -> Any:
        def inside(root: Path) -> Any:
            directory = write_definitions(root / "definitions", {"shop.yaml": shop()})
            path = directory / "shop.yaml" if single_file else directory
            con = warehouse(shop_tables())
            options = {} if target is None else {"catalog_path": root / target}
            experiment, reader = from_definitions(path, con, experiment_name=name, **options)
            reader.close()
            catalog = (
                root / target
                if target is not None
                else (
                    directory / "shop.yaml.kernel.json"
                    if single_file
                    else directory / ".increment-kernel-catalog.json"
                )
            )
            return {
                "files": listing(root),
                "catalog": catalog_summary(catalog),
                "payload_is_the_experiment": json.loads(catalog.read_text())["experiments"]["shop"]
                == json.loads(experiment.to_json()),
                "identity": identity(experiment),
            }

        return in_tmp(inside)

    return each(
        {
            "default_beside_directory": lambda: placed(None),
            "default_beside_file": lambda: placed(None, single_file=True),
            "given_path": lambda: placed("cache/experiments.json"),
            "given_path_new_folders": lambda: placed("a/b/c/experiments.json"),
            "given_path_any_name": lambda: placed("cache/experiments"),
            "given_path_with_single_file": lambda: placed("cache/e.json", single_file=True),
            "inside_definitions_as_json": lambda: placed("definitions/cache.json"),
            "inside_definitions_as_yaml": lambda: placed("definitions/cache.yaml"),
            "inside_definitions_as_yml": lambda: placed("definitions/cache.yml"),
            "inside_definitions_under_yaml_named_folder": lambda: placed(
                "definitions/old.yaml/cache.json"
            ),
            "the_definitions_directory_itself": lambda: placed("definitions"),
            "the_definitions_file_itself": lambda: placed(
                "definitions/shop.yaml", single_file=True
            ),
            "beside_single_file_as_yaml": lambda: placed(
                "definitions/other.yaml", single_file=True
            ),
        }
    )


@call("catalog.existing_file", "a catalog path that already holds something else")
def catalog_existing_file() -> Any:
    def onto(prepare: Callable[[Path], Any], *, given: bool = True) -> Any:
        def inside(root: Path) -> Any:
            directory = write_definitions(root / "definitions", {"shop.yaml": shop()})
            catalog = (
                root / "cache" / "experiments.json"
                if given
                else directory / ".increment-kernel-catalog.json"
            )
            catalog.parent.mkdir(exist_ok=True)
            prepare(catalog)
            con = warehouse(shop_tables())
            options = {"catalog_path": catalog} if given else {}
            _, reader = from_definitions(directory, con, **options)
            reader.close()
            return catalog_summary(catalog) if catalog.is_file() else "not a file"

        return in_tmp(inside)

    older = {"schema_version": 1, "definitions_digest": "0" * 64, "experiments": {"old": {}}}
    current = {"schema_version": 2, "definitions_digest": "0" * 64, "experiments": {"old": {}}}

    def link(catalog: Path) -> None:
        (catalog.parent / "real.json").write_text("{}")
        catalog.symlink_to(catalog.parent / "real.json")

    cases: dict[str, Callable[[Path], Any]] = {
        "not_json": lambda catalog: catalog.write_text("not json"),
        "empty": lambda catalog: catalog.write_text(""),
        "json_list": lambda catalog: catalog.write_text("[]"),
        "json_other_keys": lambda catalog: catalog.write_text(json.dumps({"a": 1})),
        "json_extra_key": lambda catalog: catalog.write_text(json.dumps({**current, "more": 1})),
        "older_version": lambda catalog: catalog.write_text(json.dumps(older)),
        "current_version_other_digest": lambda catalog: catalog.write_text(json.dumps(current)),
        "future_version": lambda catalog: catalog.write_text(
            json.dumps({**current, "schema_version": 3})
        ),
        "version_true": lambda catalog: catalog.write_text(
            json.dumps({**current, "schema_version": True})
        ),
        "experiments_list": lambda catalog: catalog.write_text(
            json.dumps({**current, "experiments": []})
        ),
        "directory": lambda catalog: catalog.mkdir(),
        "symlink": link,
        "dangling_symlink": lambda catalog: catalog.symlink_to(catalog.parent / "gone.json"),
        "parent_is_a_file": lambda catalog: (
            catalog.parent.rmdir(),
            catalog.parent.write_text("x"),
        ),
        "binary": lambda catalog: catalog.write_bytes(b"\xff\xfe\x00"),
    }
    out = each({name: (lambda p=prepare: onto(p)) for name, prepare in cases.items()})
    out.update(
        each(
            {
                f"default_location:{name}": (lambda p=cases[name]: onto(p, given=False))
                for name in ("not_json", "json_other_keys", "older_version", "directory", "binary")
            }
        )
    )
    return out


@call("catalog.offline", "reopening without a connection: what it gives back and what it refuses")
def catalog_offline() -> Any:
    def reopen(
        change: Callable[[Path, Path], Any] | None = None,
        *,
        definition: Mapping[str, Any] | None = None,
        bind_names: Sequence[str] = ("shop",),
        name: str | None = "shop",
        given: bool = True,
        then: Callable[[Any, Any], Any] | None = None,
    ) -> Any:
        def inside(root: Path) -> Any:
            declared = shop() if definition is None else definition
            directory = write_definitions(root / "definitions", {"shop.yaml": declared})
            catalog = root / "cache" / "experiments.json"
            options = {"catalog_path": catalog} if given else {}
            con = warehouse(shop_tables())
            online = {}
            for bind_name in bind_names:
                experiment, reader = from_definitions(
                    directory, con, experiment_name=bind_name, **options
                )
                reader.close()
                online[bind_name] = experiment
            if change is not None:
                change(directory, catalog)
            offline, offline_reader = from_definitions(directory, experiment_name=name, **options)
            out: dict[str, Any] = {
                "experiment_id": offline.experiment_id,
                "hash_equal": offline.hash() == online[offline.experiment_id].hash(),
                "reader_closed": offline_reader.closed,
            }
            if then is not None:
                out["then"] = attempt(lambda: then(offline, offline_reader))
            return out

        return in_tmp(inside)

    def rewrite(edit: Callable[[dict[str, Any]], Any]) -> Callable[[Path, Path], None]:
        def change(_directory: Path, catalog: Path) -> None:
            content = json.loads(catalog.read_text())
            edit(content)
            catalog.write_text(json.dumps(content))

        return change

    def edit_definitions(text: Callable[[str], str]) -> Callable[[Path, Path], None]:
        def change(directory: Path, _catalog: Path) -> None:
            target = directory / "shop.yaml"
            target.write_text(text(target.read_text()))

        return change

    return each(
        {
            "given_path": lambda: reopen(),
            "default_location": lambda: reopen(given=False),
            "name_omitted_one_saved": lambda: reopen(name=None),
            "name_omitted_two_saved": lambda: reopen(
                definition=two_experiments(), bind_names=("shop", "second"), name=None
            ),
            "second_of_two_saved": lambda: reopen(
                definition=two_experiments(), bind_names=("shop", "second"), name="second"
            ),
            "declared_but_never_bound": lambda: reopen(
                definition=two_experiments(), bind_names=("shop",), name="second"
            ),
            "unknown_name": lambda: reopen(name="third"),
            "catalog_deleted": lambda: reopen(lambda _d, catalog: catalog.unlink()),
            "catalog_deleted_default_location": lambda: reopen(
                lambda directory, _c: (directory / ".increment-kernel-catalog.json").unlink(),
                given=False,
            ),
            "catalog_not_json": lambda: reopen(lambda _d, catalog: catalog.write_text("{")),
            "catalog_json_list": lambda: reopen(lambda _d, catalog: catalog.write_text("[]")),
            "catalog_older_version": lambda: reopen(
                rewrite(lambda content: content.update(schema_version=1))
            ),
            "catalog_other_digest": lambda: reopen(
                rewrite(lambda content: content.update(definitions_digest="0" * 64))
            ),
            "catalog_no_digest": lambda: reopen(
                rewrite(lambda content: content.pop("definitions_digest"))
            ),
            "catalog_experiments_list": lambda: reopen(
                rewrite(lambda content: content.update(experiments=[]))
            ),
            "catalog_payload_not_mapping": lambda: reopen(
                rewrite(lambda content: content["experiments"].update(shop="text"))
            ),
            "catalog_payload_edited": lambda: reopen(
                rewrite(lambda content: content["experiments"]["shop"].update(experiment_id="x"))
            ),
            "catalog_payload_emptied": lambda: reopen(
                rewrite(lambda content: content["experiments"].update(shop={}))
            ),
            "definitions_comment_added": lambda: reopen(
                edit_definitions(lambda text: "# reviewed\n" + text)
            ),
            "definitions_reformatted": lambda: reopen(
                edit_definitions(lambda text: yaml.safe_dump(yaml.safe_load(text), sort_keys=True))
            ),
            "definitions_window_changed": lambda: reopen(
                edit_definitions(lambda text: text.replace("window_days: 4", "window_days: 5"))
            ),
            "definitions_description_added": lambda: reopen(
                edit_definitions(
                    lambda text: text.replace("name: shop", "name: shop\n  description: d")
                )
            ),
            "definitions_unused_metric_added": lambda: reopen(
                edit_definitions(
                    lambda text: text.replace(
                        "experiments:",
                        "- {name: spare, type: conversion, entity: user_id, fact: purchase,"
                        " window_days: 1}\nexperiments:",
                    )
                )
            ),
            "definitions_no_longer_load": lambda: reopen(
                edit_definitions(lambda text: text + "\nbroken: [")
            ),
            "definitions_deleted": lambda: reopen(
                lambda directory, _c: (directory / "shop.yaml").unlink()
            ),
            "definitions_file_added": lambda: reopen(
                lambda directory, _c: (directory / "more.yaml").write_text("week_start: sunday\n")
            ),
            "offline_run": lambda: reopen(then=lambda experiment, reader: run(experiment, reader)),
            "offline_metrics": lambda: reopen(
                then=lambda experiment, reader: [
                    item.name for item in workflows.metrics(experiment, reader)
                ]
            ),
            "offline_experiment_definition": lambda: reopen(
                then=lambda experiment, reader: workflows.experiment_definition(experiment, reader)
            ),
            "offline_available_metrics": lambda: reopen(
                then=lambda experiment, reader: workflows.available_metrics(experiment, reader)
            ),
            "offline_materialize": lambda: reopen(
                then=lambda experiment, reader: workflows.materialize(experiment, reader)
            ),
            "offline_panel_sql": lambda: reopen(
                then=lambda experiment, reader: query.panel_sql(experiment, reader)
            ),
            "offline_summary_sql": lambda: reopen(
                then=lambda experiment, reader: query.summary_sql(experiment, reader)
            ),
            "offline_close_then_run": lambda: reopen(
                then=lambda experiment, reader: (reader.close(), run(experiment, reader))
            ),
            "offline_experiment_metrics": lambda: reopen(
                then=lambda experiment, reader: list(experiment.metrics)
            ),
            "never_bound": lambda: in_tmp(
                lambda root: from_definitions(
                    write_definitions(root / "definitions", {"shop.yaml": shop()}),
                    experiment_name="shop",
                )
            ),
            "never_bound_given_path": lambda: in_tmp(
                lambda root: from_definitions(
                    write_definitions(root / "definitions", {"shop.yaml": shop()}),
                    experiment_name="shop",
                    catalog_path=root / "cache.json",
                )
            ),
            "missing_definitions": lambda: in_tmp(
                lambda root: from_definitions(root / "absent", experiment_name="shop")
            ),
        }
    )


@call("state.catalog_sequence", "one catalog over several binds, a run, an edit and a rebind")
def state_catalog_sequence() -> Any:
    def inside(root: Path) -> Any:
        directory = write_definitions(root / "definitions", {"shop.yaml": two_experiments()})
        catalog = directory / ".increment-kernel-catalog.json"
        con = warehouse(two_experiment_tables())
        steps: dict[str, Any] = {"0_before": catalog_summary(catalog)}
        first, first_reader = from_definitions(directory, con, experiment_name="shop")
        steps["1_bind_first"] = catalog_summary(catalog)
        second, second_reader = from_definitions(directory, con, experiment_name="second")
        steps["2_bind_second"] = catalog_summary(catalog)
        steps["3_run_first"] = attempt(lambda: first_rows(first, first_reader))
        steps["3_catalog"] = catalog_summary(catalog)
        steps["4_offline_first_equal"] = attempt(
            lambda: from_definitions(directory, experiment_name="shop")[0].hash() == first.hash()
        )
        steps["4_offline_second_equal"] = attempt(
            lambda: from_definitions(directory, experiment_name="second")[0].hash() == second.hash()
        )
        target = directory / "shop.yaml"
        original = target.read_text()
        target.write_text(original.replace("window_days: 4", "window_days: 2"))
        steps["5_edit_then_run_first"] = attempt(lambda: first_rows(first, first_reader))
        steps["5_edit_then_run_second"] = attempt(lambda: first_rows(second, second_reader))
        steps["5_edit_then_offline"] = attempt(
            lambda: from_definitions(directory, experiment_name="shop")[0].experiment_id
        )
        steps["5_catalog"] = catalog_summary(catalog)
        rebound, rebound_reader = from_definitions(directory, con, experiment_name="shop")
        steps["6_rebind_catalog"] = catalog_summary(catalog)
        steps["6_rebind_run"] = attempt(lambda: first_rows(rebound, rebound_reader))
        steps["6_rebind_identity_changed"] = rebound.hash() != first.hash()
        steps["6_offline_second"] = attempt(
            lambda: from_definitions(directory, experiment_name="second")[0].experiment_id
        )
        steps["6_stale_reader_still_refuses"] = attempt(lambda: first_rows(first, first_reader))
        target.write_text(original)
        steps["7_restored_then_stale_reader"] = attempt(lambda: first_rows(first, first_reader))
        steps["7_restored_then_rebound_reader"] = attempt(
            lambda: first_rows(rebound, rebound_reader)
        )
        steps["7_restored_then_offline"] = attempt(
            lambda: from_definitions(directory, experiment_name="shop")[0].experiment_id
        )
        steps["7_catalog"] = catalog_summary(catalog)
        for reader in (first_reader, second_reader, rebound_reader):
            reader.close()
        steps["8_files"] = listing(root)
        return steps

    return in_tmp(inside)


@call("state.reader_lifetime", "a reader over three runs, a close, and reads after the close")
def state_reader_lifetime() -> Any:
    def body(experiment: Any, reader: Any, con: Any, _path: Path) -> Any:
        steps: dict[str, Any] = {"0_closed": reader.closed}
        steps["1_run"] = attempt(lambda: first_rows(experiment, reader))
        steps["1_tables"] = temp_roles(con.list_tables())
        con.raw_sql(
            "INSERT INTO events SELECT 'u99', 's0', 'shop', 'treatment', TIMESTAMP "
            "'2025-01-06 10:00:00', event, revenue, duration, country, tier, score, is_new, "
            "signup FROM events WHERE user_id = 'u00' AND ts >= TIMESTAMP '2025-01-06'"
        )
        steps["2_run_after_new_rows"] = attempt(lambda: first_rows(experiment, reader))
        steps["2_summary_sql"] = attempt(
            lambda: executed(query.summary_sql(experiment, reader), con)
        )
        steps["3_materialize"] = attempt(lambda: workflows.materialize(experiment, reader))
        steps["3_run_after_materialize"] = attempt(lambda: first_rows(experiment, reader))
        steps["3_tables"] = temp_roles(con.list_tables())
        reader.close()
        steps["4_closed"] = reader.closed
        steps["4_tables"] = temp_roles(con.list_tables())
        steps["4_connection_still_open"] = attempt(lambda: con.table("events").count().execute())
        steps["5_run_after_close"] = attempt(lambda: first_rows(experiment, reader))
        steps["5_panel_sql_after_close"] = attempt(lambda: query.panel_sql(experiment, reader))
        steps["5_summary_sql_after_close"] = attempt(lambda: query.summary_sql(experiment, reader))
        steps["5_materialize_after_close"] = attempt(
            lambda: workflows.materialize(experiment, reader)
        )
        steps["5_metrics_after_close"] = attempt(
            lambda: [item.name for item in workflows.metrics(experiment, reader)]
        )
        steps["5_definition_after_close"] = attempt(
            lambda: workflows.experiment_definition(experiment, reader).name
        )
        steps["6_close_again"] = attempt(lambda: reader.close())
        return steps

    return bound({"shop.yaml": shop(("revenue", "purchased"))}, shop_tables(), body)


@call("state.reader_mismatch", "an experiment read through another experiment's reader")
def state_reader_mismatch() -> Any:
    def inside(root: Path) -> Any:
        directory = write_definitions(root / "definitions", {"shop.yaml": two_experiments()})
        con = warehouse(two_experiment_tables())
        first, first_reader = from_definitions(directory, con, experiment_name="shop")
        second, second_reader = from_definitions(directory, con, experiment_name="second")
        with first_reader, second_reader:
            return {
                "own_reader": attempt(lambda: first_rows(first, first_reader)),
                "other_reader": attempt(lambda: first_rows(first, second_reader)),
                "other_reader_panel_sql": attempt(lambda: query.panel_sql(first, second_reader)),
                "other_reader_metrics": attempt(
                    lambda: [item.name for item in workflows.metrics(second, first_reader)]
                ),
                "both_after": attempt(lambda: first_rows(second, second_reader)),
            }

    return in_tmp(inside)


# --------------------------------------------------------------------------------------
# The panel built in SQL: build_panel_for_metric, panel_sql, summary_sql
# --------------------------------------------------------------------------------------

SHORT = {"observation_end": "2025-01-11"}
ROWS = ("metric", "group_id", "n_control", "n_treat", "mean_control", "mean_treat", "lift")


def brief_rows(experiment: Any, reader: Any, **run_options: Any) -> Any:
    """The arm sizes, means and lift of each readout row."""
    return [
        tuple(getattr(row, name) if name != "lift" else row.lift for name in ROWS)
        for row in run(experiment, reader, **run_options).readout()
    ]


def small(
    metrics: Sequence[str | Mapping[str, Any]] = ("revenue",),
    *,
    units: int = 6,
    rows: Sequence[Mapping[str, Any]] | None = None,
    tables: Mapping[str, Any] | None = None,
    panels: Sequence[str] | None = None,
    parts: Sequence[str] = ("panel", "value_column", "as_of"),
    sql: Sequence[str] = ("summary",),
    readout: bool = False,
    binding: Mapping[str, Any] | None = None,
    then: Callable[[Any, Any, Any], Any] | None = None,
    **definition: Any,
) -> Any:
    """Six units over a short horizon: the panel of each metric, the summary and the readout rows.

    The full readout frame is left to the calls about results; here the unit-day rows are the
    subject, so only arm sizes, means and lifts are kept from the run unless ``readout``.
    """
    declared = shop(metrics, **{"experiment": SHORT, **definition})
    if "experiment" in definition:
        declared = shop(
            metrics, **{**definition, "experiment": {**SHORT, **definition["experiment"]}}
        )
    names = [m["name"] for m in declared["metrics"]] if panels is None else list(panels)
    data = (
        dict(tables)
        if tables is not None
        else {"events": events(shop_rows(units) if rows is None else rows)}
    )

    def body(experiment: Any, reader: Any, con: Any, _path: Path) -> Any:
        out: dict[str, Any] = {}
        if readout:
            out.update(read(experiment, reader, con, sql=()))
        else:
            out["rows"] = attempt(lambda: brief_rows(experiment, reader))
        if "summary" in sql:
            out["summary_sql"] = attempt(
                lambda: executed(query.summary_sql(experiment, reader), con)
            )
        if "panel" in sql:
            out["panel_sql"] = attempt(lambda: executed(query.panel_sql(experiment, reader), con))
        for name in names:
            out[f"panel:{name}"] = attempt(
                lambda n=name: panel_of(experiment, reader, n, parts=parts)
            )
        if then is not None:
            out["then"] = attempt(lambda: then(experiment, reader, con))
        return out

    return bound({"shop.yaml": declared}, data, body, **dict(binding or {}))


@call("panel.parts", "every part build_panel_for_metric returns, for a mean and for a ratio")
def panel_parts() -> Any:
    return small(("revenue", "order_value"), parts=PANEL_PARTS, sql=("summary", "panel"))


@call(
    "panel.same_rows_three_ways",
    "panel_sql, build_panel_for_metric and the run agree on one metric",
)
def panel_same_rows_three_ways() -> Any:
    def body(experiment: Any, reader: Any, con: Any, _path: Path) -> Any:
        from_sql = executed(query.panel_sql(experiment, reader), con)["revenue"]
        built = panel_of(experiment, reader, "revenue", parts=("panel",))["panel"]
        totals: dict[str, float] = {}
        for row in built["$rows"]:
            if row["day_offset"] < 4:
                totals[row["unit_id"]] = totals.get(row["unit_id"], 0.0) + float(
                    row["sum_value"].removeprefix("float:")
                )
        arms = {row["unit_id"]: row["group_id"] for row in built["$rows"]}
        means = {
            arm: sum(v for unit, v in totals.items() if arms[unit] == arm)
            / sum(1 for unit in totals if arms[unit] == arm)
            for arm in sorted(set(arms.values()))
        }
        readout = run(experiment, reader).readout().to_frame(backend="polars").row(0, named=True)
        return {
            "panel_sql_equals_built_panel": from_sql == built,
            "unit_totals_from_panel": totals,
            "arm_means_from_panel": means,
            "readout_means": (readout["mean_control"], readout["mean_treat"]),
        }

    return bound({"shop.yaml": shop(experiment=SHORT)}, {"events": events(shop_rows(6))}, body)


@call("panel.aggregations", "a mean metric under each of the seven aggregations")
def panel_aggregations() -> Any:
    metrics = [
        metric(f"m_{a}", type="mean", fact="purchase", aggregation=a, window_days=4)
        for a in AGGREGATIONS
    ]
    return small(metrics, units=12, panels=("m_sum",), readout=True)


@call(
    "panel.aggregations.sessions", "the seven aggregations on an integer fact over a longer window"
)
def panel_aggregations_sessions() -> Any:
    metrics = [
        metric(f"s_{a}", type="mean", fact="session", aggregation=a, window_days=3)
        for a in AGGREGATIONS
    ]
    return small(metrics, units=12, panels=("s_avg_calendar_day",))


@call("panel.metric_kinds", "conversion, retention by day and by band, ratio and quantile")
def panel_metric_kinds() -> Any:
    metrics = [
        metric("purchased"),
        metric("returned"),
        metric("came_back", type="retention", fact="session", threshold_days=2),
        metric("same_day", type="retention", fact="session", threshold_days=[0, 1]),
        metric("order_value"),
        metric(
            "minutes_per_session",
            type="ratio",
            numerator={"fact": "session", "aggregation": "sum", "window_days": 3},
            denominator={"fact": "session", "aggregation": "count", "window_days": 3},
        ),
    ]
    return small(metrics, units=12, readout=True)


@call("panel.quantile", "a quantile metric: served by run, refused by the SQL previews")
def panel_quantile() -> Any:
    metrics = [
        metric(
            "median_revenue",
            type="quantile",
            fact="purchase",
            aggregation="sum",
            window_days=4,
            quantile=0.5,
        ),
        metric("revenue"),
    ]
    return small(metrics, units=12, sql=("summary", "panel"), readout=True)


@call("panel.windows", "window_days from one day to past the horizon, and no window")
def panel_windows() -> Any:
    metrics = [
        metric(
            f"revenue_{label}", type="mean", fact="purchase", aggregation="sum", window_days=days
        )
        for label, days in {"1d": 1, "2d": 2, "4d": 4, "6d": 6, "30d": 30, "open": None}.items()
    ]
    return advised(lambda: small(metrics, units=12, panels=("revenue_1d", "revenue_open")))


def ev(
    user: str, arm: str | None, at: datetime | None, event: str, **values: Any
) -> dict[str, Any]:
    """One literal event row; columns not given are NULL, the experiment key is ``shop``."""
    return {
        "user_id": user,
        "store_id": None,
        "experiment_id": "shop",
        "group_id": arm,
        "ts": at,
        "event": event,
        "revenue": None,
        "duration": None,
        "country": None,
        "tier": None,
        "score": None,
        "is_new": None,
        "signup": None,
        **values,
    }


def at(day: int, hour: int = 9, minute: int = 0, second: int = 0, micro: int = 0) -> datetime:
    """An instant in January 2025."""
    return datetime(2025, 1, day, hour, minute, second, micro)


def cohort(
    exposed: Mapping[str, datetime], *, purchases: Mapping[str, Sequence[tuple[datetime, Any]]]
) -> list[dict[str, Any]]:
    """Users named ``c*`` (control) or ``t*`` (treatment), each enrolled once, and their purchases."""
    rows = []
    for user, moment in exposed.items():
        arm = "control" if user.startswith("c") else "treatment"
        rows.append(ev(user, arm, moment, "page_view"))
        for when, revenue in purchases.get(user, ()):
            rows.append(ev(user, arm, when, "purchase", revenue=revenue))
    return rows


LOADED = ev("background", None, at(31, 12), "purchase", experiment_id=None, revenue=1.0)


@call("directed.exposure_instant", "events just before, at and just after the exposure instant")
def directed_exposure_instant() -> Any:
    exposed = {name: at(6) for name in ("c1", "c2", "c3", "t1", "t2", "t3")}
    micro = timedelta(microseconds=1)
    rows = cohort(
        exposed,
        purchases={
            "c1": [(at(6), 5.0)],
            "c2": [(at(6) + micro, 7.0)],
            "c3": [(at(6) - micro, 11.0)],
            "t1": [(at(6), 13.0), (at(6) + micro, 17.0)],
            "t2": [(at(6) - micro, 19.0), (at(6, 23, 59, 59, 999999), 23.0)],
            "t3": [(at(7, 0), 29.0)],
        },
    )
    return small(
        [metric("revenue", window_days=1), metric("orders", window_days=1)],
        rows=[*rows, LOADED],
        parts=("panel", "events", "as_of"),
        experiment={"n_pre_periods": 2},
    )


@call("directed.window_last_day", "an event on the last day of a window, and on the day after")
def directed_window_last_day() -> Any:
    exposed = {"c1": at(6, 9), "c2": at(6, 23, 59), "t1": at(7, 0), "t2": at(8, 23, 59, 59)}
    rows = cohort(
        exposed,
        purchases={
            "c1": [(at(7, 23, 59, 59, 999999), 5.0), (at(8, 0), 100.0)],
            "c2": [(at(7, 23, 59, 59, 999999), 7.0), (at(8, 0), 100.0)],
            "t1": [(at(8, 23, 59, 59, 999999), 11.0), (at(9, 0), 100.0)],
            "t2": [(at(9, 23, 59, 59, 999999), 13.0), (at(10, 0), 100.0)],
        },
    )
    return small([metric("revenue", window_days=2)], rows=[*rows, LOADED], parts=("panel",))


@call(
    "directed.enrollment_window", "exposures before, at the edges of, and after the enrollment days"
)
def directed_enrollment_window() -> Any:
    exposed = {
        "c_before": at(5, 23, 59, 59, 999999),
        "c_first_instant": at(6, 0),
        "c_inside": at(7, 12),
        "t_last_instant": at(8, 23, 59, 59, 999999),
        "t_after": at(9, 0),
        "t_inside": at(6, 12),
    }
    rows = cohort(
        exposed,
        purchases={user: [(when + timedelta(hours=1), 3.0)] for user, when in exposed.items()},
    )
    # A user seen before the window and again inside it enrolls at the later, qualifying event.
    rows += [
        ev("t_twice", "treatment", at(4, 9), "page_view"),
        ev("t_twice", "treatment", at(7, 9), "page_view"),
        ev("t_twice", "treatment", at(4, 10), "purchase", revenue=50.0),
        ev("t_twice", "treatment", at(7, 10), "purchase", revenue=9.0),
        ev("c_twice", "control", at(8, 9), "page_view"),
        ev("c_twice", "control", at(9, 9), "page_view"),
        ev("c_twice", "control", at(8, 10), "purchase", revenue=4.0),
    ]
    return small([metric("revenue", window_days=1)], rows=[*rows, LOADED], parts=("panel", "spine"))


FILTERED: dict[str, dict[str, Any]] = {
    "tier_equals": {"property": "tier", "op": "equals", "values": [2]},
    "tier_not_equals": {"property": "tier", "op": "not_equals", "values": [2]},
    "tier_in": {"property": "tier", "op": "in", "values": [1, 3]},
    "tier_not_in": {"property": "tier", "op": "not_in", "values": [1, 3]},
    "tier_gt": {"property": "tier", "op": "gt", "values": [1]},
    "tier_gte": {"property": "tier", "op": "gte", "values": [2]},
    "tier_lt": {"property": "tier", "op": "lt", "values": [3]},
    "tier_lte": {"property": "tier", "op": "lte", "values": [2]},
    "tier_between": {"property": "tier", "op": "between", "values": [2, 3]},
    "country_equals": {"property": "country", "op": "equals", "values": ["US"]},
    "country_in": {"property": "country", "op": "in", "values": ["GB", "DE"]},
    "country_between": {"property": "country", "op": "between", "values": ["DE", "GB"]},
    "country_gt": {"property": "country", "op": "gt", "values": ["GB"]},
    "score_lt": {"property": "score", "op": "lt", "values": [0.5]},
    "score_between": {"property": "score", "op": "between", "values": [0.25, 1]},
    "score_equals": {"property": "score", "op": "equals", "values": [0.375]},
    "is_new_equals": {"property": "is_new", "op": "equals", "values": [True]},
    "is_new_not_equals": {"property": "is_new", "op": "not_equals", "values": [True]},
    "signup_gte": {"property": "signup", "op": "gte", "values": ["2024-12-07"]},
    "signup_between": {
        "property": "signup",
        "op": "between",
        "values": ["2024-12-03", "2024-12-06"],
    },
    "signup_equals": {"property": "signup", "op": "equals", "values": ["2024-12-05"]},
    "signup_in": {"property": "signup", "op": "in", "values": ["2024-12-05", "2024-12-08"]},
}


@call("panel.filters", "a metric filtered by each operator and each property type")
def panel_filters() -> Any:
    metrics = [
        metric(
            f"revenue_{name}",
            type="mean",
            fact="purchase",
            aggregation="sum",
            window_days=4,
            filters=[flt],
        )
        for name, flt in FILTERED.items()
    ]
    return small(metrics, units=12, panels=("revenue_tier_between",), parts=("panel", "events"))


@call("panel.filters.combined", "two filters on one metric, on a conversion and on each ratio part")
def panel_filters_combined() -> Any:
    both = [FILTERED["tier_gte"], FILTERED["country_in"]]
    metrics = [
        metric("revenue", filters=both),
        metric(
            "revenue_reversed",
            type="mean",
            fact="purchase",
            aggregation="sum",
            window_days=4,
            filters=both[::-1],
        ),
        metric("purchased", filters=[FILTERED["tier_lt"]]),
        metric("returned", filters=[FILTERED["is_new_equals"]]),
        metric(
            "order_value",
            numerator={
                "fact": "purchase",
                "aggregation": "sum",
                "window_days": 4,
                "filters": [FILTERED["tier_gte"]],
            },
            denominator={"fact": "purchase", "aggregation": "count", "window_days": 4},
        ),
        metric(
            "high_tier_share",
            type="ratio",
            numerator={
                "fact": "purchase",
                "aggregation": "count",
                "window_days": 4,
                "filters": [FILTERED["tier_gte"]],
            },
            denominator={"fact": "purchase", "aggregation": "count", "window_days": 4},
        ),
    ]
    return small(metrics, units=12, panels=("order_value",), parts=PANEL_PARTS[:5])


@call("panel.filters.exposure", "a filtered exposure: who enrolls, and from which event")
def panel_filters_exposure() -> Any:
    def filtered(flt: Mapping[str, Any]) -> Any:
        return small(
            ("revenue", "purchased"),
            units=12,
            panels=("revenue",),
            parts=("spine",),
            sql=(),
            exposure={"filters": [dict(flt)]},
        )

    return {
        name: filtered(FILTERED[name])
        for name in ("country_equals", "tier_gte", "is_new_not_equals", "signup_gte", "score_lt")
    }


@call("directed.filter_on_null_property", "filters over a property that is NULL on some rows")
def directed_filter_on_null_property() -> Any:
    exposed = {name: at(6) for name in ("c1", "c2", "c3", "t1", "t2", "t3")}
    rows = cohort(exposed, purchases={})
    tiers = {"c1": 1, "c2": None, "c3": 2, "t1": 1, "t2": None, "t3": 2}
    for user, tier in tiers.items():
        arm = "control" if user.startswith("c") else "treatment"
        rows.append(ev(user, arm, at(6, 10), "purchase", revenue=10.0, tier=tier))
        rows.append(ev(user, arm, at(6, 11), "purchase", revenue=1.0, tier=1))
    metrics = [
        metric(
            f"revenue_{name}",
            type="mean",
            fact="purchase",
            aggregation="sum",
            window_days=1,
            filters=[flt],
        )
        for name, flt in {
            "equals": {"property": "tier", "op": "equals", "values": [1]},
            "not_equals": {"property": "tier", "op": "not_equals", "values": [1]},
            "in": {"property": "tier", "op": "in", "values": [1]},
            "not_in": {"property": "tier", "op": "not_in", "values": [1]},
            "lt": {"property": "tier", "op": "lt", "values": [5]},
        }.items()
    ]
    return small(metrics, rows=[*rows, LOADED], panels=("revenue_not_equals",), parts=("events",))


def null_rows() -> list[dict[str, Any]]:
    """Six users; NULL revenue inside a window, after it, before exposure and for a stranger."""
    exposed = {name: at(6) for name in ("c1", "c2", "c3", "t1", "t2", "t3")}
    rows = cohort(
        exposed,
        purchases={user: [(at(6, 10), 10.0 + i)] for i, user in enumerate(exposed)},
    )
    return [*rows, LOADED]


NULL_PLACES: dict[str, dict[str, Any]] = {
    "none": {},
    "inside_window": {"user": "t1", "arm": "treatment", "when": at(6, 12)},
    "inside_window_control": {"user": "c1", "arm": "control", "when": at(7, 12)},
    "after_window": {"user": "t1", "arm": "treatment", "when": at(9, 12)},
    "before_exposure": {"user": "t1", "arm": "treatment", "when": at(5, 12)},
    "at_exposure_instant": {"user": "t1", "arm": "treatment", "when": at(6)},
    "unenrolled_user": {"user": "stranger", "arm": "treatment", "when": at(20, 12)},
    "no_experiment_key": {
        "user": "t1",
        "arm": "treatment",
        "when": at(6, 12),
        "experiment_id": None,
    },
}


def null_study(policy: str | None, place: str, *, values: bool = False, **definition: Any) -> Any:
    """Every read of one experiment whose purchases hold a NULL value at ``place``.

    Each read is recorded as accepted or refused; ``values`` adds the rows of the panel and
    the summary, for the policies under which they are served.
    """
    rows = null_rows()
    where = NULL_PLACES[place]
    if where:
        rows.append(
            ev(
                where["user"],
                where["arm"],
                where["when"],
                "purchase",
                revenue=None,
                **({"experiment_id": None} if "experiment_id" in where else {}),
            )
        )
    purchase = {"name": "purchase", "column": "revenue"}
    if policy is not None:
        purchase["missing"] = policy
    declared = shop(
        [
            metric("revenue", window_days=2),
            metric("orders", window_days=2),
            metric("purchased", window_days=2),
        ],
        source={
            "facts": [
                {"name": "page_view", "column": None},
                purchase,
                {"name": "session", "column": "duration"},
            ]
        },
        **{"experiment": SHORT, **definition},
    )

    def body(experiment: Any, reader: Any, con: Any, _path: Path) -> Any:
        out: dict[str, Any] = {"run": attempt(lambda: brief_rows(experiment, reader))}
        summary = attempt(lambda: executed(query.summary_sql(experiment, reader), con))
        panel = attempt(lambda: executed(query.panel_sql(experiment, reader), con))
        built = attempt(lambda: panel_of(experiment, reader, "revenue", parts=("panel",)))
        for name, got in (("summary_sql", summary), ("panel_sql", panel), ("build_panel", built)):
            out[name] = got if values or "$raised" in got else "accepted"
        out["materialize"] = attempt(lambda: workflows.materialize(experiment, reader))
        return out

    return advised(lambda: bound({"shop.yaml": declared}, {"events": events(rows)}, body))


@call(
    "panel.null_values.error", "a NULL fact value under the default policy, by where the row falls"
)
def panel_null_values_error() -> Any:
    return {place: null_study(None, place) for place in NULL_PLACES if place != "none"}


@call(
    "panel.null_values.policies",
    "missing: skip, zero and an explicit error on a NULL in the window",
)
def panel_null_values_policies() -> Any:
    return {
        "skip": null_study("skip", "inside_window", values=True),
        "zero": null_study("zero", "inside_window", values=True),
        "error": null_study("error", "inside_window"),
        "skip_without_nulls": null_study("skip", "none", values=True),
    }


@call("panel.null_values.pre_period", "a NULL in the pre-period window under each policy")
def panel_null_values_pre_period() -> Any:
    return {
        str(policy): null_study(policy, "before_exposure", experiment={**SHORT, "n_pre_periods": 3})
        for policy in (None, "skip", "zero")
    }


def keyed_rows(key_of: Callable[[int], Any]) -> list[dict[str, Any]]:
    """The six-unit shop events with each row's experiment key replaced."""
    rows = shop_rows(6)
    for row in rows:
        if row["user_id"] != "background":
            row["experiment_id"] = key_of(int(row["user_id"][1:]))
    return rows


SQL_EXPOSURE = (
    "SELECT user_id AS unit_id, ts, group_id{extra} FROM events WHERE event = 'page_view'{where}"
)


@call("panel.exposures", "which rows enroll: the experiment key, a query exposure, a value fact")
def panel_exposures() -> Any:
    def enrolled(
        rows: Sequence[Mapping[str, Any]] | None = None,
        metrics: Sequence[str] = ("revenue",),
        **definition: Any,
    ) -> Any:
        return advised(
            lambda: small(metrics, rows=rows, parts=("spine",), sql=("summary",), **definition)
        )

    without_key = "user_id, store_id, group_id, ts, event, revenue, duration, country, tier, score, is_new, signup"
    return {
        "key_matches": enrolled(),
        "key_column_absent": enrolled(source={"sql": f"SELECT {without_key} FROM events"}),
        "key_null_on_every_row": enrolled(keyed_rows(lambda i: None)),
        "key_never_matches": enrolled(keyed_rows(lambda i: "other")),
        "key_never_matches_many": enrolled(keyed_rows(lambda i: f"exp{i}")),
        "key_matches_some": enrolled(keyed_rows(lambda i: "shop" if i < 4 else "other")),
        "key_null_on_some": enrolled(keyed_rows(lambda i: "shop" if i < 4 else None)),
        "key_differs_by_case": enrolled(keyed_rows(lambda i: "Shop")),
        "key_is_a_number": enrolled(
            source={"sql": f"SELECT {without_key}, 7 AS experiment_id FROM events"}
        ),
        "query_exposure": enrolled(
            exposure={"fact": None, "sql": SQL_EXPOSURE.format(extra="", where="")}
        ),
        "query_exposure_with_key": enrolled(
            exposure={"fact": None, "sql": SQL_EXPOSURE.format(extra=", experiment_id", where="")}
        ),
        "query_exposure_key_never_matches": enrolled(
            exposure={
                "fact": None,
                "sql": SQL_EXPOSURE.format(extra=", 'other' AS experiment_id", where=""),
            }
        ),
        "query_exposure_filtered": enrolled(
            exposure={"fact": None, "sql": SQL_EXPOSURE.format(extra="", where=" AND tier >= 2")}
        ),
        "query_exposure_without_group": enrolled(
            exposure={
                "fact": None,
                "sql": "SELECT user_id AS unit_id, ts FROM events WHERE event = 'page_view'",
            }
        ),
        "query_exposure_without_unit": enrolled(
            exposure={
                "fact": None,
                "sql": "SELECT user_id, ts, group_id FROM events WHERE event = 'page_view'",
            }
        ),
        "query_exposure_unknown_table": enrolled(
            exposure={"fact": None, "sql": "SELECT unit_id, ts, group_id FROM nowhere"}
        ),
        "query_exposure_extra_columns": enrolled(
            exposure={"fact": None, "sql": SQL_EXPOSURE.format(extra=", country, tier", where="")}
        ),
        "value_fact_exposure": enrolled(exposure={"fact": "purchase"}),
        "exposure_fact_is_the_metric_fact": enrolled(
            exposure={"fact": "purchase"}, metrics=("orders", "purchased")
        ),
    }


@call(
    "directed.renamed_property",
    "a property whose name differs from its column, filtered and broken out",
)
def directed_renamed_property() -> Any:
    properties = [
        {"name": "market", "column": "country", "dtype": "string", "as_of": "static"},
        {"name": "level", "column": "tier", "dtype": "int", "as_of": "static"},
    ]
    declared = shop(
        [
            metric("revenue"),
            metric(
                "revenue_us",
                type="mean",
                fact="purchase",
                aggregation="sum",
                window_days=4,
                filters=[{"property": "market", "op": "equals", "values": ["US"]}],
            ),
        ],
        source={"properties": properties},
        experiment={**SHORT, "breakouts": [{"property": "level"}]},
    )

    def body(experiment: Any, reader: Any, con: Any, _path: Path) -> Any:
        breakouts = list(workflows.experiment_definition(experiment, reader).breakouts)
        fact = panel_of(experiment, reader, "revenue", parts=("fact",))["fact"]
        return {
            "rows": attempt(lambda: brief_rows(experiment, reader)),
            "fact_columns": fact["$columns"],
            "summary_sql": attempt(
                lambda: executed(query.summary_sql(experiment, reader, breakouts), con)
            ),
        }

    return bound({"shop.yaml": declared}, {"events": events(shop_rows(12))}, body)


@call(
    "directed.occurrence_and_boolean_facts",
    "metrics on a fact without a value and on a boolean value",
)
def directed_occurrence_and_boolean_facts() -> Any:
    facts = [
        {"name": "page_view", "column": None},
        {"name": "purchase", "column": "is_new"},
        {"name": "session", "column": None},
    ]
    metrics = [
        metric("sessions", type="mean", fact="session", aggregation="count", window_days=3),
        metric("had_session", type="conversion", fact="session", window_days=3),
        metric("views_again", type="mean", fact="page_view", aggregation="count", window_days=3),
        metric("new_purchases", type="mean", fact="purchase", aggregation="sum", window_days=4),
        metric("newest", type="mean", fact="purchase", aggregation="max", window_days=4),
        metric(
            "new_share",
            type="ratio",
            numerator={"fact": "purchase", "aggregation": "sum", "window_days": 4},
            denominator={"fact": "session", "aggregation": "count", "window_days": 4},
        ),
    ]
    return small(
        metrics,
        units=12,
        panels=("sessions", "new_purchases"),
        parts=("panel", "events", "value_column"),
        source={"facts": facts},
    )


@call("directed.unusable_exposure_rows", "exposure rows with no unit, no time or no arm")
def directed_unusable_exposure_rows() -> Any:
    def enrolled(*extra: Mapping[str, Any], **binding: Any) -> Any:
        exposed = {name: at(6) for name in ("c1", "c2", "t1", "t2")}
        rows = cohort(exposed, purchases={user: [(at(6, 10), 4.0)] for user in exposed})
        return advised(
            lambda: small(
                ("revenue",), rows=[*rows, *extra, LOADED], parts=("spine",), binding=binding
            )
        )

    return {
        "null_unit": enrolled(ev(None, "treatment", at(6), "page_view")),
        "null_time": enrolled(ev("t9", "treatment", None, "page_view")),
        "null_arm": enrolled(ev("t9", None, at(6), "page_view")),
        "null_arm_excluded": enrolled(
            ev("t9", None, at(6), "page_view"), on_mixed_assignment="exclude"
        ),
        "empty_arm_label": enrolled(ev("t9", "", at(6), "page_view")),
        "empty_unit_label": enrolled(ev("", "treatment", at(6), "page_view")),
        "arm_differs_only_by_case": enrolled(ev("t9", "Treatment", at(6), "page_view")),
        "third_arm_single_unit": enrolled(ev("x1", "variant", at(6), "page_view")),
        "null_event_label": enrolled(ev("t9", "treatment", at(6), None)),
        "outcome_rows_without_arm": enrolled(
            ev("t1", None, at(6, 11), "purchase", revenue=2.0),
            ev("t2", "control", at(6, 11), "purchase", revenue=2.0),
        ),
    }


@call(
    "panel.horizon", "how far the panel runs: observation_end, end, or the last event when running"
)
def panel_horizon() -> Any:
    def horizon(loaded_through: datetime | None, **definition: Any) -> Any:
        return advised(
            lambda: small(
                [
                    metric("revenue", window_days=2),
                    metric("revenue_open", type="mean", fact="purchase", aggregation="sum"),
                ],
                rows=shop_rows(6, loaded_through=loaded_through),
                panels=("revenue",),
                parts=("spine", "as_of"),
                sql=(),
                **definition,
            )
        )

    return {
        "observation_end": horizon(at(31, 12)),
        "observation_end_same_as_end": horizon(
            at(31, 12), experiment={"observation_end": "2025-01-08"}
        ),
        "no_observation_end": horizon(at(31, 12), experiment={"observation_end": None}),
        "running_loaded_past_windows": horizon(
            at(12, 12), drop=("end",), experiment={"observation_end": None}
        ),
        "running_loaded_to_last_event": horizon(
            None, drop=("end",), experiment={"observation_end": None}
        ),
        "observation_end_past_loaded_data": horizon(at(9, 12)),
        "observation_end_far_past_loaded_data": horizon(
            at(9, 12), experiment={"observation_end": "2025-01-20"}
        ),
    }


@call("panel.data_as_of", "a fact loaded through an earlier day censors unfinished windows")
def panel_data_as_of() -> Any:
    # Purchases stop arriving at noon on the 9th; sessions are loaded through the 31st.
    rows = [
        row
        for row in shop_rows(12, loaded_through=None)
        if not (row["event"] == "purchase" and row["ts"] > at(9, 12))
    ]
    late_session = ev("background", None, at(31, 12), "session", experiment_id=None, duration=5)
    late_purchase = ev("background", None, at(9, 12), "purchase", experiment_id=None, revenue=1.0)
    metrics = [
        metric("revenue", window_days=2),
        metric("revenue_4d", type="mean", fact="purchase", aggregation="sum", window_days=4),
        metric("purchased", window_days=4),
        metric("minutes", window_days=4),
        metric("returned"),
        metric("came_back", type="retention", fact="session", threshold_days=2),
        metric("order_value"),
        metric(
            "minutes_per_order",
            type="ratio",
            numerator={"fact": "session", "aggregation": "sum", "window_days": 4},
            denominator={"fact": "purchase", "aggregation": "count", "window_days": 4},
        ),
    ]
    return advised(
        lambda: small(
            metrics,
            rows=[*rows, late_session, late_purchase],
            panels=("revenue_4d", "minutes", "minutes_per_order"),
            parts=("as_of",),
            readout=True,
            experiment={"observation_end": "2025-01-14"},
        )
    )


@call("panel.fact_without_rows", "a declared fact that no row carries: zeros and a warning")
def panel_fact_without_rows() -> Any:
    facts = [
        {"name": "page_view", "column": None},
        {"name": "purchase", "column": "revenue"},
        {"name": "session", "column": "duration"},
        {"name": "refund", "column": "revenue"},
    ]
    metrics = [
        metric("revenue"),
        metric("refunds", type="mean", fact="refund", aggregation="sum", window_days=4),
        metric("refunded", type="conversion", fact="refund", window_days=4),
        metric(
            "refund_share",
            type="ratio",
            numerator={"fact": "refund", "aggregation": "count", "window_days": 4},
            denominator={"fact": "purchase", "aggregation": "count", "window_days": 4},
        ),
    ]
    return advised(
        lambda: small(
            metrics,
            units=12,
            panels=("refunds",),
            parts=("panel", "as_of"),
            readout=True,
            source={"facts": facts},
        )
    )


def midnight_rows() -> list[dict[str, Any]]:
    """Four users exposed and buying around UTC midnight, so the local day depends on the boundary."""
    exposed = {"c1": at(6, 23, 30), "c2": at(7, 0, 30), "t1": at(6, 3, 0), "t2": at(7, 18, 45)}
    purchases = {
        "c1": [(at(7, 0, 15), 5.0), (at(7, 23, 45), 7.0), (at(8, 4, 0), 11.0)],
        "c2": [(at(7, 0, 45), 13.0), (at(7, 19, 0), 17.0)],
        "t1": [(at(6, 5, 30), 19.0), (at(7, 4, 59), 23.0), (at(7, 5, 0), 29.0)],
        "t2": [(at(7, 18, 46), 31.0), (at(8, 18, 44), 37.0), (at(8, 18, 46), 41.0)],
    }
    return [*cohort(exposed, purchases=purchases), LOADED]


@call("panel.day_boundary", "the same events bucketed into days at five day boundaries")
def panel_day_boundary() -> Any:
    def bucketed(**declared: Any) -> Any:
        return small(
            [
                metric("revenue", window_days=1),
                metric(
                    "revenue_2d", type="mean", fact="purchase", aggregation="sum", window_days=2
                ),
            ],
            rows=midnight_rows(),
            panels=("revenue",),
            parts=("panel", "as_of"),
            sql=(),
            **declared,
        )

    out = {
        boundary: bucketed(experiment={"day_boundary": boundary, "start": "2025-01-05"})
        for boundary in ("UTC", "UTC-05:00", "UTC+05:30", "UTC+12:00", "UTC-14:00")
    }
    out["top_level_default"] = bucketed(
        day_boundary="UTC-05:00", experiment={"start": "2025-01-05"}
    )
    # The enrollment window itself moves with the boundary: at UTC+12:00 a 23:30Z exposure on
    # the 6th falls on local day 7.
    out["window_one_local_day"] = bucketed(
        experiment={"day_boundary": "UTC+12:00", "start": "2025-01-07", "end": "2025-01-07"}
    )
    out["aware_edges"] = bucketed(
        experiment={
            "day_boundary": "UTC-05:00",
            "start": "2025-01-06T05:00:00Z",
            "end": "2025-01-08T04:59:59Z",
            "observation_end": "2025-01-11T12:00:00Z",
        }
    )
    return out


def zoned(rows: Sequence[Mapping[str, Any]], zone: str | None) -> pa.Table:
    """The event rows with ``ts`` typed as an instant in ``zone`` (or left naive)."""
    fields = [
        pa.field("ts", pa.timestamp("us", tz=zone)) if field.name == "ts" else field
        for field in EVENT_SCHEMA
    ]
    converted = [
        {**row, "ts": row["ts"].replace(tzinfo=UTC) if zone and row["ts"] else row["ts"]}
        for row in rows
    ]
    return pa.Table.from_pylist(converted, schema=pa.schema(fields))


@call("panel.time_zones", "event times that carry a zone, alone and beside a source without one")
def panel_time_zones() -> Any:
    rows = midnight_rows()
    purchases = [row for row in rows if row["event"] == "purchase"]
    views = [row for row in rows if row["event"] == "page_view"]
    split_sources = {
        **shop([metric("revenue", window_days=1)], experiment={**SHORT, "start": "2025-01-05"}),
        "fact_sources": [
            {
                "name": "views",
                "sql": "SELECT * FROM views",
                "timestamp_column": "ts",
                "entities": ["user_id"],
                "facts": [{"name": "page_view", "column": None}],
            },
            {
                "name": "purchases",
                "sql": "SELECT * FROM purchases",
                "timestamp_column": "ts",
                "entities": ["user_id"],
                "facts": [{"name": "purchase", "column": "revenue"}],
            },
        ],
    }

    def one_table(zone: str | None, **experiment: Any) -> Any:
        return small(
            [metric("revenue", window_days=1)],
            tables={"events": zoned(rows, zone)},
            parts=("panel", "events", "as_of"),
            sql=(),
            experiment={"start": "2025-01-05", **experiment},
        )

    def two_tables(view_zone: str | None, purchase_zone: str | None, **experiment: Any) -> Any:
        declared = {**split_sources}
        declared["experiments"] = [{**declared["experiments"][0], **experiment}]

        def body(experiment_: Any, reader: Any, _con: Any, _path: Path) -> Any:
            return {
                "rows": attempt(lambda: brief_rows(experiment_, reader)),
                "panel": attempt(
                    lambda: panel_of(experiment_, reader, "revenue", parts=("panel", "events"))
                ),
            }

        return bound(
            {"shop.yaml": declared},
            {"views": zoned(views, view_zone), "purchases": zoned(purchases, purchase_zone)},
            body,
        )

    return {
        "naive": one_table(None),
        "utc_zone": one_table("UTC"),
        "other_zone": one_table("America/New_York"),
        "other_zone_with_boundary": one_table("America/New_York", day_boundary="UTC-05:00"),
        "two_sources_both_naive": two_tables(None, None),
        "aware_exposures_naive_outcomes": two_tables("UTC", None),
        "naive_exposures_aware_outcomes": two_tables(None, "Asia/Tokyo"),
        "two_sources_both_aware": two_tables("UTC", "Asia/Tokyo", day_boundary="UTC+09:00"),
    }


FOREVER = datetime(9999, 12, 31)


def dim_tables(units: int = 6, **replace: Any) -> dict[str, Any]:
    """The six-unit events with a users table, a plan history and the same history as a changelog."""
    users = [{"user_id": f"u{i:02d}", "region": ("EU", "NA", "APAC")[i % 3]} for i in range(units)]
    plans, changes = [], []
    for i in range(units):
        user = f"u{i:02d}"
        upgraded = DAY0 + timedelta(days=i % 3, hours=5) if i % 2 else None
        plans.append(
            {
                "user_id": user,
                "plan": "free",
                "valid_from": datetime(2024, 1, 1),
                "valid_to": upgraded or FOREVER,
            }
        )
        changes.append({"user_id": user, "plan": "free", "changed_at": datetime(2024, 1, 1)})
        if upgraded:
            plans.append(
                {"user_id": user, "plan": "pro", "valid_from": upgraded, "valid_to": FOREVER}
            )
            changes.append({"user_id": user, "plan": "pro", "changed_at": upgraded})
    tables = {
        "events": events(shop_rows(units)),
        "users": users,
        "plans": plans,
        "plan_changes": changes,
    }
    tables.update(replace)
    return tables


PLAN_SCHEMA = pa.schema(
    [
        ("user_id", pa.string()),
        ("plan", pa.string()),
        ("valid_from", pa.timestamp("us")),
        ("valid_to", pa.timestamp("us")),
    ]
)
FACT_COLUMNS = ("unit_id", "ts", "event", "region", "plan")


def joined(*dims: Mapping[str, Any], tables: Mapping[str, Any] | None = None, **parts: Any) -> Any:
    """The fact rows after the declared dimension joins, and the run."""
    declared = with_dims(*dims, metrics=("revenue",), experiment=SHORT, **parts)

    def body(experiment: Any, reader: Any, _con: Any, _path: Path) -> Any:
        out: dict[str, Any] = {"rows": attempt(lambda: brief_rows(experiment, reader))}
        fact = attempt(lambda: panel_of(experiment, reader, "revenue", parts=("fact",))["fact"])
        if "$rows" in fact:
            keep = [name for name in FACT_COLUMNS if name in fact["$columns"]]
            fact = {
                "$columns": fact["$columns"],
                "$rows": [{name: row[name] for name in keep} for row in fact["$rows"]],
            }
        out["fact"] = fact
        return out

    return bound({"shop.yaml": declared}, dim_tables() if tables is None else tables, body)


@call("panel.dims", "generated dimension joins: plain, validity ranges and a changelog")
def panel_dims() -> Any:
    return {
        "plain": joined(DIM_USERS),
        "ranges": joined(DIM_PLANS),
        "changelog": joined(DIM_CHANGES),
        "plain_and_ranges": joined(DIM_USERS, DIM_PLANS),
        "event_time_property": joined(
            {**DIM_PLANS, "properties": [{**DIM_PLANS["properties"][0], "as_of": "event_time"}]}
        ),
        "declared_not_joined": joined(DIM_USERS, names=[]),
    }


@call("panel.dims.gaps", "fact rows with no dimension row, no version in range, or an open version")
def panel_dims_gaps() -> Any:
    base = dim_tables()
    open_ended = [
        {**row, "valid_to": None if row["valid_to"] == FOREVER else row["valid_to"]}
        for row in base["plans"]
    ]
    late_start = [
        {
            **row,
            "valid_from": at(7, 0)
            if row["plan"] == "free" and row["valid_to"] == FOREVER
            else row["valid_from"],
        }
        for row in base["plans"]
    ]
    # Unit 1's first purchase is at 12:01 on the 7th; its upgrade is moved to that instant.
    boundary = at(7, 12, 1)
    at_boundary = [
        {
            **row,
            "valid_from": boundary if row["plan"] == "pro" else row["valid_from"],
            "valid_to": boundary if row["plan"] == "free" else row["valid_to"],
        }
        if row["user_id"] == "u01"
        else row
        for row in base["plans"]
    ]
    changed_at_boundary = [
        {**row, "changed_at": boundary} if row["user_id"] == "u01" and row["plan"] == "pro" else row
        for row in base["plan_changes"]
    ]
    return {
        "event_at_version_boundary": joined(DIM_PLANS, tables={**base, "plans": at_boundary}),
        "event_at_change_instant": joined(
            DIM_CHANGES, tables={**base, "plan_changes": changed_at_boundary}
        ),
        "user_missing": joined(DIM_USERS, tables={**base, "users": base["users"][:4]}),
        "user_key_null": joined(
            DIM_USERS, tables={**base, "users": [*base["users"], {"user_id": None, "region": "ZZ"}]}
        ),
        "region_null": joined(
            DIM_USERS,
            tables={
                **base,
                "users": [
                    {**row, "region": None} if row["user_id"] == "u01" else row
                    for row in base["users"]
                ],
            },
        ),
        "no_version_in_range": joined(DIM_PLANS, tables={**base, "plans": late_start}),
        "open_version_null_valid_to": joined(
            DIM_PLANS,
            tables={**base, "plans": pa.Table.from_pylist(open_ended, schema=PLAN_SCHEMA)},
        ),
        "empty_dimension": joined(
            DIM_PLANS, tables={**base, "plans": pa.Table.from_pylist([], schema=PLAN_SCHEMA)}
        ),
        "changelog_starts_late": joined(
            DIM_CHANGES,
            tables={
                **base,
                "plan_changes": [row for row in base["plan_changes"] if row["plan"] == "pro"],
            },
        ),
    }


@call("panel.dims.refused", "dimension tables that would fan out the facts, and name collisions")
def panel_dims_refused() -> Any:
    base = dim_tables()
    first = base["plans"][0]
    return {
        "plain_duplicate_key": joined(
            DIM_USERS, tables={**base, "users": [*base["users"], base["users"][0]]}
        ),
        "plain_duplicate_key_other_value": joined(
            DIM_USERS,
            tables={**base, "users": [*base["users"], {"user_id": "u00", "region": "ZZ"}]},
        ),
        "plain_duplicate_null_key": joined(
            DIM_USERS,
            tables={
                **base,
                "users": [
                    *base["users"],
                    {"user_id": None, "region": "A"},
                    {"user_id": None, "region": "B"},
                ],
            },
        ),
        "ranges_overlap": joined(
            DIM_PLANS,
            tables={
                **base,
                "plans": [
                    *base["plans"],
                    {**first, "plan": "trial", "valid_from": datetime(2024, 6, 1)},
                ],
            },
        ),
        "ranges_same_start": joined(
            DIM_PLANS, tables={**base, "plans": [*base["plans"], {**first, "plan": "trial"}]}
        ),
        "ranges_touching": joined(
            DIM_PLANS,
            tables={
                **base,
                "plans": [
                    *base["plans"],
                    {
                        "user_id": "u00",
                        "plan": "trial",
                        "valid_from": datetime(2023, 1, 1),
                        "valid_to": datetime(2024, 1, 1),
                    },
                ],
            },
        ),
        "changelog_same_instant": joined(
            DIM_CHANGES,
            tables={
                **base,
                "plan_changes": [
                    *base["plan_changes"],
                    {**base["plan_changes"][0], "plan": "trial"},
                ],
            },
        ),
        "property_collides_with_fact_column": joined(
            {**DIM_USERS, "properties": [{**DIM_USERS["properties"][0], "name": "store_id"}]}
        ),
        "fact_projects_valid_from": joined(
            DIM_PLANS, source={"sql": "SELECT *, ts AS valid_from FROM events"}
        ),
        "fact_projects_valid_from_plain_dim": joined(
            DIM_USERS, source={"sql": "SELECT *, ts AS valid_from FROM events"}
        ),
        "dim_table_missing": joined(DIM_USERS, tables={"events": base["events"]}),
        "dim_column_missing": joined({**DIM_USERS, "sql": "SELECT user_id FROM users"}),
        "dim_entity_column_missing": joined({**DIM_USERS, "sql": "SELECT region FROM users"}),
    }


@call("panel.dims.time_zones", "validity bounds and fact times with and without a zone")
def panel_dims_time_zones() -> Any:
    base = dim_tables()
    aware_plans = pa.Table.from_pylist(
        [
            {
                **row,
                "valid_from": row["valid_from"].replace(tzinfo=UTC),
                "valid_to": row["valid_to"].replace(tzinfo=UTC),
            }
            for row in base["plans"]
        ],
        schema=pa.schema(
            [
                ("user_id", pa.string()),
                ("plan", pa.string()),
                ("valid_from", pa.timestamp("us", tz="America/New_York")),
                ("valid_to", pa.timestamp("us", tz="America/New_York")),
            ]
        ),
    )
    aware_events = zoned(shop_rows(6), "Asia/Tokyo")
    return {
        "naive_fact_aware_bounds": joined(DIM_PLANS, tables={**base, "plans": aware_plans}),
        "aware_fact_naive_bounds": joined(DIM_PLANS, tables={**base, "events": aware_events}),
        "aware_fact_aware_bounds": joined(
            DIM_PLANS, tables={**base, "events": aware_events, "plans": aware_plans}
        ),
    }


def with_breakouts(*breakouts: Mapping[str, Any], pre_exposure: bool = False) -> dict[str, Any]:
    """The shop definitions with declared breakouts; ``country`` can be read before exposure."""
    properties = [dict(item) for item in PROPERTIES]
    if pre_exposure:
        properties[0]["as_of"] = "pre_exposure"
    return shop(
        ("revenue", "purchased"),
        source={"properties": properties},
        experiment={**SHORT, "breakouts": [dict(item) for item in breakouts]},
    )


@call("panel.breakouts", "the SQL previews by declared breakout, and the breakout readout")
def panel_breakouts() -> Any:
    def body(experiment: Any, reader: Any, con: Any, _path: Path) -> Any:
        declared = workflows.experiment_definition(experiment, reader).breakouts
        segments = View.breakout(())
        out: dict[str, Any] = {
            "declared": declared,
            "summary_sql": attempt(
                lambda: executed(query.summary_sql(experiment, reader, list(declared)), con)
            ),
            "panel_sql_keys": attempt(
                lambda: sorted(query.panel_sql(experiment, reader, list(declared)))
            ),
            "panel_sql_one": attempt(
                lambda: executed(
                    {
                        "revenue:country:events": query.panel_sql(
                            experiment, reader, list(declared)[:1]
                        )["revenue:country:events"]
                    },
                    con,
                )
            ),
            "summary_sql_without_breakouts": attempt(
                lambda: sorted(query.summary_sql(experiment, reader))
            ),
            "summary_sql_empty_list": attempt(
                lambda: sorted(query.summary_sql(experiment, reader, []))
            ),
        }
        try:
            result = run(experiment.with_views(segments), reader)
        except Exception as error:
            out["run"] = {"$raised": raised(error)}
        else:
            out["segments"] = attempt(lambda: result.readout(segments).to_frame(backend="polars"))
        return out

    return bound(
        {
            "shop.yaml": with_breakouts(
                {"property": "country"}, {"property": "tier"}, {"property": "is_new"}
            )
        },
        {"events": events(shop_rows(12))},
        body,
    )


@call("panel.breakouts.pre_exposure", "a pre-exposure property resolves from rows before exposure")
def panel_breakouts_pre_exposure() -> Any:
    rows = shop_rows(12)
    # A unit's country changes at its first event after exposure that is no page view; even units
    # have a row before exposure.
    for row in rows:
        if row["event"] != "page_view" and row["ts"] and row["ts"] >= DAY0 and row["country"]:
            row["country"] = "MOVED"

    def body(experiment: Any, reader: Any, con: Any, _path: Path) -> Any:
        declared = list(workflows.experiment_definition(experiment, reader).breakouts)
        segments = View.breakout(())
        result = run(experiment.with_views(segments), reader)
        frame = result.readout(segments).to_frame(backend="polars")
        return {
            "summary_sql": executed(
                {
                    key: sql
                    for key, sql in query.summary_sql(experiment, reader, declared).items()
                    if key.startswith("purchased:")
                },
                con,
            ),
            "segments": sorted(
                {(row["dimension"], row["dimension_value"]) for row in frame.to_dicts()},
                key=str,
            ),
            "segment_rows": [
                (
                    row["metric"],
                    row["dimension"],
                    row["dimension_value"],
                    row["n_control"],
                    row["n_treat"],
                    row["mean_control"],
                    row["mean_treat"],
                    row["failure_code"],
                )
                for row in frame.to_dicts()
            ],
        }

    return {
        "pre_exposure": bound(
            {"shop.yaml": with_breakouts({"property": "country"}, pre_exposure=True)},
            {"events": events(rows)},
            body,
        ),
        "static": bound(
            {"shop.yaml": with_breakouts({"property": "country"})}, {"events": events(rows)}, body
        ),
    }


@call("panel.breakouts.from_dims", "breakouts on properties joined from dimension tables")
def panel_breakouts_from_dims() -> Any:
    declared = with_dims(
        DIM_USERS,
        DIM_PLANS,
        metrics=("revenue", "purchased"),
        experiment={**SHORT, "breakouts": [{"property": "region"}, {"property": "plan"}]},
    )

    def body(experiment: Any, reader: Any, con: Any, _path: Path) -> Any:
        breakouts = list(workflows.experiment_definition(experiment, reader).breakouts)
        segments = View.breakout(())
        frame = (
            run(experiment.with_views(segments), reader)
            .readout(segments)
            .to_frame(backend="polars")
        )
        return {
            "summary_sql": executed(
                {
                    key: sql
                    for key, sql in query.summary_sql(experiment, reader, breakouts).items()
                    if key.startswith("revenue:")
                },
                con,
            ),
            "segment_rows": [
                (
                    row["metric"],
                    row["dimension"],
                    row["dimension_value"],
                    row["n_control"],
                    row["n_treat"],
                    row["mean_control"],
                    row["mean_treat"],
                    row["failure_code"],
                )
                for row in frame.to_dicts()
            ],
        }

    return bound({"shop.yaml": declared}, dim_tables(12), body)


def triggered(**experiment: Any) -> dict[str, Any]:
    """The shop definitions with a second exposure, the first session, declared as trigger."""
    definition = shop(
        ("revenue", "purchased"), experiment={**SHORT, "trigger": "active", **experiment}
    )
    definition["exposures"].append({"name": "active", "fact": "session"})
    return definition


@call("panel.triggered", "the triggered population: its panel, the previews and both readouts")
def panel_triggered() -> Any:
    rows = [
        row
        for row in shop_rows(12)
        if not (row["event"] == "session" and row["user_id"] in ("u02", "u05", "u07"))
    ]

    def body(experiment: Any, reader: Any, con: Any, _path: Path) -> Any:
        return {
            "assigned": attempt(lambda: brief_rows(experiment, reader)),
            "triggered": attempt(lambda: brief_rows(experiment, reader, population="triggered")),
            "triggered_view": attempt(
                lambda: [
                    (
                        row.metric,
                        row.group_id,
                        row.n_control,
                        row.n_treat,
                        row.mean_control,
                        row.mean_treat,
                    )
                    for row in run(
                        experiment.with_views(View.overall(population="triggered")), reader
                    ).readout(View.overall(population="triggered"))
                ]
            ),
            "panel_assigned": attempt(
                lambda: panel_of(experiment, reader, "revenue", parts=("spine",))
            ),
            "panel_triggered": attempt(
                lambda: panel_of(
                    experiment, reader, "revenue", parts=("spine", "panel"), population="triggered"
                )
            ),
            "summary_sql": attempt(lambda: executed(query.summary_sql(experiment, reader), con)),
            "trigger_rates": attempt(lambda: workflows.trigger_rates(experiment, reader)),
        }

    def without_trigger(experiment: Any, reader: Any, _con: Any, _path: Path) -> Any:
        return {
            "panel_triggered": attempt(
                lambda: panel_of(experiment, reader, "revenue", population="triggered")
            ),
            "run_triggered": attempt(
                lambda: brief_rows(experiment, reader, population="triggered")
            ),
            "panel_unknown_population": attempt(
                lambda: panel_of(experiment, reader, "revenue", population="everyone")
            ),
        }

    tables = {"events": events(rows)}
    cutoff = datetime(2025, 1, 31, 12, tzinfo=UTC)
    return {
        "declared": bound({"shop.yaml": triggered()}, tables, body),
        "declared_with_snapshot_evidence": bound(
            {"shop.yaml": triggered()},
            tables,
            body,
            source_snapshot_evidence=SourceSnapshotEvidence(
                observation_cutoff_ts=cutoff, complete_through_by_feed={"events": cutoff}
            ),
        ),
        "not_declared": bound(
            {"shop.yaml": shop(("revenue",), experiment=SHORT)}, tables, without_trigger
        ),
    }


# --------------------------------------------------------------------------------------
# Reading the bound experiment: workflows, arguments of the wrong kind, other SQL dialects
# --------------------------------------------------------------------------------------


@call("workflows.declarations", "metrics, available_metrics and experiment_definition of a reader")
def workflows_declarations() -> Any:
    declared = shop(
        ("revenue", "purchased", metric("returned", preferred_direction="increase")),
        plan={
            "primary": "revenue",
            "secondaries": ["purchased"],
            "guardrails": [{"metric": "returned", "margin": 0.5}],
        },
    )
    declared["metrics"] += [
        metric("orders"),
        metric("order_value"),
        metric(
            "store_orders", type="mean", fact="purchase", aggregation="count", entity="store_id"
        ),
        {"name": "gmv", "type": "total", "fact": "purchase", "aggregation": "sum"},
        {"name": "buyers", "type": "active", "entity": "user_id", "fact": "purchase"},
        metric("median_revenue", type="quantile", fact="purchase", aggregation="sum", quantile=0.5),
    ]

    def body(experiment: Any, reader: Any, _con: Any, _path: Path) -> Any:
        return {
            "metrics": workflows.metrics(experiment, reader),
            "available_metrics": [
                (item.name, item.type) for item in workflows.available_metrics(experiment, reader)
            ],
            "experiment_definition": workflows.experiment_definition(experiment, reader),
            "experiment_metrics": list(experiment.metrics),
            "exploratory_run": attempt(
                lambda: [
                    tuple(
                        row[name]
                        for name in ("metric", "role", "n_control", "mean_control", "mean_treat")
                    )
                    for row in run(
                        experiment, reader, exploratory_metrics=["orders", "order_value"]
                    )
                    .readout()
                    .to_frame(backend="polars")
                    .to_dicts()
                ]
            ),
            "exploratory_unknown": attempt(
                lambda: run(experiment, reader, exploratory_metrics=["nope"])
            ),
            "exploratory_declared": attempt(
                lambda: run(experiment, reader, exploratory_metrics=["revenue"])
            ),
            "exploratory_other_entity": attempt(
                lambda: run(experiment, reader, exploratory_metrics=["store_orders"])
            ),
            "exploratory_report_only": attempt(
                lambda: run(experiment, reader, exploratory_metrics=["gmv"])
            ),
        }

    return advised(lambda: bound({"shop.yaml": declared}, shop_tables(), body))


def frame_experiment() -> tuple[Any, Any]:
    """A dataframe experiment: the wrong kind of reader for the warehouse operations."""
    frame = pl.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(8)],
            "variant": ["control"] * 4 + ["treatment"] * 4,
            "revenue": [1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    return from_frame(
        frame,
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics={"revenue": "mean"},
    )


@call(
    "arguments.query",
    "the SQL operations given a metric, population, breakout or reader of the wrong kind",
)
def arguments_query() -> Any:
    def body(experiment: Any, reader: Any, con: Any, path: Path) -> Any:
        revenue = metric_named(experiment, reader, "revenue")
        definitions = load_definitions(path)
        other, other_reader = frame_experiment()
        breakout = workflows.experiment_definition(experiment, reader).breakouts[0]
        cases: dict[str, Callable[[], Any]] = {
            "metric_name": lambda: query.build_panel_for_metric(experiment, reader, "revenue"),
            "metric_none": lambda: query.build_panel_for_metric(experiment, reader, None),
            "metric_mapping": lambda: query.build_panel_for_metric(
                experiment, reader, metric("revenue")
            ),
            "metric_not_in_plan": lambda: rows_of(
                query.build_panel_for_metric(experiment, reader, definitions.metric("orders"))[0]
            )["$columns"],
            "metric_of_unknown_fact": lambda: query.build_panel_for_metric(
                experiment, reader, revenue.model_copy(update={"fact": "refund"})
            ),
            "metric_report_only": lambda: len(
                query.build_panel_for_metric(experiment, reader, definitions.metric("gmv"))
            ),
            "population_unknown": lambda: (
                rows_of(
                    query.build_panel_for_metric(
                        experiment, reader, revenue, population="everyone"
                    )[1]
                )["$rows"]
                == rows_of(query.build_panel_for_metric(experiment, reader, revenue)[1])["$rows"]
            ),
            "panel_sql_breakout_unknown_source": lambda: query.panel_sql(
                experiment, reader, [breakout.model_copy(update={"source": "nowhere"})]
            ),
            "population_positional": lambda: query.build_panel_for_metric(
                experiment, reader, revenue, "assigned"
            ),
            "panel_sql_breakout_name": lambda: query.panel_sql(experiment, reader, ["country"]),
            "panel_sql_breakout_mapping": lambda: query.panel_sql(
                experiment, reader, [{"property": "country"}]
            ),
            "panel_sql_breakout_single": lambda: sorted(
                query.panel_sql(experiment, reader, breakout)
            ),
            "panel_sql_breakout_tuple": lambda: sorted(
                query.panel_sql(experiment, reader, (breakout,))
            ),
            "summary_sql_breakout_name": lambda: query.summary_sql(experiment, reader, ["country"]),
            "summary_sql_undeclared_breakout": lambda: sorted(
                query.summary_sql(
                    experiment, reader, [breakout.model_copy(update={"property": "tier"})]
                )
            ),
            "summary_sql_unknown_breakout": lambda: query.summary_sql(
                experiment, reader, [breakout.model_copy(update={"property": "colour"})]
            ),
            "summary_sql_float_breakout": lambda: sorted(
                query.summary_sql(
                    experiment, reader, [breakout.model_copy(update={"property": "score"})]
                )
            ),
            "frame_reader:panel_sql": lambda: query.panel_sql(other, other_reader),
            "frame_reader:summary_sql": lambda: sorted(query.summary_sql(other, other_reader)),
            "frame_reader:build_panel": lambda: query.build_panel_for_metric(
                other, other_reader, revenue
            ),
            "frame_reader:materialize": lambda: workflows.materialize(other, other_reader),
            "frame_reader:experiment_definition": lambda: workflows.experiment_definition(
                other, other_reader
            ),
            "frame_reader:available_metrics": lambda: workflows.available_metrics(
                other, other_reader
            ),
            "frame_reader:metrics": lambda: [
                item.name for item in workflows.metrics(other, other_reader)
            ],
            "mismatched:panel_sql": lambda: query.panel_sql(experiment, other_reader),
            "mismatched:summary_sql": lambda: query.summary_sql(other, reader),
            "reader_none": lambda: query.panel_sql(experiment, None),
            "experiment_none": lambda: query.panel_sql(None, reader),
            "swapped": lambda: query.panel_sql(reader, experiment),
            "connection_as_reader": lambda: query.summary_sql(experiment, con),
        }
        return each(cases)

    declared = shop(("revenue",), experiment={**SHORT, "breakouts": [{"property": "country"}]})
    declared["metrics"] += [
        metric("orders"),
        {"name": "gmv", "type": "total", "fact": "purchase", "aggregation": "sum"},
    ]
    return bound({"shop.yaml": declared}, {"events": events(shop_rows(6))}, body)


DIALECTS = ("duckdb", "postgres", "snowflake", "bigquery", "trino", "sqlite", "mysql", "klingon")


@call("sql.other_dialects", "previews rendered for another backend: what is returned or refused")
def sql_other_dialects() -> Any:
    def rendered(backend: str) -> Any:
        def body(experiment: Any, reader: Any, _con: Any, _path: Path) -> Any:
            def shape(statements: Mapping[str, Any]) -> Any:
                return {
                    key: {"is_text": isinstance(sql, str), "starts": str(sql).lstrip()[:4].upper()}
                    for key, sql in statements.items()
                }

            return {
                "panel_sql": attempt(lambda: shape(query.panel_sql(experiment, reader))),
                "summary_sql": attempt(lambda: shape(query.summary_sql(experiment, reader))),
                "run": attempt(lambda: brief_rows(experiment, reader)),
            }

        return bound(
            {"shop.yaml": shop(("revenue", "purchased"), experiment=SHORT)},
            {"events": events(shop_rows(6))},
            body,
            backend=backend,
        )

    return advised(lambda: {backend: rendered(backend) for backend in DIALECTS})


@call(
    "sql.summary_stages", "summary_sql names its query stages; the rows are the estimators' input"
)
def sql_summary_stages() -> Any:
    stages = (
        "inc_eligible_outcome_days",
        "inc_unit_measurements",
        "inc_analysis_rows",
        "inc_group_references",
        "inc_group_moments",
    )

    def body(experiment: Any, reader: Any, con: Any, _path: Path) -> Any:
        statements = query.summary_sql(experiment, reader)
        out: dict[str, Any] = {
            "named_stages": {
                name: [stage for stage in stages if stage in str(sql)]
                for name, sql in statements.items()
            },
            "rows": executed(statements, con),
        }
        # The documented reading: n * ref_y + cy1 reconstructs the outcome sum.
        out["outcome_sums"] = {
            name: sorted(
                (row["group_id"], row["n"] * float(row["ref_y"][6:]) + float(row["cy1"][6:]))
                for row in rows["$rows"]
            )
            for name, rows in out["rows"].items()
        }
        return out

    def stage_name_taken(experiment: Any, reader: Any, con: Any, _path: Path) -> Any:
        statements = query.summary_sql(experiment, reader)
        return {
            "runs": executed(statements, con)["revenue"]["$rows"][0]["n"],
            "names_starting_inc": sorted(
                set(re.findall(r'"(inc_[a-z_0-9]+)"', str(statements["revenue"])))
            ),
        }

    taken = (
        "WITH inc_unit_measurements AS (SELECT * FROM events), "
        "inc_group_moments AS (SELECT * FROM inc_unit_measurements) "
        "SELECT * FROM inc_group_moments"
    )
    return {
        "stages": bound(
            {"shop.yaml": shop(ALL_KINDS, experiment={**SHORT, "n_pre_periods": 5})},
            {"events": events(shop_rows(12))},
            body,
        ),
        "source_sql_uses_a_stage_name": bound(
            {"shop.yaml": shop(("revenue",), source={"sql": taken}, experiment=SHORT)},
            {"events": events(shop_rows(6))},
            stage_name_taken,
        ),
    }


@call("sql.other_dialects.time_zones", "previews for another backend when event times carry a zone")
def sql_other_dialects_time_zones() -> Any:
    def rendered(backend: str) -> Any:
        def body(experiment: Any, reader: Any, _con: Any, _path: Path) -> Any:
            return {
                "panel_sql": attempt(lambda: sorted(query.panel_sql(experiment, reader))),
                "summary_sql": attempt(lambda: sorted(query.summary_sql(experiment, reader))),
            }

        return bound(
            {"shop.yaml": shop(("revenue",), experiment=SHORT)},
            {"events": zoned(shop_rows(6), "UTC")},
            body,
            backend=backend,
        )

    return {
        backend: rendered(backend) for backend in ("postgres", "snowflake", "bigquery", "trino")
    }


@call("sql.unverified_backend", "a connection to a backend without execution verification")
def sql_unverified_backend() -> Any:
    def inside(root: Path) -> Any:
        path = write_definitions(
            root / "definitions",
            {"shop.yaml": {**shop(("revenue",), experiment=SHORT), "dialect": "sqlite"}},
        )
        con = ibis.sqlite.connect()
        con.create_table("events", events(shop_rows(6)))
        try:
            experiment, reader = from_definitions(path, con)
            with reader:
                return {
                    "run": attempt(lambda: brief_rows(experiment, reader)),
                    "panel_sql": attempt(lambda: sorted(query.panel_sql(experiment, reader))),
                    "summary_sql": attempt(lambda: sorted(query.summary_sql(experiment, reader))),
                    "live_run": attempt(lambda: brief_rows(experiment, reader, coherence="live")),
                }
        finally:
            con.disconnect()

    return advised(lambda: in_tmp(inside))


# --------------------------------------------------------------------------------------
# Results: other units this feature is documented with, one call each
# --------------------------------------------------------------------------------------


@call("combined.cuped", "n_pre_periods and a per-metric CUPED sensitivity method")
def combined_cuped() -> Any:
    plan = {
        "primary": {
            "metric": "revenue",
            "decision_method": {"name": "unadjusted"},
            "sensitivity_methods": [{"name": "cuped", "variance_reduction": "cuped"}],
        },
        "secondaries": ["purchased", "order_value"],
    }
    return shop_study(
        ("revenue", "purchased", "order_value"),
        plan=plan,
        experiment={"n_pre_periods": 5},
        rows={"units": 24},
        reading={"panels": ("revenue",), "parts": ("as_of",)},
    )


@call("combined.cluster", "a randomization grain coarser than the unit")
def combined_cluster() -> Any:
    return advised(
        lambda: shop_study(
            ("revenue", "purchased", "order_value"),
            experiment={"cluster": "store_id"},
            rows={"units": 24},
        )
    )


@call("combined.cluster_checks", "cluster labels that are missing or span two arms")
def combined_cluster_checks() -> Any:
    def clustered(change: Callable[[dict[str, Any]], Any]) -> Any:
        rows = shop_rows(12)
        for row in rows:
            change(row)
        return advised(
            lambda: shop_study(
                ("revenue",),
                experiment={"cluster": "store_id"},
                tables={"events": events(rows)},
                reading={"sql": ()},
            )
        )

    return {
        "null_label": clustered(
            lambda row: row.update(store_id=None) if row["user_id"] == "u03" else None
        ),
        "label_in_two_arms": clustered(
            lambda row: row.update(store_id="s0") if row["user_id"] in ("u00", "u01") else None
        ),
        "one_cluster_per_arm": clustered(
            lambda row: row.update(store_id=row["group_id"]) if row["group_id"] else None
        ),
        "unknown_column": advised(
            lambda: shop_study(("revenue",), experiment={"cluster": "region"}, reading={"sql": ()})
        ),
    }


@call("combined.encouragement", "an encouragement design declared in YAML")
def combined_encouragement() -> Any:
    design = {"mechanism": "encouragement", "uptake": {"fact": "session", "window_days": 2}}
    justified = {
        **design,
        "exclusion_restriction": {"justification": "the page can only change revenue by a visit"},
    }
    return {
        "with_exclusion_restriction": advised(
            lambda: shop_study(
                ("revenue", "purchased"), experiment={"design": justified}, rows={"units": 24}
            )
        ),
        "without_exclusion_restriction": advised(
            lambda: shop_study(
                ("revenue",),
                experiment={"design": design},
                rows={"units": 24},
                reading={"sql": ()},
            )
        ),
    }


@call("combined.winsorization", "a mean capped at a fixed value and at a percentile")
def combined_winsorization() -> Any:
    metrics = [
        metric("revenue"),
        metric(
            "capped",
            type="mean",
            fact="purchase",
            aggregation="sum",
            window_days=4,
            winsorization={"upper_value": 25.0},
        ),
        metric(
            "floored",
            type="mean",
            fact="purchase",
            aggregation="sum",
            window_days=4,
            winsorization={"lower_value": 5.0, "upper_value": 30.0},
        ),
        metric(
            "trimmed",
            type="mean",
            fact="purchase",
            aggregation="sum",
            window_days=4,
            winsorization={"upper_percentile": 0.9},
        ),
    ]
    return advised(lambda: shop_study(metrics, rows={"units": 24}))


@call("combined.sequential", "plan.inference declared in YAML")
def combined_sequential() -> Any:
    def planned(inference: Mapping[str, Any], metrics: Sequence[str], **definition: Any) -> Any:
        return advised(
            lambda: shop_study(
                metrics,
                plan={"primary": list(metrics), "inference": dict(inference)},
                rows={"units": 24},
                reading={"sql": ()},
                **definition,
            )
        )

    half = {"experiment": {"allocation": {"control": 0.5, "treatment": 0.5}}}

    return {
        "asymptotic_mean": planned(
            {"kind": "asymptotic_mean", "expected_decision_sample_size": 400}, ("revenue",), **half
        ),
        "always_valid": planned(
            {"kind": "always_valid", "baseline_rate": 0.7}, ("purchased",), **half
        ),
        "always_valid_on_a_mean": planned({"kind": "always_valid"}, ("revenue",), **half),
        "without_declared_allocation": planned(
            {"kind": "asymptotic_mean", "expected_decision_sample_size": 400}, ("revenue",)
        ),
    }


@call("combined.views", "daily and as-of views of a definitions experiment")
def combined_views() -> Any:
    def body(experiment: Any, reader: Any, _con: Any, _path: Path) -> Any:
        daily, asof = View.daily(), View.asof()
        result = run(experiment.with_views(daily, asof), reader)
        keep = (
            "metric",
            "group_id",
            "ds",
            "n_control",
            "n_treat",
            "mean_control",
            "mean_treat",
            "lift",
            "failure_code",
        )

        def rows(view: Any) -> Any:
            frame = result.readout(view).to_frame(backend="polars")
            return [tuple(row[name] for name in keep) for row in frame.to_dicts()]

        return {
            "overall": attempt(lambda: rows(View.overall())),
            "daily": attempt(lambda: rows(daily)),
            "asof": attempt(lambda: rows(asof)),
        }

    return advised(
        lambda: bound(
            {"shop.yaml": shop(("revenue", "purchased", "returned"), experiment=SHORT)},
            {"events": events(shop_rows(12))},
            body,
        )
    )


@call("combined.plan_roles", "three arms under a primary, two secondaries and a guardrail")
def combined_plan_roles() -> Any:
    plan = {
        "primary": "revenue",
        "secondaries": ["orders", "purchased"],
        "guardrails": [{"metric": "returned", "margin": 0.5}],
        "alpha": 0.1,
        "q": 0.2,
    }
    metrics = [
        metric("revenue"),
        metric("orders"),
        metric("purchased"),
        metric("returned", preferred_direction="increase"),
    ]
    return advised(
        lambda: shop_study(
            metrics,
            plan=plan,
            rows={"units": 36, "arms": ("control", "treatment", "variant")},
            experiment={"allocation": {"control": 1 / 3, "treatment": 1 / 3, "variant": 1 / 3}},
            reading={"metadata": True},
        )
    )


@call("combined.metric_bindings", "the reference page's per-metric method and prior bindings")
def combined_metric_bindings() -> Any:
    plan = {
        "secondaries": [
            {
                "metric": "purchased",
                "decision_method": {"name": "unadjusted"},
                "sensitivity_methods": [{"name": "cuped", "variance_reduction": "cuped"}],
                "prior": {"mu": 0.0, "sigma": 0.02},
            },
            "minutes",
        ]
    }

    def body(experiment: Any, reader: Any, con: Any, _path: Path) -> Any:
        out = read(experiment, reader, con, sql=())
        out["call_wide_override"] = attempt(
            lambda: [
                (row.metric, row.method, row.method_role, row.n_control, row.lift)
                for row in run(
                    experiment,
                    reader,
                    decision_method=increment.Method(name="unadjusted"),
                    sensitivity_methods=[],
                ).readout()
            ]
        )
        return out

    return advised(
        lambda: bound(
            {
                "shop.yaml": shop(
                    ("purchased", "minutes"), plan=plan, experiment={"n_pre_periods": 14}
                )
            },
            shop_tables(units=24),
            body,
        )
    )


@call("combined.coherence", "captured and live reads of the same warehouse")
def combined_coherence() -> Any:
    def body(experiment: Any, reader: Any, con: Any, _path: Path) -> Any:
        def reading(**options: Any) -> Any:
            result = run(experiment, reader, **options)
            frame = result.readout().to_frame(backend="polars")
            return {
                "rows": [
                    (
                        row["metric"],
                        row["n_control"],
                        row["mean_control"],
                        row["mean_treat"],
                        row["coherence"],
                        row["effective_modes"],
                    )
                    for row in frame.to_dicts()
                ],
                "coherence": result.metadata.coherence,
                "effective_modes": result.metadata.effective_modes,
                "tables": temp_roles(con.list_tables()),
            }

        return {
            "default": attempt(lambda: reading()),
            "captured": attempt(lambda: reading(coherence="captured")),
            "live": attempt(lambda: reading(coherence="live")),
            "unknown": attempt(lambda: reading(coherence="eventual")),
        }

    return bound({"shop.yaml": shop(("revenue", "purchased"))}, shop_tables(), body)


@call("combined.observational", "an observational design with a declared covariate")
def combined_observational() -> Any:
    design = {"mechanism": "observational", "covariates": [{"property": "tier"}]}
    return advised(
        lambda: shop_study(
            ("revenue",), experiment={"design": design}, rows={"units": 24}, reading={"sql": ()}
        )
    )


# --------------------------------------------------------------------------------------
# Results with a number missing, numeric edges, dataframe libraries, and the other entry points
# --------------------------------------------------------------------------------------


@call("unavailable.arms", "nobody enrolled, no treatment arm, no control arm, few units in an arm")
def unavailable_arms() -> Any:
    def arms(rows: Sequence[Mapping[str, Any]], *metrics: Any, **experiment: Any) -> Any:
        return advised(
            lambda: shop_study(
                metrics or ("revenue", "purchased"),
                tables={"events": events(rows)},
                experiment={**SHORT, **experiment},
                reading={"sql": ("summary",)},
            )
        )

    rows = shop_rows(12)
    control_only = [row for row in rows if row["group_id"] != "treatment"]
    treatment_only = [row for row in rows if row["group_id"] != "control"]
    outside = [row for row in rows if row["event"] != "page_view"]
    late = [
        {**row, "ts": row["ts"] + timedelta(days=3)} if row["group_id"] == "treatment" else row
        for row in rows
    ]
    return {
        "none_enrolled": arms(outside),
        "no_rows_at_all": arms([]),
        "only_control": arms(control_only),
        "only_treatment": arms(treatment_only),
        "control_label_absent": arms(rows, control_group="holdout"),
        "treatment_arm_censored": arms(
            late,
            metric("revenue", window_days=4),
            metric("purchased", window_days=4),
        ),
        "one_unit_per_arm": arms(
            [row for row in rows if row["user_id"] in ("u00", "u01", "background")]
        ),
        "two_units_per_arm": arms(
            [row for row in rows if row["user_id"] in ("u00", "u01", "u02", "u03", "background")]
        ),
    }


def revenue_rows(values: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Users ``c*`` and ``t*`` exposed on the 6th, each buying once for the given value."""
    exposed = {user: at(6) for user in values}
    return [
        *cohort(exposed, purchases={user: [(at(6, 10), value)] for user, value in values.items()}),
        LOADED,
    ]


def valued(values: Mapping[str, Any], *, kind: pa.DataType | None = None, **more: Any) -> Any:
    """The readout and summary of ``revenue`` and ``order_value`` over literal per-unit values."""
    kind = pa.float64() if kind is None else kind
    schema = pa.schema(
        [pa.field("revenue", kind) if field.name == "revenue" else field for field in EVENT_SCHEMA]
    )
    rows = revenue_rows(values)
    if kind != pa.float64():
        rows[-1] = {**rows[-1], "revenue": type(next(iter(values.values())))(1)}
    return advised(
        lambda: shop_study(
            (
                metric("revenue", window_days=1),
                metric("orders", window_days=1),
                metric(
                    "order_value",
                    numerator={"fact": "purchase", "aggregation": "sum", "window_days": 1},
                    denominator={"fact": "purchase", "aggregation": "count", "window_days": 1},
                ),
            ),
            tables={"events": events(rows, schema)},
            experiment=SHORT,
            **more,
        )
    )


def spread(control: Sequence[Any], treatment: Sequence[Any]) -> dict[str, Any]:
    return {
        **{f"c{i}": value for i, value in enumerate(control)},
        **{f"t{i}": value for i, value in enumerate(treatment)},
    }


@call("edges.no_variance", "arms whose units all have the same value")
def edges_no_variance() -> Any:
    return {
        "both_arms_constant_and_equal": valued(spread([5.0] * 4, [5.0] * 4)),
        "both_arms_constant": valued(spread([5.0] * 4, [7.0] * 4)),
        "control_constant": valued(spread([5.0] * 4, [4.0, 6.0, 8.0, 10.0])),
        "treatment_constant": valued(spread([4.0, 6.0, 8.0, 10.0], [5.0] * 4)),
        "all_zero": valued(spread([0.0] * 4, [0.0] * 4)),
        "control_mean_zero": valued(spread([-1.0, 1.0, -2.0, 2.0], [1.0, 2.0, 3.0, 4.0])),
        "negative_values": valued(spread([-4.0, -6.0, -8.0, -10.0], [-5.0, -6.0, -9.0, -11.0])),
    }


BIG = 2**53


@call("edges.magnitudes", "large offsets, neighbouring integers above 2**53, values near overflow")
def edges_magnitudes() -> Any:
    return {
        "large_offset": valued(
            spread(
                [1e12 + v for v in (1.0, 2.0, 3.0, 4.0)], [1e12 + v for v in (2.0, 3.0, 4.0, 6.0)]
            )
        ),
        "larger_offset": valued(
            spread(
                [1e15 + v for v in (1.0, 2.0, 3.0, 4.0)], [1e15 + v for v in (2.0, 3.0, 4.0, 6.0)]
            )
        ),
        "integers_above_2_53": valued(
            spread([BIG + v for v in (1, 2, 3, 5)], [BIG + v for v in (2, 3, 5, 9)]),
            kind=pa.int64(),
        ),
        "integers_above_2_53_as_doubles": valued(
            spread([float(BIG + v) for v in (1, 2, 3, 5)], [float(BIG + v) for v in (2, 3, 5, 9)])
        ),
        "small_integers": valued(spread([1, 2, 3, 5], [2, 3, 5, 9]), kind=pa.int64()),
        "near_overflow": valued(spread([1e154, 2e154, 3e154, 4e154], [2e154, 3e154, 4e154, 6e154])),
        "squares_overflow": valued(
            spread([1e200, 2e200, 3e200, 4e200], [2e200, 3e200, 4e200, 6e200])
        ),
        "sum_overflows": valued(
            spread([1e308, 1e308, 1e308, 1e308], [1e308, 1e308, 1e308, 1.5e308])
        ),
        "tiny_values": valued(
            spread([1e-200, 2e-200, 3e-200, 4e-200], [2e-200, 3e-200, 4e-200, 6e-200])
        ),
        "nan_value": valued(spread([1.0, 2.0, float("nan"), 4.0], [2.0, 3.0, 4.0, 6.0])),
        "infinite_value": valued(spread([1.0, 2.0, 3.0, 4.0], [2.0, 3.0, float("inf"), 6.0])),
    }


@call("edges.decimals", "a DECIMAL value column")
def edges_decimals() -> Any:
    money = pa.decimal128(18, 4)
    return {
        "decimal": valued(
            spread(
                [Decimal("1.1000"), Decimal("2.2000"), Decimal("3.3000"), Decimal("4.4000")],
                [Decimal("2.2000"), Decimal("3.3000"), Decimal("4.4000"), Decimal("6.6000")],
            ),
            kind=money,
        ),
        "same_values_as_doubles": valued(spread([1.1, 2.2, 3.3, 4.4], [2.2, 3.3, 4.4, 6.6])),
        "decimal_wide": valued(
            spread(
                [Decimal("12345678901234567890.1234")] * 2 + [Decimal("1.0000")] * 2,
                [Decimal("12345678901234567891.1234")] * 2 + [Decimal("2.0000")] * 2,
            ),
            kind=pa.decimal128(38, 4),
        ),
    }


@call("edges.row_order", "the same rows in another order give the same results")
def edges_row_order() -> Any:
    rows = shop_rows(12)
    shuffled = list(rows)
    random.Random(7).shuffle(shuffled)

    def reading(data: Sequence[Mapping[str, Any]]) -> Any:
        return study(
            {"shop.yaml": shop(ALL_KINDS, experiment=SHORT)},
            {"events": events(data)},
            panels=("revenue",),
            parts=("panel",),
        )

    original, reordered, backwards = reading(rows), reading(shuffled), reading(rows[::-1])
    return {
        "original": original,
        "shuffled": agreement(original, reordered),
        "reversed": agreement(original, backwards),
    }


@call("frames.libraries", "tables given as polars, pandas and pyarrow; the readout in each library")
def frames_libraries() -> Any:
    arrow = events(shop_rows(12))
    files = {"shop.yaml": shop(("revenue", "purchased"), experiment=SHORT)}

    def given(table: Any, backend: str) -> Any:
        def inside(root: Path) -> Any:
            path = write_definitions(root / "definitions", files)
            con = duckdb()
            con.create_table("events", table)
            experiment, reader = from_definitions(path, con)
            with reader:
                result = run(experiment, reader)
                frame = result.readout().to_frame(backend=backend)
                return {
                    "frame_type": f"{type(frame).__module__.split('.')[0]}.{type(frame).__name__}",
                    "readout": frame,
                    "result_frame": attempt(lambda: result.to_frame(backend=backend)),
                }

        return in_tmp(inside)

    return {
        "pyarrow_in_pyarrow_out": given(arrow, "pyarrow"),
        "polars_in_polars_out": given(pl.from_arrow(arrow), "polars"),
        "pandas_in_pandas_out": given(arrow.to_pandas(), "pandas"),
        "unknown_backend": given(arrow, "numpy"),
    }


@call(
    "ingress.same_units",
    "the same per-unit data through definitions, a unit summary and a unit panel",
)
def ingress_same_units() -> Any:
    keep = (
        "metric",
        "group_id",
        "n_control",
        "n_treat",
        "mean_control",
        "mean_treat",
        "lift",
        "lb",
        "ub",
        "p_value",
        "abs_diff",
        "abs_se",
        "reference_df",
        "stat_sig",
    )

    def kept(result: Any) -> Any:
        frame = result.readout().to_frame(backend="polars")
        return [{name: row[name] for name in keep} for row in frame.to_dicts()]

    def inside(root: Path) -> Any:
        con = warehouse({"events": events(shop_rows(12))})

        def through_definitions(names: Sequence[str]) -> tuple[Any, Any]:
            path = write_definitions(
                root / "_".join(names), {"shop.yaml": shop(names, experiment=SHORT)}
            )
            experiment, reader = from_definitions(path, con)
            with reader:
                return kept(run(experiment, reader)), rows_of(
                    query.build_panel_for_metric(
                        experiment, reader, metric_named(experiment, reader, "revenue")
                    )[0]
                )["$rows"]

        three = ("revenue", "order_value", "orders")
        definitions, panel = through_definitions(three)
        with_conversion, _ = through_definitions(("revenue", "purchased"))
        units: dict[str, dict[str, Any]] = {}
        days = []
        for row in panel:
            value, events_ = float(row["sum_value"][6:]), row["n_events"]
            if row["day_offset"] < 4:
                unit = units.setdefault(
                    row["unit_id"],
                    {
                        "user_id": row["unit_id"],
                        "variant": row["group_id"],
                        "revenue": 0.0,
                        "orders": 0,
                    },
                )
                unit["revenue"] += value
                unit["orders"] += events_
                days.append(
                    {
                        "user_id": row["unit_id"],
                        "variant": row["group_id"],
                        "date": row["ds"][5:],
                        "exposure_date": row["first_exposure_date"][5:],
                        "revenue": value,
                        "orders": events_,
                    }
                )
        for unit in units.values():
            unit["purchased"] = int(unit["orders"] > 0)
        specs = {
            "revenue": MetricSpec(name="revenue"),
            "purchased": MetricSpec(name="purchased", type="conversion"),
            "order_value": MetricSpec(
                name="order_value", type="ratio", numerator="revenue", denominator="orders"
            ),
            "orders": MetricSpec(name="orders"),
        }

        def through_summary(names: Sequence[str]) -> Any:
            experiment, reader = from_frame(
                pl.DataFrame(list(units.values())),
                shape="summary",
                unit="user_id",
                group="variant",
                control="control",
                metrics=[specs[name] for name in names],
                plan=increment.AnalysisPlan(primary=list(names)),
            )
            with reader:
                return kept(run(experiment, reader))

        def through_panel(names: Sequence[str]) -> Any:
            experiment, reader = from_frame(
                pl.DataFrame(days),
                shape="panel",
                unit="user_id",
                group="variant",
                date="date",
                exposure_date="exposure_date",
                control="control",
                observation_end="2025-01-11",
                metrics=[specs[name] for name in names],
                plan=increment.AnalysisPlan(primary=list(names)),
            )
            with reader:
                return kept(run(experiment, reader))

        out: dict[str, Any] = {
            "definitions": definitions,
            "units": sorted(units.values(), key=str),
            "unit_summary": attempt(lambda: through_summary(three)),
            "unit_panel": attempt(lambda: through_panel(three)),
            "definitions_with_conversion": with_conversion,
            "unit_summary_with_conversion": attempt(
                lambda: through_summary(("revenue", "purchased"))
            ),
        }
        out["summary_agrees_with_definitions"] = agreement(out["unit_summary"], definitions)
        out["panel_agrees_with_definitions"] = agreement(out["unit_panel"], definitions)
        out["summary_with_conversion_agrees_with_definitions"] = agreement(
            out["unit_summary_with_conversion"], with_conversion
        )
        return out

    return advised(lambda: in_tmp(inside))


# --------------------------------------------------------------------------------------
# Documented examples: docs/reference/warehouse-definitions.md
# --------------------------------------------------------------------------------------

REFERENCE_FACT_SOURCES = """\
dialect: duckdb

fact_sources:
  - name: event_log
    sql: |
      SELECT * FROM analytics.event_log
    timestamp_column: event_at
    entities:
      - user_id
    facts:
      - name: page_view
        column: null
        description: A user viewed a page (occurrence-only event)
      - name: purchase
        column: revenue
        description: A purchase event with its revenue amount
    properties:
      - name: country
        column: country_code
        dtype: string
        description: Country at event time
"""
REFERENCE_EXPOSURES = """\
exposures:
  - name: first_page_view
    fact: page_view
    description: >
      The first page view inside the experiment window marks the unit
      as enrolled.
"""
REFERENCE_METRICS = """\
metrics:
  - type: conversion
    name: purchase_rate
    description: "Did the user purchase within 14 days of exposure?"
    entity: user_id
    preferred_direction: increase
    fact: purchase
    window_days: 14

  - type: mean
    name: revenue_per_user
    description: "Total revenue per user over the first 14 days"
    entity: user_id
    preferred_direction: increase
    fact: purchase
    aggregation: sum
    window_days: 14
"""
REFERENCE_EXPERIMENTS = """\
experiments:
  - name: new_onboarding_v2
    description: "Redesigned onboarding flow vs the current flow"
    exposure: first_page_view
    unit: user_id
    start: 2025-01-15
    end: 2025-02-15
    plan:
      secondaries:
        - purchase_rate
        - revenue_per_user
    control_group: C
"""
REFERENCE_BINDINGS = """\
experiments:
  - name: new_onboarding_v2
    exposure: first_page_view
    unit: user_id
    start: 2025-01-15
    end: 2025-02-15
    plan:
      secondaries:
        - metric: purchase_rate
          decision_method:
            name: unadjusted
          sensitivity_methods:
            - name: cuped
              variance_reduction: cuped
          prior:
            mu: 0.0
            sigma: 0.02
        - avg_session_duration  # shorthand -- unaffected by the binding above
    n_pre_periods: 14
    control_group: C
"""
REFERENCE_CLUSTER = """\
experiments:
  - name: store_rollout
    exposure: enrolled
    unit: user_id
    cluster: store_id   # column on the exposure source
    plan: {secondaries: [revenue_per_user]}
    control_group: control
"""
REFERENCE_DIM_PLAIN = """\
dim_sources:
  - name: users
    sql: SELECT user_id, country FROM analytics.dim_user
    entity: user_id
    properties:
      - name: country
        column: country
        dtype: string
        as_of: static
        description: Signup country, fixed for the unit's lifetime
"""
REFERENCE_DIM_RANGES = """\
dim_sources:
  - name: user_plan
    sql: SELECT user_id, plan, valid_from, valid_to FROM analytics.snap_user_plan
    entity: user_id
    validity:
      valid_from: valid_from
      valid_to: valid_to
    properties:
      - name: plan
        column: plan
        dtype: string
        as_of: pre_exposure
        description: Plan in force as of the row's own timestamp
"""
REFERENCE_DIM_CHANGELOG = """\
dim_sources:
  - name: user_plan
    sql: SELECT user_id, plan, changed_at FROM analytics.plan_changes
    entity: user_id
    validity:
      changed_at: changed_at
    properties:
      - name: plan
        column: plan
        dtype: string
        as_of: pre_exposure
        description: Plan in force as of the row's own timestamp
"""
REFERENCE_ORDERS_WITH_DIMS = """\
fact_sources:
  - name: orders
    sql: |
      SELECT 'order' AS event, user_id, ordered_at, total_amount
      FROM analytics.fact_orders
      WHERE status = 'completed'
    timestamp_column: ordered_at
    entities:
      - user_id
    dims: [users, user_plan]
    facts:
      - name: order
        column: total_amount
        description: A completed order, valued at its total amount
"""
# Pieces the page's fragments name but do not show, so each fragment can load beside them.
REFERENCE_SESSION_METRIC = """\
metrics:
  - {type: mean, name: avg_session_duration, entity: user_id, fact: page_view, window_days: 14}
"""
REFERENCE_ENROLLED = """\
exposures:
  - {name: enrolled, fact: page_view}
"""


@call(
    "reference.fragments", "the reference page's YAML fragments, loaded together as its directory"
)
def reference_fragments() -> Any:
    core = {
        "fact_sources.yaml": REFERENCE_FACT_SOURCES,
        "exposures.yaml": REFERENCE_EXPOSURES,
        "metrics.yaml": REFERENCE_METRICS,
    }
    return each(
        {
            "five_files": lambda: advised(
                lambda: loaded({**core, "experiments.yaml": REFERENCE_EXPERIMENTS})
            ),
            "metric_bindings": lambda: advised(
                lambda: loaded(
                    {
                        **core,
                        "experiments.yaml": REFERENCE_BINDINGS,
                        "more_metrics.yaml": REFERENCE_SESSION_METRIC,
                    }
                )["experiments"][0]
            ),
            "metric_bindings_as_written": lambda: check_files(
                {**core, "experiments.yaml": REFERENCE_BINDINGS}
            ),
            "cluster": lambda: advised(
                lambda: loaded(
                    {
                        **core,
                        "experiments.yaml": REFERENCE_CLUSTER.replace(
                            "    unit: user_id\n", "    unit: user_id\n    start: 2025-01-15\n"
                        ),
                        "more_exposures.yaml": REFERENCE_ENROLLED,
                    }
                )["experiments"][0]
            ),
            "cluster_as_written": lambda: check_files(
                {**core, "experiments.yaml": REFERENCE_CLUSTER}
            ),
            "dims_plain_and_ranges": lambda: advised(
                lambda: loaded(
                    {
                        "fact_sources.yaml": "dialect: duckdb\n" + REFERENCE_ORDERS_WITH_DIMS,
                        "dim_sources.yaml": REFERENCE_DIM_PLAIN
                        + REFERENCE_DIM_RANGES.replace("dim_sources:\n", ""),
                    }
                )
            ),
            "dims_plain_and_changelog": lambda: advised(
                lambda: loaded(
                    {
                        "fact_sources.yaml": "dialect: duckdb\n" + REFERENCE_ORDERS_WITH_DIMS,
                        "dim_sources.yaml": REFERENCE_DIM_PLAIN
                        + REFERENCE_DIM_CHANGELOG.replace("dim_sources:\n", ""),
                    }
                )["dim_sources"]
            ),
            "orders_without_its_dims": lambda: check_files(
                {"fact_sources.yaml": "dialect: duckdb\n" + REFERENCE_ORDERS_WITH_DIMS}
            ),
        }
    )


END_TO_END_FILES = {
    "fact_sources.yaml": """\
dialect: duckdb

fact_sources:
  - name: orders
    sql: |
      SELECT
        'order' AS event,
        o.user_id,
        o.ordered_at,
        o.total_amount,
        u.country,
        p.plan
      FROM analytics.fact_orders o
      JOIN analytics.dim_user u
        ON u.user_id = o.user_id
      JOIN analytics.snap_user_plan p
        ON p.user_id = o.user_id
       AND o.ordered_at >= p.valid_from
       AND o.ordered_at <  p.valid_to
      WHERE o.status = 'completed'
    timestamp_column: ordered_at
    entities:
      - user_id
    facts:
      - name: order
        column: total_amount
        description: A completed order, valued at its total amount
    properties:
      - name: country
        column: country
        dtype: string
        as_of: static
        description: Signup country, fixed for the unit's lifetime
      - name: plan
        column: plan
        dtype: string
        as_of: pre_exposure
        description: Plan in force at the row's own timestamp

  - name: web_events
    sql: |
      SELECT
        e.event_name AS event,
        e.user_id,
        e.event_ts,
        u.country,
        p.plan
      FROM analytics.events e
      JOIN analytics.dim_user u
        ON u.user_id = e.user_id
      JOIN analytics.snap_user_plan p
        ON p.user_id = e.user_id
       AND e.event_ts >= p.valid_from
       AND e.event_ts <  p.valid_to
    timestamp_column: event_ts
    entities:
      - user_id
    facts:
      - name: page_view
        column: null
        description: A page view (occurrence-only)
    properties:
      - name: country
        column: country
        dtype: string
        as_of: static
        description: Signup country, fixed for the unit's lifetime
      - name: plan
        column: plan
        dtype: string
        as_of: pre_exposure
        description: Plan in force at the row's own timestamp

  - name: experiment_exposure
    sql: |
      SELECT
        'exposure' AS event,
        x.user_id,
        x.experiment_id,
        a.variant AS group_id,
        x.exposed_at
      FROM analytics.fact_exposure x
      JOIN analytics.fact_assignment a
        ON a.user_id = x.user_id
       AND a.experiment_id = x.experiment_id
    timestamp_column: exposed_at
    entities:
      - user_id
    facts:
      - name: exposure
        column: null
        description: The unit reached the surface the experiment changed
""",
    "exposures.yaml": """\
exposures:
  - name: checkout_trigger
    fact: exposure
    description: The first trigger inside the window enrolls the unit.
""",
    "metrics.yaml": """\
metrics:
  - type: conversion
    name: conversion_rate
    description: "Did the unit order within 14 days of exposure?"
    entity: user_id
    preferred_direction: increase
    fact: order
    window_days: 14
""",
    "experiments.yaml": """\
experiments:
  - name: checkout_redesign
    description: "One-page checkout vs the current flow"
    exposure: checkout_trigger
    unit: user_id
    start: 2025-01-15
    end: 2025-02-15
    control_group: control
    plan:
      secondaries:
        - conversion_rate
    breakouts:
      - property: country
        source: web_events
      - property: plan
        source: web_events
""",
}


def end_to_end_tables() -> dict[str, Any]:
    """The six-table warehouse of the reference page's complete example, as written there."""
    random.seed(11)
    start = datetime(2025, 1, 15, 9, 0)
    forever = datetime(9999, 12, 31)
    upgrade_at = datetime(2025, 3, 1)
    dim_user, snap_user_plan, assignment, exposure, orders, web = [], [], [], [], [], []
    for i in range(400):
        user = f"u{i:04d}"
        variant = random.choice(["control", "treatment"])
        dim_user.append({"user_id": user, "country": random.choice(["US", "GB", "DE"])})
        upgrades = random.random() < 0.30
        snap_user_plan.append(
            {
                "user_id": user,
                "plan": "free",
                "valid_from": start - timedelta(days=200),
                "valid_to": upgrade_at if upgrades else forever,
            }
        )
        if upgrades:
            snap_user_plan.append(
                {"user_id": user, "plan": "pro", "valid_from": upgrade_at, "valid_to": forever}
            )
        assigned_at = start + timedelta(days=i % 5)
        assignment.append(
            {
                "user_id": user,
                "experiment_id": "checkout_redesign",
                "variant": variant,
                "assigned_at": assigned_at,
            }
        )
        web.append(
            {
                "user_id": user,
                "event_ts": start - timedelta(days=random.randint(30, 60)),
                "event_name": "page_view",
            }
        )
        if random.random() < 0.70:
            exposed_at = assigned_at + timedelta(hours=1)
            exposure.append(
                {"user_id": user, "experiment_id": "checkout_redesign", "exposed_at": exposed_at}
            )
            if random.random() < (0.34 if variant == "treatment" else 0.25):
                orders.append(
                    {
                        "user_id": user,
                        "ordered_at": exposed_at + timedelta(days=random.randint(0, 13)),
                        "total_amount": round(random.uniform(5.0, 60.0), 2),
                        "status": "completed",
                    }
                )
    after = datetime(2025, 3, 10)
    for i in range(400):
        web.append({"user_id": f"u{i:04d}", "event_ts": after, "event_name": "page_view"})
    for d in range(5):
        orders.append(
            {
                "user_id": f"u{d:04d}",
                "ordered_at": after,
                "total_amount": 9.99,
                "status": "completed",
            }
        )
    return {
        "analytics.dim_user": dim_user,
        "analytics.snap_user_plan": snap_user_plan,
        "analytics.fact_assignment": assignment,
        "analytics.fact_exposure": exposure,
        "analytics.fact_orders": orders,
        "analytics.events": web,
    }


@call("reference.end_to_end", "the reference page's complete normalized-warehouse example")
def reference_end_to_end() -> Any:
    def body(experiment: Any, reader: Any, con: Any, path: Path) -> Any:
        whole_window = View.overall()
        breakouts = View.breakout(())
        result = run(experiment.with_views(breakouts), reader)
        segments = result.readout(breakouts)
        export = path.parent / "moments.parquet"
        workflows.export_moments(experiment, reader, export)
        import pyarrow.parquet as pq

        scanned = sum(
            int(con.table(name, database="analytics").count().execute())
            for name in ("fact_orders", "events")
        )
        return {
            "printed": [
                f"{row.metric} / {row.group_id}: lift={row.lift.value:+.2%}"
                for row in result.readout(whole_window)
            ],
            "whole_window": result.readout(whole_window).to_frame(backend="polars"),
            "plan_segments": sorted({b.dimension_value for b in segments if b.dimension == "plan"}),
            "country_segments": sorted(
                {b.dimension_value for b in segments if b.dimension == "country"}
            ),
            "segment_rows": [
                (
                    b.dimension,
                    b.dimension_value,
                    b.metric,
                    b.group_id,
                    b.n_control,
                    b.n_treat,
                    b.mean_control,
                    b.mean_treat,
                    b.lift,
                )
                for b in segments
            ],
            "rows_scanned": scanned,
            "moment_rows": pq.read_metadata(export).num_rows,
            "moments": pq.read_table(export),
        }

    return advised(
        lambda: bound(
            END_TO_END_FILES, end_to_end_tables(), body, experiment_name="checkout_redesign"
        )
    )


@call(
    "reference.dims_instead_of_joins",
    "the complete example with its handwritten joins declared as dims",
)
def reference_dims_instead_of_joins() -> Any:
    files = dict(END_TO_END_FILES)
    files["fact_sources.yaml"] = """\
dialect: duckdb

fact_sources:
  - name: orders
    sql: |
      SELECT 'order' AS event, user_id, ordered_at, total_amount
      FROM analytics.fact_orders
      WHERE status = 'completed'
    timestamp_column: ordered_at
    entities:
      - user_id
    dims: [users, user_plan]
    facts:
      - name: order
        column: total_amount
  - name: web_events
    sql: SELECT event_name AS event, user_id, event_ts FROM analytics.events
    timestamp_column: event_ts
    entities: [user_id]
    dims: [users, user_plan]
    facts:
      - {name: page_view, column: null}
  - name: experiment_exposure
    sql: |
      SELECT 'exposure' AS event, x.user_id, x.experiment_id, a.variant AS group_id, x.exposed_at
      FROM analytics.fact_exposure x
      JOIN analytics.fact_assignment a
        ON a.user_id = x.user_id AND a.experiment_id = x.experiment_id
    timestamp_column: exposed_at
    entities: [user_id]
    facts:
      - {name: exposure, column: null}
"""
    files["dim_sources.yaml"] = REFERENCE_DIM_PLAIN + REFERENCE_DIM_RANGES.replace(
        "dim_sources:\n", ""
    )

    def body(experiment: Any, reader: Any, _con: Any, _path: Path) -> Any:
        breakouts = View.breakout(())
        result = run(experiment.with_views(breakouts), reader)
        return {
            "whole_window": [
                (
                    row.metric,
                    row.group_id,
                    row.n_control,
                    row.n_treat,
                    row.mean_control,
                    row.mean_treat,
                    row.lift,
                )
                for row in result.readout(View.overall())
            ],
            "segment_rows": [
                (
                    b.dimension,
                    b.dimension_value,
                    b.metric,
                    b.group_id,
                    b.n_control,
                    b.n_treat,
                    b.mean_control,
                    b.mean_treat,
                )
                for b in result.readout(breakouts)
            ],
        }

    return advised(
        lambda: bound(files, end_to_end_tables(), body, experiment_name="checkout_redesign")
    )


GUIDE_SHARED_BINDING = """\
metric_definitions:
  file: shop.metrics.yaml
  use: [average_order_value]
  sources: {orders: orders}
  measures: {revenue: order, order_count: order}
  metrics:
    average_order_value:
      entity: user
      preferred_direction: increase
      window_days: null
"""


# The shared document of the checkout demo the guide's block is taken from
# (examples/realistic_demo/definitions/shop.metrics.yaml).
GUIDE_SHARED_DOCUMENT = """\
version: 1
sources:
  orders:
    # A relation of completed orders, not the unfiltered order log.
    table: completed_orders
    row_key: order_id
    entities: {user: user_id}
    time: ordered_at
measures:
  revenue: {source: orders, sum: total_amount}
  order_count: {source: orders, count_rows: true}
metrics:
  average_order_value: {formula: revenue / order_count}
"""


@call(
    "guide.metric_definitions",
    "the guide's metric_definitions block as written, on a small warehouse",
)
def guide_metric_definitions() -> Any:
    native = {k: v for k, v in shop(experiment=SHORT).items() if k != "metrics"}
    native["experiments"] = [
        {**native["experiments"][0], "plan": {"primary": "average_order_value"}}
    ]
    native["fact_sources"][0]["facts"] = [{"name": "page_view", "column": None}]
    native["fact_sources"].append(
        {
            "name": "orders",
            "sql": "SELECT 'order' AS event, order_id, user_id, ordered_at, total_amount "
            "FROM completed_orders",
            "timestamp_column": "ordered_at",
            "entities": ["user_id"],
            "facts": [{"name": "order", "column": "total_amount"}],
        }
    )
    rows = shop_rows(12)
    orders = [
        {
            "order_id": f"o{index:03d}",
            "user_id": row["user_id"],
            "ordered_at": row["ts"],
            "total_amount": row["revenue"],
        }
        for index, row in enumerate(r for r in rows if r["event"] == "purchase")
    ]
    files = {
        "shop.yaml": yaml.safe_dump(native, sort_keys=False) + GUIDE_SHARED_BINDING,
        "shop.metrics.yaml": GUIDE_SHARED_DOCUMENT,
    }

    def body(experiment: Any, reader: Any, con: Any, path: Path) -> Any:
        out = read(experiment, reader, con)
        out["declared"] = load_definitions(path).metrics
        return out

    return advised(lambda: bound(files, {"events": events(rows), "completed_orders": orders}, body))


# --------------------------------------------------------------------------------------
# Shared (portable) metric definitions bound through a metric_definitions block
# --------------------------------------------------------------------------------------

SHARED_DOCUMENT = """\
version: 1
sources:
  orders:
    table: orders
    row_key: order_id
    entities: {user: user_id}
    time: event_at
    dimensions: {channel: {column: channel, type: string}}
  roster:
    table: enrolled
    row_key: user_id
    entities: {user: user_id}
populations:
  eligible: {source: roster, entity: user}
filters:
  web_only:
    source: orders
    conditions: [{dimension: channel, op: eq, value: US}]
measures:
  revenue: {source: orders, sum: revenue}
  web_revenue: {source: orders, sum: revenue, filter: web_only}
  order_count: {source: orders, count_rows: true}
metrics:
  aov: {formula: revenue / order_count}
  web_share: {formula: web_revenue / revenue}
  net_revenue: {formula: revenue - 1}
  spend: {per_unit_mean: {measure: revenue, population: eligible}}
  bought: {conversion: {event_count: order_count, population: eligible}}
"""
SHARED_OPTIONS = {"entity": "user", "window_days": 4}


def shared_native(
    use: Sequence[str] = ("aov",),
    *,
    manifest: Mapping[str, Any] | None = None,
    orders: Mapping[str, Any] | None = None,
    experiment: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Native definitions that import ``use`` from the shared document; orders are their own source."""
    native = shop((), plan={"primary": list(use)}, experiment={**SHORT, **dict(experiment or {})})
    del native["metrics"]
    native["fact_sources"].append(
        {
            "name": "orders",
            "sql": "SELECT 'order' AS event, order_id, user_id, event_at, revenue, channel FROM orders",
            "timestamp_column": "event_at",
            "entities": ["user_id"],
            "facts": [{"name": "order", "column": "revenue"}],
            "properties": [{"name": "channel", "column": "channel", "dtype": "string"}],
            **dict(orders or {}),
        }
    )
    native["fact_sources"][0]["facts"] = [{"name": "page_view", "column": None}]
    native["metric_definitions"] = {
        "file": "shop.metrics.yaml",
        "use": list(use),
        "sources": {"orders": "orders"},
        "measures": {"revenue": "order", "web_revenue": "order", "order_count": "order"},
        "metrics": {name: dict(SHARED_OPTIONS) for name in use},
        **dict(manifest or {}),
    }
    return native


def shared_tables(units: int = 12) -> dict[str, Any]:
    """The shop events, their purchases as an orders table with a row key, and the enrolled roster."""
    rows = shop_rows(units)
    orders = [
        {
            "order_id": f"o{index:03d}",
            "user_id": row["user_id"],
            "event_at": row["ts"],
            "revenue": row["revenue"],
            "channel": row["country"],
        }
        for index, row in enumerate(r for r in rows if r["event"] == "purchase")
    ]
    roster = [{"user_id": f"u{i:02d}"} for i in range(units)]
    return {"events": events(rows), "orders": orders, "enrolled": roster}


def shared_files(native: Mapping[str, Any], document: str = SHARED_DOCUMENT) -> dict[str, Any]:
    return {"shop.yaml": dict(native), "shop.metrics.yaml": document}


@call("shared.metrics", "a ratio, a mean and a conversion imported from a shared metric document")
def shared_metrics() -> Any:
    use = ("aov", "web_share", "spend", "bought")

    def body(experiment: Any, reader: Any, con: Any, path: Path) -> Any:
        out = read(experiment, reader, con)
        out["declared"] = workflows.metrics(experiment, reader)
        out["loaded_metric_names"] = [item.name for item in load_definitions(path).metrics]
        out["live"] = attempt(lambda: brief_rows(experiment, reader, coherence="live"))
        return out

    return advised(lambda: bound(shared_files(shared_native(use)), shared_tables(), body))


@call(
    "shared.refused_at_load", "a metric_definitions block or shared document that cannot be bound"
)
def shared_refused_at_load() -> Any:
    def refused(
        document: str = SHARED_DOCUMENT, use: Sequence[str] = ("aov",), **parts: Any
    ) -> Any:
        return check_files(shared_files(shared_native(use, **parts), document))

    return each(
        {
            "accepted": lambda: refused(),
            "general_formula": lambda: refused(use=("net_revenue",)),
            "general_formula_not_selected": lambda: refused(use=("aov", "spend")),
            "metric_not_in_document": lambda: refused(use=("nope",)),
            "metric_listed_twice": lambda: refused(manifest={"use": ["aov", "aov"]}),
            "use_empty": lambda: refused(manifest={"use": []}),
            "no_options": lambda: refused(manifest={"metrics": {}}),
            "options_without_window": lambda: refused(
                manifest={"metrics": {"aov": {"entity": "user"}}}
            ),
            "options_window_zero": lambda: refused(
                manifest={"metrics": {"aov": {"entity": "user", "window_days": 0}}}
            ),
            "options_window_null": lambda: refused(
                manifest={"metrics": {"aov": {"entity": "user", "window_days": None}}}
            ),
            "source_not_bound": lambda: refused(manifest={"sources": {}}),
            "source_bound_to_unknown": lambda: refused(manifest={"sources": {"orders": "nope"}}),
            "measure_not_bound": lambda: refused(manifest={"measures": {"revenue": "order"}}),
            "measure_bound_to_unknown_fact": lambda: refused(
                manifest={"measures": {"revenue": "refund", "order_count": "order"}}
            ),
            "entity_not_shared": lambda: refused(
                manifest={"metrics": {"aov": {"entity": "store", "window_days": 4}}}
            ),
            "entity_not_a_native_unit": lambda: refused(orders={"entities": ["order_id"]}),
            "other_event_time": lambda: refused(
                document=SHARED_DOCUMENT.replace("time: event_at", "time: ts")
            ),
            "other_sum_column": lambda: refused(
                document=SHARED_DOCUMENT.replace(
                    "{source: orders, sum: revenue}", "{source: orders, sum: amount}"
                )
            ),
            "sum_with_missing_zero": lambda: refused(
                orders={"facts": [{"name": "order", "column": "revenue", "missing": "zero"}]}
            ),
            "filter_dimension_without_property": lambda: refused(
                use=("web_share",), orders={"properties": []}
            ),
            "filter_dimension_other_type": lambda: refused(
                use=("web_share",),
                orders={"properties": [{"name": "channel", "column": "channel", "dtype": "int"}]},
            ),
            "population_other_entity": lambda: refused(
                use=("spend",),
                document=SHARED_DOCUMENT.replace(
                    "    row_key: user_id\n    entities: {user: user_id}",
                    "    row_key: user_id\n    entities: {user: user_id, shopper: user_id}",
                ).replace("{source: roster, entity: user}", "{source: roster, entity: shopper}"),
            ),
            "options_entity_differs_from_population": lambda: refused(
                use=("spend",),
                document=SHARED_DOCUMENT.replace(
                    "entities: {user: user_id}", "entities: {user: user_id, shopper: user_id}"
                ),
                manifest={"metrics": {"spend": {"entity": "shopper", "window_days": 4}}},
            ),
            "roster_table_not_a_dotted_name": lambda: refused(
                use=("spend",),
                document=SHARED_DOCUMENT.replace("table: enrolled", "table: a.b.c.d"),
            ),
            "also_declared_natively": lambda: check_files(
                shared_files({**shared_native(), "metrics": [metric("aov", **METRICS["revenue"])]})
            ),
            "document_syntax": lambda: refused(document="version: 1\nsources: [\n"),
            "document_unknown_reference": lambda: refused(
                document=SHARED_DOCUMENT.replace(
                    "formula: revenue / order_count", "formula: revenue / nope"
                )
            ),
            "document_wrong_version": lambda: refused(
                document=SHARED_DOCUMENT.replace("version: 1", "version: 2")
            ),
            "document_missing": lambda: check_files({"shop.yaml": shared_native()}),
            "document_outside_directory": lambda: refused(manifest={"file": "../elsewhere.yaml"}),
            "document_absolute": lambda: refused(manifest={"file": "/tmp/elsewhere.yaml"}),
            "document_is_the_native_file": lambda: refused(manifest={"file": "shop.yaml"}),
            "document_declares_an_include": lambda: refused(
                document=SHARED_DOCUMENT + "metric_definitions: {file: other.yaml, use: [aov]}\n"
            ),
            "block_not_a_mapping": lambda: check_files(
                shared_files({**shared_native(), "metric_definitions": 5})
            ),
            "block_unknown_key": lambda: refused(manifest={"surprise": 1}),
            "block_in_two_files": lambda: check_files(
                {
                    **shared_files(shared_native()),
                    "other.yaml": {"metric_definitions": shared_native()["metric_definitions"]},
                }
            ),
            "single_file_load": lambda: check_files(
                shared_files(shared_native()), target="shop.yaml"
            ),
            "document_in_subfolder": lambda: check_files(
                {
                    "shop.yaml": shared_native(manifest={"file": "shared/shop.metrics.yaml"}),
                    "shared/shop.metrics.yaml": SHARED_DOCUMENT,
                }
            ),
        }
    )


@call(
    "shared.checked_at_read", "row keys and the eligible roster are checked against the warehouse"
)
def shared_checked_at_read() -> Any:
    def reading(use: Sequence[str], change: Callable[[dict[str, Any]], Any], **parts: Any) -> Any:
        tables = shared_tables()
        change(tables)
        return advised(
            lambda: bound(
                shared_files(shared_native(use, **parts)),
                tables,
                lambda experiment, reader, _con, _path: {
                    "run": attempt(lambda: brief_rows(experiment, reader))
                },
            )
        )

    native_trigger = shared_native(("spend",), experiment={"trigger": "active"})
    native_trigger["exposures"].append({"name": "active", "fact": "order"})
    return {
        "trigger_declared": advised(
            lambda: bound(
                shared_files(native_trigger),
                shared_tables(),
                lambda experiment, reader, _con, _path: {
                    "run": attempt(lambda: brief_rows(experiment, reader))
                },
            )
        ),
        "clean_ratio": reading(("aov",), lambda tables: None),
        "duplicate_row_key": reading(
            ("aov",), lambda tables: tables["orders"].append(dict(tables["orders"][0]))
        ),
        "null_row_key": reading(
            ("aov",),
            lambda tables: tables["orders"].append({**tables["orders"][0], "order_id": None}),
        ),
        "roster_missing_a_unit": reading(("spend",), lambda tables: tables["enrolled"].pop()),
        "roster_with_an_extra_unit": reading(
            ("spend",), lambda tables: tables["enrolled"].append({"user_id": "u99"})
        ),
        "roster_duplicate_key": reading(
            ("bought",), lambda tables: tables["enrolled"].append({"user_id": "u00"})
        ),
        "roster_null_key": reading(
            ("bought",), lambda tables: tables["enrolled"].append({"user_id": None})
        ),
        "roster_table_missing": reading(("spend",), lambda tables: tables.pop("enrolled")),
        "roster_without_its_key_column": reading(
            ("spend",),
            lambda tables: tables.update(
                enrolled=[{"member": row["user_id"]} for row in tables["enrolled"]]
            ),
        ),
        "roster_key_of_another_type": reading(
            ("spend",),
            lambda tables: tables.update(
                enrolled=[{"user_id": index} for index, _ in enumerate(tables["enrolled"])]
            ),
        ),
        "row_key_not_projected": reading(
            ("aov",),
            lambda tables: None,
            orders={
                "sql": "SELECT 'order' AS event, user_id, event_at, revenue, channel FROM orders"
            },
        ),
        "null_event_time": reading(
            ("aov",),
            lambda tables: tables["orders"].append(
                {**tables["orders"][0], "order_id": "o999", "event_at": None}
            ),
        ),
        "ratio_needs_no_roster": reading(("aov",), lambda tables: tables.pop("enrolled")),
    }


# --------------------------------------------------------------------------------------
# Directed calls: behaviours that one call above sees alone, seen again on other inputs
# --------------------------------------------------------------------------------------


@call("directed.triggered_baseline", "planning baselines read from the triggered population")
def directed_triggered_baseline() -> Any:
    rows = [
        row
        for row in shop_rows(24)
        if not (row["event"] == "session" and row["user_id"] in ("u02", "u05", "u07", "u10"))
    ]
    cutoff = datetime(2025, 1, 31, 12, tzinfo=UTC)

    def body(experiment: Any, reader: Any, _con: Any, _path: Path) -> Any:
        return each(
            {
                "revenue": lambda: workflows.planning_baseline(experiment, reader, "revenue"),
                "purchased": lambda: workflows.planning_baseline(experiment, reader, "purchased"),
                "trigger_rates": lambda: workflows.trigger_rates(experiment, reader),
                "unit_counts": lambda: workflows.unit_counts(experiment, reader),
            }
        )

    return bound(
        {"shop.yaml": triggered()},
        {"events": events(rows)},
        body,
        source_snapshot_evidence=SourceSnapshotEvidence(
            observation_cutoff_ts=cutoff, complete_through_by_feed={"events": cutoff}
        ),
    )


@call("directed.day_edges_at_a_boundary", "exposure-instant and window-edge events at UTC+05:30")
def directed_day_edges_at_a_boundary() -> Any:
    # Local midnight at UTC+05:30 is 18:30 UTC. Exposures at 20:00Z on the 6th are local day 7.
    exposed = {name: at(6, 20) for name in ("c1", "c2", "c3", "t1", "t2", "t3")}
    micro = timedelta(microseconds=1)
    rows = cohort(
        exposed,
        purchases={
            "c1": [(at(6, 20), 100.0), (at(6, 20) + micro, 3.0)],
            "c2": [(at(8, 18, 30) - micro, 5.0), (at(8, 18, 30), 100.0)],
            "c3": [(at(7, 18, 30), 7.0)],
            "t1": [(at(6, 20) - micro, 100.0), (at(8, 18, 29, 59), 11.0)],
            "t2": [(at(8, 18, 30) - micro, 13.0)],
            "t3": [(at(8, 18, 30), 100.0)],
        },
    )
    for user, when in {
        "c1": at(7, 18, 30),  # first instant of local day 1: in the band [1, 3)
        "c2": at(7, 18, 30) - micro,  # last instant of day 0: before the band
        "t1": at(9, 18, 30) - micro,  # last instant of day 2: in the band
        "t2": at(9, 18, 30),  # first instant of day 3: after the band
    }.items():
        arm = "control" if user.startswith("c") else "treatment"
        rows.append(ev(user, arm, when, "session", duration=10))
    return small(
        [
            metric("revenue", window_days=2),
            metric("purchased", window_days=2),
            metric("returned"),
        ],
        rows=[*rows, LOADED],
        parts=("panel", "events"),
        experiment={"start": "2025-01-07", "end": "2025-01-07", "day_boundary": "UTC+05:30"},
    )


@call(
    "directed.boundaries_again",
    "a version edge, a NULL at the exposure instant, many keys, long names",
)
def directed_boundaries_again() -> Any:
    base = dim_tables()
    second = at(
        9, 13, 2
    )  # unit 2's second purchase: exposure on the 8th at 09:02, plus a day and 4 h
    plans = [
        {**row, "valid_to": second} if row["user_id"] == "u02" else row for row in base["plans"]
    ]
    plans.append({"user_id": "u02", "plan": "team", "valid_from": second, "valid_to": None})

    def long_names() -> Any:
        prefix = "revenue_per_visiting_customer_in_the_first_four_days_after_"
        names = {prefix + "seeing_the_page": "revenue", prefix + "seeing_the_price": "orders"}

        def body(experiment: Any, reader: Any, con: Any, _path: Path) -> Any:
            workflows.materialize(experiment, reader)
            return {
                "tables": temp_roles(con.list_tables()),
                "distinct_tables": len(set(con.list_tables())),
                "rows": attempt(lambda: first_rows(experiment, reader)),
            }

        return bound(
            {"shop.yaml": shop([metric(name, **METRICS[kind]) for name, kind in names.items()])},
            shop_tables(),
            body,
        )

    return {
        "version_changes_at_a_purchase": joined(
            DIM_PLANS, tables={**base, "plans": pa.Table.from_pylist(plans, schema=PLAN_SCHEMA)}
        ),
        "null_at_instant_zero_policy": null_study("zero", "at_exposure_instant", values=True),
        "null_at_instant_error_policy": null_study("error", "at_exposure_instant"),
        "eight_foreign_keys": advised(
            lambda: small(
                ("revenue",),
                rows=[
                    {**row, "experiment_id": f"k{row['user_id'][1:]}"}
                    if row["user_id"] != "background"
                    else row
                    for row in shop_rows(8)
                ],
                panels=(),
                sql=(),
            )
        ),
        "two_long_metric_names": long_names(),
    }


@call("directed.catalog_payload_edited", "an offline catalog whose saved experiment was edited")
def directed_catalog_payload_edited() -> Any:
    def reopened(edit: Callable[[dict[str, Any]], Any]) -> Any:
        def inside(root: Path) -> Any:
            directory = write_definitions(root / "definitions", {"shop.yaml": shop()})
            catalog = root / "cache" / "experiments.json"
            options = {"experiment_name": "shop", "catalog_path": catalog}
            online, reader = from_definitions(directory, warehouse(shop_tables()), **options)
            reader.close()
            content = json.loads(catalog.read_text())
            edit(content["experiments"]["shop"])
            catalog.write_text(json.dumps(content))
            offline, _reader = from_definitions(directory, **options)
            return {
                "experiment_id": offline.experiment_id,
                "hash_equal": offline.hash() == online.hash(),
            }

        return attempt(lambda: in_tmp(inside))

    return {
        "untouched": reopened(lambda _payload: None),
        "other_experiment_id": reopened(lambda payload: payload.update(experiment_id="x")),
    }


@call("directed.treatment_windows_open", "an arm enrolled in time whose windows are not over")
def directed_treatment_windows_open() -> Any:
    late = [
        {**row, "ts": row["ts"] + timedelta(days=3)} if row["group_id"] == "treatment" else row
        for row in shop_rows(12)
    ]
    return advised(
        lambda: shop_study(
            (metric("revenue", window_days=4), metric("purchased", window_days=4), "order_value"),
            tables={"events": events(late)},
            experiment={"end": "2025-01-11", "observation_end": "2025-01-11"},
            reading={"sql": ("summary",)},
        )
    )


@call("directed.covariate_not_finite", "one infinite or NaN covariate, by method")
def directed_covariate_not_finite() -> Any:
    named = {"name": "score", "kind": "continuous"}
    methods = {
        "one": {"name": "cuped", "variance_reduction": "cuped", "covariates": [named]},
        "several": {
            "name": "linear",
            "variance_reduction": "cuped_multicovariate",
            "covariates": [named, {"name": "tier", "kind": "continuous"}],
        },
    }
    properties = [{**item, "as_of": "static"} for item in PROPERTIES]
    return {
        f"{method}:{value}": advised(
            lambda m=method, v=value: shop_study(
                ("revenue",),
                source={"properties": properties},
                plan={"primary": [{"metric": "revenue", "decision_method": methods[m]}]},
                experiment=SHORT,
                tables={
                    "events": events(
                        [
                            {**row, "score": float(v)} if row["user_id"] == "u03" else row
                            for row in shop_rows(12)
                        ]
                    )
                },
                reading={"sql": ()},
            )
        )
        for method in methods
        for value in ("inf", "nan")
    }


sys.exit(main(sys.argv[1:], CALLS, __doc__))
