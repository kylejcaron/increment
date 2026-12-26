"""Snapshot of the public behaviour of the warehouse definitions reader in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as
``pilot/cases/warehouse_reader_old.json.xz``; a path ending in ``.xz`` is written and read
compressed. Each immediately-called lambda in a loop is marked for the linter. Recording,
comparing and the command line are shared with the other reference scripts: ``_record.py``
beside this file.

    python warehouse_reader_old.py write <path.json>   record every call's public output
    python warehouse_reader_old.py compare <path>      recompute and print every difference; exit 1 if any
    python warehouse_reader_old.py list                print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

Scope: the reader that ``from_definitions`` binds to a connection (what ``run`` and the
``workflows`` calls compute from raw events: enrollment, windows, censoring, how far each fact
is loaded, NULL policies, triggers, clusters, captured and live reads) and the CUPED routes on
it (the implicit pre-period covariate, property and measure bindings, missing-value policies,
several and categorical covariates), on an in-memory DuckDB database. Loading and validating
YAML and the panel SQL belong to the lane ``warehouse_defs``; the CUPED estimators on
dataframes to the lane ``cuped``.

Only public entry points are imported: ``increment``, ``increment.query``,
``increment.workflows``, ``increment.estimators`` (for ``sitewide``), ``increment.artifacts``
(for ``SourceSnapshotEvidence`` and one published artifact) and ``increment.evidence`` (for
``SequentialCaptureRequest``). Inputs are literal or seeded; every
definitions directory, catalog and exported file lives in a temporary directory whose path is
replaced by ``<tmp>`` in what is recorded. Nothing touches the network or a warehouse outside
the process.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import json
import os
import random
import re
import statistics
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
import pyarrow.parquet as pq
import yaml

from increment import (
    AnalysisPlan,
    CupedCovariate,
    CupedCovariateBinding,
    Method,
    MetricSpec,
    View,
    estimators,
    from_definitions,
    from_frame,
    from_moments,
    from_unit_day_artifact,
    query,
    run,
    workflows,
)
from increment.artifacts import (
    SourceSnapshotEvidence,
    WarehouseArtifactStore,
    artifact_context,
    publish_unit_day_artifact,
    unit_day_artifact_extension_catalog,
)
from increment.evidence import SequentialCaptureRequest

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()

C, T = "control", "treatment"


# --------------------------------------------------------------------------------------
# Shared helpers: temporary definitions, an in-memory warehouse, and what a user reads.
# --------------------------------------------------------------------------------------

TMP = "<tmp>"
# Free-form text carried inside a refusal's or a warning's context. A value under one of
# these keys is recorded as present, with the ISO dates it names, when it reads as a sentence
# (it holds a space); a value without a space is an identifier and is kept.
_CONTEXT_PROSE = frozenset(
    {"error", "detail", "reason", "parse_exc", "route", "cause", "finding", "suffix"}
)
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
# An identifier drawn at random for each capture (32 hex digits), not a content digest.
_DRAWN_ID = re.compile(r"^[0-9a-f]{32}$")
_CONTEXT_KEYS = frozenset(
    {
        "context",
        "failure_context",
        "sampling_reason_context",
        "posterior_reason_context",
        "absolute_error_context",
        "relative_error_context",
        "decision_scope_reason_context",
        "integrity_context",
        "weight_diagnostics_reason_context",
    }
)


def _prose(value: Any) -> Any:
    if not isinstance(value, str) or " " not in value:
        return value
    dates = sorted(set(_ISO_DATE.findall(value)))
    return "<prose present>" if not dates else f"<prose present: {', '.join(dates)}>"


def _clean(value: Any, needles: Sequence[str], *, in_context: bool = False) -> Any:
    if isinstance(value, str):
        for needle in needles:
            value = value.replace(needle, TMP)
        return "<drawn id>" if _DRAWN_ID.match(value) else value
    if isinstance(value, list):
        return [_clean(item, needles, in_context=in_context) for item in value]
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            inside = in_context or key in _CONTEXT_KEYS
            if inside and key in _CONTEXT_PROSE:
                out[key] = _prose(_clean(item, needles))
            else:
                out[_clean(key, needles)] = _clean(item, needles, in_context=inside)
        return out
    return value


def with_warnings(body: Callable[[], Any]) -> Any:
    """``body()``, with the code and context of every coded warning it raised under ``warned``.

    The shared recorder keeps a warning's class and code only. The warnings are raised again
    so that it still sees them; an error raised by ``body`` is recorded beside them.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            out = body()
        except Exception as error:
            out = {"$raised": raised(error)}
        seen = list(caught)
    coded = []
    for item in seen:
        warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)
        if type(item.message).__module__.startswith("increment"):
            context = getattr(item.message, "context", None)
            coded.append(
                {
                    "code": str(getattr(item.message, "code", "")),
                    "context": norm(dict(context)) if isinstance(context, Mapping) else None,
                }
            )
    if isinstance(out, dict) and coded:
        out = {**out, "warned": sorted(coded, key=lambda item: json.dumps(item, sort_keys=True))}
    return out


def in_tmp(body: Callable[[Path], Any]) -> Any:
    """Record ``body(root)`` on a fresh temporary directory, with its path replaced by ``<tmp>``."""
    with TemporaryDirectory() as name:
        root = Path(name).resolve()
        needles = sorted({str(root), name, os.path.realpath(name)}, key=len, reverse=True)
        return _clean(attempt(lambda: with_warnings(lambda: body(root))), needles)


def write_definitions(directory: Path, files: Mapping[str, Any]) -> Path:
    """Write ``{relative name: YAML text, or a mapping dumped as YAML}`` and return the directory."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        text = content if isinstance(content, str) else yaml.safe_dump(content, sort_keys=False)
        (directory / name).write_text(text, encoding="utf-8")
    return directory


def warehouse(tables: Mapping[str, Any]) -> Any:
    """An in-memory DuckDB connection holding ``{name: Arrow table}``.

    A dotted name places the table in that database, created on first use. The connection
    runs on one thread: with several, DuckDB adds doubles in an order that changes from run
    to run, and the last digits of every sum with it.
    """
    con = ibis.duckdb.connect()
    con.raw_sql("SET threads TO 1")
    made: set[str] = set()
    for name, table in tables.items():
        database, _, bare = name.rpartition(".")
        if database and database not in made:
            con.create_database(database)
            made.add(database)
        con.create_table(bare, table, database=database or None)
    return con


def _row_key(row: Mapping[str, Any]) -> str:
    """A row's labels and counts, without its floats: what orders rows whatever their digits."""
    kept = {
        name: value
        for name, value in row.items()
        if not (isinstance(value, str) and value.startswith("float:"))
    }
    return json.dumps(kept, sort_keys=True, default=str)


def rows_of(table: pa.Table, columns: Sequence[str] | None = None) -> dict[str, Any]:
    """The rows of an Arrow table in a canonical order, optionally only some columns.

    A warehouse returns rows in no particular order, so they are sorted by their labels and
    counts.
    """
    names = [c for c in table.column_names if columns is None or c in columns]
    rows = [norm({name: row[name] for name in names}) for row in table.to_pylist()]
    rows.sort(key=_row_key)
    return {"$columns": names, "$rows": rows}


def ordered(value: Any) -> Any:
    """``value`` with every table inside it, recorded or not, put in canonical row order."""
    if isinstance(value, pa.Table):
        return rows_of(value)
    if isinstance(value, Mapping):
        if set(value) == {"$columns", "$rows"}:
            return {"$columns": value["$columns"], "$rows": sorted(value["$rows"], key=_row_key)}
        return {key: ordered(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [ordered(item) for item in value]
    return value


# The numeric columns of an exported moments cube; the declarations it repeats on every row
# (``decision_plan``, ``source_identity``, ``assignment_counts``) are left to ``export.*``.
MOMENT_COLUMNS = (
    "metric",
    "group_id",
    "x_role",
    "n",
    "successes",
    "ref_y",
    "cy1",
    "cy2",
    "ref_x",
    "cx1",
    "cx2",
    "cxy",
    "cxden",
    "ref_den",
    "cden1",
    "cden2",
    "cyden",
    "moments_format",
)


def exported(experiment: Any, reader: Any, columns: Sequence[str] | None = MOMENT_COLUMNS) -> Any:
    """The rows ``workflows.export_moments`` writes for the experiment: its per-arm moments."""
    with TemporaryDirectory() as name:
        path = Path(name) / "moments.parquet"
        workflows.export_moments(experiment, reader, path)
        return rows_of(pq.read_table(path), columns)


def summary_rows(experiment: Any, reader: Any, con: Any) -> dict[str, Any]:
    """Each ``summary_sql`` preview run on the connection: the group moments the reader reduces to."""
    return {
        name: attempt(lambda text=text: rows_of(con.sql(text).to_pyarrow()))
        for name, text in query.summary_sql(experiment, reader).items()
    }


def read(
    experiment: Any,
    reader: Any,
    con: Any = None,
    *,
    run_options: Mapping[str, Any] | None = None,
    backend: str = "polars",
    views: Sequence[Any] = (),
    metadata: bool = False,
    counts: bool = True,
    moments: bool = False,
    summary: bool = False,
    then: Callable[[Any, Any, Any, Any], Any] | None = None,
) -> dict[str, Any]:
    """Run the experiment and record the readout, effects, decisions and enrolled counts.

    With ``views`` the experiment is given those views beside the whole-window one and each
    is read. ``moments`` adds the exported per-arm moments, ``summary`` the executed
    ``summary_sql`` previews. ``then(experiment, reader, result, con)`` adds whatever else the
    call reads while the reader is open; ``result`` is None when the run refused.
    """
    out: dict[str, Any] = {}
    result = None
    if views:
        experiment = experiment.with_views(*views)
    try:
        result = run(experiment, reader, **dict(run_options or {}))
    except Exception as error:
        out["run"] = {"$raised": raised(error)}
    else:
        whole = (View.overall(),) if views else ()
        out["readout"] = attempt(lambda: result.readout(*whole).to_frame(backend=backend))
        for index, view in enumerate(views):
            out[f"readout:{index}"] = attempt(
                lambda v=view: result.readout(v).to_frame(backend=backend)
            )
        out["effects"] = attempt(lambda: result.effects)
        out["decisions"] = attempt(lambda: result.decisions)
        if metadata:
            out["metadata"] = attempt(lambda: result.metadata)
    if counts:
        out["unit_counts"] = attempt(lambda: workflows.unit_counts(experiment, reader))
    if moments:
        out["moments"] = attempt(lambda: exported(experiment, reader))
    if summary:
        out["summary_sql"] = attempt(lambda: summary_rows(experiment, reader, con))
    if then is not None:
        out["then"] = attempt(lambda: ordered(then(experiment, reader, result, con)))
    return out


def bound(
    files: Mapping[str, Any],
    tables: Mapping[str, Any],
    body: Callable[[Any, Any, Any, Path], Any],
    **binding: Any,
) -> Any:
    """Bind definitions to a fresh warehouse and record ``body(experiment, reader, con, root)``."""

    def inside(root: Path) -> Any:
        path = write_definitions(root / "definitions", files)
        con = warehouse(tables)
        try:
            experiment, reader = from_definitions(path, con, **binding)
            with reader:
                return body(experiment, reader, con, root)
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
    """Bind, run and read one experiment on one warehouse."""
    return bound(
        files,
        tables,
        lambda experiment, reader, con, _root: read(experiment, reader, con, **reading),
        **dict(binding or {}),
    )


# The readout columns two paths must agree on for the same per-unit data.
PARITY_COLUMNS = (
    "n_control",
    "n_treat",
    "mean_control",
    "mean_treat",
    "lift",
    "lb",
    "ub",
    "abs_diff",
    "abs_se",
    "abs_lb",
    "abs_ub",
    "p_value",
    "reference_df",
    "failure_code",
)


def agreement(left: Any, right: Any, *, rel: float = 1e-9) -> Any:
    """Where two recorded readouts differ: rows matched by metric, arm and method.

    Numbers are compared at a relative tolerance of ``rel`` (absolute below 1), everything
    else exactly. Returns the number of rows compared, the rows only one side has, and every
    differing (row, column).
    """

    def keyed(recorded: Any) -> dict[tuple[Any, ...], dict[str, Any]]:
        rows = recorded["readout"]["$rows"]
        return {(row["metric"], row["group_id"], row["method"]): row for row in rows}

    def number(value: Any) -> Any:
        return float(value[6:]) if isinstance(value, str) and value.startswith("float:") else value

    try:
        a, b = keyed(left), keyed(right)
    except (KeyError, TypeError):
        return {"comparable": False}
    differences = []
    unmatched = [list(key) for key in sorted(a.keys() ^ b.keys(), key=repr)]
    for key in sorted(a.keys() & b.keys(), key=repr):
        for column in PARITY_COLUMNS:
            x, y = number(a[key].get(column)), number(b[key].get(column))
            if isinstance(x, float) and isinstance(y, float):
                same = x == y or abs(x - y) <= rel * max(1.0, abs(x), abs(y))
            else:
                same = x == y
            if not same:
                differences.append([list(key), column])
    return {
        "comparable": True,
        "rows": len(a.keys() & b.keys()),
        "unmatched": unmatched,
        "differences": differences,
    }


# --------------------------------------------------------------------------------------
# The market fixture: seeded per-unit truth, its event log, and the matching unit summary.
# ``random.Random.random`` and ``NormalDist.inv_cdf`` are fixed algorithms.
# --------------------------------------------------------------------------------------

_NORMAL = statistics.NormalDist()
DAY0 = datetime(2025, 3, 3, 9, 0)
LOADED = datetime(2025, 3, 31, 12, 0)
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
        ("tenure", pa.float64()),
        ("region", pa.string()),
        ("score", pa.float64()),
        ("country", pa.string()),
    ]
)


def _eighths(value: float) -> float:
    return round(value * 8) / 8


def market_units(
    n: int | None = None,
    seed: int = 7,
    *,
    arms: Sequence[str] = (C, T),
    effect: float = 1.5,
    stores: int = 8,
) -> list[dict[str, Any]]:
    """The per-unit truth: arm, exposure instant, covariates, and the events that follow.

    Unit ``i`` is in arm ``i mod len(arms)``, the ``j``-th of its arm, and in a store that holds
    one arm only. By default an arm has 32 units. The bits of ``j`` place it: exposed on day
    ``j mod 2`` of the window at 09:00 plus ``i`` minutes, triggering when bit 1 is clear, in a
    country and a region by its higher bits. ``pre`` are its purchases in the fortnight before
    exposure, ``post`` those in the week after; ``revenue`` follows ``pre_revenue``, ``tenure``
    and the region with noise, so the covariates predict it.

    Arms, exposure days, the triggered half, countries, regions and stores all hold a power of
    two of units, and every amount is a multiple of 1/8. An arm's mean and its centered sums
    are then exact in binary whatever order the warehouse adds them in, which is what makes
    two runs of today's package agree to the last digit.
    """
    rng = random.Random(seed)
    n = 32 * len(arms) if n is None else n

    def normal() -> float:
        return _NORMAL.inv_cdf(min(max(rng.random(), 1e-12), 1 - 1e-12))

    out = []
    for i in range(n):
        arm_index, j = i % len(arms), i // len(arms)
        arm = arms[arm_index]
        exposed = DAY0 + timedelta(days=j % 2, minutes=i)
        tenure = _eighths(100.0 + 15.0 * normal())
        region = ("east", "east", "west", "north")[(j + (j >> 2)) & 3]
        pre = [_eighths(4.0 + 3.0 * rng.random()) for _ in range(int(rng.random() * 3))]
        level = (
            6.0
            + 0.9 * sum(pre)
            + 0.05 * (tenure - 100.0)
            + {"east": 0.0, "west": 1.5, "north": -1.0}[region]
            + (effect if arm_index else 0.0)
            + normal()
        )
        orders = int(rng.random() * 4)
        share = [rng.random() + 0.25 for _ in range(orders)]
        post = [_eighths(max(level, 1.0) * part / sum(share)) for part in share]
        sessions = [5 * (1 + int(rng.random() * 12)) for _ in range(1 + int(rng.random() * 3))]
        out.append(
            {
                "user_id": f"u{i:03d}",
                "arm": arm,
                "store_id": f"s{arm_index}{j % stores:02d}",
                "exposed": exposed,
                "tenure": tenure,
                "region": region,
                "country": ("US", "US", "GB", "DE")[(j >> 2) & 3],
                "score": _eighths(6.0 + 0.9 * sum(pre) + 0.05 * (tenure - 100.0)),
                "pre": pre,
                "post": post,
                "sessions": sessions,
                "triggered": (j >> 1) & 1 == 0,
            }
        )
    return out


def market_rows(
    units: Sequence[Mapping[str, Any]],
    *,
    experiment: str | None = "market",
    loaded: datetime | None = LOADED,
    profile_only: bool = False,
) -> list[dict[str, Any]]:
    """The event log of the units: profile, pre-period purchases, exposure, then activity.

    A unit's ``k``-th purchase after exposure falls ``k`` days and ``3 + k`` hours later, its
    sessions on days 0 to 2, its checkout view two hours after exposure. Every row of a unit
    carries its tenure, region and score; with ``profile_only`` only the profile row, twenty
    days before exposure, does. A background user outside every experiment carries one event
    of each kind at ``loaded``, so each fact is loaded through that date.
    """
    rows: list[dict[str, Any]] = []

    def add(unit: Mapping[str, Any] | None, at: datetime, event: str, **values: Any) -> None:
        row = dict.fromkeys(EVENT_SCHEMA.names)
        row.update(ts=at, event=event)
        if unit is None:
            row["user_id"] = "background"
        else:
            row.update(user_id=unit["user_id"], store_id=unit["store_id"], country=unit["country"])
            if not profile_only or event == "profile":
                row.update(tenure=unit["tenure"], region=unit["region"], score=unit["score"])
        row.update(values)
        rows.append(row)

    for unit in units:
        exposed = unit["exposed"]
        add(unit, exposed - timedelta(days=20), "profile")
        for k, amount in enumerate(unit["pre"]):
            add(unit, exposed - timedelta(days=2 + 3 * k, hours=1), "purchase", revenue=amount)
        add(unit, exposed, "page_view", experiment_id=experiment, group_id=unit["arm"])
        if unit["triggered"]:
            add(unit, exposed + timedelta(hours=2), "checkout_view")
        for k, amount in enumerate(unit["post"]):
            add(unit, exposed + timedelta(days=k, hours=3 + k), "purchase", revenue=amount)
        for k, minutes in enumerate(unit["sessions"]):
            add(unit, exposed + timedelta(days=k, hours=1), "session", duration=minutes)
    if loaded is not None:
        for event, values in (
            ("page_view", {}),
            ("checkout_view", {}),
            ("profile", {}),
            ("purchase", {"revenue": 1.0}),
            ("session", {"duration": 5}),
        ):
            add(None, loaded, event, **values)
    return rows


def events(rows: Sequence[Mapping[str, Any]], schema: pa.Schema = EVENT_SCHEMA) -> pa.Table:
    """Rows as an Arrow table with the fixture's column types, so an all-NULL column keeps its type."""
    return pa.Table.from_pylist(list(rows), schema=schema)


def market_tables(
    units: Sequence[Mapping[str, Any]] | None = None, **options: Any
) -> dict[str, Any]:
    return {"events": events(market_rows(market_units() if units is None else units, **options))}


def market_summary(units: Sequence[Mapping[str, Any]]) -> pa.Table:
    """The same units as one row each: what the dataframe path is given for the same data."""
    return pa.Table.from_pylist(
        [
            {
                "user_id": unit["user_id"],
                "variant": unit["arm"],
                "store_id": unit["store_id"],
                "revenue": float(sum(unit["post"])),
                "orders": len(unit["post"]),
                "purchased": int(bool(unit["post"])),
                "minutes": sum(unit["sessions"]),
                "pre_revenue": float(sum(unit["pre"])),
                "pre_orders": len(unit["pre"]),
                "pre_purchased": int(bool(unit["pre"])),
                "tenure": unit["tenure"],
                "region": unit["region"],
                "score": unit["score"],
            }
            for unit in units
        ]
    )


def market_panel(units: Sequence[Mapping[str, Any]]) -> pa.Table:
    """The same units as one row per unit per active day, with an anchor row on the exposure day."""
    rows = []
    for unit in units:
        day0 = unit["exposed"].date()
        days: dict[Any, dict[str, Any]] = {day0: {"revenue": 0.0, "orders": 0, "minutes": 0}}
        for k, amount in enumerate(unit["post"]):
            at = (unit["exposed"] + timedelta(days=k, hours=3 + k)).date()
            cell = days.setdefault(at, {"revenue": 0.0, "orders": 0, "minutes": 0})
            cell["revenue"] += amount
            cell["orders"] += 1
        for k, minutes in enumerate(unit["sessions"]):
            at = (unit["exposed"] + timedelta(days=k, hours=1)).date()
            days.setdefault(at, {"revenue": 0.0, "orders": 0, "minutes": 0})["minutes"] += minutes
        for at, cell in sorted(days.items()):
            rows.append(
                {
                    "user_id": unit["user_id"],
                    "variant": unit["arm"],
                    "date": at,
                    "exposure_date": day0,
                    **cell,
                    "pre_revenue": float(sum(unit["pre"])),
                    "tenure": unit["tenure"],
                    "region": unit["region"],
                    "score": unit["score"],
                }
            )
    return pa.Table.from_pylist(rows)


PROPERTIES = [
    {"name": "tenure", "column": "tenure", "dtype": "float", "as_of": "pre_exposure"},
    {"name": "region", "column": "region", "dtype": "string", "as_of": "pre_exposure"},
    {"name": "score", "column": "score", "dtype": "float", "as_of": "pre_exposure"},
    {"name": "country", "column": "country", "dtype": "string", "as_of": "static"},
]
FACTS = [
    {"name": "page_view", "column": None},
    {"name": "checkout_view", "column": None},
    {"name": "profile", "column": None},
    {"name": "purchase", "column": "revenue"},
    {"name": "session", "column": "duration"},
]
METRICS: dict[str, dict[str, Any]] = {
    "revenue": {"type": "mean", "fact": "purchase", "aggregation": "sum", "window_days": 7},
    "orders": {"type": "mean", "fact": "purchase", "aggregation": "count", "window_days": 7},
    "purchased": {"type": "conversion", "fact": "purchase", "window_days": 7},
    "order_value": {
        "type": "ratio",
        "numerator": {"fact": "purchase", "aggregation": "sum", "window_days": 7},
        "denominator": {"fact": "purchase", "aggregation": "count", "window_days": 7},
    },
    "minutes": {"type": "mean", "fact": "session", "aggregation": "sum", "window_days": 7},
    "returned": {"type": "retention", "fact": "session", "threshold_days": [1, 3]},
}


def metric(name: str, **overrides: Any) -> dict[str, Any]:
    """A metric declaration of the market catalogue, by name, with fields replaced or added."""
    return {"name": name, "entity": "user_id", **METRICS.get(name, {}), **overrides}


def market(
    metrics: Sequence[str | Mapping[str, Any]] = ("revenue",),
    *,
    plan: Mapping[str, Any] | None = None,
    source: Mapping[str, Any] | None = None,
    facts: Sequence[Mapping[str, Any]] | None = None,
    experiment: Mapping[str, Any] | None = None,
    exposure: Mapping[str, Any] | None = None,
    exposures: Sequence[Mapping[str, Any]] = (),
    sources: Sequence[Mapping[str, Any]] = (),
    drop: Sequence[str] = (),
    **top: Any,
) -> dict[str, Any]:
    """Definitions over the market events, as one mapping; keyword arguments replace its parts."""
    declared = [metric(m) if isinstance(m, str) else dict(m) for m in metrics]
    definition: dict[str, Any] = {
        "name": "market",
        "exposure": "enrolled",
        "unit": "user_id",
        "start": "2025-03-03",
        "end": "2025-03-05",
        "observation_end": "2025-03-14",
        "control_group": C,
        "plan": dict(plan) if plan is not None else {"primary": [m["name"] for m in declared]},
        **dict(experiment or {}),
    }
    for key in drop:
        definition.pop(key, None)
    return {
        "dialect": "duckdb",
        "fact_sources": [
            {
                "name": "events",
                "sql": "SELECT * FROM events",
                "timestamp_column": "ts",
                "entities": ["user_id"],
                "facts": [dict(item) for item in (FACTS if facts is None else facts)],
                "properties": [dict(item) for item in PROPERTIES],
                **dict(source or {}),
            },
            *[dict(item) for item in sources],
        ],
        "exposures": [
            {"name": "enrolled", "fact": "page_view", **dict(exposure or {})},
            *[dict(item) for item in exposures],
        ],
        "metrics": declared,
        "experiments": [definition],
        **top,
    }


def market_study(
    metrics: Sequence[str | Mapping[str, Any]] = ("revenue",),
    *,
    units: Sequence[Mapping[str, Any]] | None = None,
    rows: Mapping[str, Any] | None = None,
    tables: Mapping[str, Any] | None = None,
    binding: Mapping[str, Any] | None = None,
    reading: Mapping[str, Any] | None = None,
    **definition: Any,
) -> Any:
    """The market definitions bound to the market events, run and read."""
    return study(
        {"market.yaml": market(metrics, **definition)},
        dict(tables) if tables is not None else market_tables(units, **dict(rows or {})),
        binding=binding,
        **dict(reading or {}),
    )


def frame_study(
    units: Sequence[Mapping[str, Any]],
    metrics: Sequence[Any],
    *,
    reading: Mapping[str, Any] | None = None,
    **binding: Any,
) -> Any:
    """The same units through the dataframe path: one row per unit, bound, run and read.

    Every metric is a primary, as in the definitions it is compared with.
    """
    options = {"shape": "summary", "unit": "user_id", "group": "variant", "control": C}
    options.update(binding)

    options.setdefault("plan", AnalysisPlan(primary=tuple(spec.name for spec in metrics)))

    def inside() -> Any:
        experiment, reader = from_frame(market_summary(units), metrics=list(metrics), **options)
        with reader:
            return read(experiment, reader, counts=False, **dict(reading or {}))

    return attempt(lambda: with_warnings(inside))


def panel_study(units: Sequence[Mapping[str, Any]], metrics: Sequence[Any]) -> Any:
    """The same units through the dataframe path as one row per unit per day."""

    def inside() -> Any:
        experiment, reader = from_frame(
            market_panel(units),
            metrics=list(metrics),
            plan=AnalysisPlan(primary=tuple(spec.name for spec in metrics)),
            shape="panel",
            unit="user_id",
            group="variant",
            control=C,
            date="date",
            exposure_date="exposure_date",
            observation_end="2025-03-14",
        )
        with reader:
            return read(experiment, reader, counts=False)

    return attempt(lambda: with_warnings(inside))


def both_paths(
    units: Sequence[Mapping[str, Any]],
    declared: Mapping[str, Any],
    specs: Sequence[Any],
    *,
    reading: Mapping[str, Any] | None = None,
    frame: Mapping[str, Any] | None = None,
    panel: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """The same units through definitions and through a unit summary, and where they differ.

    ``panel`` names the metrics also put through a unit panel of the same units.
    """
    native = market_study(units=units, reading=reading, **declared)
    oracle = frame_study(units, specs, **dict(frame or {}))
    out = {"definitions": native, "unit_summary": oracle, "agreement": agreement(native, oracle)}
    if panel is not None:
        # Fewer metrics share the primary role on the panel, so it is compared with a unit
        # summary of those metrics alone.
        out["unit_panel"] = panel_study(units, panel)
        out["agreement:unit_panel"] = agreement(out["unit_panel"], frame_study(units, panel))
    return out


# Plan entries and method declarations, as YAML mappings.
CUPED = {"name": "cuped", "variance_reduction": "cuped"}
UNADJUSTED = {"name": "unadjusted"}


def covariate(name: str, kind: str = "continuous", **more: Any) -> dict[str, Any]:
    return {"name": name, "kind": kind, **more}


def scalar(bound_to: Mapping[str, Any] | None = None, name: str = "cuped") -> dict[str, Any]:
    """A scalar CUPED method: the implicit pre-period covariate, or the one given."""
    method: dict[str, Any] = {"name": name, "variance_reduction": "cuped"}
    if bound_to is not None:
        method["covariates"] = [dict(bound_to)]
    return method


def linear(*covariates: Mapping[str, Any], name: str = "linear") -> dict[str, Any]:
    """A multicovariate CUPED method over the covariates given."""
    return {
        "name": name,
        "variance_reduction": "cuped_multicovariate",
        "covariates": [dict(item) for item in covariates],
    }


def entry(
    name: str,
    decision: Mapping[str, Any] | None = None,
    sensitivity: Sequence[Mapping[str, Any]] = (),
    **more: Any,
) -> dict[str, Any]:
    """A plan entry binding methods to one metric."""
    out: dict[str, Any] = {"metric": name}
    if decision is not None:
        out["decision_method"] = dict(decision)
    if sensitivity:
        out["sensitivity_methods"] = [dict(item) for item in sensitivity]
    return {**out, **more}


def primary(name: str, decision: Mapping[str, Any] | None = None, *more: Any, **options: Any):
    return {"primary": entry(name, decision, *more, **options)}


TENURE, REGION, SCORE = covariate("tenure"), covariate("region", "categorical"), covariate("score")
PRE_ORDERS = covariate(
    "pre_orders", missing="zero", measure={"fact": "purchase", "aggregation": "count"}
)
FORTNIGHT = {"n_pre_periods": 14}
INDEPENDENT = {"allocation": {C: 0.5, T: 0.5}, "allocation_scheme": "independent"}
EVIDENCE_AT = datetime(2025, 3, 31, 12, 0, tzinfo=UTC)


def snapshot_evidence(feeds: Mapping[str, datetime | None] | None = None) -> Any:
    """Upstream evidence that the event feed is complete through the fixture's last load."""
    return SourceSnapshotEvidence(EVIDENCE_AT, {"events": EVIDENCE_AT} if feeds is None else feeds)


TRIGGERED = {
    "exposures": [{"name": "checkout", "fact": "checkout_view"}],
    "experiment": {"trigger": "checkout"},
}


# A small literal log for edges: three units an arm, all exposed at one instant.
NOON = datetime(2025, 3, 3, 12, 0)
MIDNIGHT = datetime(2025, 3, 3)
TICK = timedelta(microseconds=1)


def small_rows(
    activity: Callable[[int, datetime], Sequence[tuple[datetime, str, Mapping[str, Any]]]],
    *,
    per_arm: int = 4,
    exposed: datetime = NOON,
    loaded: datetime | None = LOADED,
    exposure_values: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Units ``c1..`` and ``t1..`` exposed at ``exposed``, each with ``activity(m, exposed)``.

    ``m`` is the unit's multiplier (control 1 to 4, treatment 3 to 6 at four an arm), so an
    activity that scales its amounts by ``m`` gives arms different means and no arm a zero
    variance. Amounts that are distinct powers of two times ``m`` show in an arm's mean which
    events counted: the control mean is 2.5 times the sum of the powers that counted.
    """
    rows: list[dict[str, Any]] = []

    def add(user: str, store: str | None, at: datetime, event: str, **values: Any) -> None:
        row = dict.fromkeys(EVENT_SCHEMA.names)
        row.update(user_id=user, store_id=store, ts=at, event=event)
        row.update(values)
        rows.append(row)

    for a, arm in enumerate((C, T)):
        for k in range(1, per_arm + 1):
            user, store = f"{arm[0]}{k}", f"s{a}{k % 2}"
            add(
                user,
                store,
                exposed,
                "page_view",
                experiment_id="market",
                group_id=arm,
                **dict(exposure_values or {}),
            )
            for at, event, values in activity(k + 2 * a, exposed):
                add(user, store, at, event, **values)
    if loaded is not None:
        for event, values in (
            ("page_view", {}),
            ("checkout_view", {}),
            ("profile", {}),
            ("purchase", {"revenue": 1.0}),
            ("session", {"duration": 5}),
        ):
            add("background", None, loaded, event, **values)
    return rows


def small_tables(activity: Any, **options: Any) -> dict[str, Any]:
    return {"events": events(small_rows(activity, **options))}


def flags(m: int, *moments: datetime, event: str = "purchase") -> list[tuple[Any, ...]]:
    """One purchase at each instant, worth ``m`` times 1, 2, 4, ... in the order given."""
    return [(at, event, {"revenue": float(m * 2**i)}) for i, at in enumerate(moments)]


# --------------------------------------------------------------------------------------
# Documented examples: docs/guides/data-model.md, docs/reference/warehouse-definitions.md,
# docs/reference/variance-reduction.md, docs/guides/cuped.md, docs/guides/cupac.md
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


def guide_table() -> pa.Table:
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
    return pl.DataFrame(rows).to_arrow()


@call(
    "guide.first_example",
    "the guide's first example as written: bind with a catalog, run, read rows",
)
def guide_first_example() -> Any:
    def inside(root: Path) -> Any:
        definitions = write_definitions(root / "definitions", {"demo.yaml": GUIDE_YAML})
        catalog = root / "cache" / "experiments.json"
        catalog.parent.mkdir()
        con = warehouse({"demo_events": guide_table()})
        out: dict[str, Any] = {}
        experiment, reader = from_definitions(
            definitions, con, experiment_name="demo", catalog_path=catalog
        )
        with reader:
            out.update(read(experiment, reader, con, metadata=True, moments=True, summary=True))
            out["rows"] = attempt(
                lambda: [
                    (row.metric, row.group_id, row.lift)
                    for row in run(experiment, reader).readout()
                ]
            )
        out["closed"] = reader.closed
        # Closing the reader releases its TEMP tables, not the connection supplied.
        out["tables_after_close"] = attempt(lambda: sorted(con.list_tables()))
        out["connection_still_reads"] = attempt(
            lambda: con.sql("SELECT count(*) AS n FROM demo_events").to_pyarrow().to_pylist()
        )
        offline, _ = from_definitions(definitions, experiment_name="demo", catalog_path=catalog)
        out["offline_hash_equal"] = offline.hash() == experiment.hash()
        return out

    return in_tmp(inside)


NORMALIZED = {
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


def normalized_tables() -> dict[str, pa.Table]:
    """The six-table warehouse of the reference page's end-to-end example, seeded as written."""
    rng = random.Random(11)
    start = datetime(2025, 1, 15, 9, 0)
    forever = datetime(9999, 12, 31)
    upgrade_at = datetime(2025, 3, 1)
    dim_user, snap_user_plan, assignment, exposure, orders, web = [], [], [], [], [], []
    for i in range(400):
        user = f"u{i:04d}"
        variant = rng.choice(["control", "treatment"])
        dim_user.append({"user_id": user, "country": rng.choice(["US", "GB", "DE"])})
        upgrades = rng.random() < 0.30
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
                "event_ts": start - timedelta(days=rng.randint(30, 60)),
                "event_name": "page_view",
            }
        )
        if rng.random() < 0.70:
            exposed_at = assigned_at + timedelta(hours=1)
            exposure.append(
                {"user_id": user, "experiment_id": "checkout_redesign", "exposed_at": exposed_at}
            )
            if rng.random() < (0.34 if variant == "treatment" else 0.25):
                orders.append(
                    {
                        "user_id": user,
                        "ordered_at": exposed_at + timedelta(days=rng.randint(0, 13)),
                        "total_amount": round(rng.uniform(5.0, 60.0), 2),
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
        f"analytics.{name}": pa.Table.from_pylist(rows)
        for name, rows in (
            ("dim_user", dim_user),
            ("snap_user_plan", snap_user_plan),
            ("fact_assignment", assignment),
            ("fact_exposure", exposure),
            ("fact_orders", orders),
            ("events", web),
        )
    }


@call(
    "guide.normalized_warehouse",
    "the reference page's end-to-end example: joined sources, whole window, breakouts, export",
)
def guide_normalized_warehouse() -> Any:
    breakouts = View.breakout(())

    def body(experiment: Any, reader: Any, con: Any, _root: Path) -> Any:
        out = read(experiment, reader, con, views=[breakouts])
        result = run(experiment.with_views(breakouts), reader)
        out["lifts"] = attempt(
            lambda: [(r.metric, r.group_id, r.lift.value) for r in result.readout(View.overall())]
        )
        segments = result.readout(breakouts)
        out["plan_segments"] = sorted(
            {b.dimension_value for b in segments if b.dimension == "plan"}
        )
        out["country_segments"] = sorted(
            {b.dimension_value for b in segments if b.dimension == "country"}
        )
        out["moments"] = attempt(lambda: exported(experiment, reader, None))
        return out

    return bound(NORMALIZED, normalized_tables(), body, experiment_name="checkout_redesign")


@call(
    "guide.cuped_method_bindings",
    "the CUPED guide's YAML: n_pre_periods 14, one metric bound to unadjusted and CUPED, one bare",
)
def guide_cuped_method_bindings() -> Any:
    return market_study(
        ("purchased", "minutes"),
        plan={"secondaries": [entry("purchased", UNADJUSTED, [CUPED]), "minutes"]},
        experiment=FORTNIGHT,
        reading={"moments": True},
    )


@call(
    "guide.cuped_supplies_not_requests",
    "n_pre_periods alone: the covariate is supplied, no adjustment runs, the advisory if any",
)
def guide_cuped_supplies_not_requests() -> Any:
    return {
        "n_pre_periods_14": market_study(
            ("revenue",), experiment=FORTNIGHT, reading={"moments": True}
        ),
        "n_pre_periods_0_default": market_study(("revenue",), reading={"moments": True}),
    }


@call(
    "guide.cupac_prediction_property",
    "the CUPAC table's from_definitions row: a pre-exposure score property on the sensitivity",
)
def guide_cupac_prediction_property() -> Any:
    units = market_units()
    return both_paths(
        units,
        {
            "metrics": ("revenue",),
            "plan": primary("revenue", UNADJUSTED, [scalar(covariate("score", missing="refuse"))]),
            "experiment": {"n_pre_periods": 0},
        },
        [
            MetricSpec(
                name="revenue",
                decision_method=Method.unadjusted(name="unadjusted"),
                sensitivity_methods=[
                    Method.cuped(covariates=CupedCovariate(name="score", kind="continuous"))
                ],
            )
        ],
    )


@call(
    "guide.scalar_and_mixed",
    "scalar CUPED on the implicit pre-period as the decision, a multicovariate fit as sensitivity",
)
def guide_scalar_and_mixed() -> Any:
    history = covariate(
        "pre_revenue",
        missing="impute-indicator",
        measure={"fact": "purchase", "aggregation": "sum"},
    )
    return {
        "scalar_decides": market_study(
            ("revenue",),
            plan=primary("revenue", CUPED, [linear(TENURE, REGION)]),
            experiment=FORTNIGHT,
        ),
        "mixed_decides": market_study(
            ("revenue",),
            plan=primary("revenue", linear(TENURE, REGION), [CUPED]),
            experiment=FORTNIGHT,
        ),
        "shared_history": market_study(
            ("revenue",),
            plan=primary("revenue", CUPED, [linear(history)]),
            experiment=FORTNIGHT,
        ),
    }


# --------------------------------------------------------------------------------------
# The plain reader: metric kinds, aggregations, windows, enrollment
# --------------------------------------------------------------------------------------

ALL_KINDS = ("revenue", "orders", "purchased", "order_value", "minutes", "returned")


@call("plain.mean", "a mean of summed revenue over a 7-day window, every unit mature")
def plain_mean() -> Any:
    return market_study(("revenue",), reading={"metadata": True, "moments": True, "summary": True})


@call(
    "plain.all_kinds",
    "mean of a sum and of a count, conversion, ratio and a retention band together",
)
def plain_all_kinds() -> Any:
    return market_study(ALL_KINDS, reading={"moments": True, "summary": True})


@call("plain.roles", "primary, secondaries and a guardrail with a margin in one plan")
def plain_roles() -> Any:
    return market_study(
        (
            "revenue",
            "orders",
            "purchased",
            metric("minutes", preferred_direction="increase", margin=0.2),
        ),
        plan={
            "primary": "revenue",
            "secondaries": ["orders", "purchased"],
            "guardrails": ["minutes"],
        },
    )


@call("plain.aggregations", "each aggregation of a mean metric on one fact")
def plain_aggregations() -> Any:
    names = ("sum", "count", "count_distinct", "avg_event", "avg_calendar_day", "min", "max")
    declared = [
        metric(f"revenue_{name}", type="mean", fact="purchase", aggregation=name, window_days=7)
        for name in names
    ]
    return market_study(declared, reading={"moments": True})


@call(
    "plain.aggregations_occurrence_only",
    "count on a fact without a value column, and a sum refused",
)
def plain_aggregations_occurrence_only() -> Any:
    return {
        "count": market_study(
            (
                metric(
                    "views", type="mean", fact="checkout_view", aggregation="count", window_days=7
                ),
            )
        ),
        "conversion": market_study(
            (metric("viewed", type="conversion", fact="checkout_view", window_days=7),)
        ),
        "sum": market_study(
            (metric("views", type="mean", fact="checkout_view", aggregation="sum", window_days=7),)
        ),
    }


@call("plain.ratio_aggregations", "a ratio whose parts use other aggregations and two facts")
def plain_ratio_aggregations() -> Any:
    def ratio(name: str, numerator: Mapping[str, Any], denominator: Mapping[str, Any]) -> Any:
        return metric(
            name,
            type="ratio",
            numerator={"window_days": 7, **numerator},
            denominator={"window_days": 7, **denominator},
        )

    return market_study(
        (
            ratio(
                "revenue_per_minute",
                {"fact": "purchase", "aggregation": "sum"},
                {"fact": "session", "aggregation": "sum"},
            ),
            ratio(
                "orders_per_session",
                {"fact": "purchase", "aggregation": "count"},
                {"fact": "session", "aggregation": "count"},
            ),
            ratio(
                "largest_per_order",
                {"fact": "purchase", "aggregation": "max"},
                {"fact": "purchase", "aggregation": "count"},
            ),
        ),
        reading={"moments": True},
    )


@call("plain.windows", "window_days of 1, 3 and 7, and no window, on the same events")
def plain_windows() -> Any:
    declared = [
        metric(f"revenue_{days or 'open'}", **{**METRICS["revenue"], "window_days": days})
        for days in (1, 3, 7, None)
    ]
    return {
        "inside": market_study(declared, reading={"moments": True}),
        "zero": market_study((metric("revenue", window_days=0),)),
        "fractional": market_study((metric("revenue", window_days=1.5),)),
    }


@call("plain.three_arms", "two treatment arms against one control")
def plain_three_arms() -> Any:
    return market_study(
        ("revenue", "purchased"),
        units=market_units(arms=(C, T, "variant_b")),
        reading={"moments": True},
    )


@call(
    "plain.control_named_otherwise",
    "control_group names the other arm; an arm name that needs quoting",
)
def plain_control_named_otherwise() -> Any:
    return {
        "treatment_as_control": market_study(("revenue",), experiment={"control_group": T}),
        "odd_names": market_study(
            ("revenue",),
            units=market_units(arms=("Control Arm", "it's new")),
            experiment={"control_group": "Control Arm"},
        ),
        "control_absent": market_study(("revenue",), experiment={"control_group": "holdout"}),
    }


@call("plain.filters", "a metric filter on a static property, and an exposure filter")
def plain_filters() -> Any:
    home = {"property": "country", "op": "in", "values": ["US", "GB"]}
    return {
        "metric_filter": market_study((metric("revenue", filters=[home]), "orders")),
        "exposure_filter": market_study(("revenue",), exposure={"filters": [home]}),
    }


@call(
    "plain.sql_exposure", "an exposure declared as SQL, with and without the experiment key column"
)
def plain_sql_exposure() -> Any:
    keyed = (
        "SELECT user_id AS unit_id, ts, group_id, experiment_id FROM events "
        "WHERE event = 'page_view' AND group_id IS NOT NULL"
    )
    return {
        "keyed": market_study(("revenue",), exposure={"fact": None, "sql": keyed}),
        "unkeyed": market_study(
            ("revenue",), exposure={"fact": None, "sql": keyed.replace(", experiment_id", "")}
        ),
    }


@call("plain.frame_parity", "the same units through definitions and through a unit summary")
def plain_frame_parity() -> Any:
    units = market_units()
    return both_paths(
        units,
        {"metrics": ("revenue", "orders", "purchased", "order_value", "minutes")},
        [
            MetricSpec(name="revenue", type="mean"),
            MetricSpec(name="orders", type="mean"),
            MetricSpec(name="purchased", type="conversion"),
            MetricSpec(name="order_value", type="ratio", numerator="revenue", denominator="orders"),
            MetricSpec(name="minutes", type="mean"),
        ],
        panel=[
            MetricSpec(name="revenue", type="mean"),
            MetricSpec(name="orders", type="mean"),
            MetricSpec(name="order_value", type="ratio", numerator="revenue", denominator="orders"),
            MetricSpec(name="minutes", type="mean"),
        ],
    )


@call("plain.backends", "the readout as a polars, pandas and pyarrow frame, and the result frame")
def plain_backends() -> Any:
    def body(experiment: Any, reader: Any, _con: Any, _root: Path) -> Any:
        result = run(experiment, reader)
        out: dict[str, Any] = {}
        for backend in ("polars", "pandas", "pyarrow"):
            out[backend] = attempt(lambda b=backend: result.readout().to_frame(backend=b))
            out[f"{backend}:result"] = attempt(lambda b=backend: result.to_frame(backend=b))
            out[f"{backend}:type"] = attempt(
                lambda b=backend: type(result.readout().to_frame(backend=b)).__name__
            )
        return out

    return bound({"market.yaml": market(("revenue", "purchased"))}, market_tables(), body)


@call(
    "plain.run_selection",
    "run narrowed to some metrics, and given an undeclared exploratory metric",
)
def plain_run_selection() -> Any:
    names = ("revenue", "orders", "purchased")
    planned = market(names, plan={"primary": "revenue", "secondaries": ["orders", "purchased"]})
    primary_only = market(names, plan={"primary": "revenue"})
    return {
        "metrics": study({"m.yaml": planned}, market_tables(), run_options={"metrics": ["orders"]}),
        "metrics_outside_plan": study(
            {"m.yaml": primary_only}, market_tables(), run_options={"metrics": ["orders"]}
        ),
        "exploratory": study(
            {"m.yaml": primary_only},
            market_tables(),
            run_options={"exploratory_metrics": ["orders"]},
        ),
        "exploratory_already_planned": study(
            {"m.yaml": planned}, market_tables(), run_options={"exploratory_metrics": ["orders"]}
        ),
        "unknown": study({"m.yaml": planned}, market_tables(), run_options={"metrics": ["nope"]}),
    }


@call(
    "plain.window_edges",
    "events at the exposure instant, a tick after, at the window's last tick, a tick past",
)
def plain_window_edges() -> Any:
    def activity(m: int, at: datetime) -> Any:
        last = MIDNIGHT + timedelta(days=7) - TICK
        return flags(
            m,
            at,
            at + TICK,
            last,
            last + TICK,
            at - TICK,
            MIDNIGHT + timedelta(days=1) - TICK,
            MIDNIGHT + timedelta(days=1),
        )

    declared = [
        metric("week", **METRICS["revenue"]),
        metric("day", **{**METRICS["revenue"], "window_days": 1}),
        metric("two_days", **{**METRICS["revenue"], "window_days": 2}),
        metric("open", **{**METRICS["revenue"], "window_days": None}),
        metric("count", **METRICS["orders"]),
    ]
    return market_study(declared, tables=small_tables(activity), reading={"moments": True})


@call(
    "plain.enrollment_edges",
    "exposures a tick before start, at start, at the end day's last tick, a tick past",
)
def plain_enrollment_edges() -> Any:
    def table(first: datetime, last: datetime) -> dict[str, Any]:
        moments = [first - TICK, first, last, last + TICK]
        rows: list[dict[str, Any]] = []
        for a, arm in enumerate((C, T)):
            for k, at in enumerate(moments * 2):
                user = f"{arm[0]}{k}"
                blank = dict.fromkeys(EVENT_SCHEMA.names)
                rows.append(
                    {
                        **blank,
                        "user_id": user,
                        "ts": at,
                        "event": "page_view",
                        "experiment_id": "market",
                        "group_id": arm,
                    }
                )
                rows.append(
                    {
                        **blank,
                        "user_id": user,
                        "ts": at + timedelta(hours=1),
                        "event": "purchase",
                        "revenue": float((k + 1) * (a + 1) * 2 ** (k % 4)),
                    }
                )
        rows.append(
            {
                **dict.fromkeys(EVENT_SCHEMA.names),
                "user_id": "background",
                "ts": LOADED,
                "event": "purchase",
                "revenue": 1.0,
            }
        )
        return {"events": events(rows)}

    then = {"then": lambda e, r, _result, _con: workflows.allocation_history(e, r), "moments": True}
    return {
        "utc": market_study(
            ("revenue",),
            tables=table(datetime(2025, 3, 3), datetime(2025, 3, 6) - TICK),
            reading=then,
        ),
        "utc_minus_5": market_study(
            ("revenue",),
            tables=table(datetime(2025, 3, 3, 5), datetime(2025, 3, 6, 5) - TICK),
            experiment={"day_boundary": "UTC-05:00"},
            reading=then,
        ),
        "utc_plus_5_30": market_study(
            ("revenue",),
            tables=table(datetime(2025, 3, 2, 18, 30), datetime(2025, 3, 5, 18, 30) - TICK),
            experiment={"day_boundary": "UTC+05:30"},
            reading=then,
        ),
    }


@call(
    "plain.day_boundary_windows",
    "a one-day window under three day boundaries: which local day an event falls on",
)
def plain_day_boundary_windows() -> Any:
    def activity(m: int, at: datetime) -> Any:
        # Exposed at 12:00 UTC; events at 18:00, 20:00, 23:00 UTC that day and 04:00 the next.
        return flags(m, *(MIDNIGHT + timedelta(hours=h) for h in (18, 20, 23, 28)))

    return {
        boundary: market_study(
            (metric("day", **{**METRICS["revenue"], "window_days": 1}),),
            tables=small_tables(activity),
            experiment={"day_boundary": boundary},
            reading={"moments": True},
        )
        for boundary in ("UTC", "UTC-05:00", "UTC+05:30", "UTC+12:00")
    }


@call(
    "plain.repeat_exposures",
    "a unit exposed before the window and again inside it; the earliest inside wins",
)
def plain_repeat_exposures() -> Any:
    def table(extra_arm: str | None) -> dict[str, Any]:
        def activity(m: int, at: datetime) -> Any:
            return [
                *flags(
                    m,
                    at + timedelta(hours=1),
                    at + timedelta(days=1, hours=1),
                    at + timedelta(days=8),
                ),
                (
                    at + timedelta(days=2),
                    "page_view",
                    {"experiment_id": "market", "group_id": None},
                ),
            ]

        rows = small_rows(activity)
        for row in rows:
            if (
                row["event"] == "page_view"
                and row["group_id"] is None
                and row["user_id"] != "background"
            ):
                row["group_id"] = next(
                    r["group_id"] for r in rows if r["user_id"] == row["user_id"] and r["group_id"]
                )
        blank = dict.fromkeys(EVENT_SCHEMA.names)
        # c1 was also exposed two days before the window opened.
        rows.append(
            {
                **blank,
                "user_id": "c1",
                "ts": NOON - timedelta(days=2),
                "event": "page_view",
                "experiment_id": "market",
                "group_id": extra_arm or C,
            }
        )
        return {"events": events(rows)}

    return {
        "same_arm_before_start": market_study(
            ("revenue",), tables=table(None), reading={"moments": True}
        ),
        "other_arm_before_start": market_study(
            ("revenue",), tables=table(T), reading={"moments": True}
        ),
    }


@call(
    "plain.timestamps_with_zone",
    "event times stored with a time zone, alone and mixed with a naive source",
)
def plain_timestamps_with_zone() -> Any:
    units = market_units()
    rows = market_rows(units)
    zoned_schema = pa.schema(
        [
            f if f.name != "ts" else pa.field("ts", pa.timestamp("us", tz="America/New_York"))
            for f in EVENT_SCHEMA
        ]
    )
    aware = [{**row, "ts": row["ts"].replace(tzinfo=UTC)} for row in rows]
    purchases = [row for row in rows if row["event"] == "purchase"]
    others = [row for row in aware if row["event"] != "purchase"]
    split = market(
        ("revenue",),
        facts=[f for f in FACTS if f["name"] != "purchase"],
        sources=[
            {
                "name": "purchases",
                "sql": "SELECT * FROM purchases",
                "timestamp_column": "ts",
                "entities": ["user_id"],
                "facts": [{"name": "purchase", "column": "revenue"}],
            }
        ],
    )
    return {
        "all_zoned": market_study(("revenue",), tables={"events": events(aware, zoned_schema)}),
        "mixed": study(
            {"m.yaml": split},
            {"events": events(others, zoned_schema), "purchases": events(purchases)},
        ),
    }


# --------------------------------------------------------------------------------------
# Maturity: how far each fact is loaded, the observation horizon, and censored windows
# --------------------------------------------------------------------------------------


@call(
    "censor.loaded_through",
    "data loaded through the day before, the day of and the day after a window's end",
)
def censor_loaded_through() -> Any:
    # Units are exposed on 3 and 4 March; their 7-day windows end on 9 and 10 March.
    return {
        day: market_study(
            ("revenue", "purchased"),
            rows={"loaded": datetime(2025, 3, int(day), 0, 0)},
            reading={"moments": True},
        )
        for day in ("08", "09", "10", "11")
    }


@call(
    "censor.observation_horizon",
    "observation_end a day short of, at and past the last window; and absent",
)
def censor_observation_horizon() -> Any:
    out = {
        f"observation_end_{day}": market_study(
            ("revenue",),
            experiment={"observation_end": f"2025-03-{day}"},
            reading={"moments": True},
        )
        for day in ("08", "09", "10", "20")
    }
    out["end_only"] = market_study(
        ("revenue",), drop=("observation_end",), reading={"moments": True}
    )
    out["before_end"] = market_study(("revenue",), experiment={"observation_end": "2025-03-04"})
    return out


@call("censor.running", "no end declared: the horizon is the latest observed event date")
def censor_running() -> Any:
    return {
        "loaded_late": market_study(("revenue", "order_value"), drop=("end", "observation_end")),
        "loaded_mid_window": market_study(
            ("revenue", "order_value"),
            drop=("end", "observation_end"),
            rows={"loaded": datetime(2025, 3, 10, 12)},
        ),
        "nothing_after_activity": market_study(
            ("revenue",), drop=("end", "observation_end"), rows={"loaded": None}
        ),
    }


@call(
    "censor.warning_threshold",
    "a tenth of the units censored, then one more: the dropped-units warning",
)
def censor_warning_threshold() -> Any:
    def late(count: int) -> list[dict[str, Any]]:
        units = market_units(40)
        for index, unit in enumerate(units):
            day = 2 if index < count else 0
            unit["exposed"] = DAY0 + timedelta(days=day, minutes=index)
        return units

    return {
        f"{count}_of_40": market_study(
            ("revenue",), units=late(count), rows={"loaded": datetime(2025, 3, 10, 12)}
        )
        for count in (4, 5)
    }


@call(
    "censor.per_fact",
    "two facts loaded through different dates: each metric judged on its own fact",
)
def censor_per_fact() -> Any:
    rows = market_rows(market_units(), loaded=None)
    blank = dict.fromkeys(EVENT_SCHEMA.names)
    rows.append(
        {**blank, "user_id": "background", "ts": LOADED, "event": "purchase", "revenue": 1.0}
    )
    rows.append(
        {
            **blank,
            "user_id": "background",
            "ts": datetime(2025, 3, 10, 12),
            "event": "session",
            "duration": 5,
        }
    )
    ratio = metric(
        "revenue_per_minute",
        type="ratio",
        numerator={"fact": "purchase", "aggregation": "sum", "window_days": 7},
        denominator={"fact": "session", "aggregation": "sum", "window_days": 7},
    )
    return market_study(
        ("revenue", "minutes", ratio), tables={"events": events(rows)}, reading={"moments": True}
    )


@call(
    "censor.fact_no_rows", "a declared fact with no loaded rows: zero for every unit and a warning"
)
def censor_fact_no_rows() -> Any:
    refund = {"name": "refund", "column": "revenue"}
    return {
        "mean": market_study(
            (
                "revenue",
                metric("refunds", type="mean", fact="refund", aggregation="sum", window_days=7),
            ),
            facts=[*FACTS, refund],
            reading={"moments": True},
        ),
        "conversion": market_study(
            (metric("refunded", type="conversion", fact="refund", window_days=7),),
            facts=[*FACTS, refund],
            reading={"moments": True},
        ),
        "six_labels": market_study(
            (metric("refunded", type="conversion", fact="refund", window_days=7),),
            facts=[*FACTS, refund, {"name": "zzz", "column": None}],
            tables={
                "events": events(
                    [
                        *market_rows(market_units()),
                        {
                            **dict.fromkeys(EVENT_SCHEMA.names),
                            "user_id": "background",
                            "ts": LOADED,
                            "event": "zzz",
                        },
                    ]
                )
            },
        ),
    }


@call("censor.retention_band", "a retention band and an open threshold against the loaded date")
def censor_retention_band() -> Any:
    declared = (
        metric("returned"),
        metric("returned_late", type="retention", fact="session", threshold_days=[2, 20]),
        metric("returned_ever", type="retention", fact="session", threshold_days=1),
    )
    return {
        "loaded_late": market_study(declared, reading={"moments": True}),
        "loaded_10_march": market_study(
            declared, rows={"loaded": datetime(2025, 3, 10, 12)}, reading={"moments": True}
        ),
    }


# --------------------------------------------------------------------------------------
# NULL fact values: the fact's ``missing`` rule
# --------------------------------------------------------------------------------------


def buyers(units: Sequence[Mapping[str, Any]], when: str = "post", count: int = 1) -> list[str]:
    """The first units with a purchase after exposure (``post``) or before it (``pre``)."""
    return [unit["user_id"] for unit in units if unit[when]][:count]


def with_nulls(
    units: Sequence[Mapping[str, Any]], choose: Callable[[Mapping[str, Any], int], bool]
) -> dict[str, Any]:
    """The market log with the value of each chosen purchase row set to NULL."""
    rows = market_rows(units)
    exposed = {unit["user_id"]: unit["exposed"] for unit in units}
    seen: dict[str, int] = {}
    for row in rows:
        if row["event"] != "purchase" or row["user_id"] not in exposed:
            continue
        index = seen.get(row["user_id"], 0)
        seen[row["user_id"]] = index + 1
        if choose({**row, "exposed": exposed[row["user_id"]]}, index):
            row["revenue"] = None
    return {"events": events(rows)}


def fact_policy(policy: str | None) -> list[dict[str, Any]]:
    return [
        {**fact, "missing": policy} if policy and fact["name"] == "purchase" else dict(fact)
        for fact in FACTS
    ]


@call("nulls.policies", "NULL values inside metric windows under error, skip and zero")
def nulls_policies() -> Any:
    units = market_units()
    chosen = buyers(units, count=3)
    tables = with_nulls(
        units, lambda row, _i: row["ts"] > row["exposed"] and row["user_id"] in chosen
    )
    return {
        str(policy): market_study(
            ("revenue", "orders", "purchased", "order_value"),
            tables=tables,
            facts=fact_policy(policy),
            reading={"moments": True},
        )
        for policy in (None, "error", "skip", "zero", "drop")
    }


@call(
    "nulls.where_they_fall",
    "under error: NULLs only before exposure, only past the window, only in the CUPED window",
)
def nulls_where_they_fall() -> Any:
    units = market_units()
    (early,) = buyers(units, "pre")
    before = with_nulls(
        units, lambda row, _i: row["ts"] < row["exposed"] and row["user_id"] == early
    )
    on_the_ninth = {
        "events": events(
            [
                *market_rows(units),
                {
                    **dict.fromkeys(EVENT_SCHEMA.names),
                    "user_id": "u000",
                    "ts": datetime(2025, 3, 9, 6),
                    "event": "purchase",
                },
            ]
        )
    }
    past = {
        "events": events(
            [
                *market_rows(units),
                {
                    **dict.fromkeys(EVENT_SCHEMA.names),
                    "user_id": "u000",
                    "ts": datetime(2025, 3, 20),
                    "event": "purchase",
                },
            ]
        )
    }
    background = {
        "events": events(
            [
                *market_rows(units),
                {
                    **dict.fromkeys(EVENT_SCHEMA.names),
                    "user_id": "stranger",
                    "ts": datetime(2025, 3, 4),
                    "event": "purchase",
                },
            ]
        )
    }
    return {
        "before_exposure_plain": market_study(("revenue",), tables=before),
        "before_exposure_cuped": market_study(
            ("revenue",), tables=before, plan=primary("revenue", CUPED), experiment=FORTNIGHT
        ),
        "before_exposure_cuped_skip": market_study(
            ("revenue",),
            tables=before,
            plan=primary("revenue", CUPED),
            experiment=FORTNIGHT,
            facts=fact_policy("skip"),
            reading={"moments": True},
        ),
        "before_exposure_cuped_zero": market_study(
            ("revenue",),
            tables=before,
            plan=primary("revenue", CUPED),
            experiment=FORTNIGHT,
            facts=fact_policy("zero"),
            reading={"moments": True},
        ),
        "past_the_window": market_study(("revenue",), tables=past),
        "past_the_window_open_metric": market_study(
            (metric("revenue", window_days=None),), tables=past
        ),
        "unenrolled_unit": market_study(("revenue",), tables=background),
        "past_the_certified_day": market_study(
            ("revenue",),
            tables=on_the_ninth,
            binding={
                "source_snapshot_evidence": snapshot_evidence(
                    {"events": datetime(2025, 3, 8, 23, 59, tzinfo=UTC)}
                )
            },
        ),
        "inside_the_certified_days": market_study(
            ("revenue",),
            tables=on_the_ninth,
            binding={"source_snapshot_evidence": snapshot_evidence()},
        ),
    }


@call(
    "nulls.other_reads",
    "under error: counts, the SQL previews and the unit counts on a log with NULL values",
)
def nulls_other_reads() -> Any:
    units = market_units()
    (chosen,) = buyers(units)
    tables = with_nulls(
        units, lambda row, _i: row["ts"] > row["exposed"] and row["user_id"] == chosen
    )

    def then(experiment: Any, reader: Any, _result: Any, con: Any) -> Any:
        return {
            "summary_sql": attempt(lambda: sorted(query.summary_sql(experiment, reader))),
            "panel_sql": attempt(lambda: sorted(query.panel_sql(experiment, reader))),
            "export": attempt(lambda: exported(experiment, reader)),
            "srm": attempt(lambda: workflows.srm(experiment, reader, inference="fixed")),
        }

    return {
        "count_and_conversion": market_study(("orders", "purchased"), tables=tables),
        "previews": market_study(("revenue",), tables=tables, reading={"then": then}),
        "previews_skip": market_study(
            ("revenue",), tables=tables, facts=fact_policy("skip"), reading={"summary": True}
        ),
    }


@call("nulls.all_values_null", "every value of a unit, and of an arm, NULL under skip and zero")
def nulls_all_values_null() -> Any:
    units = market_units()
    arm = with_nulls(
        units, lambda row, _i: row["ts"] > row["exposed"] and int(row["user_id"][1:]) % 2 == 1
    )
    return {
        policy: market_study(
            ("revenue", "order_value"),
            tables=arm,
            facts=fact_policy(policy),
            reading={"moments": True},
        )
        for policy in ("skip", "zero")
    }


# --------------------------------------------------------------------------------------
# Assignment: who enrolls, in which arm
# --------------------------------------------------------------------------------------


def with_extra_exposure(units: Sequence[Mapping[str, Any]], **values: Any) -> dict[str, Any]:
    """The market log plus one more exposure row for its first unit, five hours later."""
    first = units[0]
    extra = {
        **dict.fromkeys(EVENT_SCHEMA.names),
        "user_id": first["user_id"],
        "store_id": first["store_id"],
        "ts": first["exposed"] + timedelta(hours=5),
        "event": "page_view",
        "experiment_id": "market",
        "group_id": T,
        **values,
    }
    return {"events": events([*market_rows(units), extra])}


@call("assign.mixed_units", "a unit seen in two arms under error, warn and exclude")
def assign_mixed_units() -> Any:
    units = market_units()
    tables = with_extra_exposure(units)

    def then(experiment: Any, reader: Any, _result: Any, _con: Any) -> Any:
        return {
            "srm": attempt(lambda: workflows.srm(experiment, reader, inference="fixed")),
            "allocation_history": attempt(lambda: workflows.allocation_history(experiment, reader)),
        }

    out = {
        mode: market_study(
            ("revenue",),
            tables=tables,
            binding={"on_mixed_assignment": mode},
            experiment=INDEPENDENT,
            reading={"then": then, "moments": True},
        )
        for mode in ("error", "warn", "exclude")
    }
    out["default"] = market_study(("revenue",), tables=tables)
    out["second_arm_outside_window"] = market_study(
        ("revenue",),
        tables=with_extra_exposure(units, ts=datetime(2025, 3, 8, 12)),
    )
    return out


@call("assign.null_arm", "exposure rows with a NULL arm: alone, and beside a row that names one")
def assign_null_arm() -> Any:
    units = market_units()
    only_null = market_rows(units)
    for row in only_null:
        if row["event"] == "page_view" and row["user_id"] in ("u000", "u001"):
            row["group_id"] = None
    return {
        mode: {
            "only_null": market_study(
                ("revenue",),
                tables={"events": events(only_null)},
                binding={"on_mixed_assignment": mode},
            ),
            "null_then_named": market_study(
                ("revenue",),
                tables=with_extra_exposure(units, group_id=None),
                binding={"on_mixed_assignment": mode},
            ),
        }
        for mode in ("error", "warn", "exclude")
    }


@call(
    "assign.experiment_key",
    "rows keyed to another experiment, to none, to several, and the column absent",
)
def assign_experiment_key() -> Any:
    units = market_units()
    several = market_rows(units)
    for index in range(7):
        row = {
            **dict.fromkeys(EVENT_SCHEMA.names),
            "user_id": f"x{index}",
            "ts": DAY0,
            "event": "page_view",
            "experiment_id": f"other_{index}",
            "group_id": C,
        }
        several.append(row)
    seven_others = [dict(row) for row in several]
    for row in seven_others:
        if row["experiment_id"] == "market":
            row["experiment_id"] = "zz_last"
    half = market_rows(units)
    for row in half:
        if (
            row["event"] == "page_view"
            and row["user_id"] != "background"
            and int(row["user_id"][1:]) >= 32
        ):
            row["experiment_id"] = "other"
    keyless = pa.schema([f for f in EVENT_SCHEMA if f.name != "experiment_id"])
    return {
        "unmatched": market_study(("revenue",), rows={"experiment": "other"}),
        "unmatched_many_keys": market_study(("revenue",), tables={"events": events(seven_others)}),
        "all_null": market_study(("revenue",), rows={"experiment": None}),
        "column_absent": market_study(
            ("revenue",),
            tables={
                "events": events(
                    [
                        {k: v for k, v in row.items() if k != "experiment_id"}
                        for row in market_rows(units)
                    ],
                    keyless,
                )
            },
        ),
        "others_beside_ours": market_study(("revenue",), tables={"events": events(several)}),
        "half_keyed_elsewhere": market_study(("revenue",), tables={"events": events(half)}),
    }


@call(
    "assign.no_arms",
    "nobody enrolled, only control enrolled, only treatment enrolled, one unit an arm",
)
def assign_no_arms() -> Any:
    april = {"start": "2025-04-01", "end": "2025-04-03", "observation_end": "2025-04-12"}
    return {
        "none_enrolled": market_study(("revenue",), experiment=april),
        "only_control": market_study(("revenue",), units=market_units(arms=(C,))),
        "only_treatment": market_study(("revenue",), units=market_units(arms=(T,))),
        "one_unit_each": market_study(("revenue", "purchased"), units=market_units(2)),
        "two_units_each": market_study(("revenue", "purchased"), units=market_units(4)),
        "empty_table": market_study(("revenue",), tables={"events": events([])}),
    }


# --------------------------------------------------------------------------------------
# Triggers: the triggered population beside the assigned one
# --------------------------------------------------------------------------------------

TRIGGERED_VIEW = View.overall(population="triggered")


def trigger_reads(experiment: Any, reader: Any, _result: Any, _con: Any) -> Any:
    return {
        "trigger_rates": attempt(lambda: workflows.trigger_rates(experiment, reader)),
        "srm_triggered": attempt(
            lambda: workflows.srm(
                experiment,
                reader,
                expected={C: 0.5, T: 0.5},
                inference="fixed",
                population="triggered",
            )
        ),
        "allocation_history_triggered": attempt(
            lambda: workflows.allocation_history(experiment, reader, population="triggered")
        ),
        "health": attempt(lambda: workflows.health_check(experiment, reader).checks),
        "baseline": attempt(lambda: workflows.planning_baseline(experiment, reader, "revenue")),
    }


@call(
    "trigger.population", "a declared trigger: the assigned and the triggered whole-window readouts"
)
def trigger_population() -> Any:
    return market_study(
        ("revenue", "purchased", "order_value"),
        **TRIGGERED,
        binding={"source_snapshot_evidence": snapshot_evidence()},
        reading={"views": [TRIGGERED_VIEW], "then": trigger_reads, "metadata": True},
    )


@call("trigger.without_evidence", "a declared trigger read without upstream snapshot evidence")
def trigger_without_evidence() -> Any:
    return {
        "assigned_only": market_study(("revenue",), **TRIGGERED, reading={"then": trigger_reads}),
        "triggered_view": market_study(
            ("revenue",), **TRIGGERED, reading={"views": [TRIGGERED_VIEW]}
        ),
        "run_population_argument": market_study(
            ("revenue",), **TRIGGERED, reading={"run_options": {"population": "triggered"}}
        ),
    }


@call(
    "trigger.undeclared", "the triggered population asked of an experiment that declares no trigger"
)
def trigger_undeclared() -> Any:
    return market_study(
        ("revenue",),
        binding={"source_snapshot_evidence": snapshot_evidence()},
        reading={"views": [TRIGGERED_VIEW], "then": trigger_reads},
    )


@call(
    "trigger.evidence_cutoffs",
    "feed watermarks: complete through the load, short of a window, unknown, absent",
)
def trigger_evidence_cutoffs() -> Any:
    early = datetime(2025, 3, 9, 12, tzinfo=UTC)
    cases = {
        "complete": snapshot_evidence(),
        "watermark_short": snapshot_evidence({"events": early}),
        "watermark_unknown": snapshot_evidence({"events": None}),
        "no_feeds": snapshot_evidence({}),
        "cutoff_short": SourceSnapshotEvidence(early, {"events": early}),
    }
    return {
        name: market_study(
            ("revenue",),
            **TRIGGERED,
            binding={"source_snapshot_evidence": evidence},
            reading={"views": [TRIGGERED_VIEW], "then": trigger_reads},
        )
        for name, evidence in cases.items()
    }


@call(
    "trigger.window_anchor",
    "a triggered unit's window counts from its trigger, an assigned unit's from exposure",
)
def trigger_window_anchor() -> Any:
    def activity(m: int, at: datetime) -> Any:
        trigger_at = at + timedelta(days=2)
        return [
            (trigger_at, "checkout_view", {}),
            *flags(
                m,
                at + timedelta(hours=1),  # after exposure, before the trigger
                trigger_at,  # at the trigger instant
                trigger_at + TICK,
                at + timedelta(days=7, hours=1),  # past the exposure window, inside the trigger's
                trigger_at + timedelta(days=7),  # past both
            ),
        ]

    return market_study(
        (metric("revenue"), metric("orders")),
        tables=small_tables(activity),
        **TRIGGERED,
        binding={"source_snapshot_evidence": snapshot_evidence()},
        reading={"views": [TRIGGERED_VIEW], "then": trigger_reads},
    )


@call("trigger.nobody_triggers", "a trigger no unit reaches, and one only control reaches")
def trigger_nobody_triggers() -> Any:
    units = market_units()
    none = [{**unit, "triggered": False} for unit in units]
    control_only = [{**unit, "triggered": unit["arm"] == C} for unit in units]
    return {
        name: market_study(
            ("revenue",),
            units=chosen,
            **TRIGGERED,
            binding={"source_snapshot_evidence": snapshot_evidence()},
            reading={"views": [TRIGGERED_VIEW], "then": trigger_reads},
        )
        for name, chosen in (("none", none), ("control_only", control_only))
    }


# --------------------------------------------------------------------------------------
# Clusters: randomization coarser than the unit
# --------------------------------------------------------------------------------------


def cluster_reads(experiment: Any, reader: Any, _result: Any, _con: Any) -> Any:
    return {
        "srm": attempt(lambda: workflows.srm(experiment, reader, inference="fixed")),
        "srm_always_valid": attempt(lambda: workflows.srm(experiment, reader)),
        "baseline": attempt(lambda: workflows.planning_baseline(experiment, reader, "revenue")),
        "export": attempt(lambda: exported(experiment, reader)),
    }


@call(
    "cluster.kinds",
    "a declared cluster column: mean, conversion, ratio and retention on cluster totals",
)
def cluster_kinds() -> Any:
    return market_study(
        ("revenue", "orders", "purchased", "order_value", "returned"),
        experiment={"cluster": "store_id", **INDEPENDENT},
        reading={"then": cluster_reads, "summary": True},
    )


@call(
    "cluster.counts",
    "one, two and three clusters an arm, and 38 and 40 in all: the floor and the advisory",
)
def cluster_counts() -> Any:
    return {
        f"{stores}_per_arm": market_study(
            ("revenue",),
            units=market_units(128 if stores > 8 else 64, stores=stores),
            experiment={"cluster": "store_id"},
        )
        for stores in (1, 2, 3, 19, 20)
    }


@call(
    "cluster.labels",
    "a cluster in both arms, a NULL cluster label, a cluster column the source lacks",
)
def cluster_labels() -> Any:
    units = market_units()
    spanning = [dict(unit) for unit in units]
    spanning[1]["store_id"] = spanning[0]["store_id"]
    missing = [dict(unit) for unit in units]
    missing[0]["store_id"] = None
    clustered = {"cluster": "store_id"}
    return {
        "spans_arms": market_study(("revenue",), units=spanning, experiment=clustered),
        "null_label": market_study(("revenue",), units=missing, experiment=clustered),
        "unknown_column": market_study(("revenue",), experiment={"cluster": "warehouse_id"}),
        "cluster_is_unit": market_study(("revenue",), experiment={"cluster": "user_id"}),
    }


@call(
    "cluster.unsupported",
    "a cluster with a quantile metric, a breakout, a daily view, a prior and CUPED",
)
def cluster_unsupported() -> Any:
    clustered = {"cluster": "store_id"}
    median = metric(
        "median_revenue",
        type="quantile",
        fact="purchase",
        aggregation="sum",
        quantile=0.5,
        window_days=7,
    )
    return {
        "quantile": market_study((median,), experiment=clustered),
        "breakout": market_study(
            ("revenue",),
            experiment={**clustered, "breakouts": [{"property": "country", "source": "events"}]},
            reading={"views": [View.breakout(())]},
        ),
        "daily": market_study(
            ("revenue",), experiment=clustered, reading={"views": [View.daily()]}
        ),
        "asof": market_study(("revenue",), experiment=clustered, reading={"views": [View.asof()]}),
        "prior": market_study(
            ("revenue",),
            experiment=clustered,
            plan=primary("revenue", prior={"mu": 0.0, "sigma": 0.1}),
        ),
        "cuped": market_study(
            ("revenue",), experiment={**clustered, **FORTNIGHT}, plan=primary("revenue", CUPED)
        ),
        "cuped_multicovariate": market_study(
            ("revenue",), experiment=clustered, plan=primary("revenue", linear(TENURE))
        ),
        "trigger": market_study(
            ("revenue",),
            exposures=TRIGGERED["exposures"],
            experiment={**clustered, **TRIGGERED["experiment"]},
            binding={"source_snapshot_evidence": snapshot_evidence()},
            reading={"views": [TRIGGERED_VIEW]},
        ),
    }


@call(
    "cluster.degenerate",
    "clusters whose totals are equal: zero relative variance; a non-positive control numerator",
)
def cluster_degenerate() -> Any:
    def constant(m: int, at: datetime) -> Any:
        return [(at + timedelta(hours=1), "purchase", {"revenue": 8.0})]

    def negative(m: int, at: datetime) -> Any:
        return [
            (at + timedelta(hours=1), "purchase", {"revenue": float(m - 4)}),
            (at + timedelta(hours=2), "purchase", {"revenue": 1.0}),
        ]

    clustered = {"cluster": "store_id"}
    return {
        "zero_variance": market_study(
            ("revenue", "order_value"),
            tables=small_tables(constant, per_arm=4),
            experiment=clustered,
        ),
        "nonpositive_control_numerator": market_study(
            ("revenue", "order_value"),
            tables=small_tables(negative, per_arm=4),
            experiment=clustered,
        ),
    }


# --------------------------------------------------------------------------------------
# Captured and live reads; what a reader keeps between calls
# --------------------------------------------------------------------------------------


@call("coherence.modes", "the default captured read and coherence='live', with their metadata")
def coherence_modes() -> Any:
    return {
        mode: market_study(
            ("revenue", "order_value"),
            reading={"run_options": {"coherence": mode}, "metadata": True},
        )
        for mode in ("captured", "live", "frozen")
    }


@call("coherence.live_cuped", "coherence='live' with scalar and with multicovariate CUPED")
def coherence_live_cuped() -> Any:
    live = {"run_options": {"coherence": "live"}}
    return {
        "scalar": market_study(
            ("revenue",), plan=primary("revenue", CUPED), experiment=FORTNIGHT, reading=live
        ),
        "scalar_property": market_study(
            ("revenue",), plan=primary("revenue", scalar(TENURE)), reading=live
        ),
        "multicovariate": market_study(
            ("revenue",), plan=primary("revenue", linear(TENURE, REGION)), reading=live
        ),
        "trigger": market_study(
            ("revenue",),
            **TRIGGERED,
            binding={"source_snapshot_evidence": snapshot_evidence()},
            reading={**live, "views": [TRIGGERED_VIEW]},
        ),
    }


def temp_tables(con: Any) -> int:
    rows = con.sql("SELECT count(*) AS n FROM duckdb_tables() WHERE temporary").to_pyarrow()
    return rows.to_pylist()[0]["n"]


def brief(result: Any) -> Any:
    """The numbers of a run's readout that tell two runs apart."""
    frame = result.readout().to_frame(backend="polars")
    keep = (
        "metric",
        "group_id",
        "method",
        "n_control",
        "n_treat",
        "lift",
        "abs_diff",
        "abs_se",
        "failure_code",
        "coherence",
    )
    return frame.select([c for c in keep if c in frame.columns])


@call(
    "state.reader_lifecycle",
    "one reader over five steps: materialize, run, new rows arrive, run again, close, run after close",
)
def state_reader_lifecycle() -> Any:
    units = market_units()
    late = market_units(80)[64:]

    def inside(root: Path) -> Any:
        path = write_definitions(root / "definitions", {"m.yaml": market(("revenue",))})
        con = warehouse(market_tables(units))
        experiment, reader = from_definitions(path, con)
        out: dict[str, Any] = {"temp_tables:bound": temp_tables(con)}
        out["materialize"] = attempt(lambda: workflows.materialize(experiment, reader))
        out["temp_tables:materialized"] = temp_tables(con)
        first = run(experiment, reader)
        out["run_1"] = attempt(lambda: brief(first))
        out["snapshot_1"] = attempt(lambda: first.readout()[0].source_snapshot_id)
        again = run(experiment, reader)
        out["run_2_unchanged"] = attempt(lambda: brief(again))
        out["snapshot_2_equal"] = attempt(
            lambda: again.readout()[0].source_snapshot_id == first.readout()[0].source_snapshot_id
        )
        con.insert("events", events(market_rows(late, loaded=None)))
        out["unit_counts_after_insert"] = attempt(lambda: workflows.unit_counts(experiment, reader))
        third = run(experiment, reader)
        out["run_3_after_insert"] = attempt(lambda: brief(third))
        out["snapshot_3_equal"] = attempt(
            lambda: third.readout()[0].source_snapshot_id == first.readout()[0].source_snapshot_id
        )
        out["materialize_again"] = attempt(lambda: workflows.materialize(experiment, reader))
        out["run_4_after_materialize"] = attempt(lambda: brief(run(experiment, reader)))
        out["temp_tables:before_close"] = temp_tables(con)
        reader.close()
        out["closed"] = reader.closed
        out["temp_tables:after_close"] = temp_tables(con)
        out["run_after_close"] = attempt(lambda: brief(run(experiment, reader)))
        out["unit_counts_after_close"] = attempt(lambda: workflows.unit_counts(experiment, reader))
        out["close_again"] = attempt(reader.close)
        _, rebound = from_definitions(path, con)
        with rebound:
            out["rebound_run"] = attempt(lambda: brief(run(experiment, rebound)))
        con.disconnect()
        return out

    return in_tmp(inside)


@call(
    "state.export_replay",
    "export moments, replay them, then replay an edited and a truncated copy of the file",
)
def state_export_replay() -> Any:
    def inside(root: Path) -> Any:
        declared = market(
            ("revenue", "order_value", "purchased"),
            plan={
                "primary": [
                    entry(name, UNADJUSTED, [CUPED])
                    for name in ("revenue", "order_value", "purchased")
                ]
            },
            experiment=FORTNIGHT,
        )
        path = write_definitions(root / "definitions", {"m.yaml": declared})
        con = warehouse(market_tables())
        experiment, reader = from_definitions(path, con)
        out: dict[str, Any] = {}
        target = root / "moments.parquet"
        with reader:
            native = read(experiment, reader, con)
            workflows.export_moments(experiment, reader, target)
            out["export_again_same_path"] = attempt(
                lambda: workflows.export_moments(experiment, reader, target)
            )
        con.disconnect()
        # A replayed cube's covariate is anonymous: any name on the method reads it.
        both = {
            "decision_method": Method.unadjusted(name="unadjusted"),
            "sensitivity_methods": [
                Method.cuped(
                    covariates=CupedCovariate(name="pre_period", kind="continuous", missing="zero")
                )
            ],
        }
        specs = [
            MetricSpec(name="revenue", type="mean", **both),
            MetricSpec(name="order_value", type="ratio", numerator="n", denominator="d", **both),
            MetricSpec(name="purchased", type="conversion", **both),
        ]
        out["definitions"] = native
        saved = pq.read_table(target)
        out["file"] = rows_of(saved, None)
        out["file_metadata_keys"] = sorted(key.decode() for key in (saved.schema.metadata or {}))

        def replay(rows: Sequence[Mapping[str, Any]]) -> Any:
            replayed, replay_reader = from_moments(rows, metrics=specs, control=C)
            with replay_reader:
                return read(replayed, replay_reader, counts=False)

        rows = saved.to_pylist()
        out["replay"] = attempt(lambda: replay(rows))
        out["agreement"] = attempt(lambda: agreement(native, out["replay"]))
        edited = [dict(row) for row in rows]
        edited[0]["n"] = edited[0]["n"] + 1
        out["replay_edited_count"] = attempt(lambda: replay(edited))
        out["replay_one_arm_missing"] = attempt(
            lambda: replay([row for row in rows if row["group_id"] != T])
        )
        stale = [dict(row, moments_format=1) for row in rows]
        out["replay_old_format"] = attempt(lambda: replay(stale))
        return out

    return in_tmp(inside)


# --------------------------------------------------------------------------------------
# The workflows a reader answers
# --------------------------------------------------------------------------------------


@call(
    "workflows.counts_and_checks",
    "unit counts, SRM in both modes, the health check and allocation history",
)
def workflows_counts_and_checks() -> Any:
    def then(experiment: Any, reader: Any, _result: Any, _con: Any) -> Any:
        return {
            "srm_always_valid": attempt(lambda: workflows.srm(experiment, reader)),
            "srm_fixed": attempt(lambda: workflows.srm(experiment, reader, inference="fixed")),
            "srm_expected_70_30": attempt(
                lambda: workflows.srm(
                    experiment, reader, expected={C: 0.7, T: 0.3}, inference="fixed"
                )
            ),
            "srm_alpha_half": attempt(
                lambda: workflows.srm(
                    experiment, reader, expected={C: 0.7, T: 0.3}, inference="fixed", alpha=0.5
                )
            ),
            "health": attempt(lambda: workflows.health_check(experiment, reader).checks),
            "allocation_history": attempt(lambda: workflows.allocation_history(experiment, reader)),
            "metrics": attempt(lambda: [m.name for m in workflows.metrics(experiment, reader)]),
            "available_metrics": attempt(
                lambda: [m.name for m in workflows.available_metrics(experiment, reader)]
            ),
            "definition": attempt(lambda: workflows.experiment_definition(experiment, reader)),
            "plan": attempt(lambda: workflows.compiled_decision_plan(experiment, reader)),
        }

    return {
        "independent": market_study(
            ("revenue", "purchased"), experiment=INDEPENDENT, reading={"then": then}
        ),
        "undeclared_allocation": market_study(("revenue",), reading={"then": then, "counts": True}),
        "unequal_arms": market_study(
            ("revenue",),
            units=[u for i, u in enumerate(market_units(80)) if i % 2 == 0 or i < 40],
            experiment=INDEPENDENT,
            reading={"then": then},
        ),
    }


@call(
    "workflows.planning_baseline",
    "the planning baseline of each metric kind, with CUPED history and a cluster",
)
def workflows_planning_baseline() -> Any:
    def baselines(experiment: Any, reader: Any, _result: Any, _con: Any) -> Any:
        return {
            m.name: attempt(
                lambda name=m.name: workflows.planning_baseline(experiment, reader, name)
            )
            for m in workflows.metrics(experiment, reader)
        }

    def only(metrics: Sequence[Any], **more: Any) -> Any:
        return bound(
            {"m.yaml": market(metrics, **more)},
            market_tables(),
            lambda e, r, con, _root: baselines(e, r, None, con),
        )

    p90 = metric(
        "p90_revenue",
        type="quantile",
        fact="purchase",
        aggregation="sum",
        quantile=0.9,
        window_days=7,
    )
    return {
        "plain": only(ALL_KINDS),
        "quantile": only((p90,)),
        "pre_periods": only(("revenue", "order_value", "purchased"), experiment=FORTNIGHT),
        "cluster": only(("revenue", "order_value"), experiment={"cluster": "store_id"}),
        "unknown_metric": bound(
            {"m.yaml": market(("revenue",))},
            market_tables(),
            lambda e, r, _con, _root: workflows.planning_baseline(e, r, "nope"),
        ),
    }


@call(
    "workflows.materialize",
    "materialize before reading: the same readout, and the temp tables it leaves",
)
def workflows_materialize() -> Any:
    def body(experiment: Any, reader: Any, con: Any, _root: Path) -> Any:
        out: dict[str, Any] = {"temp_tables:before": temp_tables(con)}
        out["materialize"] = attempt(lambda: workflows.materialize(experiment, reader))
        out["temp_tables:after"] = temp_tables(con)
        out.update(read(experiment, reader, con, moments=True))
        return out

    return {
        "plain": bound({"m.yaml": market(ALL_KINDS)}, market_tables(), body),
        "cuped": bound(
            {
                "m.yaml": market(
                    ("revenue", "order_value"),
                    plan={"primary": [entry("revenue", CUPED), entry("order_value", CUPED)]},
                    experiment=FORTNIGHT,
                )
            },
            market_tables(),
            body,
        ),
        "store_none": bound({"m.yaml": market(("revenue",))}, market_tables(), body, store="none"),
        "store_always": bound(
            {"m.yaml": market(("revenue",))}, market_tables(), body, store="always"
        ),
    }


@call(
    "workflows.sql_previews",
    "summary_sql and panel_sql executed: plain, CUPED, cluster and triggered",
)
def workflows_sql_previews() -> Any:
    def previews(experiment: Any, reader: Any, con: Any, _root: Path) -> Any:
        out = {"summary_sql": attempt(lambda: summary_rows(experiment, reader, con))}
        out["panel_sql_keys"] = attempt(lambda: sorted(query.panel_sql(experiment, reader)))
        out["panel_rows"] = attempt(
            lambda: {
                name: con.sql(text).to_pyarrow().num_rows
                for name, text in query.panel_sql(experiment, reader).items()
            }
        )
        return out

    def panel_relations(experiment: Any, reader: Any, _con: Any, _root: Path) -> Any:
        out: dict[str, Any] = {}
        for declared in workflows.metrics(experiment, reader):
            for population in ("assigned", "triggered"):
                out[f"{declared.name}:{population}"] = attempt(
                    lambda m=declared, p=population: [
                        part.to_pyarrow().num_rows if hasattr(part, "to_pyarrow") else part
                        for part in query.build_panel_for_metric(
                            experiment, reader, m, population=p
                        )
                        if part is None or isinstance(part, str) or hasattr(part, "columns")
                    ]
                )
        return out

    return {
        "plain": bound({"m.yaml": market(ALL_KINDS)}, market_tables(), previews),
        "cuped": bound(
            {
                "m.yaml": market(
                    ("revenue", "order_value"),
                    plan={"primary": [entry("revenue", CUPED), entry("order_value", CUPED)]},
                    experiment=FORTNIGHT,
                )
            },
            market_tables(),
            previews,
        ),
        "cluster": bound(
            {"m.yaml": market(("revenue", "order_value"), experiment={"cluster": "store_id"})},
            market_tables(),
            previews,
        ),
        "trigger": bound(
            {"m.yaml": market(("revenue",), **TRIGGERED)},
            market_tables(),
            previews,
            source_snapshot_evidence=snapshot_evidence(),
        ),
        "panel_relations": bound(
            {"m.yaml": market(("revenue", "order_value"), **TRIGGERED)},
            market_tables(),
            panel_relations,
            source_snapshot_evidence=snapshot_evidence(),
        ),
    }


# --------------------------------------------------------------------------------------
# CUPED on the reader: the implicit pre-period covariate
# --------------------------------------------------------------------------------------

PRE_REVENUE = CupedCovariate(name="pre_revenue", kind="continuous")


def cuped_plan(
    names: Sequence[str], decision: Mapping[str, Any] = CUPED, *more: Any
) -> dict[str, Any]:
    return {"primary": [entry(name, decision, *more) for name in names]}


@call(
    "cuped.implicit.kinds", "implicit pre-period CUPED on a mean, a count, a conversion and a ratio"
)
def cuped_implicit_kinds() -> Any:
    names = ("revenue", "orders", "purchased", "order_value", "minutes")
    return market_study(
        names,
        plan=cuped_plan(names, UNADJUSTED, [CUPED]),
        experiment=FORTNIGHT,
        reading={"moments": True, "summary": True},
    )


@call(
    "cuped.implicit.frame_parity",
    "the same units through definitions and a unit summary, CUPED deciding",
)
def cuped_implicit_frame_parity() -> Any:
    units = market_units()
    method = Method.cuped(covariates=PRE_REVENUE)
    return both_paths(
        units,
        {
            "metrics": ("revenue", "order_value", "purchased"),
            "plan": cuped_plan(("revenue", "order_value", "purchased")),
            "experiment": FORTNIGHT,
        },
        [
            MetricSpec(name="revenue", type="mean", decision_method=method),
            MetricSpec(
                name="order_value",
                type="ratio",
                numerator="revenue",
                denominator="orders",
                decision_method=method,
            ),
            MetricSpec(
                name="purchased",
                type="conversion",
                decision_method=Method.cuped(
                    covariates=CupedCovariate(name="pre_orders", kind="continuous")
                ),
            ),
        ],
        panel=[
            MetricSpec(name="revenue", type="mean", decision_method=method),
            MetricSpec(
                name="order_value",
                type="ratio",
                numerator="revenue",
                denominator="orders",
                decision_method=method,
            ),
        ],
    )


@call(
    "cuped.implicit.lookback",
    "n_pre_periods of 0, 1, 3, 14 and 400 with CUPED requested; a negative one",
)
def cuped_implicit_lookback() -> Any:
    return {
        str(days): market_study(
            ("revenue",),
            plan=primary("revenue", CUPED),
            experiment={"n_pre_periods": days},
            reading={"moments": True},
        )
        for days in (0, 1, 3, 14, 400, -1)
    }


@call(
    "cuped.implicit.window_edges",
    "pre-period events at each edge of the lookback and at the exposure instant",
)
def cuped_implicit_window_edges() -> Any:
    def activity(m: int, at: datetime) -> Any:
        opens = MIDNIGHT - timedelta(days=3)
        return [
            *flags(m, at - TICK, MIDNIGHT, opens, opens - TICK, at),
            (at + timedelta(hours=1), "purchase", {"revenue": float(100 * m + m * m)}),
        ]

    return market_study(
        ("revenue",),
        tables=small_tables(activity),
        plan=primary("revenue", CUPED),
        experiment={"n_pre_periods": 3},
        reading={"moments": True, "summary": True},
    )


@call("cuped.implicit.day_boundary", "the lookback's opening day under two day boundaries")
def cuped_implicit_day_boundary() -> Any:
    def activity(m: int, at: datetime) -> Any:
        # Exposed 12:00 UTC on 3 March. Pre-period events at 03:00 and 21:00 UTC on 2 March.
        return [
            *flags(m, MIDNIGHT - timedelta(hours=21), MIDNIGHT - timedelta(hours=3)),
            (at + timedelta(hours=1), "purchase", {"revenue": float(100 * m + m * m)}),
        ]

    return {
        boundary: market_study(
            ("revenue",),
            tables=small_tables(activity),
            plan=primary("revenue", CUPED),
            experiment={"n_pre_periods": 1, "day_boundary": boundary},
            reading={"moments": True},
        )
        for boundary in ("UTC", "UTC-05:00", "UTC+05:30")
    }


@call(
    "cuped.implicit.no_history",
    "no unit has pre-period activity; one arm has none; a constant covariate",
)
def cuped_implicit_no_history() -> Any:
    units = market_units()
    nobody = [{**unit, "pre": []} for unit in units]
    one_arm = [{**unit, "pre": unit["pre"] if unit["arm"] == C else []} for unit in units]
    constant = [{**unit, "pre": [4.0]} for unit in units]
    return {
        name: market_study(
            ("revenue", "order_value"),
            units=chosen,
            plan=cuped_plan(("revenue", "order_value"), UNADJUSTED, [CUPED]),
            experiment=FORTNIGHT,
            reading={"moments": True},
        )
        for name, chosen in (("nobody", nobody), ("control_only", one_arm), ("constant", constant))
    }


@call(
    "cuped.implicit.imbalance", "a pre-period covariate that differs by arm: the balance advisory"
)
def cuped_implicit_imbalance() -> Any:
    units = [
        {**unit, "pre": [*unit["pre"], 16.0] if unit["arm"] == T else unit["pre"]}
        for unit in market_units()
    ]
    return market_study(
        ("revenue",), units=units, plan=primary("revenue", CUPED), experiment=FORTNIGHT
    )


@call("cuped.implicit.censored", "CUPED when the loaded date censors some units' outcome windows")
def cuped_implicit_censored() -> Any:
    return {
        day: market_study(
            ("revenue", "order_value"),
            rows={"loaded": datetime(2025, 3, int(day), 12)},
            plan=cuped_plan(("revenue", "order_value")),
            experiment=FORTNIGHT,
            reading={"moments": True},
        )
        for day in ("08", "09", "10")
    }


@call("cuped.implicit.three_arms", "implicit CUPED with two treatment arms")
def cuped_implicit_three_arms() -> Any:
    return market_study(
        ("revenue", "order_value"),
        units=market_units(arms=(C, T, "variant_b")),
        plan=cuped_plan(("revenue", "order_value"), UNADJUSTED, [CUPED]),
        experiment=FORTNIGHT,
        reading={"moments": True},
    )


# --------------------------------------------------------------------------------------
# CUPED on the reader: property and measure bindings, missing-value policies
# --------------------------------------------------------------------------------------


@call(
    "cuped.property.bindings",
    "a property covariate by bare name, by alias, with a source, and at run time",
)
def cuped_property_bindings() -> Any:
    aliased = covariate("history", property="tenure")
    sourced = covariate("history", property="tenure", source="events")
    return {
        "bare_name": market_study(
            ("revenue",), plan=primary("revenue", scalar(TENURE)), reading={"moments": True}
        ),
        "alias": market_study(("revenue",), plan=primary("revenue", scalar(aliased))),
        "alias_and_source": market_study(("revenue",), plan=primary("revenue", scalar(sourced))),
        "with_pre_periods": market_study(
            ("revenue",), plan=primary("revenue", scalar(TENURE)), experiment=FORTNIGHT
        ),
        "call_time_binding": market_study(
            ("revenue",),
            reading={
                "run_options": {
                    "decision_method": Method.cuped(
                        covariates=CupedCovariateBinding(
                            name="history", kind="continuous", property="tenure", source="events"
                        )
                    )
                }
            },
        ),
        "call_time_declared_alias": market_study(
            ("revenue", "orders"),
            plan={
                "primary": [
                    entry("revenue", UNADJUSTED, [scalar(aliased, name="adjusted")]),
                    "orders",
                ]
            },
            reading={"run_options": {"decision_method": Method.cuped(covariates="history")}},
        ),
        "call_time_declared_alias_same_method": market_study(
            ("revenue",),
            plan=primary("revenue", UNADJUSTED, [scalar(aliased, name="adjusted")]),
            reading={
                "run_options": {
                    "decision_method": Method.cuped(name="adjusted", covariates="history"),
                    "sensitivity_methods": (),
                }
            },
        ),
        "call_time_name": market_study(
            ("revenue",),
            reading={"run_options": {"decision_method": Method.cuped(covariates="tenure")}},
        ),
        "call_time_typed": market_study(
            ("revenue",),
            reading={
                "run_options": {
                    "decision_method": Method.cuped(
                        covariates=CupedCovariate(name="tenure", kind="continuous", missing="zero")
                    )
                }
            },
        ),
        "call_time_keeps_declared_alias": market_study(
            ("revenue",),
            plan=primary("revenue", UNADJUSTED, [scalar(aliased, name="adjusted")]),
            reading={
                "run_options": {
                    "decision_method": Method.cuped(
                        covariates=CupedCovariate(name="history", kind="continuous")
                    )
                }
            },
        ),
    }


@call(
    "cuped.property.frame_parity", "a property covariate against the same column on a unit summary"
)
def cuped_property_frame_parity() -> Any:
    units = market_units()
    return both_paths(
        units,
        {
            "metrics": ("revenue", "order_value"),
            "plan": cuped_plan(("revenue", "order_value"), scalar(TENURE)),
        },
        [
            MetricSpec(
                name="revenue",
                type="mean",
                decision_method=Method.cuped(
                    covariates=CupedCovariate(name="tenure", kind="continuous")
                ),
            ),
            MetricSpec(
                name="order_value",
                type="ratio",
                numerator="revenue",
                denominator="orders",
                decision_method=Method.cuped(
                    covariates=CupedCovariate(name="tenure", kind="continuous")
                ),
            ),
        ],
    )


def tenure_missing(
    units: Sequence[Mapping[str, Any]], who: Callable[[int], bool]
) -> list[dict[str, Any]]:
    return [
        {**unit, "tenure": None if who(index) else unit["tenure"]}
        for index, unit in enumerate(units)
    ]


@call(
    "cuped.property.missing",
    "a property covariate missing on some units under refuse, zero and impute",
)
def cuped_property_missing() -> Any:
    units = market_units()
    cases = {
        "some": tenure_missing(units, lambda i: i % 5 == 0),
        "one_arm": tenure_missing(units, lambda i: i % 2 == 1 and i < 20),
        "all": tenure_missing(units, lambda _i: True),
    }
    out: dict[str, Any] = {}
    for name, chosen in cases.items():
        for policy in ("refuse", "zero", "impute"):
            out[f"{name}:{policy}"] = market_study(
                ("revenue",),
                units=chosen,
                plan=primary("revenue", UNADJUSTED, [scalar(covariate("tenure", missing=policy))]),
                reading={"moments": policy != "refuse"},
            )
    out["impute_indicator_scalar"] = market_study(
        ("revenue",),
        plan=primary("revenue", scalar(covariate("tenure", missing="impute-indicator"))),
    )
    return out


@call(
    "cuped.property.missing_frame_parity",
    "the fill policies against the same missing column on a unit summary",
)
def cuped_property_missing_frame_parity() -> Any:
    units = tenure_missing(market_units(), lambda i: i % 5 == 0)
    return {
        policy: both_paths(
            units,
            {
                "metrics": ("revenue",),
                "plan": primary("revenue", scalar(covariate("tenure", missing=policy))),
            },
            [
                MetricSpec(
                    name="revenue",
                    type="mean",
                    decision_method=Method.cuped(
                        covariates=CupedCovariate(name="tenure", kind="continuous", missing=policy)
                    ),
                )
            ],
        )
        for policy in ("refuse", "zero", "impute")
    }


@call(
    "directed.cuped_property_nan",
    "a property covariate holding NaN on some units: read as missing under each policy",
)
def directed_cuped_property_nan() -> Any:
    units = [
        {**unit, "tenure": float("nan") if index % 8 == 0 else unit["tenure"]}
        for index, unit in enumerate(market_units())
    ]
    return {
        policy: market_study(
            ("revenue",),
            units=units,
            plan=primary("revenue", UNADJUSTED, [scalar(covariate("tenure", missing=policy))]),
            reading={"moments": policy != "refuse"},
        )
        for policy in ("refuse", "zero", "impute")
    }


@call(
    "cuped.property.latest_row_rule",
    "the property is on the profile row only: later pre-exposure rows carry NULL",
)
def cuped_property_latest_row_rule() -> Any:
    return {
        policy: market_study(
            ("revenue",),
            rows={"profile_only": True},
            plan=primary("revenue", scalar(covariate("tenure", missing=policy))),
        )
        for policy in ("refuse", "zero")
    }


@call(
    "cuped.property.refusals",
    "a covariate no source has, an event-time one, a date, a string as continuous, reserved names",
)
def cuped_property_refusals() -> Any:
    def with_properties(*properties: Mapping[str, Any]) -> dict[str, Any]:
        return {"properties": [*PROPERTIES, *properties]}

    def bind(
        name: str, kind: str = "continuous", procedure: Callable[..., Any] = scalar, **more: Any
    ) -> Any:
        return primary("revenue", procedure(covariate(name, kind, **more)))

    twice = {
        "name": "profiles",
        "sql": "SELECT user_id, ts, tenure FROM events WHERE event = 'profile'",
        "timestamp_column": "ts",
        "entities": ["user_id"],
        "facts": [],
        "properties": [PROPERTIES[0]],
    }
    return {
        "unresolved": market_study(("revenue",), plan=bind("nope")),
        "unresolved_source": market_study(
            ("revenue",), plan=bind("history", property="tenure", source="elsewhere")
        ),
        "event_time": market_study(
            ("revenue",),
            source=with_properties({"name": "live_score", "column": "score", "dtype": "float"}),
            plan=bind("live_score"),
        ),
        "date": market_study(
            ("revenue",),
            source=with_properties(
                {"name": "seen", "column": "ts", "dtype": "date", "as_of": "static"}
            ),
            plan=bind("seen"),
        ),
        "string_as_continuous": market_study(("revenue",), plan=bind("region")),
        "string_as_continuous_linear": market_study(
            ("revenue",), plan=bind("region", procedure=linear)
        ),
        "number_as_categorical": market_study(
            ("revenue",), plan=bind("tenure", "categorical", procedure=linear)
        ),
        "static_string_categorical": market_study(
            ("revenue",), plan=bind("country", "categorical", procedure=linear)
        ),
        "ambiguous": market_study(("revenue",), sources=[twice], plan=bind("tenure")),
        "ambiguous_named": market_study(
            ("revenue",),
            sources=[twice],
            plan=bind("history", property="tenure", source="profiles"),
        ),
        "reserved_alias": market_study(("revenue",), plan=bind("unit_id", property="tenure")),
        "property_and_measure": market_study(
            ("revenue",),
            plan=bind(
                "history", property="tenure", measure={"fact": "purchase", "aggregation": "sum"}
            ),
        ),
        "source_without_property": market_study(("revenue",), plan=bind("tenure", source="events")),
        "two_covariates_scalar": market_study(
            ("revenue",),
            plan=primary("revenue", {**CUPED, "covariates": [TENURE, SCORE]}),
        ),
        "categorical_scalar": market_study(("revenue",), plan=bind("region", "categorical")),
        "covariates_on_unadjusted": market_study(
            ("revenue",), plan=primary("revenue", {"name": "plain", "covariates": [TENURE]})
        ),
    }


@call(
    "cuped.measure.bindings",
    "a pre-period measure as the covariate: each aggregation, a filter, another fact",
)
def cuped_measure_bindings() -> Any:
    def measured(aggregation: str, fact: str = "purchase", **more: Any) -> Any:
        return covariate(
            "history", missing="zero", measure={"fact": fact, "aggregation": aggregation, **more}
        )

    out = {
        aggregation: market_study(
            ("revenue",),
            plan=primary("revenue", scalar(measured(aggregation))),
            experiment=FORTNIGHT,
            reading={"moments": True},
        )
        for aggregation in (
            "sum",
            "count",
            "count_distinct",
            "avg_event",
            "avg_calendar_day",
            "min",
            "max",
        )
    }
    out["filtered"] = market_study(
        ("revenue",),
        plan=primary(
            "revenue",
            scalar(
                measured("sum", filters=[{"property": "country", "op": "equals", "values": ["US"]}])
            ),
        ),
        experiment=FORTNIGHT,
        reading={"moments": True},
    )
    out["occurrence_only_count"] = market_study(
        ("revenue",),
        plan=primary("revenue", scalar(measured("count", fact="profile"))),
        experiment={"n_pre_periods": 30},
        reading={"moments": True},
    )
    out["occurrence_only_sum"] = market_study(
        ("revenue",),
        plan=primary("revenue", scalar(measured("sum", fact="profile"))),
        experiment={"n_pre_periods": 30},
    )
    out["own_window_days"] = market_study(
        ("revenue",),
        plan=primary("revenue", scalar(measured("sum", window_days=3))),
        experiment=FORTNIGHT,
        reading={"moments": True},
    )
    out["without_pre_periods"] = market_study(
        ("revenue",), plan=primary("revenue", scalar(measured("sum")))
    )
    return out


@call(
    "cuped.measure.missing",
    "a measure covariate on units with no pre-period events under each policy",
)
def cuped_measure_missing() -> Any:
    def bound_to(policy: str) -> Any:
        return covariate(
            "history", missing=policy, measure={"fact": "purchase", "aggregation": "sum"}
        )

    out = {
        policy: market_study(
            ("revenue", "order_value"),
            plan=cuped_plan(("revenue", "order_value"), UNADJUSTED, [scalar(bound_to(policy))]),
            experiment=FORTNIGHT,
            reading={"moments": policy != "refuse"},
        )
        for policy in ("refuse", "zero", "impute")
    }
    everyone = [{**unit, "pre": unit["pre"] or [4.0]} for unit in market_units()]
    out["refuse_everyone_has_history"] = both_paths(
        everyone,
        {
            "metrics": ("revenue",),
            "plan": primary("revenue", scalar(bound_to("refuse"))),
            "experiment": FORTNIGHT,
        },
        [
            MetricSpec(
                name="revenue",
                type="mean",
                decision_method=Method.cuped(covariates=PRE_REVENUE),
            )
        ],
    )
    return out


@call(
    "cuped.families",
    "decision and sensitivity bound to different covariates; a run-time method over a declared one",
)
def cuped_families() -> Any:
    history = covariate(
        "history", missing="zero", measure={"fact": "purchase", "aggregation": "sum"}
    )
    return {
        "implicit_and_property": market_study(
            ("revenue",),
            plan=primary("revenue", CUPED, [scalar(TENURE, name="by_tenure")]),
            experiment=FORTNIGHT,
            reading={"moments": True},
        ),
        "property_and_measure": market_study(
            ("revenue",),
            plan=primary(
                "revenue", scalar(TENURE, name="by_tenure"), [scalar(history, name="by_history")]
            ),
            experiment=FORTNIGHT,
            reading={"moments": True},
        ),
        "three_families": market_study(
            ("revenue",),
            plan=primary(
                "revenue",
                CUPED,
                [scalar(TENURE, name="by_tenure"), scalar(SCORE, name="by_score"), UNADJUSTED],
            ),
            experiment=FORTNIGHT,
            reading={"moments": True},
        ),
        "per_metric": market_study(
            ("revenue", "orders"),
            plan={"primary": [entry("revenue", scalar(TENURE)), entry("orders", scalar(SCORE))]},
            reading={"moments": True},
        ),
        "run_overrides_declared": market_study(
            ("revenue", "orders"),
            plan={"primary": [entry("revenue", scalar(TENURE)), "orders"]},
            experiment=FORTNIGHT,
            reading={"run_options": {"decision_method": Method.cuped()}},
        ),
        "run_sensitivity_only": market_study(
            ("revenue",),
            experiment=FORTNIGHT,
            reading={"run_options": {"sensitivity_methods": [Method.cuped(), Method.unadjusted()]}},
        ),
        "run_unadjusted_over_declared": market_study(
            ("revenue",),
            plan=primary("revenue", CUPED),
            experiment=FORTNIGHT,
            reading={
                "run_options": {"decision_method": Method.unadjusted(), "sensitivity_methods": []}
            },
        ),
        "finite_sample_conversion": market_study(
            ("purchased",),
            plan=primary("purchased", {**CUPED, "conversion_inference": "finite_sample"}),
            experiment=FORTNIGHT,
        ),
    }


# --------------------------------------------------------------------------------------
# CUPED on the reader: several and categorical covariates
# --------------------------------------------------------------------------------------


def linear_spec(name: str = "revenue", **more: Any) -> Any:
    return MetricSpec(
        name=name,
        decision_method=Method.cuped_multicovariate(
            name="linear",
            covariates=[
                CupedCovariate(name="tenure", kind="continuous"),
                CupedCovariate(name="region", kind="categorical"),
            ],
        ),
        **more,
    )


@call("cuped.multi.shapes", "one continuous, one categorical, both, and three covariates on a mean")
def cuped_multi_shapes() -> Any:
    history = covariate(
        "history", missing="impute-indicator", measure={"fact": "purchase", "aggregation": "sum"}
    )
    shapes = {
        "continuous": (TENURE,),
        "categorical": (REGION,),
        "mixed": (TENURE, REGION),
        "two_continuous": (TENURE, SCORE),
        "two_categorical": (REGION, covariate("country", "categorical")),
        "with_measure": (TENURE, REGION, history),
    }
    return {
        name: market_study(
            ("revenue",),
            plan=primary("revenue", linear(*covariates)),
            experiment=FORTNIGHT,
        )
        for name, covariates in shapes.items()
    }


@call(
    "cuped.multi.frame_parity",
    "mixed covariates on a mean, a ratio and a conversion against a unit summary",
)
def cuped_multi_frame_parity() -> Any:
    units = market_units()
    names = ("revenue", "order_value", "purchased")
    return both_paths(
        units,
        {"metrics": names, "plan": cuped_plan(names, linear(TENURE, REGION))},
        [
            linear_spec("revenue", type="mean"),
            linear_spec("order_value", type="ratio", numerator="revenue", denominator="orders"),
            linear_spec("purchased", type="conversion"),
        ],
    )


@call(
    "cuped.multi.missing",
    "covariates missing on some units under refuse and impute-indicator; other policies",
)
def cuped_multi_missing() -> Any:
    units = market_units()
    holes = [
        {
            **unit,
            "tenure": None if i % 7 == 0 else unit["tenure"],
            "region": None if i % 9 == 0 else unit["region"],
        }
        for i, unit in enumerate(units)
    ]
    out: dict[str, Any] = {}
    for policy in ("refuse", "impute-indicator", "impute", "zero"):
        out[policy] = market_study(
            ("revenue",),
            units=holes,
            plan=primary(
                "revenue",
                linear(
                    covariate("tenure", missing=policy),
                    covariate("region", "categorical", missing=policy),
                ),
            ),
        )
    out["indicator_no_holes"] = market_study(
        ("revenue",),
        plan=primary(
            "revenue",
            linear(
                covariate("tenure", missing="impute-indicator"),
                covariate("region", "categorical", missing="impute-indicator"),
            ),
        ),
    )
    out["frame:impute-indicator"] = frame_study(
        holes,
        [
            MetricSpec(
                name="revenue",
                decision_method=Method.cuped_multicovariate(
                    name="linear",
                    covariates=[
                        CupedCovariate(
                            name="tenure", kind="continuous", missing="impute-indicator"
                        ),
                        CupedCovariate(
                            name="region", kind="categorical", missing="impute-indicator"
                        ),
                    ],
                ),
            )
        ],
    )
    out["agreement:impute-indicator"] = agreement(
        out["impute-indicator"], out["frame:impute-indicator"]
    )
    return out


@call("cuped.multi.declarations", "no covariates, a duplicate name, the method bound at run time")
def cuped_multi_declarations() -> Any:
    return {
        "none": market_study(
            ("revenue",),
            plan=primary(
                "revenue", {"name": "linear", "variance_reduction": "cuped_multicovariate"}
            ),
        ),
        "duplicate": market_study(("revenue",), plan=primary("revenue", linear(TENURE, TENURE))),
        "name_without_reduction": market_study(
            ("revenue",), plan=primary("revenue", {"name": "cuped_multicovariate"})
        ),
        "call_time": market_study(
            ("revenue",),
            reading={
                "run_options": {
                    "decision_method": Method.cuped_multicovariate(
                        covariates=[
                            CupedCovariate(name="tenure", kind="continuous"),
                            CupedCovariate(name="region", kind="categorical"),
                        ]
                    )
                }
            },
        ),
        "call_time_names": market_study(
            ("revenue",),
            reading={
                "run_options": {
                    "sensitivity_methods": [
                        Method.cuped_multicovariate(covariates=["tenure", "score"])
                    ]
                }
            },
        ),
    }


@call(
    "cuped.multi.rank",
    "a covariate that repeats another, a constant one, a level with one unit, a level in one arm",
)
def cuped_multi_rank() -> Any:
    units = market_units()
    copy = {
        "properties": [
            *PROPERTIES,
            {"name": "tenure_again", "column": "tenure", "dtype": "float", "as_of": "pre_exposure"},
        ]
    }
    doubled = {
        "sql": "SELECT *, 2 * tenure + 1 AS tenure_doubled FROM events",
        "properties": [
            *PROPERTIES,
            {
                "name": "tenure_doubled",
                "column": "tenure_doubled",
                "dtype": "float",
                "as_of": "pre_exposure",
            },
        ],
    }
    constant = [{**unit, "tenure": 100.0} for unit in units]
    singleton = [
        {**unit, "region": "south" if i == 0 else unit["region"]} for i, unit in enumerate(units)
    ]
    one_arm = [
        {**unit, "region": "south" if unit["arm"] == T and i < 12 else unit["region"]}
        for i, unit in enumerate(units)
    ]
    all_distinct = [{**unit, "region": f"r{i}"} for i, unit in enumerate(units)]
    return {
        "collinear": market_study(
            ("revenue",),
            source=doubled,
            plan=primary("revenue", linear(TENURE, covariate("tenure_doubled"))),
        ),
        "same_column_twice": market_study(
            ("revenue",),
            source=copy,
            plan=primary("revenue", linear(TENURE, covariate("tenure_again"))),
        ),
        "constant": market_study(
            ("revenue",), units=constant, plan=primary("revenue", linear(TENURE, REGION))
        ),
        "constant_alone": market_study(
            ("revenue",), units=constant, plan=primary("revenue", linear(TENURE))
        ),
        "singleton_level": market_study(
            ("revenue",), units=singleton, plan=primary("revenue", linear(REGION))
        ),
        "level_in_one_arm": market_study(
            ("revenue",), units=one_arm, plan=primary("revenue", linear(REGION))
        ),
        "every_unit_a_level": market_study(
            ("revenue",), units=all_distinct, plan=primary("revenue", linear(REGION))
        ),
        "few_units": market_study(
            ("revenue",), units=market_units(6), plan=primary("revenue", linear(TENURE, REGION))
        ),
    }


@call(
    "cuped.multi.magnitude_range",
    "outcome and covariate magnitudes just inside and just outside 1e-50 and 1e50",
)
def cuped_multi_magnitude_range() -> Any:
    def scaled(outcome: float = 1.0, tenure: float = 1.0) -> list[dict[str, Any]]:
        return [
            {
                **unit,
                "post": [amount * outcome for amount in unit["post"]],
                "tenure": unit["tenure"] * tenure,
            }
            for unit in market_units()
        ]

    out: dict[str, Any] = {}
    for label, factor in (
        ("1e-52", 1e-52),
        ("1e-49", 1e-49),
        ("1", 1.0),
        ("1e47", 1e47),
        ("1e51", 1e51),
    ):
        out[f"outcome_{label}"] = market_study(
            ("revenue",), units=scaled(outcome=factor), plan=primary("revenue", linear(TENURE))
        )
        out[f"covariate_{label}"] = market_study(
            ("revenue",), units=scaled(tenure=factor), plan=primary("revenue", linear(TENURE))
        )
    out["outcome_zero"] = market_study(
        ("revenue",), units=scaled(outcome=0.0), plan=primary("revenue", linear(TENURE))
    )
    out["ratio_denominator_1e51"] = market_study(
        (
            metric(
                "per_minute",
                type="ratio",
                numerator={"fact": "purchase", "aggregation": "sum", "window_days": 7},
                denominator={"fact": "session", "aggregation": "sum", "window_days": 7},
            ),
        ),
        plan=primary("per_minute", linear(TENURE)),
        source={
            "sql": "SELECT * REPLACE (CAST(duration AS DOUBLE) * 1e51 AS duration) FROM events"
        },
    )
    out["scalar_outcome_1e51"] = market_study(
        ("revenue",), units=scaled(outcome=1e51), plan=primary("revenue", scalar(TENURE))
    )
    return out


@call(
    "cuped.multi.categorical_route",
    "categorical covariates only: a continuous outcome reduced by cells, counts by the general fit",
)
def cuped_multi_categorical_route() -> Any:
    units = market_units()
    wide = [
        {**unit, "post": [float(2**40 + i)] if unit["post"] else []} for i, unit in enumerate(units)
    ]
    return {
        "count": market_study(("orders",), plan=primary("orders", linear(REGION))),
        "conversion": market_study(("purchased",), plan=primary("purchased", linear(REGION))),
        "count_ratio": market_study(
            (
                metric(
                    "orders_per_session",
                    type="ratio",
                    numerator={"fact": "purchase", "aggregation": "count", "window_days": 7},
                    denominator={"fact": "session", "aggregation": "count", "window_days": 7},
                ),
            ),
            plan=primary("orders_per_session", linear(REGION)),
        ),
        "continuous_outcome": market_study(("revenue",), plan=primary("revenue", linear(REGION))),
        "two_categoricals_count": market_study(
            ("orders",), plan=primary("orders", linear(REGION, covariate("country", "categorical")))
        ),
        "wide_outcome": market_study(
            ("revenue",), units=wide, plan=primary("revenue", linear(REGION))
        ),
    }


@call(
    "cuped.multi.ratio_denominators",
    "a multicovariate ratio whose treatment arm, then control arm, has no denominator",
)
def cuped_multi_ratio_denominators() -> Any:
    units = market_units(arms=(C, T, "variant_b"))

    def without_orders(arm: str) -> list[dict[str, Any]]:
        return [{**unit, "post": [] if unit["arm"] == arm else unit["post"]} for unit in units]

    return {
        name: market_study(
            ("order_value",),
            units=without_orders(arm),
            plan=primary("order_value", linear(*covariates)),
        )
        for name, arm, covariates in (
            ("treatment_empty", T, (TENURE, REGION)),
            ("control_empty", C, (TENURE, REGION)),
            ("treatment_empty_categorical", T, (REGION,)),
        )
    }


@call(
    "cuped.multi.combinations",
    "multicovariate CUPED with a fixed cap, a percentile cap, breakouts, a trigger, roles, three arms",
)
def cuped_multi_combinations() -> Any:
    fit = linear(TENURE, REGION)
    breakout = View.breakout(())
    return {
        "winsor_fixed": market_study(
            (metric("revenue", winsorization={"upper_value": 12.0}),), plan=primary("revenue", fit)
        ),
        "winsor_percentile": market_study(
            (metric("revenue", winsorization={"upper_percentile": 0.9}),),
            plan=primary("revenue", fit),
        ),
        "breakouts": market_study(
            ("revenue",),
            plan=primary("revenue", fit),
            experiment={"breakouts": [{"property": "country", "source": "events"}]},
            reading={"views": [breakout]},
        ),
        "triggered": market_study(
            ("revenue",),
            plan=primary("revenue", fit),
            **TRIGGERED,
            binding={"source_snapshot_evidence": snapshot_evidence()},
            reading={"views": [TRIGGERED_VIEW]},
        ),
        "roles": market_study(
            ("revenue", "orders", metric("minutes", preferred_direction="increase", margin=0.2)),
            plan={
                "primary": entry("revenue", fit),
                "secondaries": [entry("orders", fit)],
                "guardrails": [entry("minutes", fit)],
            },
        ),
        "three_arms": market_study(
            ("revenue",), units=market_units(arms=(C, T, "variant_b")), plan=primary("revenue", fit)
        ),
        "sequential": market_study(
            ("revenue",),
            plan={**primary("revenue", fit), "inference": {"kind": "asymptotic_mean"}},
        ),
        "censored": market_study(
            ("revenue",), rows={"loaded": datetime(2025, 3, 9, 12)}, plan=primary("revenue", fit)
        ),
        "export": market_study(
            ("revenue",), plan=primary("revenue", fit), reading={"moments": True}
        ),
    }


# --------------------------------------------------------------------------------------
# CUPED on the reader with other features of the reader
# --------------------------------------------------------------------------------------


@call(
    "cuped.with.trigger",
    "scalar CUPED on the triggered population: covariates stay anchored to assignment",
)
def cuped_with_trigger() -> Any:
    def activity(m: int, at: datetime) -> Any:
        trigger_at = at + timedelta(days=2)
        return [
            (trigger_at, "checkout_view", {}),
            (at - timedelta(hours=2), "purchase", {"revenue": float(m)}),
            (at + timedelta(hours=1), "purchase", {"revenue": float(16 * m + m * m)}),
            (
                trigger_at + timedelta(hours=1),
                "purchase",
                {"revenue": float(256 * m + (m * m) % 7)},
            ),
        ]

    evidence = {"source_snapshot_evidence": snapshot_evidence()}
    reading = {"views": [TRIGGERED_VIEW], "moments": True}
    return {
        "market": market_study(
            ("revenue", "order_value"),
            plan=cuped_plan(("revenue", "order_value"), UNADJUSTED, [CUPED]),
            **{**TRIGGERED, "experiment": {**TRIGGERED["experiment"], **FORTNIGHT}},
            binding=evidence,
            reading=reading,
        ),
        "anchor": market_study(
            ("revenue",),
            tables=small_tables(activity),
            plan=primary("revenue", CUPED),
            **{**TRIGGERED, "experiment": {**TRIGGERED["experiment"], "n_pre_periods": 3}},
            binding=evidence,
            reading=reading,
        ),
        "property": market_study(
            ("revenue",),
            plan=primary("revenue", scalar(TENURE)),
            **TRIGGERED,
            binding=evidence,
            reading=reading,
        ),
    }


@call(
    "cuped.with.breakouts",
    "scalar CUPED by segment: the implicit covariate, a property, and two families at once",
)
def cuped_with_breakouts() -> Any:
    by_country = {"breakouts": [{"property": "country", "source": "events"}]}
    view = View.breakout(())
    return {
        "implicit": market_study(
            ("revenue",),
            plan=primary("revenue", UNADJUSTED, [CUPED]),
            experiment={**by_country, **FORTNIGHT},
            reading={"views": [view]},
        ),
        "property_missing_in_a_segment": market_study(
            ("revenue",),
            units=tenure_missing(market_units(), lambda i: i % 3 == 0 and i < 12),
            plan=primary("revenue", UNADJUSTED, [scalar(TENURE)]),
            experiment=by_country,
            reading={"views": [view]},
        ),
        "two_families": market_study(
            ("revenue",),
            plan=primary("revenue", CUPED, [scalar(TENURE, name="by_tenure")]),
            experiment={**by_country, **FORTNIGHT},
            reading={"views": [view]},
        ),
    }


@call("cuped.with.days", "scalar CUPED on the daily and as-of views: implicit, and a named binding")
def cuped_with_days() -> Any:
    views = [View.daily(), View.asof()]
    return {
        "implicit": market_study(
            ("revenue",),
            plan=primary("revenue", CUPED),
            experiment=FORTNIGHT,
            reading={"views": views},
        ),
        "property": market_study(
            ("revenue",), plan=primary("revenue", scalar(TENURE)), reading={"views": views}
        ),
        "multicovariate": market_study(
            ("revenue",), plan=primary("revenue", linear(TENURE)), reading={"views": views}
        ),
    }


def looked(
    experiment: Any,
    reader: Any,
    *,
    finalized: bool,
    as_of: Any,
    previous: Any = None,
    scope: Sequence[Any] = (),
) -> Any:
    """One sequential look: the captured snapshot, then the run that reads it.

    ``scope`` names the view read when the experiment has several.
    """
    step: dict[str, Any] = {}
    try:
        snapshot = workflows.capture_sequential(
            experiment, reader, finalized=finalized, previous=previous, as_of=as_of
        )
    except Exception as error:
        step["capture"] = {"$raised": raised(error)}
        snapshot = previous
    else:
        step["snapshot"] = attempt(lambda: snapshot)
    step["readout"] = attempt(
        lambda: (
            run(
                experiment,
                reader,
                capture=SequentialCaptureRequest(
                    finalized=finalized, as_of=as_of, previous=previous
                ),
            )
            .readout(*scope)
            .to_frame(backend="polars")
        )
    )
    step["saved_snapshot"] = attempt(lambda: workflows.sequential_snapshot(experiment, reader))
    return step, snapshot


@call(
    "cuped.with.sequential",
    "CUPED under a sequential plan: the exact e-process refuses, the asymptotic one captures and runs",
)
def cuped_with_sequential() -> Any:
    def plan(
        name: str, kind: str, method: Mapping[str, Any] = CUPED, **spec: Any
    ) -> dict[str, Any]:
        return {**primary(name, method), "inference": {"kind": kind, **spec}}

    def one_look(experiment: Any, reader: Any, _con: Any, _root: Path) -> Any:
        out = {"run_without_capture": attempt(lambda: brief(run(experiment, reader)))}
        out["look"], _ = looked(experiment, reader, finalized=True, as_of=date(2025, 3, 14))
        return out

    def sequential(
        names: Sequence[str], declared_plan: Mapping[str, Any], **experiment: Any
    ) -> Any:
        return bound(
            {"m.yaml": market(names, plan=declared_plan, experiment={**INDEPENDENT, **experiment})},
            market_tables(),
            one_look,
        )

    asymptotic = {"expected_decision_sample_size": 64}
    return {
        "always_valid": sequential(("revenue",), plan("revenue", "always_valid"), **FORTNIGHT),
        "asymptotic_mean": sequential(
            ("revenue",), plan("revenue", "asymptotic_mean", **asymptotic), **FORTNIGHT
        ),
        "asymptotic_mean_unadjusted": sequential(
            ("revenue",), plan("revenue", "asymptotic_mean", UNADJUSTED, **asymptotic)
        ),
        "asymptotic_mean_ratio": sequential(
            ("order_value",), plan("order_value", "asymptotic_mean", **asymptotic), **FORTNIGHT
        ),
        "asymptotic_mean_property": sequential(
            ("revenue",), plan("revenue", "asymptotic_mean", scalar(TENURE), **asymptotic)
        ),
        "asymptotic_mean_multicovariate": sequential(
            ("revenue",), plan("revenue", "asymptotic_mean", linear(TENURE), **asymptotic)
        ),
    }


@call(
    "state.sequential_cuped_looks",
    "three looks and one past the end, as of moving days on one log, CUPED, the asymptotic plan",
)
def state_sequential_cuped_looks() -> Any:
    units = market_units(96)
    # Units are exposed on 3 and 4 March with 7-day windows, and the log does not change: a look
    # as of a day sees the units whose windows have closed by then.
    looks = (date(2025, 3, 9), date(2025, 3, 10), date(2025, 3, 11), date(2025, 3, 12))

    def inside(root: Path) -> Any:
        declared = market(
            ("revenue",),
            plan={
                **primary("revenue", CUPED),
                "inference": {"kind": "asymptotic_mean", "expected_decision_sample_size": 96},
            },
            experiment={**FORTNIGHT, **INDEPENDENT},
        )
        path = write_definitions(root / "definitions", {"m.yaml": declared})
        con = warehouse({"events": events(market_rows(units))})
        out: dict[str, Any] = {}
        previous = None
        experiment, reader = from_definitions(path, con)
        with reader:
            out["not_finalized"] = attempt(
                lambda: workflows.capture_sequential(
                    experiment, reader, finalized=False, as_of=looks[0]
                )
            )
            out["no_horizon"] = attempt(
                lambda: workflows.capture_sequential(experiment, reader, finalized=True)
            )
        for number, as_of in enumerate(looks, start=1):
            experiment, reader = from_definitions(path, con)
            with reader:
                out[f"look_{number}"], previous = looked(
                    experiment, reader, finalized=True, as_of=as_of, previous=previous
                )
        experiment, reader = from_definitions(path, con)
        with reader:
            out["earlier_day_after_later"] = attempt(
                lambda: workflows.capture_sequential(
                    experiment, reader, finalized=True, previous=previous, as_of=date(2025, 3, 9)
                )
            )
        # A look taken on changed history: one unit's purchases are rewritten.
        con.raw_sql(
            "UPDATE events SET revenue = revenue + 1 WHERE event = 'purchase' "
            f"AND user_id = '{buyers(units)[0]}'"
        )
        experiment, reader = from_definitions(path, con)
        with reader:
            out["changed_history"] = attempt(
                lambda: workflows.capture_sequential(
                    experiment, reader, finalized=True, previous=previous, as_of=date(2025, 3, 12)
                )
            )
        con.disconnect()
        return out

    return in_tmp(inside)


@call(
    "cuped.export",
    "export moments with one scalar family, with several, and with a multicovariate fit; replay each",
)
def cuped_export() -> Any:
    def round_trip(
        specs: Sequence[Any], call_time: Any, experiment: Any, reader: Any, root: Path
    ) -> Any:
        target = root / "moments.parquet"
        workflows.export_moments(experiment, reader, target)
        saved = pq.read_table(target)
        out: dict[str, Any] = {
            "columns": saved.column_names,
            "rows": rows_of(
                saved,
                [c for c in saved.column_names if c not in ("decision_plan", "source_identity")],
            ),
            "metadata_keys": sorted(key.decode() for key in (saved.schema.metadata or {})),
        }
        native = read(experiment, reader, counts=False)

        def replay() -> Any:
            replayed, replay_reader = from_moments(saved.to_pylist(), metrics=specs, control=C)
            with replay_reader:
                return read(replayed, replay_reader, counts=False)

        out["definitions"] = native
        out["replay"] = attempt(replay)
        out["agreement"] = agreement(native, out["replay"])
        if call_time is not None:
            # The same methods as the definitions declare, named only when the cube is run.
            bare = [MetricSpec(name="revenue", type="mean")]
            decision, *sensitivity = call_time

            def named_at_run() -> Any:
                replayed, replay_reader = from_moments(saved.to_pylist(), metrics=bare, control=C)
                options = {"decision_method": decision, "sensitivity_methods": sensitivity}
                with replay_reader:
                    return read(replayed, replay_reader, counts=False, run_options=options)

            out["replay_call_time"] = attempt(named_at_run)
        return out

    def exported_from(
        decision: Any, sensitivity: Sequence[Any] = (), call_time: Any = None, **declared: Any
    ) -> Any:
        specs = [
            MetricSpec(
                name="revenue",
                type="mean",
                decision_method=decision,
                sensitivity_methods=list(sensitivity),
            )
        ]
        return bound(
            {"m.yaml": market(("revenue",), **declared)},
            market_tables(),
            lambda e, r, _con, root: round_trip(specs, call_time, e, r, root),
        )

    tenure = CupedCovariate(name="tenure", kind="continuous")
    score = CupedCovariate(name="score", kind="continuous")
    # The implicit pre-period covariate is exported as filled with zero.
    implicit = Method.cuped(
        covariates=CupedCovariate(name="pre_period", kind="continuous", missing="zero")
    )
    refusing = Method.cuped(covariates=CupedCovariate(name="pre_period", kind="continuous"))
    by_tenure = Method.cuped(name="by_tenure", covariates=tenure)
    fit = Method.cuped_multicovariate(
        name="linear", covariates=[tenure, CupedCovariate(name="region", kind="categorical")]
    )
    return {
        "one_family": exported_from(
            implicit,
            call_time=[Method.cuped()],
            plan=primary("revenue", CUPED),
            experiment=FORTNIGHT,
        ),
        "one_family_other_policy": exported_from(
            refusing, plan=primary("revenue", CUPED), experiment=FORTNIGHT
        ),
        "property_family": exported_from(
            Method.cuped(covariates=tenure), plan=primary("revenue", scalar(TENURE))
        ),
        "two_families": exported_from(
            implicit,
            [by_tenure],
            call_time=[Method.cuped(), by_tenure],
            plan=primary("revenue", CUPED, [scalar(TENURE, name="by_tenure")]),
            experiment=FORTNIGHT,
        ),
        "two_named_families": exported_from(
            by_tenure,
            [Method.cuped(name="by_score", covariates=score)],
            plan=primary(
                "revenue", scalar(TENURE, name="by_tenure"), [scalar(SCORE, name="by_score")]
            ),
        ),
        "multicovariate": exported_from(fit, plan=primary("revenue", linear(TENURE, REGION))),
        "categorical_only": exported_from(
            Method.cuped_multicovariate(
                name="linear", covariates=[CupedCovariate(name="region", kind="categorical")]
            ),
            plan=primary("revenue", linear(REGION)),
        ),
        "scalar_and_multicovariate": exported_from(
            implicit,
            [fit],
            call_time=[Method.cuped(), fit],
            plan=primary("revenue", CUPED, [linear(TENURE, REGION)]),
            experiment=FORTNIGHT,
        ),
    }


# --------------------------------------------------------------------------------------
# Refusals of the reader's own arguments
# --------------------------------------------------------------------------------------


@call(
    "refuse.binding_arguments",
    "from_definitions given values of the wrong kind for each reader argument",
)
def refuse_binding_arguments() -> Any:
    def bind(**binding: Any) -> Any:
        return bound(
            {"m.yaml": market(("revenue",))},
            market_tables(),
            lambda e, r, con, _root: read(e, r, con),
            **binding,
        )

    def bind_to(con: Any) -> Any:
        def inside(root: Path) -> Any:
            path = write_definitions(root / "definitions", {"m.yaml": market(("revenue",))})
            experiment, reader = from_definitions(path, con)
            with reader:
                return read(experiment, reader)

        return in_tmp(inside)

    return {
        "on_mixed_assignment": bind(on_mixed_assignment="ignore"),
        "store": bind(store="sometimes"),
        "backend_matches": bind(backend="duckdb"),
        "backend_other": bind(backend="snowflake"),
        "evidence_wrong_type": bind(source_snapshot_evidence={"cutoff": "2025-03-31"}),
        "experiment_name_unknown": bind(experiment_name="nope"),
        "connection_wrong_type": bind_to("duckdb://"),
        "connection_none": bind_to(None),
        "evidence_naive_cutoff": attempt(lambda: SourceSnapshotEvidence(datetime(2025, 3, 31), {})),
        "evidence_naive_watermark": attempt(
            lambda: SourceSnapshotEvidence(EVIDENCE_AT, {"events": datetime(2025, 3, 31)})
        ),
        "evidence_empty_feed_name": attempt(
            lambda: SourceSnapshotEvidence(EVIDENCE_AT, {"": EVIDENCE_AT})
        ),
        "evidence_unknown_feed": bind(
            source_snapshot_evidence=snapshot_evidence({"elsewhere": EVIDENCE_AT})
        ),
    }


@call(
    "refuse.run_arguments",
    "run on a reader given values of the wrong kind or an unsupported request",
)
def refuse_run_arguments() -> Any:
    def reading(**options: Any) -> Any:
        return market_study(
            ("revenue", "purchased"), experiment=FORTNIGHT, reading={"run_options": options}
        )

    return {
        "coherence": reading(coherence="eventual"),
        "population": reading(population="everyone"),
        "decision_method_text": reading(decision_method="cuped"),
        "sensitivity_not_a_list": reading(sensitivity_methods=Method.cuped()),
        "metrics_not_a_list": reading(metrics="revenue"),
        "estimands_late": reading(estimands=["late"]),
        "value_scale_absolute": reading(value_scale={"revenue": "absolute"}),
        "value_scale_unknown": reading(value_scale={"revenue": "percent"}),
        "prior": reading(prior={"mu": 0.0, "sigma": 0.1}),
        "views_wrong_type": reading(views=["daily"]),
    }


@call(
    "refuse.source_columns",
    "a fact source without the event column, the value column, the arm column; a blank fact name",
)
def refuse_source_columns() -> Any:
    rows = market_rows(market_units())

    def without(*names: str) -> dict[str, Any]:
        schema = pa.schema([f for f in EVENT_SCHEMA if f.name not in names])
        return {
            "events": events(
                [{k: v for k, v in row.items() if k not in names} for row in rows], schema
            )
        }

    return {
        "no_event": market_study(("revenue",), tables=without("event")),
        "no_value": market_study(("revenue",), tables=without("revenue")),
        "no_arm": market_study(("revenue",), tables=without("group_id")),
        "no_timestamp": market_study(("revenue",), tables=without("ts")),
        "no_unit": market_study(("revenue",), tables=without("user_id")),
        "no_property": market_study(("revenue",), tables=without("tenure")),
        "no_table": market_study(("revenue",), tables={"other": events(rows)}),
        "text_value": market_study(
            ("revenue",),
            source={"sql": "SELECT * REPLACE (CAST(revenue AS VARCHAR) AS revenue) FROM events"},
        ),
        "text_timestamp": market_study(
            ("revenue",),
            source={"sql": "SELECT * REPLACE (CAST(ts AS VARCHAR) AS ts) FROM events"},
        ),
        "integer_unit": market_study(
            ("revenue",),
            source={"sql": "SELECT * REPLACE (hash(user_id) % 1000000 AS user_id) FROM events"},
        ),
    }


@call(
    "refuse.unsupported_requests",
    "a percentile cap on the SQL previews, a quantile, an export with a cluster, a view the reader cannot cut",
)
def refuse_unsupported_requests() -> Any:
    capped = metric("revenue", winsorization={"upper_percentile": 0.9})
    median = metric(
        "median_revenue",
        type="quantile",
        fact="purchase",
        aggregation="sum",
        quantile=0.5,
        window_days=7,
    )

    def previews(experiment: Any, reader: Any, _result: Any, _con: Any) -> Any:
        return {
            "summary_sql": attempt(lambda: sorted(query.summary_sql(experiment, reader))),
            "panel_sql": attempt(lambda: sorted(query.panel_sql(experiment, reader))),
            "export": attempt(lambda: exported(experiment, reader)),
            "baseline": attempt(
                lambda: workflows.planning_baseline(
                    experiment, reader, workflows.metrics(experiment, reader)[0].name
                )
            ),
        }

    return {
        "percentile_cap": market_study((capped,), reading={"then": previews}),
        "fixed_cap": market_study(
            (metric("revenue", winsorization={"upper_value": 12.0}),),
            reading={"then": previews, "moments": True},
        ),
        "quantile": market_study((median,), reading={"then": previews}),
        "cluster_export": market_study(
            ("revenue",), experiment={"cluster": "store_id"}, reading={"then": previews}
        ),
        "breakout_undeclared": market_study(("revenue",), reading={"views": [View.breakout(())]}),
        "event_time_breakout": market_study(
            ("revenue",),
            source={
                "properties": [
                    *PROPERTIES,
                    {"name": "live", "column": "country", "dtype": "string"},
                ]
            },
            experiment={"breakouts": [{"property": "live", "source": "events"}]},
            reading={"views": [View.breakout(())]},
        ),
    }


# --------------------------------------------------------------------------------------
# Numeric edges and missing data
# --------------------------------------------------------------------------------------


def amounts(values: Callable[[int], Sequence[Any]], **options: Any) -> dict[str, Any]:
    """The small log where unit ``m`` buys each of ``values(m)`` an hour apart after exposure."""

    def activity(m: int, at: datetime) -> Any:
        return [
            (at + timedelta(hours=1 + i), "purchase", {"revenue": value})
            for i, value in enumerate(values(m))
        ]

    return small_tables(activity, **options)


EDGE_METRICS = ("revenue", "orders", "purchased", "order_value")


@call("edges.no_variance", "every unit the same outcome; one arm constant; every outcome zero")
def edges_no_variance() -> Any:
    return {
        "all_equal": market_study(EDGE_METRICS, tables=amounts(lambda m: [8.0])),
        "control_constant": market_study(
            EDGE_METRICS, tables=amounts(lambda m: [8.0] if m < 3 else [float(m)])
        ),
        "all_zero": market_study(EDGE_METRICS, tables=amounts(lambda m: [0.0])),
        "no_events": market_study(EDGE_METRICS, tables=amounts(lambda m: [])),
        "cuped_constant_outcome": market_study(
            ("revenue",),
            tables=amounts(lambda m: [8.0]),
            plan=primary("revenue", scalar(covariate("score", missing="zero"))),
        ),
    }


@call("edges.large_integers", "neighbouring integers above 2**53 as BIGINT values and as doubles")
def edges_large_integers() -> Any:
    big = 2**53
    schema = pa.schema(
        [f if f.name != "revenue" else pa.field("revenue", pa.int64()) for f in EVENT_SCHEMA]
    )

    def activity(m: int, at: datetime) -> Any:
        return [(at + timedelta(hours=1), "purchase", {"revenue": big + m})]

    rows = small_rows(activity)
    for row in rows:
        if row["user_id"] == "background" and row["revenue"] is not None:
            row["revenue"] = 1
    return {
        "bigint": market_study(
            ("revenue",), tables={"events": events(rows, schema)}, reading={"moments": True}
        ),
        "double": market_study(
            ("revenue",), tables=amounts(lambda m: [float(big + 2 * m)]), reading={"moments": True}
        ),
    }


@call("edges.decimals", "DECIMAL fact values, exact in the warehouse")
def edges_decimals() -> Any:
    schema = pa.schema(
        [
            f if f.name != "revenue" else pa.field("revenue", pa.decimal128(18, 4))
            for f in EVENT_SCHEMA
        ]
    )

    def activity(m: int, at: datetime) -> Any:
        return [
            (at + timedelta(hours=1), "purchase", {"revenue": Decimal("0.1") * m}),
            (at + timedelta(hours=2), "purchase", {"revenue": Decimal("0.2") * m}),
        ]

    rows = small_rows(activity)
    for row in rows:
        if row["user_id"] == "background" and row["revenue"] is not None:
            row["revenue"] = Decimal("1.0000")
    return market_study(
        EDGE_METRICS, tables={"events": events(rows, schema)}, reading={"moments": True}
    )


@call("edges.large_offset", "outcomes a small spread around 1e12, and around -1e12")
def edges_large_offset() -> Any:
    return {
        "positive": market_study(
            ("revenue",), tables=amounts(lambda m: [1e12 + m / 8]), reading={"moments": True}
        ),
        "negative": market_study(
            ("revenue",), tables=amounts(lambda m: [-1e12 + m / 8]), reading={"moments": True}
        ),
        "cuped": market_study(
            ("revenue",),
            tables=small_tables(
                lambda m, at: [
                    (at - timedelta(hours=2), "purchase", {"revenue": 1e12 + m / 4}),
                    (at + timedelta(hours=1), "purchase", {"revenue": 1e12 + m / 8 + (m % 2)}),
                ]
            ),
            plan=primary("revenue", CUPED),
            experiment={"n_pre_periods": 3},
            reading={"moments": True},
        ),
    }


@call(
    "edges.near_overflow",
    "outcomes near the largest double, non-finite values, and negative values",
)
def edges_near_overflow() -> Any:
    return {
        "1e154": market_study(
            ("revenue",), tables=amounts(lambda m: [m * 1e154]), reading={"moments": True}
        ),
        "1e300": market_study(
            ("revenue",), tables=amounts(lambda m: [m * 1e300]), reading={"moments": True}
        ),
        "sum_overflows": market_study(("revenue",), tables=amounts(lambda m: [1.5e308, 1.5e308])),
        "infinite": market_study(
            ("revenue",), tables=amounts(lambda m: [float("inf") if m == 1 else float(m)])
        ),
        "nan": market_study(
            ("revenue",), tables=amounts(lambda m: [float("nan") if m == 1 else float(m)])
        ),
        "negative": market_study(EDGE_METRICS, tables=amounts(lambda m: [-float(m), 1.0])),
        "tiny": market_study(
            ("revenue",), tables=amounts(lambda m: [m * 1e-300]), reading={"moments": True}
        ),
    }


@call("edges.row_order", "the same log in reversed and in shuffled row order")
def edges_row_order() -> Any:
    units = market_units()
    rows = market_rows(units)
    shuffled = list(rows)
    random.Random(3).shuffle(shuffled)
    names = ("revenue", "order_value", "purchased")
    declared = {"plan": cuped_plan(names, UNADJUSTED, [CUPED]), "experiment": FORTNIGHT}
    original = market_study(names, tables={"events": events(rows)}, **declared)
    out = {"original": original}
    for name, ordered in (("reversed", rows[::-1]), ("shuffled", shuffled)):
        again = market_study(names, tables={"events": events(ordered)}, **declared)
        out[f"{name}:agreement"] = agreement(original, again, rel=1e-12)
        out[name] = again
    return out


@call("edges.duplicate_rows", "the same event row twice, and two events at one instant")
def edges_duplicate_rows() -> Any:
    def twice(m: int, at: datetime) -> Any:
        row = (at + timedelta(hours=1), "purchase", {"revenue": float(m)})
        return [row, row, (at + timedelta(hours=1), "purchase", {"revenue": float(2 * m)})]

    declared = [
        metric("revenue"),
        metric("orders"),
        metric(
            "distinct_amounts",
            type="mean",
            fact="purchase",
            aggregation="count_distinct",
            window_days=7,
        ),
    ]
    return market_study(declared, tables=small_tables(twice), reading={"moments": True})


@call(
    "edges.unit_types",
    "integer unit ids, and unit ids that differ only in case or surrounding space",
)
def edges_unit_types() -> Any:
    units = market_units()
    renamed = [
        {**unit, "user_id": name}
        for unit, name in zip(
            units, ["a", "A", " a", "a ", *[u["user_id"] for u in units[4:]]], strict=True
        )
    ]
    return {
        "integer_ids": market_study(
            ("revenue",),
            source={
                "sql": "SELECT * REPLACE (CASE WHEN user_id = 'background' THEN -1 ELSE CAST(substr(user_id, 2) AS BIGINT) END AS user_id) FROM events"
            },
            reading={"moments": True},
        ),
        "near_equal_text_ids": market_study(("revenue",), units=renamed, reading={"moments": True}),
        "null_unit_rows": market_study(
            ("revenue",),
            tables={
                "events": events(
                    [
                        *market_rows(units),
                        {
                            **dict.fromkeys(EVENT_SCHEMA.names),
                            "ts": DAY0,
                            "event": "page_view",
                            "experiment_id": "market",
                            "group_id": C,
                        },
                        {
                            **dict.fromkeys(EVENT_SCHEMA.names),
                            "ts": DAY0 + timedelta(hours=1),
                            "event": "purchase",
                            "revenue": 64.0,
                        },
                    ]
                )
            },
            reading={"moments": True},
        ),
    }


# --------------------------------------------------------------------------------------
# The reader with other units, one call for each documented combination
# --------------------------------------------------------------------------------------


@call(
    "combo.breakouts",
    "segments: a static and a pre-exposure property, the summaries, and a missing bin",
)
def combo_breakouts() -> Any:
    units = market_units()
    units = [
        {**unit, "region": None if i % 8 == 0 else unit["region"]} for i, unit in enumerate(units)
    ]
    view = View.breakout(())

    def then(experiment: Any, reader: Any, _result: Any, _con: Any) -> Any:
        return {
            "breakout_summaries": attempt(lambda: workflows.breakout_summaries(experiment, reader)),
        }

    return market_study(
        ("revenue", "purchased"),
        units=units,
        experiment={
            "breakouts": [
                {"property": "country", "source": "events"},
                {"property": "region", "source": "events"},
            ]
        },
        reading={"views": [view], "then": then},
    )


@call("combo.factors", "a declared factor absorbed as a covariate, and its summaries")
def combo_factors() -> Any:
    def then(experiment: Any, reader: Any, _result: Any, _con: Any) -> Any:
        return {"factor_summaries": attempt(lambda: workflows.factor_summaries(experiment, reader))}

    return market_study(
        ("revenue",),
        experiment={"factors": [{"property": "country", "source": "events"}]},
        reading={"then": then},
    )


@call(
    "combo.days", "the daily and as-of views of the reader, the completion policy, and day values"
)
def combo_days() -> Any:
    return {
        "lift": market_study(("revenue",), reading={"views": [View.daily(), View.asof()]}),
        "completion_policy": market_study(
            ("revenue",),
            rows={"loaded": datetime(2025, 3, 10, 12)},
            reading={"views": [View.asof(completion_policy=True)]},
        ),
        "values": market_study(
            ("purchased",), units=market_units(12), reading={"views": [View.daily(values=True)]}
        ),
        "cohort_basis": market_study(
            ("revenue",), reading={"views": [View.daily(time_basis="cohort", values=True)]}
        ),
        "triggered": market_study(
            ("purchased",),
            units=market_units(12),
            **TRIGGERED,
            binding={"source_snapshot_evidence": snapshot_evidence()},
            reading={
                "views": [
                    View.daily(population="triggered", values=True),
                    View.asof(population="triggered"),
                ]
            },
        ),
    }


@call(
    "combo.sequential",
    "a sequential plan on the reader: one captured look and the readout, mean and conversion",
)
def combo_sequential() -> Any:
    def one_look(experiment: Any, reader: Any, _con: Any, _root: Path) -> Any:
        out = {"run_without_capture": attempt(lambda: brief(run(experiment, reader)))}
        out["look"], _ = looked(experiment, reader, finalized=True, as_of=date(2025, 3, 14))
        return out

    def sequential(name: str, **inference: Any) -> Any:
        declared = market(
            (name,), plan={"primary": name, "inference": inference}, experiment=INDEPENDENT
        )
        return bound({"m.yaml": declared}, market_tables(), one_look)

    return {
        "asymptotic_mean": sequential(
            "revenue", kind="asymptotic_mean", expected_decision_sample_size=64
        ),
        "always_valid_conversion": sequential("purchased", kind="always_valid", baseline_rate=0.8),
        "asymptotic_mean_ratio": sequential(
            "order_value", kind="asymptotic_mean", expected_decision_sample_size=64
        ),
    }


@call(
    "combo.winsorization", "a fixed cap on a mean metric read by the reader, alone and under CUPED"
)
def combo_winsorization() -> Any:
    capped = metric("revenue", winsorization={"upper_value": 12.0, "lower_value": 2.0})
    return {
        "fixed": market_study((capped,), reading={"moments": True}),
        "fixed_cuped": market_study(
            (capped,),
            plan=primary("revenue", CUPED),
            experiment=FORTNIGHT,
            reading={"moments": True},
        ),
        "percentile": market_study((metric("revenue", winsorization={"upper_percentile": 0.9}),)),
    }


@call("combo.prior", "a declared Normal prior on a plan entry read by the reader")
def combo_prior() -> Any:
    return market_study(
        ("revenue", "purchased"),
        plan={
            "primary": entry("revenue", prior={"mu": 0.0, "sigma": 0.05}),
            "secondaries": [
                entry("purchased", UNADJUSTED, [CUPED], prior={"mu": 0.0, "sigma": 0.02})
            ],
        },
        experiment=FORTNIGHT,
    )


@call(
    "combo.encouragement",
    "an encouragement design declared in YAML: ITT, compliance and LATE, and with CUPED",
)
def combo_encouragement() -> Any:
    design = {
        "design": {
            "mechanism": "encouragement",
            "uptake": {"fact": "checkout_view", "window_days": 7},
            "exclusion_restriction": {"justification": "the view changes nothing but the purchase"},
        }
    }
    estimands = {"run_options": {"estimands": ["itt", "compliance", "late"]}}
    return {
        "plain": market_study(("revenue",), experiment=design, reading=estimands),
        "cuped": market_study(
            ("revenue",),
            plan=primary("revenue", CUPED),
            experiment={**design, **FORTNIGHT},
            reading=estimands,
        ),
        "cluster_cuped": market_study(
            ("revenue",),
            plan=primary("revenue", CUPED),
            experiment={**design, **FORTNIGHT, "cluster": "store_id"},
            reading=estimands,
        ),
    }


@call(
    "combo.observational",
    "an observational design declared in YAML, with its adjustment covariates",
)
def combo_observational() -> Any:
    design = {
        "design": {
            "mechanism": "observational",
            "covariates": [
                {"property": "tenure", "source": "events"},
                {"property": "region", "source": "events"},
            ],
        }
    }
    return {
        "default": market_study(("revenue",), experiment=design),
        "cuped_multicovariate": market_study(
            ("revenue",), plan=primary("revenue", linear(TENURE, REGION)), experiment=design
        ),
        "cuped_scalar": market_study(
            ("revenue",), plan=primary("revenue", CUPED), experiment={**design, **FORTNIGHT}
        ),
    }


@call(
    "combo.quantile",
    "a quantile metric read by the reader: the median of session minutes, and of revenue with zeros",
)
def combo_quantile() -> Any:
    def median(name: str, fact: str) -> dict[str, Any]:
        return metric(
            name, type="quantile", fact=fact, aggregation="sum", quantile=0.5, window_days=7
        )

    return {
        "positive_outcome": market_study(
            (median("median_minutes", "session"), "revenue"),
            plan={"primary": "revenue", "secondaries": ["median_minutes"]},
        ),
        "median_at_zero": market_study((median("median_revenue", "purchase"),)),
    }


@call("combo.sitewide", "the reader's site volume for a sitewide estimate")
def combo_sitewide() -> Any:
    def then(experiment: Any, reader: Any, _result: Any, _con: Any) -> Any:
        return {
            m.name: attempt(lambda name=m.name: estimators.sitewide(experiment, reader, name))
            for m in workflows.metrics(experiment, reader)
        }

    total = metric("total_revenue", type="mean", fact="purchase", aggregation="sum")
    return {
        "unwindowed_and_windowed": market_study((total, "revenue"), reading={"then": then}),
        "cluster": market_study(
            (total,), experiment={"cluster": "store_id"}, reading={"then": then}
        ),
        "trigger": market_study(
            (total,),
            **TRIGGERED,
            binding={"source_snapshot_evidence": snapshot_evidence()},
            reading={
                "then": lambda e, r, _result, _con: attempt(
                    lambda: estimators.sitewide(e, r, "total_revenue", population="triggered")
                )
            },
        ),
    }


def parity_frame(result: Any) -> Any:
    """The readout columns two paths must agree on, without identifiers drawn at publication."""
    frame = result.readout().to_frame(backend="polars")
    keep = ("metric", "group_id", "method", "method_role", *PARITY_COLUMNS)
    return frame.select([c for c in keep if c in frame.columns])


@call(
    "combo.artifact",
    "the reader publishes a unit-day artifact; the artifact gives the definitions' numbers",
)
def combo_artifact() -> Any:
    names = ("revenue", "order_value", "purchased")

    def body(experiment: Any, reader: Any, con: Any, _root: Path) -> Any:
        out: dict[str, Any] = {
            "definitions": {"readout": norm(parity_frame(run(experiment, reader)))}
        }
        context = artifact_context(experiment, reader)
        store = WarehouseArtifactStore(con, schema_name="artifacts")
        requests = [entry.request for entry in unit_day_artifact_extension_catalog(context)]
        out["extension_kinds"] = sorted({request.kind for request in requests})
        ref = publish_unit_day_artifact(experiment, reader, store, extensions=requests)
        adopted, adopted_reader = from_unit_day_artifact(store, ref, expected_context=context)
        with adopted_reader:
            out["artifact"] = {
                "readout": attempt(lambda: parity_frame(run(adopted, adopted_reader)))
            }
        out["agreement"] = agreement(out["definitions"], out["artifact"])
        return out

    return {
        "cuped": bound(
            {
                "m.yaml": market(
                    names, plan=cuped_plan(names, UNADJUSTED, [CUPED]), experiment=FORTNIGHT
                )
            },
            market_tables(),
            body,
        ),
        "property_covariate": bound(
            {
                "m.yaml": market(
                    ("revenue",), plan=primary("revenue", scalar(TENURE), [linear(TENURE, REGION)])
                )
            },
            market_tables(),
            body,
        ),
    }


# --------------------------------------------------------------------------------------
# Directed cases: behaviours the calls above do not see, or that only one of them sees
# --------------------------------------------------------------------------------------


@call(
    "directed.captured_dimensions",
    "a filter and a covariate resolved through a joined dimension table, captured and live",
)
def directed_captured_dimensions() -> Any:
    units = market_units()
    users = pa.Table.from_pylist(
        [
            {"user_id": unit["user_id"], "tier": "gold" if i % 4 == 0 else "basic", "seats": i % 8}
            for i, unit in enumerate(units)
        ]
    )
    dimension = {
        "name": "users",
        "sql": "SELECT user_id, tier, seats FROM users",
        "entity": "user_id",
        "properties": [
            {"name": "tier", "column": "tier", "dtype": "string", "as_of": "static"},
            {"name": "seats", "column": "seats", "dtype": "int", "as_of": "static"},
        ],
    }
    gold = {"property": "tier", "op": "equals", "values": ["gold"]}
    declared = market(
        (metric("revenue"), metric("gold_revenue", **{**METRICS["revenue"], "filters": [gold]})),
        plan={"primary": [entry("revenue", scalar(covariate("seats"))), "gold_revenue"]},
        source={"dims": ["users"]},
        dim_sources=[dimension],
    )
    tables = {**market_tables(units), "users": users}
    return {
        mode: study({"m.yaml": declared}, tables, run_options={"coherence": mode})
        for mode in ("captured", "live")
    }


@call(
    "directed.sql_exposure_edges",
    "an SQL exposure that shares its query with a fact source, and one that lacks a column",
)
def directed_sql_exposure_edges() -> Any:
    shared = (
        "SELECT user_id AS unit_id, user_id, ts, group_id, experiment_id, event FROM events "
        "WHERE event = 'page_view' AND group_id IS NOT NULL"
    )
    views = {
        "name": "page_views",
        "sql": shared,
        "timestamp_column": "ts",
        "entities": ["user_id"],
        "facts": [{"name": "page_view", "column": None}],
    }
    return {
        "shared_query": market_study(
            (
                "revenue",
                metric("views", type="mean", fact="page_view", aggregation="count", window_days=7),
            ),
            facts=[fact for fact in FACTS if fact["name"] != "page_view"],
            sources=[views],
            exposure={"fact": None, "sql": shared},
        ),
        "no_arm_column": market_study(
            ("revenue",),
            exposure={
                "fact": None,
                "sql": "SELECT user_id AS unit_id, ts FROM events WHERE event = 'page_view'",
            },
        ),
        "no_rows": market_study(
            ("revenue",), exposure={"fact": None, "sql": f"{shared} AND user_id = 'nobody'"}
        ),
    }


@call(
    "directed.preview_breakouts",
    "summary_sql and panel_sql with a breakout, executed, and allocation history of a cluster",
)
def directed_preview_breakouts() -> Any:
    by_country = {"breakouts": [{"property": "country", "source": "events"}]}

    def previews(experiment: Any, reader: Any, con: Any, _root: Path) -> Any:
        breakouts = list(workflows.experiment_definition(experiment, reader).breakouts)
        return {
            "summary": attempt(
                lambda: {
                    name: rows_of(con.sql(text).to_pyarrow())
                    for name, text in query.summary_sql(experiment, reader, breakouts).items()
                }
            ),
            "panel_rows": attempt(
                lambda: {
                    name: con.sql(text).to_pyarrow().num_rows
                    for name, text in query.panel_sql(experiment, reader, breakouts).items()
                }
            ),
        }

    return {
        "breakout": bound(
            {"m.yaml": market(("revenue",), experiment=by_country)}, market_tables(), previews
        ),
        "cluster_history": bound(
            {"m.yaml": market(("revenue",), experiment={"cluster": "store_id"})},
            market_tables(),
            lambda e, r, _con, _root: {
                "allocation_history": attempt(lambda: ordered(workflows.allocation_history(e, r)))
            },
        ),
    }


@call(
    "directed.cuped_multi_edges",
    "covariates missing on the same units, one unit in an arm, a non-positive mean, no variance, 201 levels",
)
def directed_cuped_multi_edges() -> Any:
    units = market_units()
    indicators = linear(
        covariate("tenure", missing="impute-indicator"),
        covariate("region", "categorical", missing="impute-indicator"),
    )
    together = [
        {**unit, "tenure": None, "region": None} if i % 8 < 2 else unit
        for i, unit in enumerate(units)
    ]
    levels = [{**unit, "region": f"r{i % 201:03d}"} for i, unit in enumerate(market_units(402))]
    segments = [
        {**unit, "region": None if i % 8 < 2 else unit["region"]} for i, unit in enumerate(units)
    ]
    return {
        "missing_together": market_study(
            ("revenue",), units=together, plan=primary("revenue", indicators)
        ),
        "missing_together_continuous": market_study(
            ("revenue",),
            units=[
                {**unit, "tenure": None, "score": None} if i % 8 < 2 else unit
                for i, unit in enumerate(units)
            ],
            plan=primary(
                "revenue",
                linear(
                    covariate("tenure", missing="impute-indicator"),
                    covariate("score", missing="impute-indicator"),
                ),
            ),
        ),
        "one_treated_unit": market_study(
            ("revenue",), units=units[:3], plan=primary("revenue", linear(TENURE))
        ),
        "negative_outcome": market_study(
            ("revenue",),
            units=[{**unit, "post": [-amount for amount in unit["post"]]} for unit in units],
            plan=primary("revenue", linear(TENURE)),
        ),
        "constant_outcome": market_study(
            ("revenue",),
            units=[{**unit, "post": [8.0]} for unit in units],
            plan=primary("revenue", linear(TENURE)),
        ),
        "constant_outcome_categorical": market_study(
            ("revenue",),
            units=[{**unit, "post": [8.0]} for unit in units],
            plan=primary("revenue", linear(REGION)),
        ),
        "levels_201": market_study(
            ("revenue",), units=levels, plan=primary("revenue", linear(TENURE, REGION))
        ),
        "null_segment": market_study(
            ("revenue",),
            units=segments,
            plan=primary("revenue", linear(TENURE)),
            experiment={"breakouts": [{"property": "region", "source": "events"}]},
            reading={"views": [View.breakout(())]},
        ),
    }


@call(
    "directed.observational_unit_rows",
    "an observational design weighted on its covariates, one of them named as the cluster column is",
)
def directed_observational_unit_rows() -> Any:
    def design(*covariates: str) -> dict[str, Any]:
        return {
            "design": {
                "mechanism": "observational",
                "covariates": [{"property": name, "source": "events"} for name in covariates],
            }
        }

    weighted = primary("revenue", {"name": "iptw"})
    reserved = {"name": "cluster_id", "column": "tenure", "dtype": "float", "as_of": "pre_exposure"}
    return {
        "iptw": market_study(("revenue",), plan=weighted, experiment=design("tenure", "region")),
        "iptw_live": market_study(
            ("revenue",),
            plan=weighted,
            experiment=design("tenure"),
            reading={"run_options": {"coherence": "live"}},
        ),
        "reserved_name": market_study(
            ("revenue",),
            plan=weighted,
            source={"properties": [*PROPERTIES, reserved]},
            experiment=design("tenure", "cluster_id"),
        ),
    }


@call(
    "directed.triggered_sequential",
    "a sequential look at the triggered population with CUPED: a certified feed, an unknown one, none",
)
def directed_triggered_sequential() -> Any:
    def one_look(experiment: Any, reader: Any, _con: Any, _root: Path) -> Any:
        watched, _ = looked(
            experiment.with_views(TRIGGERED_VIEW),
            reader,
            finalized=True,
            as_of=date(2025, 3, 14),
            scope=(TRIGGERED_VIEW,),
        )
        return watched

    declared = market(
        ("revenue",),
        plan={
            **primary("revenue", CUPED),
            "inference": {"kind": "asymptotic_mean", "expected_decision_sample_size": 64},
        },
        exposures=TRIGGERED["exposures"],
        experiment={**TRIGGERED["experiment"], **FORTNIGHT, **INDEPENDENT},
    )
    cases = {
        "certified": {"source_snapshot_evidence": snapshot_evidence()},
        "watermark_unknown": {"source_snapshot_evidence": snapshot_evidence({"events": None})},
        "no_evidence": {},
    }
    return {
        name: bound({"m.yaml": declared}, market_tables(), one_look, **binding)
        for name, binding in cases.items()
    }


@call(
    "directed.start_and_end_at_noon",
    "start and end declared at noon: exposures the evening before, that morning, and the last evening",
)
def directed_start_and_end_at_noon() -> Any:
    moments = {
        "evening_before": datetime(2025, 3, 2, 23, 0),
        "that_morning": datetime(2025, 3, 3, 9, 0),
        "that_afternoon": datetime(2025, 3, 3, 15, 0),
        "last_evening": datetime(2025, 3, 5, 18, 0),
        "morning_after": datetime(2025, 3, 6, 9, 0),
    }
    blank = dict.fromkeys(EVENT_SCHEMA.names)
    rows: list[dict[str, Any]] = []
    for a, arm in enumerate((C, T)):
        for k, at in enumerate(moments.values()):
            for twin in (1, 2):
                user = {**blank, "user_id": f"{arm[0]}{k}{twin}", "group_id": arm}
                rows.append({**user, "ts": at, "event": "page_view", "experiment_id": "market"})
                bought = {"event": "purchase", "revenue": float(2**k * (a + twin))}
                rows.append({**user, "ts": at + timedelta(hours=1), **bought})
    rows.append(
        {**blank, "user_id": "background", "ts": LOADED, "event": "purchase", "revenue": 1.0}
    )

    def then(experiment: Any, reader: Any, _result: Any, _con: Any) -> Any:
        return {
            "allocation_history": attempt(lambda: workflows.allocation_history(experiment, reader)),
            "srm": attempt(lambda: workflows.srm(experiment, reader, inference="fixed")),
            "health": attempt(lambda: workflows.health_check(experiment, reader).checks),
        }

    windows = {
        "noon": {"start": "2025-03-03T12:00:00", "end": "2025-03-05T12:00:00"},
        "midnight": {"start": "2025-03-03", "end": "2025-03-05"},
        "noon_utc_minus_5": {
            "start": "2025-03-03T12:00:00",
            "end": "2025-03-05T12:00:00",
            "day_boundary": "UTC-05:00",
        },
    }
    return {
        name: market_study(
            ("revenue",),
            tables={"events": events(rows)},
            experiment={**window, **INDEPENDENT},
            reading={"then": then, "moments": True},
        )
        for name, window in windows.items()
    }


@call(
    "directed.cuped_multi_inputs",
    "only the category missing, one category level, an infinite outcome, infinite and NaN covariates",
)
def directed_cuped_multi_inputs() -> Any:
    units = market_units()
    mixed = primary("revenue", linear(TENURE, REGION))

    def changed(name: str, value: Any) -> list[dict[str, Any]]:
        return [{**unit, name: value} if i == 5 else unit for i, unit in enumerate(units)]

    indicated = primary("revenue", linear(covariate("tenure", missing="impute-indicator"), REGION))
    return {
        "category_missing": market_study(("revenue",), units=changed("region", None), plan=mixed),
        "one_level": market_study(
            ("revenue",), units=[{**unit, "region": "east"} for unit in units], plan=mixed
        ),
        "infinite_outcome": market_study(
            ("revenue",), units=changed("post", [float("inf")]), plan=mixed
        ),
        "infinite_covariate": market_study(
            ("revenue",), units=changed("tenure", float("inf")), plan=mixed
        ),
        "nan_covariate_refuse": market_study(
            ("revenue",), units=changed("tenure", float("nan")), plan=mixed
        ),
        "nan_covariate_indicator": market_study(
            ("revenue",), units=changed("tenure", float("nan")), plan=indicated
        ),
        "infinite_scalar_covariate": market_study(
            ("revenue",),
            units=changed("tenure", float("inf")),
            plan=primary("revenue", scalar(TENURE)),
        ),
    }


@call(
    "directed.trigger_by_sql",
    "a trigger declared as SQL: the triggered readout, the health check, and a sequential look",
)
def directed_trigger_by_sql() -> Any:
    declared = {
        "exposures": [
            {
                "name": "checkout",
                "sql": "SELECT user_id AS unit_id, ts, group_id FROM events "
                "WHERE event = 'checkout_view'",
            }
        ],
        "experiment": {"trigger": "checkout", **INDEPENDENT},
    }
    evidence = {"source_snapshot_evidence": snapshot_evidence()}
    sequential = {
        "primary": "revenue",
        "inference": {"kind": "asymptotic_mean", "expected_decision_sample_size": 64},
    }
    return {
        "readout": market_study(
            ("revenue",),
            **declared,
            binding=evidence,
            reading={"views": [TRIGGERED_VIEW], "then": trigger_reads},
        ),
        "sequential": bound(
            {"m.yaml": market(("revenue",), plan=sequential, **declared)},
            market_tables(),
            lambda e, r, _con, _root: looked(e, r, finalized=True, as_of=date(2025, 3, 14))[0],
            **evidence,
        ),
    }


@call(
    "directed.capture_bound",
    "purchases in a table of their own, captured from the local midnight that opens the lookback",
)
def directed_capture_bound() -> Any:
    # Every unit is exposed on the first day, so its lookback opens where the capture does.
    cases = {
        "UTC": (NOON, datetime(2025, 2, 28)),
        "UTC+12:00": (datetime(2025, 3, 2, 18), datetime(2025, 2, 27, 12)),
        "UTC-05:00": (NOON, datetime(2025, 2, 28, 5)),
    }
    purchases = {
        "name": "purchases",
        "sql": "SELECT user_id, ts, event, revenue FROM purchases",
        "timestamp_column": "ts",
        "entities": ["user_id"],
        "facts": [{"name": "purchase", "column": "revenue"}],
    }

    def tables(exposed: datetime, opens: datetime) -> dict[str, Any]:
        def activity(m: int, at: datetime) -> Any:
            bought = {"revenue": float(100 * m + m * m)}
            return [
                *flags(m, opens, opens + timedelta(hours=1), opens - TICK, at - TICK),
                (at + timedelta(hours=1), "purchase", bought),
            ]

        rows = small_rows(activity, exposed=exposed)
        return {
            "events": events([row for row in rows if row["event"] != "purchase"]),
            "purchases": events([row for row in rows if row["event"] == "purchase"]),
        }

    return {
        boundary: market_study(
            ("revenue",),
            tables=tables(exposed, opens),
            facts=[fact for fact in FACTS if fact["name"] != "purchase"],
            sources=[purchases],
            plan=primary("revenue", CUPED),
            experiment={"n_pre_periods": 3, "day_boundary": boundary},
            reading={"moments": True, "summary": True},
        )
        for boundary, (exposed, opens) in cases.items()
    }


def uneven_units() -> list[dict[str, Any]]:
    """32 control and 16 treated units whose regions, stores and trigger rates differ by arm.

    The market fixture gives every arm the same mix of regions, which leaves a covariate's
    slope no work to do in the difference between arms.
    """
    out = []
    for i, unit in enumerate(market_units()):
        treated, j = unit["arm"] == T, i // 2
        if not treated:
            out.append(unit)
        elif j < 16:
            region = "north" if j % 4 < 2 else unit["region"]
            store = f"s1{j % 3:02d}"
            out.append({**unit, "region": region, "store_id": store, "triggered": j % 4 == 0})
    return out


@call(
    "directed.uneven_arms_cuped",
    "unequal arms with different category mixes: scalar, categorical and mixed CUPED on both paths",
)
def directed_uneven_arms_cuped() -> Any:
    units = uneven_units()
    names = ("revenue", "order_value", "purchased")
    tenure = CupedCovariate(name="tenure", kind="continuous")
    region = CupedCovariate(name="region", kind="categorical")

    def specs(method: Any) -> list[Any]:
        return [
            MetricSpec(name="revenue", type="mean", decision_method=method),
            MetricSpec(
                name="order_value",
                type="ratio",
                numerator="revenue",
                denominator="orders",
                decision_method=method,
            ),
            MetricSpec(name="purchased", type="conversion", decision_method=method),
        ]

    methods = {
        "unadjusted": (UNADJUSTED, Method.unadjusted(name="unadjusted")),
        "scalar": (scalar(TENURE), Method.cuped(covariates=tenure)),
        "categorical": (
            linear(REGION),
            Method.cuped_multicovariate(name="linear", covariates=[region]),
        ),
        "mixed": (
            linear(TENURE, REGION),
            Method.cuped_multicovariate(name="linear", covariates=[tenure, region]),
        ),
    }
    return {
        name: both_paths(
            units, {"metrics": names, "plan": cuped_plan(names, declared)}, specs(method)
        )
        for name, (declared, method) in methods.items()
    }


@call(
    "directed.uneven_category_cells",
    "a category mixed differently in each arm with enough units a cell to be reduced by cells",
)
def directed_uneven_category_cells() -> Any:
    swapped = {"east": "north", "north": "east", "west": "west"}
    units = [
        {**unit, "region": swapped[unit["region"]]} if unit["arm"] == T else unit
        for unit in market_units()
    ]
    method = Method.cuped_multicovariate(
        name="linear", covariates=[CupedCovariate(name="region", kind="categorical")]
    )
    return both_paths(
        units,
        {
            "metrics": ("revenue", "order_value"),
            "plan": cuped_plan(("revenue", "order_value"), linear(REGION)),
        },
        [
            MetricSpec(name="revenue", type="mean", decision_method=method),
            MetricSpec(
                name="order_value",
                type="ratio",
                numerator="revenue",
                denominator="orders",
                decision_method=method,
            ),
        ],
    )


@call(
    "directed.uneven_clusters",
    "eight control and three treated clusters of unequal size, on both paths",
)
def directed_uneven_clusters() -> Any:
    units = uneven_units()
    names = ("revenue", "order_value", "purchased")
    return both_paths(
        units,
        {"metrics": names, "experiment": {"cluster": "store_id", **INDEPENDENT}},
        [
            MetricSpec(name="revenue", type="mean"),
            MetricSpec(name="order_value", type="ratio", numerator="revenue", denominator="orders"),
            MetricSpec(name="purchased", type="conversion"),
        ],
        reading={"then": cluster_reads},
        frame={"cluster": "store_id"},
    )


@call(
    "directed.uneven_trigger",
    "arms of different size that trigger at different rates: rates, balance, readouts, CUPED",
)
def directed_uneven_trigger() -> Any:
    return market_study(
        ("revenue", "purchased"),
        units=uneven_units(),
        plan=cuped_plan(("revenue", "purchased"), UNADJUSTED, [CUPED]),
        exposures=TRIGGERED["exposures"],
        experiment={**TRIGGERED["experiment"], **FORTNIGHT, **INDEPENDENT},
        binding={"source_snapshot_evidence": snapshot_evidence()},
        reading={"views": [TRIGGERED_VIEW], "then": trigger_reads},
    )


@call(
    "directed.sitewide_incomplete",
    "a sitewide estimate whose outcome feed stops before the experiment's last day",
)
def directed_sitewide_incomplete() -> Any:
    total = metric("total_revenue", type="mean", fact="purchase", aggregation="sum")
    early = datetime(2025, 3, 4, 12, tzinfo=UTC)

    def sitewide(population: str) -> Any:
        return lambda e, r, _result, _con: attempt(
            lambda: estimators.sitewide(e, r, "total_revenue", population=population)
        )

    return {
        "assigned": market_study(
            (total,),
            binding={"source_snapshot_evidence": SourceSnapshotEvidence(early, {"events": early})},
            reading={"then": sitewide("assigned")},
        ),
        "triggered_uncertified": market_study(
            (total,),
            **TRIGGERED,
            binding={"source_snapshot_evidence": SourceSnapshotEvidence(early, {})},
            reading={"then": sitewide("triggered")},
        ),
        "triggered_certified_short": market_study(
            (total,),
            **TRIGGERED,
            binding={"source_snapshot_evidence": snapshot_evidence({"events": early})},
            reading={"then": sitewide("triggered")},
        ),
    }


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
