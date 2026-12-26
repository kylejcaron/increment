"""Snapshot of the public behaviour of saved runs (``increment.store``) in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as ``pilot/cases/store_old.json.xz``;
a path ending in ``.xz`` is written and read compressed. Recording, comparing and the command
line are shared with the other reference scripts: ``_record.py`` beside this file.

    python store_old.py write <path.json>      record every call's public output
    python store_old.py compare <path>         recompute and print every difference; exit 1 if any
    python store_old.py list                   print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

A run is saved with ``increment.run(experiment, reader, results_store=...)`` or with
``store.put(run)``, and read back with ``store.open_run``, ``store.query``, ``store.history``
and ``increment.RunResult.from_handle``. The two stores are ``ParquetResultsStore`` on a
temporary directory and ``WarehouseResultsStore`` on an in-memory DuckDB or SQLite connection.
Only public entry points are imported: ``increment``, ``increment.artifacts``,
``increment.estimators``, ``increment.evidence``, ``increment.results``, ``increment.store``
and ``increment.workflows``. Inputs are literal or seeded; the only files are in temporary
directories.

``run`` stamps the wall clock and the installed version into every cell and into the run, so
the fields that follow them (``captured_at``, ``committed_at``, ``manifest_hash``) are recorded
only for a run rebuilt at a fixed instant with :func:`pinned`, through the public dataclasses.
The recorder drops every key named ``run_id``, so a run's identifier is recorded as ``id`` and
a refusal's as ``names_run``. Rows that a store returns in directory or listing order are
keyed by run, never by position.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import copy
import json
import math
import pickle
import re
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import ibis
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from increment import (
    AdjustmentSet,
    AnalysisPlan,
    Encouragement,
    ExclusionRestriction,
    Experiment,
    ExperimentMetric,
    InferenceSpec,
    Method,
    MetricSpec,
    Observational,
    Randomized,
    RunResult,
    UptakeSpec,
    View,
    from_definitions,
    from_frame,
    from_moments,
    from_switchback_frame,
    from_unit_day_artifact,
    run,
)
from increment.artifacts import (
    WarehouseArtifactStore,
    artifact_context,
    publish_unit_day_artifact,
)
from increment.estimators import (
    IndependentBernoulliOrder,
    Normal,
    ProspectiveAssumptionProvenance,
    SwitchbackAssignment,
    SwitchbackWindow,
    UnitCycleVarianceEnvelope,
)
from increment.evidence import BreakoutIdentity
from increment.results import AnalysisEnvelope
from increment.store import (
    DecisionLog,
    HistorySelector,
    ParquetResultsStore,
    ResultsStore,
    Run,
    RunHandle,
    WarehouseResultsStore,
)
from increment.workflows import export_moments, metrics

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, _register = registry()

# Fields of a saved cell that hold a sentence when their value has a space, and a label
# otherwise (``reason`` is ``zero_variance`` or a sentence). Wording is free to change.
_WORDED_KEYS = frozenset({"reason", "state_reason", "qualification", "display"})


def unworded(value: Any) -> Any:
    """A normalised result with each sentence under a worded key recorded as present."""
    if isinstance(value, dict):
        return {
            key: "<prose present>"
            if key in _WORDED_KEYS and isinstance(item, str) and " " in item
            else unworded(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [unworded(item) for item in value]
    return value


def call(call_id: str, about: str) -> Callable[[Callable[[], Any]], Callable[[], Any]]:
    """Register a call whose result is recorded without the wording of saved cells."""

    def register(function: Callable[[], Any]) -> Callable[[], Any]:
        return _register(call_id, about)(lambda: unworded(norm(function())))

    return register


MANIFEST_KEY = b"increment.run_manifest.v2"
METADATA_KEY = b"increment.readout_metadata"
CLOCK = datetime(2025, 1, 1, tzinfo=UTC)


# --------------------------------------------------------------------------------------
# Inputs: literal per-unit rows and the experiments bound over them.
# --------------------------------------------------------------------------------------


def noise(*key: int) -> float:
    """A fixed pseudo-random value in [0, 1) from integer keys; no global state."""
    state = 1469598103934665603
    for part in key:
        state = ((state ^ (part + 0x9E3779B9)) * 1099511628211) % (1 << 64)
        state ^= state >> 29
    return (state % 100003) / 100003


def unit_rows(
    n: int = 24,
    *,
    salt: int = 0,
    shift: float = 2.0,
    arms: tuple[str, ...] = ("control", "treatment"),
) -> list[dict[str, Any]]:
    """One row per unit, arms in rotation; arm ``k`` is shifted by ``k * shift``."""
    rows = []
    for index in range(n):
        position = index % len(arms)
        level = 10.0 + 4.0 * noise(index, salt)
        rows.append(
            {
                "unit": f"u{index:03d}",
                "arm": arms[position],
                "value": round(level + shift * position, 3),
                "guard": round(100.0 + 5.0 * noise(index, salt, 1), 3),
                "converted": int(noise(index, salt, 2) < 0.35 + 0.2 * position),
                "spend": round(2.0 + 6.0 * noise(index, salt, 3) + position, 3),
                "visits": 1 + int(4 * noise(index, salt, 4)),
                "before": round(level + noise(index, salt, 5), 3),
                "country": ("US", "GB")[(index // len(arms)) % 2],
                "enrolled": index,
            }
        )
    return rows


def duckdb() -> Any:
    """An in-memory DuckDB on one thread, so that sums add in one order."""
    return ibis.duckdb.connect(threads=1)


def frame(rows: Sequence[Mapping[str, Any]], library: str = "pandas") -> Any:
    """The rows as a dataframe of one of the accepted libraries."""
    if library == "pandas":
        return pd.DataFrame(list(rows))
    if library == "polars":
        return pl.DataFrame(list(rows))
    return pa.Table.from_pylist(list(rows))


VALUE = MetricSpec(name="value", preferred_direction="increase")
GUARD = MetricSpec(name="guard", preferred_direction="decrease")
CONVERTED = MetricSpec(name="converted", type="conversion")
PER_VISIT = MetricSpec(name="per_visit", type="ratio", numerator="spend", denominator="visits")
MEDIAN = MetricSpec(name="median", type="quantile", value_column="value", quantile=0.5)
ADJUSTED = MetricSpec(
    name="adjusted", value_column="value", decision_method=Method.cuped(covariates="before")
)
SHRUNK = MetricSpec(name="shrunk", value_column="value", prior=Normal(mu=0.0, sigma=0.1))
GUARDED = AnalysisPlan(
    primary="value", guardrails=[ExperimentMetric(metric="guard", margin_abs=5.0)]
)
INDEPENDENT = Randomized(
    control_group="control",
    allocation={"control": 0.5, "treatment": 0.5},
    allocation_scheme="independent",
)


def bind(
    rows: Sequence[Mapping[str, Any]] | None = None,
    *,
    specs: Sequence[MetricSpec] = (VALUE,),
    library: str = "pandas",
    **options: Any,
) -> tuple[Any, Any]:
    """A summary-shaped experiment over ``rows``; its plan names the first metric as primary."""
    binding: dict[str, Any] = {
        "shape": "summary",
        "unit": "unit",
        "group": "arm",
        "metrics": list(specs),
        "plan": AnalysisPlan(primary=specs[0].name),
        **options,
    }
    if "design" not in binding:
        binding.setdefault("control", "control")
    return from_frame(frame(unit_rows() if rows is None else rows, library), **binding)


def guarded(rows: Sequence[Mapping[str, Any]] | None = None, **options: Any) -> tuple[Any, Any]:
    """A primary and a guardrail: the two-cell experiment most calls save."""
    return bind(rows, specs=(VALUE, GUARD), plan=GUARDED, **options)


def panel(rows: Sequence[Mapping[str, Any]] | None = None, **options: Any) -> tuple[Any, Any]:
    """The rows as a two-day panel in which every unit is exposed on the first day."""
    days = [
        {**row, "day": date(2025, 1, 1 + (index // 2) % 2), "exposed": date(2025, 1, 1)}
        for index, row in enumerate(unit_rows(40) if rows is None else rows)
    ]
    return bind(days, shape="panel", date="day", exposure_date="exposed", **options)


# --------------------------------------------------------------------------------------
# A run at a fixed instant, and what is recorded of a run, a table and a store's contents.
# --------------------------------------------------------------------------------------


def pinned(saved: Run, *, run_id: str | None = None, second: int = 1, **changes: Any) -> Run:
    """The run as captured at a fixed instant by a fixed package version, committed later.

    ``second`` is the commit time in seconds after the capture; later commits are newer runs.
    """
    name = saved.run_id if run_id is None else run_id
    cells = tuple(
        replace(
            cell,
            provenance=replace(
                cell.provenance, run_id=name, created_at=CLOCK, package_version="pinned"
            ),
        )
        for cell in saved.cells
    )
    return replace(
        saved,
        run_id=name,
        cells=cells,
        captured_at=CLOCK,
        committed_at=CLOCK + timedelta(seconds=second),
        **changes,
    )


_RUNS: dict[str, Run] = {}


def a_run(*, run_id: str = "run-1", second: int = 1, pair: bool = True, **data: Any) -> Run:
    """A pinned run of the guarded (or the single-metric) experiment over ``unit_rows(**data)``.

    A run is immutable, so each distinct request is computed once per process.
    """
    key = repr((run_id, second, pair, sorted(data.items(), key=lambda item: item[0])))
    if key not in _RUNS:
        options = {
            name: data.pop(name)
            for name in ("experiment_id", "plan", "specs", "design")
            if name in data
        }
        experiment, reader = (guarded if pair and "specs" not in options else bind)(
            unit_rows(**data), **options
        )
        with reader:
            _RUNS[key] = pinned(run(experiment, reader, run_id=run_id).run, second=second)
    return _RUNS[key]


def refusal(error: BaseException) -> dict[str, Any]:
    """A raised error as recorded, keeping the run it names (the recorder drops ``run_id``)."""
    out = raised(error)
    context = getattr(error, "context", None)
    if isinstance(context, Mapping) and "run_id" in context:
        out["names_run"] = context["run_id"]
    return {"$raised": out}


def tried(thunk: Callable[[], Any]) -> Any:
    """``attempt`` that also keeps the run a refusal names."""
    try:
        return norm(thunk())
    except Exception as error:
        return refusal(error)


def header(saved: Run, *, clock: bool = False, plan: bool = False, named: bool = True) -> dict:
    """A run's identity. ``clock`` adds what follows the capture instant; ``plan`` the bound plan."""
    binding = saved.decision_plan
    out: dict[str, Any] = {
        "id": saved.run_id if named else bool(re.fullmatch(r"run-[0-9a-f]{32}", saved.run_id)),
        "experiment_id": saved.experiment_id,
        "analysis_spec_hash": saved.analysis_spec_hash,
        "execution_identity_hash": saved.execution_identity_hash,
        "registration_hash": saved.registration_hash,
        "manifest_version": saved.manifest_version,
        "scope_analysis_hashes": list(saved.scope_analysis_hashes),
        "cell_scope_hashes": [list(item) for item in saved.cell_scope_hashes],
        "expected_roster": [identity.hash() for identity in saved.expected_roster],
        "cells": [cell.identity.hash() for cell in saved.cells],
        "decision_plan": None
        if binding is None
        else {"version": binding.version, "registration_hash": binding.registration_hash},
        "decision_plan_unavailable_reason": saved.decision_plan_unavailable_reason,
        "empty_selection_reason": saved.empty_selection_reason,
        "source_content_digest": saved.source_content_digest,
        "source_content_digest_unavailable_reason": saved.source_content_digest_unavailable_reason,
        "artifact_manifest_sha256": saved.artifact_manifest_sha256,
        "artifact_relation_digests": [list(item) for item in saved.artifact_relation_digests],
    }
    if plan and binding is not None:
        out["decision_plan"]["payload"] = binding.to_payload()
    if clock:
        out["captured_at"] = saved.captured_at
        out["committed_at"] = saved.committed_at
        out["manifest_hash"] = attempt(lambda: saved.manifest_hash)
    return out


def table(rows: pa.Table) -> dict[str, Any]:
    """An Arrow table as returned: its columns and types, its schema metadata and its rows.

    A capture's ``snapshot_id`` in the readout metadata is a random identifier drawn at each
    run, so it is recorded as present or absent.
    """
    metadata: dict[str, Any] = {}
    for key, value in (rows.schema.metadata or {}).items():
        metadata[key.decode()] = value.decode()
        if key == METADATA_KEY:
            readout = json.loads(value)
            for capture in readout.get("captures") or ():
                if "snapshot_id" in capture:
                    capture["snapshot_id"] = capture["snapshot_id"] is not None
            metadata[key.decode()] = {"$json": norm(readout)}
    return {
        "schema": [[field.name, str(field.type)] for field in rows.schema],
        "metadata": metadata,
        "rows": rows,
    }


def cells(envelope: AnalysisEnvelope, rows: pa.Table) -> list[dict[str, Any]]:
    """Each saved cell by its coordinates, with the numbers its table row carries."""
    out = []
    for cell, row in zip(envelope.cells, rows.to_pylist(), strict=True):
        key = cell.identity.key
        out.append(
            {
                "cell": cell.identity.hash(),
                "view": None if cell.identity.scope is None else cell.identity.scope.view,
                "kind": key.kind,
                "metric": key.metric,
                "method": key.method,
                "role": key.method_role,
                "group": key.group_id,
                "pair": [key.control_group, key.treatment_group],
                "segment": key.dimension_value,
                "ds": key.ds,
                "row_kind": row["row_kind"],
                "schema_version": row["schema_version"],
                "states": {name: status.state for name, (status, _) in cell.components.items()},
                **{
                    name: row[name]
                    for name in ("point", "lower", "upper", "alpha", "se", "df", "reason_code")
                },
            }
        )
    return out


def manifest_of(metadata: Mapping[bytes, bytes] | None, *, clock: bool) -> Any:
    """The manifest a saved record carries; without ``clock``, less what follows the instant."""
    encoded = (metadata or {}).get(MANIFEST_KEY)
    if encoded is None:
        return None
    manifest = json.loads(encoded)
    if not clock:
        for name in ("captured_at", "committed_at", "manifest_hash"):
            manifest.pop(name, None)
    return manifest


def on_disk(directory: Path, *, full: bool = False, clock: bool = False, named: bool = True) -> Any:
    """What a Parquet store's directory holds, by file name."""
    out = []
    for path in sorted(directory.iterdir(), key=lambda item: item.name):
        entry: dict[str, Any] = {"name": path.name if named else path.suffix}
        if full and path.suffix == ".parquet":
            schema = pq.read_schema(path)
            entry["columns"] = schema.names
            entry["metadata_keys"] = sorted(key.decode() for key in schema.metadata or {})
            entry["manifest"] = manifest_of(schema.metadata, clock=clock)
            entry["rows"] = pq.read_metadata(path).num_rows
        out.append(entry)
    return out


def in_warehouse(
    con: Any, schema: str | None, *, full: bool = False, clock: bool = False, named: bool = True
) -> Any:
    """What a warehouse store's schema holds, by table name."""
    location = tuple(schema.split(".")) if schema and "." in schema else schema
    out = []
    for name in sorted(con.list_tables(database=location)):
        entry: dict[str, Any] = {"name": name if named else name[:14]}
        if full:
            stored = con.table(name, database=location).to_pyarrow()
            entry["columns"] = [[field.name, str(field.type)] for field in stored.schema]
            entry["rows"] = stored.num_rows
            payload = pq.read_schema(pa.BufferReader(stored["payload"][0].as_py()))
            entry["payload_columns"] = payload.names
            entry["manifest"] = manifest_of(payload.metadata, clock=clock)
        out.append(entry)
    return out


@contextmanager
def parquet() -> Iterator[tuple[ParquetResultsStore, Callable[..., Any], Path]]:
    """A Parquet store on a temporary directory, with a reader of what the directory holds."""
    with TemporaryDirectory() as path:
        directory = Path(path, "runs")
        yield (
            ParquetResultsStore(directory),
            lambda **options: on_disk(directory, **options),
            directory,
        )


@contextmanager
def warehouse(
    schema: str | None = None, *, backend: str = "duckdb"
) -> Iterator[tuple[WarehouseResultsStore, Callable[..., Any], Any]]:
    """A warehouse store on an in-memory connection, with a reader of what its schema holds."""
    con = duckdb() if backend == "duckdb" else ibis.sqlite.connect()
    try:
        yield (
            WarehouseResultsStore(con, schema=schema),
            lambda **options: in_warehouse(con, schema, **options),
            con,
        )
    finally:
        con.disconnect()


STORES: dict[str, Callable[[], Any]] = {"parquet": parquet, "warehouse": warehouse}


def selector(cell: Any, **changes: Any) -> HistorySelector:
    """The selector that names one saved cell's history coordinates."""
    identity = cell.identity
    return HistorySelector(
        **{
            "metric_hash": identity.metric_hash,
            "estimator_id": identity.estimator_id,
            "method_config_hash": identity.method_config_hash,
            "method_instance_id": identity.method_instance_id,
            "scope_hash": identity.scope.hash(),
            **changes,
        }
    )


def by_run(history: pa.Table, *, full: bool = False) -> dict[str, Any]:
    """History rows keyed by run: a store returns them in directory or listing order."""
    out = {}
    for row in history.to_pylist():
        entry = {name: value for name, value in row.items() if name not in ("run_id", "cell")}
        if full:
            entry["cell"] = row["cell"]
        assert row["run_id"] not in out
        out[row["run_id"]] = entry
    return out


def history_of(store: Any, experiment_id: str, cell: Any, **changes: Any) -> Any:
    return tried(lambda: by_run(store.history(experiment_id, selector(cell, **changes))))


def read_back(
    store: Any,
    result: RunResult,
    experiment: Any,
    *,
    full: bool = False,
    named: bool = True,
) -> dict[str, Any]:
    """What a caller reads after saving ``result``: the run, its cells and how they reopen."""
    saved = result.run
    key = (saved.experiment_id, saved.analysis_spec_hash)
    out: dict[str, Any] = {"run": header(saved, plan=full, named=named)}
    handle = store.open_run(*key, saved.run_id)
    queried = store.query(*key, saved.run_id)
    envelope = handle.envelope()
    out["cells"] = cells(envelope, queried)
    if full:
        out["query"] = table(queried)
    latest = store.open_run(*key)
    out["reopened"] = {
        "run_equal": handle.run == saved,
        "manifest_equal": handle.run.manifest_hash == saved.manifest_hash,
        "latest_is_this_run": latest.run.run_id == saved.run_id,
        "cells_equal": envelope.cells == result.cells,
        "metadata_equal": envelope.metadata == result.metadata,
        "get_returns_each_cell": all(handle.get(cell.identity) == cell for cell in result.cells),
        "query_equals_result_envelope": queried.equals(result.envelope.to_arrow()),
        "query_without_run_id_equal": store.query(*key).equals(queried),
    }

    def reopen() -> dict[str, Any]:
        restored = RunResult.from_handle(handle, registration=experiment.registration)
        return {
            "cells_equal": restored.cells == result.cells,
            "decisions_equal": restored.decisions == result.decisions,
            "effects_equal_summaries": restored.effects
            == tuple(cell.summary for cell in result.cells),
            "run_equal": restored.run == saved,
            "live_rows_all_none": all(row is None for row in restored.live_rows),
            "live_rows": len(restored.live_rows),
        }

    out["from_handle"] = tried(reopen)
    program = result.decisions.program
    out["program"] = {"status": program.status, "reason_codes": list(program.reason_codes)}
    return out


def save_and_read(
    experiment: Any,
    reader: Any,
    *,
    where: str = "parquet",
    run_id: str | None = "run-1",
    full: bool = False,
    then: Callable[[Any, RunResult], Any] | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Run the experiment into a fresh store and record what was saved and what reopens.

    ``then(store, result)`` adds whatever else the call reads while the store is open.
    """
    named = run_id is not None
    out: dict[str, Any] = {}
    with reader, STORES[where]() as (store, stored, _):
        try:
            result = run(experiment, reader, results_store=store, run_id=run_id, **options)
        except Exception as error:
            out["run"] = refusal(error)
        else:
            out.update(read_back(store, result, experiment, full=full, named=named))
            if then is not None:
                out["then"] = tried(lambda: then(store, result))
        out["stored"] = tried(lambda: stored(full=full, named=named))
    return out


def both_stores(build: Callable[[], tuple[Any, Any]], **options: Any) -> dict[str, Any]:
    """The same experiment saved in each store, and whether the two saved the same thing."""
    out = {}
    for where in STORES:
        experiment, reader = build()
        out[where] = save_and_read(experiment, reader, where=where, **options)
    out["stores_agree"] = {
        name: out["parquet"].get(name) == out["warehouse"].get(name)
        for name in ("run", "cells", "reopened", "from_handle", "program")
    }
    return out


# --------------------------------------------------------------------------------------
# Documented examples (docs/guides/experiment-specifications.md, docs/reference/result-fields.md)
# --------------------------------------------------------------------------------------


def guide_experiment() -> tuple[Any, Any]:
    units = pd.DataFrame(
        {
            "user_id": range(40),
            "variant": ["control"] * 20 + ["treatment"] * 20,
            "revenue": [float(1 + index % 7) for index in range(40)],
        }
    )
    return from_frame(
        units,
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics={"revenue": "mean"},
    )


@call("guide.save_and_reopen", "the guide's save-and-reopen example, with a generated run ID")
def _() -> Any:
    experiment, reader = guide_experiment()
    out: dict[str, Any] = {}
    with TemporaryDirectory() as directory:
        store = ParquetResultsStore(directory)
        saved = run(experiment, reader, results_store=store)
        handle = store.open_run(
            saved.run.experiment_id, saved.run.analysis_spec_hash, saved.run.run_id
        )
        reopened = RunResult.from_handle(handle, registration=experiment.registration)
        out["cells_equal"] = reopened.cells == saved.cells
        out["decisions_equal"] = reopened.decisions == saved.decisions
        out["live_rows"] = list(reopened.live_rows)
        out["saved"] = read_back(store, saved, experiment, full=True, named=False)
        out["stored"] = on_disk(Path(directory), full=True, named=False)
        out["decisions"] = attempt(lambda: reopened.decisions)
    return out


@call("guide.save_restored_declaration", "the guide's JSON-restored experiment saved under a name")
def _() -> Any:
    experiment, reader = guide_experiment()
    restored = Experiment.from_json(experiment.to_json())
    out = save_and_read(restored, reader, run_id="guide-run", full=True)
    experiment, reader = guide_experiment()
    direct = save_and_read(experiment, reader, run_id="guide-run", full=True)
    out["equals_run_of_original_declaration"] = norm(out) == norm(direct)
    return out


def segments_experiment() -> tuple[Any, Any, Any]:
    units = pd.DataFrame(
        {
            "unit": range(80),
            "arm": ["control"] * 40 + ["treatment"] * 40,
            "country": ["US", "GB"] * 40,
            "revenue": [10.0 + index % 7 for index in range(80)],
            "latency": [100.0 + index % 5 for index in range(80)],
        }
    )
    experiment, reader = from_frame(
        units,
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics=[
            MetricSpec(name="revenue", type="mean", preferred_direction="increase"),
            MetricSpec(name="latency", type="mean", preferred_direction="decrease"),
        ],
        plan=AnalysisPlan(
            primary="revenue",
            guardrails=[ExperimentMetric(metric="latency", margin_abs=5.0)],
        ),
        breakouts=["country"],
    )
    revenue = next(metric for metric in metrics(experiment, reader) if metric.name == "revenue")
    segments = View.breakout((BreakoutIdentity("country", source=None),), metrics=(revenue,))
    return experiment.with_views(segments), reader, segments


@call("guide.selected_segments", "the guide's selected-segment breakout saved with the decision")
def _() -> Any:
    experiment, reader, _ = segments_experiment()
    out: dict[str, Any] = {}
    with reader, TemporaryDirectory() as directory:
        store = ParquetResultsStore(directory)
        result = run(experiment, reader, results_store=store)
        handle = store.open_run(
            result.run.experiment_id, result.run.analysis_spec_hash, result.run.run_id
        )
        restored = RunResult.from_handle(handle, registration=experiment.registration)
        out["decisions_equal"] = restored.decisions == result.decisions
        out["saved"] = read_back(store, result, experiment, full=True, named=False)
        out["decisions"] = attempt(lambda: restored.decisions)
    return out


@call(
    "guide.selected_segments_refusals",
    "a selective breakout or metric selection without the decision",
)
def _() -> Any:
    out = {}
    experiment, reader, segments = segments_experiment()
    out["breakout_alone"] = save_and_read(experiment, reader, views=(segments,))
    experiment, reader, _ = segments_experiment()
    out["incomplete_metrics"] = save_and_read(experiment, reader, metrics=["revenue"])
    experiment, reader, _ = segments_experiment()
    out["exploratory_metrics"] = save_and_read(experiment, reader, exploratory_metrics=["latency"])
    return out


@call("guide.reopened_reads", "what a reopened result still reads: frames per library, no readout")
def _() -> Any:
    experiment, reader = guarded()
    out: dict[str, Any] = {}
    with reader, parquet() as (store, _, _):
        saved = run(experiment, reader, results_store=store, run_id="run-1")
        handle = store.open_run(saved.run.experiment_id, saved.run.analysis_spec_hash, "run-1")
        reopened = RunResult.from_handle(handle, registration=experiment.registration)
        out["readout"] = tried(lambda: reopened.readout())
        out["readout_of_saved"] = tried(lambda: type(saved.readout()).__name__)
        out["metadata_equal"] = reopened.metadata == saved.metadata
        out["envelope_equal"] = reopened.envelope == saved.envelope
        for library in ("polars", "pandas", "pyarrow"):
            restored_frame = reopened.to_frame(backend=library)
            out[f"frame:{library}"] = {
                "type": f"{type(restored_frame).__module__}.{type(restored_frame).__name__}",
                "equals_saved_result_frame": norm(restored_frame)
                == norm(saved.to_frame(backend=library)),
            }
        out["frame"] = attempt(lambda: reopened.to_frame(backend="polars"))
        out["default_frame_type"] = type(reopened.to_frame()).__name__
        out["summary_columns"] = attempt(
            lambda: list(reopened.to_frame(backend="polars", columns="summary").columns)
        )
        out["pickle_round_trip_equal"] = tried(
            lambda: pickle.loads(pickle.dumps(reopened)) == reopened
        )
        out["deepcopy_equal"] = tried(lambda: copy.deepcopy(reopened) == reopened)
        out["handle_run_pickles_equal"] = tried(
            lambda: pickle.loads(pickle.dumps(handle.run)) == handle.run
        )
    return out


# --------------------------------------------------------------------------------------
# The Parquet store: one file per run in a directory
# --------------------------------------------------------------------------------------


def fixed_clock(where: str) -> dict[str, Any]:
    saved = a_run()
    out: dict[str, Any] = {"run": header(saved, clock=True, plan=True)}
    with STORES[where]() as (store, stored, _):
        out["put"] = tried(lambda: store.put(saved))
        out["stored"] = stored(full=True, clock=True)
        key = (saved.experiment_id, saved.analysis_spec_hash)
        handle = store.open_run(*key, "run-1")
        out["reopened"] = {
            "run": header(handle.run, clock=True),
            "run_equal": handle.run == saved,
            "cells_equal": handle.envelope().cells == saved.cells,
            "metadata_equal": handle.envelope().metadata == saved.metadata,
            "latest_equal": store.open_run(*key).run == saved,
        }
        out["query"] = table(store.query(*key, "run-1"))
        out["cells"] = cells(handle.envelope(), store.query(*key))
        out["history"] = {
            cell.identity.key.metric: tried(
                lambda cell=cell: by_run(store.history(key[0], selector(cell)), full=True)
            )
            for cell in saved.cells
        }
    return out


@call("parquet.fixed_clock", "a run pinned to a fixed instant: file name, manifest, columns, hash")
def _() -> Any:
    return fixed_clock("parquet")


def sequence(where: str) -> dict[str, Any]:
    """Three runs put out of commit order, a duplicate, and one more put after the refusal."""
    first = a_run(run_id="run-1", second=1, shift=0.0)
    second = a_run(run_id="run-2", second=3, shift=2.0)
    third = a_run(run_id="run-3", second=2, shift=4.0)
    fourth = a_run(run_id="run-4", second=4, shift=6.0)
    key = (first.experiment_id, first.analysis_spec_hash)
    probe = first.cells[0]
    out: dict[str, Any] = {
        "same_analysis": len({item.analysis_spec_hash for item in (first, second, third)}) == 1,
        "same_execution": len({item.execution_identity_hash for item in (first, second)}) == 1,
    }

    def state(store: Any, stored: Callable[..., Any]) -> dict[str, Any]:
        return {
            "latest": tried(lambda: header(store.open_run(*key).run, clock=True)["id"]),
            "latest_committed_at": tried(lambda: store.open_run(*key).run.committed_at),
            "history": history_of(store, key[0], probe),
            "stored": [entry["name"] for entry in stored()],
        }

    with STORES[where]() as (store, stored, _):
        out["0:empty"] = state(store, stored)
        for step, (name, saved) in enumerate(
            (("put_run_1", first), ("put_run_2", second), ("put_run_3_committed_earlier", third)),
            start=1,
        ):
            out[f"{step}:{name}"] = {
                "put": tried(lambda s=saved: store.put(s)),
                **state(store, stored),
            }
        out["4:put_run_2_again"] = {"put": tried(lambda: store.put(second)), **state(store, stored)}
        changed = pinned(third, run_id="run-2", second=9)
        out["5:put_other_cells_as_run_2"] = {
            "put": tried(lambda: store.put(changed)),
            **state(store, stored),
        }
        out["6:put_run_4_after_refusals"] = {
            "put": tried(lambda: store.put(fourth)),
            **state(store, stored),
        }
        out["by_id"] = {
            name: tried(lambda name=name: header(store.open_run(*key, name).run, clock=True))
            for name in ("run-1", "run-2", "run-3", "run-4", "run-5")
        }
        out["not_found"] = {
            "unknown_experiment": tried(lambda: store.open_run("other", key[1])),
            "unknown_experiment_by_id": tried(lambda: store.open_run("other", key[1], "run-1")),
            "unknown_analysis": tried(lambda: store.open_run(key[0], "0" * 64)),
            "unknown_analysis_by_id": tried(lambda: store.open_run(key[0], "0" * 64, "run-1")),
            "query_unknown_run": tried(lambda: store.query(*key, "run-5")),
            "history_unknown_experiment": history_of(store, "other", probe),
        }
    return out


@call("parquet.sequence", "runs put out of commit order, a duplicate refused, then one more put")
def _() -> Any:
    return sequence("parquet")


def run_sequence(where: str) -> dict[str, Any]:
    """Three saved ``run`` calls on changing data, a reused run ID, and a run after the refusal."""
    out: dict[str, Any] = {}
    with STORES[where]() as (store, stored, _):
        for step, (name, shift) in enumerate(
            (("run-1", 0.0), ("run-2", 2.0), ("run-3", 4.0), ("run-2", 6.0), ("run-4", 8.0)),
            start=1,
        ):
            experiment, reader = guarded(unit_rows(shift=shift))
            entry: dict[str, Any] = {}
            with reader:
                try:
                    result = run(experiment, reader, results_store=store, run_id=name)
                except Exception as error:
                    entry["run"] = refusal(error)
                else:
                    entry.update(read_back(store, result, experiment))
                    entry["history"] = history_of(store, result.run.experiment_id, result.cells[0])
                    entry["history_of_guardrail"] = history_of(
                        store, result.run.experiment_id, result.cells[1]
                    )
            entry["stored"] = [item["name"] for item in stored()]
            out[f"{step}:{name}"] = entry
    return out


@call("parquet.run_sequence", "three saved runs, a reused run ID refused, then one more run")
def _() -> Any:
    return run_sequence("parquet")


def looks(where: str) -> dict[str, Any]:
    """A sequential plan saved look by look: no decision, a decision, and one look past it."""
    plan = AnalysisPlan(
        primary="converted", inference=InferenceSpec(kind="always_valid", baseline_rate=0.35)
    )
    rows = unit_rows(400, shift=1.5)
    out: dict[str, Any] = {}
    with STORES[where]() as (store, _, _):
        for step, units in enumerate((60, 200, 320, 400), start=1):
            experiment, reader = bind(
                rows[:units],
                specs=(CONVERTED,),
                plan=plan,
                design=INDEPENDENT,
                exposure_date="enrolled",
                experiment_id="looks",
            )
            with reader:
                result = run(experiment, reader, results_store=store, run_id=f"look-{step}")
            entry = read_back(store, result, experiment)
            entry["decision"] = [
                {"status": verdict.status, "reason_codes": list(verdict.reason_codes)}
                for verdict in result.decisions.cells
            ]
            entry["history"] = history_of(store, "looks", result.cells[0])
            out[f"{step}:{units}_units"] = entry
    return out


@call("parquet.looks", "a sequential plan saved at four looks, the last after its decision")
def _() -> Any:
    return looks("parquet")


@call(
    "parquet.generated_run_ids",
    "two saved runs without run_id: generated IDs, latest is the second",
)
def _() -> Any:
    out: dict[str, Any] = {}
    with parquet() as (store, stored, _):
        ids = []
        for step in (1, 2):
            experiment, reader = guarded()
            with reader:
                result = run(experiment, reader, results_store=store)
            ids.append(result.run.run_id)
            out[f"{step}"] = read_back(store, result, experiment, named=False)
        out["ids_differ"] = ids[0] != ids[1]
        out["files"] = len(stored())
        latest = store.open_run(result.run.experiment_id, result.run.analysis_spec_hash)
        out["latest_is_second"] = latest.run.run_id == ids[1]
    return out


@call("parquet.directory", "a text or nested path, a second store on the directory, stray files")
def _() -> Any:
    saved = a_run()
    other = a_run(run_id="other-1", experiment_id="other", second=5)
    key = (saved.experiment_id, saved.analysis_spec_hash)
    out: dict[str, Any] = {}
    with TemporaryDirectory() as root:
        nested = Path(root, "a", "b")
        text = ParquetResultsStore(str(nested))
        out["created_on_construction"] = nested.is_dir()
        out["path_type"] = type(text.path).__name__
        text.put(saved)
        again = ParquetResultsStore(nested)
        out["second_store_reads_it"] = again.open_run(*key).run == saved
        again.put(other)
        out["experiments_apart"] = {
            "latest_frame": again.open_run(*key).run.run_id,
            "latest_other": again.open_run("other", other.analysis_spec_hash).run.run_id,
            "other_under_frame_key": tried(lambda: again.open_run("other", key[1], "run-1")),
            "history_frame": history_of(again, "frame", saved.cells[0]),
            "history_other": history_of(again, "other", other.cells[0]),
        }
        # Files a store does not own: a note, a temporary write, a directory, a short name.
        Path(nested, "notes.txt").write_text("not a run")
        Path(nested, ".run-abandoned").write_bytes(b"partial")
        Path(nested, "report.parquet").write_bytes(b"not parquet")
        Path(nested, ("f" * 63) + ".parquet").write_bytes(b"not parquet")
        Path(nested, "folder.parquet").mkdir()
        out["stray_files_ignored"] = {
            "latest": tried(lambda: again.open_run(*key).run.run_id),
            "by_id": tried(lambda: again.open_run(*key, "run-1").run.run_id),
            "history": history_of(again, "frame", saved.cells[0]),
        }
        out["files"] = [entry["name"] for entry in on_disk(nested)]
    return out


# --------------------------------------------------------------------------------------
# The warehouse store: one table per run in a schema
# --------------------------------------------------------------------------------------


@call("warehouse.fixed_clock", "a pinned run in DuckDB: table name, payload column, manifest, hash")
def _() -> Any:
    out = fixed_clock("warehouse")
    reference = fixed_clock("parquet")
    out["agrees_with_parquet"] = {
        name: out[name] == reference[name]
        for name in ("run", "reopened", "query", "cells", "history")
    }
    out["manifest_equals_parquet"] = (
        out["stored"][0]["manifest"] == reference["stored"][0]["manifest"]
    )
    return out


@call("warehouse.sequence", "the Parquet put sequence against a DuckDB schema")
def _() -> Any:
    out = sequence("warehouse")
    reference = sequence("parquet")
    out["agrees_with_parquet"] = {
        step: {
            name: value == reference[step][name]
            for name, value in entry.items()
            if name != "stored"
        }
        if isinstance(entry, dict)
        else entry == reference[step]
        for step, entry in out.items()
    }
    return out


@call("warehouse.run_sequence", "the saved-run sequence against a DuckDB schema")
def _() -> Any:
    return run_sequence("warehouse")


@call("warehouse.looks", "the sequential looks saved in DuckDB")
def _() -> Any:
    return looks("warehouse")


@call("warehouse.schema", "no schema, a schema created on first save, a schema in another catalog")
def _() -> Any:
    saved = a_run()
    key = (saved.experiment_id, saved.analysis_spec_hash)
    out: dict[str, Any] = {}
    con = duckdb()
    try:
        con.raw_sql("ATTACH ':memory:' AS \"run-archive\"")
        before = set(con.list_databases())
        for name, schema in (
            ("default", None),
            ("named", "results"),
            ("mixed_case", "Results Two"),
            ("other_catalog", "run-archive.result archive"),
        ):
            store = WarehouseResultsStore(con, schema=schema)
            entry: dict[str, Any] = {
                "schema_attribute": store.schema,
                "read_before_save": tried(lambda store=store: store.open_run(*key)),
                "schemas_after_read": sorted(set(con.list_databases()) - before),
                "put": tried(lambda store=store: store.put(saved)),
                "schemas_after_save": sorted(set(con.list_databases()) - before),
                "stored": tried(lambda schema=schema: in_warehouse(con, schema)),
                "put_again": tried(lambda store=store: store.put(saved)),
            }
            later = WarehouseResultsStore(con, schema=schema)
            entry["second_store_reads_it"] = tried(
                lambda later=later: later.open_run(*key).run == saved
            )
            entry["second_store_put"] = tried(
                lambda later=later: later.put(pinned(saved, run_id="run-2", second=2))
            )
            entry["latest"] = tried(lambda later=later: later.open_run(*key).run.run_id)
            out[name] = entry
        out["catalog_schemas"] = sorted(con.list_databases(catalog="run-archive"))
        out["current_catalog_unchanged"] = con.current_catalog == "memory"
        out["schemas_apart"] = {
            "default_tables": len(con.list_tables()),
            "named_tables": len(con.list_tables(database="results")),
        }
    finally:
        con.disconnect()
    return out


def missing_reads(store: Any, key: tuple[str, str], probe: Any) -> dict[str, Any]:
    return {
        "open_latest": tried(lambda: store.open_run(*key)),
        "open_by_id": tried(lambda: store.open_run(*key, "run-1")),
        "query": tried(lambda: store.query(*key)),
        "history": tried(lambda: table(store.history(key[0], selector(probe)))),
    }


@call("warehouse.missing_schema", "reads of a schema that does not exist: not found, never created")
def _() -> Any:
    saved = a_run()
    key = (saved.experiment_id, saved.analysis_spec_hash)
    out: dict[str, Any] = {}
    con = duckdb()
    try:
        for name, schema in (
            ("schema", "typo"),
            ("catalog_and_schema", "nowhere.typo"),
            ("three_parts", "a.b.c"),
        ):
            store = WarehouseResultsStore(con, schema=schema)
            out[name] = missing_reads(store, key, saved.cells[0])
        out["schemas"] = sorted(con.list_databases())
    finally:
        con.disconnect()
    return out


@call("warehouse.schema_unavailable", "saving where the schema can be neither found nor created")
def _() -> Any:
    saved = a_run()
    key = (saved.experiment_id, saved.analysis_spec_hash)
    out: dict[str, Any] = {}
    con = duckdb()
    try:
        for name, schema in (("unknown_catalog", "nowhere.results"), ("three_parts", "a.b.c")):
            store = WarehouseResultsStore(con, schema=schema)
            out[name] = {
                "put": tried(lambda store=store: store.put(saved)),
                "tables": len(con.list_tables()),
            }
        experiment, reader = guarded()
        with reader:
            out["through_run"] = tried(
                lambda: run(
                    experiment,
                    reader,
                    run_id="run-1",
                    results_store=WarehouseResultsStore(con, schema="nowhere.results"),
                )
            )
    finally:
        con.disconnect()
    sqlite = ibis.sqlite.connect()
    try:
        out["sqlite_other_schema"] = tried(
            lambda: WarehouseResultsStore(sqlite, schema="other").put(saved)
        )
        out["sqlite_reads_other_schema"] = tried(
            lambda: WarehouseResultsStore(sqlite, schema="other").open_run(*key)
        )
    finally:
        sqlite.disconnect()
    return out


@call("warehouse.sqlite", "the pinned run in SQLite, with no schema and with its main schema")
def _() -> Any:
    saved = a_run()
    key = (saved.experiment_id, saved.analysis_spec_hash)
    out: dict[str, Any] = {}
    for name, schema in (("default", None), ("main", "main")):
        with warehouse(schema, backend="sqlite") as (store, stored, _):
            out[name] = {
                "put": tried(lambda store=store: store.put(saved)),
                "stored": tried(lambda stored=stored: stored(full=True, clock=True)),
                "run_equal": tried(lambda store=store: store.open_run(*key).run == saved),
                "manifest_hash": tried(lambda store=store: store.open_run(*key).run.manifest_hash),
                "put_again": tried(lambda store=store: store.put(saved)),
                "history": history_of(store, key[0], saved.cells[0]),
            }
    return out


@call("warehouse.schema_name_length", "schema and catalog names at and over each warehouse's limit")
def _() -> Any:
    cases = {
        "postgres:63_bytes": ("postgres", "r" * 63),
        "postgres:64_bytes": ("postgres", "r" * 64),
        "postgres:32_two_byte_characters": ("postgres", "é" * 32),
        "postgres:31_two_byte_characters": ("postgres", "é" * 31),
        "postgres:long_schema_in_catalog": ("postgres", "analytics." + "r" * 64),
        "postgres:long_catalog": ("postgres", "c" * 64 + ".results"),
        "snowflake:255_two_byte_characters": ("snowflake", "é" * 255),
        "snowflake:256_characters": ("snowflake", "r" * 256),
        "snowflake:catalog_and_schema_255_each": ("snowflake", "d" * 255 + "." + "s" * 255),
        "bigquery:1024_bytes": ("bigquery", "r" * 1024),
        "bigquery:1025_bytes": ("bigquery", "r" * 1025),
        "bigquery:513_two_byte_characters": ("bigquery", "é" * 513),
        "duckdb:10000_characters": ("duckdb", "r" * 10_000),
        "sqlite:10000_characters": ("sqlite", "r" * 10_000),
        "unnamed_backend:10000_characters": (None, "r" * 10_000),
        "postgres:no_schema": ("postgres", None),
        "postgres:three_parts_long": ("postgres", "a.b." + "r" * 64),
    }
    out = {}
    for name, (backend, schema) in cases.items():
        connection = SimpleNamespace() if backend is None else SimpleNamespace(name=backend)
        out[name] = tried(
            lambda connection=connection, schema=schema: len(
                WarehouseResultsStore(connection, schema=schema).schema or ""
            )
        )
    return out


def listing_fails(backend: str, message: str, *, schemas: list[str] | None) -> Any:
    """A stand-in connection whose table listing raises ``message``, as a warehouse reports."""

    def list_tables(database: Any = None) -> list[str]:
        raise RuntimeError(message)

    def unavailable(*args: Any, **options: Any) -> Any:
        raise AssertionError("no table operation is expected")

    connection = SimpleNamespace(
        name=backend, list_tables=list_tables, table=unavailable, create_table=unavailable
    )
    if schemas is not None:
        connection.list_databases = lambda catalog=None: schemas
        connection.create_database = lambda *args, **options: None
    return connection


@call(
    "warehouse.listing_errors", "which listing errors read as a missing schema and which propagate"
)
def _() -> Any:
    saved = a_run()
    key = (saved.experiment_id, saved.analysis_spec_hash)
    cases = {
        "snowflake:does_not_exist": (
            "snowflake",
            "absent_schema",
            "Schema ABSENT_SCHEMA does not exist",
        ),
        "snowflake:not_authorized": (
            "snowflake",
            "absent_schema",
            "Schema 'ABSENT_SCHEMA' does not exist or not authorized.",
        ),
        "snowflake:privileges": (
            "snowflake",
            "absent_schema",
            "Insufficient privileges to operate on schema 'ABSENT_SCHEMA'",
        ),
        "snowflake:other_object": (
            "snowflake",
            "absent_schema",
            "Table INFORMATION_SCHEMA.TABLES does not exist",
        ),
        "snowflake:other_schema_named": (
            "snowflake",
            "absent_schema",
            "Schema OTHER does not exist",
        ),
        "postgres:database_not_found": (
            "postgres",
            "absent_schema",
            "database absent_schema not found",
        ),
        "bigquery:dataset_not_found": (
            "bigquery",
            "data-project.default_dataset",
            "404 Not found: Dataset data-project:default_dataset",
        ),
        "bigquery:access_denied": (
            "bigquery",
            "data-project.default_dataset",
            "403 Access Denied: Dataset data-project:default_dataset",
        ),
        "bigquery:table_not_found": (
            "bigquery",
            "data-project.default_dataset",
            "404 Not found: Table data-project:default_dataset.increment_run_0",
        ),
        "no_schema:does_not_exist": ("snowflake", None, "Schema ABSENT_SCHEMA does not exist"),
        "three_parts:does_not_exist": ("snowflake", "a.b.c", "Schema c does not exist"),
    }
    out = {}
    for name, (backend, schema, message) in cases.items():
        entry = {}
        for listing, schemas in (("lists_schemas", ["analytics"]), ("no_schema_listing", None)):
            store = WarehouseResultsStore(
                listing_fails(backend, message, schemas=schemas), schema=schema
            )
            entry[listing] = {
                "open_by_id": tried(lambda store=store: store.open_run(*key, "run-1")),
                "open_latest": tried(lambda store=store: store.open_run(*key)),
                "history_rows": tried(
                    lambda store=store: store.history(key[0], selector(saved.cells[0])).num_rows
                ),
                "put": tried(lambda store=store: store.put(saved)),
            }
        out[name] = entry
    return out


@call("warehouse.stray_tables", "tables a store does not own, beside its runs, are ignored")
def _() -> Any:
    saved = a_run()
    key = (saved.experiment_id, saved.analysis_spec_hash)
    out: dict[str, Any] = {}
    with warehouse("results") as (store, stored, con):
        store.put(saved)
        payload = pa.table({"payload": pa.array([b"not a run"], type=pa.binary())})
        for name in (
            "notes",
            "increment_run_short",
            "increment_run_" + "g" * 49,
            "increment_run_" + "f" * 50,
        ):
            con.create_table(name, obj=payload, database="results")
        out["latest"] = tried(lambda: store.open_run(*key).run.run_id)
        out["history"] = history_of(store, key[0], saved.cells[0])
        out["tables"] = [entry["name"] for entry in stored()]
    return out


DEFINITIONS = """\
dialect: duckdb
fact_sources:
  - name: demo_events
    sql: SELECT * FROM demo_events
    timestamp_column: ts
    entities: [unit]
    facts:
      - {name: page_view, column: null}
      - {name: purchase, column: value}
exposures:
  - {name: enrolled, fact: page_view}
metrics:
  - {name: value, type: mean, entity: unit, fact: purchase, aggregation: sum, window_days: 1}
experiments:
  - name: demo
    exposure: enrolled
    unit: unit
    start: 2025-01-01
    end: 2025-01-01
    observation_end: 2025-01-02
    control_group: control
    plan: {primary: value}
"""


@contextmanager
def definitions(rows: Sequence[Mapping[str, Any]]) -> Iterator[tuple[Any, Any, Any]]:
    """The rows as warehouse events in an in-memory DuckDB, bound through definitions."""
    events = [
        {
            "unit": row["unit"],
            "group_id": row["arm"],
            "experiment_id": "demo",
            "ts": datetime(2025, 1, 1, 12, minute),
            "event": kind,
            "value": row["value"] if kind == "purchase" else None,
        }
        for row in rows
        for minute, kind in ((0, "page_view"), (1, "purchase"))
    ]
    con = duckdb()
    try:
        con.create_table("demo_events", pa.Table.from_pylist(events))
        with TemporaryDirectory() as directory:
            Path(directory, "demo.yaml").write_text(DEFINITIONS, encoding="utf-8")
            experiment, reader = from_definitions(
                directory, con, experiment_name="demo", store="always"
            )
            yield experiment, reader, con
    finally:
        con.disconnect()


@call("warehouse.definitions", "a definitions experiment saved into a schema of its own connection")
def _() -> Any:
    out: dict[str, Any] = {}
    with definitions(unit_rows()) as (experiment, reader, con):
        store = WarehouseResultsStore(con, schema="results")
        with reader:
            result = run(experiment, reader, results_store=store, run_id="run-1")
            out.update(read_back(store, result, experiment, full=True))
            again = tried(lambda: run(experiment, reader, results_store=store, run_id="run-1"))
            out["same_run_id_again"] = again if "$raised" in again else "accepted"
            second = run(experiment, reader, results_store=store, run_id="run-2")
            out["second_run"] = read_back(store, second, experiment)
            out["history"] = history_of(store, "demo", result.cells[0])
        out["stored"] = in_warehouse(con, "results", full=True)
        out["source_tables_untouched"] = "demo_events" in con.list_tables()
    return out


# --------------------------------------------------------------------------------------
# The same per-unit data through each way data comes in, saved in each store
# --------------------------------------------------------------------------------------

INGRESS_PLAN = AnalysisPlan(primary="value")
INGRESS_SPEC = MetricSpec(name="value")


def ingress_summary(library: str = "pandas") -> tuple[Any, Any]:
    return bind(
        unit_rows(), specs=(INGRESS_SPEC,), plan=INGRESS_PLAN, library=library, experiment_id="demo"
    )


def ingress_panel() -> tuple[Any, Any]:
    rows = [{**row, "day": date(2025, 1, 1)} for row in unit_rows()]
    return bind(
        rows,
        specs=(INGRESS_SPEC,),
        plan=INGRESS_PLAN,
        shape="panel",
        date="day",
        exposure_date="day",
        experiment_id="demo",
    )


def ingress_moments() -> tuple[Any, Any]:
    experiment, reader = ingress_summary()
    with reader, TemporaryDirectory() as directory:
        path = Path(directory, "moments.parquet")
        export_moments(experiment, reader, path)
        exported = pq.read_table(path).to_pylist()
    return from_moments(
        exported, metrics=[INGRESS_SPEC], control="control", plan=INGRESS_PLAN, experiment_id="demo"
    )


def ingress(name: str, where: str) -> dict[str, Any]:
    """One entry point's run of ``unit_rows()``, saved in one store."""
    if name in ("definitions", "artifact"):
        with definitions(unit_rows()) as (experiment, reader, con):
            if name == "definitions":
                return save_and_read(experiment, reader, where=where)
            with reader:
                artifacts = WarehouseArtifactStore(con, schema_name="artifacts")
                reference = publish_unit_day_artifact(experiment, reader, artifacts)
                context = artifact_context(experiment, reader)
            experiment, reader = from_unit_day_artifact(
                artifacts, reference, expected_context=context
            )
            return without_generation(save_and_read(experiment, reader, where=where))
    build = {"summary": ingress_summary, "panel": ingress_panel, "moments": ingress_moments}[name]
    return save_and_read(*build(), where=where)


def without_generation(entry: dict[str, Any]) -> dict[str, Any]:
    """A saved artifact run less what follows its publication.

    Publishing draws the artifact's generation at random; the manifest digest and every cell
    identity follow it, so they are recorded as present and as consistent with one another.
    """
    saved = entry["run"]
    saved["artifact_manifest_sha256"] = saved["artifact_manifest_sha256"] is not None
    saved["roster_equals_cells"] = saved["expected_roster"] == saved["cells"]
    saved["mapping_covers_cells"] = [item[0] for item in saved["cell_scope_hashes"]] == saved[
        "cells"
    ]
    saved["cell_scope_hashes"] = [item[1] for item in saved["cell_scope_hashes"]]
    saved["cells"] = len(saved["cells"])
    saved["expected_roster"] = len(saved["expected_roster"])
    for cell in entry["cells"]:
        del cell["cell"]
    return entry


INGRESS = ("summary", "panel", "moments", "definitions", "artifact")


def _register_ingress(name: str) -> None:
    @call(f"ingress.{name}", f"the shared units through the {name} entry point, in both stores")
    def _() -> Any:
        out = {where: ingress(name, where) for where in STORES}
        out["stores_agree"] = {
            key: out["parquet"].get(key) == out["warehouse"].get(key)
            for key in ("run", "cells", "reopened", "from_handle", "program")
        }
        return out


for _name in INGRESS:
    _register_ingress(_name)


@call("ingress.agreement", "which saved fields agree across the entry points for the same units")
def _() -> Any:
    saved = {name: ingress(name, "parquet") for name in INGRESS}
    reference = saved["summary"]
    numbers = ("point", "lower", "upper", "alpha", "se", "df", "reason_code", "row_kind")
    out = {}
    for name, entry in saved.items():
        out[name] = {
            "numbers_equal_summary": [
                {key: cell[key] for key in numbers} for cell in entry["cells"]
            ]
            == [{key: cell[key] for key in numbers} for cell in reference["cells"]],
            # A warehouse sums in another order, which can move the last bit.
            "numbers_within_1e-12_of_summary": all(
                math.isclose(cell[key], other[key], rel_tol=1e-12)
                for cell, other in zip(entry["cells"], reference["cells"], strict=True)
                for key in ("point", "lower", "upper", "alpha", "se", "df")
            ),
            "cell_identity_equal_summary": [cell.get("cell") for cell in entry["cells"]]
            == [cell["cell"] for cell in reference["cells"]],
            **{
                f"{key}_equal_summary": entry["run"][key] == reference["run"][key]
                for key in (
                    "analysis_spec_hash",
                    "execution_identity_hash",
                    "registration_hash",
                    "source_content_digest",
                    "manifest_version",
                )
            },
            "stored_name_equal_summary": entry["stored"] == reference["stored"],
        }
    return out


def switchback_frame(*, units: int = 6, cycles: int = 4, shift: float = 2.0) -> pl.DataFrame:
    """Dense unit, cycle, period and step rows; only step 1 of each period is retained."""
    rows = []
    for unit in range(units):
        for cycle in range(cycles):
            flipped = (unit * 5 + cycle * 2 + unit * cycle) % 3 == 0
            order = ("treatment", "control") if flipped else ("control", "treatment")
            for period, arm in enumerate(order):
                for step in range(2):
                    level = 10.0 + unit + 0.5 * cycle + 0.25 * period
                    level += 3.0 * noise(unit, cycle, period, step)
                    rows.append(
                        {
                            "unit": f"u{unit:02d}",
                            "cycle": cycle,
                            "period": period,
                            "step": step,
                            "group": arm,
                            "sales": round(level + (shift if arm == "treatment" else 0.0), 3)
                            if step == 1
                            else 999.0,
                        }
                    )
    return pl.DataFrame(rows)


SWITCHBACK = SwitchbackAssignment(
    sequence=IndependentBernoulliOrder(probability_ct=0.5),
    window=SwitchbackWindow(washout_steps=1, observation_steps=1),
)


def switchback(reference: Any = None, **data: Any) -> tuple[Any, Any]:
    options: dict[str, Any] = {}
    if reference is not None:
        options["contrast_references"] = {"sales": reference}
    return from_switchback_frame(
        switchback_frame(**data),
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics=[MetricSpec(name="sales")],
        identification=Randomized(
            control_group="control", allocation={"control": 0.5, "treatment": 0.5}
        ),
        assignment=SWITCHBACK,
        plan=AnalysisPlan(primary="sales"),
        **options,
    )


def switchback_then(store: Any, result: RunResult) -> dict[str, Any]:
    cell = result.cells[0]
    experiment_id = result.run.experiment_id
    return {
        "history": history_of(store, experiment_id, cell),
        "history_by_pair": history_of(
            store, experiment_id, cell, contrast=("control", "treatment")
        ),
        "history_reversed_pair": history_of(
            store, experiment_id, cell, contrast=("treatment", "control")
        ),
        "history_full": tried(
            lambda: by_run(store.history(experiment_id, selector(cell)), full=True)
        ),
    }


@call(
    "ingress.switchback", "a switchback contrast run saved in both stores: cells, no decision plan"
)
def _() -> Any:
    out = both_stores(switchback, full=True, then=switchback_then)
    experiment, reader = switchback()
    with reader:
        result = run(experiment, reader, run_id="run-1")
        out["in_memory"] = {
            "decision_plan_unavailable_reason": result.run.decision_plan_unavailable_reason,
            "manifest_version": result.run.manifest_version,
            "manifest_hash": tried(lambda: result.run.manifest_hash),
            "pickle": tried(lambda: len(pickle.dumps(result)) > 0),
            "put_in_memory_run": tried(lambda: _put_in_parquet(result.run)),
        }
        out["decision_log_alone"] = tried(
            lambda: run(experiment, reader, decision_log=DecisionLog())
        )
        with parquet() as (store, stored, _):
            out["decision_log_with_store"] = tried(
                lambda: run(experiment, reader, results_store=store, decision_log=DecisionLog())
            )
            out["decision_log_with_store_files"] = len(stored())
    return out


def _put_in_parquet(saved: Run) -> Any:
    with parquet() as (store, stored, _):
        store.put(saved)
        return [entry["name"] for entry in stored()]


# --------------------------------------------------------------------------------------
# Dataframe libraries in and out
# --------------------------------------------------------------------------------------


def _register_library(library: str) -> None:
    @call(f"frames.{library}", f"a {library} frame in; saved; reopened frames in every library")
    def _() -> Any:
        out: dict[str, Any] = {}
        experiment, reader = bind(unit_rows(), specs=(VALUE, GUARD), plan=GUARDED, library=library)
        with reader, parquet() as (store, stored, _):
            result = run(experiment, reader, results_store=store, run_id="run-1")
            out.update(read_back(store, result, experiment))
            out["stored"] = stored()
            handle = store.open_run(result.run.experiment_id, result.run.analysis_spec_hash)
            reopened = RunResult.from_handle(handle, registration=experiment.registration)
            out["result_frame_type"] = type(result.to_frame()).__module__.split(".")[0]
            out["reopened_frame_type"] = type(reopened.to_frame()).__module__.split(".")[0]
            out["query_type"] = type(
                store.query(result.run.experiment_id, result.run.analysis_spec_hash)
            ).__name__
            out["history_type"] = type(
                store.history(result.run.experiment_id, selector(result.cells[0]))
            ).__name__
            out["reopened_frame"] = attempt(lambda: reopened.to_frame(backend=library))
            for target in ("polars", "pandas", "pyarrow"):
                out[f"reopened_frame_equals_result_frame:{target}"] = tried(
                    lambda target=target: (
                        norm(reopened.to_frame(backend=target))
                        == norm(result.to_frame(backend=target))
                    )
                )
        return out


for _library in ("pandas", "polars", "pyarrow"):
    _register_library(_library)


@call("frames.agreement", "the same rows from each library save the same run and source digest")
def _() -> Any:
    saved = {}
    for library in ("pandas", "polars", "pyarrow"):
        experiment, reader = bind(unit_rows(), specs=(VALUE, GUARD), plan=GUARDED, library=library)
        saved[library] = save_and_read(experiment, reader)
    return {
        library: {name: entry[name] == saved["pandas"][name] for name in entry}
        for library, entry in saved.items()
    }


# --------------------------------------------------------------------------------------
# What a saved cell can hold: metric kinds, methods, inference, views
# --------------------------------------------------------------------------------------

KINDS: dict[str, Callable[[], tuple[Any, Any]]] = {
    "mean": lambda: bind(unit_rows(60)),
    "conversion": lambda: bind(unit_rows(60), specs=(CONVERTED,)),
    "ratio": lambda: bind(unit_rows(60), specs=(PER_VISIT,)),
    "quantile": lambda: bind(unit_rows(60), specs=(MEDIAN,)),
    "cuped": lambda: bind(unit_rows(60), specs=(ADJUSTED,)),
    "prior": lambda: bind(unit_rows(60), specs=(SHRUNK,)),
    "all_kinds": lambda: bind(
        unit_rows(60),
        specs=(VALUE, CONVERTED, PER_VISIT, MEDIAN, ADJUSTED),
        plan=AnalysisPlan(primary=["value", "converted", "per_visit", "median", "adjusted"]),
    ),
    "sensitivity_method": lambda: bind(
        unit_rows(60),
        specs=(
            MetricSpec(
                name="value",
                decision_method=Method.cuped(covariates="before"),
                sensitivity_methods=(Method(name="unadjusted"),),
            ),
        ),
    ),
    "one_sided": lambda: bind(
        unit_rows(60), plan=AnalysisPlan(primary="value", alternative="greater", alpha=0.1)
    ),
    "three_arms": lambda: bind(unit_rows(60, arms=("control", "t1", "t2"))),
    "clustered": lambda: bind(
        [
            {
                **row,
                "cluster": f"c{index // 5:02d}",
                "arm": ("control", "treatment")[(index // 5) % 2],
            }
            for index, row in enumerate(unit_rows(120))
        ],
        cluster="cluster",
    ),
    "sequential_conversion": lambda: bind(
        unit_rows(200),
        specs=(CONVERTED,),
        plan=AnalysisPlan(
            primary="converted", inference=InferenceSpec(kind="always_valid", baseline_rate=0.35)
        ),
        design=INDEPENDENT,
        exposure_date="enrolled",
    ),
    "sequential_mean": lambda: bind(
        unit_rows(200),
        plan=AnalysisPlan(
            primary="value",
            inference=InferenceSpec(kind="asymptotic_mean", expected_decision_sample_size=200),
        ),
        design=INDEPENDENT,
        exposure_date="enrolled",
    ),
    "declared_allocation": lambda: bind(unit_rows(60), design=INDEPENDENT),
    "undeclared_plan": lambda: from_frame(
        frame(unit_rows(60)),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        metrics={"value": "mean"},
    ),
}


def _register_kind(name: str) -> None:
    @call(f"kinds.{name}", f"a {name.replace('_', ' ')} run saved in both stores and reopened")
    def _() -> Any:
        def then(store: Any, result: RunResult) -> Any:
            # Each cell's history, selected by its own control and treatment pair.
            return {
                str(index): history_of(
                    store,
                    result.run.experiment_id,
                    cell,
                    contrast=("control", cell.identity.key.group_id),
                )
                for index, cell in enumerate(result.cells)
            }

        return both_stores(KINDS[name], full=name in ("prior", "sequential_conversion"), then=then)


for _name in KINDS:
    _register_kind(_name)


def daily_views() -> tuple[Any, Any, tuple[Any, ...]]:
    experiment, reader = panel()
    views = (View.daily(), View.daily(values=True))
    return experiment.with_views(*views), reader, views


def breakout_views() -> tuple[Any, Any, Any]:
    experiment, reader = guarded(unit_rows(80), breakouts=["country"])
    view = View.breakout((BreakoutIdentity("country", source=None),))
    return experiment.with_views(view), reader, view


def view_history(store: Any, result: RunResult) -> Any:
    """History of the first cell of each saved view, and of that cell by its own pair."""
    out = {}
    seen = set()
    for cell in result.cells:
        scope = cell.identity.scope
        name = f"{scope.view}:values={scope.values}"
        if name in seen:
            continue
        seen.add(name)
        pair = ("control", cell.identity.key.group_id)
        out[name] = {
            "any_pair": history_of(store, result.run.experiment_id, cell),
            "own_pair": history_of(store, result.run.experiment_id, cell, contrast=pair),
        }
    return out


@call("views.daily_together", "the overall, daily lift and daily value views saved as one run")
def _() -> Any:
    return both_stores(lambda: daily_views()[:2], then=view_history)


@call("views.daily_selected", "each daily view saved alone with run(views=...)")
def _() -> Any:
    out = {}
    for name, index in (("lift", 0), ("values", 1)):
        experiment, reader, views = daily_views()
        out[name] = save_and_read(experiment, reader, views=(views[index],), then=view_history)
    experiment, reader, views = daily_views()
    out["overall"] = save_and_read(experiment, reader, views=(View.overall(),), then=view_history)
    return out


@call(
    "views.breakout_together", "the overall decision and every metric's segments saved as one run"
)
def _() -> Any:
    return both_stores(lambda: breakout_views()[:2], then=view_history)


@call("views.breakout_alone", "an unselective breakout saved without the overall view")
def _() -> Any:
    experiment, reader, view = breakout_views()
    return save_and_read(experiment, reader, views=(view,), then=view_history)


# --------------------------------------------------------------------------------------
# Results with a number missing, and numeric edges, through a save and a reopen
# --------------------------------------------------------------------------------------


def with_values(
    values: Callable[[int, Mapping[str, Any]], Any], n: int = 24
) -> list[dict[str, Any]]:
    return [{**row, "value": values(index, row)} for index, row in enumerate(unit_rows(n))]


MISSING: dict[str, Callable[[], tuple[Any, Any]]] = {
    "no_variance": lambda: bind(with_values(lambda index, row: 1.0)),
    "no_variance_one_arm": lambda: bind(
        with_values(lambda index, row: 1.0 if row["arm"] == "control" else row["value"])
    ),
    "one_unit_per_arm": lambda: bind(unit_rows(2)),
    "three_units": lambda: bind(unit_rows(3)),
    "negative_control_mean": lambda: bind(
        with_values(lambda index, row: -row["value"] if row["arm"] == "control" else row["value"])
    ),
    "zero_control_mean": lambda: bind(
        with_values(
            lambda index, row: (index % 4 - 1.0) if row["arm"] == "control" else row["value"]
        )
    ),
    "conversion_all_zero": lambda: bind(
        [{**row, "converted": 0} for row in unit_rows()], specs=(CONVERTED,)
    ),
    "conversion_control_zero": lambda: bind(
        [
            {**row, "converted": int(row["arm"] == "treatment" and index % 4 == 1)}
            for index, row in enumerate(unit_rows(80))
        ],
        specs=(CONVERTED,),
        design=INDEPENDENT,
    ),
    "ratio_zero_denominator": lambda: bind(
        [{**row, "visits": 0} for row in unit_rows()], specs=(PER_VISIT,)
    ),
    "skipped_missing_values": lambda: bind(
        with_values(lambda index, row: None if index % 5 == 0 else row["value"]),
        specs=(MetricSpec(name="value", missing="skip"),),
    ),
    "one_metric_refused_beside_another": lambda: bind(
        [{**row, "guard": 1.0} for row in unit_rows()], specs=(VALUE, GUARD), plan=GUARDED
    ),
}


def _register_missing(name: str) -> None:
    @call(
        f"missing.{name}", f"{name.replace('_', ' ')}: the unavailable number and its reason, saved"
    )
    def _() -> Any:
        def then(store: Any, result: RunResult) -> Any:
            handle = store.open_run(result.run.experiment_id, result.run.analysis_spec_hash)
            return {
                "history": history_of(store, result.run.experiment_id, result.cells[0]),
                "summaries": [cell.summary for cell in handle.envelope().cells],
                "sampling": [cell.components["sampling"][0] for cell in handle.envelope().cells],
                "metadata_failures": [item.failure for item in handle.envelope().metadata.cells],
            }

        return both_stores(MISSING[name], then=then)


for _name in MISSING:
    _register_missing(_name)


@call("missing.refused_before_saving", "data the analysis refuses: nothing is saved")
def _() -> Any:
    out = {}
    builds = {
        "missing_values": lambda: bind(
            with_values(lambda index, row: None if index % 5 == 0 else row["value"])
        ),
        "values_near_overflow": lambda: bind(
            with_values(lambda index, row: 1e154 * (1 + index % 3))
        ),
        "one_arm_only": lambda: bind([row for row in unit_rows() if row["arm"] == "control"]),
    }
    for name, build in builds.items():

        def attempt_save(build: Callable[[], tuple[Any, Any]] = build) -> Any:
            return save_and_read(*build())

        out[name] = tried(attempt_save)
    return out


EDGES: dict[str, Callable[[], tuple[Any, Any]]] = {
    "integers_above_2_53": lambda: bind(with_values(lambda index, row: 2**53 + index)),
    "floats_above_2_53": lambda: bind(with_values(lambda index, row: float(2**53 + 2 * index))),
    "large_offset": lambda: bind(with_values(lambda index, row: 1e12 + row["value"])),
    "large_values": lambda: bind(with_values(lambda index, row: 1e150 * row["value"])),
    "tiny_values": lambda: bind(with_values(lambda index, row: 1e-150 * row["value"])),
    "subnormal_values": lambda: bind(with_values(lambda index, row: 5e-324 * (1 + index % 7))),
    "negative_zero": lambda: bind(with_values(lambda index, row: -0.0 if index % 2 else 0.0)),
    "decimals": lambda: bind(
        with_values(lambda index, row: Decimal(str(row["value"]))), library="pandas"
    ),
    "decimals_polars": lambda: bind(
        with_values(lambda index, row: Decimal(str(row["value"]))), library="polars"
    ),
    "thirds": lambda: bind(with_values(lambda index, row: (index + 1) / 3.0)),
    "rows_reversed": lambda: bind(list(reversed(unit_rows()))),
    "rows_as_written": lambda: bind(unit_rows()),
}


def _register_edge(name: str) -> None:
    @call(
        f"edges.{name}", f"{name.replace('_', ' ')}: every number survives the save in both stores"
    )
    def _() -> Any:
        def exact(store: Any, result: RunResult) -> Any:
            handle = store.open_run(result.run.experiment_id, result.run.analysis_spec_hash)
            restored = handle.envelope().cells
            return {
                "summaries_identical": [cell.summary for cell in restored]
                == [cell.summary for cell in result.cells],
                "payloads_identical": [cell.to_payload() for cell in restored]
                == [cell.to_payload() for cell in result.cells],
                "summaries": [cell.summary for cell in restored],
                "history": history_of(store, result.run.experiment_id, result.cells[0]),
            }

        return tried(lambda: both_stores(EDGES[name], then=exact))


for _name in EDGES:
    _register_edge(_name)


@call("edges.row_order_agreement", "reversed input rows: which saved fields stay the same")
def _() -> Any:
    written = save_and_read(*EDGES["rows_as_written"]())
    reverse = save_and_read(*EDGES["rows_reversed"]())
    return {
        "cells_equal": written["cells"] == reverse["cells"],
        "numbers_equal": [
            {key: cell[key] for key in ("point", "lower", "upper", "se", "df")}
            for cell in written["cells"]
        ]
        == [
            {key: cell[key] for key in ("point", "lower", "upper", "se", "df")}
            for cell in reverse["cells"]
        ],
        "source_content_digest_equal": written["run"]["source_content_digest"]
        == reverse["run"]["source_content_digest"],
        "analysis_spec_hash_equal": written["run"]["analysis_spec_hash"]
        == reverse["run"]["analysis_spec_hash"],
        "stored_equal": written["stored"] == reverse["stored"],
    }


# --------------------------------------------------------------------------------------
# History across runs: the selector and its contrast
# --------------------------------------------------------------------------------------


def three_arm_run(*, run_id: str, second: int, salt: int = 0, arms: tuple[str, ...]) -> Run:
    experiment, reader = bind(unit_rows(60, arms=arms, salt=salt), control=arms[0])
    with reader:
        return pinned(run(experiment, reader, run_id=run_id).run, second=second)


@call("history.selector", "one cell's history across three runs by pair, joined string and role")
def _() -> Any:
    arms = ("control", "t1", "t2")
    runs = [
        three_arm_run(run_id=f"run-{index}", second=index, salt=index, arms=arms)
        for index in (1, 2, 3)
    ]
    probe = runs[0].cells[0]
    out: dict[str, Any] = {"same_coordinates": len({selector(item.cells[0]) for item in runs}) == 1}
    for where in STORES:
        with STORES[where]() as (store, _, _):
            for saved in runs:
                store.put(saved)
            contrasts: dict[str, Any] = {
                "none": None,
                "pair_t1": ("control", "t1"),
                "pair_t2": ("control", "t2"),
                "pair_reversed": ("t1", "control"),
                "pair_between_treatments": ("t1", "t2"),
                "pair_unknown": ("control", "t9"),
                "string_t1": "control:t1",
                "string_t2": "control:t2",
                "string_unknown": "control:t9",
                "string_without_colon": "t1",
                "string_empty": "",
            }
            entry = {
                name: history_of(store, "frame", probe, contrast=value)
                for name, value in contrasts.items()
            }
            entry["role_decision"] = history_of(
                store, "frame", probe, contrast=("control", "t1"), role="decision"
            )
            entry["role_sensitivity"] = history_of(
                store, "frame", probe, contrast=("control", "t1"), role="sensitivity"
            )
            entry["role_unknown"] = history_of(
                store, "frame", probe, contrast=("control", "t1"), role="zz"
            )
            for field in (
                "metric_hash",
                "estimator_id",
                "method_config_hash",
                "method_instance_id",
                "scope_hash",
            ):
                entry[f"other_{field}"] = history_of(
                    store, "frame", probe, contrast=("control", "t1"), **{field: "other"}
                )
            entry["empty_table"] = tried(
                lambda: table(store.history("frame", selector(probe, contrast=("control", "t9"))))
            )
            entry["full_table_schema"] = tried(
                lambda: table(store.history("frame", selector(probe, contrast=("control", "t1"))))[
                    "schema"
                ]
            )
            out[where] = entry
    out["stores_agree"] = out["parquet"] == out["warehouse"]
    return out


@call("history.selector_values", "which contrast values a selector accepts when it is built")
def _() -> Any:
    values: dict[str, Any] = {
        "none": None,
        "pair": ("control", "treatment"),
        "string": "control:treatment",
        "one_name": ("control",),
        "three_names": ("control", "a", "b"),
        "list_pair": ["control", "treatment"],
        "pair_with_none": ("control", None),
        "pair_with_number": ("control", 1),
        "number": 1,
        "empty_tuple": (),
        "empty_names": ("", ""),
    }
    out = {}
    for name, value in values.items():
        out[name] = tried(
            lambda value=value: HistorySelector(
                metric_hash="m",
                estimator_id="e",
                method_config_hash="c",
                method_instance_id="i",
                scope_hash="s",
                contrast=value,
            )
        )
    out["positional_and_role"] = tried(
        lambda: HistorySelector("m", "e", "c", "i", "s", None, "decision")
    )
    out["missing_coordinates"] = tried(lambda: HistorySelector(metric_hash="m"))  # type: ignore[call-arg]
    out["frozen"] = tried(lambda: setattr(HistorySelector("m", "e", "c", "i", "s"), "role", "x"))
    out["hashable_and_equal"] = (
        HistorySelector("m", "e", "c", "i", "s") == HistorySelector("m", "e", "c", "i", "s")
        and len(
            {HistorySelector("m", "e", "c", "i", "s"), HistorySelector("m", "e", "c", "i", "s")}
        )
        == 1
    )
    return out


@call(
    "history.colon_labels", "arm labels holding colons: pairs select, a joined string is ambiguous"
)
def _() -> Any:
    first = three_arm_run(run_id="ab-c", second=1, arms=("A:B", "C"))
    second = three_arm_run(run_id="a-bc", second=2, salt=1, arms=("A", "B:C"))
    out: dict[str, Any] = {
        "same_coordinates": selector(first.cells[0]) == selector(second.cells[0])
    }
    for where in STORES:
        with STORES[where]() as (store, _, _):
            store.put(first)
            entry = {"one_run:string": history_of(store, "frame", first.cells[0], contrast="A:B:C")}
            store.put(second)
            for name, value in {
                "pair_ab_c": ("A:B", "C"),
                "pair_a_bc": ("A", "B:C"),
                "pair_reversed": ("C", "A:B"),
                "pair_unknown": ("A:B", "X"),
                "string": "A:B:C",
                "string_unknown": "A:B:X",
                "none": None,
            }.items():
                entry[name] = history_of(store, "frame", first.cells[0], contrast=value)
            out[where] = entry
    out["stores_agree"] = out["parquet"] == out["warehouse"]
    return out


# --------------------------------------------------------------------------------------
# Declaring a run: what ``Run`` refuses and what its fields derive
# --------------------------------------------------------------------------------------


def accepted(saved: Run) -> dict[str, Any]:
    return {"accepted": header(saved, clock=True)}


def changed_cell(saved: Run, index: int = 0, **changes: Any) -> tuple[Any, ...]:
    """The run's cells with one cell's fields replaced."""
    items = list(saved.cells)
    items[index] = replace(items[index], **changes)
    return tuple(items)


def identity_changed(saved: Run, index: int = 0, **update: Any) -> Any:
    return saved.cells[index].identity.model_copy(update=update)


def rerostered(saved: Run, new_cells: tuple[Any, ...]) -> Run:
    """The run with other cells and the roster and scope mapping that follow them."""
    return replace(
        saved,
        cells=new_cells,
        expected_roster=tuple(cell.identity for cell in new_cells),
        cell_scope_hashes=tuple(
            (cell.identity.hash(), cell.identity.analysis_spec_hash) for cell in new_cells
        ),
    )


@call("declare.identity", "run identity fields left empty, and cells without a snapshot or a scope")
def _() -> Any:
    saved = a_run()
    out = {
        f"empty_{field}": tried(lambda field=field: accepted(replace(saved, **{field: ""})))
        for field in (
            "experiment_id",
            "run_id",
            "analysis_spec_hash",
            "execution_identity_hash",
            "registration_hash",
        )
    }
    out["registration_hash_none"] = tried(lambda: accepted(replace(saved, registration_hash=None)))
    out["cell_identity_without_snapshot"] = tried(
        lambda: accepted(
            rerostered(
                saved,
                changed_cell(saved, identity=identity_changed(saved, source_snapshot_id=None)),
            )
        )
    )
    out["cell_without_snapshot"] = tried(
        lambda: accepted(replace(saved, cells=changed_cell(saved, source_snapshot_id=None)))
    )
    out["cell_identity_without_scope"] = tried(
        lambda: accepted(
            rerostered(saved, changed_cell(saved, identity=identity_changed(saved, scope=None)))
        )
    )
    return out


@call("declare.timestamps", "naive or reversed capture and commit times")
def _() -> Any:
    saved = a_run()
    naive = datetime(2025, 1, 1)
    east = datetime(2025, 1, 1, 5)
    return {
        "captured_naive": tried(lambda: accepted(replace(saved, captured_at=naive))),
        "committed_naive": tried(
            lambda: accepted(replace(saved, committed_at=naive + timedelta(1)))
        ),
        "both_naive": tried(lambda: accepted(replace(saved, captured_at=east, committed_at=east))),
        "committed_equals_captured": tried(lambda: accepted(replace(saved, committed_at=CLOCK))),
        "committed_one_microsecond_before": tried(
            lambda: accepted(replace(saved, committed_at=CLOCK - timedelta(microseconds=1)))
        ),
        "committed_one_microsecond_after": tried(
            lambda: accepted(replace(saved, committed_at=CLOCK + timedelta(microseconds=1)))
        ),
        "other_offset_same_instant": tried(
            lambda: accepted(
                replace(
                    saved,
                    captured_at=CLOCK.astimezone(tz=_offset(5)),
                    committed_at=(CLOCK + timedelta(seconds=1)).astimezone(tz=_offset(-8)),
                )
            )
        ),
    }


def _offset(hours: int) -> Any:
    from datetime import timezone

    return timezone(timedelta(hours=hours))


@call("declare.roster", "cells that do not match the expected roster, and the empty selection")
def _() -> Any:
    saved = a_run()
    roster = saved.expected_roster
    empty = replace(
        saved,
        cells=(),
        expected_roster=(),
        cell_scope_hashes=(),
        metadata=None,
        empty_selection_reason="empty_metric_selection",
    )
    out = {
        "no_roster": tried(lambda: accepted(replace(saved, expected_roster=()))),
        "no_cells": tried(lambda: accepted(replace(saved, cells=()))),
        "roster_short": tried(lambda: accepted(replace(saved, expected_roster=roster[:1]))),
        "roster_repeated": tried(
            lambda: accepted(replace(saved, expected_roster=(*roster, roster[0])))
        ),
        "cells_repeated": tried(
            lambda: accepted(replace(saved, cells=(*saved.cells, saved.cells[0])))
        ),
        "cells_short": tried(lambda: accepted(replace(saved, cells=saved.cells[:1]))),
        "roster_reordered": tried(lambda: accepted(replace(saved, expected_roster=roster[::-1]))),
        "cells_reordered": tried(lambda: accepted(replace(saved, cells=saved.cells[::-1]))),
        "reason_on_a_run_with_cells": tried(
            lambda: accepted(replace(saved, empty_selection_reason="empty_metric_selection"))
        ),
        "empty_without_reason": tried(
            lambda: accepted(replace(empty, empty_selection_reason=None))
        ),
        "empty_with_another_reason": tried(
            lambda: accepted(replace(empty, empty_selection_reason="other"))
        ),
        "empty_with_reason": tried(lambda: accepted(empty)),
        "empty_with_metadata": tried(lambda: accepted(replace(empty, metadata=saved.metadata))),
    }
    out["empty_derived"] = {
        "artifact_manifest_sha256": empty.artifact_manifest_sha256,
        "artifact_relation_digests": list(empty.artifact_relation_digests),
        "source_content_digest": tried(lambda: empty.source_content_digest),
        "source_content_digest_unavailable_reason": tried(
            lambda: empty.source_content_digest_unavailable_reason
        ),
        "manifest_hash": tried(lambda: empty.manifest_hash),
        "put_parquet": tried(lambda: _put_in_parquet(empty)),
        "put_warehouse": tried(lambda: _put_in_warehouse(empty)),
    }
    return out


def _put_in_warehouse(saved: Run, schema: str | None = None) -> Any:
    with warehouse(schema) as (store, stored, _):
        store.put(saved)
        return [entry["name"] for entry in stored()]


@call("declare.cell_identity", "cells whose identity disagrees with the run, its scope or snapshot")
def _() -> Any:
    saved = a_run()
    segment_key = saved.cells[0].identity.key.model_copy(
        update={"kind": "segment", "dimension": "country", "dimension_value": "US"}
    )

    def with_identity(**update: Any) -> Run:
        return rerostered(saved, changed_cell(saved, identity=identity_changed(saved, **update)))

    return {
        "other_experiment": tried(lambda: accepted(with_identity(experiment_id="other"))),
        "other_analysis": tried(lambda: accepted(with_identity(analysis_spec_hash="0" * 64))),
        "other_analysis_not_remapped": tried(
            lambda: accepted(
                replace(
                    saved,
                    cells=changed_cell(
                        saved, identity=identity_changed(saved, analysis_spec_hash="0" * 64)
                    ),
                )
            )
        ),
        "other_snapshot_on_identity": tried(
            lambda: accepted(with_identity(source_snapshot_id="other"))
        ),
        "other_snapshot_on_cell": tried(
            lambda: accepted(replace(saved, cells=changed_cell(saved, source_snapshot_id="other")))
        ),
        "scope_population_differs": tried(
            lambda: accepted(
                with_identity(scope=View(view="run", grain="total", population="triggered"))
            )
        ),
        "segment_cell_in_overall_scope": tried(lambda: accepted(with_identity(key=segment_key))),
        "segment_cell_in_another_breakout": tried(
            lambda: accepted(
                with_identity(
                    key=segment_key,
                    scope=View.breakout((BreakoutIdentity("region", source=None),)),
                )
            )
        ),
        "segment_cell_in_its_breakout": tried(
            lambda: accepted(
                with_identity(
                    key=segment_key,
                    scope=View.breakout((BreakoutIdentity("country", source=None),)),
                )
            )
        ),
    }


@call("declare.provenance", "cells whose provenance disagrees with the run or with each other")
def _() -> Any:
    saved = a_run()

    def provenance(index: int = 0, **changes: Any) -> Run:
        return replace(
            saved,
            cells=changed_cell(
                saved, index, provenance=replace(saved.cells[index].provenance, **changes)
            ),
        )

    def every(**changes: Any) -> Run:
        return replace(
            saved,
            cells=tuple(
                replace(cell, provenance=replace(cell.provenance, **changes))
                for cell in saved.cells
            ),
        )

    digest = "sha256:" + "a" * 64
    relations = (("exposures", "sha256:" + "b" * 64),)
    out = {
        "other_run": tried(lambda: accepted(provenance(run_id="other"))),
        "other_execution": tried(lambda: accepted(provenance(execution_identity_hash="other"))),
        "other_source_digest": tried(lambda: accepted(provenance(source_content_digest=digest))),
        "no_source_digest": tried(lambda: accepted(provenance(source_content_digest=None))),
        "one_artifact_manifest": tried(
            lambda: accepted(provenance(artifact_manifest_sha256=digest))
        ),
        "one_relation_digest": tried(
            lambda: accepted(provenance(artifact_relation_digests=relations))
        ),
        "naive_created_at": tried(lambda: accepted(provenance(created_at=datetime(2025, 1, 1)))),
        "other_package_version": tried(lambda: accepted(provenance(package_version="other"))),
        "other_created_at": tried(
            lambda: accepted(provenance(created_at=CLOCK + timedelta(days=1)))
        ),
    }
    shared = every(artifact_manifest_sha256=digest, artifact_relation_digests=relations)
    out["shared_artifact"] = tried(lambda: accepted(shared))
    out["shared_artifact_saved"] = tried(
        lambda: _round_trip(
            shared,
            ("artifact_manifest_sha256", "artifact_relation_digests", "source_content_digest"),
        )
    )
    return out


def _round_trip(saved: Run, fields: Sequence[str] = ()) -> dict[str, Any]:
    """Put the run in each store and say whether it reopens equal, with some fields read back."""
    out = {}
    for where in STORES:
        with STORES[where]() as (store, _, _):
            store.put(saved)
            restored = store.open_run(
                saved.experiment_id, saved.analysis_spec_hash, saved.run_id
            ).run
            out[where] = {
                "run_equal": restored == saved,
                "manifest_hash_equal": restored.manifest_hash == saved.manifest_hash,
                "manifest_hash": restored.manifest_hash,
                "manifest_version": restored.manifest_version,
                **{field: getattr(restored, field) for field in fields},
            }
    return out


def unsourced(saved: Run, *, reason: str | None = None, every_cell: bool = False) -> Run:
    """The run with one cell's (or every cell's) source content digest missing."""
    items = []
    for index, cell in enumerate(saved.cells):
        if index and not every_cell:
            items.append(cell)
            continue
        items.append(
            replace(
                cell,
                identity=cell.identity.model_copy(update={"source_content_digest": None}),
                provenance=replace(cell.provenance, source_content_digest=None),
            )
        )
    metadata = saved.metadata
    if reason is not None:
        metadata = metadata.model_copy(update={"source_content_digest_unavailable_reason": reason})
    return replace(rerostered(saved, tuple(items)), metadata=metadata)


@call("declare.source_digest", "a run's source digest: derived, missing on a cell, and its reason")
def _() -> Any:
    saved = a_run()
    single = a_run(pair=False)
    out: dict[str, Any] = {
        "two_cells": {
            "run": saved.source_content_digest,
            "cells": sorted({cell.identity.source_content_digest for cell in saved.cells}),
            "reason": saved.source_content_digest_unavailable_reason,
        },
        "one_cell": {
            "run": single.source_content_digest,
            "cells": [cell.identity.source_content_digest for cell in single.cells],
        },
    }
    for name, build in {
        "one_cell_without": lambda: unsourced(saved),
        "every_cell_without": lambda: unsourced(saved, every_cell=True),
        "without_and_metadata_reason": lambda: unsourced(
            saved, reason="method_fit_input_unavailable"
        ),
        "without_and_unlisted_metadata_reason": lambda: unsourced(saved, reason="declared_reason"),
        "metadata_reason_with_digest": lambda: replace(
            saved,
            metadata=saved.metadata.model_copy(
                update={"source_content_digest_unavailable_reason": "method_fit_input_unavailable"}
            ),
        ),
    }.items():
        changed = build()
        out[name] = {
            "source_content_digest": changed.source_content_digest,
            "reason": changed.source_content_digest_unavailable_reason,
            "manifest_hash": tried(lambda changed=changed: changed.manifest_hash),
            "saved": tried(
                lambda changed=changed: _round_trip(
                    changed, ("source_content_digest", "source_content_digest_unavailable_reason")
                )
            ),
            "stored_reason": tried(
                lambda changed=changed: _stored_manifests(
                    changed, "source_content_digest_unavailable_reason"
                )
            ),
        }
    return out


def _stored_manifests(saved: Run, field: str) -> Any:
    with parquet() as (store, stored, _):
        store.put(saved)
        return [entry["manifest"][field] for entry in stored(full=True, clock=True)]


@call(
    "declare.decision_plan", "the bound decision plan, its registration, and the manifest version"
)
def _() -> Any:
    saved = a_run()
    undeclared = a_run(pair=False, plan=AnalysisPlan(primary="value", alpha=0.01))
    experiment, reader = switchback()
    with reader:
        contrast = pinned(run(experiment, reader, run_id="run-1").run)
    planless = replace(saved, decision_plan=None)
    out: dict[str, Any] = {
        "saved": {
            "manifest_version": saved.manifest_version,
            "plan_version": saved.decision_plan.version,
        },
        "other_registration_hash": tried(
            lambda: accepted(replace(saved, registration_hash="other"))
        ),
        "plan_of_another_registration": tried(
            lambda: accepted(replace(saved, decision_plan=undeclared.decision_plan))
        ),
        "without_plan": tried(lambda: accepted(planless)),
        "without_plan_version_2": tried(lambda: accepted(replace(planless, manifest_version=2))),
        "plan_with_version_2": tried(lambda: accepted(replace(saved, manifest_version=2))),
        "plan_with_version_1": tried(lambda: accepted(replace(saved, manifest_version=1))),
        "plan_with_version_4": tried(lambda: accepted(replace(saved, manifest_version=4))),
        "without_plan_version_0": tried(lambda: accepted(replace(planless, manifest_version=0))),
        "switchback_run": {
            "decision_plan": contrast.decision_plan,
            "reason": contrast.decision_plan_unavailable_reason,
            "manifest_version": contrast.manifest_version,
        },
    }
    for reason in (
        "wire.procedure.runtime_method",
        "wire.procedure.contrast_context",
        "other.reason",
        "",
    ):
        out[f"reason:{reason}"] = {
            "with_plan": tried(
                lambda reason=reason: accepted(
                    replace(saved, decision_plan_unavailable_reason=reason)
                )
            ),
            "without_plan": tried(
                lambda reason=reason: accepted(
                    replace(planless, decision_plan_unavailable_reason=reason)
                )
            ),
            "put": tried(
                lambda reason=reason: _put_in_parquet(
                    replace(planless, decision_plan_unavailable_reason=reason)
                )
            ),
            "put_warehouse": tried(
                lambda reason=reason: _put_in_warehouse(
                    replace(planless, decision_plan_unavailable_reason=reason)
                )
            ),
        }
    for name, changed in {
        "without_plan": planless,
        "without_plan_version_2": replace(planless, manifest_version=2),
        "plan_with_version_4": replace(saved, manifest_version=4),
        "without_plan_version_0": replace(planless, manifest_version=0),
    }.items():
        out[f"saved:{name}"] = tried(lambda changed=changed: _round_trip(changed))
    return out


@call("declare.scopes", "the scope manifest and the cell-to-scope mapping")
def _() -> Any:
    saved = a_run()
    spec = saved.analysis_spec_hash
    mapping = saved.cell_scope_hashes
    other = "1" * 64
    return {
        "scopes_default": list(replace(saved, scope_analysis_hashes=()).scope_analysis_hashes),
        "scopes_repeated": tried(
            lambda: accepted(replace(saved, scope_analysis_hashes=(spec, spec)))
        ),
        "scopes_without_the_run": tried(
            lambda: accepted(replace(saved, scope_analysis_hashes=(other,)))
        ),
        "scopes_with_an_unused_one": tried(
            lambda: accepted(replace(saved, scope_analysis_hashes=(spec, other)))
        ),
        "scopes_reordered": tried(
            lambda: accepted(replace(saved, scope_analysis_hashes=(other, spec)))
        ),
        "mapping_empty": tried(lambda: accepted(replace(saved, cell_scope_hashes=()))),
        "mapping_short": tried(lambda: accepted(replace(saved, cell_scope_hashes=mapping[:1]))),
        "mapping_repeated": tried(
            lambda: accepted(replace(saved, cell_scope_hashes=(*mapping, mapping[0])))
        ),
        "mapping_unknown_cell": tried(
            lambda: accepted(replace(saved, cell_scope_hashes=(*mapping[:1], (other, spec))))
        ),
        "mapping_outside_scopes": tried(
            lambda: accepted(
                replace(saved, cell_scope_hashes=(*mapping[:1], (mapping[1][0], other)))
            )
        ),
        "mapping_to_another_declared_scope": tried(
            lambda: accepted(
                replace(
                    saved,
                    scope_analysis_hashes=(spec, other),
                    cell_scope_hashes=(*mapping[:1], (mapping[1][0], other)),
                )
            )
        ),
        "mapping_reordered": tried(
            lambda: accepted(replace(saved, cell_scope_hashes=mapping[::-1]))
        ),
        "mapping_as_lists": tried(
            lambda: accepted(
                replace(saved, cell_scope_hashes=tuple(list(item) for item in mapping))
            )
        ),
    }


@call("declare.metadata", "run metadata that is missing or does not match the cells")
def _() -> Any:
    saved = a_run()
    metadata = saved.metadata
    records = metadata.cells
    return {
        "none": tried(lambda: accepted(replace(saved, metadata=None))),
        "a_mapping": tried(
            lambda: accepted(replace(saved, metadata=metadata.model_dump(mode="json")))
        ),
        "a_text": tried(lambda: accepted(replace(saved, metadata="metadata"))),
        "one_record_short": tried(
            lambda: accepted(
                replace(saved, metadata=metadata.model_copy(update={"cells": records[:1]}))
            )
        ),
        "record_repeated": tried(
            lambda: accepted(
                replace(
                    saved, metadata=metadata.model_copy(update={"cells": (*records, records[0])})
                )
            )
        ),
        "records_reordered": tried(
            lambda: accepted(
                replace(saved, metadata=metadata.model_copy(update={"cells": records[::-1]}))
            )
        ),
        "record_of_another_snapshot": tried(
            lambda: accepted(
                replace(
                    saved,
                    metadata=metadata.model_copy(
                        update={
                            "cells": (
                                records[0].model_copy(update={"source_snapshot_id": "other"}),
                                *records[1:],
                            )
                        }
                    ),
                )
            )
        ),
        "partial_flag_changed": tried(
            lambda: accepted(replace(saved, metadata=metadata.model_copy(update={"partial": True})))
        ),
    }


@call("declare.manifest_hash", "what moves a run's manifest hash and what does not")
def _() -> Any:
    saved = a_run()
    base = saved.manifest_hash
    shifted_summary = replace(saved.cells[0].summary, point=saved.cells[0].summary.point + 1.0)
    changes: dict[str, Callable[[], Run]] = {
        "unchanged_copy": lambda: replace(saved),
        "run_id": lambda: pinned(saved, run_id="run-2"),
        "captured_at": lambda: replace(saved, captured_at=CLOCK - timedelta(seconds=1)),
        "committed_at": lambda: replace(saved, committed_at=CLOCK + timedelta(seconds=2)),
        "committed_at_other_offset": lambda: replace(
            saved, committed_at=saved.committed_at.astimezone(tz=_offset(5))
        ),
        "execution_identity_hash": lambda: replace(
            saved,
            execution_identity_hash="other",
            cells=tuple(
                replace(cell, provenance=replace(cell.provenance, execution_identity_hash="other"))
                for cell in saved.cells
            ),
        ),
        "cell_summary_point": lambda: replace(
            saved, cells=changed_cell(saved, summary=shifted_summary)
        ),
        "cell_label": lambda: replace(saved, cells=changed_cell(saved, label="renamed")),
        "cell_package_version": lambda: replace(
            saved,
            cells=changed_cell(
                saved, provenance=replace(saved.cells[0].provenance, package_version="other")
            ),
        ),
        "cell_created_at": lambda: replace(
            saved,
            cells=changed_cell(
                saved,
                provenance=replace(saved.cells[0].provenance, created_at=CLOCK + timedelta(days=1)),
            ),
        ),
        "cells_reordered": lambda: replace(saved, cells=saved.cells[::-1]),
        "roster_reordered": lambda: replace(saved, expected_roster=saved.expected_roster[::-1]),
        "mapping_reordered": lambda: replace(
            saved, cell_scope_hashes=saved.cell_scope_hashes[::-1]
        ),
        "extra_scope": lambda: replace(
            saved, scope_analysis_hashes=(saved.analysis_spec_hash, "1" * 64)
        ),
        "metadata_partial_flag": lambda: replace(
            saved, metadata=saved.metadata.model_copy(update={"partial": True})
        ),
        "metadata_records_reordered": lambda: replace(
            saved, metadata=saved.metadata.model_copy(update={"cells": saved.metadata.cells[::-1]})
        ),
        "manifest_version_4": lambda: replace(saved, manifest_version=4),
        "without_plan": lambda: replace(saved, decision_plan=None),
        "without_plan_version_2": lambda: replace(saved, decision_plan=None, manifest_version=2),
    }
    out: dict[str, Any] = {"base": base}
    for name, build in changes.items():

        def read(build: Callable[[], Run] = build) -> Any:
            changed = build()
            return {
                "hash": changed.manifest_hash,
                "moves": changed.manifest_hash != base,
                "run_equal": changed == saved,
            }

        out[name] = tried(read)
    return out


@call("declare.handle", "a run handle: each cell by identity, an unknown identity, the envelope")
def _() -> Any:
    saved = a_run()
    key = (saved.experiment_id, saved.analysis_spec_hash)
    out = {}
    for where in STORES:
        with STORES[where]() as (store, _, _):
            store.put(saved)
            handle = store.open_run(*key)
            unknown = identity_changed(saved, experiment_id="other")
            envelope = handle.envelope()
            out[where] = {
                "is_a_run_handle": isinstance(handle, RunHandle)
                if _runtime(RunHandle)
                else "not checkable",
                "store_is_a_results_store": isinstance(store, ResultsStore)
                if _runtime(ResultsStore)
                else "not checkable",
                "get_each": [handle.get(cell.identity) == cell for cell in saved.cells],
                "get_by_copied_identity": handle.get(identity_changed(saved)) == saved.cells[0],
                "get_unknown": tried(lambda handle=handle, unknown=unknown: handle.get(unknown)),
                "envelope_type": type(envelope).__name__,
                "envelope_cells_equal": envelope.cells == saved.cells,
                "envelope_metadata_equal": envelope.metadata == saved.metadata,
                "envelope_payload_round_trips": AnalysisEnvelope.from_payload(
                    json.loads(json.dumps(envelope.to_payload()))
                ).cells
                == saved.cells,
                "query_equals_envelope_arrow": store.query(*key).equals(envelope.to_arrow()),
                "run_is_frozen": tried(lambda handle=handle: setattr(handle.run, "run_id", "x")),
                "handle_is_frozen": tried(lambda handle=handle: setattr(handle, "run", saved)),
            }
    return out


def _runtime(protocol: Any) -> bool:
    return bool(getattr(protocol, "_is_runtime_protocol", False))


# --------------------------------------------------------------------------------------
# Refusals of ``run(..., results_store=...)`` before anything is read or written
# --------------------------------------------------------------------------------------


def refused_save(experiment: Any, reader: Any, **options: Any) -> dict[str, Any]:
    """One refused (or accepted) save in each store, and how many records were written."""
    out = {}
    for where in STORES:
        with STORES[where]() as (store, stored, _):
            entry: dict[str, Any] = {}
            try:
                result = run(experiment, reader, results_store=store, **options)
            except Exception as error:
                entry["run"] = refusal(error)
            else:
                entry["run"] = {"accepted": header(result.run, named="run_id" in options)}
            entry["records"] = len(stored())
            out[where] = entry
    reader.close()
    return out


@call("refuse.run_id", "run IDs: empty, generated, and of other types")
def _() -> Any:
    out = {}
    for name, value in {
        "empty": "",
        "blank": " ",
        "with_slash": "a/b",
        "unicode": "läuf-1",
        "long": "r" * 300,
        "number": 7,
    }.items():
        out[name] = tried(lambda value=value: refused_save(*guarded(), run_id=value))
    experiment, reader = guarded()
    with reader:
        out["empty_without_store"] = tried(lambda: header(run(experiment, reader, run_id="").run))
    return out


@call("refuse.empty_selection", "an empty metric selection: saved nowhere, kept in memory")
def _() -> Any:
    out = {"saving": refused_save(*guarded(), run_id="run-1", metrics=[])}
    experiment, reader = guarded()
    with reader:
        result = run(experiment, reader, run_id="run-1", metrics=[])
        out["in_memory"] = {
            "run": header(result.run),
            "cells": len(result.cells),
            "metadata_is_none": result.run.metadata is None,
            "manifest_hash": tried(lambda: result.run.manifest_hash),
            "put": tried(lambda: _put_in_parquet(result.run)),
        }
        out["with_decision_log"] = tried(
            lambda: len(
                run(
                    experiment, reader, run_id="run-1", metrics=[], decision_log=DecisionLog()
                ).cells
            )
        )
    return out


@call("refuse.registered_options", "readout options that change or omit registered decisions")
def _() -> Any:
    options: dict[str, dict[str, Any]] = {
        "metrics_incomplete": {"metrics": ["value"]},
        "metrics_complete": {"metrics": ["value", "guard"]},
        "metrics_reordered": {"metrics": ["guard", "value"]},
        "decision_method": {"decision_method": Method(name="unadjusted")},
        "sensitivity_methods": {"sensitivity_methods": [Method(name="unadjusted")]},
        "sensitivity_methods_empty": {"sensitivity_methods": []},
        "prior_none": {"prior": None},
        "value_scale": {"value_scale": {"value": "absolute"}},
        "exploratory_metrics": {"exploratory_metrics": ["guard"]},
        "coherence_live": {"coherence": "live"},
        "coherence_captured": {"coherence": "captured"},
        "estimands_itt": {"estimands": ["itt"]},
        "estimands_compliance": {"estimands": ["compliance"]},
        "population_assigned": {"population": "assigned"},
        "population_triggered": {"population": "triggered"},
        "views_overall": {"views": (View.overall(),)},
        "views_undeclared": {"views": (View.daily(),)},
        "views_empty": {"views": ()},
    }
    return {
        name: tried(lambda option=option: refused_save(*guarded(), run_id="run-1", **option))
        for name, option in options.items()
    }


@call(
    "refuse.registration", "a registration that differs from the analysis plan, saving or reopening"
)
def _() -> Any:
    out: dict[str, Any] = {}
    strict, strict_reader = bind(plan=AnalysisPlan(primary="value", alpha=0.01))
    strict_reader.close()
    experiment, reader = bind(plan=AnalysisPlan(primary="value", alpha=0.05))
    out["registrations_differ"] = strict.registration != experiment.registration
    out["saving_under_another"] = refused_save(
        replace(experiment, registration=strict.registration), reader, run_id="run-1"
    )
    experiment, reader = bind(plan=AnalysisPlan(primary="value", alpha=0.05))
    with reader, parquet() as (store, _, _):
        result = run(experiment, reader, results_store=store, run_id="run-1")
        handle = store.open_run(result.run.experiment_id, result.run.analysis_spec_hash, "run-1")
        out["reopening_under_another"] = tried(
            lambda: RunResult.from_handle(handle, registration=strict.registration).decisions
        )
        out["reopening_under_its_own"] = tried(
            lambda: (
                RunResult.from_handle(handle, registration=experiment.registration).decisions
                == result.decisions
            )
        )
        out["reopening_without_registration"] = tried(lambda: RunResult.from_handle(handle))  # type: ignore[call-arg]
        out["reopening_with_none"] = tried(lambda: RunResult.from_handle(handle, registration=None))
    return out


@call(
    "refuse.not_portable", "results that cannot be saved: a runtime method, a live confidence set"
)
def _() -> Any:
    out: dict[str, Any] = {}
    runtime = lambda: bind(  # noqa: E731
        specs=(MetricSpec(name="value", decision_method=Method(name="dml", folds=2)),),
    )
    out["runtime_method"] = tried(lambda: refused_save(*runtime(), run_id="run-1"))
    winsorized = lambda: bind(  # noqa: E731
        unit_rows(48),
        specs=(MetricSpec(name="value", winsorization={"upper_percentile": 0.9}),),
        design=INDEPENDENT,
    )
    out["percentile_winsorized"] = tried(lambda: refused_save(*winsorized(), run_id="run-1"))
    experiment, reader = winsorized()
    with reader:
        result = run(experiment, reader, run_id="run-1")
        out["percentile_winsorized_in_memory"] = {
            "live_rows": [row is not None for row in result.live_rows],
            "decision_plan": result.run.decision_plan is not None,
            "put_its_run": tried(lambda: _round_trip(pinned(result.run))),
            "pickle": tried(lambda: len(pickle.dumps(result)) > 0),
        }
    return out


@call("refuse.wrong_types", "arguments of the wrong type to the stores and to run")
def _() -> Any:
    saved = a_run()
    key = (saved.experiment_id, saved.analysis_spec_hash)
    out: dict[str, Any] = {
        "parquet_path_none": tried(lambda: ParquetResultsStore(None)),  # type: ignore[arg-type]
        "parquet_path_number": tried(lambda: ParquetResultsStore(7)),  # type: ignore[arg-type]
        "parquet_no_path": tried(lambda: ParquetResultsStore()),  # type: ignore[call-arg]
        "warehouse_no_backend": tried(lambda: WarehouseResultsStore()),  # type: ignore[call-arg]
        "warehouse_schema_positional": tried(
            lambda: WarehouseResultsStore(SimpleNamespace(), "results")  # type: ignore[misc]
        ),
        "warehouse_schema_number": tried(
            lambda: WarehouseResultsStore(SimpleNamespace(), schema=7)
        ),  # type: ignore[arg-type]
        "warehouse_backend_none_put": tried(lambda: WarehouseResultsStore(None).put(saved)),
        "warehouse_backend_none_open": tried(lambda: WarehouseResultsStore(None).open_run(*key)),
    }
    with TemporaryDirectory() as directory:
        occupied = Path(directory, "file")
        occupied.write_text("occupied")
        out["parquet_path_is_a_file"] = tried(lambda: ParquetResultsStore(occupied))
    with parquet() as (store, _, _):
        out["put_none"] = tried(lambda: store.put(None))  # type: ignore[arg-type]
        out["put_a_result"] = tried(lambda: store.put(SimpleNamespace(empty_selection_reason=None)))  # type: ignore[arg-type]
        store.put(saved)
        out["open_run_number_id"] = tried(lambda: store.open_run(*key, 1))  # type: ignore[arg-type]
        out["open_run_none_experiment"] = tried(lambda: store.open_run(None, key[1]))  # type: ignore[arg-type]
        out["history_without_selector"] = tried(lambda: store.history(key[0]))  # type: ignore[call-arg]
        out["history_none_selector"] = tried(lambda: store.history(key[0], None))  # type: ignore[arg-type]
    experiment, reader = guarded()
    with reader:
        out["results_store_text"] = tried(
            lambda: run(experiment, reader, results_store="runs", run_id="run-1")  # type: ignore[arg-type]
        )
        out["results_store_positional"] = tried(lambda: run(experiment, reader, object()))  # type: ignore[misc]
    return out


# --------------------------------------------------------------------------------------
# Edited, stale and unreadable saved records
# --------------------------------------------------------------------------------------


def lookups(store: Any, saved: Run, *, run_id: str | None = None) -> dict[str, Any]:
    """Every lookup of one saved run: by ID, as the latest, by query and in history."""
    key = (saved.experiment_id, saved.analysis_spec_hash)
    name = saved.run_id if run_id is None else run_id

    def identity(handle: Any) -> Any:
        return {"id": handle.run.run_id, "run_equal": handle.run == saved}

    return {
        "by_id": tried(lambda: identity(store.open_run(*key, name))),
        "latest": tried(lambda: identity(store.open_run(*key))),
        "query_rows": tried(lambda: store.query(*key, name).num_rows),
        "query_first_point": tried(lambda: store.query(*key, name)["point"][0].as_py()),
        "history": history_of(store, key[0], saved.cells[0]),
    }


def rewrite_manifest(path: Path, change: Callable[[dict[str, Any]], Any]) -> None:
    """Rewrite one saved file with its manifest changed; ``change`` may return a replacement."""
    stored = pq.read_table(path)
    metadata = dict(stored.schema.metadata or {})
    manifest = json.loads(metadata[MANIFEST_KEY])
    replaced = change(manifest)
    manifest = manifest if replaced is None else replaced
    metadata[MANIFEST_KEY] = (
        manifest
        if isinstance(manifest, bytes)
        else json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    )
    pq.write_table(stored.replace_schema_metadata(metadata), path)


def rewrite_rows(path: Path, change: Callable[[dict[str, Any]], None]) -> None:
    """Rewrite one saved file with each cell row changed."""
    stored = pq.read_table(path)
    rows = stored.to_pylist()
    for row in rows:
        change(row)
    pq.write_table(pa.Table.from_pylist(rows, schema=stored.schema), path)


def edited_file(edit: Callable[[Path], None], saved: Run | None = None) -> dict[str, Any]:
    """Save one pinned run, edit its file, and record every lookup."""
    saved = a_run() if saved is None else saved
    with parquet() as (store, stored, directory):
        store.put(saved)
        edit(next(directory.glob("*.parquet")))
        return {**lookups(store, saved), "files": len(stored())}


def set_field(name: str, value: Any) -> Callable[[dict[str, Any]], None]:
    def change(manifest: dict[str, Any]) -> None:
        manifest[name] = value

    return change


def drop_field(name: str) -> Callable[[dict[str, Any]], None]:
    def change(manifest: dict[str, Any]) -> None:
        del manifest[name]

    return change


MANIFEST_EDITS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "rewritten_unchanged": lambda manifest: None,
    "manifest_hash": set_field("manifest_hash", "sha256:" + "0" * 64),
    "experiment_id": set_field("experiment_id", "other"),
    "run_id": set_field("run_id", "run-2"),
    "analysis_spec_hash": set_field("analysis_spec_hash", "0" * 64),
    "execution_identity_hash": set_field("execution_identity_hash", "0" * 64),
    "registration_hash": set_field("registration_hash", "0" * 64),
    "source_content_digest": set_field("source_content_digest", "sha256:" + "0" * 64),
    "source_content_digest_unavailable_reason": set_field(
        "source_content_digest_unavailable_reason", "edited"
    ),
    "artifact_manifest_sha256": set_field("artifact_manifest_sha256", "sha256:" + "0" * 64),
    "artifact_relation_digests": set_field("artifact_relation_digests", [["exposures", "x"]]),
    "captured_at": set_field("captured_at", "2024-12-31T00:00:00+00:00"),
    "committed_at": set_field("committed_at", "2025-01-02T00:00:00+00:00"),
    "committed_at_naive": set_field("committed_at", "2025-01-02T00:00:00"),
    "committed_at_not_a_time": set_field("committed_at", "yesterday"),
    "manifest_version_2": set_field("manifest_version", 2),
    "manifest_version_4": set_field("manifest_version", 4),
    "decision_plan_none": set_field("decision_plan", None),
    "decision_plan_dropped": drop_field("decision_plan"),
    "decision_plan_version_9": lambda manifest: manifest["decision_plan"].update(version=9),
    "expected_roster_empty": set_field("expected_roster", []),
    "expected_roster_reversed": lambda manifest: manifest["expected_roster"].reverse(),
    "scope_analysis_hashes_extra": lambda manifest: manifest["scope_analysis_hashes"].append(
        "sha256:unused"
    ),
    "cell_scope_hashes_reversed": lambda manifest: manifest["cell_scope_hashes"].reverse(),
    "cell_scope_hashes_empty": set_field("cell_scope_hashes", []),
    "unknown_field_added": set_field("note", "added later"),
    "captured_at_dropped": drop_field("captured_at"),
    "manifest_hash_dropped": drop_field("manifest_hash"),
    "run_id_empty": set_field("run_id", ""),
    "run_id_number": set_field("run_id", 7),
    "empty_object": lambda manifest: {},
    "null": lambda manifest: b"null",
    "list": lambda manifest: [],
    "not_json": lambda manifest: b"{not json",
}


@call("edited.manifest", "a saved file whose manifest was edited, field by field")
def _() -> Any:
    return {
        name: tried(lambda change=change: edited_file(lambda path: rewrite_manifest(path, change)))
        for name, change in MANIFEST_EDITS.items()
    }


def rekey_manifest(path: Path, *, to: Sequence[bytes], keep: bool = False) -> None:
    stored = pq.read_table(path)
    metadata = dict(stored.schema.metadata or {})
    manifest = metadata[MANIFEST_KEY] if keep else metadata.pop(MANIFEST_KEY)
    for key in to:
        metadata[key] = manifest
    pq.write_table(stored.replace_schema_metadata(metadata), path)


@call("edited.manifest_version", "a file whose manifest is under another version's key, or none")
def _() -> Any:
    v1, v3, v10 = (f"increment.run_manifest.v{n}".encode() for n in (1, 3, 10))
    cases: dict[str, Callable[[Path], None]] = {
        "v3_only": lambda path: rekey_manifest(path, to=[v3]),
        "v1_only": lambda path: rekey_manifest(path, to=[v1]),
        "v3_and_v10": lambda path: rekey_manifest(path, to=[v3, v10]),
        "v2_and_v3": lambda path: rekey_manifest(path, to=[v3], keep=True),
        "no_manifest": lambda path: rekey_manifest(path, to=[]),
        "other_prefix": lambda path: rekey_manifest(path, to=[b"increment.manifest.v2"]),
        "bare_prefix": lambda path: rekey_manifest(path, to=[b"increment.run_manifest."]),
    }
    return {name: tried(lambda edit=edit: edited_file(edit)) for name, edit in cases.items()}


def _point(shift: float) -> Callable[[dict[str, Any]], None]:
    def change(row: dict[str, Any]) -> None:
        row["point"] = row["point"] + shift

    return change


def _summary_point(row: dict[str, Any]) -> None:
    summary = json.loads(row["summary"])
    summary["point"] += 1.0
    row["summary"] = json.dumps(summary)


def _retained_value(row: dict[str, Any]) -> None:
    retained = json.loads(row["retained_row"])
    retained["abs_se"] *= 2.0
    row["retained_row"] = json.dumps(retained)


def _provenance_version(row: dict[str, Any]) -> None:
    provenance = json.loads(row["provenance"])
    provenance["package_version"] = "edited"
    row["provenance"] = json.dumps(provenance)


def _identity_metric(row: dict[str, Any]) -> None:
    identity = json.loads(row["identity"])
    identity["metric_hash"] = "0" * 64
    row["identity"] = json.dumps(identity)


def _future_kind(row: dict[str, Any]) -> None:
    row.update(
        row_kind="harm_bounds",
        row_payload=json.dumps({"payload_version": 1, "data": {}}),
        retained_row=None,
    )
    for component in ("sampling", "posterior", "sequential"):
        row[component] = {**row[component], "construction": None, "kind": None, "supports": []}


def drop_metadata(path: Path, key: bytes = METADATA_KEY) -> None:
    stored = pq.read_table(path)
    metadata = dict(stored.schema.metadata or {})
    del metadata[key]
    pq.write_table(stored.replace_schema_metadata(metadata), path)


def edit_readout_metadata(path: Path) -> None:
    stored = pq.read_table(path)
    metadata = dict(stored.schema.metadata or {})
    readout = json.loads(metadata[METADATA_KEY])
    readout["partial"] = not readout["partial"]
    metadata[METADATA_KEY] = json.dumps(readout).encode()
    pq.write_table(stored.replace_schema_metadata(metadata), path)


def respace_readout_metadata(path: Path) -> None:
    stored = pq.read_table(path)
    metadata = dict(stored.schema.metadata or {})
    metadata[METADATA_KEY] = json.dumps(json.loads(metadata[METADATA_KEY]), indent=1).encode()
    pq.write_table(stored.replace_schema_metadata(metadata), path)


def drop_last_row(path: Path) -> None:
    stored = pq.read_table(path)
    pq.write_table(stored.slice(0, stored.num_rows - 1), path)


def reverse_rows(path: Path) -> None:
    stored = pq.read_table(path)
    pq.write_table(stored.take(list(range(stored.num_rows))[::-1]), path)


def drop_column(path: Path, name: str = "se") -> None:
    stored = pq.read_table(path)
    pq.write_table(stored.drop_columns([name]), path)


@call("edited.cells", "a saved file whose cell rows or readout metadata were edited")
def _() -> Any:
    cases: dict[str, Callable[[Path], None]] = {
        "point_column": lambda path: rewrite_rows(path, _point(1.0)),
        "summary_point": lambda path: rewrite_rows(path, _summary_point),
        "label": lambda path: rewrite_rows(path, lambda row: row.update(label="renamed")),
        "retained_row_value": lambda path: rewrite_rows(path, _retained_value),
        "provenance_package_version": lambda path: rewrite_rows(path, _provenance_version),
        "identity_metric_hash": lambda path: rewrite_rows(path, _identity_metric),
        "reason_code_column": lambda path: rewrite_rows(
            path, lambda row: row.update(reason_code="edited")
        ),
        "identity_not_json": lambda path: rewrite_rows(
            path, lambda row: row.update(identity="not json")
        ),
        "schema_version_99": lambda path: rewrite_rows(
            path, lambda row: row.update(schema_version=99)
        ),
        "schema_version_2": lambda path: rewrite_rows(
            path, lambda row: row.update(schema_version=2)
        ),
        "schema_version_0": lambda path: rewrite_rows(
            path, lambda row: row.update(schema_version=0)
        ),
        "unknown_row_kind": lambda path: rewrite_rows(path, _future_kind),
        "last_row_dropped": drop_last_row,
        "rows_reversed": reverse_rows,
        "se_column_dropped": drop_column,
        "identity_column_dropped": lambda path: drop_column(path, "identity"),
        "readout_metadata_dropped": drop_metadata,
        "readout_metadata_edited": edit_readout_metadata,
        "readout_metadata_respaced": respace_readout_metadata,
    }
    return {name: tried(lambda edit=edit: edited_file(edit)) for name, edit in cases.items()}


def envelope_reference() -> Any:
    return UnitCycleVarianceEnvelope(
        assignment=SWITCHBACK,
        metric="sales",
        control_group="control",
        treatment_group="treatment",
        response_meaning="retained_total",
        cycles_per_unit=4,
        residual_variance_upper=4.0,
        provenance=ProspectiveAssumptionProvenance(
            assumption_id="bounded-residual",
            assumption_version="1",
            justification="Prospective residual variance bound.",
            declaration_id="store-reference",
        ),
    )


def _legacy_envelope(row: dict[str, Any]) -> None:
    payload = json.loads(row["row_payload"])
    del payload["data"]["residual_side"]
    row["row_payload"] = json.dumps(payload)


@call("edited.legacy_envelope", "a switchback envelope contrast saved before it recorded its side")
def _() -> Any:
    out: dict[str, Any] = {}
    experiment, reader = switchback(envelope_reference())
    with reader:
        # An in-memory switchback run names why it has no plan; a saved one does not.
        saved = pinned(
            run(experiment, reader, run_id="run-1").run, decision_plan_unavailable_reason=None
        )
    out["saved_method"] = saved.cells[0].identity.key.method
    with parquet() as (store, _, directory):
        store.put(saved)
        out["as_saved"] = lookups(store, saved)
        rewrite_rows(next(directory.glob("*.parquet")), _legacy_envelope)
        out["parquet"] = lookups(store, saved)
    with warehouse() as (store, _, con):
        store.put(saved)
        rewrite_payload(con, None, lambda path: rewrite_rows(path, _legacy_envelope))
        out["warehouse"] = lookups(store, saved)
    return out


def replace_file(path: Path, content: bytes) -> None:
    path.write_bytes(content)


@call("edited.files", "saved files overwritten, truncated, renamed or swapped")
def _() -> Any:
    out: dict[str, Any] = {
        "overwritten": edited_file(lambda path: replace_file(path, b"unreadable record")),
        "empty": edited_file(lambda path: replace_file(path, b"")),
        "truncated": edited_file(lambda path: replace_file(path, path.read_bytes()[:-64])),
        "renamed_to_another_key": edited_file(
            lambda path: path.rename(path.with_name("0" * 64 + ".parquet"))
        ),
        "renamed_to_a_short_name": edited_file(
            lambda path: path.rename(path.with_name("0" * 63 + ".parquet"))
        ),
        "deleted": edited_file(lambda path: path.unlink()),
        "replaced_by_a_directory": edited_file(lambda path: (path.unlink(), path.mkdir())[0]),
    }
    saved = a_run()
    other = a_run(run_id="run-2", second=2, shift=4.0)
    foreign = a_run(run_id="run-9", second=9, experiment_id="other")
    for name, intruder in (("another_run", other), ("another_experiment", foreign)):
        with parquet() as (store, _, directory):
            store.put(saved)
            target = next(directory.glob("*.parquet"))
            store.put(intruder)
            source = next(path for path in directory.glob("*.parquet") if path != target)
            target.write_bytes(source.read_bytes())
            out[f"replaced_by_{name}"] = {
                **lookups(store, saved),
                "the_other_run": lookups(store, intruder),
            }
    return out


@call(
    "edited.unreadable_neighbour",
    "one unreadable run stops scans of its directory, not lookups by ID",
)
def _() -> Any:
    out = {}
    saved = a_run()
    neighbours = {
        "same_experiment": a_run(run_id="run-2", second=2, shift=4.0),
        "another_experiment": a_run(run_id="run-9", second=9, experiment_id="other"),
    }
    edits: dict[str, Callable[[Path], None]] = {
        "overwritten": lambda path: replace_file(path, b"unreadable record"),
        "manifest_v3": lambda path: rekey_manifest(path, to=[b"increment.run_manifest.v3"]),
        "unknown_row_kind": lambda path: rewrite_rows(path, _future_kind),
        "identity_not_json": lambda path: rewrite_rows(path, lambda row: row.update(identity="no")),
        "manifest_hash": lambda path: rewrite_manifest(path, set_field("manifest_hash", "x")),
    }
    for which, neighbour in neighbours.items():
        for name, edit in edits.items():
            with parquet() as (store, _, directory):
                store.put(saved)
                healthy = next(directory.glob("*.parquet"))
                store.put(neighbour)
                edit(next(path for path in directory.glob("*.parquet") if path != healthy))
                out[f"{which}:{name}"] = {
                    "healthy_run": lookups(store, saved),
                    "edited_run": lookups(store, neighbour),
                }
    return out


def rewrite_payload(con: Any, schema: str | None, edit: Callable[[Path], None]) -> None:
    """Edit the Parquet payload of the one run table in a warehouse schema, as a file."""
    name = next(
        item for item in con.list_tables(database=schema) if item.startswith("increment_run_")
    )
    payload = con.table(name, database=schema).to_pyarrow()["payload"][0].as_py()
    with TemporaryDirectory() as directory:
        path = Path(directory, "payload.parquet")
        path.write_bytes(payload)
        edit(path)
        edited = path.read_bytes()
    replace_payloads(con, schema, name, [edited])


def replace_payloads(con: Any, schema: str | None, name: str, payloads: list[bytes]) -> None:
    con.create_table(
        name,
        obj=pa.table({"payload": pa.array(payloads, type=pa.binary())}),
        database=schema,
        overwrite=True,
    )


@call("edited.warehouse", "a warehouse run table whose payload was edited, emptied or renamed")
def _() -> Any:
    saved = a_run()
    out: dict[str, Any] = {}
    payload_edits: dict[str, Callable[[Path], None]] = {
        "rewritten_unchanged": lambda path: rewrite_manifest(path, lambda manifest: None),
        "manifest_hash": lambda path: rewrite_manifest(path, set_field("manifest_hash", "x")),
        "experiment_id": lambda path: rewrite_manifest(path, set_field("experiment_id", "other")),
        "run_id": lambda path: rewrite_manifest(path, set_field("run_id", "run-2")),
        "run_id_empty": lambda path: rewrite_manifest(path, set_field("run_id", "")),
        "manifest_list": lambda path: rewrite_manifest(path, lambda manifest: []),
        "manifest_not_json": lambda path: rewrite_manifest(path, lambda manifest: b"{not json"),
        "manifest_v3": lambda path: rekey_manifest(path, to=[b"increment.run_manifest.v3"]),
        "no_manifest": lambda path: rekey_manifest(path, to=[]),
        "summary_point": lambda path: rewrite_rows(path, _summary_point),
        "unknown_row_kind": lambda path: rewrite_rows(path, _future_kind),
        "overwritten": lambda path: replace_file(path, b"unreadable record"),
    }
    for name, edit in payload_edits.items():

        def read(edit: Callable[[Path], None] = edit) -> Any:
            with warehouse("results") as (store, _, con):
                store.put(saved)
                rewrite_payload(con, "results", edit)
                return lookups(store, saved)

        out[f"payload:{name}"] = tried(read)

    def table_edit(change: Callable[[Any, str], None]) -> Any:
        with warehouse("results") as (store, stored, con):
            store.put(saved)
            name = con.list_tables(database="results")[0]
            change(con, name)
            return {**lookups(store, saved), "tables": len(stored())}

    def payload_of(con: Any, name: str) -> bytes:
        return con.table(name, database="results").to_pyarrow()["payload"][0].as_py()

    out["table:no_rows"] = tried(
        lambda: table_edit(lambda con, name: replace_payloads(con, "results", name, []))
    )
    out["table:two_rows"] = tried(
        lambda: table_edit(
            lambda con, name: replace_payloads(con, "results", name, [payload_of(con, name)] * 2)
        )
    )
    out["table:null_payload"] = tried(
        lambda: table_edit(lambda con, name: replace_payloads(con, "results", name, [None]))  # type: ignore[list-item]
    )
    out["table:other_column"] = tried(
        lambda: table_edit(
            lambda con, name: con.create_table(
                name, obj=pa.table({"body": [b"x"]}), database="results", overwrite=True
            )
        )
    )
    out["table:renamed_to_another_key"] = tried(
        lambda: table_edit(
            lambda con, name: (
                replace_payloads(
                    con, "results", "increment_run_" + "0" * 49, [payload_of(con, name)]
                ),
                con.drop_table(name, database="results"),
            )[0]
        )
    )
    out["table:dropped"] = tried(
        lambda: table_edit(lambda con, name: con.drop_table(name, database="results"))
    )
    # Another run's intact payload under this run's table name.
    with warehouse("staging") as (staging, _, other_con):
        staging.put(a_run(run_id="run-2", second=2, shift=4.0))
        foreign = (
            other_con.table(other_con.list_tables(database="staging")[0], database="staging")
            .to_pyarrow()["payload"][0]
            .as_py()
        )
    out["table:holds_another_run"] = tried(
        lambda: table_edit(lambda con, name: replace_payloads(con, "results", name, [foreign]))
    )
    return out


@call("edited.warehouse_unreadable_neighbour", "one unreadable run table stops scans of its schema")
def _() -> Any:
    out = {}
    saved = a_run()
    neighbours = {
        "same_experiment": a_run(run_id="run-2", second=2, shift=4.0),
        "another_experiment": a_run(run_id="run-9", second=9, experiment_id="other"),
    }
    edits: dict[str, Callable[[Path], None]] = {
        "overwritten": lambda path: replace_file(path, b"unreadable record"),
        "manifest_v3": lambda path: rekey_manifest(path, to=[b"increment.run_manifest.v3"]),
        "unknown_row_kind": lambda path: rewrite_rows(path, _future_kind),
        "identity_not_json": lambda path: rewrite_rows(path, lambda row: row.update(identity="no")),
    }
    for which, neighbour in neighbours.items():
        for name, edit in edits.items():
            con = duckdb()
            try:
                # The neighbour is edited in a schema of its own, then moved beside the healthy run.
                WarehouseResultsStore(con, schema="staging").put(neighbour)
                rewrite_payload(con, "staging", edit)
                table_name = con.list_tables(database="staging")[0]
                store = WarehouseResultsStore(con, schema="results")
                store.put(saved)
                con.create_table(
                    table_name,
                    obj=con.table(table_name, database="staging").to_pyarrow(),
                    database="results",
                )
                out[f"{which}:{name}"] = {
                    "healthy_run": lookups(store, saved),
                    "edited_run": lookups(store, neighbour),
                }
            finally:
                con.disconnect()
    return out


# --------------------------------------------------------------------------------------
# Combinations with other units, and a store written by the caller
# --------------------------------------------------------------------------------------


def with_family(rows: Sequence[Mapping[str, Any]] | None = None, **options: Any) -> tuple[Any, Any]:
    """A primary and a two-member secondary family: the plan whose decisions are logged."""
    return bind(
        rows,
        specs=(VALUE, MetricSpec(name="guard"), MetricSpec(name="spend")),
        plan=AnalysisPlan(primary="value", secondaries=["guard", "spend"], q=0.1),
        **options,
    )


@call("combine.decision_log", "a run saved and logged at once: events cite the saved run")
def _() -> Any:
    out: dict[str, Any] = {}
    experiment, reader = with_family()
    with reader, TemporaryDirectory() as directory:
        store = ParquetResultsStore(Path(directory, "runs"))
        log_path = Path(directory, "decisions.jsonl")
        log = DecisionLog(path=log_path)
        out["incomplete_selection"] = tried(
            lambda: run(
                experiment,
                reader,
                run_id="run-0",
                results_store=store,
                decision_log=log,
                metrics=["value"],
            )
        )
        out["nothing_written_after_refusal"] = {
            "runs": len(list(Path(directory, "runs").glob("*.parquet"))),
            "log_exists": log_path.exists(),
        }
        result = run(experiment, reader, run_id="run-1", results_store=store, decision_log=log)
        out["saved"] = read_back(store, result, experiment)
        events = list(log.events)
        out["events"] = len(events)
        out["event_runs"] = sorted(
            {reference.run_id for event in events for reference in event.references}
        )
        out["event_cells_are_saved_cells"] = {
            reference.identity.hash() for event in events for reference in event.references
        } <= {cell.identity.hash() for cell in result.cells}

        out["event_digests_are_sha256"] = [
            bool(re.fullmatch(r"sha256:[0-9a-f]{64}", event.evidence_digest)) for event in events
        ]
        out["event_plans_equal_run_plan"] = [
            event.decision_plan == result.run.decision_plan for event in events
        ]

        def open_run(experiment_id: str, run_id: str) -> Any:
            return store.open_run(experiment_id, result.run.analysis_spec_hash, run_id)

        def replay(resolve: Callable[[str, str], Any]) -> Any:
            replayed = DecisionLog(path=log_path).replay(resolve, experiment.registration)
            return {
                "events_replayed": len(replayed),
                "each_equals_run_decisions": all(item == result.decisions for item in replayed),
            }

        out["replay"] = tried(lambda: replay(open_run))
        out["second_run_same_id"] = tried(
            lambda: run(experiment, reader, run_id="run-1", results_store=store, decision_log=log)
        )
        out["events_after_refused_duplicate"] = len(list(log.events))
        # The same run ID saved elsewhere over other data is not the run the events cite.
        elsewhere = ParquetResultsStore(Path(directory, "elsewhere"))
        changed, changed_reader = with_family(unit_rows(shift=4.0))
        with changed_reader:
            other = run(changed, changed_reader, run_id="run-1", results_store=elsewhere)
        out["replay_against_another_save"] = tried(
            lambda: replay(
                lambda experiment_id, run_id: elsewhere.open_run(
                    experiment_id, other.run.analysis_spec_hash, run_id
                )
            )
        )
        next(Path(directory, "runs").glob("*.parquet")).unlink()
        out["replay_after_the_run_is_deleted"] = tried(lambda: replay(open_run))
    return out


@call("combine.decision_log_alone", "a logged run without a store: nothing to reopen")
def _() -> Any:
    experiment, reader = guarded()
    out: dict[str, Any] = {}
    with reader:
        log = DecisionLog()
        result = run(experiment, reader, run_id="run-1", decision_log=log)
        out["run"] = header(result.run)
        out["events"] = len(list(log.events))
        out["put_afterwards"] = tried(lambda: _round_trip(pinned(result.run)))
    return out


class MemoryHandle:
    """A caller's run handle: the three reads ``RunHandle`` names."""

    def __init__(self, saved: Run) -> None:
        self.run = saved

    def get(self, identity: Any) -> Any:
        return next(cell for cell in self.run.cells if cell.identity.hash() == identity.hash())

    def envelope(self) -> AnalysisEnvelope:
        return AnalysisEnvelope(self.run.cells, self.run.metadata)


class MemoryStore:
    """A caller's store: the methods ``ResultsStore`` names, over a dictionary."""

    def __init__(self) -> None:
        self.runs: dict[tuple[str, str, str], Run] = {}
        self.calls: list[str] = []

    def put(self, saved: Run) -> None:
        self.calls.append("put")
        self.runs[(saved.experiment_id, saved.analysis_spec_hash, saved.run_id)] = saved

    def open_run(
        self, experiment_id: str, analysis_spec_hash: str, run_id: str | None = None
    ) -> Any:
        self.calls.append("open_run")
        matches = [
            saved
            for (experiment, analysis, name), saved in self.runs.items()
            if (experiment, analysis) == (experiment_id, analysis_spec_hash)
            and run_id in (None, name)
        ]
        return MemoryHandle(max(matches, key=lambda saved: saved.committed_at))

    def query(self, experiment_id: str, analysis_spec_hash: str, run_id: str | None = None) -> Any:
        self.calls.append("query")
        return self.open_run(experiment_id, analysis_spec_hash, run_id).envelope().to_arrow()

    def history(self, experiment_id: str, selector: HistorySelector) -> Any:
        raise NotImplementedError


@call(
    "combine.custom_store", "a store written by the caller: the calls run makes and what it returns"
)
def _() -> Any:
    experiment, reader = guarded()
    out: dict[str, Any] = {}
    store = MemoryStore()
    with reader:
        result = run(experiment, reader, results_store=store, run_id="run-1")
        out["calls"] = list(store.calls)
        out["result_run_is_the_handles_run"] = result.run is next(iter(store.runs.values()))
        out["saved"] = read_back(store, result, experiment)
        reference, reference_reader = guarded()
        with reference_reader:
            plain = run(reference, reference_reader, run_id="run-1")
        out["equals_unsaved_result"] = {
            "decisions": result.decisions == plain.decisions,
            "effects": result.effects == plain.effects,
            "run_header": header(result.run) == header(plain.run),
        }

        class Refusing(MemoryStore):
            def put(self, saved: Run) -> None:
                raise RuntimeError("the store is full")

        out["store_that_raises"] = tried(
            lambda: run(experiment, reader, results_store=Refusing(), run_id="run-2")
        )
    return out


@call("combine.saved_equals_unsaved", "saving does not change the returned result, in either store")
def _() -> Any:
    out = {}
    experiment, reader = guarded()
    with reader:
        plain = run(experiment, reader, run_id="run-1")
        for where in STORES:
            with STORES[where]() as (store, _, _):
                saved = run(experiment, reader, results_store=store, run_id="run-1")
                out[where] = {
                    "cells_equal_but_for_clock": [cell.identity for cell in saved.cells]
                    == [cell.identity for cell in plain.cells]
                    and [cell.summary for cell in saved.cells]
                    == [cell.summary for cell in plain.cells],
                    "effects_equal": saved.effects == plain.effects,
                    "decisions_equal": saved.decisions == plain.decisions,
                    "run_header_equal": header(saved.run) == header(plain.run),
                    "pinned_runs_equal": pinned(saved.run) == pinned(plain.run),
                    "pinned_manifest_equal": pinned(saved.run).manifest_hash
                    == pinned(plain.run).manifest_hash,
                    "readout_kept": type(saved.readout()).__name__,
                    "live_rows": list(saved.live_rows),
                }
    return out


# --------------------------------------------------------------------------------------
# Directed cases: behaviours that one call, or none, would otherwise see
# --------------------------------------------------------------------------------------


@call("directed.concurrent_put", "two threads put one run in a Parquet store: one commits")
def _() -> Any:
    from concurrent.futures import ThreadPoolExecutor

    saved = a_run()
    outcomes = []
    with parquet() as (store, stored, _):
        with ThreadPoolExecutor(max_workers=2) as pool:
            for future in [pool.submit(store.put, saved) for _ in range(2)]:
                try:
                    future.result()
                except Exception as error:
                    outcomes.append(refusal(error)["$raised"].get("code", type(error).__name__))
                else:
                    outcomes.append("committed")
        return {
            "outcomes": sorted(outcomes),
            "files": [entry["name"] for entry in stored()],
            "run_equal": store.open_run(saved.experiment_id, saved.analysis_spec_hash).run == saved,
        }


class OtherWriter:
    """A connection on which another writer creates each run table first.

    Everything else is the wrapped connection's. With ``commits=False`` the table creation
    fails and nothing is created.
    """

    def __init__(self, con: Any, *, commits: bool) -> None:
        self._con = con
        self._commits = commits

    def __getattr__(self, name: str) -> Any:
        return getattr(self._con, name)

    def create_table(self, name: str, **options: Any) -> Any:
        if self._commits:
            self._con.create_table(name, **options)
        raise RuntimeError(f"table {name} could not be created")


@call("directed.concurrent_writer", "a warehouse table that appears, or fails, during the save")
def _() -> Any:
    saved = a_run()
    out = {}
    for name, commits in (("another_writer_committed", True), ("creation_failed", False)):
        con = duckdb()
        try:
            store = WarehouseResultsStore(OtherWriter(con, commits=commits), schema="results")
            out[name] = {
                "put": tried(lambda store=store: store.put(saved)),
                "tables": len(con.list_tables(database="results")),
                "reads": tried(
                    lambda con=con: (
                        WarehouseResultsStore(con, schema="results")
                        .open_run(saved.experiment_id, saved.analysis_spec_hash)
                        .run
                        == saved
                    )
                ),
            }
        finally:
            con.disconnect()
    return out


def schema_backend(
    calls: list[Any],
    *,
    name: str = "snowflake",
    listed: Sequence[Sequence[str]] | None = (),
    creates: str | None = "ok",
) -> Any:
    """A stand-in connection that records how a store looks for and creates its schema.

    ``listed`` is what each successive schema listing returns (the last repeats); None leaves
    the connection without a listing. ``creates`` is ``"ok"``, ``"raises"`` or None for a
    connection that cannot create schemas. Table operations stop the save.
    """
    listings = None if listed is None else [list(item) for item in listed] or [[]]

    def stop(*args: Any, **options: Any) -> Any:
        calls.append("list_tables")
        raise RuntimeError("stopped at the first table operation")

    connection = SimpleNamespace(name=name, list_tables=stop, table=stop, create_table=stop)
    if listings is not None:

        def list_databases(catalog: str | None = None) -> list[str]:
            calls.append(["list_databases", catalog])
            listing = listings.pop(0) if len(listings) > 1 else listings[0]
            if listing == ["<raises>"]:
                raise RuntimeError("schema listing failed")
            return listing

        connection.list_databases = list_databases
    if creates is not None:

        def create_database(created: Any, /, *, force: bool = False, **options: Any) -> None:
            quoted = getattr(created, "quoted", None)
            calls.append(
                ["create_database", str(getattr(created, "this", created)), quoted, options]
            )
            if creates == "raises":
                raise RuntimeError("permission denied to create schema")

        connection.create_database = create_database
    return connection


@call("directed.schema_creation", "how a save looks for its schema, creates it, or refuses")
def _() -> Any:
    saved = a_run()
    cases: dict[str, dict[str, Any]] = {
        "listed": {"listed": [["results"]]},
        "created": {"listed": [[]]},
        "creation_denied": {"listed": [[]], "creates": "raises"},
        "created_meanwhile_by_another": {"listed": [[], ["results"]], "creates": "raises"},
        "cannot_create": {"listed": [[]], "creates": None},
        "cannot_list": {"listed": None},
        "cannot_list_or_create": {"listed": None, "creates": None},
        "cannot_list_creation_denied": {"listed": None, "creates": "raises"},
        "listing_fails": {"listed": [["<raises>"]]},
        "listing_fails_creation_denied": {"listed": [["<raises>"]], "creates": "raises"},
        "listing_fails_cannot_create": {"listed": [["<raises>"]], "creates": None},
        "postgres_mixed_case": {"listed": [[]], "name": "postgres", "schema": "Results"},
        "snowflake_mixed_case": {"listed": [[]], "schema": "Results"},
        "in_a_catalog": {"listed": [[]], "schema": "archive.results"},
        "listed_in_a_catalog": {"listed": [["results"]], "schema": "archive.results"},
        "no_schema": {"listed": [[]], "schema": None},
    }
    out = {}
    for name, options in cases.items():
        calls: list[Any] = []
        schema = options.pop("schema", "results")
        store = WarehouseResultsStore(schema_backend(calls, **options), schema=schema)
        first = tried(lambda store=store: store.put(saved))
        before_second = len(calls)
        second = tried(lambda store=store: store.put(saved))
        out[name] = {
            "put": first,
            "calls": list(calls[:before_second]),
            "second_put": second,
            "second_put_calls": list(calls[before_second:]),
        }
    return out


@call("directed.history_without_rosters", "history by pair when a run's metadata names no roster")
def _() -> Any:
    saved = a_run()
    scope = saved.metadata.scope
    bare = replace(
        saved,
        metadata=saved.metadata.model_copy(
            update={"scope": scope.model_copy(update={"by_source": {}})}
        ),
    )
    uncontrolled = replace(
        saved,
        metadata=saved.metadata.model_copy(
            update={
                "scope": scope.model_copy(
                    update={
                        "by_source": {
                            key: source.model_copy(
                                update={
                                    "rosters": tuple(
                                        roster.model_copy(update={"control_group": None})
                                        for roster in source.rosters
                                    )
                                }
                            )
                            for key, source in scope.by_source.items()
                        }
                    }
                )
            }
        ),
    )
    out = {}
    for name, changed in (("no_source_scope", bare), ("roster_without_control", uncontrolled)):
        entry: dict[str, Any] = {
            "manifest_moves": tried(lambda c=changed: c.manifest_hash != saved.manifest_hash)
        }
        for where in STORES:
            with STORES[where]() as (store, _, _):
                entry[where] = {
                    "put": tried(lambda store=store, c=changed: store.put(c)),
                    "any_pair": history_of(store, "frame", saved.cells[0]),
                    "own_pair": history_of(
                        store, "frame", saved.cells[0], contrast=("control", "treatment")
                    ),
                    "joined_string": history_of(
                        store, "frame", saved.cells[0], contrast="control:treatment"
                    ),
                }
        out[name] = entry
    return out


@call(
    "directed.two_analyses",
    "one experiment saved under two plans: latest per analysis, one history",
)
def _() -> Any:
    first = a_run(pair=False)
    second = a_run(
        run_id="run-2", second=2, pair=False, plan=AnalysisPlan(primary="value", alpha=0.01)
    )
    out: dict[str, Any] = {
        "same_experiment": first.experiment_id == second.experiment_id,
        "same_analysis": first.analysis_spec_hash == second.analysis_spec_hash,
        "same_history_coordinates": selector(first.cells[0]) == selector(second.cells[0]),
    }
    for where in STORES:
        with STORES[where]() as (store, stored, _):
            store.put(first)
            store.put(second)
            out[where] = {
                "stored": [entry["name"] for entry in stored()],
                "latest_of_first": tried(
                    lambda store=store: (
                        store.open_run(first.experiment_id, first.analysis_spec_hash).run.run_id
                    )
                ),
                "latest_of_second": tried(
                    lambda store=store: (
                        store.open_run(second.experiment_id, second.analysis_spec_hash).run.run_id
                    )
                ),
                "second_run_under_first_analysis": tried(
                    lambda store=store: store.open_run(
                        first.experiment_id, first.analysis_spec_hash, "run-2"
                    )
                ),
                "history_of_first_cell": history_of(store, "frame", first.cells[0]),
                "history_of_second_cell": history_of(store, "frame", second.cells[0]),
            }
    return out


@call(
    "directed.handle_is_pinned", "a handle opened before its record is overwritten still reads it"
)
def _() -> Any:
    out = {}
    experiment, reader = guarded()
    with reader:
        for where in STORES:
            with STORES[where]() as (store, _, place):
                result = run(experiment, reader, results_store=store, run_id="run-1")
                key = (result.run.experiment_id, result.run.analysis_spec_hash)
                handle = store.open_run(*key, "run-1")
                if where == "parquet":
                    replace_file(next(place.glob("*.parquet")), b"unreadable record")
                else:
                    replace_payloads(place, None, place.list_tables()[0], [b"unreadable record"])
                out[where] = {
                    "store_now": tried(lambda store=store, key=key: store.open_run(*key, "run-1")),
                    "handle_cells_equal": handle.envelope().cells == result.cells,
                    "handle_get": handle.get(result.cells[0].identity) == result.cells[0],
                    "from_handle_decisions_equal": tried(
                        lambda handle=handle, result=result: (
                            RunResult.from_handle(
                                handle, registration=experiment.registration
                            ).decisions
                            == result.decisions
                        )
                    ),
                    "save_again_under_the_id": tried(
                        lambda store=store: run(
                            experiment, reader, results_store=store, run_id="run-1"
                        )
                    ),
                }
    return out


@call("directed.asof_views", "the as-of lift and as-of value views saved with the overall view")
def _() -> Any:
    def build() -> tuple[Any, Any]:
        experiment, reader = panel()
        return experiment.with_views(View.asof(), View.asof(values=True)), reader

    return both_stores(build, then=view_history)


def encouragement() -> tuple[Any, Any]:
    rows = [
        {**row, "clicked": int(row["arm"] == "treatment" and index % 8 != 1)}
        for index, row in enumerate(unit_rows(80))
    ]
    return bind(
        rows,
        design=Encouragement(
            control_group="control",
            uptake=UptakeSpec(fact="clicked"),
            one_sided=True,
            exclusion_restriction=ExclusionRestriction(justification="only through clicks"),
        ),
    )


@call("directed.other_designs", "an encouragement and an observational run saved and reopened")
def _() -> Any:
    def each_history(store: Any, result: RunResult) -> Any:
        return {
            str(index): history_of(store, result.run.experiment_id, cell)
            for index, cell in enumerate(result.cells)
        }

    def observational() -> tuple[Any, Any]:
        return bind(
            unit_rows(80),
            design=Observational(
                control_group="control", adjustment=AdjustmentSet(covariates=("before",))
            ),
        )

    return {
        "encouragement": tried(lambda: both_stores(encouragement, then=each_history)),
        "encouragement_compliance_only": tried(
            lambda: refused_save(*encouragement(), run_id="run-1", estimands=("compliance",))
        ),
        "observational": tried(lambda: both_stores(observational, then=each_history)),
    }


@call("directed.saved_metadata_order", "a run whose metadata records are saved in another order")
def _() -> Any:
    saved = a_run()
    records = saved.metadata.cells
    reordered = replace(saved, metadata=saved.metadata.model_copy(update={"cells": records[::-1]}))
    out: dict[str, Any] = {
        "hash_differs_from_ordered_run": reordered.manifest_hash != saved.manifest_hash
    }
    for where in STORES:
        with STORES[where]() as (store, stored, _):
            out[where] = {
                "put": tried(lambda store=store: store.put(reordered)),
                "stored_hash_equals_put_run": tried(
                    lambda stored=stored: (
                        stored(full=True, clock=True)[0]["manifest"]["manifest_hash"]
                        == reordered.manifest_hash
                    )
                ),
                **lookups(store, reordered),
            }
            # A reopened run keeps the hash it was saved under until its metadata changes.
            store.put(pinned(saved, run_id="run-2", second=2))
            restored = store.open_run(saved.experiment_id, saved.analysis_spec_hash, "run-2").run
            changed = replace(
                restored, metadata=restored.metadata.model_copy(update={"partial": True})
            )
            out[where]["reopened_ordered_run"] = {
                "copy_keeps_hash": replace(restored).manifest_hash == restored.manifest_hash,
                "hash_moves_when_metadata_changes": changed.manifest_hash != restored.manifest_hash,
                "changed_run_saves_and_reopens": tried(
                    lambda changed=changed: _round_trip(pinned(changed, run_id="run-3", second=3))[
                        "parquet"
                    ]["manifest_hash_equal"]
                ),
            }
    return out


@call("directed.refusals_round_trip", "store refusals keep class, code and context through pickle")
def _() -> Any:
    saved = a_run()
    key = (saved.experiment_id, saved.analysis_spec_hash)

    def duplicate() -> Any:
        with parquet() as (store, _, _):
            store.put(saved)
            store.put(saved)

    def unsupported() -> Any:
        with parquet() as (store, _, directory):
            store.put(saved)
            rekey_manifest(next(directory.glob("*.parquet")), to=[b"increment.run_manifest.v3"])
            store.open_run(*key)

    def missing() -> Any:
        with parquet() as (store, _, _):
            store.open_run(*key, "run-1")

    def ambiguous() -> Any:
        with parquet() as (store, _, _):
            store.put(three_arm_run(run_id="run-1", second=1, arms=("control", "t1", "t2")))
            store.history("frame", selector(saved.cells[0]))

    thunks: dict[str, Callable[[], Any]] = {
        "store.run.duplicate": duplicate,
        "store.run.manifest_unsupported": unsupported,
        "store.run.not_found": missing,
        "store.run.timestamp_invalid": lambda: replace(saved, captured_at=datetime(2025, 1, 1)),
        "store.run.empty": lambda: _put_in_parquet(
            replace(
                saved,
                cells=(),
                expected_roster=(),
                cell_scope_hashes=(),
                metadata=None,
                empty_selection_reason="empty_metric_selection",
            )
        ),
        "store.history.contrast_invalid": lambda: HistorySelector("m", "e", "c", "i", "s", ("a",)),  # type: ignore[arg-type]
        "store.history.ambiguous": ambiguous,
        "store.schema_name_too_long": lambda: WarehouseResultsStore(
            SimpleNamespace(name="postgres"), schema="r" * 64
        ),
        "store.run.schema_unavailable": lambda: _put_in_warehouse(saved, "nowhere.results"),
    }
    out = {}
    for name, thunk in thunks.items():
        try:
            thunk()
        except Exception as error:
            entry: dict[str, Any] = {"raised": refusal(error)["$raised"]}
            for copier, copy_of in (
                ("pickle", lambda error=error: pickle.loads(pickle.dumps(error))),
                ("deepcopy", lambda error=error: copy.deepcopy(error)),
            ):
                try:
                    copied = copy_of()
                except Exception as failure:
                    entry[copier] = refusal(failure)
                else:
                    entry[copier] = {
                        "same_class": type(copied) is type(error),
                        "same_code": getattr(copied, "code", None) == getattr(error, "code", None),
                        "same_context": dict(getattr(copied, "context", {}))
                        == dict(getattr(error, "context", {})),
                        "same_text": str(copied) == str(error),
                    }
            out[name] = entry
        else:
            out[name] = "accepted"
    return out


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
