"""Snapshot of the public behaviour of experiment specifications in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as
``pilot/cases/specification_old.json.xz``; a path ending in ``.xz`` is written and read
compressed. The feature: an ``Experiment`` written down as one object (``SourceReference``,
``View``, ``Experiment.with_views``), saved and reopened (``to_json``, ``from_json``, pickle),
and checked before any data is read (``runnable``, ``Runnable``). Recording, comparing and
the command line are shared with the other reference scripts: ``_record.py`` beside this file.

    python specification_old.py write <path.json>   record every call's public output
    python specification_old.py compare <path>      recompute and print every difference; exit 1 if any
    python specification_old.py list                print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

Only public entry points are imported: ``increment``, ``increment.artifacts``,
``increment.estimators``, ``increment.evidence``, ``increment.kernel.contracts``,
``increment.kernel.schema``, ``increment.store`` and ``increment.workflows``.
Inputs are literal; nothing touches the network, a clock or a file outside a temporary
directory. The warehouse paths run on an in-memory DuckDB connection, as the guides' own
examples do.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import copy
import dataclasses
import datetime as dt
import json
import pickle
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import ibis
import pandas as pd
import polars as pl
import pyarrow as pa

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
    Runnable,
    RunResult,
    SourceReference,
    UptakeSpec,
    View,
    Winsorization,
    from_definitions,
    from_frame,
    from_moments,
    from_switchback_frame,
    from_unit_day_artifact,
    run,
    runnable,
)
from increment.artifacts import (
    SourceSnapshotEvidence,
    WarehouseArtifactStore,
    artifact_context,
    publish_unit_day_artifact,
    unit_day_artifact_extension_catalog,
)
from increment.estimators import (
    BernoulliWindowOrder,
    IndependentBernoulliOrder,
    Normal,
    RelativeLiftPrior,
    SwitchbackAssignment,
    SwitchbackWindow,
)
from increment.evidence import BreakoutIdentity
from increment.kernel import resolve
from increment.kernel.contracts import ImplementationRef, Registration
from increment.kernel.schema import CatalogSchemaCatalog, load_schema_catalog, write_schema_catalog
from increment.store import ParquetResultsStore
from increment.workflows import capture_sequential, export_moments, metrics

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()

C, T = "control", "treatment"
DAY = dt.date(2025, 1, 1)


# --------------------------------------------------------------------------------------
# What a user reads from a declaration, a preflight and a run
# --------------------------------------------------------------------------------------


def identity(experiment: Any) -> dict[str, Any]:
    """The three identities of a declaration."""
    return {
        "hash": attempt(experiment.hash),
        "analysis_spec_hash": attempt(lambda: experiment.analysis_spec_hash),
        "execution_identity_hash": attempt(lambda: experiment.execution_identity_hash),
    }


def declared(experiment: Any) -> dict[str, Any]:
    """The whole declaration as a user can read it without a reader."""
    return {
        **identity(experiment),
        "json": attempt(experiment.to_json),
        "repr": attempt(lambda: repr(experiment)),
        "provides": attempt(lambda: sorted(experiment.provides())),
        "version_recorded": attempt(lambda: experiment.package_version),
    }


def brief(experiment: Any) -> dict[str, Any]:
    """A declaration's identities, sources and views, without its whole payload."""
    return {
        **identity(experiment),
        "repr": attempt(lambda: repr(experiment)),
        "sources": attempt(
            lambda: [
                {
                    "name": source.name,
                    "uri": source.uri,
                    "expected_digest": source.expected_digest,
                    "schema": source.schema,
                    "kind": None if source.capabilities is None else source.capabilities.kind,
                    "declaration_version": source.declaration_version,
                }
                for source in experiment.source_refs
            ]
        ),
        "views": attempt(lambda: [view.canonical_payload() for view in experiment.views]),
        "view_hashes": attempt(lambda: [view.hash() for view in experiment.views]),
        "operations": attempt(lambda: dict(experiment.operations)),
    }


def round_trip(experiment: Any) -> dict[str, Any]:
    """Save to JSON, reopen, and compare every identity with the original."""

    def body() -> dict[str, Any]:
        saved = experiment.to_json()
        restored = Experiment.from_json(saved)
        return {
            "equal": restored == experiment,
            "python_hash_equal": hash(restored) == hash(experiment),
            "json_equal": restored.to_json() == saved,
            "bytes_reopen_equal": Experiment.from_json(saved.encode("utf-8")) == restored,
            "hash_equal": restored.hash() == experiment.hash(),
            "analysis_spec_hash_equal": restored.analysis_spec_hash
            == experiment.analysis_spec_hash,
            "execution_identity_hash_equal": restored.execution_identity_hash
            == experiment.execution_identity_hash,
            "runnable_equal": all(
                runnable(restored, name) == runnable(experiment, name)
                for name in experiment.metrics
            ),
        }

    return attempt(body)


def status(entry: Any) -> dict[str, Any]:
    """One ``Runnable`` as its three fields; each refusal as its class, code and context."""
    return {
        "static_refusals": [raised(error) for error in entry.static_refusals],
        "deferred_checks": list(entry.deferred_checks),
        "unknown": list(entry.unknown),
    }


def preflight(experiment: Any, metric: Any, *, only: Sequence[str] | None = None) -> Any:
    """``runnable(experiment, metric)``: the estimators in order, and each one's status."""

    def body() -> dict[str, Any]:
        table = runnable(experiment, metric)
        chosen = [name for name in table if only is None or name in only]
        return {"$estimators": list(table), **{name: status(table[name]) for name in chosen}}

    return attempt(body)


def codes(experiment: Any, metric: Any) -> Any:
    """``runnable`` reduced to each estimator's refusal codes and unknowns."""

    def body() -> dict[str, Any]:
        return {
            name: {
                "codes": [error.code for error in entry.static_refusals],
                "unknown": list(entry.unknown),
                "deferred": len(entry.deferred_checks),
            }
            for name, entry in runnable(experiment, metric).items()
        }

    return attempt(body)


def with_options(experiment: Any, **options: Any) -> Any:
    """The declaration with saved request options."""
    return dataclasses.replace(experiment, request_options=options)


def reading(
    experiment: Any,
    reader: Any,
    *,
    backend: str = "polars",
    cells: bool = False,
    **options: Any,
) -> dict[str, Any]:
    """Run and record each view's readout, the decisions and the identities the run carries."""
    out: dict[str, Any] = {}
    try:
        result = run(experiment, reader, **options)
    except Exception as error:
        return {"run": {"$raised": raised(error)}}
    selected = options.get("views") or experiment.views
    hashes = [view.hash() for view in experiment.views]
    out["identity"] = attempt(
        lambda: {
            "experiment_id": result.run.experiment_id,
            "analysis_spec_hash": result.run.analysis_spec_hash,
            "execution_identity_hash": result.run.execution_identity_hash,
            "registration_hash": result.run.registration_hash,
            "expected_roster": len(result.run.expected_roster),
        }
    )
    for view in selected:
        label = f"view{hashes.index(view.hash())}.{view.view}{'.values' if view.values else ''}"
        out[label] = attempt(lambda v=view: result.readout(v).to_frame(backend=backend))
    out["decisions"] = attempt(lambda: result.decisions)
    if cells:
        out["cells"] = attempt(lambda: result.cells)
        out["effects"] = attempt(lambda: result.effects)
    return out


def alike(left: Any, right: Any) -> dict[str, bool]:
    """How far two runs agree. ``cells`` leaves out only each run's own random id."""
    ours, theirs = essentials(left), essentials(right)

    def text(row: Any) -> str:
        return json.dumps(row, sort_keys=True)

    return {
        "cells": norm(left.cells) == norm(right.cells),
        "decisions": norm(left.decisions) == norm(right.decisions),
        "analysis_spec_hash": left.run.analysis_spec_hash == right.run.analysis_spec_hash,
        "rows": ours == theirs,
        "rows_in_any_order": sorted(ours, key=text) == sorted(theirs, key=text),
    }


def refusal(thunk: Callable[[], Any]) -> Any:
    """What a request expected to refuse does: its refusal, or ``accepted``."""

    def body() -> str:
        thunk()
        return "accepted"

    return attempt(body)


# --------------------------------------------------------------------------------------
# Inputs: one set of per-unit data, shaped for each way data comes in
# --------------------------------------------------------------------------------------

N = 64


def unit_rows(n: int = N) -> list[dict[str, Any]]:
    """One row per unit: the data every entry point reads.

    The outcome columns are multiples of 1/2 over 32 units an arm, with means that are binary
    fractions, so every centered sum is exact whatever order the rows are added in. Today's
    warehouse and moments paths otherwise differ in the last digit from one run to the next.
    """
    return [
        {
            "user_id": f"u{index:02d}",
            "variant": C if index < n // 2 else T,
            "revenue": float(1 + index % 8) + (0.5 if index >= n // 2 and index % 2 else 0.0),
            "visits": 1 + index % 4,
            "converted": index % 4 == 0,
            "country": ("US", "GB")[index % 2],
            "tier": ("free", "paid", "team")[index % 3],
            "pre_revenue": float(2 + index % 5),
            "pre_visits": 1 + index % 4,
            "took_up": index >= n // 2 and index % 4 != 0,
            "store": f"{'c' if index < n // 2 else 't'}{index % 5}",
        }
        for index in range(n)
    ]


def panel_rows(n: int = N) -> list[dict[str, Any]]:
    """The same units as one row per unit and day; every unit is exposed on the only day."""
    return [{**row, "event_day": DAY} for row in unit_rows(n)]


MEAN = MetricSpec(name="revenue", type="mean")
RATIO = MetricSpec(
    name="revenue_per_visit", type="ratio", numerator="revenue", denominator="visits"
)
CONVERSION = MetricSpec(name="converted", type="conversion")
KINDS = [MEAN, RATIO, CONVERSION]
KIND_NAMES = tuple(spec.name for spec in KINDS)


def summary(frame: Any = None, **binding: Any) -> tuple[Any, Any]:
    """``from_frame(shape="summary")`` over the shared units."""
    options = {"unit": "user_id", "group": "variant", "control": C, "metrics": KINDS, **binding}
    if options.get("design") is not None:
        options.pop("control")
    return from_frame(
        pl.DataFrame(unit_rows()) if frame is None else frame, shape="summary", **options
    )


def panel(frame: Any = None, **binding: Any) -> tuple[Any, Any]:
    """``from_frame(shape="panel")`` over the shared units."""
    options = {
        "unit": "user_id",
        "group": "variant",
        "date": "event_day",
        "exposure_date": "event_day",
        "control": C,
        "metrics": KINDS,
        **binding,
    }
    if options.get("design") is not None:
        options.pop("control")
    return from_frame(
        pl.DataFrame(panel_rows()) if frame is None else frame, shape="panel", **options
    )


ROLES = AnalysisPlan(primary="revenue", secondaries=["revenue_per_visit", "converted"])

DEFINITIONS = """\
dialect: duckdb
fact_sources:
  - name: demo_events
    sql: SELECT * FROM demo_events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - {name: page_view, column: null}
      - {name: visit, column: null}
      - {name: signup, column: null}
      - {name: purchase, column: revenue}
    properties:
      - {name: country, column: country, dtype: string, as_of: static}
exposures:
  - {name: enrolled, fact: page_view}
metrics:
  - {name: revenue, type: mean, entity: user_id, fact: purchase, aggregation: sum, window_days: 1}
  - name: revenue_per_visit
    type: ratio
    entity: user_id
    numerator: {fact: purchase, aggregation: sum, window_days: 1}
    denominator: {fact: visit, aggregation: count, window_days: 1}
  - {name: converted, type: conversion, entity: user_id, fact: signup, window_days: 1}
  - {name: purchases, type: mean, entity: user_id, fact: purchase, aggregation: count, window_days: 1}
experiments:
  - name: demo
    exposure: enrolled
    unit: user_id
    start: 2025-01-01
    end: 2025-01-01
    observation_end: 2025-01-02
    control_group: control
    plan: {primary: revenue, secondaries: [revenue_per_visit, converted]}
    breakouts:
      - {property: country, source: demo_events}
"""


def event_rows(n: int = N) -> list[dict[str, Any]]:
    """The shared units as warehouse events: an exposure, visits, a purchase, perhaps a signup."""
    rows = []
    for row in unit_rows(n):
        kinds = [
            "page_view",
            *["visit"] * row["visits"],
            "purchase",
            *["signup"] * row["converted"],
        ]
        for minute, kind in enumerate(kinds):
            rows.append(
                {
                    "user_id": row["user_id"],
                    "group_id": row["variant"],
                    "experiment_id": "demo",
                    "ts": dt.datetime(2025, 1, 1, 12, minute),
                    "event": kind,
                    "revenue": row["revenue"] if kind == "purchase" else None,
                    "country": row["country"],
                }
            )
    return rows


def warehouse(rows: Sequence[Mapping[str, Any]] | None = None) -> Any:
    """An in-memory DuckDB connection holding the events table.

    One thread: with several, DuckDB adds floating-point aggregates in an order that varies
    between runs, and the last digit of a moment with it.
    """
    con = ibis.duckdb.connect()
    con.raw_sql("SET threads = 1")
    con.create_table(
        "demo_events", pa.Table.from_pylist(list(event_rows() if rows is None else rows))
    )
    return con


def write_definitions(root: Path, text: str = DEFINITIONS, name: str = "demo.yaml") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(text, encoding="utf-8")
    return root


def definitions(root: Path, con: Any = None, text: str = DEFINITIONS, **options: Any) -> Any:
    """``from_definitions`` on the definitions written under ``root``."""
    path = write_definitions(root, text)
    return from_definitions(path, warehouse() if con is None else con, **options)


def switchback_rows() -> list[dict[str, Any]]:
    return [
        {
            "unit": f"s{unit}",
            "cycle": cycle,
            "period": period,
            "step": 0,
            "group": (C, T)[(period + (unit + cycle) % 2) % 2],
            "revenue": 10.0 + unit + cycle + period + (unit * 7 + cycle * 3 + period) % 5,
            "visits": 2 + (unit + cycle + period) % 3,
            "converted": (unit + cycle * 2 + period) % 3 == 0,
        }
        for unit in range(4)
        for cycle in range(6)
        for period in range(2)
    ]


def switchback(rows: Any = None, **binding: Any) -> tuple[Any, Any]:
    """``from_switchback_frame`` over a small two-period schedule."""
    options = {
        "unit": "unit",
        "cycle": "cycle",
        "period": "period",
        "step": "step",
        "group": "group",
        "metrics": KINDS,
        "identification": Randomized(control_group=C, allocation={C: 0.5, T: 0.5}),
        "assignment": SwitchbackAssignment(
            sequence=IndependentBernoulliOrder(probability_ct=0.5),
            window=SwitchbackWindow(
                washout_steps=0, observation_steps=1, carryover_order=0, burnout_steps=0
            ),
        ),
        **binding,
    }
    return from_switchback_frame(
        pl.DataFrame(switchback_rows() if rows is None else rows), **options
    )


class Paths:
    """Every way data comes in, over the shared units; a context manager over its resources.

    The artifact and the moments are published from the definitions reader, as a user would.
    """

    NAMES = ("summary", "panel", "switchback", "definitions", "artifact", "moments")

    def __init__(
        self,
        names: Sequence[str] = NAMES,
        *,
        definitions_text: str = DEFINITIONS,
        definitions_options: Mapping[str, Any] | None = None,
        every_extension: bool = False,
    ) -> None:
        self.names = tuple(names)
        self.text = definitions_text
        self.options = {"experiment_name": "demo", **dict(definitions_options or {})}
        self.every_extension = every_extension
        self.pairs: dict[str, Any] = {}

    def __enter__(self) -> Paths:
        self._directory = TemporaryDirectory()
        root = Path(self._directory.name)
        build: dict[str, Callable[[], Any]] = {
            "summary": lambda: summary(plan=ROLES, breakouts=["country"]),
            "panel": lambda: panel(plan=ROLES, breakouts=["country"]),
            "switchback": switchback,
        }
        for name in self.names:
            if name in build:
                self.pairs[name] = attempt_pair(build[name])
        if {"definitions", "artifact", "moments"} & set(self.names):
            self.con = warehouse()
            pair = attempt_pair(
                lambda: definitions(root / "definitions", self.con, self.text, **self.options)
            )
            if "definitions" in self.names:
                self.pairs["definitions"] = pair
            if "artifact" in self.names:
                self.pairs["artifact"] = attempt_pair(lambda: self._artifact(*pair))
            if "moments" in self.names:
                self.pairs["moments"] = attempt_pair(lambda: self._moments(root, *pair))
        return self

    def _artifact(self, experiment: Any, reader: Any) -> Any:
        store = WarehouseArtifactStore(self.con, schema_name="artifacts")
        context = artifact_context(experiment, reader)
        extensions = (
            [entry.request for entry in unit_day_artifact_extension_catalog(context)]
            if self.every_extension
            else ()
        )
        reference = publish_unit_day_artifact(experiment, reader, store, extensions=extensions)
        return from_unit_day_artifact(store, reference, expected_context=context)

    def _moments(self, root: Path, experiment: Any, reader: Any) -> Any:
        export_moments(experiment, reader, root / "moments.parquet")
        rows = pl.read_parquet(root / "moments.parquet").to_dicts()
        return from_moments(rows, metrics=KINDS, control=C, experiment_id="demo", plan=ROLES)

    def __exit__(self, *exc: object) -> None:
        for pair in self.pairs.values():
            if isinstance(pair, tuple):
                pair[1].close()
        self._directory.cleanup()

    def each(self, body: Callable[[Any, Any], Any]) -> dict[str, Any]:
        """``body(experiment, reader)`` on every path that built; a path that did not, its error."""
        out = {}
        for name, pair in self.pairs.items():
            recorded = attempt(lambda p=pair: body(*p)) if isinstance(pair, tuple) else pair
            out[name] = publication_free(recorded) if name == "artifact" else recorded
        return out


_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_PUBLICATION_DIGESTS = frozenset({"source_snapshot_id", "family_id", "identity_hash"})
_DIGEST_ORDERED = frozenset({"families", "members", "retained_family"})


def publication_free(value: Any) -> Any:
    """Recorded artifact output without what each new publication changes.

    Publishing draws random generation ids; a run's snapshot, family and cell digests are
    derived from them, and families are listed in the order of those digests. They are
    listed here by their content. The declaration and its identities contain none of this.
    """
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key in _PUBLICATION_DIGESTS and isinstance(item, str):
                out[key] = "<varies with the publication>"
                continue
            out[_UUID.sub("<uuid>", key)] = clean = publication_free(item)
            if key in _DIGEST_ORDERED:
                rows = clean.get("$json") if isinstance(clean, dict) else clean
                if isinstance(rows, list):
                    rows.sort(key=lambda row: json.dumps(row, sort_keys=True))
        return out
    if isinstance(value, list):
        return [publication_free(item) for item in value]
    if isinstance(value, str):
        return _UUID.sub("<uuid>", value)
    return value


def attempt_pair(build: Callable[[], Any]) -> Any:
    """A builder's ``(experiment, reader)``, or the recorded error it raised."""
    try:
        return build()
    except Exception as error:
        return {"$raised": raised(error)}


# The guide's own frames (docs/guides/experiment-specifications.md).


def guide_units() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": range(40),
            "variant": ["control"] * 20 + ["treatment"] * 20,
            "revenue": [float(1 + index % 7) for index in range(40)],
        }
    )


def guide_summary() -> tuple[Any, Any]:
    return from_frame(
        guide_units(),
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics={"revenue": "mean"},
    )


def guide_panel() -> tuple[Any, Any]:
    frame = pd.DataFrame(
        {
            "user_id": range(40),
            "variant": ["control"] * 20 + ["treatment"] * 20,
            "event_day": [pd.Timestamp("2025-01-01")] * 40,
            "revenue": [float(1 + index % 7) for index in range(40)],
        }
    )
    return from_frame(
        frame,
        shape="panel",
        unit="user_id",
        group="variant",
        date="event_day",
        exposure_date="event_day",
        control="control",
        metrics={"revenue": "mean"},
    )


def guide_segments() -> tuple[Any, Any]:
    units = pd.DataFrame(
        {
            "unit": range(80),
            "arm": ["control"] * 40 + ["treatment"] * 40,
            "country": ["US", "GB"] * 40,
            "revenue": [10.0 + index % 7 for index in range(80)],
            "latency": [100.0 + index % 5 for index in range(80)],
        }
    )
    return from_frame(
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


# --------------------------------------------------------------------------------------
# Documented examples (docs/guides/experiment-specifications.md)
# --------------------------------------------------------------------------------------


@call("guide.build_save_run", "guide: from_frame, to_json, from_json, run the restored experiment")
def guide_build_save_run():
    experiment, reader = guide_summary()
    saved = experiment.to_json()
    restored = Experiment.from_json(saved)
    return {
        "declared": declared(experiment),
        "round_trip": round_trip(experiment),
        "restored": reading(restored, reader, backend="pandas", cells=True),
        "original": reading(experiment, reader, backend="pandas"),
    }


@call("guide.add_views", "guide: with_views(daily, daily values); one capture; run(views=(daily,))")
def guide_add_views():
    experiment, reader = guide_panel()
    total = View.overall()
    daily = View.daily()
    daily_values = View.daily(values=True)
    built = brief(experiment)
    experiment = experiment.with_views(daily, daily_values)
    return {
        "built": built,
        "builder_declared_total": experiment.views[0] == total,
        "declared": declared(experiment),
        "round_trip": round_trip(experiment),
        "combined": reading(experiment, reader, backend="pandas"),
        "only_daily": reading(experiment, reader, backend="pandas", views=(daily,)),
        "already_declared": refusal(lambda: experiment.with_views(daily)),
    }


@call(
    "guide.save_and_reopen", "guide: results_store=, open_run, RunResult.from_handle(registration=)"
)
def guide_save_and_reopen():
    experiment, reader = guide_panel()
    experiment = experiment.with_views(View.daily(), View.daily(values=True))
    with TemporaryDirectory() as directory:
        store = ParquetResultsStore(directory)
        saved = run(experiment, reader, results_store=store)
        handle = store.open_run(
            saved.run.experiment_id, saved.run.analysis_spec_hash, saved.run.run_id
        )
        reopened = RunResult.from_handle(handle, registration=experiment.registration)
        other, _ = guide_segments()
        return {
            "cells_equal": reopened.cells == saved.cells,
            "decisions_equal": reopened.decisions == saved.decisions,
            "saved_live_rows": attempt(lambda: [row is None for row in saved.live_rows]),
            "reopened_live_rows": attempt(lambda: [row is None for row in reopened.live_rows]),
            "reopened_decisions": attempt(lambda: reopened.decisions),
            "registration": attempt(lambda: experiment.registration),
            "other_registration": refusal(
                lambda: RunResult.from_handle(handle, registration=other.registration)
            ),
            "empty_run_id": refusal(
                lambda: run(experiment, reader, results_store=store, run_id="")
            ),
            "named_run_id": attempt(
                lambda: (
                    run(experiment, reader, results_store=store, run_id="named").run.run_id
                    == "named"
                )
            ),
        }


@call(
    "guide.selected_segments",
    "guide: View.breakout(metrics=) beside the overall view, saved and reopened",
)
def guide_selected_segments():
    experiment, reader = guide_segments()
    revenue = next(metric for metric in metrics(experiment, reader) if metric.name == "revenue")
    segments = View.breakout((BreakoutIdentity("country", source=None),), metrics=(revenue,))
    built = experiment
    experiment = experiment.with_views(segments)
    out: dict[str, Any] = {"declared": declared(experiment), "round_trip": round_trip(experiment)}
    with reader, TemporaryDirectory() as directory:
        store = ParquetResultsStore(directory)
        result = run(experiment, reader, results_store=store)
        handle = store.open_run(
            result.run.experiment_id, result.run.analysis_spec_hash, result.run.run_id
        )
        restored = RunResult.from_handle(handle, registration=experiment.registration)
        out["decisions_equal"] = restored.decisions == result.decisions
        out["cells_equal"] = restored.cells == result.cells
        out["run"] = reading(experiment, reader)
        only = dataclasses.replace(built, views=(segments,))
        out["breakout_without_overall_saved"] = refusal(
            lambda: run(only, reader, results_store=store)
        )
        out["breakout_without_overall_unsaved"] = reading(only, reader)
        out["global_metric_selection_saved"] = refusal(
            lambda: run(experiment, reader, results_store=store, metrics=["revenue"])
        )
        out["empty_metrics_keeps_all"] = attempt(
            lambda: (
                View.breakout((BreakoutIdentity("country", source=None),), metrics=())
                == View.breakout((BreakoutIdentity("country", source=None),))
            )
        )
    return out


@call(
    "guide.check_before_reading", "guide: runnable(experiment, 'revenue')['randomized.unadjusted']"
)
def guide_check_before_reading():
    experiment, _ = guide_panel()
    experiment = experiment.with_views(View.daily(), View.daily(values=True))
    entry = runnable(experiment, "revenue")["randomized.unadjusted"]
    return {
        "cannot_run": [error.code for error in entry.static_refusals],
        "not_established_offline": entry.unknown,
        "deferred_until_execution": entry.deferred_checks,
        "is_runnable": isinstance(entry, Runnable),
        "all": preflight(experiment, "revenue"),
    }


# --------------------------------------------------------------------------------------
# View: constructors, options, refusals and identity
# --------------------------------------------------------------------------------------

COUNTRY = BreakoutIdentity("country", source=None)
PLAN = BreakoutIdentity("plan", source=None)
D1, D2, D3 = DAY, dt.date(2025, 1, 2), dt.date(2025, 1, 3)


def seen(view: Any) -> dict[str, Any]:
    """A view as its fields, its saved payload and its identity."""
    return {"fields": view, "payload": view.canonical_payload(), "hash": view.hash()}


def views_of(table: Mapping[str, Callable[[], Any]]) -> dict[str, Any]:
    return {name: attempt(lambda make=make: seen(make())) for name, make in table.items()}


@call("view.constructors", "each View constructor with its defaults: fields, payload, hash")
def view_constructors():
    return views_of(
        {
            "overall": View.overall,
            "daily": View.daily,
            "asof": View.asof,
            "breakout": lambda: View.breakout((COUNTRY,)),
            "breakout_empty_segment": lambda: View.breakout(()),
            "switchback": View.switchback,
        }
    )


@call(
    "view.population", "population='assigned'|'triggered' on each constructor, and a value outside"
)
def view_population():
    out = {}
    for population in ("assigned", "triggered", "exposed"):
        out[population] = views_of(
            {
                "overall": lambda p=population: View.overall(population=p),
                "daily": lambda p=population: View.daily(population=p),
                "asof": lambda p=population: View.asof(population=p),
                "breakout": lambda p=population: View.breakout((COUNTRY,), population=p),
            }
        )
    return out


@call("view.values", "values=True on daily and as-of; refused on overall, breakout and switchback")
def view_values():
    return views_of(
        {
            "daily_values": lambda: View.daily(values=True),
            "daily_lift": lambda: View.daily(values=False),
            "asof_values": lambda: View.asof(values=True),
            "asof_lift": lambda: View.asof(values=False),
            "overall_values": lambda: View(view="run", values=True),
            "breakout_values": lambda: View(view="breakout", segment=(COUNTRY,), values=True),
            "switchback_values": lambda: View(view="switchback", values=True),
            "overall_values_false": lambda: View(view="run", values=False),
        }
    )


@call(
    "view.time_options",
    "through_day, day_domain, time_basis and completion_policy on daily and as-of",
)
def view_time_options():
    return views_of(
        {
            "daily_through_day": lambda: View.daily(through_day=D2),
            "asof_through_day": lambda: View.asof(through_day=D2),
            "daily_day_domain": lambda: View.daily(day_domain=(D1, D2, D3)),
            "asof_day_domain": lambda: View.asof(day_domain=(D1,)),
            "day_domain_unsorted": lambda: View.daily(day_domain=(D2, D1)),
            "day_domain_duplicate": lambda: View.daily(day_domain=(D1, D1)),
            "day_domain_list": lambda: View.daily(day_domain=[D1, D2]),
            "day_domain_strings": lambda: View.daily(day_domain=("2025-01-01", "2025-01-02")),
            "through_day_string": lambda: View.daily(through_day="2025-01-02"),
            "through_day_datetime": lambda: View.daily(through_day=dt.datetime(2025, 1, 2, 0, 0)),
            "through_day_datetime_with_time": lambda: View.daily(
                through_day=dt.datetime(2025, 1, 2, 9, 30)
            ),
            "through_day_number": lambda: View.daily(through_day=3),
            "daily_calendar": lambda: View.daily(time_basis="calendar"),
            "daily_cohort": lambda: View.daily(time_basis="cohort"),
            "asof_cohort": lambda: View.asof(time_basis="cohort"),
            "time_basis_outside": lambda: View.daily(time_basis="rolling"),
            "asof_completion_policy": lambda: View.asof(completion_policy=True),
            "asof_completion_policy_false": lambda: View.asof(completion_policy=False),
            "daily_completion_policy": lambda: View(view="daily", completion_policy=True),
            "overall_completion_policy": lambda: View(view="run", completion_policy=True),
            "overall_through_day": lambda: View(view="run", through_day=D1),
            "overall_day_domain": lambda: View(view="run", day_domain=(D1,)),
            "breakout_through_day": lambda: View(view="breakout", through_day=D1),
            "switchback_day_domain": lambda: View(view="switchback", day_domain=(D1,)),
            "overall_cohort": lambda: View(view="run", time_basis="cohort"),
        }
    )


@call(
    "view.segment",
    "segment forms: identities, one identity, a mapping, None, two properties, a source",
)
def view_segment():
    events = BreakoutIdentity("country", source="events")
    return views_of(
        {
            "breakout_one": lambda: View.breakout((COUNTRY,)),
            "breakout_two_properties": lambda: View.breakout((COUNTRY, PLAN)),
            "breakout_order_reversed": lambda: View.breakout((PLAN, COUNTRY)),
            "breakout_duplicate": lambda: View.breakout((COUNTRY, COUNTRY)),
            "breakout_sourced": lambda: View.breakout((events,)),
            "breakout_same_property_two_sources": lambda: View.breakout((COUNTRY, events)),
            "breakout_bare_identity": lambda: View.breakout(COUNTRY),
            "breakout_mapping": lambda: View.breakout({"property": "country", "source": None}),
            "breakout_none": lambda: View.breakout(None),
            "breakout_string": lambda: View.breakout("country"),
            "breakout_strings": lambda: View.breakout(("country",)),
            "daily_segment": lambda: View.daily(segment=(COUNTRY,)),
            "asof_segment": lambda: View.asof(segment=(COUNTRY,)),
            "daily_two_properties": lambda: View.daily(segment=(COUNTRY, PLAN)),
            "asof_two_properties": lambda: View.asof(segment=(COUNTRY, PLAN)),
            "daily_same_property_two_sources": lambda: View.daily(segment=(COUNTRY, events)),
            "overall_segment": lambda: View(view="run", segment=(COUNTRY,)),
            "switchback_segment": lambda: View(view="switchback", segment=(COUNTRY,)),
        }
    )


def frame_metric(name: str = "revenue") -> Any:
    """A declared metric object, as ``workflows.metrics`` returns it."""
    experiment, reader = summary()
    return next(metric for metric in metrics(experiment, reader) if metric.name == name)


@call(
    "view.metrics", "metrics= on breakout and switchback views; refused on overall, daily and as-of"
)
def view_metrics():
    revenue, ratio = frame_metric("revenue"), frame_metric("revenue_per_visit")
    return views_of(
        {
            "breakout_one_metric": lambda: View.breakout((COUNTRY,), metrics=(revenue,)),
            "breakout_two_metrics": lambda: View.breakout((COUNTRY,), metrics=(revenue, ratio)),
            "breakout_two_metrics_reversed": lambda: View.breakout(
                (COUNTRY,), metrics=(ratio, revenue)
            ),
            "breakout_empty_metrics": lambda: View.breakout((COUNTRY,), metrics=()),
            "breakout_metric_payload": lambda: View.breakout(
                (COUNTRY,), metrics=(revenue.model_dump(mode="json"),)
            ),
            "breakout_metric_name": lambda: View.breakout((COUNTRY,), metrics=("revenue",)),
            "switchback_one_metric": lambda: View.switchback(metrics=(revenue,)),
            "overall_metrics": lambda: View(view="run", metrics=(revenue,)),
            "daily_metrics": lambda: View(view="daily", metrics=(revenue,)),
            "asof_metrics": lambda: View(view="asof", metrics=(revenue,)),
        }
    )


@call("view.direct", "View(view=, grain=): the derived grain, mismatched grains and unknown names")
def view_direct():
    return views_of(
        {
            "run": lambda: View(view="run"),
            "daily": lambda: View(view="daily"),
            "asof": lambda: View(view="asof"),
            "breakout": lambda: View(view="breakout"),
            "switchback": lambda: View(view="switchback"),
            "run_total": lambda: View(view="run", grain="total"),
            "run_daily_grain": lambda: View(view="run", grain="daily"),
            "daily_total_grain": lambda: View(view="daily", grain="total"),
            "daily_asof_grain": lambda: View(view="daily", grain="asof"),
            "asof_daily_grain": lambda: View(view="asof", grain="daily"),
            "breakout_daily_grain": lambda: View(view="breakout", grain="daily"),
            "switchback_asof_grain": lambda: View(view="switchback", grain="asof"),
            "unknown_view": lambda: View(view="overall"),
            "unknown_grain": lambda: View(view="run", grain="weekly"),
            "no_view": lambda: View(),
            "unknown_field": lambda: View(view="run", horizon=3),
            "positional": lambda: View("run"),
        }
    )


@call("view.identity", "equality, hashing, immutability and payload round trips of views")
def view_identity():
    daily, values = View.daily(), View.daily(values=True)
    revenue = frame_metric("revenue")
    selected = View.breakout((COUNTRY,), metrics=(revenue,))
    table = {
        "overall": View.overall(),
        "triggered": View.overall(population="triggered"),
        "daily": daily,
        "daily_values": values,
        "asof_complete": View.asof(completion_policy=True, through_day=D2, day_domain=(D1, D2)),
        "breakout_selected": selected,
        "switchback": View.switchback(),
    }

    def assign() -> None:
        daily.values = True

    return {
        "round_trip": {
            name: attempt(
                lambda v=view: {
                    "equal": View.from_payload(v.canonical_payload()) == v,
                    "hash_equal": View.from_payload(v.canonical_payload()).hash() == v.hash(),
                    "json_equal": View.from_payload(json.loads(json.dumps(v.canonical_payload())))
                    == v,
                    "pickle_equal": pickle.loads(pickle.dumps(v)) == v,
                    "deepcopy_equal": copy.deepcopy(v) == v,
                }
            )
            for name, view in table.items()
        },
        "distinct_hashes": len({view.hash() for view in table.values()}) == len(table),
        "values_false_is_default": View.daily(values=False).hash() == daily.hash(),
        "values_changes_hash": values.hash() != daily.hash(),
        "values_changes_equality": values != daily,
        "constructor_equals_direct": View.overall() == View(view="run"),
        "explicit_grain_equal": View(view="daily", grain="daily") == daily,
        "python_hashable": attempt(lambda: len({daily, View.daily(), values})),
        "assignment": refusal(assign),
        "model_copy_values": attempt(lambda: seen(daily.model_copy(update={"values": True}))),
        "payload_without_grain": attempt(lambda: seen(View.from_payload({"view": "asof"}))),
        "payload_with_values": attempt(
            lambda: seen(View.from_payload({"view": "daily", "values": True}))
        ),
        "payload_wrong_grain": attempt(
            lambda: seen(View.from_payload({"view": "daily", "grain": "total"}))
        ),
        "payload_unknown_key": attempt(
            lambda: seen(View.from_payload({"view": "run", "horizon": 3}))
        ),
        "payload_empty": attempt(lambda: seen(View.from_payload({}))),
        "payload_segment_mapping": attempt(
            lambda: seen(
                View.from_payload(
                    {"view": "breakout", "segment": [{"property": "country", "source": "events"}]}
                )
            )
        ),
        "payload_not_a_mapping": attempt(lambda: seen(View.from_payload([("view", "run")]))),
    }


# --------------------------------------------------------------------------------------
# SourceReference
# --------------------------------------------------------------------------------------


def source_seen(source: Any) -> dict[str, Any]:
    return {
        "fields": {
            "name": source.name,
            "uri": source.uri,
            "expected_digest": source.expected_digest,
            "schema": source.schema,
            "schema_order": None if source.schema is None else list(source.schema),
            "has_capabilities": source.capabilities is not None,
            "declaration_version": source.declaration_version,
        },
        "canonical_payload": attempt(source.canonical_payload),
        "identity_payload": attempt(source.identity_payload),
    }


def sources_of(table: Mapping[str, Callable[[], Any]]) -> dict[str, Any]:
    return {name: attempt(lambda make=make: source_seen(make())) for name, make in table.items()}


@call("source.fields", "SourceReference: defaults, a digest, a sorted schema, declaration versions")
def source_fields():
    return sources_of(
        {
            "minimal": lambda: SourceReference(name="events", uri="warehouse://events"),
            "positional": lambda: SourceReference("events", "warehouse://events"),
            "digest": lambda: SourceReference("events", "warehouse://events", "sha256:" + "a" * 64),
            "schema_sorted": lambda: SourceReference(
                "events", "warehouse://events", schema={"z": "float64", "a": "string", "m": "int64"}
            ),
            "schema_empty": lambda: SourceReference("events", "warehouse://events", schema={}),
            "version_default": lambda: SourceReference("events", "u", declaration_version=1),
            "version_typical": lambda: SourceReference("events", "u", declaration_version=2),
            "version_large": lambda: SourceReference("events", "u", declaration_version=2**31),
            "version_past_exact": lambda: SourceReference("events", "u", declaration_version=2**53),
            "version_zero": lambda: SourceReference("events", "u", declaration_version=0),
            "version_negative": lambda: SourceReference("events", "u", declaration_version=-1),
            "version_true": lambda: SourceReference("events", "u", declaration_version=True),
            "version_float": lambda: SourceReference("events", "u", declaration_version=1.5),
            "version_string": lambda: SourceReference("events", "u", declaration_version="1"),
            "version_none": lambda: SourceReference("events", "u", declaration_version=None),
            "empty_name": lambda: SourceReference(name="", uri="warehouse://events"),
            "empty_uri": lambda: SourceReference(name="events", uri=""),
            "none_name": lambda: SourceReference(name=None, uri="warehouse://events"),
            "number_name": lambda: SourceReference(name=7, uri="warehouse://events"),
            "uri_without_scheme": lambda: SourceReference(name="events", uri="events"),
            "schema_not_a_mapping": lambda: SourceReference("events", "u", schema=["a", "b"]),
            "schema_mixed_keys": lambda: SourceReference("events", "u", schema={"a": "x", 1: "y"}),
            "capabilities_not_capabilities": lambda: SourceReference(
                "events", "u", capabilities={"kind": "unit_summary"}
            ),
            "no_arguments": lambda: SourceReference(),
        }
    )


@call(
    "source.identity",
    "SourceReference equality, immutability, payload, pickle and deepcopy round trips",
)
def source_identity():
    plain = SourceReference("events", "warehouse://events", "d" * 64, {"b": "int64", "a": "string"})
    built = summary()[0].source_refs[0]

    def assign() -> None:
        plain.name = "other"

    def assign_schema() -> None:
        plain.schema["c"] = "string"

    def trips(source: Any) -> dict[str, Any]:
        return {
            "payload_equal": SourceReference.from_payload(source.canonical_payload()) == source,
            "json_payload_equal": SourceReference.from_payload(
                json.loads(json.dumps(norm_json(source.canonical_payload())))
            )
            == source,
            "pickle_equal": pickle.loads(pickle.dumps(source)) == source,
            "deepcopy_equal": copy.deepcopy(source) == source,
            "identity_payload_drops_schema": source.identity_payload()["schema"] is None,
        }

    return {
        "plain": attempt(lambda: trips(plain)),
        "built": attempt(lambda: trips(built)),
        "equal_same_fields": plain
        == SourceReference("events", "warehouse://events", "d" * 64, {"a": "string", "b": "int64"}),
        "schema_changes_equality": plain != dataclasses.replace(plain, schema={"a": "string"}),
        "assignment": refusal(assign),
        "schema_assignment": refusal(assign_schema),
        "python_hash": refusal(lambda: hash(plain)),
        "python_hash_without_schema": refusal(lambda: hash(SourceReference("events", "u"))),
        "from_payload_minimal": attempt(
            lambda: source_seen(SourceReference.from_payload({"name": "events", "uri": "u"}))
        ),
        "from_payload_missing_name": attempt(
            lambda: source_seen(SourceReference.from_payload({"uri": "u"}))
        ),
        "from_payload_coerces": attempt(
            lambda: source_seen(
                SourceReference.from_payload(
                    {
                        "name": 7,
                        "uri": 8,
                        "expected_digest": 9,
                        "schema": "nope",
                        "capabilities": "nope",
                        "declaration_version": "3",
                    }
                )
            )
        ),
    }


def norm_json(value: Any) -> Any:
    """A canonical payload as plain JSON containers (sets sorted), for a JSON round trip."""
    if isinstance(value, Mapping):
        return {str(key): norm_json(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted(norm_json(item) for item in value)
    if isinstance(value, (list, tuple)):
        return [norm_json(item) for item in value]
    return value


# --------------------------------------------------------------------------------------
# Experiment: construction, immutability, identity, saving and reopening
# --------------------------------------------------------------------------------------

REVENUE_PAYLOAD = {
    "aggregation": "sum",
    "description": "",
    "entity": "user_id",
    "fact": "purchase",
    "filters": [],
    "margin": None,
    "margin_abs": None,
    "name": "revenue",
    "rollout_cost": None,
    "type": "mean",
    "window_days": None,
    "winsorization": None,
}
EVENTS = SourceReference("events", "warehouse://events")


def hand_built(**changes: Any) -> Any:
    """An ``Experiment`` written by hand: no builder, no recorded capabilities."""
    fields: dict[str, Any] = {
        "experiment_id": "checkout",
        "design": {"mechanism": "randomized", "control_group": C, "allocation": None},
        "metrics": {"revenue": REVENUE_PAYLOAD},
        "registration": Registration(registration_hash="0" * 64),
        "source_refs": (EVENTS,),
        "views": (View.overall(),),
    }
    return Experiment(**{**fields, **changes})


def fields_of(experiment: Any) -> dict[str, Any]:
    """Every declared field of an experiment, as its attributes return it."""
    return {
        field.name: attempt(lambda name=field.name: getattr(experiment, name))
        for field in dataclasses.fields(experiment)
        if field.name != "package_version"
    }


@call(
    "experiment.hand_built",
    "Experiment(...) written by hand: fields, defaults, payload, identities",
)
def experiment_hand_built():
    experiment = hand_built()
    return {
        "fields": fields_of(experiment),
        "canonical_payload": attempt(experiment.canonical_payload),
        "declared": declared(experiment),
        "round_trip": round_trip(experiment),
        "positional": attempt(
            lambda: Experiment(
                "checkout",
                {"mechanism": "randomized"},
                {"revenue": REVENUE_PAYLOAD},
                Registration(registration_hash="0" * 64),
                (EVENTS,),
                (View.overall(),),
            ).hash()
        ),
        "lists_accepted": attempt(
            lambda: (
                hand_built(source_refs=[EVENTS], views=[View.overall(), View.daily()])
                == hand_built(views=(View.overall(), View.daily()))
            )
        ),
        "no_arguments": refusal(lambda: Experiment()),
    }


@call(
    "experiment.refusals",
    "Experiment(...) refusals: empty parts, duplicates, capture and population options",
)
def experiment_refusals():
    other = SourceReference("events", "warehouse://other")
    return {
        "empty_id": refusal(lambda: hand_built(experiment_id="")),
        "none_id": refusal(lambda: hand_built(experiment_id=None)),
        "no_sources": refusal(lambda: hand_built(source_refs=())),
        "no_views": refusal(lambda: hand_built(views=())),
        "duplicate_source_names": refusal(lambda: hand_built(source_refs=(EVENTS, other))),
        "two_sources": refusal(
            lambda: hand_built(source_refs=(EVENTS, SourceReference("users", "warehouse://users")))
        ),
        "duplicate_views": refusal(lambda: hand_built(views=(View.daily(), View.daily()))),
        "duplicate_views_by_default_values": refusal(
            lambda: hand_built(views=(View.daily(), View.daily(values=False)))
        ),
        "lift_and_values_views": refusal(
            lambda: hand_built(views=(View.daily(), View.daily(values=True)))
        ),
        "capture_option": refusal(lambda: hand_built(request_options={"capture": None})),
        "population_option": refusal(
            lambda: hand_built(request_options={"population": "assigned"})
        ),
        "capture_before_population": refusal(
            lambda: hand_built(request_options={"population": "triggered", "capture": {}})
        ),
        "capture_before_empty_id": refusal(
            lambda: hand_built(experiment_id="", request_options={"capture": {}})
        ),
        "empty_id_before_duplicates": refusal(
            lambda: hand_built(experiment_id="", source_refs=(EVENTS, other))
        ),
        "other_options": refusal(
            lambda: hand_built(request_options={"coherence": "live", "anything": [1, 2]})
        ),
        "empty_design": refusal(lambda: hand_built(design={})),
        "empty_metrics": refusal(lambda: hand_built(metrics={})),
        "design_not_a_mapping": refusal(lambda: hand_built(design="randomized")),
        "views_not_views": refusal(lambda: hand_built(views=("run",))),
        "sources_not_sources": refusal(lambda: hand_built(source_refs=("events",))),
        "registration_not_a_registration": refusal(lambda: hand_built(registration="0" * 64)),
        "registration_empty": refusal(lambda: Registration(registration_hash="")),
        "registration_number": refusal(lambda: Registration(registration_hash=7)),
    }


@call(
    "experiment.frozen", "nested declarations are frozen; lists become tuples; assignment refuses"
)
def experiment_frozen():
    experiment = hand_built(
        design={"mechanism": "randomized", "control_group": C, "allocation": {C: 0.5, T: 0.5}},
        analysis_context={"notes": ["a", {"b": [1, 2]}]},
        request_options={"estimands": ["itt"], "value_scale": {"revenue": "absolute"}},
        operations={View.overall().hash(): "run"},
    )

    def assign() -> None:
        experiment.experiment_id = "other"

    def assign_design() -> None:
        experiment.design["mechanism"] = "observational"

    def assign_nested() -> None:
        experiment.design["allocation"][C] = 0.9

    def assign_metric() -> None:
        experiment.metrics["revenue"]["type"] = "ratio"

    def assign_option() -> None:
        experiment.request_options["estimands"] = ("late",)

    def assign_operation() -> None:
        experiment.operations["x"] = "run"

    def append_view() -> None:
        experiment.views.append(View.daily())

    return {
        "types": {
            "design": type(experiment.design).__name__,
            "allocation": type(experiment.design["allocation"]).__name__,
            "metrics": type(experiment.metrics).__name__,
            "metric": type(experiment.metrics["revenue"]).__name__,
            "filters": type(experiment.metrics["revenue"]["filters"]).__name__,
            "notes": type(experiment.analysis_context["notes"]).__name__,
            "nested_note": type(experiment.analysis_context["notes"][1]["b"]).__name__,
            "estimands": type(experiment.request_options["estimands"]).__name__,
            "operations": type(experiment.operations).__name__,
            "implementation_refs": type(experiment.implementation_refs).__name__,
            "views": type(experiment.views).__name__,
            "source_refs": type(experiment.source_refs).__name__,
        },
        "assign_field": refusal(assign),
        "assign_design": refusal(assign_design),
        "assign_nested": refusal(assign_nested),
        "assign_metric": refusal(assign_metric),
        "assign_option": refusal(assign_option),
        "assign_operation": refusal(assign_operation),
        "append_view": refusal(append_view),
        "fields": fields_of(experiment),
    }


@call(
    "experiment.legacy_operations",
    "a saved 'run_daily'/'run_asof' operation becomes a values view; lift stays",
)
def experiment_legacy_operations():
    daily, asof, overall = View.daily(), View.asof(), View.overall()
    out = {}
    cases = {
        "daily_values": ((daily,), {daily.hash(): "run_daily"}),
        "daily_lift": ((daily,), {daily.hash(): "run_daily_lift"}),
        "asof_values": ((asof,), {asof.hash(): "run_asof"}),
        "asof_lift": ((asof,), {asof.hash(): "run_asof_lift"}),
        "both_values": (
            (overall, daily, asof),
            {daily.hash(): "run_daily", asof.hash(): "run_asof"},
        ),
        "overall_run": ((overall,), {overall.hash(): "run"}),
        "daily_wrong_operation": ((daily,), {daily.hash(): "run_asof"}),
        "overall_unknown_operation": ((overall,), {overall.hash(): "run_everything"}),
        "operation_for_undeclared_view": ((overall,), {daily.hash(): "run_daily"}),
        "already_values": ((View.daily(values=True),), {daily.hash(): "run_daily"}),
        "lift_and_legacy_values": (
            (daily, View.daily(values=True)),
            {daily.hash(): "run_daily"},
        ),
    }
    for name, (views, operations) in cases.items():
        out[name] = attempt(
            lambda v=views, o=operations: {
                **brief(hand_built(views=v, operations=o)),
                "round_trip": round_trip(hand_built(views=v, operations=o)),
            }
        )
    plain = hand_built(views=(overall, daily, asof))
    explicit = hand_built(
        views=(overall, daily, asof),
        operations={
            overall.hash(): "run",
            daily.hash(): "run_daily_lift",
            asof.hash(): "run_asof_lift",
        },
    )
    migrated = hand_built(views=(daily,), operations={daily.hash(): "run_daily"})
    out["default_operation_same_spec_hash"] = attempt(
        lambda: plain.analysis_spec_hash == explicit.analysis_spec_hash
    )
    out["default_operation_same_hash"] = attempt(lambda: plain.hash() == explicit.hash())
    out["default_operation_equal"] = plain == explicit
    out["legacy_equals_values_view"] = migrated == hand_built(views=(View.daily(values=True),))
    return out


@call(
    "experiment.with_views", "with_views: appended after declared views; empty and duplicate refuse"
)
def experiment_with_views():
    experiment = with_options(hand_built(), estimands=("itt",))
    daily, values, asof = View.daily(), View.daily(values=True), View.asof()
    one = experiment.with_views(daily)
    two = one.with_views(values, asof)
    return {
        "one": brief(one),
        "two": brief(two),
        "chained_equals_together": two == experiment.with_views(daily, values, asof),
        "order_matters_equal": experiment.with_views(daily, asof)
        == experiment.with_views(asof, daily),
        "order_matters_hash": experiment.with_views(daily, asof).hash()
        == experiment.with_views(asof, daily).hash(),
        "original_unchanged": len(experiment.views),
        "is_new_object": one is not experiment,
        "keeps_request_options": dict(two.request_options) == dict(experiment.request_options),
        "changes_hash": one.hash() != experiment.hash(),
        "changes_spec_hash": one.analysis_spec_hash != experiment.analysis_spec_hash,
        "keeps_registration": one.registration == experiment.registration,
        "empty": refusal(lambda: experiment.with_views()),
        "already_declared": refusal(lambda: experiment.with_views(View.overall())),
        "duplicate_among_new": refusal(lambda: experiment.with_views(daily, View.daily())),
        "already_declared_later": refusal(lambda: one.with_views(asof, daily)),
        "not_a_view": refusal(lambda: experiment.with_views("daily")),
        "a_tuple": refusal(lambda: experiment.with_views((daily, asof))),
        "invalid_view_for_experiment": attempt(
            lambda: brief(experiment.with_views(View.switchback(), View.breakout((COUNTRY,))))
        ),
    }


# A stand-in learner factory: a runtime callable no declaration can save. It lives in a
# standard module, so it pickles however this script was loaded.
LEARNER = copy.copy


@call("experiment.equality", "==, hash(), dict keys; hash() separates Fraction(1, 2) from 0.5")
def experiment_equality():
    half = hand_built(design={"mechanism": "randomized", "allocation": {C: 0.5, T: 0.5}})
    fraction = hand_built(
        design={"mechanism": "randomized", "allocation": {C: Fraction(1, 2), T: Fraction(1, 2)}}
    )
    a, b = hand_built(), hand_built()
    renamed = hand_built(experiment_id="other")
    typed = dataclasses.replace(
        a, source_refs=(dataclasses.replace(EVENTS, schema={"x": "int64"}),)
    )
    reordered = hand_built(metrics={"revenue": dict(reversed(REVENUE_PAYLOAD.items()))})
    listed = hand_built(metrics={"revenue": {**REVENUE_PAYLOAD, "filters": ()}})
    return {
        "equal": a == b,
        "python_hash_equal": hash(a) == hash(b),
        "one_dict_key": len({a: 1, b: 2}),
        "renamed_unequal": a != renamed,
        "not_equal_to_payload": a != a.canonical_payload(),
        "fraction_equal": half == fraction,
        "fraction_python_hash_equal": hash(half) == hash(fraction),
        "fraction_one_dict_key": len({half: 1, fraction: 2}),
        "fraction_hash_equal": half.hash() == fraction.hash(),
        "fraction_json": attempt(lambda: json.loads(fraction.to_json())["design"]),
        "half_json": attempt(lambda: json.loads(half.to_json())["design"]),
        "fraction_round_trip": round_trip(fraction),
        "third": attempt(
            lambda: json.loads(
                hand_built(design={"mechanism": "randomized", "share": Fraction(1, 3)}).to_json()
            )["design"]
        ),
        "schema_unequal": a != typed,
        "schema_hash_equal": a.hash() == typed.hash(),
        "schema_spec_hash_equal": a.analysis_spec_hash == typed.analysis_spec_hash,
        "schema_execution_hash_equal": a.execution_identity_hash == typed.execution_identity_hash,
        "schema_json_equal": a.to_json() == typed.to_json(),
        "schema_provides": sorted(typed.provides()),
        "no_schema_provides": sorted(a.provides()),
        "key_order_equal": a == reordered,
        "key_order_hash_equal": a.hash() == reordered.hash(),
        "key_order_python_hash_equal": hash(a) == hash(reordered),
        "list_or_tuple_equal": a == listed,
        "list_or_tuple_hash_equal": a.hash() == listed.hash(),
        "unhashable_value": refusal(lambda: hash(hand_built(analysis_context={"ids": {1, 2}}))),
        "set_value_json": attempt(
            lambda: json.loads(hand_built(analysis_context={"ids": {3, 1, 2}}).to_json())[
                "analysis_context"
            ]
        ),
    }


@call(
    "experiment.pickle_deepcopy",
    "pickle and deepcopy keep equality and every identity, built or by hand",
)
def experiment_pickle_deepcopy():
    built, _ = summary(breakouts=["country"])
    built = built.with_views(View.breakout((COUNTRY,)))
    runtime = hand_built(analysis_context={"learner": LEARNER})
    out = {}
    for name, experiment in {
        "hand_built": hand_built(),
        "built": built,
        "runtime": runtime,
    }.items():
        out[name] = attempt(
            lambda e=experiment: {
                "pickle_equal": pickle.loads(pickle.dumps(e)) == e,
                "deepcopy_equal": copy.deepcopy(e) == e,
                "copy_equal": copy.copy(e) == e,
                "pickle_python_hash": hash(pickle.loads(pickle.dumps(e))) == hash(e),
                "pickle_hash": attempt(lambda: pickle.loads(pickle.dumps(e)).hash() == e.hash()),
                "deepcopy_spec_hash": attempt(
                    lambda: copy.deepcopy(e).analysis_spec_hash == e.analysis_spec_hash
                ),
                "pickle_frozen": type(pickle.loads(pickle.dumps(e)).design).__name__,
                "deepcopy_views_typed": all(
                    isinstance(view, View) for view in copy.deepcopy(e).views
                ),
            }
        )
    out["unpicklable_factory"] = refusal(
        lambda: pickle.dumps(hand_built(analysis_context={"learner": lambda: None}))
    )
    return out


@call(
    "experiment.not_portable",
    "a learner factory: usable in memory; to_json, hash and export refuse",
)
def experiment_not_portable():
    reference = ImplementationRef(
        import_path="pkg.learner", version_pin="1.0", config_digest="c" * 64
    )
    cases = {
        "in_design": lambda: hand_built(design={"mechanism": "observational", "learner": LEARNER}),
        "in_context": lambda: hand_built(analysis_context={"learner": LEARNER}),
        "in_options": lambda: hand_built(
            request_options={"decision_method": {"outcome_learner": LEARNER}}
        ),
        "in_metrics": lambda: hand_built(
            metrics={"revenue": {**REVENUE_PAYLOAD, "learner": LEARNER}}
        ),
        "nested_list": lambda: hand_built(analysis_context={"methods": [{"learner": LEARNER}]}),
        "with_implementation_ref": lambda: hand_built(
            analysis_context={"learner": LEARNER},
            implementation_refs={("method", "outcome"): reference},
        ),
        "a_class": lambda: hand_built(analysis_context={"learner": dict}),
        "method_with_learners": lambda: hand_built(
            request_options={
                "decision_method": Method(
                    name="aipw", outcome_learner=LEARNER, propensity_learner=LEARNER
                )
            }
        ),
        "dataclass_with_callable": lambda: hand_built(analysis_context={"holder": Holder(LEARNER)}),
    }
    out = {}
    for name, build in cases.items():
        try:
            experiment = build()
        except Exception as error:
            out[name] = {"$raised": raised(error)}
            continue
        out[name] = {
            "to_json": attempt(experiment.to_json),
            "to_json_not_portable": attempt(lambda e=experiment: e.to_json(portable=False)),
            **identity(experiment),
            "repr": attempt(lambda e=experiment: repr(e)),
            "equal_to_itself": attempt(lambda e=experiment: e == copy.deepcopy(e)),
            "python_hash": refusal(lambda e=experiment: hash(e)),
            "keeps_callable": attempt(
                lambda e=experiment: any(
                    value is LEARNER or value is dict for value in walk(fields_raw(e))
                )
            ),
        }
    models = {
        "method": lambda: hand_built(
            request_options={"decision_method": Method.cuped(covariates="pre_revenue")}
        ),
        "view": lambda: hand_built(analysis_context={"view": View.breakout((COUNTRY,))}),
        "breakout_identity": lambda: hand_built(analysis_context={"identity": COUNTRY}),
        "registration": lambda: hand_built(
            analysis_context={"registration": Registration(registration_hash="1" * 64)}
        ),
        "source_reference": lambda: hand_built(analysis_context={"source": EVENTS}),
    }
    out["models_become_mappings"] = {
        name: attempt(
            lambda b=build: {
                "context": b().analysis_context,
                "options": b().request_options,
                "round_trip": round_trip(b()),
                "hash": b().hash(),
            }
        )
        for name, build in models.items()
    }
    portable = hand_built(implementation_refs={("method", "outcome"): reference})
    other = hand_built(
        implementation_refs={
            ("method", "outcome"): reference.model_copy(update={"version_pin": "2.0"})
        }
    )
    out["portable_with_reference"] = {
        "declared": declared(portable),
        "round_trip": round_trip(portable),
        "reference_changes_hash": portable.hash() != hand_built().hash(),
        "reference_changes_spec_hash": portable.analysis_spec_hash
        != hand_built().analysis_spec_hash,
        "reference_changes_execution_hash": portable.execution_identity_hash
        != hand_built().execution_identity_hash,
        "pin_changes_execution_hash": portable.execution_identity_hash
        != other.execution_identity_hash,
        "pin_changes_spec_hash": portable.analysis_spec_hash != other.analysis_spec_hash,
        "reference_hash": attempt(reference.hash),
        "reference_payload_equal": ImplementationRef.from_payload(reference.canonical_payload())
        == reference,
    }

    def written(value: Any, **options: Any) -> Any:
        saved = hand_built(analysis_context={"value": value}).to_json(**options)
        return json.loads(saved)["analysis_context"]["value"]

    out["not_portable_values"] = {
        name: {
            "to_json": attempt(lambda v=value: written(v)),
            "to_json_not_portable": attempt(lambda v=value: written(v, portable=False)),
            "hash": attempt(lambda v=value: hand_built(analysis_context={"value": v}).hash()),
            "repr": attempt(lambda v=value: repr(hand_built(analysis_context={"value": v}))),
        }
        for name, value in {
            "bytes": b"raw",
            "object": object(),
            "complex": 1 + 2j,
            "naive_datetime": dt.datetime(2025, 1, 1, 9, 30),
            "aware_datetime": dt.datetime(2025, 1, 1, 9, 30, tzinfo=dt.UTC),
            "date": DAY,
            "frozenset": frozenset({"b", "a"}),
            "non_string_key": {1: "a"},
            "mixed_keys": {1: "a", "1": "b"},
        }.items()
    }
    return out


@dataclasses.dataclass(frozen=True)
class Holder:
    """A user's dataclass holding a runtime callable."""

    factory: Any


def fields_raw(experiment: Any) -> list[Any]:
    return [getattr(experiment, field.name) for field in dataclasses.fields(experiment)]


def walk(value: Any) -> Any:
    """Every leaf of nested mappings, sequences and dataclasses."""
    if isinstance(value, Mapping):
        for item in value.values():
            yield from walk(item)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            yield from walk(getattr(value, field.name))
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from walk(item)
    else:
        yield value


def token(saved: str, key: str = "margin_abs") -> str:
    """The JSON number written for ``key``, as text."""
    start = saved.index(f'"{key}":') + len(key) + 3
    stop = min(index for index in (saved.find(",", start), saved.find("}", start)) if index >= 0)
    return saved[start:stop]


NUMBERS: dict[str, Any] = {
    "zero": 0,
    "negative_zero": -0.0,
    "one": 1,
    "one_float": 1.0,
    "true": True,
    "tenth": 0.1,
    "third": 1 / 3,
    "largest_exact": 2**53 - 1,
    "smallest_exact": -(2**53) + 1,
    "two_53": 2**53,
    "minus_two_53": -(2**53),
    "two_53_plus_1": 2**53 + 1,
    "two_53_float": float(2**53),
    "two_53_plus_2_float": float(2**53 + 2),
    "large_offset": 1e15 + 0.25,
    "below_1e21": 9.99e20,
    "at_1e21": 1e21,
    "above_1e21": 1.5e22,
    "small": 1e-6,
    "smaller": 9.9e-7,
    "near_overflow": 1.7976931348623157e308,
    "smallest_subnormal": 5e-324,
    "nan": float("nan"),
    "infinity": float("inf"),
    "negative_infinity": float("-inf"),
    "huge_int": 10**400,
}


@call(
    "experiment.json_numbers",
    "numbers to_json writes: exact integers, floats near overflow, non-finite values",
)
def experiment_json_numbers():
    out = {}
    for name, value in NUMBERS.items():

        def body(v: Any = value) -> dict[str, Any]:
            experiment = hand_built(metrics={"revenue": {**REVENUE_PAYLOAD, "margin_abs": v}})
            saved = experiment.to_json()
            restored = Experiment.from_json(saved)
            back = restored.metrics["revenue"]["margin_abs"]
            return {
                "token": token(saved),
                "restored": back,
                "restored_type": type(back).__name__,
                "equal": restored == experiment,
                "json_equal": restored.to_json() == saved,
                "hash": experiment.hash(),
                "hash_equal": restored.hash() == experiment.hash(),
            }

        out[name] = attempt(body)
        out[name + ".hash_alone"] = attempt(
            lambda v=value: hand_built(
                metrics={"revenue": {**REVENUE_PAYLOAD, "margin_abs": v}}
            ).hash()
        )
    out["same_hash_int_and_float_one"] = attempt(
        lambda: (
            hand_built(metrics={"revenue": {**REVENUE_PAYLOAD, "margin_abs": 1}}).hash()
            == hand_built(metrics={"revenue": {**REVENUE_PAYLOAD, "margin_abs": 1.0}}).hash()
        )
    )
    out["int_and_float_one_equal"] = hand_built(
        metrics={"revenue": {**REVENUE_PAYLOAD, "margin_abs": 1}}
    ) == hand_built(metrics={"revenue": {**REVENUE_PAYLOAD, "margin_abs": 1.0}})
    out["source_version_past_exact"] = attempt(
        lambda: hand_built(
            source_refs=(SourceReference("events", "u", declaration_version=2**53),)
        ).to_json()
    )
    return out


TOKENS = (
    "0",
    "-0",
    "0.0",
    "1",
    "1.0",
    "1e0",
    "1E5",
    "0.1",
    "9007199254740991",
    "9007199254740992",
    "9007199254740993",
    "9007199254740994",
    "-9007199254740992",
    "10000000000000000",
    "10000000000000001",
    "100000000000000000000",
    "1000000000000000000000",
    "1e+21",
    "1e21",
    "1.7976931348623157e+308",
    "1e999",
    "-1e999",
    "5e-324",
    "1e-999",
    "NaN",
    "Infinity",
    "-Infinity",
    "1" + "0" * 22,
    "1" + "0" * 5000,
    "01",
    "true",
    "null",
    '"1"',
)


@call(
    "experiment.json_tokens",
    "number tokens from_json reads: exact range, float spellings, non-finite tokens",
)
def experiment_json_tokens():
    base = hand_built(metrics={"revenue": {**REVENUE_PAYLOAD, "margin_abs": 12345}}).to_json()
    assert base.count('"margin_abs":12345') == 1
    out = {}
    for text in TOKENS:

        def body(t: str = text) -> dict[str, Any]:
            restored = Experiment.from_json(base.replace('"margin_abs":12345', f'"margin_abs":{t}'))
            value = restored.metrics["revenue"]["margin_abs"]
            return {
                "value": value,
                "type": type(value).__name__,
                "rewritten": attempt(lambda: token(restored.to_json())),
            }

        out[text if len(text) < 40 else f"1e{len(text) - 1}_digits"] = attempt(body)
    return out


def rewritten(saved: str, change: Callable[[dict[str, Any]], Any]) -> str:
    """A saved declaration with its parsed payload edited and written back compactly."""
    payload = json.loads(saved)
    change(payload)
    return json.dumps(payload, separators=(",", ":"), sort_keys=True)


def reopened(text: Any) -> Any:
    """``Experiment.from_json`` on edited text: the declaration's identities, or the error."""
    return attempt(lambda: brief(Experiment.from_json(text)))


@call(
    "experiment.from_json_text",
    "from_json on text another writer made: spacing, key order, bytes, duplicates",
)
def experiment_from_json_text():
    experiment = hand_built(views=(View.overall(), View.daily(values=True)))
    saved = experiment.to_json()
    payload = json.loads(saved)
    indented = json.dumps(payload, indent=2)
    reversed_keys = json.dumps(dict(reversed(payload.items())), separators=(",", ":"))
    ascii_escaped = json.dumps(
        json.loads(hand_built(experiment_id="caf\u00e9 \u2603").to_json()), ensure_ascii=True
    )

    def same(text: Any) -> Any:
        return attempt(
            lambda: {
                "equal": Experiment.from_json(text) == experiment,
                "rewritten_equal": Experiment.from_json(text).to_json() == saved,
            }
        )

    return {
        "saved_is_compact_sorted": saved
        == json.dumps(payload, separators=(",", ":"), sort_keys=True),
        "indented": same(indented),
        "reversed_keys": same(reversed_keys),
        "bytes": same(saved.encode("utf-8")),
        "bytes_with_bom": same(b"\xef\xbb\xbf" + saved.encode("utf-8")),
        "utf16_bytes": same(saved.encode("utf-16")),
        "bytearray": same(bytearray(saved.encode("utf-8"))),
        "trailing_newline": same(saved + "\n"),
        "unicode_id": attempt(
            lambda: {
                "json_has_raw_text": "caf\u00e9 \u2603"
                in hand_built(experiment_id="caf\u00e9 \u2603").to_json(),
                "escaped_equal": Experiment.from_json(ascii_escaped)
                == hand_built(experiment_id="caf\u00e9 \u2603"),
                "repr": repr(hand_built(experiment_id="caf\u00e9 \u2603")),
            }
        ),
        "duplicate_key": reopened(saved[:-1] + ',"experiment_id":"again"}'),
        "duplicate_nested_key": reopened(
            saved.replace(
                '"mechanism":"randomized"', '"mechanism":"randomized","mechanism":"randomized"'
            )
        ),
        "not_json": reopened("not json"),
        "empty_text": reopened(""),
        "truncated": reopened(saved[:-5]),
        "trailing_text": reopened(saved + "{}"),
        "invalid_utf8": reopened(b"\xff\xfe\xfa"),
        "none": reopened(None),
        "a_payload_mapping": reopened(payload),
        "a_path": reopened(Path("experiment.json")),
    }


@call(
    "experiment.from_json_refusals",
    "from_json refusals: format version, missing parts, design mechanism",
)
def experiment_from_json_refusals():
    saved = hand_built().to_json()

    def edited(change: Callable[[dict[str, Any]], Any]) -> Any:
        return reopened(rewritten(saved, change))

    def drop(key: str) -> Callable[[dict[str, Any]], Any]:
        return lambda payload: payload.pop(key)

    def put(key: str, value: Any) -> Callable[[dict[str, Any]], Any]:
        return lambda payload: payload.__setitem__(key, value)

    out = {
        "a_list": reopened("[]"),
        "a_string": reopened('"experiment"'),
        "a_number": reopened("1"),
        "null": reopened("null"),
        "empty_object": reopened("{}"),
        "version_2": edited(put("schema_version", 2)),
        "version_0": edited(put("schema_version", 0)),
        "version_string": edited(put("schema_version", "1")),
        "version_float": edited(put("schema_version", 1.0)),
        "version_true": edited(put("schema_version", True)),
        "version_missing": edited(drop("schema_version")),
        "mechanism_unknown": edited(put("design", {"mechanism": "factorial"})),
        "mechanism_number": edited(put("design", {"mechanism": 3})),
        "mechanism_null": edited(put("design", {"mechanism": None})),
        "mechanism_missing": edited(put("design", {"kind": "switchback"})),
        "mechanism_encouragement": edited(put("design", {"mechanism": "encouragement"})),
        "mechanism_observational": edited(put("design", {"mechanism": "observational"})),
        "mechanism_unknown_before_version": edited(
            lambda payload: payload.update(schema_version=2, design={"mechanism": "factorial"})
        ),
        "design_a_string": edited(put("design", "randomized")),
        "design_null": edited(put("design", None)),
        "unknown_top_level_key": edited(put("future", {"a": 1})),
    }
    for key in sorted(json.loads(saved)):
        if key != "schema_version":
            out[f"missing.{key}"] = edited(drop(key))
    out.update(
        {
            "scopes_empty": edited(put("scopes", [])),
            "scopes_invalid": edited(put("scopes", [{"view": "run", "grain": "daily"}])),
            "scopes_unknown_view": edited(put("scopes", [{"view": "weekly"}])),
            "scopes_duplicate": edited(put("scopes", [{"view": "daily"}, {"view": "daily"}])),
            "source_refs_empty": edited(put("source_refs", [])),
            "source_refs_duplicate": edited(
                put("source_refs", [{"name": "a", "uri": "u"}, {"name": "a", "uri": "v"}])
            ),
            "source_version_zero": edited(
                put("source_refs", [{"name": "a", "uri": "u", "declaration_version": 0}])
            ),
            "source_capabilities_incomplete": edited(
                put("source_refs", [{"name": "a", "uri": "u", "capabilities": {"kind": "moments"}}])
            ),
            "registration_empty": edited(put("registration", {})),
            "registration_extra": edited(
                put("registration", {"registration_hash": "0" * 64, "plan": {}})
            ),
            "experiment_id_empty": edited(put("experiment_id", "")),
            "experiment_id_number": edited(put("experiment_id", 7)),
            "experiment_id_null": edited(put("experiment_id", None)),
            "request_capture": edited(put("request_options", {"capture": {"finalized": True}})),
            "request_population": edited(put("request_options", {"population": "triggered"})),
            "implementation_refs_incomplete": edited(
                put("implementation_refs", [{"method_instance_id": "m", "learner_role": "outcome"}])
            ),
            "implementation_refs_given": edited(
                put(
                    "implementation_refs",
                    [
                        {
                            "method_instance_id": "m",
                            "learner_role": "outcome",
                            "implementation": {
                                "import_path": "pkg.learner",
                                "version_pin": "1.0",
                                "config_digest": "c" * 64,
                            },
                        }
                    ],
                )
            ),
            "operations_legacy_values": edited(
                lambda payload: payload.update(
                    scopes=[{"view": "daily"}], operations={View.daily().hash(): "run_daily"}
                )
            ),
            "package_version_number": attempt(
                lambda: (
                    Experiment.from_json(
                        rewritten(saved, put("package_version", 3))
                    ).package_version
                )
            ),
        }
    )
    return out


def with_procedure(saved: str, name: str, family: str = "plan", **changes: Any) -> str:
    """A saved declaration with one recorded procedure's fields changed."""

    def change(payload: dict[str, Any]) -> None:
        payload["analysis_context"][family]["procedures"][name].update(changes)

    return rewritten(saved, change)


@call(
    "experiment.recorded_guardrail_margin",
    "from_json refuses a recorded guardrail without a margin, by design and inference",
)
def experiment_recorded_guardrail_margin():
    saved = guide_segments()[0].to_json()
    procedure = json.loads(saved)["analysis_context"]["plan"]["procedures"]["latency"]

    def sequential(payload: dict[str, Any]) -> None:
        payload["analysis_context"]["plan"]["inference"] = {"kind": "asymptotic_mean"}
        payload["analysis_context"]["plan"]["procedures"]["latency"].update(null_abs=0, null_lift=0)

    def encouragement(payload: dict[str, Any]) -> None:
        sequential(payload)
        payload["design"] = {"mechanism": "encouragement"}

    def fixed_encouragement(payload: dict[str, Any]) -> None:
        payload["design"] = {"mechanism": "encouragement"}
        payload["analysis_context"]["plan"]["procedures"]["latency"].update(null_abs=0, null_lift=0)

    def contrast(payload: dict[str, Any]) -> None:
        context = payload["analysis_context"]
        context["family"] = "contrast"
        context["context"] = context.pop("plan")
        context["context"]["procedures"]["latency"].update(null_abs=0, null_lift=0)

    def contrast_with_margin_less_plan(payload: dict[str, Any]) -> None:
        context = payload["analysis_context"]
        context["family"] = "contrast"
        context["plan"]["procedures"]["latency"].update(null_abs=0, null_lift=0)

    return {
        "recorded": {key: procedure.get(key) for key in ("role", "null_abs", "null_lift", "axis")},
        "as_saved": reopened(saved),
        "null_abs_zero": reopened(with_procedure(saved, "latency", null_abs=0, null_lift=0)),
        "null_abs_null": reopened(with_procedure(saved, "latency", null_abs=None, null_lift=None)),
        "null_abs_missing_null_lift_zero": reopened(
            rewritten(
                with_procedure(saved, "latency", null_lift=0.0),
                lambda payload: payload["analysis_context"]["plan"]["procedures"]["latency"].pop(
                    "null_abs", None
                ),
            )
        ),
        "null_lift_only": reopened(with_procedure(saved, "latency", null_abs=0, null_lift=0.1)),
        "primary_without_null": reopened(with_procedure(saved, "revenue", null_abs=0, null_lift=0)),
        "role_changed": reopened(
            with_procedure(saved, "latency", null_abs=0, null_lift=0, role="secondary")
        ),
        "sequential": reopened(rewritten(saved, sequential)),
        "sequential_encouragement": reopened(rewritten(saved, encouragement)),
        "fixed_encouragement": reopened(rewritten(saved, fixed_encouragement)),
        "contrast": reopened(rewritten(saved, contrast)),
        "contrast_reads_context_not_plan": reopened(
            rewritten(saved, contrast_with_margin_less_plan)
        ),
        "plan_not_a_mapping": reopened(
            rewritten(saved, lambda payload: payload["analysis_context"].update(plan="none"))
        ),
        "procedures_not_a_mapping": reopened(
            rewritten(
                saved, lambda payload: payload["analysis_context"]["plan"].update(procedures=[])
            )
        ),
        "analysis_context_a_list": reopened(
            rewritten(saved, lambda payload: payload.update(analysis_context=[]))
        ),
    }


@call(
    "experiment.repr", "repr: one bounded line; the design named by mechanism or kind; not portable"
)
def experiment_repr():
    many = {
        f"metric_{index}": {**REVENUE_PAYLOAD, "name": f"metric_{index}"} for index in range(12)
    }
    table = {
        "hand_built": hand_built(),
        "long_id": hand_built(experiment_id="x" * 200),
        "many_metrics": hand_built(metrics=many),
        "five_metrics": hand_built(metrics=dict(list(many.items())[:5])),
        "six_metrics": hand_built(metrics=dict(list(many.items())[:6])),
        "no_metrics": hand_built(metrics={}),
        "kind_design": hand_built(design={"kind": "switchback"}),
        "mechanism_over_kind": hand_built(design={"kind": "switchback", "mechanism": "randomized"}),
        "empty_design": hand_built(design={}),
        "long_mechanism": hand_built(design={"mechanism": "m" * 100}),
        "three_views": hand_built(views=(View.overall(), View.daily(), View.asof())),
        "not_portable": hand_built(analysis_context={"learner": LEARNER}),
        "nonfinite": hand_built(analysis_context={"value": float("nan")}),
        "integer_past_exact": hand_built(analysis_context={"value": 2**60}),
        "built_summary": summary()[0],
    }
    return {
        name: attempt(
            lambda e=experiment: {"text": repr(e), "length": len(repr(e)), "str": str(e) == repr(e)}
        )
        for name, experiment in table.items()
    }


@call("experiment.compile", "compile(): one run-wide inventory and one request per declared view")
def experiment_compile():
    built, _ = summary(breakouts=["country"])
    revenue = frame_metric("revenue")
    selected = View.breakout((COUNTRY,), metrics=(revenue,))
    table = {
        "overall": built,
        "overall_daily_values": built.with_views(View.daily(), View.daily(values=True)),
        "breakout_all": built.with_views(View.breakout((COUNTRY,))),
        "breakout_empty_segment": built.with_views(View.breakout(())),
        "breakout_selected_metric": built.with_views(selected),
        "only_selected_breakout": dataclasses.replace(built, views=(selected,)),
        "two_populations": built.with_views(
            View.overall(population="triggered"), View.asof(population="triggered")
        ),
        "triggered_first": dataclasses.replace(
            built, views=(View.overall(population="triggered"), View.overall())
        ),
        "undeclared_breakout": built.with_views(View.breakout((PLAN,))),
        "hand_built": hand_built(),
        "hand_built_bad_metric": hand_built(metrics={"revenue": {"name": "revenue"}}),
        "hand_built_no_metrics": hand_built(metrics={}),
        "panel": panel()[0].with_views(View.daily(segment=())),
    }
    return {name: attempt(experiment.compile) for name, experiment in table.items()}


# --------------------------------------------------------------------------------------
# Each public way data comes in: the same declaration surface on every builder
# --------------------------------------------------------------------------------------


@call(
    "ingress.declared",
    "the declaration each of the six builders returns: payload, identities, sources",
)
def ingress_declared():
    with Paths() as paths:
        return paths.each(
            lambda experiment, reader: {
                "declared": declared(experiment),
                "brief": brief(experiment),
                "round_trip": round_trip(experiment),
                "reader_experiment_equal": reader.experiment == experiment,
                "reader_closed": reader.closed,
            }
        )


@call(
    "ingress.same_data", "identical per-unit data through every builder: the whole-window readout"
)
def ingress_same_data():
    with Paths() as paths:
        return paths.each(lambda experiment, reader: reading(experiment, reader))


@call(
    "ingress.restored_runs",
    "a declaration saved, reopened and run through the builder's reader, per builder",
)
def ingress_restored_runs():
    def body(experiment: Any, reader: Any) -> dict[str, Any]:
        restored = Experiment.from_json(experiment.to_json())
        original = run(experiment, reader)
        again = run(restored, reader)
        return {
            "repeated": alike(run(experiment, reader), original),
            "restored": alike(again, original),
            "pickled": attempt(
                lambda: alike(run(pickle.loads(pickle.dumps(experiment)), reader), original)
            ),
        }

    with Paths() as paths:
        return paths.each(body)


@call("ingress.preflight", "runnable() for each metric kind on each builder's declaration")
def ingress_preflight():
    with Paths() as paths:
        return paths.each(
            lambda experiment, reader: {name: preflight(experiment, name) for name in KIND_NAMES}
        )


@call(
    "ingress.multiview",
    "capabilities table: whole-window + daily views in one capture, per builder",
)
def ingress_multiview():
    def body(experiment: Any, reader: Any) -> dict[str, Any]:
        both = experiment.with_views(View.daily())
        return {
            "preflight": codes(both, "revenue"),
            "run": reading(both, reader),
            "daily_alone": reading(both, reader, views=(View.daily(),)),
            "overall_alone": attempt(
                lambda: alike(
                    run(both, reader, views=(experiment.views[0],)), run(experiment, reader)
                )
            ),
        }

    with Paths() as paths:
        return paths.each(body)


@call(
    "ingress.exploratory",
    "capabilities table: run(exploratory_metrics=) and runnable() of a catalog metric",
)
def ingress_exploratory():
    def body(experiment: Any, reader: Any) -> dict[str, Any]:
        return {
            "preflight": preflight(experiment, "purchases", only=("randomized.unadjusted",)),
            "run": reading(experiment, reader, exploratory_metrics=["purchases"]),
            "unknown_name_preflight": preflight(experiment, "nowhere"),
            "unknown_name_run": refusal(
                lambda: run(experiment, reader, exploratory_metrics=["nowhere"])
            ),
        }

    with Paths() as paths:
        return paths.each(body)


# --------------------------------------------------------------------------------------
# runnable: what is known not to run, what is unknown, what waits for the data
# --------------------------------------------------------------------------------------

SOURCED = BreakoutIdentity("country", source="demo_events")
ELSEWHERE = BreakoutIdentity("country", source="other_events")


def view_table() -> dict[str, Any]:
    """Every kind of view a declaration can carry, by a short name."""
    return {
        "overall": View.overall(),
        "overall_triggered": View.overall(population="triggered"),
        "daily": View.daily(),
        "daily_values": View.daily(values=True),
        "daily_triggered": View.daily(population="triggered"),
        "daily_values_triggered": View.daily(values=True, population="triggered"),
        "daily_by_country": View.daily(segment=(COUNTRY,)),
        "daily_values_by_country": View.daily(values=True, segment=(COUNTRY,)),
        "daily_through_day": View.daily(through_day=D1),
        "daily_day_domain": View.daily(day_domain=(D1,)),
        "daily_cohort": View.daily(time_basis="cohort"),
        "daily_completion_policy": View(view="daily", completion_policy=True),
        "asof": View.asof(),
        "asof_values": View.asof(values=True),
        "asof_complete": View.asof(completion_policy=True),
        "asof_values_complete": View.asof(values=True, completion_policy=True),
        "asof_triggered": View.asof(population="triggered"),
        "asof_by_country": View.asof(segment=(COUNTRY,)),
        "asof_cohort": View.asof(time_basis="cohort"),
        "breakout_country": View.breakout((COUNTRY,)),
        "breakout_all": View.breakout(()),
        "breakout_tier": View.breakout((BreakoutIdentity("tier", source=None),)),
        "breakout_sourced": View.breakout((SOURCED,)),
        "breakout_other_source": View.breakout((ELSEWHERE,)),
        "breakout_triggered": View.breakout((COUNTRY,), population="triggered"),
        "overall_cohort": View(view="run", time_basis="cohort"),
        "overall_completion_policy": View(view="run", completion_policy=True),
        "switchback": View.switchback(),
        "switchback_segment": View(view="switchback", segment=(COUNTRY,)),
    }


def alone(experiment: Any, view: Any) -> Any:
    """The declaration with ``view`` as its only view."""
    return dataclasses.replace(experiment, views=(view,), operations={})


def first_estimator(experiment: Any) -> str:
    contrast = experiment.analysis_context.get("family") == "contrast"
    return "switchback.contrast" if contrast else "randomized.unadjusted"


@call(
    "runnable.views_by_builder",
    "each kind of view alone on each builder's declaration: the refusals of runnable()",
)
def runnable_views_by_builder():
    def body(experiment: Any, reader: Any) -> dict[str, Any]:
        out = {}
        for name, view in view_table().items():
            declaration = alone(experiment, view)
            out[name] = {
                "first": preflight(declaration, "revenue", only=(first_estimator(experiment),)),
                "codes": codes(declaration, "revenue"),
            }
        return out

    with Paths() as paths:
        return paths.each(body)


@call(
    "runnable.views_beside_overall",
    "each kind of view added after the builder's own view: known refusals accumulate",
)
def runnable_views_beside_overall():
    def body(experiment: Any, reader: Any) -> dict[str, Any]:
        out = {}
        for name, view in view_table().items():
            if view.hash() == experiment.views[0].hash():
                continue
            out[name] = preflight(
                experiment.with_views(view), "revenue", only=(first_estimator(experiment),)
            )
        return out

    with Paths(("summary", "panel", "switchback", "definitions")) as paths:
        return paths.each(body)


@call(
    "runnable.views_run_agrees",
    "what run() does for each kind of view runnable() judged, on frames",
)
def runnable_views_run_agrees():
    def body(experiment: Any, reader: Any) -> dict[str, Any]:
        out = {}
        for name, view in view_table().items():
            declaration = alone(experiment, view)

            def ran(d: Any = declaration) -> str:
                result = run(d, reader)
                return type(result.readout(d.views[0])).__name__

            out[name] = attempt(ran)
        return out

    with Paths(("summary", "panel", "switchback")) as paths:
        return paths.each(body)


def outcome(experiment: Any, metric: Any = "revenue") -> dict[str, Any]:
    """A declaration's identity and its whole preflight for one metric."""
    return {"hash": attempt(experiment.hash), "preflight": preflight(experiment, metric)}


def frames() -> dict[str, Callable[[], Any]]:
    """Declarations whose design, plan or metric options change what can run."""
    half = Randomized(control_group=C, allocation={C: 0.5, T: 0.5}, allocation_scheme="independent")
    encouragement = Encouragement(
        control_group=C,
        uptake=UptakeSpec(fact="took_up"),
        exclusion_restriction=ExclusionRestriction(justification="only through uptake"),
    )
    itt_only = Encouragement(control_group=C, uptake=UptakeSpec(fact="took_up"))
    observational = Observational(
        control_group=C, adjustment=AdjustmentSet(covariates=("pre_revenue", "pre_visits"))
    )
    cuped = Method.cuped(covariates="pre_revenue")
    multi = Method.cuped_multicovariate(covariates=["pre_revenue", "pre_visits"])
    sequential = AnalysisPlan(primary="revenue", inference=InferenceSpec(kind="asymptotic_mean"))
    always_valid = AnalysisPlan(primary="revenue", inference=InferenceSpec(kind="always_valid"))
    windowed = [MetricSpec(name="revenue", type="mean", window_days=1)]
    bounded = [
        MetricSpec(name="revenue", value_column="converted", type="conversion", window_days=1)
    ]
    dated = pl.DataFrame(panel_rows())
    return {
        "plain": lambda: summary(metrics=[MEAN]),
        "plan_roles": lambda: summary(plan=ROLES),
        "allocation": lambda: summary(metrics=[MEAN], design=half),
        "breakouts": lambda: summary(breakouts=["country", "tier"]),
        "cluster": lambda: summary(metrics=[MEAN], cluster="store"),
        "cluster_grain": lambda: summary(
            metrics=[MEAN], cluster="store", intervention_grain="cluster"
        ),
        "cluster_spanning_arms": lambda: summary(metrics=[MEAN], cluster="tier"),
        "encouragement": lambda: summary(metrics=[MEAN], design=encouragement),
        "encouragement_without_exclusion": lambda: summary(metrics=[MEAN], design=itt_only),
        "encouragement_panel": lambda: panel(metrics=[MEAN], design=encouragement),
        "observational": lambda: summary(metrics=[MEAN], design=observational),
        "cuped_decision": lambda: summary(
            metrics=[MetricSpec(name="revenue", type="mean", decision_method=cuped)]
        ),
        "cuped_sensitivity": lambda: summary(
            metrics=[MetricSpec(name="revenue", type="mean", sensitivity_methods=(cuped,))]
        ),
        "cuped_multicovariate": lambda: summary(
            metrics=[MetricSpec(name="revenue", type="mean", decision_method=multi)]
        ),
        "prior": lambda: summary(
            metrics=[
                MetricSpec(
                    name="revenue",
                    type="mean",
                    prior=RelativeLiftPrior(distribution=Normal(mu=0.0, sigma=0.1)),
                )
            ]
        ),
        "winsor_fixed": lambda: summary(
            metrics=[
                MetricSpec(
                    name="revenue", type="mean", winsorization=Winsorization(upper_value=6.0)
                )
            ]
        ),
        "winsor_percentile": lambda: summary(
            metrics=[
                MetricSpec(
                    name="revenue", type="mean", winsorization=Winsorization(upper_percentile=0.95)
                )
            ]
        ),
        "quantile": lambda: summary(
            metrics=[MetricSpec(name="revenue", type="quantile", quantile=0.5)]
        ),
        "quantile_observational": lambda: summary(
            metrics=[MetricSpec(name="revenue", type="quantile", quantile=0.5)],
            design=observational,
        ),
        "quantile_observational_breakouts": lambda: summary(
            metrics=[MetricSpec(name="revenue", type="quantile", quantile=0.5)],
            design=observational,
            breakouts=["country"],
        ),
        "quantile_observational_panel": lambda: panel(
            metrics=[MetricSpec(name="revenue", type="quantile", quantile=0.5)],
            design=observational,
        ),
        "observational_panel": lambda: panel(metrics=[MEAN], design=observational),
        "retention_summary": lambda: summary(
            metrics=[MetricSpec(name="revenue", type="retention", threshold_days=0)]
        ),
        "retention_panel": lambda: panel(
            metrics=[MetricSpec(name="revenue", type="retention", threshold_days=0)]
        ),
        "conversion_finite_sample": lambda: summary(
            metrics=[
                MetricSpec(
                    name="revenue",
                    value_column="converted",
                    type="conversion",
                    decision_method=Method(name="unadjusted", conversion_inference="finite_sample"),
                )
            ]
        ),
        "sequential_summary": lambda: summary(
            dated, metrics=[MEAN], design=half, plan=sequential, exposure_date="event_day"
        ),
        "sequential_summary_undated": lambda: summary(metrics=[MEAN], design=half, plan=sequential),
        "sequential_panel": lambda: panel(
            metrics=windowed, design=half, plan=sequential, observation_end=dt.date(2025, 1, 2)
        ),
        "always_valid_panel": lambda: panel(
            metrics=bounded, design=half, plan=always_valid, observation_end=dt.date(2025, 1, 2)
        ),
        "always_valid_mean": lambda: panel(
            metrics=windowed, design=half, plan=always_valid, observation_end=dt.date(2025, 1, 2)
        ),
        "sequential_cuped": lambda: summary(
            dated,
            metrics=[MetricSpec(name="revenue", type="mean", decision_method=cuped)],
            design=half,
            plan=sequential,
            exposure_date="event_day",
        ),
        "guardrail": lambda: summary(
            metrics=[
                MEAN,
                MetricSpec(
                    name="revenue_per_visit",
                    type="ratio",
                    numerator="revenue",
                    denominator="visits",
                    preferred_direction="increase",
                ),
            ],
            plan=AnalysisPlan(
                primary="revenue",
                guardrails=[ExperimentMetric(metric="revenue_per_visit", margin=0.1)],
            ),
        ),
    }


def frame_declarations() -> dict[str, Any]:
    """Each declaration of ``frames``, or the recorded refusal of its builder."""
    out = {}
    for name, build in frames().items():
        pair = attempt_pair(build)
        out[name] = pair[0] if isinstance(pair, tuple) else pair
        if isinstance(pair, tuple):
            pair[1].close()
    return out


@call(
    "runnable.declarations",
    "designs, plans, methods and metric options on frames: the whole preflight of each",
)
def runnable_declarations():
    return {
        name: outcome(experiment) if isinstance(experiment, Experiment) else experiment
        for name, experiment in frame_declarations().items()
    }


@call("runnable.declarations_views", "the same declarations under daily, as-of and breakout views")
def runnable_declarations_views():
    views = {
        "daily": View.daily(),
        "daily_values": View.daily(values=True),
        "asof": View.asof(),
        "asof_values": View.asof(values=True),
        "breakout": View.breakout(()),
        "triggered": View.overall(population="triggered"),
    }
    out = {}
    for name, experiment in frame_declarations().items():
        if not isinstance(experiment, Experiment):
            continue
        out[name] = {
            label: preflight(
                alone(experiment, view),
                "revenue",
                only=("randomized.unadjusted", "randomized.cuped", "observational.iptw"),
            )
            for label, view in views.items()
        }
    return out


@call(
    "runnable.declarations_run_agree",
    "what run() does for each of those declarations, on its own frame",
)
def runnable_declarations_run_agree():
    out = {}
    for name, build in frames().items():

        def body(b: Any = build) -> dict[str, Any]:
            experiment, reader = b()
            with reader:
                result = run(experiment, reader)
                frame = result.readout().to_frame(backend="polars")
                return {
                    "methods": sorted(set(frame["method"].to_list())),
                    "rows": frame.height,
                    "failures": sorted({str(code) for code in frame["failure_code"].to_list()}),
                    "restored": alike(
                        run(Experiment.from_json(experiment.to_json()), reader), result
                    ),
                }

        out[name] = attempt(body)
    return out


def option_table() -> dict[str, dict[str, Any]]:
    """Saved request options, by a short name: each documented option and values outside it."""
    cuped = Method.cuped(covariates="pre_revenue")
    prior = RelativeLiftPrior(distribution=Normal(mu=0.0, sigma=0.1))
    return {
        "none": {},
        "decision_unadjusted": {"decision_method": Method.unadjusted()},
        "decision_cuped": {"decision_method": cuped},
        "decision_cuped_payload": {"decision_method": cuped.model_dump(mode="json")},
        "decision_cuped_no_covariates": {"decision_method": Method.cuped()},
        "decision_multicovariate": {
            "decision_method": Method.cuped_multicovariate(covariates=["pre_revenue", "pre_visits"])
        },
        "decision_iptw": {"decision_method": Method(name="iptw")},
        "decision_unknown_name": {"decision_method": {"name": "bootstrap"}},
        "decision_not_a_method": {"decision_method": "cuped"},
        "sensitivity_cuped": {"sensitivity_methods": (cuped,)},
        "sensitivity_payloads": {"sensitivity_methods": [cuped.model_dump(mode="json")]},
        "sensitivity_empty": {"sensitivity_methods": ()},
        "sensitivity_duplicate": {"sensitivity_methods": (cuped, cuped)},
        "sensitivity_same_as_decision": {"sensitivity_methods": (Method.unadjusted(),)},
        "prior": {"prior": prior},
        "prior_payload": {"prior": prior.model_dump(mode="json")},
        "prior_normal": {"prior": Normal(mu=0.0, sigma=1.0)},
        "prior_none": {"prior": None},
        "prior_not_a_prior": {"prior": {"mean": 0}},
        "metrics_one": {"metrics": ["revenue"]},
        "metrics_other": {"metrics": ["converted"]},
        "metrics_all_reversed": {"metrics": list(reversed(KIND_NAMES))},
        "metrics_empty": {"metrics": []},
        "metrics_unknown": {"metrics": ["nowhere"]},
        "metrics_duplicate": {"metrics": ["revenue", "revenue"]},
        "metrics_object": {"metrics": [None]},
        "estimands_itt": {"estimands": ("itt",)},
        "estimands_late": {"estimands": ("late",)},
        "estimands_compliance": {"estimands": ("compliance",)},
        "estimands_itt_compliance": {"estimands": ("itt", "compliance")},
        "estimands_unknown": {"estimands": ("ate",)},
        "estimands_empty": {"estimands": ()},
        "value_scale_absolute": {"value_scale": {"revenue": "absolute"}},
        "value_scale_relative": {"value_scale": {"revenue": "relative"}},
        "value_scale_unknown_metric": {"value_scale": {"nowhere": "absolute"}},
        "value_scale_unknown_scale": {"value_scale": {"revenue": "log"}},
        "value_scale_empty": {"value_scale": {}},
        "exploratory_declared": {"exploratory_metrics": ["revenue"]},
        "exploratory_catalog": {"exploratory_metrics": ["purchases"]},
        "exploratory_unknown": {"exploratory_metrics": ["nowhere"]},
        "coherence_captured": {"coherence": "captured"},
        "coherence_live": {"coherence": "live"},
        "coherence_unknown": {"coherence": "eventual"},
        "store_none": {"store": None},
        "store_given": {"store": "results"},
        "unexpected": {"unexpected": True},
        "dimension": {"dimension": "country"},
        "completed_windows_only": {"completed_windows_only": True},
        "execution_context": {"_execution_context": None},
        "two_options": {"metrics": ["revenue"], "estimands": ("itt",)},
    }


def with_metric_object(options: dict[str, Any], experiment: Any) -> dict[str, Any]:
    """Replace the ``None`` stand-in of ``metrics_object`` by the declared metric's payload."""
    if options.get("metrics") == [None]:
        return {"metrics": [thawed(experiment.metrics["revenue"])]}
    return options


def thawed(value: Any) -> Any:
    """Frozen declaration containers as plain dicts and lists."""
    if isinstance(value, Mapping):
        return {key: thawed(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [thawed(item) for item in value]
    return value


def saved_options(
    experiment: Any, metric: str = "revenue", *, only: Sequence[str]
) -> dict[str, Any]:
    out = {}
    for name, options in option_table().items():

        def body(o: dict[str, Any] = options) -> dict[str, Any]:
            declaration = with_options(experiment, **with_metric_object(o, experiment))
            return {
                "preflight": preflight(declaration, metric, only=only),
                "round_trip": attempt(
                    lambda: Experiment.from_json(declaration.to_json()).hash() == declaration.hash()
                ),
                "spec_hash_changed": attempt(
                    lambda: declaration.analysis_spec_hash != experiment.analysis_spec_hash
                ),
                "hash_changed": attempt(lambda: declaration.hash() != experiment.hash()),
            }

        out[name] = attempt(body)
    return out


@call(
    "runnable.saved_options.summary",
    "each saved request option on a summary declaration: preflight and identity",
)
def runnable_saved_options_summary():
    experiment, _ = summary(plan=ROLES, breakouts=["country"])
    return saved_options(experiment, only=("randomized.unadjusted", "randomized.cuped"))


@call(
    "runnable.saved_options.definitions", "each saved request option on a definitions declaration"
)
def runnable_saved_options_definitions():
    with Paths(("definitions",)) as paths:
        return paths.each(
            lambda experiment, reader: saved_options(experiment, only=("randomized.unadjusted",))
        )["definitions"]


@call(
    "runnable.saved_options.switchback",
    "each saved request option on a switchback declaration: contrast refusals",
)
def runnable_saved_options_switchback():
    experiment, _ = switchback()
    return saved_options(experiment, only=("switchback.contrast", "randomized.unadjusted"))


@call(
    "runnable.saved_options.encouragement",
    "saved estimands and metrics on an encouragement declaration",
)
def runnable_saved_options_encouragement():
    experiment, _ = summary(
        design=Encouragement(
            control_group=C,
            uptake=UptakeSpec(fact="took_up"),
            exclusion_restriction=ExclusionRestriction(justification="only through uptake"),
        ),
        plan=ROLES,
    )
    chosen = {
        name: options
        for name, options in option_table().items()
        if name.startswith(("none", "estimands", "metrics", "two_options", "value_scale"))
    }
    chosen["compliance_with_metrics"] = {"estimands": ("compliance",), "metrics": ["revenue"]}
    chosen["compliance_with_unknown_metric"] = {
        "estimands": ("compliance",),
        "metrics": ["nowhere"],
    }
    chosen["compliance_with_empty_metrics"] = {"estimands": ("compliance",), "metrics": []}
    out = {}
    for name, options in chosen.items():
        declaration = with_options(experiment, **with_metric_object(options, experiment))
        out[name] = {
            "overall": preflight(declaration, "revenue", only=("randomized.unadjusted",)),
            "daily": preflight(
                alone(declaration, View.daily()), "revenue", only=("randomized.unadjusted",)
            ),
            "breakout": preflight(
                alone(declaration, View.breakout(())), "revenue", only=("randomized.unadjusted",)
            ),
        }
    fixed_scale = recapable(experiment, value_scale_overrides=False)
    out["source_without_value_scale_overrides"] = {
        name: preflight(
            with_options(fixed_scale, **options), "revenue", only=("randomized.unadjusted",)
        )
        for name, options in option_table().items()
        if name.startswith("value_scale")
    }
    return out


@call(
    "runnable.saved_options.views",
    "saved options that only some views accept: dimension, completed windows, coherence",
)
def runnable_saved_options_views():
    chosen = (
        "none",
        "decision_cuped",
        "prior",
        "estimands_itt",
        "value_scale_absolute",
        "coherence_live",
        "dimension",
        "completed_windows_only",
        "metrics_object",
        "exploratory_declared",
        "store_given",
    )
    views = {
        name: view
        for name, view in view_table().items()
        if name in ("overall", "daily", "daily_values", "asof", "asof_values", "breakout_all")
    }

    def body(experiment: Any, reader: Any) -> dict[str, Any]:
        table = option_table()
        return {
            option: {
                view_name: codes(
                    with_options(
                        alone(experiment, view), **with_metric_object(table[option], experiment)
                    ),
                    "revenue",
                )
                for view_name, view in views.items()
            }
            for option in chosen
        }

    with Paths(("panel", "definitions")) as paths:
        return paths.each(body)


@call(
    "runnable.metric_argument",
    "the metric argument: a declared name, a roster name, an object, an unknown name",
)
def runnable_metric_argument():
    experiment, reader = summary(plan=ROLES)
    revenue = next(metric for metric in metrics(experiment, reader) if metric.name == "revenue")
    narrowed = dataclasses.replace(experiment, metrics={"revenue": experiment.metrics["revenue"]})
    renamed = revenue.model_copy(update={"name": "undeclared"})
    only = ("randomized.unadjusted",)
    return {
        "declared_name": preflight(experiment, "revenue", only=only),
        "each_declared_name": {name: codes(experiment, name) for name in KIND_NAMES},
        "metric_object": preflight(experiment, revenue, only=only),
        "metric_object_equals_name": attempt(
            lambda: runnable(experiment, revenue) == runnable(experiment, "revenue")
        ),
        "metric_payload": preflight(experiment, thawed(experiment.metrics["revenue"]), only=only),
        "metric_spec": preflight(experiment, MEAN, only=only),
        "undeclared_object": preflight(experiment, renamed, only=only),
        "roster_name_not_in_metrics": preflight(narrowed, "converted", only=only),
        "narrowed_declared_name": preflight(narrowed, "revenue", only=only),
        "unknown_name": preflight(experiment, "nowhere", only=only),
        "empty_name": preflight(experiment, "", only=only),
        "none": preflight(experiment, None, only=only),
        "number": preflight(experiment, 7, only=only),
        "no_metric": refusal(lambda: runnable(experiment)),
        "not_an_experiment": refusal(lambda: runnable(experiment.to_json(), "revenue")),
        "keyword_names": attempt(
            lambda: runnable(exp=experiment, metric="revenue") == runnable(experiment, "revenue")
        ),
    }


def stripped(experiment: Any, **source_changes: Any) -> Any:
    """The declaration with its source's recorded capabilities removed, as an older file has it."""
    sources = tuple(
        dataclasses.replace(source, capabilities=None, **source_changes)
        for source in experiment.source_refs
    )
    return dataclasses.replace(experiment, source_refs=sources)


@call(
    "runnable.unknown", "no recorded capabilities: estimators report 'unknown', known refusals stay"
)
def runnable_unknown():
    experiment, _ = summary(plan=ROLES, breakouts=["country"])
    bare = stripped(experiment)
    reopened_bare = Experiment.from_json(bare.to_json())
    half = dataclasses.replace(
        experiment,
        source_refs=(
            experiment.source_refs[0],
            SourceReference("other", "warehouse://other"),
        ),
    )
    out = {
        "recorded": preflight(experiment, "revenue"),
        "stripped": preflight(bare, "revenue"),
        "stripped_reopened_equal": attempt(
            lambda: runnable(reopened_bare, "revenue") == runnable(bare, "revenue")
        ),
        "stripped_unknown_metric": preflight(bare, "nowhere"),
        "stripped_views": {
            name: codes(alone(bare, view), "revenue") for name, view in view_table().items()
        },
        "stripped_options": {
            name: codes(with_options(bare, **with_metric_object(options, bare)), "revenue")
            for name, options in option_table().items()
            if name
            in ("metrics_unknown", "unexpected", "value_scale_absolute", "decision_cuped", "prior")
        },
        "one_known_one_unknown_source": preflight(half, "revenue"),
        "one_known_one_unknown_daily": preflight(alone(half, View.daily()), "revenue"),
        "hand_built": preflight(hand_built(), "revenue"),
        "hand_built_unknown_metric": preflight(hand_built(), "nowhere"),
        "hand_built_views": {
            name: codes(hand_built(views=(view,)), "revenue") for name, view in view_table().items()
        },
        "hand_built_legacy_operation": codes(
            hand_built(views=(View.daily(),), operations={View.daily().hash(): "run_daily"}),
            "revenue",
        ),
        "hand_built_unknown_operation": preflight(
            hand_built(operations={View.overall().hash(): "run_everything"}), "revenue"
        ),
        "hand_built_wrong_operation": preflight(
            hand_built(views=(View.daily(),), operations={View.daily().hash(): "run_asof"}),
            "revenue",
        ),
        "hand_built_unsupported_mechanism": preflight(
            hand_built(design={"mechanism": "factorial"}), "revenue"
        ),
        "hand_built_options": {
            name: codes(hand_built(request_options=options), "revenue")
            for name, options in option_table().items()
            if name in ("metrics_unknown", "unexpected", "coherence_live", "metrics_one")
        },
    }
    for scheme in (
        "warehouse",
        "definitions",
        "artifact",
        "breakout",
        "moments",
        "switchback",
        "unit_panel",
        "unit_summary",
    ):
        declaration = hand_built(source_refs=(SourceReference("events", f"{scheme}://events"),))
        out[f"scheme.{scheme}"] = {
            "declared": codes(declaration, "revenue"),
            "undeclared": codes(declaration, "nowhere"),
        }
    out["no_scheme"] = codes(
        hand_built(source_refs=(SourceReference("events", "events"),)), "nowhere"
    )
    return out


def catalog_edit(experiment: Any, change: Callable[[dict[str, Any]], Any]) -> Any:
    """A saved declaration reopened after editing its recorded source declaration."""

    def apply(payload: dict[str, Any]) -> None:
        change(payload["analysis_context"])

    return Experiment.from_json(rewritten(experiment.to_json(), apply))


@call(
    "runnable.catalog_metrics",
    "a name the definitions could add: eligible, declared, ineligible, undecidable",
)
def runnable_catalog_metrics():
    only = ("randomized.unadjusted", "randomized.cuped")

    def body(experiment: Any, reader: Any) -> dict[str, Any]:
        def source(context: dict[str, Any]) -> dict[str, Any]:
            return context["source_declaration"]

        def catalog(context: dict[str, Any]) -> list[dict[str, Any]]:
            return source(context)["definitions"]["metrics"]

        def other_entity(context: dict[str, Any]) -> None:
            next(m for m in catalog(context) if m["name"] == "purchases")["entity"] = "session_id"

        def broken_metric(context: dict[str, Any]) -> None:
            next(m for m in catalog(context) if m["name"] == "purchases")["type"] = "histogram"

        def unit_missing(context: dict[str, Any]) -> None:
            for holder in (source(context), context):
                if isinstance(holder.get("experiment"), dict):
                    holder["experiment"].pop("unit", None)

        def duplicate_name(context: dict[str, Any]) -> None:
            catalog(context).append(dict(catalog(context)[-1]))

        edits: dict[str, Callable[[dict[str, Any]], Any]] = {
            "as_saved": lambda context: None,
            "other_entity": other_entity,
            "broken_metric": broken_metric,
            "broken_plan": lambda context: [
                holder["experiment"].__setitem__("plan", {"primary": 7})
                for holder in (source(context), context)
                if isinstance(holder.get("experiment"), dict)
            ],
            "unit_missing": unit_missing,
            "experiment_missing": lambda context: (
                source(context).pop("experiment", None),
                context.__setitem__("experiment", None),
            ),
            "catalog_not_a_list": lambda context: source(context)["definitions"].__setitem__(
                "metrics", "purchases"
            ),
            "catalog_entry_not_a_mapping": lambda context: catalog(context).append("purchases"),
            "catalog_entry_without_name": lambda context: catalog(context).append({"type": "mean"}),
            "catalog_empty": lambda context: catalog(context).clear(),
            "catalog_duplicate_name": duplicate_name,
            "definitions_missing": lambda context: source(context).pop("definitions"),
            "source_declaration_missing": lambda context: context.pop("source_declaration"),
            "configs_missing": lambda context: context.pop("configs"),
            "study_id_missing": lambda context: context.pop("study_id"),
        }
        out: dict[str, Any] = {
            "keys": {
                "analysis_context": sorted(experiment.analysis_context),
                "source_declaration": sorted(experiment.analysis_context["source_declaration"]),
                "catalog": [
                    metric["name"]
                    for metric in experiment.analysis_context["source_declaration"]["definitions"][
                        "metrics"
                    ]
                ],
            }
        }
        for name, change in edits.items():

            def edited(c: Any = change) -> dict[str, Any]:
                declaration = catalog_edit(experiment, c)
                return {
                    "catalog_name": preflight(declaration, "purchases", only=only),
                    "declared_name": codes(declaration, "revenue"),
                    "unknown_name": preflight(declaration, "nowhere", only=only),
                }

            out[name] = attempt(edited)
        bare = stripped(experiment)
        out["stripped"] = {
            "catalog_name": preflight(bare, "purchases", only=only),
            "unknown_name": preflight(bare, "nowhere", only=only),
        }
        out["stripped_scheme_moments"] = preflight(
            stripped(experiment, uri="moments://demo"), "purchases", only=only
        )
        out["views"] = {
            name: codes(alone(experiment, view), "purchases")
            for name, view in view_table().items()
            if name
            in ("overall", "daily", "daily_values", "asof", "breakout_all", "overall_triggered")
        }
        out["saved_exploratory_option"] = preflight(
            with_options(experiment, exploratory_metrics=["purchases"]), "purchases", only=only
        )
        out["saved_metrics_option"] = preflight(
            with_options(experiment, metrics=["revenue"]), "purchases", only=only
        )
        ad_hoc = {**thawed(experiment.metrics["revenue"]), "name": "ad_hoc"}
        out["saved_metric_object"] = {
            name: {
                "its_name": preflight(
                    with_options(alone(experiment, view), metrics=[ad_hoc]), "ad_hoc", only=only
                ),
                "declared_name": codes(
                    with_options(alone(experiment, view), metrics=[ad_hoc]), "revenue"
                ),
            }
            for name, view in view_table().items()
            if name in ("overall", "daily", "daily_values", "asof", "asof_values", "breakout_all")
        }
        return out

    with Paths(("definitions",)) as paths:
        return paths.each(body)["definitions"]


def recapable(experiment: Any, **changes: Any) -> Any:
    """The declaration with its sources' recorded capabilities re-declared by hand."""
    sources = tuple(
        dataclasses.replace(
            source, capabilities=dataclasses.replace(source.capabilities, **changes)
        )
        for source in experiment.source_refs
    )
    return dataclasses.replace(experiment, source_refs=sources)


TRIGGERED = DEFINITIONS.replace(
    "  - {name: enrolled, fact: page_view}\n",
    "  - {name: enrolled, fact: page_view}\n  - {name: visited, fact: visit}\n",
).replace("    exposure: enrolled\n", "    exposure: enrolled\n    trigger: visited\n")
REGISTERED = DEFINITIONS.replace(
    "    plan: {primary: revenue, secondaries: [revenue_per_visit, converted]}",
    "    allocation: {control: 0.5, treatment: 0.5}\n"
    "    allocation_scheme: independent\n"
    "    plan: {primary: revenue, inference: {kind: asymptotic_mean}}",
)
assert TRIGGERED != DEFINITIONS and REGISTERED != DEFINITIONS


@call(
    "runnable.triggered",
    "a declared trigger: triggered views on definitions, an artifact and moments; shared-capture metrics",
)
def runnable_triggered():
    only = ("randomized.unadjusted",)
    views = {
        name: view
        for name, view in view_table().items()
        if "triggered" in name or name in ("overall", "daily")
    }
    whole = View.overall(population="triggered")

    def body(experiment: Any, reader: Any) -> dict[str, Any]:
        capabilities = experiment.source_refs[0].capabilities
        out: dict[str, Any] = {
            "trigger_name": experiment.analysis_context.get("trigger_name"),
            "populations": sorted(capabilities.populations),
        }
        for name, view in views.items():
            declaration = alone(experiment, view)
            out[name] = {
                "preflight": preflight(declaration, "revenue", only=only),
                "run": attempt(
                    lambda d=declaration: type(run(d, reader).readout(d.views[0])).__name__
                ),
            }
        out["without_fixed_triggered"] = codes(
            alone(recapable(experiment, fixed_triggered=False), whole), "revenue"
        )
        assigned_only = recapable(experiment, populations=frozenset({"assigned"}))
        out["without_triggered_population"] = {
            name: codes(alone(assigned_only, view), "revenue") for name, view in views.items()
        }
        out["trigger_name_null"] = attempt(
            lambda: codes(
                catalog_edit(
                    alone(experiment, whole), lambda context: context.update(trigger_name=None)
                ),
                "revenue",
            )
        )
        out["trigger_name_not_recorded"] = attempt(
            lambda: codes(
                catalog_edit(alone(experiment, whole), lambda context: context.pop("trigger_name")),
                "revenue",
            )
        )
        shared = recapable(
            experiment, snapshot_required_metrics=("revenue",), roster_required_metrics=("revenue",)
        )
        out["shared_roster_metric"] = preflight(shared, "revenue", only=only)
        out["shared_roster_other_metric"] = preflight(shared, "converted", only=only)
        out["shared_metric_live"] = preflight(
            with_options(
                recapable(experiment, snapshot_required_metrics=("revenue",)), coherence="live"
            ),
            "revenue",
            only=only,
        )
        out["shared_metric_captured"] = preflight(
            recapable(experiment, snapshot_required_metrics=("revenue",)), "revenue", only=only
        )
        out["shared_round_trip"] = round_trip(shared)
        return out

    complete = dt.datetime(2025, 1, 3, tzinfo=dt.UTC)
    evidence = SourceSnapshotEvidence(
        observation_cutoff_ts=complete, complete_through_by_feed={"demo_events": complete}
    )
    with Paths(
        ("definitions", "artifact", "moments"),
        definitions_text=TRIGGERED,
        definitions_options={"source_snapshot_evidence": evidence},
        every_extension=True,
    ) as paths:
        out = paths.each(body)
    with Paths(("definitions",), definitions_text=TRIGGERED) as paths:
        out["definitions_without_snapshot_evidence"] = paths.each(
            lambda experiment, reader: {
                "overall_triggered": ran(alone(experiment, whole), reader),
                "preflight": codes(alone(experiment, whole), "revenue"),
            }
        )["definitions"]
    return out


@call(
    "runnable.registered",
    "a registered sequential plan: catalog metrics, as-of projection, breakouts, replayed moments",
)
def runnable_registered():
    only = ("randomized.unadjusted", "randomized.cuped")
    out: dict[str, Any] = {}

    def definitions_body(experiment: Any, reader: Any) -> dict[str, Any]:
        return {
            "declared": preflight(experiment, "revenue", only=only),
            "catalog_metric": preflight(experiment, "purchases", only=only),
            "catalog_metric_plan_not_a_mapping": attempt(
                lambda: preflight(
                    catalog_edit(experiment, lambda context: context.update(plan="none")),
                    "purchases",
                    only=only,
                )
            ),
            "sequential_capture": experiment.source_refs[0].capabilities.sequential_capture,
            "views": {
                name: codes(alone(experiment, view), "revenue")
                for name, view in view_table().items()
                if name
                in ("overall", "daily", "daily_values", "asof", "asof_values", "breakout_all")
            },
        }

    with Paths(("definitions",), definitions_text=REGISTERED) as paths:
        out["definitions"] = paths.each(definitions_body)["definitions"]

    half = Randomized(control_group=C, allocation={C: 0.5, T: 0.5}, allocation_scheme="independent")
    plan = AnalysisPlan(primary="revenue", inference=InferenceSpec(kind="asymptotic_mean"))
    windowed = [MetricSpec(name="revenue", type="mean", window_days=1)]

    def panel_body() -> dict[str, Any]:
        experiment, reader = panel(
            metrics=windowed,
            design=half,
            plan=plan,
            observation_end=dt.date(2025, 1, 2),
            breakouts=["country"],
        )
        reader.close()
        return {
            "sequential_capture": experiment.source_refs[0].capabilities.sequential_capture,
            "breakout_country": preflight(
                alone(experiment, View.breakout((COUNTRY,))), "revenue", only=only
            ),
            "breakout_all": preflight(alone(experiment, View.breakout(())), "revenue", only=only),
            "breakout_triggered": codes(
                alone(experiment, View.breakout((COUNTRY,), population="triggered")), "revenue"
            ),
            "asof": preflight(alone(experiment, View.asof()), "revenue", only=only),
            "asof_without_sequential_capture": preflight(
                alone(recapable(experiment, sequential_capture="none"), View.asof()),
                "revenue",
                only=only,
            ),
            "overall_without_sequential_capture": preflight(
                recapable(experiment, sequential_capture="none"), "revenue", only=only
            ),
        }

    out["panel"] = attempt(panel_body)

    def replay_body() -> dict[str, Any]:
        experiment, reader = sequential_panel()
        capture_sequential(experiment, reader, finalized=True, as_of=1)
        with TemporaryDirectory() as directory:
            export_moments(experiment, reader, Path(directory) / "moments.parquet")
            rows = pl.read_parquet(Path(directory) / "moments.parquet").to_dicts()
        replayed, replay_reader = from_moments(
            rows, metrics=windowed, control="control", experiment_id="frame"
        )
        return {
            "with_a_plan_argument": refusal(
                lambda: from_moments(
                    rows, metrics=windowed, control="control", experiment_id="frame", plan=plan
                )
            ),
            **brief(replayed),
            "sequential_capture": replayed.source_refs[0].capabilities.sequential_capture,
            "round_trip": round_trip(replayed),
            "views": {
                name: codes(alone(replayed, view), "revenue")
                for name, view in view_table().items()
                if name in ("overall", "asof", "asof_triggered", "asof_values", "daily")
            },
            "run": ran(replayed, replay_reader),
            "run_asof": ran(alone(replayed, View.asof()), replay_reader),
        }

    out["replayed_moments"] = attempt(replay_body)
    return out


def coin_flip(probability: Any) -> Any:
    """A switchback frame declaration under a per-window coin flip."""
    assignment = SwitchbackAssignment(
        sequence=BernoulliWindowOrder(
            probability_treated=probability, independence_unit="unit_cycle"
        ),
        window=SwitchbackWindow(
            washout_steps=0, observation_steps=1, carryover_order=0, burnout_steps=0
        ),
    )
    # A coin flip assigns each window alone: one period per cycle.
    rows = [
        {**row, "group": (C, T)[(row["cycle"] * 3 + int(row["unit"][1:]) * 5) % 7 % 2]}
        for row in switchback_rows()
        if row["period"] == 0
    ]
    experiment, reader = switchback(rows, assignment=assignment)
    reader.close()
    return experiment


def as_warehouse_switchback(experiment: Any) -> Any:
    """A switchback declaration whose source is declared as a captured warehouse switchback."""
    template = summary()[0].source_refs[0].capabilities
    declared = dataclasses.replace(template, kind="switchback", capture="snapshot")
    return dataclasses.replace(
        experiment,
        source_refs=(dataclasses.replace(experiment.source_refs[0], capabilities=declared),),
    )


@call(
    "runnable.declared_switchback_source",
    "a switchback declaration with a hand-declared warehouse source: live reads, references, window law",
)
def runnable_declared_switchback_source():
    only = ("switchback.contrast",)
    frame, _ = switchback()
    declared = as_warehouse_switchback(frame)

    def referenced(reference: Any) -> Any:
        def change(payload: dict[str, Any]) -> None:
            payload["analysis_context"]["context"]["contrast_references"] = {"revenue": reference}

        return Experiment.from_json(rewritten(declared.to_json(), change))

    def law(probability: Any) -> Any:
        def change(payload: dict[str, Any]) -> None:
            payload["design"]["assignment"]["sequence"]["probability_treated"] = probability

        return Experiment.from_json(
            rewritten(as_warehouse_switchback(coin_flip(0.5)).to_json(), change)
        )

    return {
        "context_keys": attempt(lambda: sorted(frame.analysis_context["context"])),
        "frame_source": {
            "capabilities": frame.source_refs[0].capabilities is None,
            "preflight": preflight(frame, "revenue", only=only),
            "live": preflight(with_options(frame, coherence="live"), "revenue", only=only),
        },
        "declared": preflight(declared, "revenue", only=only),
        "declared_round_trip": round_trip(declared),
        "declared_live": preflight(with_options(declared, coherence="live"), "revenue", only=only),
        "declared_captured": preflight(
            with_options(declared, coherence="captured"), "revenue", only=only
        ),
        "declared_live_and_arm_estimator": codes(
            with_options(declared, coherence="live"), "revenue"
        ),
        "default_reference": attempt(
            lambda: preflight(referenced({"kind": "unit_t_approximation"}), "revenue", only=only)
        ),
        "other_reference": attempt(
            lambda: preflight(referenced({"kind": "randomization"}), "revenue", only=only)
        ),
        "other_reference_on_frame_source": attempt(
            lambda: preflight(stripped(referenced({"kind": "randomization"})), "revenue", only=only)
        ),
        "coin_flip_frame": attempt(lambda: preflight(coin_flip(0.5), "revenue", only=only)),
        "coin_flip_declared": attempt(
            lambda: preflight(as_warehouse_switchback(coin_flip(0.5)), "revenue", only=only)
        ),
        "coin_flip_declared_per_arm": attempt(
            lambda: preflight(law({"treatment": 0.3, "other": 0.3}), "revenue", only=only)
        ),
        "coin_flip_declared_one_arm_mapping": attempt(
            lambda: preflight(law({"treatment": 0.5}), "revenue", only=only)
        ),
    }


@call(
    "runnable.resolve",
    "kernel.resolve(estimator, experiment, metric): one estimator's refusals; an unknown estimator",
)
def runnable_resolve():
    experiment, _ = summary(plan=ROLES)
    contrast, _ = switchback()
    table = runnable(experiment, "revenue")

    def listed(estimator: Any, declaration: Any, metric: Any = "revenue") -> Any:
        return attempt(lambda: [raised(error) for error in resolve(estimator, declaration, metric)])

    def pairs(errors: Any) -> list[Any]:
        return [(error.code, error.context) for error in errors]

    return {
        "equals_runnable": {
            name: attempt(
                lambda n=name: (
                    pairs(resolve(n, experiment, "revenue")) == pairs(table[n].static_refusals)
                )
            )
            for name in table
        },
        "returns": attempt(
            lambda: type(resolve("randomized.unadjusted", experiment, "revenue")).__name__
        ),
        "unadjusted": listed("randomized.unadjusted", experiment),
        "iptw": listed("observational.iptw", experiment),
        "unknown_estimator": listed("made.up", experiment),
        "unknown_estimator_daily": listed("made.up", alone(experiment, View.daily())),
        "contrast_on_arm_experiment": listed("switchback.contrast", experiment),
        "contrast": listed("switchback.contrast", contrast),
        "arm_on_contrast": listed("randomized.unadjusted", contrast),
        "unknown_on_contrast": listed("made.up", contrast),
        "unknown_metric_name": listed("randomized.unadjusted", experiment, "nowhere"),
        "metric_object": listed("randomized.cuped_multicovariate", experiment, frame_metric()),
        "hand_built": listed("randomized.unadjusted", hand_built()),
        "no_estimator": listed(None, experiment),
    }


@call(
    "runnable.older_file",
    "a saved declaration missing recorded parts: accepted arguments, configs, plan, context",
)
def runnable_older_file():
    only = ("randomized.unadjusted",)
    built, _ = panel(plan=ROLES, breakouts=["country"])
    views = {
        name: view
        for name, view in view_table().items()
        if name in ("overall", "daily", "daily_values", "asof", "asof_values", "breakout_all")
    }
    options = {
        name: value
        for name, value in option_table().items()
        if name in ("none", "value_scale_absolute", "unexpected", "dimension", "coherence_live")
    }

    def malformed(context: dict[str, Any]) -> None:
        context["configs"][0]["metric"] = "revenue"

    def nameless(context: dict[str, Any]) -> None:
        context["configs"][0]["metric"].pop("name")

    edits: dict[str, Callable[[dict[str, Any]], Any]] = {
        "operation_parameters": lambda context: context.pop("operation_parameters"),
        "configs": lambda context: context.pop("configs"),
        "plan": lambda context: context.pop("plan"),
        "study_id": lambda context: context.pop("study_id"),
        "cluster": lambda context: context.pop("cluster"),
        "source_name": lambda context: context.pop("source_name"),
        "source_declaration": lambda context: context.pop("source_declaration"),
        "everything": lambda context: context.clear(),
        "configs_metric_not_a_mapping": malformed,
        "configs_metric_without_name": nameless,
        "configs_not_a_list": lambda context: context.update(configs="none"),
    }
    out: dict[str, Any] = {}
    for name, change in edits.items():

        def body(c: Any = change) -> dict[str, Any]:
            older = catalog_edit(built, c)
            return {
                "declared_name": preflight(older, "revenue", only=only),
                "unknown_name": preflight(older, "nowhere", only=only),
                "views": {
                    label: codes(alone(older, view), "revenue") for label, view in views.items()
                },
                "hash_changed": older.hash() != built.hash(),
                "spec_hash_changed": older.analysis_spec_hash != built.analysis_spec_hash,
            }

        out[f"without.{name}"] = attempt(body)
    bare = catalog_edit(built, edits["operation_parameters"])
    fixed_scale = recapable(bare, value_scale_overrides=False)
    out["without.operation_parameters.source_without_value_scale_overrides"] = {
        option: {
            label: codes(with_options(alone(fixed_scale, view), **value), "revenue")
            for label, view in views.items()
        }
        for option, value in options.items()
        if option in ("none", "value_scale_absolute")
    }
    out["without.operation_parameters.options"] = {
        option: {
            label: codes(with_options(alone(bare, view), **value), "revenue")
            for label, view in views.items()
        }
        for option, value in options.items()
    }
    return out


@call(
    "source.capabilities",
    "recorded capabilities in the saved payload: per builder, defaults omitted, hand-declared values kept",
)
def source_capabilities():
    def body(experiment: Any, reader: Any) -> dict[str, Any]:
        source = experiment.source_refs[0]
        if source.capabilities is None:
            return {"capabilities": None}
        payload = source.canonical_payload()["capabilities"]
        return {
            "payload": payload,
            "keys": sorted(payload),
            "round_trip": SourceReference.from_payload(
                json.loads(json.dumps(norm_json(source.canonical_payload())))
            )
            == source,
        }

    with Paths() as paths:
        out: dict[str, Any] = {"builders": paths.each(body)}
    experiment, _ = summary(plan=ROLES)
    base = experiment.source_refs[0]
    declared: dict[str, Any] = {
        "value_scale_overrides": (True, False, None),
        "fixed_triggered": (True, False, None),
        "windowed_breakout_quantiles": (True, False, None),
        "temporal_quantiles": (True, False, None),
        "temporal_clusters": (True, False, None),
        "dimensioned_daily_metrics": ("declared", "any", None),
        "grain_route": ("build a panel", "", None),
        "snapshot_required_metrics": (("revenue",), ()),
        "roster_required_metrics": (("revenue",), ()),
        "breakouts": (("country",), ("tier", "country")),
        "available_covariates": (frozenset({"pre_revenue"}), frozenset(), None),
        "sequential_capture": ("construction", "asof", "replay", "none"),
        "capture": ("snapshot", "immutable", "live"),
        "kind": ("unit_summary", "moments", "warehouse"),
    }
    out["hand_declared"] = {}
    for field, values in declared.items():
        for value in values:

            def one(f: str = field, v: Any = value) -> dict[str, Any]:
                source = dataclasses.replace(
                    base, capabilities=dataclasses.replace(base.capabilities, **{f: v})
                )
                changed = dataclasses.replace(experiment, source_refs=(source,))
                payload = source.canonical_payload()["capabilities"]
                return {
                    "written": payload.get(f, "<omitted>"),
                    "effective": getattr(source.capabilities, f),
                    "equal_to_builder": source == base,
                    "payload_round_trip": SourceReference.from_payload(
                        json.loads(json.dumps(norm_json(source.canonical_payload())))
                    )
                    == source,
                    "experiment_round_trip_equal": Experiment.from_json(changed.to_json())
                    == changed,
                    "hash_changed": changed.hash() != experiment.hash(),
                    "spec_hash_changed": changed.analysis_spec_hash
                    != experiment.analysis_spec_hash,
                    "first_refusals": codes(changed, "revenue")["randomized.unadjusted"],
                }

            out["hand_declared"][
                f"{field}={value!r}"
                if not isinstance(value, frozenset)
                else f"{field}={sorted(value)!r}"
            ] = attempt(one)
    return out


@call("runnable.status", "Runnable: defaults, equality by refusal code and context, immutability")
def runnable_status():
    experiment, _ = summary(plan=ROLES)
    table = runnable(experiment, "revenue")
    again = runnable(Experiment.from_json(experiment.to_json()), "revenue")
    entry = table["observational.iptw"]

    def assign() -> None:
        entry.unknown = ("x",)

    return {
        "default": status(Runnable()),
        "default_equal": Runnable() == Runnable(),
        "default_repr": repr(Runnable()),
        "positional": attempt(
            lambda: status(Runnable((), ("sample floors",), ("source.capabilities",)))
        ),
        "equal_across_calls": table == again,
        "entries_are_distinct_objects": table["observational.iptw"]
        is not again["observational.iptw"],
        "refusals_are_distinct_objects": entry.static_refusals[0]
        is not again["observational.iptw"].static_refusals[0],
        "unequal_to_other_estimator": entry != table["randomized.unadjusted"],
        "unequal_to_tuple": entry != (entry.static_refusals, entry.deferred_checks, entry.unknown),
        "assignment": refusal(assign),
        "python_hash": refusal(lambda: hash(entry)),
        "pickle_equal": attempt(lambda: pickle.loads(pickle.dumps(entry)) == entry),
        "deepcopy_equal": attempt(lambda: copy.deepcopy(entry) == entry),
        "refusal_survives_pickle": attempt(
            lambda: raised(pickle.loads(pickle.dumps(entry.static_refusals[0])))
        ),
        "table_type": type(table).__name__,
        "entry_types": sorted({type(item).__name__ for item in table.values()}),
    }


# --------------------------------------------------------------------------------------
# run(experiment, reader): view selection, reader matching, saved request options
# --------------------------------------------------------------------------------------


def essentials(result: Any) -> Any:
    """The rows of a run in execution order: each cell's view, metric, arm and estimate."""

    def body() -> list[dict[str, Any]]:
        frame = result.to_frame(backend="polars")
        keep = [
            name
            for name in ("scope_view", "scope_values", "metric", "group_id", "method", "estimand")
            if name in frame.columns
        ]
        numbers = [
            name for name in ("lift", "p_value", "value", "failure_code") if name in frame.columns
        ]
        return frame.select([*keep, *numbers]).to_dicts()

    return attempt(body)


def ran(experiment: Any, reader: Any, **options: Any) -> Any:
    """A run reduced to its identities, its rows in order and its verdicts."""

    def body() -> dict[str, Any]:
        result = run(experiment, reader, **options)
        return {
            "analysis_spec_hash": result.run.analysis_spec_hash,
            "execution_identity_hash": result.run.execution_identity_hash,
            "rows": essentials(result),
            "verdicts": [
                (cell.role, cell.status, cell.reason_codes) for cell in result.decisions.cells
            ],
        }

    return attempt(body)


@call(
    "run.view_selection",
    "run(views=): declaration order, one capture; empty, duplicate, undeclared refuse",
)
def run_view_selection():
    built, reader = panel(plan=ROLES, breakouts=["country"])
    overall = built.views[0]
    daily, values, asof = View.daily(), View.daily(values=True), View.asof()
    by_country = View.breakout((COUNTRY,))
    experiment = built.with_views(daily, values, asof, by_country)
    everything = run(experiment, reader)

    def kinds(result: Any, views: Sequence[Any]) -> dict[str, Any]:
        return {
            f"{view.view}{'.values' if view.values else ''}": attempt(
                lambda v=view: type(result.readout(v)).__name__
            )
            for view in views
        }

    def narrowed_equal(*views: Any) -> Any:
        return attempt(
            lambda: (
                run(experiment, reader, views=views).run.analysis_spec_hash
                == run(
                    dataclasses.replace(built, views=tuple(views)), reader
                ).run.analysis_spec_hash
            )
        )

    return {
        "all": ran(experiment, reader),
        "all_readout_types": kinds(everything, experiment.views),
        "readout_default": attempt(lambda: type(everything.readout()).__name__),
        "views_none": attempt(lambda: alike(run(experiment, reader, views=None), everything)),
        "all_selected_equals_default": attempt(
            lambda: alike(run(experiment, reader, views=experiment.views), everything)
        ),
        "only_overall": ran(experiment, reader, views=(overall,)),
        "only_daily": ran(experiment, reader, views=(daily,)),
        "only_values": ran(experiment, reader, views=(values,)),
        "reversed_selection": ran(experiment, reader, views=(by_country, asof, daily)),
        "reversed_equals_declared_order": attempt(
            lambda: alike(
                run(experiment, reader, views=(by_country, asof, daily)),
                run(experiment, reader, views=(daily, asof, by_country)),
            )
        ),
        "a_list": attempt(lambda: len(run(experiment, reader, views=[daily]).cells)),
        "an_equal_view_object": attempt(
            lambda: len(run(experiment, reader, views=(View(view="daily"),)).cells)
        ),
        "unselected_readout": attempt(
            lambda: type(run(experiment, reader, views=(daily,)).readout(asof)).__name__
        ),
        "unselected_default_readout": attempt(
            lambda: type(run(experiment, reader, views=(daily,)).readout()).__name__
        ),
        "undeclared_readout": attempt(
            lambda: type(everything.readout(View.asof(values=True))).__name__
        ),
        "selection_spec_hash_equals_narrowed": {
            "daily": narrowed_equal(daily),
            "overall_daily": narrowed_equal(overall, daily),
        },
        "selection_changes_spec_hash": attempt(
            lambda: (
                run(experiment, reader, views=(daily,)).run.analysis_spec_hash
                != everything.run.analysis_spec_hash
            )
        ),
        "empty": refusal(lambda: run(experiment, reader, views=())),
        "duplicate": refusal(lambda: run(experiment, reader, views=(daily, daily))),
        "undeclared": refusal(lambda: run(experiment, reader, views=(View.asof(values=True),))),
        "declared_and_undeclared": refusal(
            lambda: run(experiment, reader, views=(daily, View.switchback()))
        ),
        "undeclared_on_builder_experiment": refusal(lambda: run(built, reader, views=(daily,))),
        "not_views": refusal(lambda: run(experiment, reader, views=("daily",))),
        "a_single_view": refusal(lambda: run(experiment, reader, views=daily)),
        "view_hashes": refusal(lambda: run(experiment, reader, views=(daily.hash(),))),
    }


@call(
    "run.reader_match",
    "run(): the experiment must be the reader's; readers of identical builders interchange",
)
def run_reader_match():
    experiment, reader = summary(plan=ROLES)
    twin_experiment, twin_reader = summary(plan=ROLES)
    other_rows = [{**row, "revenue": row["revenue"] * 2} for row in unit_rows()]
    _, other_data = summary(pl.DataFrame(other_rows), plan=ROLES)
    different, different_reader = summary(metrics=[MEAN])
    restored = Experiment.from_json(experiment.to_json())
    source = experiment.source_refs[0]
    closed_experiment, closed = summary(plan=ROLES)
    closed.close()

    def changed(**fields: Any) -> Any:
        return dataclasses.replace(experiment, **fields)

    def resourced(**fields: Any) -> Any:
        return changed(source_refs=(dataclasses.replace(source, **fields),))

    registered = Registration(registration_hash="f" * 64)
    retyped = {
        **thawed(experiment.metrics),
        "revenue": {**thawed(experiment.metrics["revenue"]), "aggregation": "count"},
    }
    with reader as entered:
        inside = ran(experiment, reader)
        entered_is_reader = entered is reader
    return {
        "inside_with_block": inside,
        "with_returns_reader": entered_is_reader,
        "after_with_block": refusal(lambda: run(experiment, reader)),
        "reader_repr_closed": attempt(lambda: (reader.closed, closed.closed, twin_reader.closed)),
        "twin_reader": ran(experiment, twin_reader),
        "twin_experiment_equal": twin_experiment == experiment,
        "reader_holding_other_rows": ran(experiment, other_data),
        "restored": attempt(
            lambda: alike(run(restored, twin_reader), run(experiment, twin_reader))
        ),
        "metric_subset": ran(
            changed(metrics={"revenue": experiment.metrics["revenue"]}), twin_reader
        ),
        "saved_options_free": ran(with_options(experiment, metrics=["converted"]), twin_reader),
        "experiment_id": refusal(lambda: run(changed(experiment_id="other"), twin_reader)),
        "design": refusal(
            lambda: run(
                changed(design={**thawed(experiment.design), "control_group": T}), twin_reader
            )
        ),
        "registration": refusal(lambda: run(changed(registration=registered), twin_reader)),
        "analysis_context": refusal(
            lambda: run(
                changed(
                    analysis_context={**thawed(experiment.analysis_context), "cluster": "store"}
                ),
                twin_reader,
            )
        ),
        "metric_definition": refusal(lambda: run(changed(metrics=retyped), twin_reader)),
        "metric_added": refusal(
            lambda: run(
                changed(metrics={**thawed(experiment.metrics), "extra": REVENUE_PAYLOAD}),
                twin_reader,
            )
        ),
        "first_difference_wins": refusal(
            lambda: run(changed(experiment_id="other", registration=registered), twin_reader)
        ),
        "other_builder_experiment": refusal(lambda: run(different, twin_reader)),
        "other_builder_reader": refusal(lambda: run(experiment, different_reader)),
        "source_name": refusal(lambda: run(resourced(name="other"), twin_reader)),
        "source_uri": refusal(lambda: run(resourced(uri="unit_summary://other"), twin_reader)),
        "source_digest": refusal(lambda: run(resourced(expected_digest="0" * 64), twin_reader)),
        "source_digest_missing": refusal(lambda: run(resourced(expected_digest=None), twin_reader)),
        "source_schema": refusal(
            lambda: run(resourced(schema={"revenue": "float64"}), twin_reader)
        ),
        "source_version": refusal(lambda: run(resourced(declaration_version=2), twin_reader)),
        "source_capabilities_missing": refusal(lambda: run(stripped(experiment), twin_reader)),
        "source_capabilities_changed": refusal(
            lambda: run(
                resourced(
                    capabilities=dataclasses.replace(source.capabilities, breakouts=("country",))
                ),
                twin_reader,
            )
        ),
        "second_source": refusal(
            lambda: run(
                changed(source_refs=(source, SourceReference("other", "warehouse://other"))),
                twin_reader,
            )
        ),
        "closed_reader": refusal(lambda: run(closed_experiment, closed)),
        "closed_twice": refusal(closed.close),
        "no_reader": refusal(lambda: run(experiment, None)),
        "experiment_as_reader": refusal(lambda: run(experiment, experiment)),
        "frame_as_reader": refusal(lambda: run(experiment, pl.DataFrame(unit_rows()))),
        "reader_as_experiment": refusal(lambda: run(twin_reader, twin_reader)),
        "json_as_experiment": refusal(lambda: run(experiment.to_json(), twin_reader)),
        "preflight_needs_no_reader": preflight(
            closed_experiment, "revenue", only=("randomized.unadjusted",)
        ),
    }


@call(
    "run.saved_options",
    "saved request options at run: applied, replaced by call-time options, or refused",
)
def run_saved_options():
    prior = RelativeLiftPrior(distribution=Normal(mu=0.0, sigma=0.1))
    cuped = Method.cuped(covariates="pre_revenue")
    experiment, reader = summary(
        metrics=[
            MetricSpec(name="revenue", type="mean", prior=prior),
            MetricSpec(name="converted", type="conversion"),
        ],
        plan=AnalysisPlan(primary="revenue", secondaries=["converted"]),
    )
    base = run(experiment, reader)

    def saved(**options: Any) -> Any:
        return with_options(experiment, **options)

    def frame(result: Any) -> Any:
        return result.readout().to_frame(backend="polars")

    def posterior(result: Any) -> list[Any]:
        return frame(result)["posterior_available"].to_list()

    return {
        "none": ran(experiment, reader),
        "saved_metrics": ran(saved(metrics=["converted"]), reader),
        "call_metrics_replace_saved": ran(
            saved(metrics=["converted"]), reader, metrics=["revenue"]
        ),
        "saved_equals_call_metrics": attempt(
            lambda: alike(
                run(saved(metrics=["converted"]), reader),
                run(experiment, reader, metrics=["converted"]),
            )
        ),
        "saved_decision_method": ran(saved(decision_method=cuped), reader),
        "saved_decision_method_payload": ran(
            saved(decision_method=cuped.model_dump(mode="json")), reader
        ),
        "saved_sensitivity_methods": ran(saved(sensitivity_methods=(cuped,)), reader),
        "call_sensitivity_replaces_saved": ran(
            saved(sensitivity_methods=(cuped,)), reader, sensitivity_methods=()
        ),
        "declared_prior": attempt(lambda: posterior(base)),
        "saved_prior_none": attempt(lambda: posterior(run(saved(prior=None), reader))),
        "call_prior_none": attempt(lambda: posterior(run(experiment, reader, prior=None))),
        "saved_prior_none_call_prior": attempt(
            lambda: posterior(run(saved(prior=None), reader, prior=prior))
        ),
        "saved_prior_payload": attempt(
            lambda: posterior(run(saved(prior=prior.model_dump(mode="json")), reader))
        ),
        "saved_estimands_itt": ran(saved(estimands=("itt",)), reader),
        "saved_estimands_late": ran(saved(estimands=("late",)), reader),
        "saved_value_scale": ran(saved(value_scale={"revenue": "absolute"}), reader),
        "saved_coherence_captured": ran(saved(coherence="captured"), reader),
        "saved_coherence_live": ran(saved(coherence="live"), reader),
        "call_coherence_live": ran(experiment, reader, coherence="live"),
        "saved_live_call_captured": ran(saved(coherence="live"), reader, coherence="captured"),
        "saved_live_call_live_equals_saved": attempt(
            lambda: (
                run(saved(coherence="live"), reader, coherence="live").run.analysis_spec_hash
                == run(saved(coherence="live"), reader).run.analysis_spec_hash
            )
        ),
        "call_captured_equals_omitted": attempt(
            lambda: (
                run(experiment, reader, coherence="captured").run.analysis_spec_hash
                == base.run.analysis_spec_hash
            )
        ),
        "saved_store_none": ran(saved(store=None), reader),
        "saved_store": ran(saved(store="results"), reader),
        "saved_unexpected": ran(saved(unexpected=True), reader),
        "saved_exploratory": ran(saved(exploratory_metrics=["converted"]), reader),
        "saved_unknown_metric": ran(saved(metrics=["nowhere"]), reader),
        "saved_empty_metrics": ran(saved(metrics=[]), reader),
        "population_assigned": ran(experiment, reader, population="assigned"),
        "population_triggered": ran(experiment, reader, population="triggered"),
        "population_matches_triggered_view": ran(
            alone(experiment, View.overall(population="triggered")), reader, population="triggered"
        ),
        "population_differs_from_one_view": ran(
            experiment.with_views(View.overall(population="triggered")),
            reader,
            population="assigned",
        ),
        "population_matches_selected_view": ran(
            experiment.with_views(View.overall(population="triggered")),
            reader,
            views=(experiment.views[0],),
            population="assigned",
        ),
        "unknown_keyword": refusal(lambda: run(experiment, reader, horizon=3)),
    }


# --------------------------------------------------------------------------------------
# State between calls: saved files, the offline catalog, a captured checkpoint
# --------------------------------------------------------------------------------------


def scrubbed(value: Any, root: Path) -> Any:
    """Recorded output with the temporary directory's path replaced by ``<tmp>``."""
    needles = sorted({str(root), str(root.resolve())}, key=len, reverse=True)

    def clean(item: Any) -> Any:
        if isinstance(item, str):
            for needle in needles:
                item = item.replace(needle, "<tmp>")
            return item
        if isinstance(item, dict):
            return {clean(key): clean(inner) for key, inner in item.items()}
        if isinstance(item, list):
            return [clean(inner) for inner in item]
        return item

    return clean(value)


def in_tmp(body: Callable[[Path], Any]) -> Any:
    """Record ``body(root)`` on a fresh temporary directory."""
    with TemporaryDirectory() as name:
        root = Path(name).resolve()
        return scrubbed(attempt(lambda: body(root)), root)


@call(
    "state.saved_file",
    "a declaration saved, reopened, extended and saved again, then run and its results reopened",
)
def state_saved_file():
    def body(root: Path) -> dict[str, Any]:
        out: dict[str, Any] = {}
        built, first_reader = panel(plan=ROLES, breakouts=["country"])
        first_reader.close()
        (root / "one.json").write_text(built.to_json(), encoding="utf-8")
        out["step1_built"] = brief(built)

        one = Experiment.from_json((root / "one.json").read_text(encoding="utf-8"))
        two_declared = one.with_views(View.daily())
        (root / "two.json").write_text(two_declared.to_json(), encoding="utf-8")
        out["step2_extended"] = {**brief(two_declared), "reopened_equal": one == built}

        two = Experiment.from_json((root / "two.json").read_bytes())
        three_declared = two.with_views(View.daily(values=True), View.breakout((COUNTRY,)))
        (root / "three.json").write_text(three_declared.to_json(), encoding="utf-8")
        out["step3_extended_again"] = {
            **brief(three_declared),
            "reopened_equal": two == two_declared,
            "preflight": codes(three_declared, "revenue"),
        }

        three = Experiment.from_json((root / "three.json").read_text(encoding="utf-8"))
        _, reader = panel(plan=ROLES, breakouts=["country"])
        store = ParquetResultsStore(root / "results")
        result = run(three, reader, results_store=store, run_id="first")
        handle = store.open_run(result.run.experiment_id, result.run.analysis_spec_hash, "first")
        again = RunResult.from_handle(handle, registration=three.registration)
        out["step4_run_and_reopen"] = {
            "rows": essentials(result),
            "analysis_spec_hash": result.run.analysis_spec_hash,
            "spec_hash_is_declared": result.run.analysis_spec_hash == three.analysis_spec_hash,
            "execution_hash_is_declared": result.run.execution_identity_hash
            == three.execution_identity_hash,
            "registration_hash_is_declared": result.run.registration_hash
            == three.registration.registration_hash,
            "reopened_cells_equal": again.cells == result.cells,
            "reopened_decisions_equal": again.decisions == result.decisions,
        }
        out["step5_same_run_id_again"] = refusal(
            lambda: run(three, reader, results_store=store, run_id="first")
        )
        out["step5_second_run"] = attempt(
            lambda: alike(run(three, reader, results_store=store, run_id="second"), result)
        )
        out["step5_already_declared"] = refusal(lambda: three.with_views(View.daily()))

        # Sequences that must be refused.
        out["older_file_lacks_the_view"] = refusal(lambda: run(one, reader, views=(View.daily(),)))
        out["older_file_still_runs"] = attempt(lambda: len(run(one, reader).cells))
        out["older_file_registration_opens_results"] = attempt(
            lambda: (
                RunResult.from_handle(handle, registration=one.registration).cells == result.cells
            )
        )
        saved = (root / "three.json").read_text(encoding="utf-8")

        def edited(change: Callable[[dict[str, Any]], Any]) -> Any:
            return Experiment.from_json(rewritten(saved, change))

        edits: dict[str, Callable[[dict[str, Any]], Any]] = {
            "design": lambda payload: payload["design"].update(control_group=T),
            "metric": lambda payload: payload["metrics"]["revenue"].update(aggregation="count"),
            "registration": lambda payload: payload["registration"].update(
                registration_hash="f" * 64
            ),
            "plan": lambda payload: payload["analysis_context"]["plan"].update(alpha=0.01),
            "experiment_id": lambda payload: payload.update(experiment_id="other"),
            "source_digest": lambda payload: payload["source_refs"][0].update(
                expected_digest="0" * 64
            ),
            "source_capabilities": lambda payload: payload["source_refs"][0]["capabilities"].update(
                breakouts=["country", "tier"]
            ),
            "views_reordered": lambda payload: payload["scopes"].reverse(),
            "request_options": lambda payload: payload["request_options"].update(
                metrics=["revenue"]
            ),
            "package_version": lambda payload: payload.update(package_version="9.9"),
        }
        out["edited_file"] = {
            name: {
                "run": refusal(lambda c=change: run(edited(c), reader)),
                "saved": refusal(
                    lambda c=change, n=name: run(edited(c), reader, results_store=store, run_id=n)
                ),
                "hash_changed": attempt(lambda c=change: edited(c).hash() != three.hash()),
                "spec_hash_changed": attempt(
                    lambda c=change: edited(c).analysis_spec_hash != three.analysis_spec_hash
                ),
                "execution_hash_changed": attempt(
                    lambda c=change: (
                        edited(c).execution_identity_hash != three.execution_identity_hash
                    )
                ),
            }
            for name, change in edits.items()
        }
        out["truncated_file"] = reopened(saved[: len(saved) // 2])
        reader.close()
        out["after_reader_closed"] = refusal(lambda: run(three, reader))
        out["files"] = sorted(path.name for path in root.iterdir())
        return out

    return in_tmp(body)


CATALOG = ".increment-kernel-catalog.json"
SECOND_EXPERIMENT = """\
  - name: second
    exposure: enrolled
    unit: user_id
    start: 2025-01-01
    end: 2025-01-01
    observation_end: 2025-01-02
    control_group: control
    plan: {primary: converted}
"""


def catalog_of(root: Path, name: str = CATALOG) -> Any:
    """The offline catalog file as a user can read it: its keys and what each experiment records."""

    def body() -> dict[str, Any]:
        contents = json.loads((root / name).read_text(encoding="utf-8"))
        return {
            "keys": sorted(contents),
            "schema_version": contents.get("schema_version"),
            "definitions_digest": contents.get("definitions_digest"),
            "experiments": {
                key: {
                    "hash": Experiment.from_json(json.dumps(payload)).hash(),
                    "schema": payload["source_refs"][0]["schema"],
                    "views": len(payload["scopes"]),
                }
                for key, payload in contents.get("experiments", {}).items()
            },
        }

    return attempt(body)


def offline(path: Path, **options: Any) -> Any:
    """``from_definitions(path)`` without a connection: the reopened declaration, or the refusal."""

    def body() -> dict[str, Any]:
        experiment, reader = from_definitions(path, **options)
        return {
            **brief(experiment),
            "preflight": codes(experiment, next(iter(experiment.metrics))),
            "run": refusal(lambda: run(experiment, reader)),
            "reader_closed": reader.closed,
        }

    return attempt(body)


@call(
    "state.offline_catalog",
    "from_definitions: bind, reopen offline, run and refresh, edit the definitions, rebind",
)
def state_offline_catalog():
    def body(root: Path) -> dict[str, Any]:
        out: dict[str, Any] = {}
        path = write_definitions(root / "definitions")
        con = warehouse()
        out["before_binding"] = offline(path)

        experiment, reader = from_definitions(path, con, experiment_name="demo")
        out["step1_bound"] = {
            **brief(experiment),
            "files": sorted(item.name for item in path.iterdir()),
            "catalog": catalog_of(path),
        }
        out["step2_offline"] = offline(path)
        out["step2_offline_named"] = offline(path, experiment_name="demo")
        out["step2_offline_unknown_name"] = offline(path, experiment_name="other")

        with reader:
            result = run(experiment, reader)
            out["step3_run"] = {
                "rows": essentials(result),
                "catalog": catalog_of(path),
                "experiment_schema_after_run": experiment.source_refs[0].schema,
            }
            out["step4_offline_after_run"] = offline(path)
            offline_experiment, _ = from_definitions(path)
            out["step4_identity"] = {
                "equal": offline_experiment == experiment,
                "hash_equal": offline_experiment.hash() == experiment.hash(),
                "spec_hash_equal": offline_experiment.analysis_spec_hash
                == experiment.analysis_spec_hash,
                "provides": sorted(offline_experiment.provides()),
                "connected_provides": sorted(experiment.provides()),
                "offline_runs_on_connected_reader": refusal(
                    lambda: run(offline_experiment, reader)
                ),
                "extended_offline_runs_connected": attempt(
                    lambda: len(run(offline_experiment.with_views(View.daily()), reader).cells)
                ),
            }

            (path / "demo.yaml").write_text(
                "# a comment\n" + DEFINITIONS + "\n\n", encoding="utf-8"
            )
            out["step5_comment_edit"] = {
                "offline": offline(path),
                "connected_run": attempt(lambda: len(run(experiment, reader).cells)),
            }

            changed = DEFINITIONS.replace("{name: purchases,", "{name: orders,")
            assert changed != DEFINITIONS
            (path / "demo.yaml").write_text(changed, encoding="utf-8")
            out["step6_definition_edit"] = {
                "offline": offline(path),
                "connected_run": refusal(lambda: run(experiment, reader)),
                "connected_preflight": codes(experiment, "revenue"),
                "catalog": catalog_of(path),
            }

        rebound, rebound_reader = from_definitions(path, con, experiment_name="demo")
        with rebound_reader:
            out["step7_rebound"] = {
                **brief(rebound),
                "hash_changed": rebound.hash() != experiment.hash(),
                "offline": offline(path),
                "run": attempt(lambda: len(run(rebound, rebound_reader).cells)),
                "old_experiment_on_new_reader": refusal(lambda: run(experiment, rebound_reader)),
                "catalog": catalog_of(path),
            }
        out["step8_after_reader_closed"] = {
            "offline": offline(path),
            "run": refusal(lambda: run(rebound, rebound_reader)),
            "connection_still_open": attempt(lambda: con.raw_sql("SELECT 1").fetchone()[0]),
        }

        # Two experiments in one catalog: the name becomes required.
        (path / "demo.yaml").write_text(DEFINITIONS + SECOND_EXPERIMENT, encoding="utf-8")
        out["two_experiments"] = {
            "connected_without_name": refusal(lambda: from_definitions(path, con)),
            "stale_before_rebinding": offline(path, experiment_name="demo"),
        }
        for name in ("demo", "second"):
            from_definitions(path, con, experiment_name=name)[1].close()
        out["two_experiments"].update(
            {
                "catalog": catalog_of(path),
                "offline_without_name": offline(path),
                "offline_demo": offline(path, experiment_name="demo"),
                "offline_second": offline(path, experiment_name="second"),
            }
        )

        # A damaged or foreign catalog.
        catalog = path / CATALOG
        good = catalog.read_text(encoding="utf-8")
        damaged = {
            "not_json": "not json",
            "a_list": "[]",
            "wrong_version": json.dumps({**json.loads(good), "schema_version": 999}),
            "experiments_a_list": json.dumps({**json.loads(good), "experiments": []}),
            "experiment_a_string": json.dumps(
                {**json.loads(good), "experiments": {"demo": "x", "second": "y"}}
            ),
            "digest_missing": json.dumps(
                {
                    key: value
                    for key, value in json.loads(good).items()
                    if key != "definitions_digest"
                }
            ),
            "digest_changed": json.dumps({**json.loads(good), "definitions_digest": "0" * 64}),
            "experiment_payload_edited": json.dumps(
                {
                    **json.loads(good),
                    "experiments": {
                        **json.loads(good)["experiments"],
                        "demo": {**json.loads(good)["experiments"]["demo"], "schema_version": 2},
                    },
                }
            ),
        }
        out["damaged_catalog"] = {}
        for name, text in damaged.items():
            catalog.write_text(text, encoding="utf-8")
            out["damaged_catalog"][name] = offline(path, experiment_name="demo")
        catalog.unlink()
        out["catalog_removed"] = offline(path, experiment_name="demo")
        out["missing_directory"] = offline(root / "nowhere")
        return out

    return in_tmp(body)


@call(
    "state.catalog_path",
    "from_definitions(catalog_path=): a single file, a chosen catalog location, refusals",
)
def state_catalog_path():
    def body(root: Path) -> dict[str, Any]:
        out: dict[str, Any] = {}
        con = warehouse()
        single = write_definitions(root / "single") / "demo.yaml"
        from_definitions(single, con)[1].close()
        out["single_file"] = {
            "files": sorted(item.name for item in single.parent.iterdir()),
            "offline": offline(single),
            "catalog": catalog_of(single.parent, "demo.yaml.kernel.json"),
        }

        path = write_definitions(root / "readonly")
        chosen = root / "catalogs" / "demo.catalog.json"
        chosen.parent.mkdir()
        experiment, reader = from_definitions(path, con, catalog_path=chosen)
        reader.close()
        out["chosen_location"] = {
            "definitions_files": sorted(item.name for item in path.iterdir()),
            "catalog_files": sorted(item.name for item in chosen.parent.iterdir()),
            "offline_same_path": offline(path, catalog_path=chosen),
            "offline_default_path": offline(path),
            "offline_other_path": offline(path, catalog_path=root / "catalogs" / "other.json"),
            "offline_string_path": offline(str(path), catalog_path=str(chosen)),
            "hash_equal_default_binding": experiment.hash()
            == from_definitions(write_definitions(root / "twin"), con)[0].hash(),
        }
        out["catalog_path_is_the_definitions"] = refusal(
            lambda: from_definitions(path, con, catalog_path=path / "demo.yaml")
        )
        out["catalog_path_is_a_directory"] = refusal(
            lambda: from_definitions(path, con, catalog_path=root / "catalogs")
        )
        out["catalog_path_parent_missing"] = refusal(
            lambda: from_definitions(path, con, catalog_path=root / "absent" / "c.json")
        )
        foreign = root / "catalogs" / "foreign.json"
        foreign.write_text('{"mine": true}', encoding="utf-8")
        out["catalog_path_foreign_file"] = refusal(
            lambda: from_definitions(path, con, catalog_path=foreign)
        )
        out["foreign_file_untouched"] = foreign.read_text(encoding="utf-8")
        link = root / "catalogs" / "link.json"
        link.symlink_to(chosen)
        out["catalog_path_symlink"] = refusal(
            lambda: from_definitions(path, con, catalog_path=link)
        )
        out["offline_symlink"] = offline(path, catalog_path=link)
        out["store_none_still_writes"] = attempt(
            lambda: (
                from_definitions(write_definitions(root / "nostore"), con, store="none")[1].close(),
                sorted(item.name for item in (root / "nostore").iterdir()),
            )[1]
        )
        return out

    return in_tmp(body)


def sequential_panel() -> tuple[Any, Any]:
    """The complete sequential capture example of docs/reference/artifacts-and-replay.md."""
    frame = pl.DataFrame(
        {
            "user_id": [f"u{index}" for index in range(8)],
            "variant": ["control"] * 4 + ["treatment"] * 4,
            "day": [1] * 8,
            "enrolled_on": [1] * 8,
            "revenue": [float(index + 1) for index in range(8)],
        }
    )
    return from_frame(
        frame,
        shape="panel",
        unit="user_id",
        group="variant",
        date="day",
        exposure_date="enrolled_on",
        design=Randomized(
            control_group="control",
            allocation={"control": 0.5, "treatment": 0.5},
            allocation_scheme="independent",
        ),
        metrics=[MetricSpec(name="revenue", type="mean", window_days=1)],
        observation_end=2,
        plan=AnalysisPlan(primary="revenue", inference=InferenceSpec(kind="asymptotic_mean")),
    )


@call(
    "state.sequential_capture",
    "with sequential: capture is an execution step, not a saved option; the saved declaration runs after it",
)
def state_sequential_capture():
    experiment, reader = sequential_panel()
    saved = experiment.to_json()
    restored = Experiment.from_json(saved)
    out: dict[str, Any] = {
        "step1_declared": {
            **brief(experiment),
            "round_trip": round_trip(experiment),
            "preflight": preflight(experiment, "revenue"),
            "registration_recorded": attempt(
                lambda: sorted(json.loads(saved)["analysis_context"]["plan"]["inference"])
            ),
        },
        "step2_run_before_capture": ran(restored, reader),
        "capture_as_saved_option": refusal(
            lambda: with_options(experiment, capture={"finalized": True, "as_of": 1})
        ),
    }
    out["step3_capture"] = refusal(
        lambda: capture_sequential(experiment, reader, finalized=True, as_of=1)
    )
    out["step3_declaration_unchanged"] = experiment.to_json() == saved
    out["step4_run_restored"] = ran(restored, reader)
    out["step4_run_original_equal"] = attempt(
        lambda: alike(run(experiment, reader), run(restored, reader))
    )
    out["step5_capture_again"] = refusal(
        lambda: capture_sequential(restored, reader, finalized=True, as_of=1)
    )
    out["step5_run_again"] = ran(restored, reader)
    out["step6_asof_view"] = ran(restored.with_views(View.asof()), reader)
    out["step6_asof_preflight"] = codes(restored.with_views(View.asof()), "revenue")
    out["step6_daily_preflight"] = codes(restored.with_views(View.daily()), "revenue")
    out["another_reader_has_no_capture"] = ran(restored, sequential_panel()[1])
    reader.close()
    out["after_close"] = ran(restored, reader)
    return out


# --------------------------------------------------------------------------------------
# kernel.schema: the catalog of recorded column types
# --------------------------------------------------------------------------------------


class Typed:
    """A column declaration carrying its type as ``dtype``, as a bound relation's field does."""

    def __init__(self, dtype: Any) -> None:
        self.dtype = dtype


def columns_of(catalog: Any, *sources: str) -> dict[str, Any]:
    return {
        source: {
            "columns": attempt(lambda s=source: dict(catalog.columns(s))),
            "order": attempt(lambda s=source: list(catalog.columns(s))),
            "stale_reason": attempt(lambda s=source: catalog.stale_reason(s)),
        }
        for source in sources
    }


@call(
    "schema.catalog",
    "CatalogSchemaCatalog: declared over persisted columns, unknown sources, non-text types",
)
def schema_catalog():
    catalog = CatalogSchemaCatalog(
        properties={"events": {"ts": "timestamp", "amount": Typed("float64")}},
        persisted={"events": {"old": "string"}, "users": {"id": "int64", "country": "string"}},
        definitions_digest="d" * 64,
    )

    def assign() -> None:
        catalog.columns("events")["extra"] = "string"

    return {
        "lookup": columns_of(catalog, "events", "users", "nowhere"),
        "empty": columns_of(CatalogSchemaCatalog(properties={}), "events"),
        "frozen": refusal(assign),
        "type_not_text": refusal(lambda: CatalogSchemaCatalog(properties={"events": {"n": 7}})),
        "dtype_not_text": refusal(
            lambda: CatalogSchemaCatalog(properties={"events": {"n": Typed(None)}})
        ),
        "persisted_type_not_text": refusal(
            lambda: CatalogSchemaCatalog(properties={}, persisted={"events": {"n": ["int"]}})
        ),
        "properties_required": refusal(lambda: CatalogSchemaCatalog()),
        "positional": refusal(lambda: CatalogSchemaCatalog({"events": {}})),
    }


@call(
    "schema.saved_catalog",
    "write_schema_catalog, load_schema_catalog: written twice, reopened, stale by digest or source",
)
def schema_saved_catalog():
    def body(root: Path) -> dict[str, Any]:
        out: dict[str, Any] = {}
        path = root / "nested" / "catalog.json"
        first = CatalogSchemaCatalog(
            properties={"declared": {"z": "string"}},
            persisted={
                "users": {"id": "int64", "country": "string"},
                "events": {"ts": "timestamp"},
            },
            definitions_digest="d" * 64,
        )
        write_schema_catalog(path, first)
        out["step1_written"] = {
            "text": path.read_text(encoding="utf-8"),
            "files": sorted(item.name for item in path.parent.iterdir()),
        }
        loaded = load_schema_catalog(path)
        out["step2_loaded"] = columns_of(loaded, "events", "users", "declared")
        write_schema_catalog(
            path,
            CatalogSchemaCatalog(
                properties={},
                persisted={
                    **{name: loaded.columns(name) for name in ("events", "users")},
                    "orders": {"id": "int64"},
                },
                definitions_digest="e" * 64,
            ),
        )
        out["step3_rewritten"] = {
            "text": path.read_text(encoding="utf-8"),
            "files": sorted(item.name for item in path.parent.iterdir()),
        }
        again = load_schema_catalog(path, definitions_digest="e" * 64)
        out["step4_loaded_same_digest"] = columns_of(again, "events", "users", "orders")
        out["stale_by_digest"] = columns_of(
            load_schema_catalog(path, definitions_digest="d" * 64), "events", "users", "orders"
        )
        out["stale_by_source"] = columns_of(
            load_schema_catalog(
                path, source_refs={"events": "events", "users": "people", "absent": "absent"}
            ),
            "events",
            "users",
            "orders",
            "absent",
        )
        out["matching_sources"] = columns_of(
            load_schema_catalog(
                path, definitions_digest="e" * 64, source_refs={"events": "events"}
            ),
            "events",
        )
        out["no_digest_in_file"] = attempt(
            lambda: (
                write_schema_catalog(
                    path, CatalogSchemaCatalog(properties={}, persisted={"a": {"x": "y"}})
                ),
                columns_of(load_schema_catalog(path, definitions_digest="d" * 64), "a"),
                path.read_text(encoding="utf-8"),
            )[1:]
        )
        texts = {
            "wrong_version": '{"version":2,"sources":{}}',
            "sources_a_list": '{"version":1,"sources":[]}',
            "sources_missing": '{"version":1}',
            "record_not_a_mapping": '{"version":1,"sources":{"a":"x"}}',
            "record_names_other_source": '{"version":1,"sources":{"a":{"source_ref":"b","columns":{}}}}',
            "columns_a_list": '{"version":1,"sources":{"a":{"source_ref":"a","columns":[]}}}',
            "column_type_a_number": '{"version":1,"sources":{"a":{"source_ref":"a","columns":{"x":1}}}}',
            "empty_sources": '{"version":1,"sources":{}}',
            "a_list": "[]",
            "not_json": "not json",
        }
        out["refused_files"] = {}
        for name, text in texts.items():
            path.write_text(text, encoding="utf-8")
            out["refused_files"][name] = attempt(lambda: columns_of(load_schema_catalog(path), "a"))
        out["missing_file"] = refusal(lambda: load_schema_catalog(root / "absent.json"))
        occupied = root / "occupied"
        (occupied / "inside").mkdir(parents=True)
        out["write_over_a_directory"] = refusal(lambda: write_schema_catalog(occupied, first))
        out["write_over_a_directory_leaves"] = sorted(item.name for item in root.iterdir())
        out["write_not_a_catalog"] = refusal(lambda: write_schema_catalog(path, {"sources": {}}))
        return out

    return in_tmp(body)


# --------------------------------------------------------------------------------------
# Dataframe libraries, and data edges a declaration does not depend on
# --------------------------------------------------------------------------------------


def as_library(rows: list[dict[str, Any]], library: str) -> Any:
    if library == "polars":
        return pl.DataFrame(rows)
    if library == "pandas":
        return pd.DataFrame(rows)
    return pa.Table.from_pylist(rows)


@call(
    "libraries.declared",
    "polars, pandas and pyarrow frames in: the declaration is the same; each library out",
)
def libraries_declared():
    out: dict[str, Any] = {}
    for shape, build, rows in (("summary", summary, unit_rows()), ("panel", panel, panel_rows())):
        base, _ = build(as_library(rows, "polars"), plan=ROLES)
        for library in ("polars", "pandas", "pyarrow"):

            def body(
                lib: str = library, b: Any = build, r: Any = rows, e: Any = base
            ) -> dict[str, Any]:
                experiment, reader = b(as_library(r, lib), plan=ROLES)
                result = run(Experiment.from_json(experiment.to_json()), reader)
                return {
                    **identity(experiment),
                    "equals_polars_declaration": experiment == e,
                    "json_equals_polars": experiment.to_json() == e.to_json(),
                    "default_frame": type(result.readout().to_frame()).__name__,
                    "frames": {
                        backend: attempt(
                            lambda bk=backend: type(result.readout().to_frame(backend=bk)).__name__
                        )
                        for backend in ("polars", "pandas", "pyarrow", "duckdb")
                    },
                    "rows": essentials(result),
                    "cross_library_reader": attempt(lambda: alike(run(e, reader), result)),
                }

            out[f"{shape}.{library}"] = attempt(body)
    return out


def edge_frames() -> dict[str, list[dict[str, Any]]]:
    """Unit rows whose values stress the arithmetic; the declaration over them does not change."""
    from decimal import Decimal

    base = unit_rows()

    def revenue(change: Callable[[int, float], Any]) -> list[dict[str, Any]]:
        return [{**row, "revenue": change(index, row["revenue"])} for index, row in enumerate(base)]

    return {
        "base": base,
        "reversed_rows": list(reversed(base)),
        "interleaved_rows": base[1::2] + base[0::2],
        "no_variance": revenue(lambda index, value: 5.0),
        "no_variance_one_arm": revenue(lambda index, value: 5.0 if index < N // 2 else value),
        "integers_above_2_53": revenue(lambda index, value: 2**53 + index),
        "decimals": revenue(lambda index, value: Decimal(str(value)) + Decimal("0.10")),
        "large_offset": revenue(lambda index, value: 1e12 + value),
        "near_overflow": revenue(lambda index, value: 1e306 * value),
        "tiny": revenue(lambda index, value: 1e-300 * value),
        "negative": revenue(lambda index, value: -value),
        "all_zero": revenue(lambda index, value: 0.0),
        "one_null": revenue(lambda index, value: None if index == 3 else value),
        "one_nan": revenue(lambda index, value: float("nan") if index == 3 else value),
        "one_infinite": revenue(lambda index, value: float("inf") if index == 3 else value),
        "half_the_units": base[: N // 4] + base[N // 2 : 3 * N // 4],
        "two_units": [base[0], base[-1]],
        "one_arm": base[: N // 2],
        "integer_revenue": revenue(lambda index, value: int(value)),
    }


@call(
    "edges.rows_and_identity",
    "rows in another order, extreme values and missing data: the declaration's identity and its run",
)
def edges_rows_and_identity():
    base, _ = summary(metrics=[MEAN])
    saved = Experiment.from_json(base.to_json())
    out = {}
    for name, rows in edge_frames().items():

        def body(r: list[dict[str, Any]] = rows) -> dict[str, Any]:
            experiment, reader = summary(pl.DataFrame(r), metrics=[MEAN])
            return {
                "equal": experiment == base,
                "hash_equal": experiment.hash() == base.hash(),
                "digest_equal": experiment.source_refs[0].expected_digest
                == base.source_refs[0].expected_digest,
                "preflight_equal": runnable(experiment, "revenue") == runnable(base, "revenue"),
                "saved_declaration_runs": ran(saved, reader),
            }

        out[name] = attempt(body)
    skip = MetricSpec(name="revenue", type="mean", missing="skip")
    zero = MetricSpec(name="revenue", type="mean", missing="zero")
    for policy, spec in (("skip", skip), ("zero", zero)):
        out[f"one_null.missing_{policy}"] = attempt(
            lambda s=spec: {
                "hash_equal_base": summary(pl.DataFrame(edge_frames()["one_null"]), metrics=[s])[
                    0
                ].hash()
                == base.hash(),
                "run": ran(*summary(pl.DataFrame(edge_frames()["one_null"]), metrics=[s])),
            }
        )
    return out


@call(
    "edges.declaration_values",
    "what changes a built declaration's identity: ids, columns, metric and plan options",
)
def edges_declaration_values():
    base, _ = summary(metrics=[MEAN])
    variants: dict[str, Callable[[], Any]] = {
        "same": lambda: summary(metrics=[MEAN]),
        "experiment_id": lambda: summary(metrics=[MEAN], experiment_id="checkout"),
        "experiment_id_unicode": lambda: summary(metrics=[MEAN], experiment_id="caf\u00e9 \u2603"),
        "experiment_id_empty": lambda: summary(metrics=[MEAN], experiment_id=""),
        "experiment_id_long": lambda: summary(metrics=[MEAN], experiment_id="x" * 300),
        "metrics_as_mapping": lambda: summary(metrics={"revenue": "mean"}),
        "extra_frame_column": lambda: summary(
            pl.DataFrame([{**row, "extra": 1} for row in unit_rows()]), metrics=[MEAN]
        ),
        "fewer_frame_columns": lambda: summary(
            pl.DataFrame(
                [{k: row[k] for k in ("user_id", "variant", "revenue")} for row in unit_rows()]
            ),
            metrics=[MEAN],
        ),
        "control_other_arm": lambda: summary(metrics=[MEAN], control=T),
        "design_instead_of_control": lambda: summary(
            metrics=[MEAN], design=Randomized(control_group=C)
        ),
        "allocation_floats": lambda: summary(
            metrics=[MEAN], design=Randomized(control_group=C, allocation={C: 0.5, T: 0.5})
        ),
        "allocation_thirds": lambda: summary(
            metrics=[MEAN], design=Randomized(control_group=C, allocation={C: 1 / 3, T: 2 / 3})
        ),
        "alpha": lambda: summary(metrics=[MEAN], plan=AnalysisPlan(alpha=0.01)),
        "alpha_default_plan": lambda: summary(metrics=[MEAN], plan=AnalysisPlan()),
        "alpha_tiny": lambda: summary(metrics=[MEAN], plan=AnalysisPlan(alpha=1e-300)),
        "alpha_zero": lambda: summary(metrics=[MEAN], plan=AnalysisPlan(alpha=0.0)),
        "alpha_one": lambda: summary(metrics=[MEAN], plan=AnalysisPlan(alpha=1.0)),
        "margin_large": lambda: summary(
            metrics=[MetricSpec(name="revenue", type="mean", preferred_direction="increase")],
            plan=AnalysisPlan(guardrails=[ExperimentMetric(metric="revenue", margin_abs=1e300)]),
        ),
        "margin_integer_past_exact": lambda: summary(
            metrics=[MetricSpec(name="revenue", type="mean", preferred_direction="increase")],
            plan=AnalysisPlan(guardrails=[ExperimentMetric(metric="revenue", margin_abs=2**53)]),
        ),
        "winsor_bound_integer_past_exact": lambda: summary(
            metrics=[
                MetricSpec(
                    name="revenue", type="mean", winsorization=Winsorization(upper_value=2**60)
                )
            ]
        ),
    }
    out = {}
    for name, build in variants.items():

        def body(b: Any = build) -> dict[str, Any]:
            experiment, reader = b()
            reader.close()
            return {
                **identity(experiment),
                "repr": attempt(lambda: repr(experiment)),
                "equal_base": experiment == base,
                "hash_equal_base": attempt(lambda: experiment.hash() == base.hash()),
                "spec_hash_equal_base": attempt(
                    lambda: experiment.analysis_spec_hash == base.analysis_spec_hash
                ),
                "digest_equal_base": experiment.source_refs[0].expected_digest
                == base.source_refs[0].expected_digest,
                "registration_equal_base": experiment.registration == base.registration,
                "round_trip": round_trip(experiment),
            }

        out[name] = attempt(body)
    return out


# --------------------------------------------------------------------------------------
# Directed cases: a second look at behaviour that only one call above sees
# --------------------------------------------------------------------------------------


@call(
    "directed.runnable_equality",
    "Runnable equality: unknown, deferred checks, refusal code and refusal context each count",
)
def directed_runnable_equality():
    experiment, _ = summary(plan=ROLES)
    table = runnable(experiment, "revenue")
    iptw = table["observational.iptw"].static_refusals
    dml = table["observational.dml"].static_refusals
    cuped = table["randomized.cuped_multicovariate"].static_refusals
    bare = runnable(stripped(experiment), "revenue")["observational.iptw"]
    return {
        "unknown": Runnable(unknown=("source.capabilities",)) == Runnable(),
        "unknown_order": Runnable(unknown=("a", "b")) == Runnable(unknown=("b", "a")),
        "deferred": Runnable(deferred_checks=("sample floors",)) == Runnable(),
        "refusals": Runnable(static_refusals=iptw) == Runnable(),
        "same_code_other_context": Runnable(static_refusals=iptw) == Runnable(static_refusals=dml),
        "same_code": [error.code for error in iptw] == [error.code for error in dml],
        "other_code": Runnable(static_refusals=iptw) == Runnable(static_refusals=cuped),
        "refusal_order": Runnable(static_refusals=(*iptw, *cuped))
        == Runnable(static_refusals=(*cuped, *iptw)),
        "copied_refusals": Runnable(static_refusals=copy.deepcopy(iptw))
        == Runnable(static_refusals=iptw),
        "known_and_unknown_source": bare == table["observational.iptw"],
        "known_and_unknown_source_table": runnable(stripped(experiment), "revenue") == table,
    }


@call(
    "directed.legacy_operation_runs",
    "an older saved file naming 'run_asof' reopens as a values view and runs as one",
)
def directed_legacy_operation_runs():
    experiment, reader = panel(plan=ROLES)
    asof, daily = View.asof(), View.daily()

    def older(payload: dict[str, Any]) -> None:
        payload["scopes"] = [asof.canonical_payload(), daily.canonical_payload()]
        payload["operations"] = {asof.hash(): "run_asof", daily.hash(): "run_daily_lift"}

    reopened_file = Experiment.from_json(rewritten(experiment.to_json(), older))
    with reader:
        return {
            "declared": brief(reopened_file),
            "run": ran(reopened_file, reader),
            "readout_type": attempt(
                lambda: type(run(reopened_file, reader).readout(View.asof(values=True))).__name__
            ),
            "lift_view_is_gone": refusal(lambda: run(reopened_file, reader, views=(asof,))),
        }


@call(
    "directed.selection_order",
    "run(views=) in reverse on a panel and on definitions: cells keep declaration order",
)
def directed_selection_order():
    def body(experiment: Any, reader: Any) -> dict[str, Any]:
        daily, by_country = View.daily(), View.breakout((COUNTRY,))
        extended = experiment.with_views(daily, by_country)
        forward = run(extended, reader, views=(experiment.views[0], daily, by_country))
        backward = run(extended, reader, views=(by_country, daily, experiment.views[0]))
        frame = backward.to_frame(backend="polars")
        return {
            "backward_scopes": frame["scope_view"].to_list(),
            "backward_metrics": frame["metric"].to_list(),
            "forward": alike(backward, forward),
            "declared": alike(backward, run(extended, reader)),
        }

    with Paths(("panel", "definitions")) as paths:
        return paths.each(body)


@call(
    "directed.metric_order_after_saving",
    "a declaration of several metrics saved and reopened: the metrics' order, and what the run does with it",
)
def directed_metric_order_after_saving():
    experiment, reader = summary(plan=ROLES)
    restored = Experiment.from_json(experiment.to_json())
    pickled = pickle.loads(pickle.dumps(experiment))
    ordered = list(experiment.metrics)

    def order(result: Any) -> list[str]:
        return [row["metric"] for row in essentials(result)]

    with reader:
        original = run(experiment, reader)
        return {
            "declared_order": ordered,
            "restored_order": list(restored.metrics),
            "pickled_order": list(pickled.metrics),
            "equal": restored == experiment,
            "original_rows": order(original),
            "restored_rows": order(run(restored, reader)),
            "restored": alike(run(restored, reader), original),
            "pickled": alike(run(pickled, reader), original),
            "restored_with_metrics_named": alike(
                run(restored, reader, metrics=ordered), run(experiment, reader, metrics=ordered)
            ),
            "one_metric": alike(
                run(restored, reader, metrics=["revenue"]),
                run(experiment, reader, metrics=["revenue"]),
            ),
        }


@call(
    "directed.stale_schema_catalog",
    "a stale schema catalog: reasons by digest and by source, and what is written from it",
)
def directed_stale_schema_catalog():
    def body(root: Path) -> dict[str, Any]:
        path = root / "catalog.json"
        write_schema_catalog(
            path,
            CatalogSchemaCatalog(
                properties={},
                persisted={"events": {"ts": "timestamp"}, "users": {"id": "int64"}},
                definitions_digest="d" * 64,
            ),
        )
        by_source = load_schema_catalog(path, source_refs={"users": "people"})
        out = {
            "by_source": columns_of(by_source, "events", "users"),
            "by_both": columns_of(
                load_schema_catalog(
                    path, definitions_digest="e" * 64, source_refs={"users": "people"}
                ),
                "events",
                "users",
            ),
        }
        write_schema_catalog(path, by_source)
        out["written_from_stale"] = path.read_text(encoding="utf-8")
        out["reopened"] = columns_of(load_schema_catalog(path), "events", "users")
        return out

    return in_tmp(body)


@call(
    "directed.fraction_in_a_built_plan",
    "a plan whose baseline rate is a Fraction: written as text, reopened, runnable",
)
def directed_fraction_in_a_built_plan():
    def body() -> dict[str, Any]:
        experiment, reader = panel(
            metrics=[
                MetricSpec(
                    name="revenue", value_column="converted", type="conversion", window_days=1
                )
            ],
            design=Randomized(
                control_group=C, allocation={C: 0.5, T: 0.5}, allocation_scheme="independent"
            ),
            plan=AnalysisPlan(
                primary="revenue",
                inference=InferenceSpec(
                    kind="always_valid",
                    baseline_rate=Fraction(1, 4),
                ),
            ),
            observation_end=dt.date(2025, 1, 2),
        )
        reader.close()
        restored = Experiment.from_json(experiment.to_json())
        return {
            "declared": declared(experiment),
            "round_trip": round_trip(experiment),
            "preflight": preflight(restored, "revenue"),
        }

    return attempt(body)


@call(
    "directed.guardrail_margin_in_catalog",
    "an offline catalog whose guardrail lost its margin refuses to reopen",
)
def directed_guardrail_margin_in_catalog():
    text = DEFINITIONS.replace(
        "    type: ratio\n", "    type: ratio\n    preferred_direction: increase\n"
    ).replace(
        "plan: {primary: revenue, secondaries: [revenue_per_visit, converted]}",
        "plan: {primary: revenue, guardrails: [{metric: revenue_per_visit, margin: 0.1}]}",
    )

    def body(root: Path) -> dict[str, Any]:
        path = write_definitions(root / "definitions", text)
        experiment, reader = from_definitions(path, warehouse())
        reader.close()
        out = {"declared": brief(experiment), "offline": offline(path)}
        contents = json.loads((path / CATALOG).read_text(encoding="utf-8"))
        procedures = contents["experiments"]["demo"]["analysis_context"]["plan"]["procedures"]
        out["recorded"] = {
            key: procedures["revenue_per_visit"].get(key)
            for key in ("role", "null_lift", "null_abs")
        }
        procedures["revenue_per_visit"].update(null_lift=0, null_abs=0)
        (path / CATALOG).write_text(json.dumps(contents), encoding="utf-8")
        out["offline_without_margin"] = offline(path)
        return out

    return in_tmp(body)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
