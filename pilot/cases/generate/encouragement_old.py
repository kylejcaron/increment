"""Numeric snapshot of the public behaviour of encouragement designs in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as
``pilot/cases/encouragement_old.json.xz``; a path ending in ``.xz`` is written and read
compressed. Recording, comparing and the command line are shared with the other reference
scripts: ``_record.py`` beside this file.

    python encouragement_old.py write <path.json>   record every call's public output
    python encouragement_old.py compare <path>      recompute and print every difference; exit 1 if any
    python encouragement_old.py list                print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

An encouragement design randomises a nudge, not the treatment. It is declared as the
``design`` of an experiment (``Encouragement``, ``UptakeSpec``, ``ExclusionRestriction``) and
read with ``run``: the effect of the nudge (``itt``), its effect on uptake (``compliance``)
and the effect of the treatment on those the nudge moved (``late``). The calls cover the
dataframe readers (one row per unit, one row per unit per day), warehouse definitions on an
in-memory DuckDB database, a published unit-day artifact and saved moments.

Only modules and names without a leading underscore are imported: ``increment``,
``increment.artifacts``, ``increment.estimators``, ``increment.evidence``,
``increment.workflows`` and the estimator module ``increment.estimation.encouragement``.
Inputs are literal or seeded; nothing touches the network, and the only files are warehouse
definitions and saved moments inside a temporary directory. The fixture database runs on one
thread: with more, DuckDB adds floats in an order that changes from run to run and the last
digit of a warehouse result changes with it. What differs between two runs of the same code
is removed before recording: the temporary directory's path, the random identifier of a
published artifact and the random identifier of a capture (``scrub``), and, in a read of a
published artifact, the digests that follow from its random identifier (``unpublished``).

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import os
import pickle
import random
import re
import statistics
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import ibis
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

import increment
from increment import (
    AnalysisPlan,
    CupedCovariate,
    Encouragement,
    ExclusionRestriction,
    ExperimentMetric,
    Method,
    MetricSpec,
    Randomized,
    UptakeSpec,
    View,
    Winsorization,
    from_definitions,
    from_frame,
    from_moments,
    from_switchback_frame,
    from_unit_day_artifact,
    run,
)
from increment.artifacts import (
    SourceSnapshotEvidence,
    WarehouseArtifactStore,
    artifact_context,
    publish_unit_day_artifact,
    unit_day_artifact_extension_catalog,
)
from increment.estimation.encouragement import (
    estimate_compliance,
    estimate_encouragement,
    suppressed_late_rows,
)
from increment.estimators import (
    IndependentBernoulliOrder,
    JointReveal,
    MixturePrior,
    Normal,
    PredictivePrior,
    RelativeLiftPrior,
    SequentialCell,
    SequentialCompliancePolicy,
    SequentialModel,
    SequentialRegistration,
    SwitchbackAssignment,
    SwitchbackWindow,
    frame_observation_mapping,
    sequential_definition_id,
    synthesise_metric,
)
from increment.evidence import BreakoutIdentity, ComplianceArm, ComplianceSummary
from increment.workflows import (
    capture_sequential,
    compiled_decision_plan,
    export_moments,
    sequential_snapshot,
)

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()

C, E, B = "control", "encouraged", "encouraged_b"
WHY = "the prompt affects revenue only through help-button clicks"
ALL = ("itt", "compliance", "late")
SEGMENT = (BreakoutIdentity("country", source=None),)
BY_COUNTRY = View.breakout(SEGMENT)
DAILY = View.daily()
ASOF = View.asof()
COMPLETED = View.asof(completion_policy=True)


def encouragement(**options: Any) -> Encouragement:
    """The usual design of this script: two-sided, exclusion declared, uptake fact ``clicked``."""
    declared: dict[str, Any] = {
        "control_group": C,
        "uptake": UptakeSpec(fact="clicked"),
        "exclusion_restriction": ExclusionRestriction(justification=WHY),
    }
    declared.update(options)
    return Encouragement(**declared)


# --------------------------------------------------------------------------------------
# Reading: what a user reads after binding an experiment to a reader
# --------------------------------------------------------------------------------------


def describe(rows: Any, backend: str = "polars") -> dict[str, Any]:
    """Result rows as their dataframe, with each row's own p-value."""
    return {
        "frame": attempt(lambda: rows.to_frame(backend=backend)),
        "p_values": [attempt(lambda r=row: r.p_value()) for row in rows if hasattr(row, "p_value")],
    }


def read(
    experiment: Any,
    reader: Any,
    *,
    view: Any = None,
    detail: str = "full",
    backend: str = "polars",
    cells: bool = False,
    then: Callable[[Any, Any, Any], Any] | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Run the experiment and record its rows, their p-values and the decisions.

    ``view`` is declared on the experiment and selected for the run. ``detail="full"`` adds
    the effects and the whole metadata; ``then(experiment, reader, result)`` adds whatever
    else the call reads afterwards.
    """
    out: dict[str, Any] = {}
    try:
        if view is not None:
            if view not in experiment.views:
                experiment = experiment.with_views(view)
            options.setdefault("views", (view,))
        result = run(experiment, reader, **options)
    except Exception as error:
        return {"run": {"$raised": raised(error)}}
    try:
        rows = result.readout() if view is None else result.readout(view)
    except Exception as error:
        out["readout"] = {"$raised": raised(error)}
    else:
        out["readout"] = describe(rows, backend)
    out["decisions"] = attempt(lambda: result.decisions)
    if detail == "full":
        out["effects"] = attempt(lambda: result.effects)
        out["metadata"] = attempt(lambda: result.metadata)
    if cells:
        out["cells"] = attempt(lambda: result.cells)
        out["result_frame"] = attempt(lambda: result.to_frame(backend=backend))
    if then is not None:
        out["then"] = attempt(lambda: then(experiment, reader, result))
    return scrub(out)


def table(rows: Sequence[Mapping[str, Any]], library: str = "polars") -> Any:
    """The rows as a dataframe of one of the accepted libraries."""
    if library == "pandas":
        return pd.DataFrame(list(rows))
    if library == "pyarrow":
        return pa.Table.from_pylist(list(rows))
    return pl.DataFrame(list(rows), infer_schema_length=None)


def bind(rows: Any, metrics: Any, *, library: str = "polars", **binding: Any) -> Any:
    """``from_frame`` with this script's column roles; ``rows`` may already be a dataframe."""
    options: dict[str, Any] = {"shape": "summary", "unit": "user_id", "group": "variant"}
    options.update(binding)
    options.setdefault("design", encouragement())
    frame = table(rows, library) if isinstance(rows, list) else rows
    return from_frame(frame, metrics=metrics, **options)


def analyze(
    rows: Any, metrics: Any, *, reading: Mapping[str, Any] | None = None, **binding: Any
) -> dict[str, Any]:
    """Bind a frame and read it; a refusal at binding is recorded under ``bind``."""
    try:
        experiment, reader = bind(rows, metrics, **binding)
    except Exception as error:
        return {"bind": {"$raised": raised(error)}}
    return read(experiment, reader, **dict(reading or {}))


def light(rows: Any, metrics: Any, **binding: Any) -> dict[str, Any]:
    """``analyze`` without effects and metadata, for the members of a grid."""
    reading = {"detail": "rows", **dict(binding.pop("reading", None) or {})}
    return analyze(rows, metrics, reading=reading, **binding)


def grid(values: Mapping[str, Any], thunk: Callable[[Any], Any]) -> dict[str, Any]:
    """One sub-result per named value; a value that raises is recorded, not fatal."""
    return {name: attempt(lambda v=value: thunk(v)) for name, value in values.items()}


def with_refusals(value: Any) -> Any:
    """A returned object whose refusals are held as error objects, with each one recorded as
    a refusal is: class, code and context."""
    if isinstance(value, BaseException):
        return {"$raised": raised(value)}
    if isinstance(value, Mapping):
        return {key: with_refusals(part) for key, part in value.items()}
    if isinstance(value, (list, tuple)):
        return [with_refusals(part) for part in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        names = [field.name for field in dataclasses.fields(value)]
    else:
        names = list(getattr(type(value), "model_fields", ()))
    if not names:
        return value
    return {"$type": type(value).__name__, **{n: with_refusals(getattr(value, n)) for n in names}}


def declared(thunk: Callable[[], Any]) -> Any:
    """A declaration as recorded: the object, or the refusal its constructor raised."""
    return attempt(thunk)


# --------------------------------------------------------------------------------------
# Inputs: seeded per-unit rows. ``random.Random.random`` and ``NormalDist.inv_cdf`` are
# fixed algorithms, so the rows do not depend on the numpy version.
# --------------------------------------------------------------------------------------

_NORMAL = statistics.NormalDist()
COUNTRIES = ("US", "CA", "GB")


def _z(rng: random.Random) -> float:
    return _NORMAL.inv_cdf(min(max(rng.random(), 1e-12), 1 - 1e-12))


def unit_rows(
    n: int = 400,
    seed: int = 3,
    *,
    arms: Sequence[str] = (C, E),
    uptake: Mapping[str, float] | None = None,
    effect: float = 3.0,
    clusters: int = 25,
) -> list[dict[str, Any]]:
    """One row per unit, arms in rotation.

    ``clicked`` is the uptake (its rate per arm is ``uptake``), ``revenue`` gains ``effect``
    for a unit that took up, ``orders`` is a ratio denominator, ``converted`` a conversion,
    ``latency`` an outcome the nudge does not move, ``pre_revenue`` a pre-experiment
    covariate, ``country`` a segment and ``store`` a cluster that lies inside one arm
    (``clusters`` per arm).
    """
    rng = random.Random(seed)
    rates = {C: 0.1, E: 0.6, B: 0.4} if uptake is None else uptake
    rows = []
    for index in range(n):
        arm = arms[index % len(arms)]
        pre = round(20.0 + 6.0 * _z(rng), 2)
        clicked = int(rng.random() < rates.get(arm, 0.0))
        revenue = round(8.0 + 0.25 * pre + effect * clicked + 2.0 * _z(rng), 2)
        orders = 1 + int(rng.random() * 4)
        converted = int(rng.random() < 0.2 + 0.25 * clicked)
        country = COUNTRIES[int(rng.random() * 3)]
        latency = round(100.0 + 10.0 * rng.random(), 2)
        rows.append(
            {
                "user_id": f"u{index:05d}",
                "variant": arm,
                "clicked": clicked,
                "revenue": revenue,
                "orders": float(orders),
                "converted": converted,
                "latency": latency,
                "pre_revenue": pre,
                "country": country,
                "store": f"{arm}-{(index // len(arms)) % clusters:02d}",
            }
        )
    return rows


def changed(rows: Sequence[Mapping[str, Any]], change: Callable[[int, dict[str, Any]], Any]):
    """A copy of the rows after ``change(index, row)`` edited each (or returned a new row)."""
    out = []
    for index, row in enumerate(rows):
        copy_ = dict(row)
        replaced = change(index, copy_)
        out.append(copy_ if replaced is None else replaced)
    return out


UNITS = unit_rows()
WEAK = unit_rows(uptake={C: 0.30, E: 0.33})
REVERSED = unit_rows(uptake={C: 0.6, E: 0.1})
NO_CONTROL_UPTAKE = unit_rows(uptake={C: 0.0, E: 0.5})

REVENUE = MetricSpec(name="revenue", type="mean")
LATENCY = MetricSpec(name="latency", type="mean", preferred_direction="decrease")
CONVERTED = MetricSpec(name="converted", type="conversion")
PER_ORDER = MetricSpec(name="rpo", type="ratio", numerator="revenue", denominator="orders")
PRE = CupedCovariate(name="pre_revenue", kind="continuous")
CUPED = Method.cuped(covariates=PRE)
ADJUSTED = MetricSpec(name="revenue", type="mean", decision_method=CUPED)

DAY0 = date(2026, 3, 1)


def one_day(rows: Sequence[Mapping[str, Any]], day: date = DAY0) -> list[dict[str, Any]]:
    """The same per-unit rows as a panel of a single day."""
    return [{**row, "day": day} for row in rows]


def staggered(
    rows: Sequence[Mapping[str, Any]], *, days: int = 3, cohorts: int = 5
) -> list[dict[str, Any]]:
    """A panel: units enrol over ``cohorts`` days and are followed for ``days`` days each.

    Revenue lands on the day after exposure, the conversion on the last followed day, and
    uptake on the exposure day for one pair of rows and the day after for the next pair.
    """
    out = []
    for index, row in enumerate(rows):
        exposed = DAY0 + timedelta(days=index % cohorts)
        for offset in range(days):
            out.append(
                {
                    "user_id": row["user_id"],
                    "variant": row["variant"],
                    "day": exposed + timedelta(days=offset),
                    "exposed_on": exposed,
                    "revenue": row["revenue"] if offset == min(1, days - 1) else 0.0,
                    "clicked": row["clicked"] if offset == min(index // 2 % 2, days - 1) else 0,
                    "converted": row["converted"] if offset == days - 1 else 0,
                    "country": row["country"],
                }
            )
    return out


def dated(rows: Sequence[Mapping[str, Any]], *, cohorts: int = 5) -> list[dict[str, Any]]:
    """One row per unit with the day each unit was exposed, as sequential plans require."""
    return [
        {**row, "exposed_on": DAY0 + timedelta(days=index % cohorts)}
        for index, row in enumerate(rows)
    ]


DATED = dated(UNITS)
PANEL = {"shape": "panel", "date": "day"}
FOLLOWED = {"shape": "panel", "date": "day", "exposure_date": "exposed_on"}


# --------------------------------------------------------------------------------------
# An in-memory warehouse holding the same per-unit rows as events
# --------------------------------------------------------------------------------------

ENROLLED_AT = datetime(2026, 1, 1, 9)
SNAPSHOT = SourceSnapshotEvidence(
    datetime(2026, 1, 4, tzinfo=UTC), {"events": datetime(2026, 1, 4, tzinfo=UTC)}
)
EVENT_SCHEMA = pa.schema(
    [
        ("experiment_id", pa.string()),
        ("user_id", pa.string()),
        ("group_id", pa.string()),
        ("ts", pa.timestamp("us")),
        ("event", pa.string()),
        ("value", pa.float64()),
        ("country", pa.string()),
        ("store_id", pa.string()),
    ]
)


def event_rows(
    rows: Sequence[Mapping[str, Any]], *, experiment: str = "exp"
) -> list[dict[str, Any]]:
    """The per-unit rows as an event log: enrolment at 09:00, then each fact in its first day."""
    events: list[dict[str, Any]] = []

    def event(row: Mapping[str, Any], hours: float, name: str, value: Any = None, **more: Any):
        events.append(
            {
                "experiment_id": None,
                "user_id": row["user_id"],
                "group_id": None,
                "ts": ENROLLED_AT + timedelta(hours=hours),
                "event": name,
                "value": None if value is None else float(value),
                "country": row.get("country"),
                "store_id": row.get("store"),
                **more,
            }
        )

    for row in rows:
        event(row, 0, "enrolled", experiment_id=experiment, group_id=row["variant"])
        if row.get("pre_revenue") is not None:
            event(row, -72, "pre_purchase", row["pre_revenue"])
        if row.get("clicked"):
            event(row, 3, "clicked")
        if row.get("revenue") is not None:
            event(row, 6, "purchase", row["revenue"])
        if row.get("orders") is not None:
            event(row, 6, "orders", row["orders"])
        if row.get("converted"):
            event(row, 7, "converted")
        if row.get("latency") is not None:
            event(row, 8, "latency", row["latency"])
    return events


METRIC_CATALOG: dict[str, dict[str, Any]] = {
    "revenue": {
        "type": "mean",
        "name": "revenue",
        "entity": "user_id",
        "fact": "purchase",
        "aggregation": "sum",
        "window_days": 1,
    },
    "latency": {
        "type": "mean",
        "name": "latency",
        "entity": "user_id",
        "fact": "latency",
        "aggregation": "sum",
        "window_days": 1,
        "preferred_direction": "decrease",
    },
    "converted": {
        "type": "conversion",
        "name": "converted",
        "entity": "user_id",
        "fact": "converted",
        "window_days": 1,
    },
    "rpo": {
        "type": "ratio",
        "name": "rpo",
        "entity": "user_id",
        "numerator": {"fact": "purchase", "aggregation": "sum", "window_days": 1},
        "denominator": {"fact": "orders", "aggregation": "sum", "window_days": 1},
    },
    "retained": {
        "type": "retention",
        "name": "retained",
        "entity": "user_id",
        "fact": "purchase",
        "threshold_days": 1,
    },
}


def definitions(
    plan: AnalysisPlan | None = None,
    *,
    metrics: Sequence[str] = ("revenue",),
    design: Mapping[str, Any] | None | bool = True,
    experiment: Mapping[str, Any] | None = None,
    catalog: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Warehouse definitions over the ``events`` table for the experiment ``exp``.

    ``design`` is merged into the encouragement declaration (``False`` leaves the experiment
    without one); ``experiment`` is merged into the experiment entry, where ``None`` removes
    a key.
    """
    known = {**METRIC_CATALOG, **dict(catalog or {})}
    entry: dict[str, Any] = {
        "name": "exp",
        "exposure": "assignment",
        "unit": "user_id",
        "start": "2026-01-01T00:00:00",
        "end": "2026-01-02",
        "observation_end": "2026-01-03",
        "control_group": C,
    }
    if plan is not None:
        entry["plan"] = plan.model_dump(mode="json")
    if design is not False:
        entry["design"] = {
            "mechanism": "encouragement",
            "uptake": {"fact": "clicked"},
            "exclusion_restriction": {"justification": WHY},
            **(design if isinstance(design, Mapping) else {}),
        }
        entry["design"] = {k: v for k, v in entry["design"].items() if v is not None}
    entry.update(experiment or {})
    entry = {key: value for key, value in entry.items() if value is not None}
    return {
        "dialect": "duckdb",
        "fact_sources": [
            {
                "name": "events",
                "sql": "SELECT * FROM events",
                "timestamp_column": "ts",
                "entities": ["user_id"],
                "facts": [
                    {"name": "enrolled", "column": None},
                    {"name": "clicked", "column": None},
                    {"name": "converted", "column": None},
                    {"name": "purchase", "column": "value"},
                    {"name": "orders", "column": "value"},
                    {"name": "latency", "column": "value"},
                    {"name": "pre_purchase", "column": "value"},
                ],
                "properties": [
                    {"name": "country", "column": "country", "dtype": "string", "as_of": "static"}
                ],
            }
        ],
        "exposures": [{"name": "assignment", "fact": "enrolled"}],
        "metrics": [known[name] for name in metrics],
        "experiments": [entry],
    }


_RANDOM_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def scrub(value: Any, directory: str | None = None) -> Any:
    """A recorded value without what differs between two runs of the same code: the
    temporary directory's own path, the random identifier of a published artifact (numbered
    in order of appearance) and the random identifier of a capture."""
    paths = (
        []
        if directory is None
        else sorted({directory, os.path.realpath(directory)}, key=len, reverse=True)
    )
    seen: dict[str, str] = {}

    def text(item: str) -> str:
        for path in paths:
            item = item.replace(path, "<definitions>")
        return _RANDOM_ID.sub(lambda m: seen.setdefault(m.group(), f"<id{len(seen)}>"), item)

    def clean(item: Any) -> Any:
        if isinstance(item, str):
            return text(item)
        if isinstance(item, dict):
            return {
                text(key): clean(part)
                for key, part in item.items()
                if not (key == "snapshot_id" and _CAPTURE_ID.fullmatch(str(part)))
            }
        if isinstance(item, list):
            return [clean(part) for part in item]
        return item

    return clean(value)


_CAPTURE_ID = re.compile(r"[0-9a-f]{32}")
_DIGEST = re.compile(r"(sha256:)?[0-9a-f]{64}")
_PUBLICATION_KEYS = frozenset(
    {"source_snapshot_id", "snapshot_id", "identity_hash", "family_id", "$key"}
)


def unpublished(value: Any) -> Any:
    """A read of a published artifact without what its random publication identifier decides.

    The source snapshot digest of such a read, and the cell and family digests built on it,
    differ between two publications of the same data; they are replaced by a fixed word.
    Today's package lists families in the order of those digests, so the family lists are put
    in the order of their content instead.
    """

    def clean(item: Any, key: str | None = None, parent: str | None = None) -> Any:
        if isinstance(item, dict):
            return {
                name: "<publication digest>"
                if name in _PUBLICATION_KEYS and isinstance(part, str) and _DIGEST.fullmatch(part)
                else clean(part, name, key)
                for name, part in item.items()
            }
        if isinstance(item, list):
            parts = [clean(part, key, parent) for part in item]
            if key == "families" or (key == "$json" and parent == "retained_family"):
                parts.sort(key=lambda part: json.dumps(part, sort_keys=True))
            return parts
        return item

    return clean(value)


class Warehouse:
    """One in-memory DuckDB database with an ``events`` table and a directory of definitions."""

    def __init__(self, con: Any, directory: str) -> None:
        self.con, self.directory = con, directory

    def bind(self, declared: Mapping[str, Any] | str, **options: Any) -> Any:
        """Write the definitions (YAML text, or a mapping as JSON, which YAML reads) and bind."""
        text = declared if isinstance(declared, str) else json.dumps(declared, indent=1)
        Path(self.directory, "definitions.yaml").write_text(text, encoding="utf-8")
        bound = {"experiment_name": "exp", "source_snapshot_evidence": SNAPSHOT, **options}
        return from_definitions(self.directory, self.con, **bound)

    def read(
        self,
        declared: Mapping[str, Any] | str,
        *,
        binding: Mapping[str, Any] | None = None,
        before: Callable[[Any, Any], Any] | None = None,
        **reading: Any,
    ) -> dict[str, Any]:
        """Bind and read; ``before(experiment, reader)`` runs first, while the reader is open."""
        try:
            experiment, reader = self.bind(declared, **dict(binding or {}))
        except Exception as error:
            return scrub({"bind": {"$raised": raised(error)}}, self.directory)
        with reader:
            out: dict[str, Any] = {}
            if before is not None:
                out["before"] = attempt(lambda: before(experiment, reader))
            out.update(read(experiment, reader, **reading))
        return scrub(out, self.directory)

    def many(
        self,
        declared: Mapping[str, Any] | str,
        readings: Mapping[str, Mapping[str, Any]],
        *,
        artifact: bool = False,
        binding: Mapping[str, Any] | None = None,
        before: Callable[[Any, Any], Any] | None = None,
    ) -> dict[str, Any]:
        """Bind once (the definitions, or their published artifact) and read several times."""
        try:
            bound = (self.adopt if artifact else self.bind)(declared, **dict(binding or {}))
        except Exception as error:
            stage = "publish" if artifact else "bind"
            return scrub({stage: {"$raised": raised(error)}}, self.directory)
        experiment, reader = bound
        out: dict[str, Any] = {}
        with reader:
            if before is not None:
                out["before"] = attempt(lambda: before(experiment, reader))
            for name, reading in readings.items():
                out[name] = read(experiment, reader, **reading)
        out = scrub(out, self.directory)
        return unpublished(out) if artifact else out

    def adopt(self, declared: Mapping[str, Any] | str, **options: Any) -> Any:
        """Publish the bound experiment's unit-day artifact with every extension its catalog
        offers, and bind the published copy."""
        experiment, reader = self.bind(declared, **options)
        with reader:
            context = artifact_context(experiment, reader)
            store = WarehouseArtifactStore(self.con, schema_name="artifacts")
            requests = [entry.request for entry in unit_day_artifact_extension_catalog(context)]
            reference = publish_unit_day_artifact(experiment, reader, store, extensions=requests)
        return from_unit_day_artifact(store, reference, expected_context=context)

    def read_artifact(
        self,
        declared: Mapping[str, Any] | str,
        *,
        binding: Mapping[str, Any] | None = None,
        before: Callable[[Any, Any], Any] | None = None,
        **reading: Any,
    ) -> dict[str, Any]:
        try:
            experiment, reader = self.adopt(declared, **dict(binding or {}))
        except Exception as error:
            return scrub({"publish": {"$raised": raised(error)}}, self.directory)
        with reader:
            out: dict[str, Any] = {}
            if before is not None:
                out["before"] = attempt(lambda: before(experiment, reader))
            out.update(read(experiment, reader, **reading))
        return unpublished(scrub(out, self.directory))


@contextmanager
def warehouse(events: Sequence[Mapping[str, Any]], **tables: Any) -> Iterator[Warehouse]:
    """A fresh single-threaded DuckDB database holding ``events`` (and any further ``tables``)."""
    con = ibis.duckdb.connect()
    con.raw_sql("SET threads = 1")
    with tempfile.TemporaryDirectory() as directory:
        try:
            if isinstance(events, pa.Table):
                con.create_table("events", obj=events)
            else:
                con.create_table("events", obj=pa.Table.from_pylist(list(events), EVENT_SCHEMA))
            for name, obj in tables.items():
                con.create_table(name, obj=obj)
            yield Warehouse(con, directory)
        finally:
            con.disconnect()


def replay(experiment: Any, reader: Any, metrics: Any, **binding: Any) -> Any:
    """Save the reader's moments to a file and bind what the file holds with ``from_moments``."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "moments.parquet"
        export_moments(experiment, reader, path)
        saved = pq.read_table(path).to_pylist()
    return from_moments(saved, metrics=metrics, **binding)


def read_moments(
    experiment: Any, reader: Any, metrics: Any, *, binding: Mapping[str, Any], **reading: Any
) -> dict[str, Any]:
    try:
        replayed = replay(experiment, reader, metrics, **binding)
    except Exception as error:
        return {"replay": {"$raised": raised(error)}}
    return read(*replayed, **reading)


SOURCES = ("summary", "panel", "definitions", "artifact", "moments")


def every_source(
    rows: Sequence[Mapping[str, Any]],
    specs: Sequence[MetricSpec],
    *,
    plan: AnalysisPlan | None = None,
    design: Mapping[str, Any] | None = None,
    declared: Mapping[str, Any] | None = None,
    sources: Sequence[str] = SOURCES,
    binding: Mapping[str, Any] | None = None,
    panel: Mapping[str, Any] | None = None,
    **reading: Any,
) -> dict[str, Any]:
    """The same per-unit rows through each way data comes in, read the same way.

    ``design`` holds the design options in the form warehouse definitions take; the
    dataframe and moments routes build the same ``Encouragement`` from it. ``declared``
    replaces the warehouse definitions; ``binding`` adds ``from_frame`` options.
    """
    yaml_design = {"exclusion_restriction": {"justification": WHY}, **dict(design or {})}
    options: dict[str, Any] = {
        k: v for k, v in yaml_design.items() if k not in ("uptake", "exclusion_restriction")
    }
    options["uptake"] = UptakeSpec(**{"fact": "clicked", **yaml_design.get("uptake", {})})
    exclusion = yaml_design.get("exclusion_restriction")
    options["exclusion_restriction"] = (
        None if exclusion is None else ExclusionRestriction(**exclusion)
    )
    built = encouragement(**options)
    more = dict(binding or {})
    names = [spec.name for spec in specs]
    # Warehouse definitions require a plan, so every route is given the same one.
    plan = AnalysisPlan(secondaries=tuple(names)) if plan is None else plan
    planned = {"plan": plan}
    shown = definitions(plan, metrics=names, design=yaml_design) if declared is None else declared
    out: dict[str, Any] = {}
    if "summary" in sources:
        out["summary"] = analyze(rows, specs, design=built, reading=reading, **planned, **more)
    if "panel" in sources:
        out["panel"] = analyze(
            one_day(rows),
            specs,
            design=built,
            reading=reading,
            **planned,
            **{**PANEL, **more, **dict(panel or {})},
        )
    if "moments" in sources:
        try:
            summary = bind(rows, specs, design=built, **planned, **more)
        except Exception as error:
            out["moments"] = {"bind": {"$raised": raised(error)}}
        else:
            out["moments"] = read_moments(
                *summary, specs, binding={"design": built, **planned}, **reading
            )
    if "definitions" in sources or "artifact" in sources:
        with warehouse(event_rows(rows)) as house:
            if "definitions" in sources:
                out["definitions"] = house.read(shown, **reading)
            if "artifact" in sources:
                out["artifact"] = house.read_artifact(shown, **reading)
    return out


def switchback_refusal() -> Any:
    """A valid switchback frame bound with an encouragement design as its identification."""
    rows = [
        {
            "unit": f"s{unit}",
            "cycle": cycle,
            "period": period,
            "step": 0,
            "group": (C, E)[(unit + cycle + period) % 2],
            "revenue": 10.0 + unit + cycle + 0.5 * period,
        }
        for unit in range(4)
        for cycle in range(6)
        for period in range(2)
    ]
    assignment = SwitchbackAssignment(
        sequence=IndependentBernoulliOrder(probability_ct=0.5),
        window=SwitchbackWindow(
            washout_steps=0, observation_steps=1, carryover_order=0, burnout_steps=0
        ),
    )
    return attempt(
        lambda: from_switchback_frame(
            pl.DataFrame(rows),
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics=[REVENUE],
            assignment=assignment,
            identification=encouragement(),
        )
    )


# --------------------------------------------------------------------------------------
# guide.*: the examples of docs/guides/encouragement.md, as written there
# --------------------------------------------------------------------------------------


def guide_frame() -> pd.DataFrame:
    n = 400
    clicked = np.concatenate([np.zeros(200), np.ones(100), np.zeros(100)])
    return pd.DataFrame(
        {
            "user_id": [f"u{i:03d}" for i in range(n)],
            "variant": ["control"] * 200 + ["encouraged"] * 200,
            "clicked": clicked,
            "revenue": 8.0 + 3.0 * clicked + np.tile([-1.0, 1.0], 200),
        }
    )


@call("guide.declare", "encouragement.md: declare assignment and uptake; ITT, uptake and LATE")
def guide_declare():
    experiment, reader = increment.from_frame(
        guide_frame(),
        shape="summary",
        unit="user_id",
        group="variant",
        metrics={"revenue": "mean"},
        design=increment.Encouragement(
            control_group="control",
            uptake=increment.UptakeSpec(fact="clicked"),
            one_sided=True,
            exclusion_restriction=increment.ExclusionRestriction(
                justification="the prompt affects revenue only through help-button clicks",
            ),
        ),
    )

    def printed(_experiment: Any, _reader: Any, result: Any) -> dict[str, Any]:
        results = result.readout()
        itt = next(row for row in results if row.estimand == "itt")
        compliance = next(row for row in results if row.estimand == "compliance")
        late = next(
            row for row in results if row.estimand == "late" and row.value_scale == "absolute"
        )
        return {
            "itt": itt.lift.value,
            "uptake_points": 100 * compliance.lift.value,
            "late": late.lift.value,
        }

    return read(experiment, reader, cells=True, then=printed)


@call(
    "guide.without_exclusion",
    "encouragement.md: no exclusion declared; ITT and compliance run, any request with LATE refuses",
)
def guide_without_exclusion():
    design = encouragement(exclusion_restriction=None, one_sided=True)
    weak = encouragement(exclusion_restriction=None)
    requests = {
        "default": {},
        "itt_compliance": {"estimands": ("itt", "compliance")},
        "late": {"estimands": ("late",)},
        "itt_late": {"estimands": ("itt", "late")},
    }
    return {
        "strong": grid(
            requests,
            lambda options: light(
                guide_frame(), {"revenue": "mean"}, design=design, reading=options
            ),
        ),
        "weak_first_stage": grid(
            requests, lambda options: light(WEAK, [REVENUE], design=weak, reading=options)
        ),
    }


@call(
    "guide.breakout_without_exclusion",
    "encouragement.md: a breakout view refuses LATE without exclusion and takes no estimands; "
    "the whole-window view with estimands is the route",
)
def guide_breakout_without_exclusion():
    design = encouragement(exclusion_restriction=None)
    whole = View(view="run", grain="total")
    return {
        "breakout": light(
            UNITS, [REVENUE], design=design, breakouts=["country"], reading={"view": BY_COUNTRY}
        ),
        "breakout_estimands": light(
            UNITS,
            [REVENUE],
            design=design,
            breakouts=["country"],
            reading={"view": BY_COUNTRY, "estimands": ("itt", "compliance")},
        ),
        "breakout_with_exclusion": light(
            UNITS, [REVENUE], breakouts=["country"], reading={"view": BY_COUNTRY}
        ),
        "whole_window": light(
            UNITS,
            [REVENUE],
            design=design,
            breakouts=["country"],
            reading={"views": (whole,), "estimands": ("itt", "compliance")},
        ),
    }


@call(
    "guide.late_unavailable",
    "encouragement.md: a weak first stage and a reversed one keep the LATE row with a failure code",
)
def guide_late_unavailable():
    return {"weak": analyze(WEAK, [REVENUE]), "negative": analyze(REVERSED, [REVENUE])}


GUARDED = AnalysisPlan(
    primary="revenue", guardrails=(ExperimentMetric(metric="latency", margin=0.05),)
)


@call(
    "guide.margins",
    "encouragement.md: a guardrail margin applies to whole-window ITT; LATE without ITT, as-of, "
    "breakout and sequential margins refuse",
)
def guide_margins():
    metrics = [REVENUE, LATENCY]
    windowed = [
        MetricSpec(name="revenue", type="mean", window_days=2),
        MetricSpec(name="latency", type="mean", window_days=2, preferred_direction="decrease"),
    ]
    panel = changed(staggered(UNITS), lambda i, row: row.update(latency=100.0 + i % 7))
    sequential = AnalysisPlan(
        primary="revenue",
        guardrails=(ExperimentMetric(metric="latency", margin=0.05),),
        inference={"kind": "asymptotic_mean", "expected_decision_sample_size": 400},
    )
    return {
        "itt": analyze(UNITS, metrics, plan=GUARDED),
        "margin_abs": light(
            UNITS,
            metrics,
            plan=AnalysisPlan(
                primary="revenue", guardrails=(ExperimentMetric(metric="latency", margin_abs=2.0),)
            ),
        ),
        "late_without_itt": light(
            UNITS, metrics, plan=GUARDED, reading={"estimands": ("compliance", "late")}
        ),
        "compliance_only": light(
            UNITS, metrics, plan=GUARDED, reading={"estimands": ("compliance",)}
        ),
        "margin_missing": light(
            UNITS, metrics, plan=AnalysisPlan(primary="revenue", guardrails=("latency",))
        ),
        "asof": light(panel, windowed, plan=GUARDED, reading={"view": ASOF}, **FOLLOWED),
        "breakout": light(
            UNITS, metrics, plan=GUARDED, breakouts=["country"], reading={"view": BY_COUNTRY}
        ),
        "sequential": light(
            UNITS,
            metrics,
            plan=sequential,
            design=encouragement(allocation={C: 0.5, E: 0.5}),
        ),
    }


@call(
    "guide.uptake_only",
    "encouragement.md: uptake without outcomes; metrics=[] with estimands=('compliance',), and "
    "the requests that refuse",
)
def guide_uptake_only():
    return {
        "summary": analyze(UNITS, [], reading={"estimands": ("compliance",)}),
        "panel": light(staggered(UNITS), [], reading={"estimands": ("compliance",)}, **FOLLOWED),
        "declared_metric_ignored": light(UNITS, [REVENUE], reading={"estimands": ("compliance",)}),
        "unknown_metric": light(
            UNITS, [], reading={"estimands": ("compliance",), "metrics": ["revenue"]}
        ),
        "itt_without_outcome": light(UNITS, [], reading={"estimands": ("itt", "compliance")}),
        "late_without_outcome": light(UNITS, [], reading={"estimands": ("compliance", "late")}),
        "asof_without_outcome": light(
            staggered(UNITS),
            [],
            reading={"view": ASOF, "estimands": ("itt", "compliance")},
            **FOLLOWED,
        ),
        "asof_compliance": light(
            staggered(UNITS), [], reading={"view": ASOF, "estimands": ("compliance",)}, **FOLLOWED
        ),
        "default_request_empty_catalog": light(UNITS, []),
        "itt_alone_empty_catalog": light(UNITS, [], reading={"estimands": ("itt",)}),
        "panel_skip": light(
            staggered(UNITS),
            [MetricSpec(name="revenue", type="mean", missing="skip")],
            reading={"estimands": ("compliance",)},
            **FOLLOWED,
        ),
    }


@call(
    "guide.daily_monitoring",
    "encouragement.md: daily uptake is a first-stage rate; per-day LATE and ITT refuse",
)
def guide_daily_monitoring():
    panel = staggered(UNITS)
    return {
        "daily_default": light(panel, [REVENUE], reading={"view": DAILY}, **FOLLOWED),
        "daily_compliance": analyze(
            panel, [REVENUE], reading={"view": DAILY, "estimands": ("compliance",)}, **FOLLOWED
        ),
        "daily_itt": light(
            panel, [REVENUE], reading={"view": DAILY, "estimands": ("itt",)}, **FOLLOWED
        ),
        "daily_itt_compliance": light(
            panel,
            [REVENUE],
            reading={"view": DAILY, "estimands": ("itt", "compliance")},
            **FOLLOWED,
        ),
    }


# --------------------------------------------------------------------------------------
# reference.*: docs/reference/causal-methods.md, "Encouragement designs"
# --------------------------------------------------------------------------------------

DAILY_WAREHOUSE_YAML = """
dialect: duckdb
fact_sources:
  - name: events
    sql: SELECT * FROM events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - name: revenue
        column: value
      - name: enrolled
        column: null
      - name: saw_surface
        column: null
      - name: clicked
        column: null
exposures:
  - name: assignment
    fact: enrolled
  - name: saw_surface
    fact: saw_surface
metrics:
  - name: revenue
    type: mean
    entity: user_id
    fact: revenue
    window_days: 3
    aggregation: sum
experiments:
  - name: encouragement_example
    exposure: assignment
    trigger: saw_surface
    unit: user_id
    start: 2026-01-01T00:00:00
    end: 2026-01-03
    observation_end: 2026-01-04
    control_group: control
    plan:
      secondaries: [revenue]
    design:
      mechanism: encouragement
      uptake:
        fact: clicked
    """


def daily_warehouse_events() -> pa.Table:
    return pa.table(
        {
            "experiment_id": ["encouragement_example"] * 8,
            "user_id": ["c1", "t1", "c1", "t1", "c1", "t1", "c1", "t1"],
            "group_id": ["control", "encouraged"] * 4,
            "ts": [
                datetime(2026, 1, 1),
                datetime(2026, 1, 1),
                datetime(2026, 1, 2),
                datetime(2026, 1, 2),
                datetime(2026, 1, 2),
                datetime(2026, 1, 2),
                datetime(2026, 1, 3),
                datetime(2026, 1, 3),
            ],
            "event": [
                "enrolled",
                "enrolled",
                "saw_surface",
                "saw_surface",
                "clicked",
                "clicked",
                "revenue",
                "revenue",
            ],
            "value": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0],
        }
    )


@call(
    "reference.daily_warehouse",
    "causal-methods.md: the daily warehouse example; triggered daily compliance from definitions",
)
def reference_daily_warehouse():
    triggered_daily = increment.View.daily(population="triggered")
    triggered_asof = increment.View.asof(population="triggered")
    with warehouse(daily_warehouse_events()) as house:
        binding = {"experiment_name": "encouragement_example"}
        requests = {
            "triggered_daily_compliance": (triggered_daily, {"estimands": ("compliance",)}),
            "triggered_daily_default": (triggered_daily, {}),
            "triggered_asof_compliance": (triggered_asof, {"estimands": ("compliance",)}),
            "assigned_daily_compliance": (DAILY, {"estimands": ("compliance",)}),
            "whole_window_itt_compliance": (None, {"estimands": ("itt", "compliance")}),
            "whole_window_default": (None, {}),
        }
        return {
            name: house.read(DAILY_WAREHOUSE_YAML, binding=binding, view=view, **options)
            for name, (view, options) in requests.items()
        }


@call(
    "reference.first_stage_without_variance",
    "causal-methods.md: everyone in control takes up and nobody encouraged does; the first-stage "
    "z is null with its reason",
)
def reference_first_stage_without_variance():
    def flipped(_index: int, row: dict[str, Any]) -> None:
        row["clicked"] = int(row["variant"] == C)

    def certain(_index: int, row: dict[str, Any]) -> None:
        row["clicked"] = int(row["variant"] == E)

    def nobody(_index: int, row: dict[str, Any]) -> None:
        row["clicked"] = 0

    def everybody(_index: int, row: dict[str, Any]) -> None:
        row["clicked"] = 1

    return {
        "control_all_encouraged_none": analyze(changed(UNITS, flipped), [REVENUE]),
        "control_none_encouraged_all": analyze(changed(UNITS, certain), [REVENUE]),
        "nobody": light(changed(UNITS, nobody), [REVENUE]),
        "everybody": light(changed(UNITS, everybody), [REVENUE]),
        "nobody_one_sided": light(
            changed(UNITS, nobody), [REVENUE], design=encouragement(one_sided=True)
        ),
    }


@call(
    "reference.cohorts",
    "causal-methods.md: compliance uses enrolled units whatever the outcomes; each outcome's "
    "LATE uses its own cohort, and one cohort can fail while another passes",
)
def reference_cohorts():
    def no_treated_revenue(_index: int, row: dict[str, Any]) -> None:
        if row["variant"] == E:
            row["revenue"] = None

    def takers_lose_latency(_index: int, row: dict[str, Any]) -> None:
        # Among units with a latency value the first stage is weak: most takers have none.
        if row["variant"] == E and row["clicked"] and _index % 16:
            row["latency"] = None

    skipping = [
        MetricSpec(name="revenue", type="mean", missing="skip"),
        MetricSpec(name="latency", type="mean", missing="skip"),
    ]
    thinned = changed(UNITS, takers_lose_latency)
    return {
        "all_treated_outcomes_missing": every_source(
            changed(UNITS, no_treated_revenue),
            [MetricSpec(name="revenue", type="mean", missing="skip")],
            estimands=("compliance",),
            detail="rows",
        ),
        "all_treated_outcomes_missing_default": light(
            changed(UNITS, no_treated_revenue),
            [MetricSpec(name="revenue", type="mean", missing="skip")],
        ),
        "one_cohort_weak": analyze(thinned, skipping),
        "one_cohort_weak_other_order": light(thinned, skipping[::-1]),
        "one_cohort_weak_with_cuped_sensitivity": light(
            thinned,
            [
                MetricSpec(name="revenue", type="mean", missing="skip"),
                MetricSpec(
                    name="latency", type="mean", missing="skip", sensitivity_methods=(CUPED,)
                ),
            ],
        ),
    }


def window_boundary_events() -> list[dict[str, Any]]:
    """Enrolment at noon; uptake at exposure, 21 hours later, exactly 24 hours later, a minute
    before exposure, and never: five groups of the encouraged arm."""
    noon = datetime(2026, 1, 1, 12)
    rows = unit_rows(n=200, uptake={C: 0.0, E: 0.0})
    events = []
    for index, row in enumerate(rows):
        base = {"user_id": row["user_id"], "country": row["country"], "store_id": row["store"]}
        events.append(
            {
                **base,
                "experiment_id": "exp",
                "group_id": row["variant"],
                "ts": noon,
                "event": "enrolled",
                "value": None,
            }
        )
        events.append(
            {
                **base,
                "experiment_id": None,
                "group_id": None,
                "ts": noon + timedelta(hours=2),
                "event": "purchase",
                "value": row["revenue"] + (2.0 if index % 10 in (1, 3) else 0.0),
            }
        )
        offset = {1: timedelta(0), 3: timedelta(hours=21), 5: timedelta(days=1)}.get(index % 10)
        if index % 10 == 7:
            offset = -timedelta(minutes=1)
        if offset is not None:
            events.append(
                {
                    **base,
                    "experiment_id": None,
                    "group_id": None,
                    "ts": noon + offset,
                    "event": "clicked",
                    "value": None,
                }
            )
    return events


@call(
    "reference.uptake_window_boundaries",
    "causal-methods.md: a one-day uptake window from definitions is [assignment, assignment+24h) "
    "on raw timestamps; unbounded and longer windows beside it",
)
def reference_uptake_window_boundaries():
    plan = AnalysisPlan(secondaries=["revenue"])
    with warehouse(window_boundary_events()) as house:
        return {
            name: house.read(
                definitions(
                    plan,
                    design={"uptake": uptake},
                    experiment={"start": "2026-01-01T12:00:00", "end": "2026-01-03"},
                ),
                detail="rows",
            )
            for name, uptake in {
                "window_1": {"fact": "clicked", "window_days": 1},
                "window_2": {"fact": "clicked", "window_days": 2},
                "unbounded": {"fact": "clicked"},
            }.items()
        }


# --------------------------------------------------------------------------------------
# notebook.*: examples/encouragement.py (docs/examples/encouragement.md), as written there.
# Its data come from ``numpy.random.default_rng``; the rows depend on numpy's generator.
# --------------------------------------------------------------------------------------


def simulate_encouragement(
    rng, n_per_arm, control_uptake, encouraged_uptake, tau, base=20.0, noise_sd=6.0
):
    """Two-sided encouragement with monotone latent uptake thresholds."""
    rows = []
    for group, uptake_rate in (("control", control_uptake), ("encouraged", encouraged_uptake)):
        uptake_rank = rng.uniform(size=n_per_arm)
        clicked = (uptake_rank < uptake_rate).astype(int)
        revenue = base + tau * clicked + rng.normal(0, noise_sd, size=n_per_arm)
        rows.extend(
            (f"{group[0]}{i:04d}", group, float(revenue[i]), int(clicked[i]))
            for i in range(n_per_arm)
        )
    return pd.DataFrame(rows, columns=["user_id", "variant", "revenue", "clicked"])


NOTEBOOK_DESIGN = increment.Encouragement(
    control_group="control",
    uptake=increment.UptakeSpec(fact="clicked"),
    exclusion_restriction=increment.ExclusionRestriction(
        justification="the randomized prompt affects revenue only through help-button clicks",
    ),
    one_sided=False,
)


@call("notebook.results", "encouragement notebook: 1,500 users per arm, two-sided design")
def notebook_results():
    frame = simulate_encouragement(
        np.random.default_rng(42),
        n_per_arm=1500,
        control_uptake=0.12,
        encouraged_uptake=0.55,
        tau=18.0,
    )
    return analyze(
        frame,
        {"revenue": "mean"},
        shape="summary",
        unit="user_id",
        group="variant",
        design=NOTEBOOK_DESIGN,
    )


@call("notebook.weak_encouragement", "encouragement notebook: 40 users per arm, LATE omitted")
def notebook_weak_encouragement():
    frame = simulate_encouragement(
        np.random.default_rng(7),
        n_per_arm=40,
        control_uptake=0.12,
        encouraged_uptake=0.16,
        tau=18.0,
    )
    return analyze(frame, {"revenue": "mean"}, design=NOTEBOOK_DESIGN)


NOTEBOOK_WINDOW = 7


def notebook_monitor_panel() -> tuple[pd.DataFrame, list[Any]]:
    window_days = NOTEBOOK_WINDOW
    rng = np.random.default_rng(3)
    users = simulate_encouragement(
        rng, n_per_arm=250, control_uptake=0.12, encouraged_uptake=0.55, tau=18.0
    ).reset_index(drop=True)
    users["user_id"] = "u" + users.index.astype(str)
    enrollment = pd.date_range("2026-03-01", periods=21, freq="D")
    users["exposed_on"] = enrollment[users.index % len(enrollment)]
    click_day = users["exposed_on"] + pd.to_timedelta(
        rng.integers(0, window_days, size=len(users)), unit="D"
    )
    revenue_day = users["exposed_on"] + pd.to_timedelta(
        rng.integers(0, window_days, size=len(users)), unit="D"
    )
    columns = ["user_id", "variant", "ds", "exposed_on", "revenue", "clicked"]
    rows = pd.concat(
        [
            users.assign(ds=users["exposed_on"], revenue=0.0, clicked=0.0),
            users.assign(ds=click_day, revenue=0.0),
            users.assign(ds=revenue_day, clicked=0.0),
            users.assign(
                ds=users["exposed_on"] + pd.Timedelta(days=window_days), revenue=0.0, clicked=0.0
            ),
        ],
        ignore_index=True,
    )[columns]
    rows["ds"] = rows["ds"].dt.date
    rows["exposed_on"] = rows["exposed_on"].dt.date
    panel = rows.groupby(["user_id", "variant", "ds", "exposed_on"], as_index=False)[
        ["revenue", "clicked"]
    ].sum()
    completion_days = sorted(
        {exposed + pd.Timedelta(days=window_days) for exposed in users["exposed_on"].dt.date}
    )
    return panel, completion_days


NOTEBOOK_MONITOR_DESIGN = increment.Encouragement(
    control_group="control",
    uptake=increment.UptakeSpec(fact="clicked", window_days=NOTEBOOK_WINDOW),
    exclusion_restriction=increment.ExclusionRestriction(
        justification="the randomized prompt affects revenue only through help-button clicks",
    ),
    one_sided=False,
)
NOTEBOOK_MONITOR_METRICS = [
    increment.MetricSpec(name="revenue", type="mean", window_days=NOTEBOOK_WINDOW)
]
NOTEBOOK_ROLES = {
    "shape": "panel",
    "unit": "user_id",
    "group": "variant",
    "date": "ds",
    "exposure_date": "exposed_on",
    "experiment_id": "help_button_prompt",
}


@call(
    "notebook.monitor_fixed",
    "encouragement notebook: the per-day view refuses; LATE as windows close on the "
    "completed-window as-of view",
)
def notebook_monitor_fixed():
    panel, _ = notebook_monitor_panel()
    roles = {"design": NOTEBOOK_MONITOR_DESIGN, **NOTEBOOK_ROLES}
    return {
        "daily_view": light(
            panel, NOTEBOOK_MONITOR_METRICS, reading={"view": increment.View.daily()}, **roles
        ),
        "completed_windows": analyze(
            panel,
            NOTEBOOK_MONITOR_METRICS,
            reading={"view": increment.View.asof(completion_policy=True)},
            **roles,
        ),
    }


def notebook_registration(alpha: Any = None) -> Any:
    prior = PredictivePrior(kind="beta", a=1, b=1)
    cell: dict[str, Any] = {"metric": "uptake", "group_id": "encouraged", "estimand": "compliance"}
    if alpha is not None:
        cell["alpha"] = alpha
    return SequentialRegistration(
        source_id="help_button_prompt",
        control_group="control",
        committed_before_data=True,
        definitions_id=sequential_definition_id(
            [synthesise_metric(spec) for spec in NOTEBOOK_MONITOR_METRICS],
            NOTEBOOK_MONITOR_DESIGN,
            transformations=NOTEBOOK_MONITOR_METRICS,
            source_mapping=frame_observation_mapping(
                unit="user_id",
                group="variant",
                date="ds",
                exposure_date="exposed_on",
                uptake="clicked",
            ),
        ),
        reveal=JointReveal(
            filtration_id="help-button-finalized-units",
            independent_unit_vectors=True,
            simultaneous_metrics=True,
            outcome_independent_order=True,
            immutable_finalized_outcomes=True,
            longest_window_days=NOTEBOOK_WINDOW,
        ),
        models=(
            SequentialModel(
                metric="uptake",
                observable="uptake",
                law="bernoulli",
                control_prior=prior,
                treatment_prior=prior,
                positive_population_control=True,
            ),
        ),
        roster=(SequentialCell(**cell),),
    )


def notebook_registered(panel: Any, registration: Any = None) -> Any:
    registration = notebook_registration() if registration is None else registration
    plan = increment.AnalysisPlan(
        inference=increment.InferenceSpec(kind="always_valid", registration=registration),
        compliance=SequentialCompliancePolicy(alpha=registration.roster[0].alpha),
    )
    return increment.from_frame(
        panel,
        metrics=NOTEBOOK_MONITOR_METRICS,
        design=NOTEBOOK_MONITOR_DESIGN,
        plan=plan,
        **NOTEBOOK_ROLES,
    )


def checkpoint(snapshot: Any) -> Any:
    """What a sequential checkpoint carries to the next step.

    The per-unit proofs are counted, not listed; an ancestor is its prefix and its size.
    """
    return {
        "content_id": snapshot.content_id(),
        "parent_id": snapshot.parent_id,
        "prefix_id": snapshot.prefix_id,
        "registration_id": snapshot.registration_id,
        "finalized": snapshot.finalized,
        "frozen": snapshot.frozen,
        "population": snapshot.population,
        "reveal_cursor": snapshot.reveal_cursor,
        "ancestors": [(ancestor.prefix_id, ancestor.n_records) for ancestor in snapshot.ancestors],
        "assignment_counts": snapshot.assignment_counts,
        "n_records": len(snapshot.records),
        "states": snapshot.states,
        "triggered": None if snapshot.triggered is None else checkpoint(snapshot.triggered),
    }


@call(
    "notebook.monitor_registered",
    "encouragement notebook: a registered uptake sequence; one finalized capture and one "
    "completed-window compliance read per completion day, each step reading the state before it",
)
def notebook_monitor_registered():
    panel, completion_days = notebook_monitor_panel()
    experiment, reader = notebook_registered(panel)
    completed = increment.View.asof(completion_policy=True)
    steps = []
    for capture_date in completion_days:
        step: dict[str, Any] = {"as_of": capture_date}
        try:
            snapshot = capture_sequential(experiment, reader, finalized=True, as_of=capture_date)
        except Exception as error:
            step["capture"] = {"$raised": raised(error)}
        else:
            step["capture"] = attempt(lambda s=snapshot: checkpoint(s))
        step["read"] = read(
            experiment, reader, view=completed, detail="rows", estimands=("compliance",)
        )
        steps.append(step)
    return {"registration": attempt(notebook_registration), "steps": steps}


# --------------------------------------------------------------------------------------
# option.*: every documented option of the design and of the request
# --------------------------------------------------------------------------------------


def first_stage_z(rows: Any, **binding: Any) -> float:
    """The first-stage z of the revenue cohort, read from a LATE row no gate would let through."""
    experiment, reader = bind(
        rows, [REVENUE], design=encouragement(min_first_stage_z=1e300), **binding
    )
    late = next(row for row in run(experiment, reader).readout() if row.estimand == "late")
    return late.failure_context["first_stage_z"]


@call(
    "option.one_sided",
    "one_sided False and True, with and without control uptake; True with control uptake refuses",
)
def option_one_sided():
    return {
        f"one_sided_{flag}.{name}": light(rows, [REVENUE], design=encouragement(one_sided=flag))
        for flag in (False, True)
        for name, rows in (("control_uptake", UNITS), ("no_control_uptake", NO_CONTROL_UPTAKE))
    }


@call(
    "option.min_first_stage_z",
    "min_first_stage_z: default, typical, both ends of (0, inf) and values outside; on a first "
    "stage of z about 3",
)
def option_min_first_stage_z():
    modest = unit_rows(uptake={C: 0.30, E: 0.45})
    values = {
        "default": None,
        "2": 2.0,
        "3": 3.0,
        "smallest": 5e-324,
        "largest": 1.7976931348623157e308,
        "zero": 0.0,
        "negative": -1.0,
        "inf": math.inf,
        "nan": math.nan,
        "integer": 2,
        "text": "2",
        "true": True,
    }

    def one(value: Any) -> Any:
        options = {} if value is None else {"min_first_stage_z": value}
        return light(modest, [REVENUE], design=encouragement(**options))

    return {"first_stage_z": attempt(lambda: first_stage_z(modest)), **grid(values, one)}


@call(
    "threshold.first_stage_gate",
    "the LATE gate at its edge: z equal to the gate passes, the next float above z as the gate "
    "suppresses; the near-gate caveat ends at gate+1",
)
def threshold_first_stage_gate():
    modest = unit_rows(uptake={C: 0.30, E: 0.45})
    z = first_stage_z(modest)
    gates = {
        "gate_equals_z": z,
        "gate_just_above_z": math.nextafter(z, math.inf),
        "gate_just_below_z": math.nextafter(z, 0.0),
        "gate_one_below_z": z - 1.0,
        "gate_just_over_one_below_z": math.nextafter(z - 1.0, math.inf),
        "gate_just_under_one_below_z": math.nextafter(z - 1.0, 0.0),
    }
    return {
        "z": z,
        **grid(
            gates, lambda g: light(modest, [REVENUE], design=encouragement(min_first_stage_z=g))
        ),
    }


@call(
    "threshold.negative_first_stage",
    "a reversed first stage: z at or below minus the gate is 'negative', above it is 'weak'",
)
def threshold_negative_first_stage():
    reversed_ = unit_rows(uptake={C: 0.45, E: 0.30})
    z = first_stage_z(reversed_)
    gates = {
        "gate_equals_minus_z": -z,
        "gate_just_above_minus_z": math.nextafter(-z, math.inf),
        "gate_just_below_minus_z": math.nextafter(-z, 0.0),
    }
    return {
        "z": z,
        **grid(
            gates, lambda g: light(reversed_, [REVENUE], design=encouragement(min_first_stage_z=g))
        ),
    }


@call(
    "option.uptake_window_days",
    "UptakeSpec.window_days: None, 1, 2, 3 and a long window on a panel and a summary; 0, "
    "negative, boolean, fractional and text refuse",
)
def option_uptake_window_days():
    panel = staggered(UNITS)
    windows = {"none": None, "1": 1, "2": 2, "3": 3, "400": 400}

    def spec(value: Any) -> Any:
        return encouragement(uptake=UptakeSpec(fact="clicked", window_days=value))

    return {
        "panel": grid(windows, lambda w: light(panel, [REVENUE], design=spec(w), **FOLLOWED)),
        "panel_without_exposure_date": grid(
            {"none": None, "1": 1}, lambda w: light(panel, [REVENUE], design=spec(w), **PANEL)
        ),
        "summary": grid({"none": None, "1": 1}, lambda w: light(UNITS, [REVENUE], design=spec(w))),
        "declared": grid(
            {
                "zero": 0,
                "negative": -1,
                "true": True,
                "fraction": 1.5,
                "whole_float": 2.0,
                "text": "7",
            },
            lambda w: UptakeSpec(fact="clicked", window_days=w),
        ),
    }


@call(
    "option.uptake_fact",
    "UptakeSpec.fact names the uptake column; from_frame(uptake=) overrides it; booleans and "
    "0/1 floats are accepted",
)
def option_uptake_fact():
    renamed = changed(UNITS, lambda i, row: row.update(took=row.pop("clicked")))
    both = changed(UNITS, lambda i, row: row.update(took=1 - row["clicked"]))
    return {
        "fact": light(renamed, [REVENUE], design=encouragement(uptake=UptakeSpec(fact="took"))),
        "override": light(renamed, [REVENUE], uptake="took"),
        "override_wins": light(both, [REVENUE], uptake="took"),
        "fact_missing": light(renamed, [REVENUE]),
        "override_missing": light(UNITS, [REVENUE], uptake="took"),
        "boolean": light(
            changed(UNITS, lambda i, r: r.update(clicked=bool(r["clicked"]))), [REVENUE]
        ),
        "float": light(
            changed(UNITS, lambda i, r: r.update(clicked=float(r["clicked"]))), [REVENUE]
        ),
        "uptake_is_also_a_metric": light(
            UNITS, [REVENUE, MetricSpec(name="clicked", type="conversion")]
        ),
        "uptake_without_design": attempt(
            lambda: (
                from_frame(
                    table(UNITS),
                    shape="summary",
                    unit="user_id",
                    group="variant",
                    metrics=[REVENUE],
                    control=C,
                    uptake="clicked",
                )
                and "accepted"
            )
        ),
        "declared_empty_fact": declared(lambda: UptakeSpec(fact="")),
    }


@call(
    "option.exclusion_restriction",
    "ExclusionRestriction: declared, omitted, an empty or blank justification, an unknown field",
)
def option_exclusion_restriction():
    return {
        "declared": light(UNITS, [REVENUE]),
        "omitted": light(UNITS, [REVENUE], design=encouragement(exclusion_restriction=None)),
        "one_character": light(
            UNITS,
            [REVENUE],
            design=encouragement(exclusion_restriction=ExclusionRestriction(justification="x")),
        ),
        "blank": declared(lambda: ExclusionRestriction(justification=" ")),
        "empty": declared(lambda: ExclusionRestriction(justification="")),
        "missing": declared(lambda: ExclusionRestriction()),
        "retired_field": declared(
            lambda: ExclusionRestriction(justification=WHY, monotonicity="assumed")
        ),
        "as_mapping": declared(
            lambda: Encouragement(
                control_group=C,
                uptake={"fact": "clicked", "window_days": 3},
                exclusion_restriction={"justification": WHY},
            )
        ),
        "as_text": declared(
            lambda: Encouragement(
                control_group=C, uptake=UptakeSpec(fact="clicked"), exclusion_restriction=WHY
            )
        ),
    }


@call(
    "option.allocation",
    "Encouragement.allocation and allocation_scheme: the sample-ratio check that rides on the "
    "readout, for a matching and a mismatching split and each scheme",
)
def option_allocation():
    schemes = ("independent", "blocked", "adaptive", "quota", "fixed_counts")
    uneven = [row for index, row in enumerate(UNITS) if row["variant"] == C or index % 4 == 1]

    def integrity(rows: Any, **options: Any) -> Any:
        out = analyze(rows, [REVENUE], design=encouragement(**options))
        frame = out.get("readout", {}).get("frame")
        meta = out.get("metadata")
        return {
            "rows": frame,
            "integrity": meta["scope"]["by_source"] if isinstance(meta, dict) else meta,
            "run": out.get("run"),
            "bind": out.get("bind"),
        }

    return {
        "undeclared": integrity(UNITS),
        "matching": integrity(UNITS, allocation={C: 0.5, E: 0.5}),
        "matching_uneven_data": integrity(uneven, allocation={C: 0.5, E: 0.5}),
        "declared_uneven": integrity(uneven, allocation={C: 2 / 3, E: 1 / 3}),
        "weights_not_normalised": integrity(UNITS, allocation={C: 1, E: 1}),
        "unknown_arm": integrity(UNITS, allocation={C: 0.5, "other": 0.5}),
        "control_absent": declared(lambda: encouragement(allocation={E: 1.0})),
        "negative_weight": declared(lambda: encouragement(allocation={C: 0.5, E: -0.5})),
        "zero_weight": declared(lambda: encouragement(allocation={C: 1.0, E: 0.0})),
        "boolean_keys": declared(
            lambda: Encouragement(
                control_group="False",
                uptake=UptakeSpec(fact="clicked"),
                allocation={False: 0.5, True: 0.5},
            )
        ),
        "schemes": {
            scheme: integrity(UNITS, allocation={C: 0.5, E: 0.5}, allocation_scheme=scheme)
            for scheme in schemes
        },
        "scheme_without_allocation": integrity(UNITS, allocation_scheme="independent"),
        "scheme_unknown": declared(lambda: encouragement(allocation_scheme="coin")),
    }


@call(
    "option.estimands",
    "run(estimands=): every subset of itt, compliance and late, their order, None, the empty "
    "request, a repeated name, an unknown name and a bare string",
)
def option_estimands():
    requests: dict[str, Any] = {
        "none": None,
        "itt": ("itt",),
        "compliance": ("compliance",),
        "late": ("late",),
        "itt_compliance": ("itt", "compliance"),
        "itt_late": ("itt", "late"),
        "compliance_late": ("compliance", "late"),
        "all": ("itt", "compliance", "late"),
        "all_reversed": ("late", "compliance", "itt"),
        "list": ["itt", "late"],
        "empty": (),
        "repeated": ("itt", "itt"),
        "unknown": ("as_treated",),
        "unknown_with_known": ("itt", "per_protocol"),
        "bare_string": "itt",
        "upper_case": ("ITT",),
    }
    return grid(requests, lambda e: light(UNITS, [REVENUE], reading={"estimands": e}))


@call(
    "option.alpha",
    "AnalysisPlan.alpha under an encouragement design: default, 0.1, both ends of (0, 1) and "
    "outside; compliance reads the plan's alpha",
)
def option_alpha():
    values = {
        "default": None,
        "0.1": 0.1,
        "0.01": 0.01,
        "smallest": 5e-324,
        "tiny": 1e-300,
        "almost_one": math.nextafter(1.0, 0.0),
        "zero": 0.0,
        "one": 1.0,
        "negative": -0.05,
        "nan": math.nan,
    }

    def one(alpha: Any) -> Any:
        plan = AnalysisPlan(primary="revenue", **({} if alpha is None else {"alpha": alpha}))
        return light(UNITS, [REVENUE], plan=plan)

    return grid(values, one)


@call(
    "option.alternative",
    "AnalysisPlan.alternative: two-sided, greater and less move ITT and LATE, not compliance; a "
    "one-sided alpha of a half or more doubles past one",
)
def option_alternative():
    def one(options: Mapping[str, Any]) -> Any:
        return light(UNITS, [REVENUE], plan=AnalysisPlan(primary="revenue", **options))

    return grid(
        {
            "two_sided": {"alternative": "two-sided"},
            "greater": {"alternative": "greater"},
            "less": {"alternative": "less"},
            "greater_alpha_0.1": {"alternative": "greater", "alpha": 0.1},
            "greater_alpha_0.49": {"alternative": "greater", "alpha": 0.49},
            "greater_alpha_0.5": {"alternative": "greater", "alpha": 0.5},
            "less_alpha_0.75": {"alternative": "less", "alpha": 0.75},
            "unknown": {"alternative": "both"},
        },
        one,
    )


@call(
    "option.methods",
    "decision and sensitivity methods: unadjusted, CUPED as the decision method, CUPED beside "
    "it, and the run-level overrides",
)
def option_methods():
    naive = Method.unadjusted(name="unadjusted")
    return {
        "cuped_decision": analyze(UNITS, [ADJUSTED]),
        "cuped_sensitivity": light(
            UNITS, [MetricSpec(name="revenue", type="mean", sensitivity_methods=(CUPED,))]
        ),
        "cuped_decision_unadjusted_sensitivity": light(
            UNITS,
            [
                MetricSpec(
                    name="revenue", type="mean", decision_method=CUPED, sensitivity_methods=(naive,)
                )
            ],
        ),
        "run_decision_method": light(UNITS, [REVENUE], reading={"decision_method": CUPED}),
        "run_sensitivity_methods": light(
            UNITS, [REVENUE], reading={"sensitivity_methods": (CUPED,)}
        ),
        "run_decision_back_to_unadjusted": light(
            UNITS, [ADJUSTED], reading={"decision_method": naive}
        ),
        "named_unadjusted": light(
            UNITS,
            [
                MetricSpec(
                    name="revenue", type="mean", decision_method=Method.unadjusted(name="plain")
                )
            ],
        ),
        "two_cuped_methods": light(
            UNITS,
            [
                MetricSpec(
                    name="revenue",
                    type="mean",
                    decision_method=CUPED,
                    sensitivity_methods=(
                        Method.cuped(
                            covariates=CupedCovariate(name="latency", kind="continuous"),
                            name="cuped_latency",
                        ),
                    ),
                )
            ],
        ),
        "cuped_compliance_only": light(UNITS, [ADJUSTED], reading={"estimands": ("compliance",)}),
        "cuped_itt_only": light(UNITS, [ADJUSTED], reading={"estimands": ("itt",)}),
        "cuped_late_only": light(UNITS, [ADJUSTED], reading={"estimands": ("late",)}),
        "cuped_conversion": light(
            UNITS, [MetricSpec(name="converted", type="conversion", decision_method=CUPED)]
        ),
        "cuped_ratio_itt": light(
            UNITS,
            [
                MetricSpec(
                    name="rpo",
                    type="ratio",
                    numerator="revenue",
                    denominator="orders",
                    decision_method=CUPED,
                )
            ],
            reading={"estimands": ("itt", "compliance")},
        ),
        "finite_sample_conversion": light(
            UNITS,
            [
                MetricSpec(
                    name="converted",
                    type="conversion",
                    decision_method=Method.unadjusted(
                        name="exact", conversion_inference="finite_sample"
                    ),
                )
            ],
        ),
    }


@call(
    "option.prior",
    "a Normal prior on the metric and on the run reaches every estimand; relative-lift and "
    "mixture priors refuse",
)
def option_prior():
    normal = Normal(mu=0.0, sigma=0.1)
    return {
        "metric_normal": analyze(UNITS, [MetricSpec(name="revenue", type="mean", prior=normal)]),
        "run_normal": light(UNITS, [REVENUE], reading={"prior": normal}),
        "run_none_clears": light(
            UNITS, [MetricSpec(name="revenue", type="mean", prior=normal)], reading={"prior": None}
        ),
        "wide_normal": light(
            UNITS, [MetricSpec(name="revenue", type="mean", prior=Normal(mu=0.0, sigma=100.0))]
        ),
        "no_control_uptake": light(
            NO_CONTROL_UPTAKE, [MetricSpec(name="revenue", type="mean", prior=normal)]
        ),
        "weak": light(WEAK, [MetricSpec(name="revenue", type="mean", prior=normal)]),
        "compliance_only": light(
            UNITS,
            [MetricSpec(name="revenue", type="mean", prior=normal)],
            reading={"estimands": ("compliance",)},
        ),
        "cuped": light(
            UNITS, [MetricSpec(name="revenue", type="mean", prior=normal, decision_method=CUPED)]
        ),
        "conversion": light(UNITS, [MetricSpec(name="converted", type="conversion", prior=normal)]),
        "relative_lift": light(
            UNITS,
            [MetricSpec(name="revenue", type="mean", prior=RelativeLiftPrior(distribution=normal))],
        ),
        "run_mixture": light(
            UNITS,
            [REVENUE],
            reading={
                "prior": MixturePrior(weights=(0.5, 0.5), means=(0.0, 0.0), sigmas=(0.05, 0.5))
            },
        ),
        "greater": light(
            UNITS,
            [MetricSpec(name="revenue", type="mean", prior=normal)],
            plan=AnalysisPlan(primary="revenue", alternative="greater"),
        ),
    }


@call(
    "option.metric_kinds",
    "each metric kind under the design: mean, conversion, ratio (LATE refuses), a winsorized "
    "mean, and the kinds the design refuses",
)
def option_metric_kinds():
    panel = staggered(UNITS)
    retention = MetricSpec(name="converted", type="retention", threshold_days=1)
    capped = MetricSpec(name="revenue", type="mean", winsorization=Winsorization(upper_value=18.0))
    return {
        "mean": light(UNITS, [REVENUE]),
        "conversion": analyze(UNITS, [CONVERTED]),
        "ratio_default": light(UNITS, [PER_ORDER]),
        "ratio_itt_compliance": analyze(
            UNITS, [PER_ORDER], reading={"estimands": ("itt", "compliance")}
        ),
        "ratio_late": light(UNITS, [PER_ORDER], reading={"estimands": ("late",)}),
        "ratio_weak_first_stage": light(WEAK, [PER_ORDER]),
        "ratio_beside_mean": light(UNITS, [REVENUE, PER_ORDER]),
        "winsorized_value": analyze(UNITS, [capped]),
        "winsorized_percentile": light(
            UNITS,
            [
                MetricSpec(
                    name="revenue", type="mean", winsorization=Winsorization(upper_percentile=0.95)
                )
            ],
        ),
        "quantile": light(UNITS, [MetricSpec(name="revenue", type="quantile", quantile=0.5)]),
        "quantile_compliance_only": light(
            UNITS,
            [MetricSpec(name="revenue", type="quantile", quantile=0.5)],
            reading={"estimands": ("compliance",)},
        ),
        "retention_summary": light(UNITS, [retention]),
        "retention_panel": light(panel, [retention], **FOLLOWED),
        "mean_dict_form": light(UNITS, {"revenue": "mean", "converted": "conversion"}),
        "value_column": light(
            UNITS, [MetricSpec(name="sales", type="mean", value_column="revenue")]
        ),
        "all_three_kinds_itt": light(
            UNITS, [REVENUE, CONVERTED, PER_ORDER], reading={"estimands": ("itt", "compliance")}
        ),
    }


@call(
    "option.missing_policy",
    "MetricSpec.missing under the design: error, zero, skip, impute and drop on one row per "
    "unit; outcomes missing in one arm warn",
)
def option_missing_policy():
    def holes(index: int, row: dict[str, Any]) -> None:
        if index % 7 == 0:
            row["revenue"] = None

    def one_arm(index: int, row: dict[str, Any]) -> None:
        if row["variant"] == C and index % 10 == 0:
            row["revenue"] = None

    policies = ("error", "zero", "skip", "impute", "drop")
    return {
        "both_arms": grid(
            {p: p for p in policies},
            lambda p: light(
                changed(UNITS, holes), [MetricSpec(name="revenue", type="mean", missing=p)]
            ),
        ),
        "one_arm": grid(
            {p: p for p in ("zero", "skip")},
            lambda p: light(
                changed(UNITS, one_arm), [MetricSpec(name="revenue", type="mean", missing=p)]
            ),
        ),
        "nan_is_missing": light(
            changed(UNITS, lambda i, r: r.update(revenue=math.nan) if i % 7 == 0 else None),
            [MetricSpec(name="revenue", type="mean", missing="skip")],
        ),
    }


def clustered(per_arm: int, n: int = 400, **options: Any) -> list[dict[str, Any]]:
    return unit_rows(n=n, clusters=per_arm, **options)


@call(
    "option.cluster",
    "from_frame(cluster=): cluster-robust ITT, absolute compliance and additive LATE; the "
    "relative LATE is withheld; CUPED, ratio and prior refuse",
)
def option_cluster():
    rows = clustered(25)
    normal = Normal(mu=0.0, sigma=0.1)
    spanning = changed(rows, lambda i, r: r.update(store=f"s{i % 20:02d}"))
    return {
        "mean": analyze(rows, [REVENUE], cluster="store"),
        "conversion": light(rows, [CONVERTED], cluster="store"),
        "two_metrics": light(rows, [REVENUE, LATENCY], cluster="store"),
        "weak": light(clustered(25, uptake={C: 0.30, E: 0.33}), [REVENUE], cluster="store"),
        "reversed": light(clustered(25, uptake={C: 0.6, E: 0.1}), [REVENUE], cluster="store"),
        "one_sided": light(
            clustered(25, uptake={C: 0.0, E: 0.5}),
            [REVENUE],
            cluster="store",
            design=encouragement(one_sided=True),
        ),
        "one_sided_violated": light(
            rows, [REVENUE], cluster="store", design=encouragement(one_sided=True)
        ),
        "compliance_only": light(rows, [], cluster="store", reading={"estimands": ("compliance",)}),
        "itt_only": light(rows, [REVENUE], cluster="store", reading={"estimands": ("itt",)}),
        "greater": light(
            rows,
            [REVENUE],
            cluster="store",
            plan=AnalysisPlan(primary="revenue", alternative="greater"),
        ),
        "three_arms": light(
            unit_rows(n=600, arms=(C, E, B), clusters=20), [REVENUE], cluster="store"
        ),
        "intervention_grain_cluster": light(
            rows, [REVENUE], cluster="store", intervention_grain="cluster"
        ),
        "cuped": light(rows, [ADJUSTED], cluster="store"),
        "ratio": light(rows, [PER_ORDER], cluster="store"),
        "ratio_itt_only": light(
            rows, [PER_ORDER], cluster="store", reading={"estimands": ("itt",)}
        ),
        "prior": light(
            rows, [MetricSpec(name="revenue", type="mean", prior=normal)], cluster="store"
        ),
        "run_prior": light(rows, [REVENUE], cluster="store", reading={"prior": normal}),
        "labels_span_arms": light(spanning, [REVENUE], cluster="store"),
        "null_label": light(
            changed(rows, lambda i, r: r.update(store=None) if i == 5 else None),
            [REVENUE],
            cluster="store",
        ),
        "panel": light(one_day(rows), [REVENUE], cluster="store", **PANEL),
        "breakout": light(
            rows, [REVENUE], cluster="store", breakouts=["country"], reading={"view": BY_COUNTRY}
        ),
    }


@call(
    "threshold.cluster_counts",
    "the small-cluster advisory below 40 total clusters, and the two-clusters-per-arm floor",
)
def threshold_cluster_counts():
    def keep(rows: list[dict[str, Any]], control: int, treated: int) -> list[dict[str, Any]]:
        kept = {C: control, E: treated}
        return [row for row in rows if int(row["store"][-2:]) < kept[row["variant"]]]

    wide = clustered(25)
    return {
        "total_40": light(clustered(20), [REVENUE], cluster="store"),
        "total_39": light(keep(clustered(20), 20, 19), [REVENUE], cluster="store"),
        "total_41": light(keep(wide, 21, 20), [REVENUE], cluster="store"),
        "two_per_arm": light(keep(wide, 2, 2), [REVENUE], cluster="store"),
        "one_treated_cluster": light(keep(wide, 3, 1), [REVENUE], cluster="store"),
        "one_control_cluster": light(keep(wide, 1, 3), [REVENUE], cluster="store"),
        "one_treated_cluster_compliance": light(
            keep(wide, 3, 1), [], cluster="store", reading={"estimands": ("compliance",)}
        ),
        "three_total": light(keep(wide, 2, 1), [REVENUE], cluster="store"),
    }


@call(
    "option.arms",
    "more than one encouraged arm: a row per arm and estimand; a primary splits its alpha "
    "across arms while compliance keeps the plan's alpha",
)
def option_arms():
    three = unit_rows(n=600, arms=(C, E, B))
    mixed = unit_rows(n=600, arms=(C, E, B), uptake={C: 0.1, E: 0.6, B: 0.12})
    return {
        "undeclared_plan": analyze(three, [REVENUE]),
        "primary": light(three, [REVENUE], plan=AnalysisPlan(primary="revenue")),
        "secondary": light(three, [REVENUE], plan=AnalysisPlan(secondaries=("revenue",))),
        "one_arm_weak": light(mixed, [REVENUE]),
        "one_sided_violated": light(three, [REVENUE], design=encouragement(one_sided=True)),
        "treatment_named_as_control": light(
            three, [REVENUE], design=encouragement(control_group=E)
        ),
        "four_arms": light(
            unit_rows(n=800, arms=(C, E, B, "encouraged_c"), uptake={C: 0.1, E: 0.6, B: 0.4}),
            [REVENUE],
            plan=AnalysisPlan(primary="revenue"),
        ),
    }


@call(
    "option.plan_roles",
    "metric roles in the plan: undeclared, primary, secondary (BH over ITT), guardrail, and a "
    "metric left out of the plan",
)
def option_plan_roles():
    metrics = [REVENUE, LATENCY, CONVERTED]
    plans = {
        "undeclared": None,
        "primary": AnalysisPlan(primary="revenue"),
        "two_primaries": AnalysisPlan(primary=("revenue", "converted")),
        "secondaries": AnalysisPlan(primary="revenue", secondaries=("latency", "converted")),
        "secondaries_only": AnalysisPlan(secondaries=("revenue", "latency", "converted")),
        "secondaries_q_0.01": AnalysisPlan(secondaries=("revenue", "latency", "converted"), q=0.01),
        "guardrail": AnalysisPlan(
            primary="revenue",
            secondaries=("converted",),
            guardrails=(ExperimentMetric(metric="latency", margin=0.05),),
        ),
        "metric_outside_plan": AnalysisPlan(primary="revenue", secondaries=("converted",)),
    }

    def one(plan: Any) -> Any:
        return light(UNITS, metrics, **({} if plan is None else {"plan": plan}))

    return grid(plans, one)


@call(
    "option.views",
    "each view under the design: whole window, breakout, daily (compliance only), as-of and "
    "completed-window as-of; one row per unit offers only the whole window and breakouts; "
    "panel.asof_ratio reads a mean (directed.asof_ratio reads a ratio)",
)
def option_views():
    panel = staggered(UNITS)
    windowed = encouragement(uptake=UptakeSpec(fact="clicked", window_days=2))
    revenue_2d = MetricSpec(name="revenue", type="mean", window_days=2)
    members: dict[str, Callable[[], Any]] = {
        "panel.whole_window": lambda: light(panel, [REVENUE], **FOLLOWED),
        "panel.overall": lambda: light(
            panel, [REVENUE], reading={"view": View.overall()}, **FOLLOWED
        ),
        "panel.breakout": lambda: light(
            panel, [REVENUE], breakouts=["country"], reading={"view": BY_COUNTRY}, **FOLLOWED
        ),
        "panel.asof": lambda: analyze(panel, [REVENUE], reading={"view": ASOF}, **FOLLOWED),
        "panel.asof_through_day": lambda: light(
            panel,
            [REVENUE],
            reading={"view": View.asof(through_day=DAY0 + timedelta(days=3))},
            **FOLLOWED,
        ),
        "panel.asof_cohort": lambda: light(
            panel, [REVENUE], reading={"view": View.asof(time_basis="cohort")}, **FOLLOWED
        ),
        "panel.asof_values": lambda: light(
            panel, [REVENUE], reading={"view": View.asof(values=True)}, **FOLLOWED
        ),
        "panel.asof_itt_compliance": lambda: light(
            panel, [REVENUE], reading={"view": ASOF, "estimands": ("itt", "compliance")}, **FOLLOWED
        ),
        "panel.asof_late": lambda: light(
            panel, [REVENUE], reading={"view": ASOF, "estimands": ("late",)}, **FOLLOWED
        ),
        "panel.asof_without_exclusion": lambda: light(
            panel,
            [REVENUE],
            design=encouragement(exclusion_restriction=None),
            reading={"view": ASOF},
            **FOLLOWED,
        ),
        "panel.asof_ratio": lambda: light(panel, [REVENUE], reading={"view": ASOF}, **FOLLOWED),
        "panel.completed": lambda: analyze(
            panel, [revenue_2d], design=windowed, reading={"view": COMPLETED}, **FOLLOWED
        ),
        "panel.completed_unbounded": lambda: light(
            panel, [REVENUE], reading={"view": COMPLETED}, **FOLLOWED
        ),
        "panel.daily_compliance": lambda: light(
            panel, [REVENUE], reading={"view": DAILY, "estimands": ("compliance",)}, **FOLLOWED
        ),
        "panel.daily_values": lambda: light(
            panel, [REVENUE], reading={"view": View.daily(values=True)}, **FOLLOWED
        ),
        "panel.triggered": lambda: light(
            panel, [REVENUE], reading={"view": View.overall(population="triggered")}, **FOLLOWED
        ),
        "summary.breakout": lambda: analyze(
            UNITS, [REVENUE], breakouts=["country"], reading={"view": BY_COUNTRY}
        ),
        "summary.breakout_all": lambda: light(
            UNITS, [REVENUE], breakouts=["country"], reading={"view": View.breakout(())}
        ),
        "summary.breakout_undeclared": lambda: light(
            UNITS, [REVENUE], reading={"view": BY_COUNTRY}
        ),
        "summary.asof": lambda: light(UNITS, [REVENUE], reading={"view": ASOF}),
        "summary.daily": lambda: light(
            UNITS, [REVENUE], reading={"view": DAILY, "estimands": ("compliance",)}
        ),
        "summary.triggered": lambda: light(
            UNITS, [REVENUE], reading={"view": View.overall(population="triggered")}
        ),
        "summary.population_argument": lambda: light(
            UNITS, [REVENUE], reading={"population": "triggered"}
        ),
        "summary.segmented_compliance_only": lambda: light(
            UNITS,
            [REVENUE],
            breakouts=["country"],
            reading={"view": View(view="run", segment=SEGMENT), "estimands": ("compliance",)},
        ),
        "summary.segmented_run": lambda: light(
            UNITS,
            [REVENUE],
            breakouts=["country"],
            reading={"view": View(view="run", segment=SEGMENT)},
        ),
    }
    return grid(members, lambda thunk: thunk())


@call(
    "option.run_metrics",
    "run(metrics=) selects among the declared outcomes; compliance does not depend on the "
    "selection or its order",
)
def option_run_metrics():
    metrics = [REVENUE, LATENCY, CONVERTED]
    return grid(
        {
            "all": None,
            "one": ["revenue"],
            "two_reordered": ["converted", "revenue"],
            "empty_compliance": [],
            "unknown": ["nope"],
        },
        lambda chosen: light(
            UNITS,
            metrics,
            reading={
                **({} if chosen is None else {"metrics": chosen}),
                **({"estimands": ("compliance",)} if chosen == [] else {}),
            },
        ),
    )


@call(
    "option.value_scale",
    "run(value_scale=) is an observational selector; an encouragement run refuses it",
)
def option_value_scale():
    return grid(
        {"absolute": {"revenue": "absolute"}, "relative": {"revenue": "relative"}, "empty": {}},
        lambda scale: light(UNITS, [REVENUE], reading={"value_scale": scale}),
    )


# --------------------------------------------------------------------------------------
# missing.*: every way a row comes back without a number, and every advisory
# --------------------------------------------------------------------------------------


def shifted(rows: Sequence[Mapping[str, Any]], taker: float, other: float = 0.0):
    """Revenue moved by ``taker`` for units that took up and by ``other`` for the rest."""
    return changed(
        rows,
        lambda i, r: r.update(revenue=round(r["revenue"] + (taker if r["clicked"] else other), 2)),
    )


@call(
    "missing.relative_late",
    "the complier-relative LATE row is withheld, with its reason, when a complier mean is not "
    "positive, is too imprecise or has no sampling variance",
)
def missing_relative_late():
    def constant(_index: int, row: dict[str, Any]) -> None:
        row["clicked"] = int(row["variant"] == E)
        row["revenue"] = 10.0 if row["variant"] == C else 12.5

    small = unit_rows(n=60, uptake={C: 0.0, E: 0.9})
    return {
        "emitted": light(UNITS, [REVENUE]),
        "control_mean_not_positive": light(shifted(UNITS, 0.0, -30.0), [REVENUE]),
        "control_mean_imprecise": light(shifted(UNITS, 0.0, -12.9), [REVENUE]),
        "treated_mean_not_positive": light(shifted(UNITS, -40.0), [REVENUE]),
        "treated_mean_imprecise": light(shifted(UNITS, -15.9), [REVENUE]),
        "no_sampling_variance": analyze(changed(UNITS, constant), [REVENUE]),
        "conversion": light(UNITS, [CONVERTED]),
        "small_sample": light(small, [REVENUE]),
        "cuped": light(UNITS, [ADJUSTED]),
        "cluster": light(clustered(25), [REVENUE], cluster="store"),
    }


@call(
    "missing.additive_late",
    "the additive LATE has a point without an interval when its standard error is zero, and no "
    "point when the first stage is weak, reversed or absent",
)
def missing_additive_late():
    def exact(_index: int, row: dict[str, Any]) -> None:
        row["clicked"] = int(row["variant"] == E)
        row["revenue"] = 10.0

    def exact_effect(_index: int, row: dict[str, Any]) -> None:
        row["clicked"] = int(row["variant"] == E)
        row["revenue"] = 10.0 if row["variant"] == C else 13.0

    def no_uptake(_index: int, row: dict[str, Any]) -> None:
        row["clicked"] = 0

    return {
        "zero_effect_zero_se": light(changed(UNITS, exact), [REVENUE]),
        "exact_effect_zero_se": light(changed(UNITS, exact_effect), [REVENUE]),
        "weak": light(WEAK, [REVENUE]),
        "reversed": light(REVERSED, [REVENUE]),
        "no_uptake_at_all": light(changed(UNITS, no_uptake), [REVENUE]),
        "weak_two_methods": light(
            WEAK, [MetricSpec(name="revenue", type="mean", sensitivity_methods=(CUPED,))]
        ),
        "weak_two_metrics_one_arm_of_two": light(
            unit_rows(n=600, arms=(C, E, B), uptake={C: 0.1, E: 0.6, B: 0.12}),
            [REVENUE, LATENCY],
        ),
        "weak_late_only": light(WEAK, [REVENUE], reading={"estimands": ("late",)}),
        "weak_asof": light(
            staggered(WEAK), [REVENUE], reading={"view": ASOF, "estimands": ("late",)}, **FOLLOWED
        ),
        "weak_breakout": light(
            WEAK, [REVENUE], breakouts=["country"], reading={"view": BY_COUNTRY}
        ),
    }


@call(
    "missing.compliance",
    "the compliance row: a relative lift, an absolute lift when the relative one is withheld, "
    "the treated rate when control uptake is zero, and a point alone without sampling variance",
)
def missing_compliance():
    def rates(control: float, treated: float, **more: Any) -> Any:
        return light(
            unit_rows(uptake={C: control, E: treated}),
            [],
            reading={"estimands": ("compliance",)},
            **more,
        )

    def fixed(control: int, treated: int) -> Any:
        """Exactly ``control`` and ``treated`` takers among 200 units per arm."""
        seen = {C: 0, E: 0}

        def take(_index: int, row: dict[str, Any]) -> None:
            seen[row["variant"]] += 1
            row["clicked"] = int(seen[row["variant"]] <= {C: control, E: treated}[row["variant"]])

        return light(changed(UNITS, take), [], reading={"estimands": ("compliance",)})

    return {
        "relative": rates(0.1, 0.6),
        "control_zero_two_sided": rates(0.0, 0.5),
        "control_zero_one_sided": rates(0.0, 0.5, design=encouragement(one_sided=True)),
        "reversed": rates(0.6, 0.1),
        "equal_rates": fixed(40, 40),
        "one_control_taker": fixed(1, 100),
        "two_control_takers": fixed(2, 100),
        "few_control_takers": fixed(5, 100),
        "all_control_take": fixed(200, 100),
        "all_treated_take": fixed(50, 200),
        "treated_zero": fixed(50, 0),
        "everyone": fixed(200, 200),
        "no_one": fixed(0, 0),
        "control_zero_all_treated": fixed(0, 200),
        "control_zero_one_treated": fixed(0, 1),
    }


@call(
    "missing.itt",
    "the ITT row under the design keeps the plain comparison's own unavailable forms: no "
    "control observation, a mean that is not positive, a constant outcome",
)
def missing_itt():
    def control_unobserved(_index: int, row: dict[str, Any]) -> None:
        if row["variant"] == C:
            row["revenue"] = None

    skip = MetricSpec(name="revenue", type="mean", missing="skip")
    family = AnalysisPlan(secondaries=("revenue", "latency"))
    return {
        "control_unobserved": light(changed(UNITS, control_unobserved), [skip, LATENCY]),
        "control_unobserved_in_family": light(
            changed(UNITS, control_unobserved), [skip, LATENCY], plan=family
        ),
        "control_unobserved_only_metric_in_family": light(
            changed(UNITS, control_unobserved), [skip], plan=AnalysisPlan(secondaries=("revenue",))
        ),
        "mean_not_positive": light(shifted(UNITS, -30.0, -30.0), [REVENUE]),
        "constant_outcome": light(changed(UNITS, lambda i, r: r.update(revenue=5.0)), [REVENUE]),
        "zero_outcome": light(changed(UNITS, lambda i, r: r.update(revenue=0.0)), [REVENUE]),
        "one_unit_per_arm": light(UNITS[:2], [REVENUE]),
        "two_units_per_arm": light(UNITS[:4], [REVENUE]),
    }


def driven_rows(n: int = 400, seed: int = 11) -> list[dict[str, Any]]:
    """Uptake is decided by the covariate and the outcome by uptake alone, so CUPED on the
    numerator widens the LATE interval."""
    rng = random.Random(seed)
    rows = []
    for index in range(n):
        arm = (C, E)[index % 2]
        pre = round(20.0 + 6.0 * _z(rng), 2)
        clicked = int(pre > (26.0 if arm == C else 18.0))
        rows.append(
            {
                "user_id": f"u{index:05d}",
                "variant": arm,
                "clicked": clicked,
                "revenue": round(10.0 + 12.0 * clicked + 0.5 * _z(rng), 2),
                "pre_revenue": pre,
            }
        )
    return rows


@call(
    "advisory.cuped",
    "advisories of a CUPED-adjusted LATE: the covariate differs between arms; the adjustment "
    "widened the interval",
)
def advisory_cuped():
    unbalanced = changed(
        UNITS,
        lambda i, r: r.update(pre_revenue=r["pre_revenue"] + 3.0) if r["variant"] == E else None,
    )
    slightly = changed(
        UNITS,
        lambda i, r: r.update(pre_revenue=r["pre_revenue"] + 0.8) if r["variant"] == E else None,
    )
    both = MetricSpec(name="revenue", type="mean", decision_method=CUPED)
    beside = MetricSpec(name="revenue", type="mean", sensitivity_methods=(CUPED,))
    return {
        "balanced": light(UNITS, [both]),
        "unbalanced": analyze(unbalanced, [both]),
        "unbalanced_as_sensitivity": light(unbalanced, [beside]),
        "slightly_unbalanced": light(slightly, [both]),
        "unbalanced_itt_only": light(unbalanced, [both], reading={"estimands": ("itt",)}),
        "unbalanced_weak": light(
            changed(
                WEAK,
                lambda i, r: (
                    r.update(pre_revenue=r["pre_revenue"] + 3.0) if r["variant"] == E else None
                ),
            ),
            [both],
        ),
        "inflated": analyze(driven_rows(), [both]),
        "inflated_as_sensitivity": light(driven_rows(), [beside]),
    }


@call(
    "advisory.near_gate",
    "the LATE note carries a caveat when the first-stage z clears the gate by less than one",
)
def advisory_near_gate():
    return {
        f"{control}_{treated}": light(unit_rows(uptake={C: control, E: treated}), [REVENUE])
        for control, treated in ((0.30, 0.50), (0.30, 0.55), (0.30, 0.60), (0.1, 0.6))
    }


@call(
    "advisory.small_clusters",
    "the small-cluster advisory lands on the compliance and LATE cells of a clustered run",
)
def advisory_small_clusters():
    return {
        "ten_per_arm": analyze(clustered(10), [REVENUE, LATENCY], cluster="store"),
        "ten_per_arm_compliance_only": analyze(
            clustered(10), [], cluster="store", reading={"estimands": ("compliance",)}
        ),
        "ten_per_arm_late_only": light(
            clustered(10), [REVENUE], cluster="store", reading={"estimands": ("late",)}
        ),
        "ten_per_arm_itt_only": light(
            clustered(10), [REVENUE], cluster="store", reading={"estimands": ("itt",)}
        ),
    }


@call(
    "advisory.monitoring",
    "the notes of a monitoring read under the design: fixed alpha under repeated looks, an "
    "unwindowed uptake, and a sample-ratio flag beside the rows",
)
def advisory_monitoring():
    uneven = [row for index, row in enumerate(UNITS) if row["variant"] == C or index % 4 == 1]
    windowed = encouragement(uptake=UptakeSpec(fact="clicked", window_days=2))
    return {
        "asof_unwindowed": light(staggered(UNITS), [REVENUE], reading={"view": ASOF}, **FOLLOWED),
        "asof_windowed": light(
            staggered(UNITS), [REVENUE], design=windowed, reading={"view": ASOF}, **FOLLOWED
        ),
        "sample_ratio_mismatch": analyze(
            uneven,
            [REVENUE],
            design=encouragement(allocation={C: 0.5, E: 0.5}, allocation_scheme="independent"),
        ),
    }


# --------------------------------------------------------------------------------------
# refusal.*: grouped by what is wrong
# --------------------------------------------------------------------------------------


@call(
    "refusal.declarations",
    "design declarations that do not validate: missing or unknown fields, a wrong mechanism, a "
    "design the reader does not take",
)
def refusal_declarations():
    uptake = UptakeSpec(fact="clicked")
    return {
        "no_control_group": declared(lambda: Encouragement(uptake=uptake)),
        "no_uptake": declared(lambda: Encouragement(control_group=C)),
        "empty": declared(lambda: Encouragement()),
        "unknown_field": declared(lambda: encouragement(instrument="prompt")),
        "wrong_mechanism": declared(lambda: encouragement(mechanism="randomized")),
        "uptake_unknown_field": declared(lambda: UptakeSpec(fact="clicked", kind="binary")),
        "uptake_no_fact": declared(lambda: UptakeSpec()),
        "frozen": declared(lambda: setattr(encouragement(), "one_sided", True)),
        "design_and_control": light(UNITS, [REVENUE], control=C),
        "design_and_other_control": light(UNITS, [REVENUE], control=E),
        "design_as_mapping": light(
            UNITS,
            [REVENUE],
            design={
                "mechanism": "encouragement",
                "control_group": C,
                "uptake": {"fact": "clicked"},
            },
        ),
        "randomized_with_uptake": light(
            UNITS, [REVENUE], design=Randomized(control_group=C), uptake="clicked"
        ),
        "switchback": switchback_refusal(),
        "hash_and_equality": {
            "equal": encouragement() == encouragement(),
            "same_hash": hash(encouragement()) == hash(encouragement()),
            "differs_by_gate": encouragement() == encouragement(min_first_stage_z=3.0),
            "allocation_hashable": hash(encouragement(allocation={C: 0.5, E: 0.5})) is not None,
            "dump": encouragement(allocation={C: 0.5, E: 0.5}).model_dump(mode="json"),
            "dump_default": encouragement().model_dump(mode="json"),
        },
    }


@call(
    "refusal.columns",
    "columns and domains: the uptake column absent, not binary or null; arms absent; units "
    "repeated; no_rows has no columns either (directed.frame_without_rows has them)",
)
def refusal_columns():
    def with_clicked(value: Any, index: int = 0) -> Any:
        return changed(UNITS, lambda i, r: r.update(clicked=value) if i == index else None)

    return {
        "uptake_null": light(with_clicked(None), [REVENUE]),
        "uptake_two": light(with_clicked(2), [REVENUE]),
        "uptake_negative": light(with_clicked(-1), [REVENUE]),
        "uptake_fraction": light(
            changed(UNITS, lambda i, r: r.update(clicked=0.5 if i == 0 else float(r["clicked"]))),
            [REVENUE],
        ),
        "uptake_nan": light(
            changed(
                UNITS, lambda i, r: r.update(clicked=math.nan if i == 0 else float(r["clicked"]))
            ),
            [REVENUE],
        ),
        "uptake_text": light(
            changed(UNITS, lambda i, r: r.update(clicked="yes" if r["clicked"] else "no")),
            [REVENUE],
        ),
        "uptake_text_digits": light(
            changed(UNITS, lambda i, r: r.update(clicked=str(r["clicked"]))), [REVENUE]
        ),
        "uptake_compliance_only_null": light(
            with_clicked(None), [], reading={"estimands": ("compliance",)}
        ),
        "uptake_panel_two_days": light(
            changed(staggered(UNITS), lambda i, r: r.update(clicked=1)), [REVENUE], **FOLLOWED
        ),
        "uptake_panel_not_binary": light(
            changed(staggered(UNITS), lambda i, r: r.update(clicked=3) if i == 0 else None),
            [REVENUE],
            **FOLLOWED,
        ),
        "control_absent": light(UNITS, [REVENUE], design=encouragement(control_group="holdout")),
        "only_control": light([r for r in UNITS if r["variant"] == C], [REVENUE]),
        "only_encouraged": light([r for r in UNITS if r["variant"] == E], [REVENUE]),
        "group_column_absent": light(UNITS, [REVENUE], group="arm"),
        "unit_repeated": light([*UNITS, UNITS[0]], [REVENUE]),
        "group_null": light(
            changed(UNITS, lambda i, r: r.update(variant=None) if i == 0 else None), [REVENUE]
        ),
        "group_null_excluded": light(
            changed(UNITS, lambda i, r: r.update(variant=None) if i == 0 else None),
            [REVENUE],
            on_unassigned="exclude",
        ),
        "no_rows": light(UNITS[:0] or [dict.fromkeys(UNITS[0])][:0], [REVENUE]),
    }


@call(
    "refusal.values",
    "outcome values the design cannot use: infinities, text, and a ratio denominator of zero",
)
def refusal_values():
    return {
        "revenue_inf": light(
            changed(UNITS, lambda i, r: r.update(revenue=math.inf) if i == 0 else None), [REVENUE]
        ),
        "revenue_text": light(
            changed(UNITS, lambda i, r: r.update(revenue=str(r["revenue"]))), [REVENUE]
        ),
        "conversion_not_binary": light(
            changed(UNITS, lambda i, r: r.update(converted=2) if i == 0 else None), [CONVERTED]
        ),
        "ratio_denominator_zero": light(
            changed(UNITS, lambda i, r: r.update(orders=0.0)),
            [PER_ORDER],
            reading={"estimands": ("itt", "compliance")},
        ),
        "covariate_null": light(
            changed(UNITS, lambda i, r: r.update(pre_revenue=None) if i % 9 == 0 else None),
            [ADJUSTED],
        ),
        "covariate_null_beside_unadjusted": light(
            changed(UNITS, lambda i, r: r.update(pre_revenue=None) if i % 9 == 0 else None),
            [MetricSpec(name="revenue", type="mean", sensitivity_methods=(CUPED,))],
        ),
        "covariate_constant": light(
            changed(UNITS, lambda i, r: r.update(pre_revenue=1.0)), [ADJUSTED]
        ),
    }


@call(
    "refusal.unsupported",
    "requests the design does not support, each with its code: sequential LATE, sequential "
    "inference without registration, a sequential plan on a breakout, and the rest by reference",
)
def refusal_unsupported():
    allocated = encouragement(
        allocation={C: 0.5, E: 0.5}, uptake=UptakeSpec(fact="clicked", window_days=1)
    )
    inference = {"kind": "asymptotic_mean", "expected_decision_sample_size": 400}
    sequential = AnalysisPlan(primary="revenue", inference=inference)

    def with_policy() -> AnalysisPlan:
        return AnalysisPlan(
            primary="revenue",
            inference=inference,
            compliance=SequentialCompliancePolicy(alpha=0.05),
        )

    def seq(metrics: Any, rows: Any = DATED, **binding: Any) -> Any:
        binding.setdefault("design", allocated)
        return light(rows, metrics, exposure_date="exposed_on", **binding)

    both = {"estimands": ("itt", "compliance")}
    members: dict[str, Callable[[], Any]] = {
        "sequential_default_request": lambda: seq([REVENUE], plan=sequential),
        "sequential_late": lambda: seq(
            [REVENUE], plan=sequential, reading={"estimands": ("late",)}
        ),
        "sequential_itt_uncaptured": lambda: seq(
            [REVENUE], plan=sequential, reading={"estimands": ("itt",)}
        ),
        "sequential_compliance_without_policy": lambda: seq(
            [REVENUE], plan=sequential, reading={"estimands": ("compliance",)}
        ),
        "sequential_uncaptured_with_policy": lambda: seq(
            [REVENUE], plan=with_policy(), reading=both
        ),
        "sequential_without_allocation": lambda: seq(
            [REVENUE], plan=sequential, design=encouragement()
        ),
        "sequential_without_exposure_date": lambda: light(
            UNITS, [REVENUE], plan=sequential, design=allocated
        ),
        "sequential_breakout": lambda: seq(
            [REVENUE], plan=with_policy(), breakouts=["country"], reading={"view": BY_COUNTRY}
        ),
        "sequential_prior": lambda: seq(
            [MetricSpec(name="revenue", type="mean", prior=Normal(mu=0.0, sigma=0.1))],
            plan=with_policy(),
            reading=both,
        ),
        "sequential_cuped": lambda: seq([ADJUSTED], plan=with_policy(), reading=both),
        "sequential_cluster": lambda: seq(
            [REVENUE], dated(clustered(25)), plan=with_policy(), cluster="store", reading=both
        ),
        "sequential_one_sided": lambda: seq(
            [REVENUE],
            dated(NO_CONTROL_UPTAKE),
            plan=with_policy(),
            design=encouragement(
                allocation={C: 0.5, E: 0.5},
                uptake=UptakeSpec(fact="clicked", window_days=1),
                one_sided=True,
            ),
            reading=both,
        ),
        "sequential_unbounded_uptake": lambda: seq(
            [REVENUE],
            plan=with_policy(),
            design=encouragement(allocation={C: 0.5, E: 0.5}),
            reading=both,
        ),
        "policy_without_sequential_inference": lambda: AnalysisPlan(
            primary="revenue", compliance=SequentialCompliancePolicy(alpha=0.05)
        ),
        "policy_alpha_out_of_range": lambda: SequentialCompliancePolicy(alpha=1.5),
    }
    return grid(members, lambda thunk: thunk())


@call(
    "refusal.types",
    "arguments of the wrong type: estimands, the design, the uptake column, flags given as text",
)
def refusal_types():
    return {
        "estimands_number": light(UNITS, [REVENUE], reading={"estimands": 5}),
        "estimands_mapping": light(UNITS, [REVENUE], reading={"estimands": {"itt": True}}),
        "estimands_none_member": light(UNITS, [REVENUE], reading={"estimands": (None,)}),
        "design_text": light(UNITS, [REVENUE], design="encouragement"),
        "design_class": light(UNITS, [REVENUE], design=Encouragement),
        "uptake_object": light(UNITS, [REVENUE], uptake=UptakeSpec(fact="clicked")),
        "uptake_number": light(UNITS, [REVENUE], uptake=3),
        "one_sided_text": declared(lambda: encouragement(one_sided="yes")),
        "one_sided_number": declared(lambda: encouragement(one_sided=1)),
        "one_sided_none": declared(lambda: encouragement(one_sided=None)),
        "control_group_number": declared(lambda: encouragement(control_group=0)),
        "uptake_text": declared(lambda: encouragement(uptake="clicked")),
        "fact_number": declared(lambda: UptakeSpec(fact=1)),
        "gate_text": declared(lambda: encouragement(min_first_stage_z="strong")),
        "allocation_list": declared(lambda: encouragement(allocation=[0.5, 0.5])),
        "metrics_none": light(UNITS, None),
    }


@call(
    "refusal.round_trips",
    "a refusal of the design survives pickle and deepcopy with its class, code and context",
)
def refusal_round_trips():
    def caught(thunk: Callable[[], Any]) -> Any:
        try:
            thunk()
        except Exception as error:
            return {
                "raised": {"$raised": raised(error)},
                "pickled": attempt(
                    lambda e=error: {"$raised": raised(pickle.loads(pickle.dumps(e)))}
                ),
                "copied": attempt(lambda e=error: {"$raised": raised(copy.deepcopy(e))}),
            }
        return "accepted"

    def run_units(rows: Any = UNITS, **options: Any) -> Any:
        design = options.pop("design", encouragement())
        experiment, reader = bind(rows, [REVENUE], design=design)
        return run(experiment, reader, **options)

    return {
        "exclusion_required": caught(
            lambda: run_units(design=encouragement(exclusion_restriction=None))
        ),
        "one_sided": caught(lambda: run_units(design=encouragement(one_sided=True))),
        "value_scale": caught(lambda: run_units(value_scale={"revenue": "absolute"})),
        "unknown_estimand": caught(lambda: run_units(estimands=("as_treated",))),
        "outcome_required": caught(lambda: run(*bind(UNITS, []), estimands=("itt", "compliance"))),
        "late_ratio": caught(lambda: run(*bind(UNITS, [PER_ORDER]))),
        "design_object": {
            "pickled_equal": attempt(
                lambda: pickle.loads(pickle.dumps(encouragement())) == encouragement()
            ),
            "copied_equal": attempt(lambda: copy.deepcopy(encouragement()) == encouragement()),
            "pickled_with_allocation": attempt(
                lambda: (
                    pickle.loads(pickle.dumps(encouragement(allocation={C: 0.5, E: 0.5})))
                    == encouragement(allocation={C: 0.5, E: 0.5})
                )
            ),
            "copied_with_allocation": attempt(
                lambda: (
                    copy.deepcopy(encouragement(allocation={C: 0.5, E: 0.5}))
                    == encouragement(allocation={C: 0.5, E: 0.5})
                )
            ),
            "json_round_trip": attempt(
                lambda: (
                    Encouragement.model_validate_json(
                        encouragement(allocation={C: 0.5, E: 0.5}).model_dump_json()
                    )
                    == encouragement(allocation={C: 0.5, E: 0.5})
                )
            ),
        },
    }


# --------------------------------------------------------------------------------------
# library.*: each dataframe library, in and out
# --------------------------------------------------------------------------------------


@call(
    "library.in_and_out",
    "polars, pandas and pyarrow frames in, and each backend out, for one row per unit and for "
    "a panel",
)
def library_in_and_out():
    out: dict[str, Any] = {}
    for library in ("polars", "pandas", "pyarrow"):
        for backend in ("polars", "pandas", "pyarrow"):
            out[f"summary.{library}_in.{backend}_out"] = light(
                UNITS, [REVENUE, CONVERTED], library=library, reading={"backend": backend}
            )
        out[f"panel.{library}_in"] = light(
            staggered(UNITS),
            [REVENUE],
            library=library,
            reading={"view": ASOF, "backend": library, "estimands": ("itt", "compliance")},
            **FOLLOWED,
        )
    out["summary.polars_lazy_in"] = light(pl.DataFrame(UNITS).lazy(), [REVENUE])
    out["summary.pandas_nullable_in"] = light(
        pd.DataFrame(UNITS).convert_dtypes(), [REVENUE, CONVERTED]
    )
    out["summary.pandas_categorical_arms"] = light(
        pd.DataFrame(UNITS).astype({"variant": "category"}), [REVENUE]
    )
    out["result_frame.pandas"] = attempt(
        lambda: run(*bind(UNITS, [REVENUE])).to_frame(backend="pandas")
    )
    out["unknown_backend"] = light(UNITS, [REVENUE], reading={"backend": "spark"})
    return out


# --------------------------------------------------------------------------------------
# edge.*: missing data and numeric edges
# --------------------------------------------------------------------------------------


@call(
    "edge.row_order",
    "the same units in another order, and with the columns in another order, give the same rows",
)
def edge_row_order():
    shuffled = list(UNITS)
    random.Random(17).shuffle(shuffled)
    by_arm = sorted(UNITS, key=lambda row: (row["variant"], row["user_id"]))
    columns = [dict(reversed(list(row.items()))) for row in UNITS]
    metrics = [
        REVENUE,
        CONVERTED,
        ADJUSTED.model_copy(update={"name": "adjusted", "value_column": "revenue"}),
    ]
    return {
        "as_generated": light(UNITS, metrics),
        "shuffled": light(shuffled, metrics),
        "sorted_by_arm": light(by_arm, metrics),
        "columns_reversed": light(columns, metrics),
        "panel_shuffled": light(
            random.Random(5).sample(staggered(UNITS), 1200), [REVENUE], **FOLLOWED
        ),
        "cluster_shuffled": light(
            random.Random(7).sample(clustered(25), 400), [REVENUE], cluster="store"
        ),
    }


@call(
    "edge.magnitudes",
    "outcomes at a large offset, neighbouring integers above 2**53, values near overflow and "
    "very small values",
)
def edge_magnitudes():
    def scaled(factor: float, offset: float = 0.0) -> Any:
        return changed(UNITS, lambda i, r: r.update(revenue=r["revenue"] * factor + offset))

    big = 2**53

    def neighbours(index: int, row: dict[str, Any]) -> None:
        row["revenue"] = big + (index % 4) + 2 * row["clicked"]

    return {
        "offset_1e9": light(scaled(1.0, 1e9), [REVENUE]),
        "offset_1e15": light(scaled(1.0, 1e15), [REVENUE]),
        "integers_above_2_53": light(changed(UNITS, neighbours), [REVENUE]),
        "integers_above_2_53_pyarrow": light(
            changed(UNITS, neighbours), [REVENUE], library="pyarrow"
        ),
        "scale_1e150": light(scaled(1e150), [REVENUE]),
        "scale_1e300": light(scaled(1e300), [REVENUE]),
        "scale_1e-150": light(scaled(1e-150), [REVENUE]),
        "scale_1e-300": light(scaled(1e-300), [REVENUE]),
        "negative_outcomes": light(scaled(-1.0), [REVENUE]),
        "offset_1e9_cuped": light(
            changed(
                UNITS,
                lambda i, r: r.update(
                    revenue=r["revenue"] + 1e9, pre_revenue=r["pre_revenue"] + 1e9
                ),
            ),
            [ADJUSTED],
        ),
        "offset_1e9_cluster": light(
            changed(clustered(25), lambda i, r: r.update(revenue=r["revenue"] + 1e9)),
            [REVENUE],
            cluster="store",
        ),
    }


@call(
    "edge.types",
    "decimal, integer and boolean outcome columns, and integer and date unit identifiers",
)
def edge_types():
    decimals = changed(UNITS, lambda i, r: r.update(revenue=Decimal(str(r["revenue"]))))
    return {
        "decimal_polars": light(decimals, [REVENUE]),
        "decimal_pyarrow": light(decimals, [REVENUE], library="pyarrow"),
        "decimal_pandas_objects": light(decimals, [REVENUE], library="pandas"),
        "integer_outcome": light(
            changed(UNITS, lambda i, r: r.update(revenue=int(r["revenue"]))), [REVENUE]
        ),
        "boolean_conversion": light(
            changed(UNITS, lambda i, r: r.update(converted=bool(r["converted"]))), [CONVERTED]
        ),
        "integer_units": light(changed(UNITS, lambda i, r: r.update(user_id=i)), [REVENUE]),
        "integer_arms": light(
            changed(UNITS, lambda i, r: r.update(variant=int(r["variant"] == E))),
            [REVENUE],
            design=encouragement(control_group="0"),
        ),
        "boolean_arms": light(
            changed(UNITS, lambda i, r: r.update(variant=r["variant"] == E)),
            [REVENUE],
            design=encouragement(control_group="False"),
        ),
        "decimal_uptake": light(
            changed(UNITS, lambda i, r: r.update(clicked=Decimal(r["clicked"]))), [REVENUE]
        ),
    }


@call(
    "edge.missing_data",
    "missing outcomes, uptake and covariates on a panel and on one row per unit; units with no "
    "panel rows after exposure",
)
def edge_missing_data():
    panel = staggered(UNITS)

    def holes(index: int, row: dict[str, Any]) -> None:
        if index % 11 == 0:
            row["revenue"] = None

    impute = CupedCovariate(name="pre_revenue", kind="continuous", missing="impute")
    gaps = changed(UNITS, lambda i, r: r.update(pre_revenue=None) if i % 9 == 0 else None)
    return {
        "panel_error": light(changed(panel, holes), [REVENUE], **FOLLOWED),
        "panel_zero": light(
            changed(panel, holes),
            [MetricSpec(name="revenue", type="mean", missing="zero")],
            **FOLLOWED,
        ),
        "panel_uptake_null": light(
            changed(panel, lambda i, r: r.update(clicked=None) if i == 4 else None),
            [REVENUE],
            **FOLLOWED,
        ),
        "panel_sparse_rows": light(
            [row for index, row in enumerate(panel) if index % 3 != 2], [REVENUE], **FOLLOWED
        ),
        "covariate_imputed": light(
            gaps,
            [
                MetricSpec(
                    name="revenue", type="mean", decision_method=Method.cuped(covariates=impute)
                )
            ],
        ),
        "summary_skip_all_takers_missing": light(
            changed(UNITS, lambda i, r: r.update(revenue=None) if r["clicked"] else None),
            [MetricSpec(name="revenue", type="mean", missing="skip")],
        ),
        "summary_zero_all_takers_missing": light(
            changed(UNITS, lambda i, r: r.update(revenue=None) if r["clicked"] else None),
            [MetricSpec(name="revenue", type="mean", missing="zero")],
        ),
    }


# --------------------------------------------------------------------------------------
# path.*: docs/reference/capabilities-by-entry-point.md, one call per capability; the same
# per-unit rows through each way data comes in. A switchback panel takes no encouragement.
# --------------------------------------------------------------------------------------


@call(
    "path.design_readouts",
    "ITT, compliance and LATE at a fixed horizon from one row per unit, a panel, definitions, "
    "a unit-day artifact and saved moments; a switchback panel refuses the design",
)
def path_design_readouts():
    return {
        **every_source(UNITS, [REVENUE], plan=AnalysisPlan(secondaries=("revenue",))),
        "switchback": switchback_refusal(),
    }


@call(
    "path.one_sided",
    "a one-sided design with no control uptake through every source, and its refusal when "
    "control has uptake",
)
def path_one_sided():
    return {
        "structural_zero": every_source(
            NO_CONTROL_UPTAKE, [REVENUE], design={"one_sided": True}, detail="rows"
        ),
        "control_uptake": every_source(UNITS, [REVENUE], design={"one_sided": True}, detail="rows"),
    }


@call(
    "path.no_exclusion",
    "no exclusion declared: ITT and compliance from every source; the default request refuses "
    "before reading data",
)
def path_no_exclusion():
    design = {"exclusion_restriction": None}
    return {
        "itt_compliance": every_source(
            UNITS, [REVENUE], design=design, detail="rows", estimands=("itt", "compliance")
        ),
        "default": every_source(UNITS, [REVENUE], design=design, detail="rows"),
    }


@call(
    "path.empty_outcome_catalog",
    "design-level compliance with no outcome metric declared, from every source",
)
def path_empty_outcome_catalog():
    return {
        "compliance": every_source(UNITS, [], estimands=("compliance",)),
        "default_request": every_source(UNITS, [], detail="rows"),
        "itt_compliance": every_source(UNITS, [], detail="rows", estimands=("itt", "compliance")),
    }


@call(
    "path.margin_guardrail",
    "a guardrail with a non-inferiority margin: the ITT row carries the margin from every "
    "source; a request without ITT refuses",
)
def path_margin_guardrail():
    metrics = [REVENUE, LATENCY]
    return {
        "with_itt": every_source(UNITS, metrics, plan=GUARDED, detail="rows"),
        "without_itt": every_source(
            UNITS, metrics, plan=GUARDED, detail="rows", estimands=("compliance", "late")
        ),
    }


@call(
    "path.late_fcr_reestimated",
    "a BH-selected secondary's LATE row is re-estimated at the corrected level, from every source",
)
def path_late_fcr_reestimated():
    metrics = [REVENUE, LATENCY, CONVERTED]
    names = ("revenue", "latency", "converted")
    return {
        "q_0.02": every_source(
            UNITS, metrics, plan=AnalysisPlan(secondaries=names, q=0.02), detail="rows"
        ),
        "q_default": every_source(
            UNITS,
            metrics,
            plan=AnalysisPlan(secondaries=names),
            sources=("summary", "definitions"),
            detail="rows",
        ),
    }


@call(
    "path.itt_conversion_route",
    "ITT on a conversion metric takes the conversion route by its counts: sparse counts the "
    "finite-sample route, dense counts the delta-method route, from every source",
)
def path_itt_conversion_route():
    plan = AnalysisPlan(primary="converted", alpha=0.2)
    return {
        "sparse": every_source(UNITS, [CONVERTED], plan=plan, detail="rows", estimands=("itt",)),
        "dense": every_source(
            unit_rows(n=6000), [CONVERTED], plan=plan, detail="rows", estimands=("itt",)
        ),
        "sparse_all_estimands": every_source(
            UNITS, [CONVERTED], plan=AnalysisPlan(primary="converted"), detail="rows"
        ),
    }


@call(
    "path.conversion_family",
    "conversion ITT rows of a BH secondary family are routed at their own level and carry the "
    "family's p-value evidence, from every source",
)
def path_conversion_family():
    converted_b = MetricSpec(name="converted_b", type="conversion", value_column="converted")
    rows = changed(UNITS, lambda i, r: r.update(clicked_twice=int(r["clicked"] and i % 3 == 0)))
    plan = AnalysisPlan(secondaries=("converted", "revenue", "latency"))
    return {
        "family": every_source(rows, [CONVERTED, REVENUE, LATENCY], plan=plan),
        "family_itt_only": every_source(
            rows, [CONVERTED, REVENUE, LATENCY], plan=plan, detail="rows", estimands=("itt",)
        ),
        "two_conversions": light(
            UNITS,
            [CONVERTED, converted_b],
            plan=AnalysisPlan(secondaries=("converted", "converted_b")),
        ),
    }


def retention_catalog() -> dict[str, Any]:
    return definitions(
        AnalysisPlan(secondaries=("retained",)),
        metrics=("retained",),
        experiment={"end": "2026-01-03", "observation_end": "2026-01-04"},
    )


@call(
    "path.retention",
    "a retention metric under the design: one row per unit and a panel refuse at binding; "
    "definitions, an artifact and moments refuse ITT and LATE at the read and serve compliance",
)
def path_retention():
    retained = MetricSpec(name="retained", type="retention", threshold_days=1)
    panel = changed(staggered(UNITS), lambda i, r: r.update(retained=r["converted"]))
    out: dict[str, Any] = {
        "summary": light(
            changed(UNITS, lambda i, r: r.update(retained=r["converted"])), [retained]
        ),
        "panel": light(panel, [retained], **FOLLOWED),
        "panel_compliance_only": light(
            panel, [retained], reading={"estimands": ("compliance",)}, **FOLLOWED
        ),
    }
    requests = {
        "default": {},
        "itt": {"estimands": ("itt",)},
        "compliance": {"estimands": ("compliance",)},
    }
    with warehouse(event_rows(UNITS)) as house:
        readings = {name: {"detail": "rows", **options} for name, options in requests.items()}
        out["definitions"] = house.many(retention_catalog(), readings)
        out["artifact"] = house.many(retention_catalog(), readings, artifact=True)
        try:
            experiment, reader = house.bind(retention_catalog())
        except Exception as error:
            out["moments"] = {"bind": {"$raised": raised(error)}}
        else:
            with reader:
                for name, options in requests.items():
                    out[f"moments.{name}"] = scrub(
                        read_moments(
                            experiment,
                            reader,
                            [retained],
                            binding={
                                "design": encouragement(),
                                "plan": AnalysisPlan(secondaries=("retained",)),
                            },
                            detail="rows",
                            **options,
                        ),
                        house.directory,
                    )
    return out


def zero_control_rows() -> list[dict[str, Any]]:
    """No control unit of country CA converts."""
    return changed(
        UNITS,
        lambda i, r: r.update(converted=0) if r["variant"] == C and r["country"] == "CA" else None,
    )


@call(
    "path.conversion_breakout_zero_control",
    "conversion ITT by segment keeps an exact confidence set where a segment's control has no "
    "conversions; saved moments carry no segment",
)
def path_conversion_breakout_zero_control():
    rows = zero_control_rows()
    plan = AnalysisPlan(secondaries=("converted",))
    out = every_source(
        rows,
        [CONVERTED],
        plan=plan,
        declared=definitions(
            plan, metrics=("converted",), experiment={"breakouts": [{"property": "country"}]}
        ),
        binding={"breakouts": ["country"]},
        view=BY_COUNTRY,
        detail="rows",
    )
    out["summary_full"] = analyze(
        rows, [CONVERTED], plan=plan, breakouts=["country"], reading={"view": BY_COUNTRY}
    )
    return out


def triggered_events(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The event log with a trigger: three units in four see the surface, a day after enrolment
    for every fifth of them."""
    events = event_rows(rows)
    for index, row in enumerate(rows):
        if index % 4 == 3:
            continue
        events.append(
            {
                "experiment_id": None,
                "user_id": row["user_id"],
                "group_id": None,
                "ts": ENROLLED_AT + timedelta(hours=1 if index % 5 else 25),
                "event": "saw_surface",
                "value": None,
                "country": row["country"],
                "store_id": row["store"],
            }
        )
    return events


def triggered_definitions(plan: AnalysisPlan, **more: Any) -> dict[str, Any]:
    declared_ = definitions(
        plan,
        experiment={"trigger": "saw_surface", "end": "2026-01-03", "observation_end": "2026-01-04"},
        **more,
    )
    declared_["fact_sources"][0]["facts"].append({"name": "saw_surface", "column": None})
    declared_["exposures"].append({"name": "saw_surface", "fact": "saw_surface"})
    return declared_


@call(
    "path.triggered_compliance",
    "triggered compliance by day and as of each day from definitions and an artifact; "
    "dataframes and saved moments carry no trigger",
)
def path_triggered_compliance():
    plan = AnalysisPlan(secondaries=("revenue",))
    daily = View.daily(population="triggered")
    asof = View.asof(population="triggered")
    whole = View.overall(population="triggered")
    compliance = {"estimands": ("compliance",)}
    out: dict[str, Any] = {}
    with warehouse(triggered_events(UNITS)) as house:
        declared_ = triggered_definitions(plan)
        readings = {
            "daily": {"view": daily, "detail": "rows", **compliance},
            "asof": {"view": asof, "detail": "rows", **compliance},
            "asof_assigned": {"view": ASOF, "detail": "rows", **compliance},
            "whole_window": {"view": whole, "detail": "rows"},
            "whole_window_compliance": {"view": whole, "detail": "rows", **compliance},
            "asof_all_estimands": {"view": asof, "detail": "rows"},
        }
        out["definitions"] = house.many(declared_, readings)
        out["artifact"] = house.many(declared_, readings, artifact=True)
        try:
            experiment, reader = house.bind(declared_)
        except Exception as error:
            out["moments"] = {"bind": {"$raised": raised(error)}}
        else:
            with reader:
                out["moments.whole_window"] = read_moments(
                    experiment,
                    reader,
                    [REVENUE],
                    binding={"design": encouragement(), "plan": plan},
                    view=whole,
                    detail="rows",
                    **compliance,
                )
    out["summary.daily"] = light(UNITS, [REVENUE], reading={"view": daily, **compliance})
    out["summary.whole_window"] = light(UNITS, [REVENUE], reading={"view": whole, **compliance})
    out["panel.daily"] = light(
        staggered(UNITS), [REVENUE], reading={"view": daily, **compliance}, **FOLLOWED
    )
    out["panel.asof"] = light(
        staggered(UNITS), [REVENUE], reading={"view": asof, **compliance}, **FOLLOWED
    )
    return out


MARCH_SNAPSHOT = SourceSnapshotEvidence(
    datetime(2026, 3, 9, tzinfo=UTC), {"events": datetime(2026, 3, 9, tzinfo=UTC)}
)
EARLY_SNAPSHOT = SourceSnapshotEvidence(
    datetime(2026, 3, 4, tzinfo=UTC), {"events": datetime(2026, 3, 4, tzinfo=UTC)}
)


def staggered_events(
    rows: Sequence[Mapping[str, Any]], *, days: int = 3, cohorts: int = 5
) -> list[dict[str, Any]]:
    """The event log of ``staggered``: the same units, enrolment days and lags, as timestamps.

    Enrolment is at 09:00; uptake follows three hours after it on the exposure day or the day
    after, the purchase thirty hours after it, the conversion on the last followed day.
    """
    events: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        enrolled = datetime.combine(
            DAY0 + timedelta(days=index % cohorts), datetime.min.time()
        ) + timedelta(hours=9)

        def event(name: str, after: timedelta, value: Any = None, **more: Any) -> None:
            events.append(
                {
                    "experiment_id": None,
                    "user_id": row["user_id"],  # noqa: B023
                    "group_id": None,
                    "ts": enrolled + after,  # noqa: B023
                    "event": name,
                    "value": None if value is None else float(value),
                    "country": row["country"],  # noqa: B023
                    "store_id": row["store"],  # noqa: B023
                    **more,
                }
            )

        event("enrolled", timedelta(0), experiment_id="exp", group_id=row["variant"])
        if row["clicked"]:
            event("clicked", timedelta(days=min(index // 2 % 2, days - 1), hours=3))
        event("purchase", timedelta(days=min(1, days - 1), hours=6), row["revenue"])
        if row["converted"]:
            event("converted", timedelta(days=days - 1, hours=7))
    return events


@call(
    "path.day_axis",
    "units enrolling over five days, read by day from a panel, definitions and an artifact: "
    "the whole window, as of each day, completed windows only, daily uptake; an early "
    "snapshot cutoff; an unbounded uptake window",
)
def path_day_axis():
    plan = AnalysisPlan(secondaries=("revenue",))
    two_days = {"uptake": {"fact": "clicked", "window_days": 2}}
    catalog = {"revenue": {**METRIC_CATALOG["revenue"], "window_days": 2}}
    march = {"start": "2026-03-01T00:00:00", "end": "2026-03-06", "observation_end": "2026-03-08"}
    declared_ = definitions(plan, design=two_days, catalog=catalog, experiment=march)
    unbounded = definitions(plan, catalog=catalog, experiment=march)
    open_ended = definitions(
        plan,
        design=two_days,
        catalog=catalog,
        experiment={"start": "2026-03-01T00:00:00", "end": "2026-03-06", "observation_end": None},
    )
    compliance = {"estimands": ("compliance",)}
    readings: dict[str, dict[str, Any]] = {
        "whole_window": {"detail": "rows"},
        "asof": {"detail": "rows", "view": ASOF},
        "completed": {"detail": "rows", "view": COMPLETED},
        "completed_itt": {"detail": "rows", "view": COMPLETED, "estimands": ("itt",)},
        "asof_compliance": {"detail": "rows", "view": ASOF, **compliance},
        "completed_compliance": {"detail": "rows", "view": COMPLETED, **compliance},
        "daily_compliance": {"detail": "rows", "view": DAILY, **compliance},
    }
    few = {name: readings[name] for name in ("whole_window", "asof_compliance", "completed")}
    out: dict[str, Any] = {}
    try:
        experiment, reader = bind(
            staggered(UNITS),
            [MetricSpec(name="revenue", type="mean", window_days=2)],
            design=encouragement(uptake=UptakeSpec(fact="clicked", window_days=2)),
            plan=plan,
            **FOLLOWED,
        )
    except Exception as error:
        out["panel"] = {"bind": {"$raised": raised(error)}}
    else:
        out["panel"] = {
            name: read(experiment, reader, **reading) for name, reading in readings.items()
        }
    with warehouse(staggered_events(UNITS)) as house:
        late = {"source_snapshot_evidence": MARCH_SNAPSHOT}
        early = {"source_snapshot_evidence": EARLY_SNAPSHOT}
        out["definitions"] = house.many(declared_, readings, binding=late)
        out["artifact"] = house.many(declared_, readings, artifact=True, binding=late)
        out["definitions_early_cutoff"] = house.many(declared_, few, binding=early)
        out["artifact_early_cutoff"] = house.many(declared_, few, artifact=True, binding=early)
        out["definitions_unbounded_uptake"] = house.many(unbounded, few, binding=late)
        out["definitions_open_ended"] = house.many(open_ended, few, binding=late)
        out["definitions_open_ended_early_cutoff"] = house.many(open_ended, few, binding=early)
    return out


# Sequential monitoring of an encouragement design (with the sequential unit): the plan
# declares the inference and a compliance policy, a finalized capture fixes what a look may
# read, and ``run`` reads the retained state.

ALLOCATION = {C: 0.5, E: 0.5}
ENROLMENT_DAY = ENROLLED_AT.date()
LOOK = ENROLMENT_DAY + timedelta(days=1)
ASYMPTOTIC = {"kind": "asymptotic_mean", "expected_decision_sample_size": 400}
UPTAKE_ONLY = {"kind": "always_valid", "baseline_rate": 0.25}


def monitored_design(*, exclusion: bool = True, **more: Any) -> Encouragement:
    options: dict[str, Any] = {
        "uptake": UptakeSpec(fact="clicked", window_days=1),
        "allocation": ALLOCATION,
        **more,
    }
    if not exclusion:
        options["exclusion_restriction"] = None
    return encouragement(**options)


def capture(as_of: Any = None, **more: Any) -> Callable[[Any, Any], Any]:
    """A finalized capture as a step of a read: what the checkpoint carries."""

    def step(experiment: Any, reader: Any) -> Any:
        options = dict(more)
        if as_of is not None:
            options["as_of"] = as_of
        return checkpoint(capture_sequential(experiment, reader, finalized=True, **options))

    return step


def captured(experiment: Any, reader: Any, as_of: Any = None, **reading: Any) -> dict[str, Any]:
    """Capture, then read: the checkpoint (or its refusal) beside the read."""
    out: dict[str, Any] = {"capture": attempt(lambda: capture(as_of)(experiment, reader))}
    out.update(read(experiment, reader, **reading))
    return out


def monitored(
    rows: Sequence[Mapping[str, Any]],
    specs: Sequence[MetricSpec],
    plan: AnalysisPlan,
    *,
    exclusion: bool = True,
    sources: Sequence[str] = SOURCES,
    **reading: Any,
) -> dict[str, Any]:
    """The same per-unit rows under a sequential plan through each way data comes in.

    Every unit is enrolled on one day with a one-day uptake window; the look is taken the day
    after. Saved moments replay the checkpoint captured on the one-row-per-unit reader.
    """
    design = monitored_design(exclusion=exclusion)
    names = [spec.name for spec in specs]
    windowed = [spec.model_copy(update={"window_days": 1}) for spec in specs]
    dated_rows = [{**row, "exposed_on": ENROLMENT_DAY} for row in rows]
    reading = {"detail": "rows", **reading}
    out: dict[str, Any] = {}

    def frame_source(name: str, thunk: Callable[[], Any], as_of: Any) -> Any:
        try:
            experiment, reader = thunk()
        except Exception as error:
            out[name] = {"bind": {"$raised": raised(error)}}
            return None
        out[name] = captured(experiment, reader, as_of, **reading)
        return experiment, reader

    summary = None
    if "summary" in sources or "moments" in sources:
        summary = frame_source(
            "summary",
            lambda: bind(
                dated_rows,
                specs,
                design=design,
                plan=plan,
                exposure_date="exposed_on",
                experiment_id="exp",
            ),
            None,
        )
    if "panel" in sources:
        frame_source(
            "panel",
            lambda: bind(
                one_day(dated_rows, ENROLMENT_DAY),
                windowed,
                design=design,
                plan=plan,
                exposure_date="exposed_on",
                experiment_id="exp",
                **PANEL,
            ),
            LOOK,
        )
    if "moments" in sources and summary is not None:
        out["moments"] = read_moments(*summary, specs, binding={"design": design}, **reading)
    if "definitions" in sources or "artifact" in sources:
        declared_ = definitions(
            plan,
            metrics=names,
            design={
                "uptake": {"fact": "clicked", "window_days": 1},
                **({} if exclusion else {"exclusion_restriction": None}),
            },
            experiment={"allocation": ALLOCATION},
        )
        with warehouse(event_rows(rows)) as house:
            for source in ("definitions", "artifact"):
                if source in sources:
                    out[source] = house.many(
                        declared_,
                        {"look": reading},
                        artifact=source == "artifact",
                        before=capture(LOOK),
                    )
    return out


def joint_plan(**more: Any) -> AnalysisPlan:
    options: dict[str, Any] = {
        "primary": "revenue",
        "inference": ASYMPTOTIC,
        "compliance": SequentialCompliancePolicy(alpha=0.05),
    }
    options.update(more)
    return AnalysisPlan(**options)


@call(
    "path.sequential_joint",
    "continuous ITT and Bernoulli uptake monitored together under a registered plan, from "
    "every source; with in-family secondaries; without an exclusion declaration",
)
def path_sequential_joint():
    both = ("itt", "compliance")
    family = joint_plan(
        secondaries=("latency", "converted"),
        q=0.08,
        compliance=SequentialCompliancePolicy(alpha=0.05, family=True),
    )
    return {
        "itt_and_uptake": monitored(UNITS, [REVENUE], joint_plan(), detail="full", estimands=both),
        "with_family": monitored(UNITS, [REVENUE, LATENCY, CONVERTED], family, estimands=both),
        "without_exclusion": monitored(
            UNITS, [REVENUE], joint_plan(), exclusion=False, estimands=both
        ),
        "without_exclusion_default": monitored(
            UNITS, [REVENUE], joint_plan(), exclusion=False, sources=("summary", "definitions")
        ),
        "itt_only": monitored(
            UNITS, [REVENUE], joint_plan(), sources=("summary", "definitions"), estimands=("itt",)
        ),
        "compliance_only": monitored(
            UNITS,
            [REVENUE],
            joint_plan(),
            sources=("summary", "definitions"),
            estimands=("compliance",),
        ),
        "late": monitored(
            UNITS, [REVENUE], joint_plan(), sources=("summary", "definitions"), estimands=ALL
        ),
    }


@call(
    "path.sequential_uptake_only",
    "uptake alone monitored with an always-valid plan and no outcome metric declared, from "
    "every source",
)
def path_sequential_uptake_only():
    plan = AnalysisPlan(inference=UPTAKE_ONLY, compliance=SequentialCompliancePolicy(alpha=0.05))
    without_policy = AnalysisPlan(inference=UPTAKE_ONLY)
    return {
        "compliance": monitored(UNITS, [], plan, detail="full", estimands=("compliance",)),
        "default_request": monitored(UNITS, [], plan, sources=("summary", "definitions")),
        "itt_compliance": monitored(
            UNITS, [], plan, sources=("summary", "definitions"), estimands=("itt", "compliance")
        ),
        "without_policy": monitored(
            UNITS, [], without_policy, sources=("summary", "definitions"), estimands=("compliance",)
        ),
        "weak_uptake": monitored(
            WEAK, [], plan, sources=("summary", "definitions"), estimands=("compliance",)
        ),
        "greater": monitored(
            UNITS,
            [],
            AnalysisPlan(
                inference=UPTAKE_ONLY,
                compliance=SequentialCompliancePolicy(alpha=0.05, alternative="greater"),
            ),
            sources=("summary", "definitions"),
            estimands=("compliance",),
        ),
    }


@call(
    "path.sequential_retention_catalog",
    "uptake-only monitoring beside a retention metric in the catalog: dataframes refuse the "
    "catalog; definitions, an artifact and moments under the automatic registration",
)
def path_sequential_retention_catalog():
    retained = MetricSpec(name="retained", type="retention", threshold_days=1)
    plan = AnalysisPlan(
        secondaries=("retained",),
        inference=UPTAKE_ONLY,
        compliance=SequentialCompliancePolicy(alpha=0.05),
    )
    design = monitored_design()
    dated_rows = [
        {**row, "exposed_on": ENROLMENT_DAY, "retained": row["converted"]} for row in UNITS
    ]
    declared_ = definitions(
        plan,
        metrics=("retained",),
        design={"uptake": {"fact": "clicked", "window_days": 1}},
        experiment={"allocation": ALLOCATION, "end": "2026-01-03", "observation_end": "2026-01-04"},
    )
    readings = {
        "compliance": {"detail": "rows", "estimands": ("compliance",)},
        "itt": {"detail": "rows", "estimands": ("itt",)},
        "asof_compliance": {"detail": "rows", "view": COMPLETED, "estimands": ("compliance",)},
        "asof_itt": {"detail": "rows", "view": COMPLETED, "estimands": ("itt",)},
        "asof_itt_open": {"detail": "rows", "view": ASOF, "estimands": ("itt",)},
    }
    out: dict[str, Any] = {
        "summary": light(
            dated_rows, [retained], design=design, plan=plan, exposure_date="exposed_on"
        ),
        "panel": light(
            one_day(dated_rows, ENROLMENT_DAY),
            [retained],
            design=design,
            plan=plan,
            exposure_date="exposed_on",
            **PANEL,
        ),
    }
    with warehouse(event_rows(UNITS)) as house:
        out["definitions"] = house.many(declared_, readings, before=capture(LOOK))
        out["artifact"] = house.many(declared_, readings, artifact=True, before=capture(LOOK))
        try:
            experiment, reader = house.bind(declared_)
        except Exception as error:
            out["moments"] = {"bind": {"$raised": raised(error)}}
        else:
            with reader:
                out["moments"] = {"capture": attempt(lambda: capture(LOOK)(experiment, reader))}
                try:
                    replayed = replay(experiment, reader, [retained], design=design)
                except Exception as error:
                    out["moments"]["replay"] = {"$raised": raised(error)}
                else:
                    for name, reading in readings.items():
                        out["moments"][name] = read(*replayed, **reading)
            out["moments"] = scrub(out["moments"], house.directory)
    return out


@call(
    "path.sequential_triggered",
    "a registered plan on an experiment with a trigger: assigned compliance is monitored, "
    "triggered compliance is unavailable; dataframes carry no trigger",
)
def path_sequential_triggered():
    plan = joint_plan()
    triggered = View.overall(population="triggered")
    both = {"estimands": ("itt", "compliance")}
    declared_ = triggered_definitions(
        plan, design={"uptake": {"fact": "clicked", "window_days": 1}}
    )
    declared_["experiments"][0]["allocation"] = ALLOCATION
    readings = {
        "assigned": {"detail": "rows", **both},
        "triggered": {"detail": "rows", "view": triggered, **both},
        "triggered_itt": {"detail": "rows", "view": triggered, "estimands": ("itt",)},
        "triggered_compliance": {"detail": "rows", "view": triggered, "estimands": ("compliance",)},
    }
    look = ENROLMENT_DAY + timedelta(days=2)
    out: dict[str, Any] = {}
    with warehouse(triggered_events(UNITS)) as house:
        out["definitions"] = house.many(declared_, readings, before=capture(look))
        out["artifact"] = house.many(declared_, readings, artifact=True, before=capture(look))
        try:
            experiment, reader = house.bind(declared_)
        except Exception as error:
            out["moments"] = {"bind": {"$raised": raised(error)}}
        else:
            with reader:
                out["moments"] = {"capture": attempt(lambda: capture(look)(experiment, reader))}
                try:
                    replayed = replay(experiment, reader, [REVENUE], design=monitored_design())
                except Exception as error:
                    out["moments"]["replay"] = {"$raised": raised(error)}
                else:
                    for name, reading in readings.items():
                        out["moments"][name] = read(*replayed, **reading)
            out["moments"] = scrub(out["moments"], house.directory)
    dated_rows = [{**row, "exposed_on": ENROLMENT_DAY} for row in UNITS]
    try:
        experiment, reader = bind(
            dated_rows, [REVENUE], design=monitored_design(), plan=plan, exposure_date="exposed_on"
        )
    except Exception as error:
        out["summary"] = {"bind": {"$raised": raised(error)}}
    else:
        out["summary"] = captured(experiment, reader, None, detail="rows", view=triggered, **both)
    return out


# --------------------------------------------------------------------------------------
# state.*: what is kept between calls; each call is a whole sequence
# --------------------------------------------------------------------------------------


def monitoring_panel() -> list[dict[str, Any]]:
    """600 units enrolling over five days, each followed for three days."""
    return staggered(unit_rows(n=600, seed=5), days=3, cohorts=5)


def monitoring_binding(panel: Any, plan: AnalysisPlan, metrics: Any = None, **more: Any) -> Any:
    design = encouragement(uptake=UptakeSpec(fact="clicked", window_days=2), allocation=ALLOCATION)
    metrics = (
        [MetricSpec(name="revenue", type="mean", window_days=2)] if metrics is None else metrics
    )
    options = {"design": design, "plan": plan, "experiment_id": "monitored", **FOLLOWED, **more}
    return bind(panel, metrics, **options)


LOOKS = tuple(DAY0 + timedelta(days=offset) for offset in (2, 3, 5, 6, 9))


@call(
    "state.joint_looks",
    "five looks at a growing panel on one reader: each finalized capture extends the one "
    "before it and each read reports the ITT and uptake confidence sequences; the last look "
    "is past the end of the data",
)
def state_joint_looks():
    experiment, reader = monitoring_binding(monitoring_panel(), joint_plan())
    steps = []
    for as_of in LOOKS:
        step = {"as_of": as_of}
        step.update(
            captured(experiment, reader, as_of, detail="rows", estimands=("itt", "compliance"))
        )
        step["asof_view"] = read(
            experiment, reader, view=COMPLETED, detail="rows", estimands=("itt", "compliance")
        )
        steps.append(step)
    return {"steps": steps}


@call(
    "state.carried_checkpoint",
    "the checkpoint carried by hand: a new reader over the data seen so far at each look, "
    "given the previous checkpoint; with a round trip of the checkpoint through JSON",
)
def state_carried_checkpoint():
    from increment.estimators import snapshot_from_json

    panel = monitoring_panel()
    previous = None
    steps = []
    for as_of in LOOKS[:4]:
        seen = [row for row in panel if row["day"] <= as_of]
        step: dict[str, Any] = {"as_of": as_of, "rows_seen": len(seen)}
        try:
            experiment, reader = monitoring_binding(seen, joint_plan())
            snapshot = capture_sequential(
                experiment, reader, finalized=True, as_of=as_of, previous=previous
            )
        except Exception as error:
            step["capture"] = {"$raised": raised(error)}
        else:
            step["capture"] = attempt(lambda s=snapshot: checkpoint(s))
            restored = attempt(lambda s=snapshot: snapshot_from_json(s.model_dump_json()) == s)
            step["json_round_trip_equal"] = restored
            previous = snapshot_from_json(snapshot.model_dump_json())
            step["read"] = read(experiment, reader, detail="rows", estimands=("itt", "compliance"))
            step["retained"] = attempt(
                lambda e=experiment, r=reader: checkpoint(sequential_snapshot(e, r))["content_id"]
            )
        steps.append(step)
    return {"steps": steps}


@call(
    "state.refused_sequences",
    "sequences a registered plan refuses: a look before the previous one, data changed under "
    "a checkpoint, a checkpoint of another registration, an edited checkpoint, and a read "
    "with no capture",
)
def state_refused_sequences():
    from increment.estimators import snapshot_from_json

    panel = monitoring_panel()
    first, second, third = LOOKS[:3]

    def start(rows: Any = panel, plan: AnalysisPlan | None = None, **more: Any) -> Any:
        return monitoring_binding(rows, joint_plan() if plan is None else plan, **more)

    def taken(as_of: Any, rows: Any = panel, **more: Any) -> Any:
        experiment, reader = start(rows, **more)
        return capture_sequential(experiment, reader, finalized=True, as_of=as_of)

    def backwards() -> Any:
        experiment, reader = start()
        capture_sequential(experiment, reader, finalized=True, as_of=second)
        return checkpoint(capture_sequential(experiment, reader, finalized=True, as_of=first))

    def same_look_twice() -> Any:
        experiment, reader = start()
        one = capture_sequential(experiment, reader, finalized=True, as_of=second)
        two = capture_sequential(experiment, reader, finalized=True, as_of=second)
        return {"same_content": one.content_id() == two.content_id(), "second": checkpoint(two)}

    def changed_data(edit: Callable[[int, dict[str, Any]], Any]) -> Any:
        previous = taken(first)
        experiment, reader = start(changed(panel, edit))
        snapshot = capture_sequential(
            experiment, reader, finalized=True, as_of=second, previous=previous
        )
        return checkpoint(snapshot)

    def other_registration() -> Any:
        previous = taken(first, plan=joint_plan(alpha=0.1))
        experiment, reader = start()
        return checkpoint(
            capture_sequential(experiment, reader, finalized=True, as_of=second, previous=previous)
        )

    def edited(field: str, value: Any) -> Any:
        payload = json.loads(taken(first).model_dump_json())
        payload[field] = value
        previous = snapshot_from_json(json.dumps(payload))
        experiment, reader = start()
        return checkpoint(
            capture_sequential(experiment, reader, finalized=True, as_of=second, previous=previous)
        )

    def unfinalized() -> Any:
        experiment, reader = start()
        return checkpoint(capture_sequential(experiment, reader, finalized=False, as_of=first))

    def read_without_capture() -> Any:
        return read(*start(), detail="rows", estimands=("itt", "compliance"))

    def read_other_estimands() -> Any:
        experiment, reader = start()
        capture_sequential(experiment, reader, finalized=True, as_of=second)
        return {
            "late": read(experiment, reader, detail="rows", estimands=("late",)),
            "default": read(experiment, reader, detail="rows"),
            "itt": read(experiment, reader, detail="rows", estimands=("itt",)),
        }

    def later_units_revised(index: int, row: dict[str, Any]) -> None:
        if row["exposed_on"] == DAY0 and row["variant"] == E:
            row["revenue"] = row["revenue"] + 1.0

    def earlier_uptake_revised(index: int, row: dict[str, Any]) -> None:
        if row["exposed_on"] == DAY0 and row["day"] == DAY0:
            row["clicked"] = 1

    members: dict[str, Callable[[], Any]] = {
        "look_before_previous": backwards,
        "same_look_twice": same_look_twice,
        "finalized_outcome_revised": lambda: changed_data(later_units_revised),
        "finalized_uptake_revised": lambda: changed_data(earlier_uptake_revised),
        "finalized_units_removed": lambda: checkpoint(
            capture_sequential(
                *start([row for row in panel if row["exposed_on"] != DAY0]),
                finalized=True,
                as_of=second,
                previous=taken(first),
            )
        ),
        "checkpoint_of_other_registration": other_registration,
        "edited_prefix_id": lambda: edited("prefix_id", "0" * 64),
        "edited_registration_id": lambda: edited("registration_id", "0" * 64),
        "edited_records": lambda: edited("records", []),
        "not_finalized": unfinalized,
        "panel_capture_without_as_of": lambda: checkpoint(
            capture_sequential(*start(), finalized=True)
        ),
        "read_without_capture": read_without_capture,
        "read_other_estimands": read_other_estimands,
        "third_look_after_refusal": lambda: (
            lambda bound: [
                attempt(
                    lambda a=as_of: checkpoint(capture_sequential(*bound, finalized=True, as_of=a))[
                        "n_records"
                    ]
                )
                for as_of in (second, first, third)
            ]
        )(start()),
    }
    return grid(members, lambda thunk: thunk())


def saved_moments(experiment: Any, reader: Any) -> list[dict[str, Any]]:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "moments.parquet"
        export_moments(experiment, reader, path)
        return pq.read_table(path).to_pylist()


@call(
    "state.saved_moments",
    "saved moments read back: what the file holds for the design, a reload with the same "
    "design and with another, a second generation saved from the reload, and edited files",
)
def state_saved_moments():
    plan = AnalysisPlan(secondaries=("revenue",))
    experiment, reader = bind(UNITS, [REVENUE], plan=plan)
    saved = saved_moments(experiment, reader)

    def reload(rows: Any = None, **binding: Any) -> Any:
        options = {"metrics": [REVENUE], "design": encouragement(), "plan": plan, **binding}
        return read(*from_moments(saved if rows is None else rows, **options), detail="rows")

    def edit(change: Callable[[dict[str, Any]], Any]) -> list[dict[str, Any]]:
        rows = copy.deepcopy(saved)
        for row in rows:
            change(row)
        return rows

    def summary_edit(change: Callable[[dict[str, Any]], Any]) -> list[dict[str, Any]]:
        def apply(row: dict[str, Any]) -> None:
            if row.get("compliance_summary"):
                payload = json.loads(row["compliance_summary"])
                change(payload)
                row["compliance_summary"] = json.dumps(payload)

        return edit(apply)

    def second_generation() -> Any:
        again = saved_moments(
            *from_moments(saved, metrics=[REVENUE], design=encouragement(), plan=plan)
        )
        return {
            "same_rows": again == saved,
            "read": read(
                *from_moments(again, metrics=[REVENUE], design=encouragement(), plan=plan),
                detail="rows",
            ),
        }

    members: dict[str, Callable[[], Any]] = {
        "file": lambda: saved,
        "same_design": reload,
        "second_generation": second_generation,
        "without_plan": lambda: read(
            *from_moments(saved, metrics=[REVENUE], design=encouragement()), detail="rows"
        ),
        "experiment_id_same": lambda: reload(experiment_id="frame"),
        "experiment_id_other": lambda: reload(experiment_id="other"),
        "design_one_sided": lambda: reload(design=encouragement(one_sided=True)),
        "design_other_gate": lambda: reload(design=encouragement(min_first_stage_z=100.0)),
        "design_other_fact": lambda: reload(design=encouragement(uptake=UptakeSpec(fact="took"))),
        "design_other_window": lambda: reload(
            design=encouragement(uptake=UptakeSpec(fact="clicked", window_days=3))
        ),
        "design_other_control": lambda: reload(design=encouragement(control_group=E)),
        "design_without_exclusion": lambda: reload(
            design=encouragement(exclusion_restriction=None)
        ),
        "design_randomized": lambda: reload(design=Randomized(control_group=C)),
        "control_instead_of_design": lambda: read(
            *from_moments(saved, metrics=[REVENUE], control=C, plan=plan), detail="rows"
        ),
        "compliance_only": lambda: read(
            *from_moments(saved, metrics=[], design=encouragement()),
            detail="rows",
            estimands=("compliance",),
        ),
        "summary_removed": lambda: reload(edit(lambda row: row.update(compliance_summary=None))),
        "summary_column_absent": lambda: reload(
            [{k: v for k, v in row.items() if k != "compliance_summary"} for row in saved]
        ),
        "uptake_columns_absent": lambda: reload(
            [
                {
                    k: v
                    for k, v in row.items()
                    if k not in ("compliance_summary", "sum_d", "cyd", "cy2d")
                }
                for row in saved
            ]
        ),
        "summary_not_json": lambda: reload(edit(lambda row: row.update(compliance_summary="{"))),
        "summary_version_0": lambda: reload(summary_edit(lambda p: p.update(version=0))),
        "summary_arm_removed": lambda: reload(summary_edit(lambda p: p["arms"].pop())),
        "summary_counts_disagree": lambda: reload(
            summary_edit(lambda p: p["arms"][0].update(n_units=p["arms"][0]["n_units"] + 1))
        ),
        "summary_uptake_above_units": lambda: reload(
            summary_edit(lambda p: p["arms"][0].update(uptake_total=10_000.0))
        ),
        "uptake_moment_removed": lambda: reload(edit(lambda row: row.update(cyd=None))),
        "uptake_total_removed": lambda: reload(edit(lambda row: row.update(sum_d=None))),
        "uptake_cross_moment_inflated": lambda: reload(
            edit(lambda row: row.update(cyd=(row["cyd"] or 0.0) * 50.0 + 5000.0))
        ),
        "rows_reversed": lambda: reload(saved[::-1]),
        "one_arm_only": lambda: reload([row for row in saved if row["group_id"] == C]),
    }
    return grid(members, lambda thunk: thunk())


@call(
    "state.saved_moments_sources",
    "moments saved from each source and read back: cluster grain survives through the "
    "compliance payload, CUPED moments carry the covariate-uptake cross moment, a checkpoint "
    "is replayed",
)
def state_saved_moments_sources():
    def round_trip(experiment: Any, reader: Any, metrics: Any, **binding: Any) -> Any:
        return read_moments(experiment, reader, metrics, binding=binding, detail="rows")

    cuped_plan = AnalysisPlan(secondaries=("revenue",))
    out: dict[str, Any] = {
        "panel": round_trip(
            *bind(staggered(UNITS), [REVENUE], **FOLLOWED), [REVENUE], design=encouragement()
        ),
        "cuped": round_trip(
            *bind(UNITS, [ADJUSTED], plan=cuped_plan),
            [ADJUSTED],
            design=encouragement(),
            plan=cuped_plan,
        ),
        "cuped_read_unadjusted": round_trip(
            *bind(UNITS, [ADJUSTED]), [REVENUE], design=encouragement()
        ),
        "unadjusted_read_cuped": round_trip(
            *bind(UNITS, [REVENUE]), [ADJUSTED], design=encouragement()
        ),
        "cluster": attempt(
            lambda: round_trip(
                *bind(clustered(25), [REVENUE], cluster="store"), [REVENUE], design=encouragement()
            )
        ),
        "three_arms": round_trip(
            *bind(unit_rows(n=600, arms=(C, E, B)), [REVENUE, CONVERTED]),
            [REVENUE, CONVERTED],
            design=encouragement(),
        ),
        "ratio": attempt(
            lambda: read_moments(
                *bind(UNITS, [PER_ORDER]),
                [PER_ORDER],
                binding={"design": encouragement()},
                detail="rows",
                estimands=("itt", "compliance"),
            )
        ),
        "weak": round_trip(*bind(WEAK, [REVENUE]), [REVENUE], design=encouragement()),
        "missing_skip": round_trip(
            *bind(
                changed(UNITS, lambda i, r: r.update(revenue=None) if i % 7 == 0 else None),
                [MetricSpec(name="revenue", type="mean", missing="skip")],
            ),
            [MetricSpec(name="revenue", type="mean", missing="skip")],
            design=encouragement(),
        ),
    }
    with warehouse(event_rows(UNITS)) as house:
        plan = AnalysisPlan(secondaries=("revenue", "converted"))
        declared_ = definitions(plan, metrics=("revenue", "converted"))
        for source, binder in (("definitions", house.bind), ("artifact", house.adopt)):
            try:
                experiment, reader = binder(declared_)
            except Exception as error:
                out[source] = scrub({"bind": {"$raised": raised(error)}}, house.directory)
                continue
            with reader:
                out[source] = scrub(
                    read_moments(
                        experiment,
                        reader,
                        [REVENUE, CONVERTED],
                        binding={"design": encouragement(), "plan": plan},
                        detail="rows",
                    ),
                    house.directory,
                )
            if source == "artifact":
                out[source] = unpublished(out[source])
    return out


@call(
    "state.artifact",
    "a published unit-day artifact of an encouragement experiment: what it declares, a read "
    "of each view from the published copy, and a copy published without the uptake extension",
)
def state_artifact():
    plan = AnalysisPlan(secondaries=("revenue",))
    declared_ = definitions(
        plan,
        design={"uptake": {"fact": "clicked", "window_days": 1}},
        experiment={"breakouts": [{"property": "country"}]},
    )
    out: dict[str, Any] = {}
    with warehouse(event_rows(UNITS)) as house:
        experiment, reader = house.bind(declared_)
        with reader:
            context = artifact_context(experiment, reader)
            catalog = unit_day_artifact_extension_catalog(context)
            out["catalog"] = [entry.request for entry in catalog]
            store = WarehouseArtifactStore(house.con, schema_name="artifacts")
            for name, kinds in {
                "all_extensions": None,
                "without_uptake": ("encouragement_uptake",),
                "without_any": (),
            }.items():
                requests = [
                    entry.request
                    for entry in catalog
                    if kinds is None or (kinds and entry.request.kind not in kinds)
                ]
                try:
                    reference = publish_unit_day_artifact(
                        experiment, reader, store, extensions=requests
                    )
                    adopted = from_unit_day_artifact(store, reference, expected_context=context)
                except Exception as error:
                    out[name] = {"publish": {"$raised": raised(error)}}
                    continue
                with adopted[1]:
                    out[name] = {
                        "extensions": [request.kind for request in requests],
                        "whole_window": read(*adopted, detail="rows"),
                        "compliance": read(*adopted, detail="rows", estimands=("compliance",)),
                        "itt": read(*adopted, detail="rows", estimands=("itt",)),
                        "asof": read(*adopted, detail="rows", view=ASOF),
                        "completed": read(*adopted, detail="rows", view=COMPLETED),
                        "breakout": read(*adopted, detail="rows", view=BY_COUNTRY),
                        "daily_compliance": read(
                            *adopted, detail="rows", view=DAILY, estimands=("compliance",)
                        ),
                    }
        return unpublished(scrub(out, house.directory))


# --------------------------------------------------------------------------------------
# combo.*: documented combinations with other units, beyond those above
# --------------------------------------------------------------------------------------


@call(
    "combo.segments",
    "the design read by segment: every estimand per segment, a segment whose first stage is "
    "weak, several metrics, and a panel",
)
def combo_segments():
    def weak_in_gb(_index: int, row: dict[str, Any]) -> None:
        if row["country"] == "GB":
            row["clicked"] = int(row["user_id"][-1] in "05")

    metrics = [REVENUE, CONVERTED, LATENCY]
    plan = AnalysisPlan(primary="revenue", secondaries=("converted", "latency"))
    return {
        "three_metrics": analyze(
            UNITS, metrics, breakouts=["country"], reading={"view": BY_COUNTRY}
        ),
        "with_plan": light(
            UNITS, metrics, plan=plan, breakouts=["country"], reading={"view": BY_COUNTRY}
        ),
        "weak_segment": light(
            changed(UNITS, weak_in_gb),
            [REVENUE],
            breakouts=["country"],
            reading={"view": BY_COUNTRY},
        ),
        "one_sided": light(
            NO_CONTROL_UPTAKE,
            [REVENUE],
            design=encouragement(one_sided=True),
            breakouts=["country"],
            reading={"view": BY_COUNTRY},
        ),
        "cuped": light(UNITS, [ADJUSTED], breakouts=["country"], reading={"view": BY_COUNTRY}),
        "ratio": light(UNITS, [PER_ORDER], breakouts=["country"], reading={"view": BY_COUNTRY}),
        "panel": light(
            staggered(UNITS),
            [REVENUE],
            breakouts=["country"],
            reading={"view": BY_COUNTRY},
            **FOLLOWED,
        ),
        "whole_window_beside_segments": light(
            UNITS,
            [REVENUE],
            breakouts=["country"],
            reading={"views": (View.overall(), BY_COUNTRY), "view": BY_COUNTRY},
        ),
        "segment_of_one_arm": light(
            changed(
                UNITS, lambda i, r: r.update(country="XX") if r["variant"] == C and i < 40 else None
            ),
            [REVENUE],
            breakouts=["country"],
            reading={"view": BY_COUNTRY},
        ),
    }


@call(
    "combo.decisions",
    "verdicts under the design: a primary decided on ITT with LATE beside it, a primary whose "
    "LATE is unavailable, a guardrail that fails its margin, and one-sided plans",
)
def combo_decisions():
    harmed = changed(
        UNITS, lambda i, r: r.update(latency=r["latency"] + (9.0 if r["variant"] == E else 0.0))
    )
    return {
        "primary": analyze(UNITS, [REVENUE], plan=AnalysisPlan(primary="revenue")),
        "primary_weak": analyze(WEAK, [REVENUE], plan=AnalysisPlan(primary="revenue")),
        "primary_late_only": light(
            UNITS, [REVENUE], plan=AnalysisPlan(primary="revenue"), reading={"estimands": ("late",)}
        ),
        "primary_compliance_only": light(
            UNITS,
            [REVENUE],
            plan=AnalysisPlan(primary="revenue"),
            reading={"estimands": ("compliance",)},
        ),
        "primary_no_effect": light(
            unit_rows(effect=0.0), [REVENUE], plan=AnalysisPlan(primary="revenue")
        ),
        "guardrail_passes": light(UNITS, [REVENUE, LATENCY], plan=GUARDED),
        "guardrail_fails": analyze(harmed, [REVENUE, LATENCY], plan=GUARDED),
        "guardrail_fails_weak": light(
            changed(
                WEAK,
                lambda i, r: r.update(latency=r["latency"] + (9.0 if r["variant"] == E else 0.0)),
            ),
            [REVENUE, LATENCY],
            plan=GUARDED,
        ),
        "greater_wrong_direction": light(
            unit_rows(effect=-3.0),
            [REVENUE],
            plan=AnalysisPlan(primary="revenue", alternative="greater"),
        ),
        "family_none_selected": light(
            unit_rows(effect=0.0),
            [REVENUE, LATENCY, CONVERTED],
            plan=AnalysisPlan(secondaries=("revenue", "latency", "converted")),
        ),
        "family_late_only": light(
            UNITS,
            [REVENUE, LATENCY],
            plan=AnalysisPlan(secondaries=("revenue", "latency")),
            reading={"estimands": ("late", "compliance")},
        ),
        "family_cuped_selected": light(
            UNITS,
            [ADJUSTED, LATENCY],
            plan=AnalysisPlan(secondaries=("revenue", "latency"), q=0.02),
        ),
        "family_greater": light(
            UNITS,
            [REVENUE, LATENCY],
            plan=AnalysisPlan(secondaries=("revenue", "latency"), q=0.02, alternative="greater"),
        ),
        "family_three_arms": light(
            unit_rows(n=600, arms=(C, E, B)),
            [REVENUE, LATENCY],
            plan=AnalysisPlan(secondaries=("revenue", "latency"), q=0.02),
        ),
    }


@call(
    "combo.specification",
    "the experiment as a saved declaration: the design survives a JSON round trip and the "
    "restored experiment gives the same rows",
)
def combo_specification():
    experiment, reader = bind(
        UNITS,
        [REVENUE],
        design=encouragement(
            one_sided=False,
            allocation=ALLOCATION,
            min_first_stage_z=3.0,
            uptake=UptakeSpec(fact="clicked", window_days=3),
        ),
        plan=AnalysisPlan(primary="revenue"),
    )
    text = experiment.to_json()
    restored = attempt(lambda: increment.Experiment.from_json(text))
    return {
        "declaration": json.loads(text),
        "same_hash": attempt(
            lambda: increment.Experiment.from_json(text).hash() == experiment.hash()
        ),
        "restored": restored,
        "runnable": attempt(lambda: with_refusals(increment.runnable(experiment, "revenue"))),
        "original_rows": read(experiment, reader, detail="rows"),
        "restored_rows": attempt(
            lambda: read(increment.Experiment.from_json(text), reader, detail="rows")
        ),
        "with_estimands": attempt(
            lambda: read(
                increment.Experiment.from_json(text),
                reader,
                detail="rows",
                estimands=("itt", "compliance"),
            )
        ),
    }


@call(
    "combo.cuped_sources",
    "a CUPED-adjusted LATE from one row per unit, a panel and saved moments, and the sources "
    "that carry no per-unit covariate",
)
def combo_cuped_sources():
    plan = AnalysisPlan(secondaries=("revenue",))
    panel = [
        {**row, "pre_revenue": UNITS[index // 3]["pre_revenue"]}
        for index, row in enumerate(staggered(UNITS))
    ]

    def adjusted_by(covariates: Any) -> list[MetricSpec]:
        return [
            MetricSpec(
                name="revenue", type="mean", decision_method=Method.cuped(covariates=covariates)
            )
        ]

    members: dict[str, Callable[[], Any]] = {
        "sources": lambda: every_source(
            UNITS, [ADJUSTED], plan=plan, sources=("summary", "moments"), detail="rows"
        ),
        "panel_one_day": lambda: light(one_day(UNITS), [ADJUSTED], plan=plan, **PANEL),
        "panel_followed": lambda: light(panel, [ADJUSTED], plan=plan, **FOLLOWED),
        "panel_asof": lambda: light(
            panel, [ADJUSTED], plan=plan, reading={"view": ASOF}, **FOLLOWED
        ),
        "covariate_by_name": lambda: light(UNITS, adjusted_by("pre_revenue")),
    }
    return grid(members, lambda thunk: thunk())


# --------------------------------------------------------------------------------------
# estimator.*: the estimator module called directly on saved moments, as its docstring
# describes; this reaches policies that ``run`` decides for the caller
# --------------------------------------------------------------------------------------


def moment_rows(rows: Any = UNITS, metrics: Any = None, **binding: Any) -> list[dict[str, Any]]:
    """The saved moments of a one-row-per-unit binding: one row per metric and arm."""
    return saved_moments(*bind(rows, [REVENUE] if metrics is None else metrics, **binding))


def models(*specs: MetricSpec) -> list[Any]:
    return [synthesise_metric(spec) for spec in specs]


def computed(thunk: Callable[[], Any]) -> Any:
    """A decision computation as recorded: rows with p-values, evidence, failures, advisories."""

    def body() -> Any:
        computation = thunk()
        return {
            "results": computation.results,
            "p_values": [attempt(lambda r=row: r.p_value()) for row in computation.results],
            "evidence": computation.evidence,
            "failures": computation.failures,
            "advisories": computation.advisories,
        }

    return attempt(body)


@call(
    "estimator.estimate_encouragement",
    "estimate_encouragement on saved moments: estimands, methods (none at all, unadjusted, "
    "CUPED), alpha, alternative, a shifted null, a prior, and the arguments it refuses",
)
def estimator_estimate_encouragement():
    rows = moment_rows()
    adjusted = moment_rows(metrics=[ADJUSTED])
    metric = models(REVENUE)
    design = encouragement()
    naive = Method.unadjusted(name="unadjusted")
    normal = Normal(mu=0.0, sigma=0.1)

    def estimate(summary: Any = rows, design_: Any = design, metrics: Any = metric, **options: Any):
        return computed(lambda: estimate_encouragement(metrics, summary, design_, **options))

    members: dict[str, Callable[[], Any]] = {
        "default": estimate,
        "itt": lambda: estimate(estimands=("itt",)),
        "compliance": lambda: estimate(estimands=("compliance",)),
        "late": lambda: estimate(estimands=("late",)),
        "no_estimands": lambda: estimate(estimands=()),
        "unknown_estimand": lambda: estimate(estimands=("itt", "as_treated")),
        "methods_empty": lambda: estimate(methods=[]),
        "methods_empty_itt_late": lambda: estimate(methods=[], estimands=("itt", "late")),
        "methods_two": lambda: estimate(adjusted, methods=[naive, CUPED]),
        "methods_cuped": lambda: estimate(adjusted, methods=[CUPED]),
        "methods_cuped_without_covariate": lambda: estimate(methods=[CUPED]),
        "methods_roles": lambda: estimate(
            adjusted,
            methods=[naive, CUPED],
            method_roles={"unadjusted": "sensitivity", "cuped": "decision"},
        ),
        "methods_same_name_twice": lambda: estimate(methods=[naive, naive]),
        "alpha_0.1": lambda: estimate(alpha=0.1),
        "alpha_zero": lambda: estimate(alpha=0.0),
        "alpha_one": lambda: estimate(alpha=1.0),
        "alpha_tiny": lambda: estimate(alpha=5e-324, estimands=("compliance", "late")),
        "alpha_one_late": lambda: estimate(alpha=1.0, estimands=("late",)),
        "alpha_zero_late": lambda: estimate(alpha=0.0, estimands=("late",)),
        "alpha_negative_compliance": lambda: estimate(alpha=-0.05, estimands=("compliance",)),
        "alpha_0.5_compliance": lambda: estimate(alpha=0.5, estimands=("compliance",)),
        "greater": lambda: estimate(alternative="greater"),
        "less": lambda: estimate(alternative="less"),
        "greater_alpha_0.5": lambda: estimate(alternative="greater", alpha=0.5),
        "greater_alpha_0.6_late": lambda: estimate(
            alternative="greater", alpha=0.6, estimands=("late",)
        ),
        "alternative_unknown": lambda: estimate(alternative="both"),
        "alternative_unknown_late": lambda: estimate(alternative="both", estimands=("late",)),
        "null_lift": lambda: estimate(null_lift=-0.05),
        "null_abs": lambda: estimate(null_abs=-0.5),
        "prior": lambda: estimate(prior=normal),
        "prior_late": lambda: estimate(prior=normal, estimands=("late",)),
        "prior_mixture": lambda: estimate(
            prior=MixturePrior(weights=(0.5, 0.5), means=(0.0, 0.0), sigmas=(0.05, 0.5))
        ),
        "prior_relative_lift": lambda: estimate(prior=RelativeLiftPrior(distribution=normal)),
        "one_sided_violated": lambda: estimate(design_=encouragement(one_sided=True)),
        "one_sided_itt_only": lambda: estimate(
            design_=encouragement(one_sided=True), estimands=("itt",)
        ),
        "without_exclusion": lambda: estimate(design_=encouragement(exclusion_restriction=None)),
        "without_exclusion_itt_compliance": lambda: estimate(
            design_=encouragement(exclusion_restriction=None), estimands=("itt", "compliance")
        ),
        "control_missing": lambda: estimate(design_=encouragement(control_group="holdout")),
        "control_missing_methods_empty": lambda: estimate(
            design_=encouragement(control_group="holdout"), methods=[]
        ),
        "no_metrics_declared": lambda: estimate(metrics=[]),
        "retention_metric": lambda: estimate(
            metrics=models(MetricSpec(name="revenue", type="retention", threshold_days=1))
        ),
        "ratio_metric_late": lambda: estimate(
            moment_rows(metrics=[PER_ORDER]), metrics=models(PER_ORDER)
        ),
        "ratio_metric_weak_late": lambda: estimate(
            moment_rows(WEAK, metrics=[PER_ORDER]), metrics=models(PER_ORDER)
        ),
        "rows_as_polars": lambda: estimate(
            pl.DataFrame(
                [
                    {k: v for k, v in row.items() if isinstance(v, (int, float, str)) or v is None}
                    for row in rows
                ],
                infer_schema_length=None,
            )
        ),
        "rows_empty": lambda: estimate([]),
        "two_metrics": lambda: estimate(
            moment_rows(metrics=[REVENUE, LATENCY]), metrics=models(REVENUE, LATENCY)
        ),
        "two_metrics_one_declared": lambda: estimate(moment_rows(metrics=[REVENUE, LATENCY])),
        "three_arms_one_weak": lambda: estimate(
            moment_rows(unit_rows(n=600, arms=(C, E, B), uptake={C: 0.1, E: 0.6, B: 0.12}))
        ),
    }
    return grid(members, lambda thunk: thunk())


@call(
    "estimator.moments_edited",
    "estimate_encouragement on moments that are incomplete or inconsistent: no uptake moments, "
    "no covariate-uptake cross moment, a variance that comes out negative",
)
def estimator_moments_edited():
    rows = moment_rows()
    adjusted = moment_rows(metrics=[ADJUSTED])
    metric = models(REVENUE)

    def edited(source: Any, **values: Any) -> list[dict[str, Any]]:
        return [
            {**row, **{k: (v(row) if callable(v) else v) for k, v in values.items()}}
            for row in source
        ]

    def estimate(summary: Any, **options: Any) -> Any:
        return computed(lambda: estimate_encouragement(metric, summary, encouragement(), **options))

    members: dict[str, Callable[[], Any]] = {
        "no_uptake_moments": lambda: estimate(edited(rows, sum_d=None, cyd=None, cy2d=None)),
        "no_uptake_moments_itt": lambda: estimate(
            edited(rows, sum_d=None, cyd=None, cy2d=None), estimands=("itt",)
        ),
        "no_cross_moment_cyd": lambda: estimate(edited(rows, cyd=None)),
        "no_second_cross_moment": lambda: estimate(edited(rows, cy2d=None)),
        "cuped_without_cxd": lambda: estimate(edited(adjusted, cxd=None), methods=[CUPED]),
        "cuped_without_cxd_itt": lambda: estimate(
            edited(adjusted, cxd=None), methods=[CUPED], estimands=("itt",)
        ),
        "cross_moment_inflated": lambda: estimate(
            edited(rows, cyd=lambda row: row["cyd"] * 50.0 + 5000.0)
        ),
        "second_cross_moment_negative": lambda: estimate(edited(rows, cy2d=-1e6)),
        "uptake_total_above_n": lambda: estimate(edited(rows, sum_d=lambda row: row["n"] + 5.0)),
        "uptake_total_negative": lambda: estimate(edited(rows, sum_d=-1.0)),
        "outcome_variance_zero": lambda: estimate(edited(rows, cy2=0.0)),
        "cuped_cxd_inflated": lambda: estimate(
            edited(adjusted, cxd=lambda row: row["cxd"] * 80.0 + 9000.0), methods=[CUPED]
        ),
    }
    return grid(members, lambda thunk: thunk())


def unit_compliance(control: tuple[int, int], treated: tuple[int, int], **more: Any) -> Any:
    options = {
        "study_id": "frame",
        "cohort": "clicked",
        "window_days": None,
        "one_sided": False,
        "cluster": None,
        "as_of": None,
        "arms": (
            ComplianceArm(group_id=C, n_units=control[0], uptake_total=float(control[1])),
            ComplianceArm(group_id=E, n_units=treated[0], uptake_total=float(treated[1])),
        ),
        **more,
    }
    return ComplianceSummary(**options)


def cluster_compliance(sizes: Mapping[str, Sequence[tuple[int, int]]], **more: Any) -> Any:
    """A clustered compliance summary from (members, takers) per cluster, centred at zero."""
    arms = []
    for group, clusters in sizes.items():
        members = [float(m) for m, _ in clusters]
        takers = [float(t) for _, t in clusters]
        arms.append(
            ComplianceArm(
                group_id=group,
                n_units=int(sum(members)),
                uptake_total=sum(takers),
                n_clusters=len(clusters),
                ref_uptake=0.0,
                cluster_uptake1=sum(takers),
                cluster_uptake2=sum(t * t for t in takers),
                ref_size=0.0,
                cluster_size1=sum(members),
                cluster_size2=sum(m * m for m in members),
                cluster_cross=sum(m * t for m, t in zip(members, takers, strict=True)),
            )
        )
    options = {
        "study_id": "frame",
        "cohort": "clicked",
        "window_days": None,
        "one_sided": False,
        "cluster": "store",
        "as_of": None,
        "arms": tuple(arms),
        **more,
    }
    return ComplianceSummary(**options)


@call(
    "estimator.estimate_compliance",
    "estimate_compliance on a design-level compliance summary at unit and cluster grain, and "
    "the summaries and arguments it refuses",
)
def estimator_estimate_compliance():
    design = encouragement()
    normal = Normal(mu=0.0, sigma=0.5)
    plain = unit_compliance((200, 20), (200, 110))
    stores = cluster_compliance(
        {
            C: [(10, 1), (12, 2), (8, 0), (11, 1), (9, 2)],
            E: [(10, 6), (12, 5), (8, 5), (11, 7), (9, 4)],
        }
    )

    def estimate(summary: Any, design_: Any = design, **options: Any) -> Any:
        return computed(lambda: estimate_compliance(summary, design_, **options))

    members: dict[str, Callable[[], Any]] = {
        "unit": lambda: estimate(plain),
        "unit_alpha_0.01": lambda: estimate(plain, alpha=0.01),
        "unit_prior": lambda: estimate(plain, prior=normal),
        "unit_not_requested": lambda: estimate(plain, compliance_requested=False),
        "unit_control_zero": lambda: estimate(unit_compliance((200, 0), (200, 110))),
        "unit_control_zero_prior": lambda: estimate(
            unit_compliance((200, 0), (200, 110)), prior=normal
        ),
        "unit_control_zero_all_take": lambda: estimate(unit_compliance((200, 0), (200, 200))),
        "unit_one_sided": lambda: estimate(
            unit_compliance((200, 0), (200, 110), one_sided=True), encouragement(one_sided=True)
        ),
        "unit_one_sided_violated": lambda: estimate(
            unit_compliance((200, 20), (200, 110), one_sided=True), encouragement(one_sided=True)
        ),
        "unit_weak": lambda: estimate(unit_compliance((200, 60), (200, 66))),
        "unit_reversed": lambda: estimate(unit_compliance((200, 110), (200, 20))),
        "unit_three_arms": lambda: estimate(
            ComplianceSummary(
                study_id="frame",
                cohort="clicked",
                window_days=None,
                one_sided=False,
                cluster=None,
                as_of=None,
                arms=(
                    ComplianceArm(group_id=C, n_units=200, uptake_total=20.0),
                    ComplianceArm(group_id=E, n_units=200, uptake_total=110.0),
                    ComplianceArm(group_id=B, n_units=150, uptake_total=60.0),
                ),
            )
        ),
        "cluster": lambda: estimate(stores),
        "cluster_alpha_0.01": lambda: estimate(stores, alpha=0.01),
        "cluster_prior": lambda: estimate(stores, prior=normal),
        "cluster_no_variance": lambda: estimate(
            cluster_compliance({C: [(10, 1)] * 4, E: [(10, 6)] * 4})
        ),
        "cluster_control_zero": lambda: estimate(
            cluster_compliance({C: [(10, 0), (12, 0), (8, 0)], E: [(10, 6), (12, 5), (8, 5)]})
        ),
        "cluster_one_per_arm": lambda: estimate(cluster_compliance({C: [(10, 1)], E: [(10, 6)]})),
        "cluster_forty": lambda: estimate(
            cluster_compliance(
                {
                    C: [(10 + i % 3, i % 3) for i in range(20)],
                    E: [(10 + i % 3, 4 + i % 4) for i in range(20)],
                }
            )
        ),
        "design_other_fact": lambda: estimate(plain, encouragement(uptake=UptakeSpec(fact="took"))),
        "design_other_window": lambda: estimate(
            plain, encouragement(uptake=UptakeSpec(fact="clicked", window_days=7))
        ),
        "design_one_sided": lambda: estimate(plain, encouragement(one_sided=True)),
        "design_other_control": lambda: estimate(plain, encouragement(control_group=E)),
        "control_arm_absent": lambda: estimate(
            ComplianceSummary(
                study_id="frame",
                cohort="clicked",
                window_days=None,
                one_sided=False,
                cluster=None,
                as_of=None,
                arms=(ComplianceArm(group_id=E, n_units=200, uptake_total=110.0),),
            )
        ),
        "summary_duplicate_arms": lambda: ComplianceSummary(
            study_id="frame",
            cohort="clicked",
            window_days=None,
            one_sided=False,
            cluster=None,
            as_of=None,
            arms=(
                ComplianceArm(group_id=C, n_units=200, uptake_total=20.0),
                ComplianceArm(group_id=C, n_units=200, uptake_total=20.0),
            ),
        ),
        "arm_uptake_above_units": lambda: ComplianceArm(group_id=C, n_units=10, uptake_total=11.0),
        "arm_no_units": lambda: ComplianceArm(group_id=C, n_units=0, uptake_total=0.0),
        "arm_partial_cluster_family": lambda: ComplianceArm(
            group_id=C, n_units=10, uptake_total=1.0, n_clusters=2, ref_uptake=0.0
        ),
    }
    return grid(members, lambda thunk: thunk())


@call(
    "estimator.suppressed_late_rows",
    "suppressed_late_rows: an unavailable row per method for each LATE cell that failed, with "
    "the failure's code and first-stage context",
)
def estimator_suppressed_late_rows():
    naive = Method.unadjusted(name="unadjusted")
    weak = moment_rows(WEAK, metrics=[ADJUSTED])
    mixed = moment_rows(unit_rows(n=600, arms=(C, E, B), uptake={C: 0.1, E: 0.6, B: 0.12}))

    def rows(summary: Any, methods: Any, **options: Any) -> Any:
        computation = estimate_encouragement(
            models(REVENUE), summary, encouragement(), methods=methods
        )
        return suppressed_late_rows(
            computation,
            methods=methods,
            method_roles=options.pop("method_roles", None),
            alternative=options.pop("alternative", "two-sided"),
            prior=options.pop("prior", None),
        )

    members: dict[str, Callable[[], Any]] = {
        "default_methods": lambda: rows(weak, None),
        "two_methods": lambda: rows(weak, [naive, CUPED]),
        "roles": lambda: rows(
            weak, [naive, CUPED], method_roles={"unadjusted": "sensitivity", "cuped": "decision"}
        ),
        "greater_with_prior": lambda: rows(
            weak, [naive], alternative="greater", prior=Normal(mu=0.0, sigma=0.1)
        ),
        "one_arm_weak": lambda: rows(mixed, None),
        "nothing_suppressed": lambda: rows(moment_rows(), None),
        "reversed": lambda: rows(moment_rows(REVERSED), None),
    }
    return grid(members, lambda thunk: thunk())


def checkpointed(
    plan: AnalysisPlan, specs: Sequence[MetricSpec], rows: Any = UNITS, design: Any = None
) -> tuple[Any, Any]:
    """A finalized checkpoint of a monitored one-row-per-unit reader and its runtime policy."""
    experiment, reader = bind(
        [{**row, "exposed_on": ENROLMENT_DAY} for row in rows],
        specs,
        design=monitored_design() if design is None else design,
        plan=plan,
        exposure_date="exposed_on",
        experiment_id="exp",
    )
    snapshot = capture_sequential(experiment, reader, finalized=True)
    return snapshot, compiled_decision_plan(experiment, reader).inference


@call(
    "estimator.sequential",
    "the estimators given a registered runtime policy: a finalized checkpoint of ITT and "
    "uptake is estimated; LATE, priors, clusters, shifted nulls, adjusted methods, a one-sided "
    "design and anything but the retained roster refuse",
)
def estimator_sequential():
    design = monitored_design()
    metric = models(REVENUE)
    normal = Normal(mu=0.0, sigma=0.1)
    both = ("itt", "compliance")
    uptake_plan = AnalysisPlan(
        inference=UPTAKE_ONLY, compliance=SequentialCompliancePolicy(alpha=0.05)
    )

    def joint() -> tuple[Any, Any]:
        return checkpointed(joint_plan(), [REVENUE])

    def estimate(summary: Any, inference: Any, design_: Any = design, **options: Any) -> Any:
        options.setdefault("estimands", both)
        metrics = options.pop("metrics", metric)
        return computed(
            lambda: estimate_encouragement(
                metrics, summary, design_, inference=inference, **options
            )
        )

    def on_joint(**options: Any) -> Any:
        snapshot, inference = joint()
        return estimate(snapshot, inference, **options)

    def uptake_compliance(control: int, treated: int, **more: Any) -> Any:
        _, inference = checkpointed(uptake_plan, [])
        summary = unit_compliance((200, control), (200, treated), window_days=1, **more)
        return computed(lambda: estimate_compliance(summary, design, inference=inference))

    members: dict[str, Callable[[], Any]] = {
        "policy": lambda: joint()[1],
        "uptake_only_policy": lambda: checkpointed(uptake_plan, [])[1],
        "itt_and_compliance": on_joint,
        "default_estimands": lambda: on_joint(estimands=ALL),
        "itt_only_of_joint_roster": lambda: on_joint(estimands=("itt",)),
        "late": lambda: on_joint(estimands=("late",)),
        "prior": lambda: on_joint(prior=normal),
        "cluster": lambda: on_joint(cluster="store"),
        "null_lift": lambda: on_joint(null_lift=-0.05),
        "null_lift_zero": lambda: on_joint(null_lift=0.0),
        "null_abs": lambda: on_joint(null_abs=0.5),
        "cuped_method": lambda: on_joint(methods=[CUPED]),
        "unadjusted_method": lambda: on_joint(methods=[Method.unadjusted(name="unadjusted")]),
        "methods_empty": lambda: on_joint(methods=[]),
        "alpha_other": lambda: on_joint(alpha=0.1),
        "alternative_other": lambda: on_joint(alternative="greater"),
        "other_control": lambda: on_joint(design_=monitored_design(control_group=E)),
        "one_sided": lambda: on_joint(design_=monitored_design(one_sided=True)),
        "other_metric": lambda: on_joint(metrics=models(LATENCY)),
        "moments_instead_of_checkpoint": lambda: estimate(moment_rows(), joint()[1]),
        "checkpoint_without_policy": lambda: computed(
            lambda: estimate_encouragement(metric, joint()[0], design, estimands=both)
        ),
        "uptake_only": lambda: (
            lambda bound: estimate(bound[0], bound[1], estimands=("compliance",), metrics=[])
        )(checkpointed(uptake_plan, [])),
        "uptake_only_asked_for_itt": lambda: (
            lambda bound: estimate(bound[0], bound[1], estimands=both, metrics=[])
        )(checkpointed(uptake_plan, [])),
        "compliance_summary": lambda: uptake_compliance(20, 110),
        "compliance_summary_control_zero": lambda: uptake_compliance(0, 110),
        "compliance_summary_cluster": lambda: computed(
            lambda: estimate_compliance(
                cluster_compliance(
                    {C: [(10, 1), (12, 2), (8, 0)], E: [(10, 6), (12, 5), (8, 5)]}, window_days=1
                ),
                design,
                inference=checkpointed(uptake_plan, [])[1],
            )
        ),
        "compliance_summary_prior_and_policy": lambda: computed(
            lambda: estimate_compliance(
                unit_compliance((200, 20), (200, 110), window_days=1),
                design,
                inference=checkpointed(uptake_plan, [])[1],
                prior=normal,
            )
        ),
    }
    return grid(members, lambda thunk: thunk())


# --------------------------------------------------------------------------------------
# directed.*: behaviours one call above sees thinly, or none reached; later lanes append here
# --------------------------------------------------------------------------------------


@call(
    "directed.estimator_cluster",
    "estimate_encouragement on clustered moments: the cluster-robust rows, a weak first stage "
    "noted on the compliance row, and the prior, CUPED and ratio refusals of a cluster",
)
def directed_estimator_cluster():
    def rows(per_arm: int = 25, metrics: Any = None, **options: Any) -> Any:
        return moment_rows(clustered(per_arm, **options), metrics, cluster="store")

    def estimate(summary: Any, metrics: Any = None, **options: Any) -> Any:
        declared_ = models(REVENUE) if metrics is None else metrics
        return computed(
            lambda: estimate_encouragement(
                declared_, summary, encouragement(), cluster="store", **options
            )
        )

    members: dict[str, Callable[[], Any]] = {
        "default": lambda: estimate(rows()),
        "small_clusters": lambda: estimate(rows(10)),
        "small_clusters_compliance": lambda: estimate(rows(10), estimands=("compliance",)),
        "weak": lambda: estimate(rows(uptake={C: 0.30, E: 0.33})),
        "reversed": lambda: estimate(rows(uptake={C: 0.6, E: 0.1})),
        "control_zero": lambda: estimate(rows(uptake={C: 0.0, E: 0.5})),
        "greater": lambda: estimate(rows(), alternative="greater"),
        "alpha_0.01": lambda: estimate(rows(), alpha=0.01),
        "prior": lambda: estimate(rows(), prior=Normal(mu=0.0, sigma=0.1)),
        "cuped": lambda: estimate(rows(), methods=[CUPED]),
        "ratio": lambda: estimate(rows(), metrics=models(PER_ORDER)),
        "ratio_and_mean": lambda: estimate(rows(), metrics=models(REVENUE, PER_ORDER)),
        "cluster_not_declared": lambda: computed(
            lambda: estimate_encouragement(models(REVENUE), rows(), encouragement())
        ),
        "cluster_declared_on_unit_moments": lambda: estimate(moment_rows()),
    }
    return grid(members, lambda thunk: thunk())


@call(
    "directed.estimator_compliance_notes",
    "estimate_encouragement asked for compliance and LATE together: a suppressed LATE is noted "
    "on each form of the compliance row; a vanishing alpha on the LATE interval",
)
def directed_estimator_compliance_notes():
    def fixed(control: int, treated: int) -> list[dict[str, Any]]:
        seen = {C: 0, E: 0}

        def take(_index: int, row: dict[str, Any]) -> None:
            seen[row["variant"]] += 1
            row["clicked"] = int(seen[row["variant"]] <= {C: control, E: treated}[row["variant"]])

        return moment_rows(changed(UNITS, take))

    def estimate(summary: Any, design: Any = None, **options: Any) -> Any:
        design = encouragement() if design is None else design
        return computed(lambda: estimate_encouragement(models(REVENUE), summary, design, **options))

    members: dict[str, Callable[[], Any]] = {
        "weak_relative": lambda: estimate(moment_rows(WEAK)),
        "weak_control_zero": lambda: estimate(fixed(0, 5)),
        "weak_control_zero_one_sided": lambda: estimate(fixed(0, 5), encouragement(one_sided=True)),
        "weak_relative_withheld": lambda: estimate(fixed(1, 6)),
        "reversed_relative_withheld": lambda: estimate(fixed(60, 0)),
        "strong_relative_withheld": lambda: estimate(fixed(1, 100)),
        "weak_compliance_only": lambda: estimate(moment_rows(WEAK), estimands=("compliance",)),
        "alpha_vanishing_late": lambda: estimate(moment_rows(), alpha=5e-324, estimands=("late",)),
        "alpha_vanishing_greater_late": lambda: estimate(
            moment_rows(), alpha=5e-324, alternative="greater", estimands=("late",)
        ),
        "compliance_prior_few_control_takers": lambda: computed(
            lambda: estimate_compliance(
                unit_compliance((200, 1), (200, 100)),
                encouragement(),
                prior=Normal(mu=0.0, sigma=0.5),
            )
        ),
        "compliance_one_unit_per_arm": lambda: computed(
            lambda: estimate_compliance(unit_compliance((1, 0), (1, 1)), encouragement())
        ),
        "compliance_two_units_per_arm": lambda: computed(
            lambda: estimate_compliance(unit_compliance((2, 1), (2, 1)), encouragement())
        ),
    }
    return grid(members, lambda thunk: thunk())


@call(
    "directed.sequential_views",
    "a registered plan read through other views: an as-of read without completed windows, "
    "completed windows with an unbounded uptake window, a breakout, and a prior given to run",
)
def directed_sequential_views():
    panel = monitoring_panel()
    look = LOOKS[2]
    both = {"estimands": ("itt", "compliance")}
    uptake_plan = AnalysisPlan(
        inference=UPTAKE_ONLY, compliance=SequentialCompliancePolicy(alpha=0.05)
    )
    unbounded = encouragement(allocation=ALLOCATION)

    def looked(plan: AnalysisPlan, metrics: Any = None, rows: Any = panel, **more: Any) -> Any:
        experiment, reader = monitoring_binding(rows, plan, metrics, **more)
        return experiment, reader, attempt(lambda: capture(look)(experiment, reader)["n_records"])

    def views(plan: AnalysisPlan, metrics: Any, readings: Mapping[str, Any], **more: Any) -> Any:
        experiment, reader, taken = looked(plan, metrics, **more)
        out: dict[str, Any] = {"capture": taken}
        for name, reading in readings.items():
            out[name] = read(experiment, reader, detail="rows", **reading)
        return out

    def combined(plan: AnalysisPlan, metrics: Any) -> Any:
        """One run declaring the whole window and the completed-window as-of view together."""
        experiment, reader, taken = looked(plan, metrics)
        experiment = experiment.with_views(COMPLETED)
        result = run(
            experiment, reader, views=(View.overall(), COMPLETED), estimands=("compliance",)
        )
        return scrub(
            {
                "capture": taken,
                "whole_window": describe(result.readout(View.overall())),
                "completed": describe(result.readout(COMPLETED)),
                "captures": norm(result.metadata.captures),
            }
        )

    members: dict[str, Callable[[], Any]] = {
        "joint": lambda: views(
            joint_plan(),
            None,
            {
                "asof_open": {"view": ASOF, **both},
                "asof_completed": {"view": COMPLETED, **both},
                "asof_completed_compliance": {"view": COMPLETED, "estimands": ("compliance",)},
                "asof_completed_default": {"view": COMPLETED},
                "daily_compliance": {"view": DAILY, "estimands": ("compliance",)},
                "run_prior": {"prior": Normal(mu=0.0, sigma=0.1), **both},
            },
        ),
        "uptake_only": lambda: views(
            uptake_plan,
            [],
            {
                "asof_open": {"view": ASOF, "estimands": ("compliance",)},
                "asof_completed": {"view": COMPLETED, "estimands": ("compliance",)},
                "whole_window": {"estimands": ("compliance",)},
            },
        ),
        "uptake_only_unbounded_window": lambda: views(
            uptake_plan,
            [],
            {
                "asof_completed": {"view": COMPLETED, "estimands": ("compliance",)},
                "whole_window": {"estimands": ("compliance",)},
            },
            design=unbounded,
        ),
        "joint_unbounded_metric": lambda: views(
            joint_plan(),
            [REVENUE],
            {"asof_completed": {"view": COMPLETED, **both}, "whole_window": both},
        ),
        "breakout_panel": lambda: views(
            joint_plan(), None, {"breakout": {"view": BY_COUNTRY}}, breakouts=["country"]
        ),
        "uptake_only_combined_views": lambda: combined(uptake_plan, []),
    }
    out = grid(members, lambda thunk: thunk())
    plan = joint_plan()
    declared_ = definitions(
        plan,
        design={"uptake": {"fact": "clicked", "window_days": 1}},
        experiment={"allocation": ALLOCATION, "breakouts": [{"property": "country"}]},
    )
    with warehouse(event_rows(UNITS)) as house:
        out["definitions"] = house.many(
            declared_,
            {
                "breakout": {"detail": "rows", "view": BY_COUNTRY},
                "asof_open": {"detail": "rows", "view": ASOF, **both},
                "asof_completed": {"detail": "rows", "view": COMPLETED, **both},
                "run_prior": {"detail": "rows", "prior": Normal(mu=0.0, sigma=0.1), **both},
            },
            before=capture(LOOK),
        )
    return out


def clustered_definitions(plan: AnalysisPlan, **more: Any) -> dict[str, Any]:
    options = dict(more)
    experiment = {"cluster": "store_id", **options.pop("experiment", {})}
    return definitions(plan, experiment=experiment, **options)


@call(
    "directed.cluster_definitions",
    "a cluster declared in warehouse definitions under the design: cluster-robust rows from "
    "definitions, an artifact and the moments they save; a ratio metric refuses",
)
def directed_cluster_definitions():
    rows = clustered(25)
    plan = AnalysisPlan(secondaries=("revenue",))
    ratio_plan = AnalysisPlan(secondaries=("rpo",))
    readings = {
        "default": {"detail": "rows"},
        "compliance": {"detail": "rows", "estimands": ("compliance",)},
        "itt": {"detail": "rows", "estimands": ("itt",)},
    }
    out: dict[str, Any] = {"summary": light(rows, [REVENUE], plan=plan, cluster="store")}
    with warehouse(event_rows(rows)) as house:
        declared_ = clustered_definitions(plan)
        out["definitions"] = house.many(declared_, readings)
        out["artifact"] = house.many(declared_, readings, artifact=True)
        out["ratio"] = house.many(
            clustered_definitions(ratio_plan, metrics=("rpo",)),
            {
                "default": {"detail": "rows"},
                "itt_compliance": {"detail": "rows", "estimands": ("itt", "compliance")},
                "compliance": {"detail": "rows", "estimands": ("compliance",)},
            },
        )
        out["asof"] = house.read(declared_, detail="rows", view=ASOF)
        try:
            experiment, reader = house.bind(declared_)
        except Exception as error:
            out["moments"] = {"bind": {"$raised": raised(error)}}
        else:
            with reader:
                out["moments"] = scrub(
                    read_moments(
                        experiment,
                        reader,
                        [REVENUE],
                        binding={"design": encouragement(), "plan": plan},
                        detail="rows",
                    ),
                    house.directory,
                )
    with warehouse(
        event_rows(changed(rows, lambda i, r: r.update(store=f"s{i % 20:02d}")))
    ) as house:
        out["labels_span_arms"] = house.read(clustered_definitions(plan), detail="rows")
    return out


@call(
    "directed.family_methods",
    "a BH family whose members carry a sensitivity method, and a CUPED covariate that cannot "
    "be used: the sensitivity ITT row joins the family without a discovery, the unusable "
    "method's cells are unavailable for the estimands asked",
)
def directed_family_methods():
    gaps = changed(UNITS, lambda i, r: r.update(pre_revenue=None) if i % 9 == 0 else None)
    beside = MetricSpec(name="revenue", type="mean", sensitivity_methods=(CUPED,))
    naive = Method.unadjusted(name="unadjusted")
    adjusted_first = MetricSpec(
        name="revenue", type="mean", decision_method=CUPED, sensitivity_methods=(naive,)
    )
    family = AnalysisPlan(secondaries=("revenue", "latency"), q=0.02)
    return {
        "sensitivity_in_family": analyze(UNITS, [beside, LATENCY], plan=family),
        "cuped_decision_in_family": light(UNITS, [adjusted_first, LATENCY], plan=family),
        "sensitivity_in_family_itt_only": light(
            UNITS, [beside, LATENCY], plan=family, reading={"estimands": ("itt",)}
        ),
        "covariate_null_itt_compliance": light(
            gaps, [beside], reading={"estimands": ("itt", "compliance")}
        ),
        "covariate_null_late": light(gaps, [beside], reading={"estimands": ("late",)}),
        "covariate_null_compliance": light(gaps, [beside], reading={"estimands": ("compliance",)}),
        "covariate_null_in_family": light(gaps, [beside, LATENCY], plan=family),
        "covariate_null_decision_in_family": light(gaps, [ADJUSTED, LATENCY], plan=family),
        "covariate_null_three_arms": light(
            changed(
                unit_rows(n=600, arms=(C, E, B)),
                lambda i, r: r.update(pre_revenue=None) if i % 9 == 0 else None,
            ),
            [beside],
        ),
    }


@call(
    "directed.segment_arms",
    "segments that lack an arm: a segment only encouraged units fall in, one only control "
    "units fall in, and a segment missing one of two encouraged arms",
)
def directed_segment_arms():
    def moved(arm: str, label: str, rows: Any = UNITS) -> Any:
        return changed(
            rows, lambda i, r: r.update(country=label) if r["variant"] == arm and i < 60 else None
        )

    def by_segment(rows: Any, metrics: Any = None, **more: Any) -> Any:
        return light(
            rows,
            [REVENUE] if metrics is None else metrics,
            breakouts=["country"],
            reading={"view": BY_COUNTRY},
            **more,
        )

    def unobserved(arm: str, label: str) -> Any:
        """No unit of the arm has a revenue value in the segment."""
        return changed(
            UNITS,
            lambda i, r: (
                r.update(revenue=None) if r["variant"] == arm and r["country"] == label else None
            ),
        )

    three = unit_rows(n=600, arms=(C, E, B))
    return {
        "only_encouraged": by_segment(moved(E, "ZZ")),
        "only_control": by_segment(moved(C, "ZZ")),
        "only_encouraged_two_methods": by_segment(
            moved(E, "ZZ"), [MetricSpec(name="revenue", type="mean", sensitivity_methods=(CUPED,))]
        ),
        "only_encouraged_conversion": by_segment(moved(E, "ZZ"), [CONVERTED, REVENUE]),
        "one_of_two_encouraged_arms": by_segment(moved(B, "ZZ", three)),
        "encouraged_unobserved_in_segment": by_segment(
            unobserved(E, "GB"), [MetricSpec(name="revenue", type="mean", missing="skip")]
        ),
        "control_unobserved_in_segment": by_segment(
            unobserved(C, "GB"), [MetricSpec(name="revenue", type="mean", missing="skip")]
        ),
        "encouraged_unobserved_two_methods": by_segment(
            unobserved(E, "GB"),
            [
                MetricSpec(
                    name="revenue", type="mean", missing="skip", sensitivity_methods=(CUPED,)
                ),
                LATENCY,
            ],
        ),
        "encouraged_unobserved_without_exclusion": by_segment(
            unobserved(E, "GB"),
            [MetricSpec(name="revenue", type="mean", missing="skip")],
            design=encouragement(exclusion_restriction=None),
        ),
        "only_encouraged_panel": light(
            changed(
                staggered(UNITS),
                lambda i, r: r.update(country="ZZ") if r["variant"] == E and i < 180 else None,
            ),
            [REVENUE],
            breakouts=["country"],
            reading={"view": BY_COUNTRY},
            **FOLLOWED,
        ),
    }


@call(
    "directed.gate_edges",
    "the edges of the first-stage gate on the other routes that apply it: clustered, "
    "CUPED-adjusted, conversion, as-of and reversed; z equal to the gate, the next float on "
    "each side, and the near-gate caveat's edge",
)
def directed_gate_edges():
    modest = unit_rows(uptake={C: 0.30, E: 0.45})
    backwards = unit_rows(uptake={C: 0.45, E: 0.30})

    def edges(rows: Any, metrics: Any, **more: Any) -> Any:
        clustering = {k: v for k, v in more.items() if k == "cluster"}
        z = first_stage_z(rows, **clustering)
        size = abs(z)
        gates = {
            "equal": size,
            "above": math.nextafter(size, math.inf),
            "below": math.nextafter(size, 0.0),
            "one_below": size - 1.0,
            "over_one_below": math.nextafter(size - 1.0, math.inf),
        }
        return {
            "z": z,
            **grid(
                gates,
                lambda g: light(rows, metrics, design=encouragement(min_first_stage_z=g), **more),
            ),
        }

    def asof(rows: Any) -> Any:
        size = abs(first_stage_z(rows))
        return grid(
            {"equal": size, "above": math.nextafter(size, math.inf)},
            lambda g: light(
                staggered(rows),
                [REVENUE],
                design=encouragement(min_first_stage_z=g),
                reading={"view": ASOF, "estimands": ("late",)},
                **FOLLOWED,
            ),
        )

    members: dict[str, Callable[[], Any]] = {
        "clustered": lambda: edges(modest, [REVENUE], cluster="store"),
        "clustered_reversed": lambda: edges(backwards, [REVENUE], cluster="store"),
        "cuped": lambda: edges(modest, [ADJUSTED]),
        "conversion": lambda: edges(modest, [CONVERTED]),
        "conversion_reversed": lambda: edges(backwards, [CONVERTED]),
        "asof": lambda: asof(modest),
        "asof_reversed": lambda: asof(backwards),
    }
    return grid(members, lambda thunk: thunk())


@call(
    "directed.refusals_other_routes",
    "refusals one call above sees, reached another way: sequential margins and CUPED on a "
    "panel, as-of limits of a sequential plan from definitions, as-of retention, a clustered "
    "ratio from an artifact, saved CUPED moments without the covariate-uptake cross moment",
)
def directed_refusals_other_routes():
    margin_plan = joint_plan(guardrails=(ExperimentMetric(metric="latency", margin=0.05),))
    windowed = [
        MetricSpec(name="revenue", type="mean", window_days=2),
        MetricSpec(name="latency", type="mean", window_days=2, preferred_direction="decrease"),
    ]
    both = {"detail": "rows", "estimands": ("itt", "compliance")}
    panel = changed(
        monitoring_panel(), lambda i, r: r.update(latency=100.0 + i % 7, pre_revenue=1.0 * (i // 3))
    )

    def moments_without_cross() -> Any:
        saved = saved_moments(*bind(UNITS, [ADJUSTED]))
        edited = [{**row, "cxd": None} for row in saved]
        return {
            name: read(
                *from_moments(edited, metrics=[ADJUSTED], design=encouragement()),
                detail="rows",
                **options,
            )
            for name, options in {
                "default": {},
                "itt_compliance": {"estimands": ("itt", "compliance")},
            }.items()
        }

    members: dict[str, Callable[[], Any]] = {
        "sequential_margin_panel": lambda: (
            monitoring_binding(panel, margin_plan, windowed) and "accepted"
        ),
        "sequential_cuped_panel": lambda: (
            monitoring_binding(
                panel,
                joint_plan(),
                [MetricSpec(name="revenue", type="mean", window_days=2, decision_method=CUPED)],
            )
            and "accepted"
        ),
        "moments_without_cross_moment": moments_without_cross,
    }
    out = grid(members, lambda thunk: thunk())
    with warehouse(event_rows(clustered(25))) as house:
        out["artifact_cluster_ratio"] = house.many(
            clustered_definitions(AnalysisPlan(secondaries=("rpo",)), metrics=("rpo",)),
            {"itt_compliance": both},
            artifact=True,
        )
    with warehouse(event_rows(UNITS)) as house:
        out["definitions_sequential_unbounded_uptake"] = house.many(
            definitions(joint_plan(), experiment={"allocation": ALLOCATION}),
            {
                "asof_completed": {"view": COMPLETED, **both},
                "asof_open": {"view": ASOF, **both},
            },
            before=capture(LOOK),
        )
        out["definitions_sequential_margin"] = house.many(
            definitions(
                margin_plan,
                metrics=("revenue", "latency"),
                design={"uptake": {"fact": "clicked", "window_days": 1}},
                experiment={"allocation": ALLOCATION},
            ),
            {"itt_compliance": both},
        )
        out["definitions_retention_asof"] = house.many(
            retention_catalog(),
            {
                "itt": {"detail": "rows", "view": ASOF, "estimands": ("itt",)},
                "compliance": {"detail": "rows", "view": ASOF, "estimands": ("compliance",)},
            },
        )
    return out


# --------------------------------------------------------------------------------------
# directed.*, appended by the method lane: rules of the method note no call above reaches
# --------------------------------------------------------------------------------------


def retention_beside_uptake(plan: AnalysisPlan) -> dict[str, Any]:
    """Definitions whose only outcome is a retention metric without an upper day."""
    return definitions(
        plan,
        metrics=("retained",),
        design={"uptake": {"fact": "clicked", "window_days": 1}},
        experiment={"allocation": ALLOCATION, "end": "2026-01-03", "observation_end": "2026-01-04"},
    )


def uptake_registration(declared_: Mapping[str, Any]) -> SequentialRegistration:
    """An explicit registration of uptake alone over the definitions' whole metric catalog."""
    from increment.semantics.models import Definitions
    from increment.sequential_source import native_observation_mapping

    prior = PredictivePrior(kind="beta", a=1, b=1)
    defs = Definitions.model_validate(declared_)
    return SequentialRegistration(
        source_id="exp",
        control_group=C,
        committed_before_data=True,
        definitions_id=sequential_definition_id(
            list(defs.metrics),
            monitored_design(),
            source_mapping=native_observation_mapping(defs, defs.experiments[0]),
        ),
        reveal=JointReveal(
            filtration_id="finalized-units",
            independent_unit_vectors=True,
            simultaneous_metrics=True,
            outcome_independent_order=True,
            immutable_finalized_outcomes=True,
            longest_window_days=1,
        ),
        models=(
            SequentialModel(
                metric="uptake",
                observable="uptake",
                law="bernoulli",
                control_prior=prior,
                treatment_prior=prior,
                positive_population_control=True,
            ),
        ),
        roster=(SequentialCell(metric="uptake", group_id=E, estimand="compliance"),),
    )


@call(
    "directed.retention_registered",
    "uptake monitored beside an unbounded retention metric under an explicit registration of "
    "uptake alone: definitions, an artifact and moments serve compliance and refuse ITT",
)
def directed_retention_registered():
    roles = {"secondaries": ("retained",)}
    registration = uptake_registration(retention_beside_uptake(AnalysisPlan(**roles)))
    plan = AnalysisPlan(
        **roles,
        inference=increment.InferenceSpec(kind="always_valid", registration=registration),
        compliance=SequentialCompliancePolicy(alpha=registration.roster[0].alpha),
    )
    declared_ = retention_beside_uptake(plan)
    readings: dict[str, dict[str, Any]] = {
        "compliance": {"detail": "rows", "estimands": ("compliance",)},
        "itt": {"detail": "rows", "estimands": ("itt",)},
        "asof_compliance": {"detail": "rows", "view": COMPLETED, "estimands": ("compliance",)},
        "asof_itt": {"detail": "rows", "view": COMPLETED, "estimands": ("itt",)},
        "asof_itt_open": {"detail": "rows", "view": ASOF, "estimands": ("itt",)},
    }
    retained = MetricSpec(name="retained", type="retention", threshold_days=1)
    out: dict[str, Any] = {}
    with warehouse(event_rows(UNITS)) as house:
        out["definitions"] = house.many(declared_, readings, before=capture(LOOK))
        out["artifact"] = house.many(declared_, readings, artifact=True, before=capture(LOOK))
        experiment, reader = house.bind(declared_)
        with reader:
            moments = {"capture": attempt(lambda: capture(LOOK)(experiment, reader))}
            replayed = replay(experiment, reader, [retained], design=monitored_design())
            for name, reading in readings.items():
                moments[name] = read(*replayed, **reading)
        out["moments"] = scrub(moments, house.directory)
    return out


def earlier_purchases(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The event log with a purchase of ``pre_revenue`` two days before each unit enrolled; one
    unit in ten has none."""
    events = event_rows(rows)
    for index, row in enumerate(rows):
        if index % 10 == 9:
            continue
        events.append(
            {
                "experiment_id": None,
                "user_id": row["user_id"],
                "group_id": None,
                "ts": ENROLLED_AT - timedelta(hours=48),
                "event": "purchase",
                "value": float(row["pre_revenue"]),
                "country": row["country"],
                "store_id": row["store"],
            }
        )
    return events


@call(
    "directed.cuped_warehouse",
    "a CUPED-adjusted LATE from definitions and an artifact, on each unit's total before "
    "exposure (n_pre_periods), by view; the moments they save; without n_pre_periods",
)
def directed_cuped_warehouse():
    adjusted = ExperimentMetric(
        metric="revenue", decision_method={"name": "cuped", "variance_reduction": "cuped"}
    )
    more = {"n_pre_periods": 7, "breakouts": [{"property": "country"}]}
    in_plan = definitions(AnalysisPlan(secondaries=(adjusted,)), experiment=more)
    plain = AnalysisPlan(secondaries=("revenue",))
    cuped = Method.cuped()
    readings: dict[str, dict[str, Any]] = {
        "whole_window": {"detail": "rows"},
        "asof": {"detail": "rows", "view": ASOF},
        "by_country": {"detail": "rows", "view": BY_COUNTRY},
    }
    on_run: dict[str, dict[str, Any]] = {
        "decision": {"detail": "rows", "decision_method": cuped},
        "sensitivity": {"detail": "rows", "sensitivity_methods": (cuped,)},
        "asof": {"detail": "rows", "view": ASOF, "decision_method": cuped},
        "asof_sensitivity": {"detail": "rows", "view": ASOF, "sensitivity_methods": (cuped,)},
    }
    out: dict[str, Any] = {}
    with warehouse(earlier_purchases(UNITS)) as house:
        out["definitions"] = house.many(in_plan, readings)
        out["artifact"] = house.many(in_plan, readings, artifact=True)
        asked = definitions(plain, experiment={"n_pre_periods": 7})
        out["definitions_asked_on_run"] = house.many(asked, on_run)
        out["artifact_asked_on_run"] = house.many(asked, on_run, artifact=True)
        out["no_pre_periods"] = house.many(definitions(plain), on_run)
        experiment, reader = house.bind(in_plan)
        with reader:
            moments = read_moments(
                experiment,
                reader,
                [REVENUE],
                binding={"design": encouragement(), "plan": plain},
                detail="rows",
                decision_method=cuped,
            )
        out["moments"] = scrub(moments, house.directory)
    return out


@call(
    "directed.cluster_family_one_sided",
    "clustered secondaries under a one-sided plan: a selected LATE keeps its tested end, cut at "
    "the family's whole level where an unclustered one is cut at half of it",
)
def directed_cluster_family_one_sided():
    rows = clustered(25)
    lower = [REVENUE, MetricSpec(name="latency", type="mean")]
    return {
        side: {
            grain: light(
                rows,
                lower,
                plan=AnalysisPlan(secondaries=("revenue", "latency"), alternative=side, q=q),
                **options,
            )
            for grain, options, q in (
                ("clustered", {"cluster": "store"}, 0.1),
                ("clustered_small_q", {"cluster": "store"}, 0.02),
                ("units", {}, 0.1),
            )
        }
        for side in ("greater", "less")
    }


@call(
    "directed.breakout_policy",
    "a segment read ignores the plan's side and its split over arms: ITT and LATE stay "
    "two-sided at the plan's alpha; a prior reaches the segment's uptake row too",
)
def directed_breakout_policy():
    by_country = {"breakouts": ["country"], "reading": {"view": BY_COUNTRY}}
    three = unit_rows(n=600, arms=(C, E, B))
    primary = {"primary": "revenue"}
    prior = MetricSpec(name="revenue", type="mean", prior=Normal(mu=0.0, sigma=0.5))
    return {
        "greater": light(
            UNITS, [REVENUE], plan=AnalysisPlan(**primary, alternative="greater"), **by_country
        ),
        "alpha": light(UNITS, [REVENUE], plan=AnalysisPlan(**primary, alpha=0.01), **by_country),
        "three_arms": light(three, [REVENUE], plan=AnalysisPlan(**primary), **by_country),
        "prior": light(UNITS, [prior], **by_country),
        "corrected": attempt(
            lambda: light(
                UNITS,
                [REVENUE],
                plan=AnalysisPlan(
                    secondaries=("revenue",),
                    view_multiplicity=increment.MultiplicitySpec(correction="bh"),
                ),
                **by_country,
            )
        ),
        "correction_none": light(
            UNITS,
            [REVENUE],
            plan=AnalysisPlan(
                secondaries=("revenue",),
                view_multiplicity=increment.MultiplicitySpec(correction="none"),
            ),
            **by_country,
        ),
    }


@call(
    "directed.asof_policy",
    "as-of reads by role: a primary splits its alpha over the arms seen by that day, a one-sided "
    "plan moves ITT and LATE and not uptake, secondaries are not selected",
)
def directed_asof_policy():
    panel = staggered(unit_rows(n=360, arms=(C, E, B)), days=2, cohorts=2)
    two = [REVENUE, CONVERTED]
    asof = {"reading": {"view": ASOF}, **FOLLOWED}
    return {
        "primary_three_arms": light(panel, [REVENUE], plan=AnalysisPlan(primary="revenue"), **asof),
        "greater": light(
            panel, [REVENUE], plan=AnalysisPlan(primary="revenue", alternative="greater"), **asof
        ),
        "secondaries": light(
            panel, two, plan=AnalysisPlan(secondaries=("revenue", "converted")), **asof
        ),
    }


@call(
    "directed.which_refusal_wins",
    "requests with two faults, read once each: the refusal that is raised",
)
def directed_which_refusal_wins():
    open_design = encouragement(exclusion_restriction=None)
    guarded = AnalysisPlan(
        primary="revenue", guardrails=(ExperimentMetric(metric="latency", margin=0.05),)
    )
    stores = clustered(25)
    one_sided = encouragement(one_sided=True)
    by_country = {"breakouts": ["country"], "reading": {"view": BY_COUNTRY}}

    def reading(**options: Any) -> dict[str, Any]:
        return {"reading": options}

    return {
        "exclusion_and_unknown_estimand": light(
            UNITS, [REVENUE], design=open_design, **reading(estimands=("late", "ate"))
        ),
        "exclusion_and_value_scale": light(
            UNITS, [REVENUE], design=open_design, **reading(value_scale={"revenue": "absolute"})
        ),
        "value_scale_and_unknown_estimand": light(
            UNITS, [REVENUE], **reading(value_scale={"revenue": "absolute"}, estimands=("ate",))
        ),
        "exclusion_and_no_outcome": light(
            UNITS, [], design=open_design, **reading(estimands=("late", "compliance"))
        ),
        "margin_and_exclusion": light(
            UNITS,
            [REVENUE, LATENCY],
            design=open_design,
            plan=guarded,
            **reading(estimands=("late",)),
        ),
        "one_sided_and_ratio_late": light(UNITS, [PER_ORDER], design=one_sided),
        "one_sided_and_ratio_late_without_compliance": light(
            UNITS, [PER_ORDER], design=one_sided, **reading(estimands=("itt", "late"))
        ),
        "weak_and_ratio_late": light(WEAK, [PER_ORDER]),
        "ratio_late_after_a_mean": light(UNITS, [REVENUE, PER_ORDER]),
        "clustered_ratio_and_exclusion": light(
            stores, [PER_ORDER], design=open_design, cluster="store"
        ),
        "clustered_cuped_and_ratio": light(stores, [ADJUSTED, PER_ORDER], cluster="store"),
        "breakout_exclusion_and_correction": attempt(
            lambda: light(
                UNITS,
                [REVENUE],
                design=open_design,
                plan=AnalysisPlan(
                    secondaries=("revenue",),
                    view_multiplicity=increment.MultiplicitySpec(correction="bh"),
                ),
                **by_country,
            )
        ),
        "no_treatment_and_control_uptake": light(
            [row for row in UNITS if row["variant"] == C], [REVENUE], design=one_sided
        ),
    }


@call(
    "directed.compliance_state",
    "the design-level uptake summary built by hand and read from its saved form: every "
    "inconsistency it refuses, and the as-of labels it keeps",
)
def directed_compliance_state():
    family = {
        "n_clusters": 4,
        "ref_uptake": 2.0,
        "cluster_uptake1": 0.0,
        "cluster_uptake2": 2.0,
        "ref_size": 5.0,
        "cluster_size1": 0.0,
        "cluster_size2": 2.0,
        "cluster_cross": 1.0,
    }

    def arm(group: str = C, **more: Any) -> ComplianceArm:
        return ComplianceArm(**{"group_id": group, "n_units": 20, "uptake_total": 8.0, **more})

    def summary(**more: Any) -> ComplianceSummary:
        fields: dict[str, Any] = {
            "study_id": "s",
            "cohort": "clicked",
            "window_days": 1,
            "one_sided": False,
            "cluster": None,
            "as_of": None,
            "arms": (arm(E), arm(C)),
        }
        return ComplianceSummary(**{**fields, **more})

    def saved(**more: Any) -> Any:
        payload = {**summary().to_wire(), **more}
        return ComplianceSummary.from_wire(payload, study_id="s")

    arms: dict[str, dict[str, Any]] = {
        "clustered": family,
        "family_without_count": {**family, "n_clusters": None},
        "count_without_family": {"n_clusters": 4},
        "no_clusters": {**family, "n_clusters": 0},
        "more_clusters_than_units": {**family, "n_clusters": 21},
        "not_finite": {**family, "cluster_cross": math.inf},
        "totals_disagree": {**family, "ref_uptake": 2.5},
        "sizes_disagree": {**family, "cluster_size1": 1.0},
        "negative_square_sum": {**family, "cluster_uptake2": -1.0},
        "cross_beyond_bound": {**family, "cluster_cross": 2.5},
        "empty_label": {"group": ""},
        "boolean_units": {"n_units": True},
        "uptake_nan": {"uptake_total": math.nan},
    }
    summaries: dict[str, Callable[[], Any]] = {
        "arms_sorted": lambda: summary().to_wire(),
        "clustered_arm_undeclared": lambda: summary(arms=(arm(C, **family),)),
        "cluster_declared_unit_arm": lambda: summary(cluster="store"),
        "empty_study": lambda: summary(study_id=""),
        "one_sided_text": lambda: summary(one_sided="no"),
        "window_zero": lambda: summary(window_days=0),
        "cluster_empty": lambda: summary(cluster=""),
        "as_of_list": lambda: summary(as_of=[1]),
        "cutoff_naive": lambda: summary(observation_cutoff=datetime(2026, 1, 4)),
        "arms_not_arms": lambda: summary(arms=({"group_id": C},)),
        "as_of_date": lambda: summary(as_of=date(2026, 1, 2)).to_wire(),
        "as_of_datetime": lambda: summary(as_of=datetime(2026, 1, 2, 3)).to_wire(),
        "as_of_text": lambda: summary(as_of="day 2").to_wire(),
        "as_of_number": lambda: summary(as_of=2).to_wire(),
        "saved_as_is": lambda: saved().to_wire(),
        "saved_version_2": lambda: saved(version=2),
        "saved_extra_field": lambda: saved(extra=1),
        "saved_other_study": lambda: saved(study_id="other"),
        "saved_arms_text": lambda: saved(arms="none"),
        "saved_as_of_tag": lambda: saved(as_of={"day": "x"}),
        "saved_as_of_text": lambda: saved(as_of="not a date"),
        "saved_cutoff": lambda: saved(observation_cutoff="2026-01-04T00:00:00+00:00").to_wire(),
    }
    return {
        "arm": grid(arms, lambda more: arm(**more).to_wire()),
        "summary": grid(summaries, lambda thunk: thunk()),
    }


@call(
    "directed.arm_order",
    "three arms whose first units appear in the reverse of the labels' order: the row order of "
    "each view, and of segments",
)
def directed_arm_order():
    rows = unit_rows(n=360, arms=(B, E, C))
    two_methods = MetricSpec(
        name="revenue",
        type="mean",
        decision_method=Method.unadjusted(name="unadjusted"),
        sensitivity_methods=(CUPED,),
    )
    panel = staggered(rows, days=2, cohorts=2)
    return {
        "whole_window": light(rows, [two_methods, LATENCY]),
        "clustered": light(rows, [REVENUE], cluster="store"),
        "by_country": light(
            rows, [two_methods], breakouts=["country"], reading={"view": BY_COUNTRY}
        ),
        "asof": light(panel, [REVENUE], reading={"view": ASOF}, **FOLLOWED),
        "daily_uptake": light(
            panel, [REVENUE], reading={"view": DAILY, "estimands": ("compliance",)}, **FOLLOWED
        ),
    }


@call(
    "directed.frame_without_rows",
    "a frame with every column and no rows: one row per unit, uptake alone, and a panel "
    "(refusal.columns' no_rows has no columns either)",
)
def directed_frame_without_rows():
    units, panel = table(UNITS).head(0), table(staggered(UNITS)).head(0)
    return {
        "summary": light(units, [REVENUE]),
        "summary_uptake_only": light(units, [], reading={"estimands": ("compliance",)}),
        "summary_other_control": light(
            units, [REVENUE], design=encouragement(control_group="holdout")
        ),
        "panel": light(panel, [REVENUE], **FOLLOWED),
    }


@call(
    "directed.asof_ratio",
    "a ratio on a panel that carries its denominator, as of each day: ITT with uptake is served, "
    "the default request, which includes LATE, is not unless the first stage is weak",
)
def directed_asof_ratio():
    def panel(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        orders = {row["user_id"]: row["orders"] for row in rows}
        return changed(
            staggered(rows),
            lambda i, r: r.update(
                orders=orders[r["user_id"]] if r["day"] == r["exposed_on"] else 0.0
            ),
        )

    pair = ("itt", "compliance")
    return {
        "itt_compliance": light(
            panel(UNITS), [PER_ORDER], reading={"view": ASOF, "estimands": pair}, **FOLLOWED
        ),
        "default": light(panel(UNITS), [PER_ORDER], reading={"view": ASOF}, **FOLLOWED),
        "default_weak": light(panel(WEAK), [PER_ORDER], reading={"view": ASOF}, **FOLLOWED),
        "whole_window_itt_compliance": light(
            panel(UNITS), [PER_ORDER], reading={"estimands": pair}, **FOLLOWED
        ),
    }


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
