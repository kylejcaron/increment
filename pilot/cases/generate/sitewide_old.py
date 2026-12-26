"""Numeric snapshot of the public behaviour of sitewide impact in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as
``pilot/cases/sitewide_old.json.xz``; a path ending in ``.xz`` is written and read
compressed. Each immediately-called lambda in a loop is marked for the linter. Recording,
comparing and the command line are shared with the other reference scripts: ``_record.py``
beside this file.

    python sitewide_old.py write <path.json>      record every call's public output
    python sitewide_old.py compare <path>         recompute and print every difference; exit 1 if any
    python sitewide_old.py list                   print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

Scope: ``increment.estimators.sitewide(experiment, reader, metric)`` on its two supported
entry points (warehouse definitions and an adopted unit-day artifact, both on an in-memory
DuckDB database), its refusals on the other entry points, and the data-only kernels of
``increment.estimation.sitewide`` that ``docs/api.md`` names. Only modules and names
without a leading underscore are imported: ``increment``, ``increment.artifacts``,
``increment.estimators``, ``increment.workflows``, ``increment.estimation.sitewide`` and
``increment.estimation.armstats``. Inputs are literal or seeded; every definitions
directory lives in a temporary directory; nothing touches the network or a clock.

Three things are reshaped before recording. An adopted artifact's ``snapshot_id`` names a
random artifact and generation, so it is recorded as ``<artifact>:<generation>`` once its
shape is checked, and the calls that pair two readings record whether the ids are equal. A
refusal to bind definitions belongs to the definitions unit and carries the temporary
directory, so only its class and code are kept. And every DuckDB connection runs on one
thread: on the default thread count today's last digits change from run to run.

Each sitewide call is recorded with the coded warnings it emitted (``warned``) beside its
result; the call's own ``warnings`` list is their union with what binding emitted.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import random
import re
import sys
import warnings
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import ibis
import pandas as pd
import polars as pl
import pyarrow as pa

from increment import (
    AnalysisPlan,
    MetricSpec,
    Randomized,
    from_definitions,
    from_frame,
    from_moments,
    from_switchback_frame,
    from_unit_day_artifact,
)
from increment.artifacts import (
    SourceSnapshotEvidence,
    WarehouseArtifactStore,
    artifact_context,
    publish_unit_day_artifact,
    unit_day_artifact_extension_catalog,
)
from increment.estimation.armstats import ArmStats
from increment.estimation.sitewide import (
    SitewideContrast,
    SitewideRatioContrast,
    sitewide_impact,
    sitewide_impact_ratio,
)
from increment.estimators import (
    IncrementWarning,
    IndependentBernoulliOrder,
    SwitchbackAssignment,
    SwitchbackWindow,
    sitewide,
)
from increment.workflows import export_moments

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()


# --------------------------------------------------------------------------------------
# Inputs: seeded units, their event rows, and warehouse definitions over one event table
# --------------------------------------------------------------------------------------

START = dt.datetime(2025, 3, 1, 9)
UTC = dt.UTC
ALL_KINDS = ("site_volume", "trigger_population", "assignment_counts", "cluster_identity")
EVEN = {"control": 0.5, "treatment": 0.5}

MEAN: dict[str, Any] = {
    "name": "revenue",
    "type": "mean",
    "entity": "user_id",
    "fact": "revenue",
    "aggregation": "sum",
}
RATIO: dict[str, Any] = {
    "name": "revenue_per_session",
    "type": "ratio",
    "entity": "user_id",
    "numerator": {"fact": "revenue", "aggregation": "sum"},
    "denominator": {"fact": "sessions", "aggregation": "sum"},
}
FACTS: tuple[dict[str, Any], ...] = (
    {"name": "enrolled", "column": None},
    {"name": "saw_surface", "column": None},
    {"name": "revenue", "column": "value"},
    {"name": "sessions", "column": "value"},
)
COLUMNS: dict[str, pa.DataType] = {
    "ts": pa.timestamp("us"),
    "user_id": pa.string(),
    "event": pa.string(),
    "value": pa.float64(),
    "experiment_id": pa.string(),
    "group_id": pa.string(),
    "store_id": pa.string(),
}
BOTH = {"mean": ("revenue", {}), "ratio": ("revenue_per_session", {})}
POPULATIONS = {
    "assigned": ("revenue", {}),
    "triggered": ("revenue", {"population": "triggered"}),
}
EVERY = {
    "mean.assigned": ("revenue", {}),
    "mean.triggered": ("revenue", {"population": "triggered"}),
    "ratio.assigned": ("revenue_per_session", {}),
    "ratio.triggered": ("revenue_per_session", {"population": "triggered"}),
}


def cohort(
    seed: int = 11,
    per_arm: int | Mapping[str, int] = 30,
    arms: Sequence[str] = ("control", "treatment"),
    lift: Mapping[str, float] | None = None,
    stores: int | Mapping[str, int] = 0,
    never_trigger_every: int = 0,
    buy_rate: float = 0.7,
) -> list[dict[str, Any]]:
    """Seeded units: an arm, an enrollment day, up to two purchases and one to three sessions.

    ``stores`` clusters per arm are filled round-robin; with ``never_trigger_every=k`` every
    k-th unit of an arm never sees the trigger surface, the others see it half an hour in.
    """
    rng = random.Random(seed)
    lift = {"treatment": 4.0} if lift is None else lift
    units: list[dict[str, Any]] = []
    for a, arm in enumerate(arms):
        count = per_arm if isinstance(per_arm, int) else per_arm[arm]
        k = stores if isinstance(stores, int) else stores[arm]
        for i in range(count):
            revenue = [
                (2 + 20 * visit, round(rng.uniform(5.0, 25.0) + lift.get(arm, 0.0), 2))
                for visit in range(2)
                if rng.random() < buy_rate
            ]
            sessions = [(1 + 6 * n, float(rng.randint(1, 3))) for n in range(rng.randint(1, 3))]
            units.append(
                {
                    "user": f"u{a}_{i:03d}",
                    "arm": arm,
                    "store": f"s_{arm}_{i % k:02d}" if k else None,
                    "day": len(units) % 8,
                    "trigger": None
                    if never_trigger_every and i % never_trigger_every == 0
                    else 0.5,
                    "revenue": revenue,
                    "sessions": sessions,
                }
            )
    return units


def flat(units: list[dict[str, Any]], revenue: Callable[[int, dict[str, Any]], Any]) -> list[dict]:
    """The same units with exactly one purchase each, of ``revenue(index, unit)``."""
    for index, unit in enumerate(units):
        unit["revenue"] = [(2, revenue(index, unit))]
    return units


def event(
    ts: dt.datetime,
    user: str,
    name: str,
    value: Any = None,
    group: str | None = None,
    store: str | None = None,
    experiment: str = "exp",
) -> dict[str, Any]:
    return {
        "ts": ts,
        "user_id": user,
        "event": name,
        "value": value,
        "experiment_id": experiment if group is not None else None,
        "group_id": group,
        "store_id": store,
    }


def background(seed: int = 5, n: int = 10) -> list[dict[str, Any]]:
    """Purchases and sessions of users who never enrolled: site volume, not arm outcomes."""
    rng = random.Random(seed)
    rows = []
    for d in range(n):
        ts = START + dt.timedelta(days=d % 10, hours=3)
        rows.append(event(ts, f"bg{d:03d}", "revenue", round(rng.uniform(5.0, 25.0), 2)))
        rows.append(event(ts, f"bg{d:03d}", "sessions", 1.0))
    return rows


def event_rows(
    units: Sequence[Mapping[str, Any]],
    extra: Sequence[Mapping[str, Any]] = (),
    *,
    trigger: bool = False,
) -> list[dict[str, Any]]:
    """The event log of ``units``: enrollment, the trigger surface, purchases and sessions."""
    rows: list[dict[str, Any]] = []
    for unit in units:
        enrolled = START + dt.timedelta(days=unit["day"])
        tag = (unit["arm"], unit["store"])
        rows.append(event(enrolled, unit["user"], "enrolled", None, *tag))
        if trigger and unit["trigger"] is not None:
            seen = enrolled + dt.timedelta(hours=unit["trigger"])
            rows.append(event(seen, unit["user"], "saw_surface", None, *tag))
        for hours, value in unit["revenue"]:
            rows.append(event(enrolled + dt.timedelta(hours=hours), unit["user"], "revenue", value))
        for hours, value in unit["sessions"]:
            rows.append(
                event(enrolled + dt.timedelta(hours=hours), unit["user"], "sessions", value)
            )
    return [*rows, *extra]


def unit_summary(units: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One row per unit: what the dataframe entry points are given for the same units."""
    return [
        {
            "user_id": unit["user"],
            "group": unit["arm"],
            "revenue": math.fsum(value for _, value in unit["revenue"]),
            "sessions": math.fsum(value for _, value in unit["sessions"]),
        }
        for unit in units
    ]


def table(rows: Sequence[Mapping[str, Any]], **types: pa.DataType) -> pa.Table:
    """Event rows as an Arrow table; ``types`` replaces a column's type (``value=pa.int64()``)."""
    return pa.Table.from_pylist(list(rows), schema=pa.schema(list({**COLUMNS, **types}.items())))


def definitions(
    metrics: Sequence[Mapping[str, Any]] = (MEAN, RATIO),
    *,
    facts: Sequence[Mapping[str, Any]] = FACTS,
    plan: Mapping[str, Any] | None = None,
    **experiment: Any,
) -> dict[str, Any]:
    """Warehouse definitions for experiment ``exp`` over table ``events``; keywords override it."""
    return {
        "dialect": "duckdb",
        "fact_sources": [
            {
                "name": "events",
                "sql": "SELECT * FROM events",
                "timestamp_column": "ts",
                "entities": ["user_id"],
                "facts": list(facts),
            }
        ],
        "exposures": [
            {"name": "assignment", "fact": "enrolled"},
            {"name": "saw_surface", "fact": "saw_surface"},
        ],
        "metrics": list(metrics),
        "experiments": [
            {
                "name": "exp",
                "exposure": "assignment",
                "unit": "user_id",
                "start": "2025-03-01",
                "end": "2025-03-10",
                "control_group": "control",
                "plan": plan or {"secondaries": [metric["name"] for metric in metrics]},
                **experiment,
            }
        ],
    }


def evidence(day: int = 12, *, hour: int = 0, feeds: Mapping[str, Any] | None = None) -> Any:
    """Snapshot evidence cut at March ``day``; ``feeds`` replaces the one watermark at the cutoff."""
    cutoff = dt.datetime(2025, 3, day, hour, tzinfo=UTC)
    watermarks = {"events": cutoff} if feeds is None else dict(feeds)
    return SourceSnapshotEvidence(observation_cutoff_ts=cutoff, complete_through_by_feed=watermarks)


# --------------------------------------------------------------------------------------
# Reading: one sitewide call as recorded, on each entry point
# --------------------------------------------------------------------------------------

_ARTIFACT_IDS = re.compile(r"[0-9a-f-]{36}:[0-9a-f-]{36}")
_ARTIFACT_ID = re.compile(f"^{_ARTIFACT_IDS.pattern}$")


def coded(caught: Sequence[warnings.WarningMessage]) -> list[list[str]]:
    """The (class, code) of each warning today's package emitted, sorted and unique."""
    return [
        list(pair)
        for pair in sorted(
            {
                (type(item.message).__name__, str(getattr(item.message, "code", "")))
                for item in caught
                if type(item.message).__module__.startswith("increment")
            }
        )
    ]


def observe(thunk: Callable[[], Any]) -> dict[str, Any]:
    """One sub-result: what ``thunk`` returned or raised, and the coded warnings it emitted.

    The warnings are raised again afterwards, so the call's own record lists them too.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = attempt(thunk)
    for item in caught:
        warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)
    if isinstance(result, dict) and _ARTIFACT_ID.match(str(result.get("snapshot_id"))):
        result = {**result, "snapshot_id": "<artifact>:<generation>"}
    return {"result": result, "warned": coded(caught)}


def ask(experiment: Any, reader: Any, requests: Mapping[str, Any]) -> dict[str, Any]:
    """``{label: (metric, options)}`` as sitewide calls on one bound experiment."""
    return {
        label: observe(lambda m=metric, o=options: sitewide(experiment, reader, m, **o))
        for label, (metric, options) in requests.items()
    }


def connect() -> Any:
    """An in-memory DuckDB database on one thread.

    On DuckDB's default thread count today's sums are taken in an order that changes from
    run to run, and the last digits of a result with it.
    """
    return ibis.duckdb.connect(threads=1)


def native(
    defs: Mapping[str, Any],
    rows: Any,
    body: Callable[[Any, Any, Any], Any] | Mapping[str, Any] = BOTH,
    **bind: Any,
) -> Any:
    """``body(experiment, reader, con)`` on warehouse definitions over ``rows``.

    A mapping of requests stands for ``ask``. A refusal to bind belongs to the definitions
    unit and carries the temporary path: only its class and code are recorded, under ``bind``.
    """
    with TemporaryDirectory() as directory:
        Path(directory, "definitions.yaml").write_text(json.dumps(defs, indent=1), encoding="utf-8")
        con = connect()
        try:
            con.create_table("events", rows if isinstance(rows, pa.Table) else table(rows))
            try:
                experiment, reader = from_definitions(directory, con, experiment_name="exp", **bind)
            except Exception as error:
                refusal = raised(error)
                return {
                    "bind": {
                        "$raised": {
                            key: refusal[key] for key in ("class", "code") if key in refusal
                        }
                    }
                }
            with reader:
                if isinstance(body, Mapping):
                    return ask(experiment, reader, body)
                return body(experiment, reader, con)
        finally:
            con.disconnect()


def publish(
    experiment: Any, reader: Any, con: Any, kinds: Sequence[str] = ALL_KINDS, **options: Any
) -> tuple[Any, Any, Any]:
    """Publish a unit-day artifact with every catalogued extension of ``kinds``."""
    store = WarehouseArtifactStore(con, schema_name="sitewide_artifacts")
    context = artifact_context(experiment, reader)
    requests = [
        entry.request
        for entry in unit_day_artifact_extension_catalog(context)
        if entry.request.kind in kinds
    ]
    reference = publish_unit_day_artifact(experiment, reader, store, extensions=requests, **options)
    return store, reference, context


def adopted(
    experiment: Any,
    reader: Any,
    con: Any,
    body: Callable[[Any, Any], Any] | Mapping[str, Any] = BOTH,
    kinds: Sequence[str] = ALL_KINDS,
) -> Any:
    """``body(experiment, reader)`` on the artifact published from a native binding and adopted."""
    try:
        store, reference, context = publish(experiment, reader, con, kinds)
    except Exception as error:
        return {"publish": {"$raised": raised(error)}}
    try:
        artifact_experiment, artifact_reader = from_unit_day_artifact(
            store, reference, expected_context=context
        )
    except Exception as error:
        return {"adopt": {"$raised": raised(error)}}
    with artifact_reader:
        if isinstance(body, Mapping):
            return ask(artifact_experiment, artifact_reader, body)
        return body(artifact_experiment, artifact_reader)


def both_paths(
    defs: Mapping[str, Any], rows: Any, requests: Mapping[str, Any] = BOTH, **bind: Any
) -> dict[str, Any]:
    """The same requests on warehouse definitions and on the artifact published from them."""

    def body(experiment: Any, reader: Any, con: Any) -> dict[str, Any]:
        out = {"definitions": ask(experiment, reader, requests)}
        out["artifact"] = adopted(experiment, reader, con, requests)
        out["beyond_1e-9"] = {
            label: gaps(out["definitions"][label], out["artifact"][label])
            for label in requests
            if label in out["artifact"]
        }
        return out

    return native(defs, rows, body, **bind)


def gaps(left: Any, right: Any) -> list[str]:
    """The fields of two recorded sub-results that are not equal within 1e-9 relative."""
    a, b = flatten(left), flatten(right)
    beyond = []
    for key in sorted(a.keys() | b.keys()):
        x, y = a.get(key, "<absent>"), b.get(key, "<absent>")
        if x == y:
            continue
        if all(isinstance(v, str) and v.startswith("float:") for v in (x, y)):
            p, q = float(x[6:]), float(y[6:])
            if abs(p - q) <= 1e-9 * max(abs(p), abs(q)):
                continue
        beyond.append(key)
    return beyond


# --------------------------------------------------------------------------------------
# guide.*: the examples of docs/reference/sitewide-calculation.md, which the guide points to.
# They are as written there, but for the one-thread connection (see ``connect``).
# --------------------------------------------------------------------------------------

GUIDE_FILES = {
    "fact_sources.yaml": """\
dialect: duckdb

fact_sources:
  - name: event_log
    sql: SELECT * FROM analytics.event_log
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
      - name: session_end
        column: session_count
        description: One per session end event, for additive session totals
""",
    "exposures.yaml": """\
exposures:
  - name: first_page_view
    fact: page_view
    description: >
      The first page view inside the experiment window marks the unit
      as enrolled.
""",
    "metrics.yaml": """\
metrics:
  - type: mean
    name: revenue_per_user
    description: "Total purchase revenue per user over the full calendar window"
    entity: user_id
    preferred_direction: increase
    fact: purchase
    aggregation: sum
  - type: ratio
    name: revenue_per_session
    description: "Revenue per session (ratio of additive sums)"
    entity: user_id
    preferred_direction: increase
    numerator:
      fact: purchase
      aggregation: sum
    denominator:
      fact: session_end
      aggregation: sum
""",
    "experiments.yaml": """\
experiments:
  - name: site_launch
    description: "New landing page vs the current one"
    exposure: first_page_view
    unit: user_id
    start: 2025-03-01
    end: 2025-03-15
    observation_end: 2025-03-29
    plan:
      secondaries:
        - revenue_per_user
        - revenue_per_session
    control_group: control

  - name: store_rollout
    description: "New checkout flow, rolled out store by store"
    exposure: first_page_view
    unit: user_id
    cluster: store_id
    start: 2025-04-01
    end: 2025-04-15
    observation_end: 2025-04-29
    plan:
      secondaries:
        - revenue_per_user
        - revenue_per_session
    control_group: control
""",
}

TRIGGERED_FILES = {
    "fact_sources.yaml": """\
dialect: duckdb
fact_sources:
  - name: events
    sql: SELECT * FROM events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - name: enrolled
        column: null
      - name: saw_surface
        column: null
      - name: revenue
        column: value
      - name: sessions
        column: value
""",
    "exposures.yaml": """\
exposures:
  - name: assignment
    fact: enrolled
  - name: saw_surface
    fact: saw_surface
""",
    "metrics.yaml": """\
metrics:
  - name: revenue
    type: mean
    entity: user_id
    fact: revenue
    aggregation: sum
  - name: revenue_per_session
    type: ratio
    entity: user_id
    numerator: {fact: revenue, aggregation: sum}
    denominator: {fact: sessions, aggregation: sum}
""",
    "experiments.yaml": """\
experiments:
  - name: triggered_launch
    exposure: assignment
    trigger: saw_surface
    unit: user_id
    start: 2025-03-01
    end: 2025-03-10
    control_group: control
    plan:
      secondaries: [revenue, revenue_per_session]
""",
}


def _guide_row(event_at: dt.datetime, user: str, name: str, **more: Any) -> dict[str, Any]:
    row = {
        "event_at": event_at,
        "user_id": user,
        "event": name,
        "revenue": None,
        "experiment_id": None,
        "group_id": None,
        "store_id": None,
    }
    return {**row, **more}


def _guide_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(rows).with_columns(
        pl.when(pl.col("event") == "session_end")
        .then(1)
        .otherwise(None)
        .cast(pl.Int64)
        .alias("session_count"),
        pl.col("store_id").cast(pl.Utf8),
    )


def guide_events() -> pl.DataFrame:
    """The worked example's event log: 200 users, 30 background purchases and sessions."""
    random.seed(4)
    start = dt.datetime(2025, 3, 1, 9, 0)
    rows = []
    for i in range(200):
        user = f"u{i:04d}"
        group = "treatment" if i % 2 else "control"
        enrolled = start + dt.timedelta(days=i % 10)
        rows.append(
            _guide_row(
                enrolled,
                user,
                "page_view",
                session_count=None,
                experiment_id="site_launch",
                group_id=group,
            )
        )
        rows.append(_guide_row(enrolled + dt.timedelta(hours=1), user, "session_end"))
        if random.random() < (0.35 if group == "treatment" else 0.20):
            amount = round(random.uniform(10.0, 50.0), 2)
            rows.append(
                _guide_row(enrolled + dt.timedelta(hours=2), user, "purchase", revenue=amount)
            )
    for d in range(30):
        at = dt.datetime(2025, 3, 1, 12, 0) + dt.timedelta(days=d)
        amount = round(random.uniform(10.0, 50.0), 2)
        rows.append(_guide_row(at, f"bg{d:03d}", "purchase", revenue=amount))
        rows.append(_guide_row(at, f"bg{d:03d}", "session_end"))
    return _guide_frame(rows)


def guide_cluster_events() -> pl.DataFrame:
    """The store rollout's event log: 25 stores per arm, 8 users each, a shock per store."""
    random.seed(7)
    start2 = dt.datetime(2025, 4, 1, 9, 0)
    rows = []
    store_i = 0
    for arm_name in ("control", "treatment"):
        for s in range(25):
            store_id = f"store_{arm_name}_{s:03d}"
            store_shock = random.uniform(-3.0, 3.0)
            for u in range(8):
                user = f"su_{store_id}_{u:02d}"
                enrolled = start2 + dt.timedelta(days=(store_i + u) % 10)
                rows.append(
                    _guide_row(
                        enrolled,
                        user,
                        "page_view",
                        experiment_id="store_rollout",
                        group_id=arm_name,
                        store_id=store_id,
                    )
                )
                rows.append(_guide_row(enrolled + dt.timedelta(hours=1), user, "session_end"))
                buy_rate = 0.20 + (0.15 if arm_name == "treatment" else 0.0)
                if random.random() < buy_rate:
                    amount = round(random.uniform(10.0, 50.0) + store_shock, 2)
                    rows.append(
                        _guide_row(
                            enrolled + dt.timedelta(hours=2), user, "purchase", revenue=amount
                        )
                    )
            store_i += 1
    for d in range(30):
        at = start2 + dt.timedelta(days=d)
        amount = round(random.uniform(10.0, 50.0), 2)
        rows.append(_guide_row(at, f"sbg{d:03d}", "purchase", revenue=amount))
        rows.append(_guide_row(at, f"sbg{d:03d}", "session_end"))
    return _guide_frame(rows)


def triggered_events() -> pl.DataFrame:
    """The artifact example's event log: 40 users, a third never triggered, one bystander."""
    rows: list[dict[str, Any]] = []
    trigger_start = dt.datetime(2025, 3, 1, 9)
    for i in range(40):
        arm = "treatment" if i % 2 else "control"
        base = {"user_id": f"u{i:03d}", "group_id": arm, "experiment_id": "triggered_launch"}
        rows.append({**base, "ts": trigger_start, "event": "enrolled", "value": None})
        if i % 3 != 0:
            rows.append({**base, "ts": trigger_start, "event": "saw_surface", "value": None})
        next_day = trigger_start + dt.timedelta(days=1)
        lifted = 12.0 + (4.0 if arm == "treatment" and i % 3 != 0 else 0.0)
        rows.append({**base, "ts": next_day, "event": "revenue", "value": lifted})
        rows.append({**base, "ts": next_day, "event": "sessions", "value": 1.0})
    rows.append(
        {
            "user_id": "background",
            "group_id": None,
            "experiment_id": None,
            "ts": trigger_start + dt.timedelta(days=2),
            "event": "revenue",
            "value": 80.0,
        }
    )
    return pl.DataFrame(rows)


def guide_native(
    files: Mapping[str, str],
    load: Callable[[Any], None],
    experiment_name: str,
    body: Callable[[Any, Any, Any], Any],
    **bind: Any,
) -> Any:
    """Bind one of the guide's definitions directories as the guide does, warnings silenced."""
    with TemporaryDirectory() as directory:
        for name, text in files.items():
            Path(directory, name).write_text(text, encoding="utf-8")
        con = connect()
        try:
            load(con)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", IncrementWarning)
                experiment, reader = from_definitions(
                    directory, con, experiment_name=experiment_name, **bind
                )
            with reader:
                return body(experiment, reader, con)
        finally:
            con.disconnect()


def _load_guide(*frames: pl.DataFrame) -> Callable[[Any], None]:
    def load(con: Any) -> None:
        con.create_database("analytics")
        events = frames[0]
        if len(frames) > 1:
            events = pl.concat([events, *(frame.select(events.columns) for frame in frames[1:])])
        con.create_table("event_log", events.to_arrow(), database="analytics")

    return load


@call("guide.worked_example", "the reference page's worked example: a mean and a ratio metric")
def guide_worked_example() -> Any:
    return guide_native(
        GUIDE_FILES,
        _load_guide(guide_events()),
        "site_launch",
        lambda experiment, reader, con: ask(
            experiment,
            reader,
            {"sum_result": ("revenue_per_user", {}), "ratio_result": ("revenue_per_session", {})},
        ),
    )


@call("guide.cluster_rollout", "the reference page's store rollout: 50 clusters, both metrics")
def guide_cluster_rollout() -> Any:
    def body(experiment: Any, reader: Any, con: Any) -> Any:
        with warnings.catch_warnings(record=True) as cluster_warnings:
            warnings.filterwarnings(
                "always", message=r"^sitewide under a declared cluster:", category=UserWarning
            )
            csum = attempt(lambda: sitewide(experiment, reader, "revenue_per_user"))
            cratio = attempt(lambda: sitewide(experiment, reader, "revenue_per_session"))
        return {"csum": csum, "cratio": cratio, "cluster_warnings": coded(cluster_warnings)}

    return guide_native(
        GUIDE_FILES, _load_guide(guide_events(), guide_cluster_events()), "store_rollout", body
    )


def _triggered_guide(body: Callable[[Any, Any, Any], Any]) -> Any:
    snapshot = SourceSnapshotEvidence(
        observation_cutoff_ts=dt.datetime(2025, 3, 12, tzinfo=dt.UTC),
        complete_through_by_feed={"events": dt.datetime(2025, 3, 12, tzinfo=dt.UTC)},
    )
    return guide_native(
        TRIGGERED_FILES,
        lambda con: con.create_table("events", triggered_events().to_arrow()),
        "triggered_launch",
        body,
        source_snapshot_evidence=snapshot,
    )


GUIDE_KINDS = ("site_volume", "trigger_population", "assignment_counts")


@call(
    "guide.artifact_assigned_triggered",
    "the reference page's artifact example: both metrics, assigned and triggered, as printed",
)
def guide_artifact_assigned_triggered() -> Any:
    def body(triggered_experiment: Any, triggered_reader: Any, con: Any) -> Any:
        store, reference, context = publish(
            triggered_experiment, triggered_reader, con, GUIDE_KINDS
        )
        experiment, reader = from_unit_day_artifact(store, reference, expected_context=context)
        out: dict[str, Any] = {}
        with reader:
            for m in ("revenue", "revenue_per_session"):
                assigned = sitewide(experiment, reader, metric=m)
                triggered = sitewide(experiment, reader, metric=m, population="triggered")
                out[m] = {
                    "printed": _ARTIFACT_IDS.sub(
                        "<artifact>:<generation>",
                        f"{m}: assigned={assigned}; triggered={triggered}",
                    ),
                    "repr": [repr(assigned), repr(triggered)],
                    "assigned": observe(lambda a=assigned: a),
                    "triggered": observe(lambda t=triggered: t),
                    "same_snapshot_id": assigned.snapshot_id == triggered.snapshot_id,
                    "same_window": assigned.window == triggered.window,
                    "membership_cutoff_set": triggered.membership_cutoff is not None,
                }
        return out

    return _triggered_guide(body)


@call(
    "guide.artifact_republish",
    "the reference page's recovery: site volume alone refuses a triggered read, republishing recovers",
)
def guide_artifact_republish() -> Any:
    def body(triggered_experiment: Any, triggered_reader: Any, con: Any) -> Any:
        store, _, context = publish(triggered_experiment, triggered_reader, con, GUIDE_KINDS)
        _, incomplete_reference, _ = publish(
            triggered_experiment, triggered_reader, con, ("site_volume",)
        )
        incomplete_experiment, incomplete_reader = from_unit_day_artifact(
            store, incomplete_reference, expected_context=context
        )
        out = {
            "incomplete": observe(
                lambda: sitewide(
                    incomplete_experiment, incomplete_reader, "revenue", population="triggered"
                )
            )
        }
        _, recovered_reference, _ = publish(
            triggered_experiment, triggered_reader, con, GUIDE_KINDS
        )
        recovered_experiment, recovered_reader = from_unit_day_artifact(
            store, recovered_reference, expected_context=context
        )
        out["recovered"] = observe(
            lambda: sitewide(
                recovered_experiment, recovered_reader, "revenue", population="triggered"
            )
        )
        incomplete_reader.close()
        recovered_reader.close()
        return out

    return _triggered_guide(body)


# --------------------------------------------------------------------------------------
# options.*: alpha, arm and population, on each grain and metric kind
# --------------------------------------------------------------------------------------

# The default; two typical values; just inside each end; each end; just outside; not a number.
ALPHAS: dict[str, Any] = {
    "default": {},
    "0.1": {"alpha": 0.1},
    "0.01": {"alpha": 0.01},
    "1e-300": {"alpha": 1e-300},
    "5e-324": {"alpha": 5e-324},
    "1-2**-53": {"alpha": 1 - 2**-53},
    "0.0": {"alpha": 0.0},
    "1.0": {"alpha": 1.0},
    "-0.1": {"alpha": -0.1},
    "1.5": {"alpha": 1.5},
    "nan": {"alpha": float("nan")},
    "inf": {"alpha": float("inf")},
    "True": {"alpha": True},
    "1 (int)": {"alpha": 1},
}


def alphas(metric: str, **options: Any) -> dict[str, Any]:
    return {label: (metric, {**options, **alpha}) for label, alpha in ALPHAS.items()}


def unit_site(**cohort_options: Any) -> list[dict[str, Any]]:
    """The default study: two arms of 30 users, with ten bystanders' purchases and sessions."""
    return event_rows(cohort(**cohort_options), background())


def cluster_site(
    per_arm: Any = 40, stores: Any = 10, **cohort_options: Any
) -> list[dict[str, Any]]:
    """The default clustered study: stores assigned whole, four users each."""
    return event_rows(cohort(per_arm=per_arm, stores=stores, **cohort_options), background())


THREE_ARMS: dict[str, Any] = {
    "arms": ("control", "treatment_a", "treatment_b"),
    "lift": {"treatment_a": 4.0, "treatment_b": -2.0},
}


@call(
    "options.alpha.mean", "alpha on a mean metric, unit-randomized: default, typical, ends, outside"
)
def options_alpha_mean() -> Any:
    return native(definitions(), unit_site(), alphas("revenue"))


@call(
    "options.alpha.ratio",
    "alpha on a ratio metric, unit-randomized: default, typical, ends, outside",
)
def options_alpha_ratio() -> Any:
    return native(definitions(), unit_site(), alphas("revenue_per_session"))


@call("options.alpha.cluster_mean", "alpha on a mean metric, cluster-randomized: t critical values")
def options_alpha_cluster_mean() -> Any:
    return native(definitions(cluster="store_id"), cluster_site(), alphas("revenue"))


@call(
    "options.alpha.cluster_ratio", "alpha on a ratio metric, cluster-randomized: t critical values"
)
def options_alpha_cluster_ratio() -> Any:
    return native(definitions(cluster="store_id"), cluster_site(), alphas("revenue_per_session"))


@call(
    "options.alpha.three_arms",
    "alpha with a co-enrolled arm, where the relative interval has its own terms",
)
def options_alpha_three_arms() -> Any:
    requests = {
        f"{kind}.{label}": (metric, {"arm": "treatment_a", **alpha})
        for kind, metric in (("mean", "revenue"), ("ratio", "revenue_per_session"))
        for label, alpha in (("default", {}), ("0.2", {"alpha": 0.2}))
    }
    return {
        "unit": native(definitions(), unit_site(**THREE_ARMS), requests),
        "cluster": native(definitions(cluster="store_id"), cluster_site(**THREE_ARMS), requests),
    }


ARMS_TWO = {
    "mean.omitted": ("revenue", {}),
    "mean.none": ("revenue", {"arm": None}),
    "mean.named": ("revenue", {"arm": "treatment"}),
    "mean.control": ("revenue", {"arm": "control"}),
    "mean.unknown": ("revenue", {"arm": "holdout"}),
    "mean.case": ("revenue", {"arm": "Treatment"}),
    "ratio.named": ("revenue_per_session", {"arm": "treatment"}),
    "ratio.control": ("revenue_per_session", {"arm": "control"}),
}
ARMS_THREE = {
    f"{kind}.{label}": (metric, options)
    for kind, metric in (("mean", "revenue"), ("ratio", "revenue_per_session"))
    for label, options in (
        ("omitted", {}),
        ("treatment_a", {"arm": "treatment_a"}),
        ("treatment_b", {"arm": "treatment_b"}),
        ("control", {"arm": "control"}),
        ("unknown", {"arm": "treatment_c"}),
    )
}


@call("options.arm.two_arms", "arm= with one treatment arm: omitted, named, the control, unknown")
def options_arm_two_arms() -> Any:
    return native(definitions(), unit_site(), ARMS_TWO)


@call(
    "options.arm.three_arms", "arm= with two treatment arms: required, each arm, both metric kinds"
)
def options_arm_three_arms() -> Any:
    return native(definitions(), unit_site(**THREE_ARMS), ARMS_THREE)


@call("options.arm.three_arms_cluster", "arm= with two treatment arms, cluster-randomized")
def options_arm_three_arms_cluster() -> Any:
    return native(definitions(cluster="store_id"), cluster_site(**THREE_ARMS), ARMS_THREE)


@call(
    "options.arm.four_arms",
    "three treatment arms of unequal size: two arms netted out of each baseline",
)
def options_arm_four_arms() -> Any:
    arms = ("control", "a", "b", "c")
    rows = unit_site(
        arms=arms,
        per_arm={"control": 40, "a": 20, "b": 30, "c": 10},
        lift={"a": 6.0, "b": 0.0, "c": -3.0},
    )
    requests = {
        f"{kind}.{arm}": (metric, {"arm": arm})
        for kind, metric in (("mean", "revenue"), ("ratio", "revenue_per_session"))
        for arm in arms[1:]
    }
    return native(definitions(), rows, requests)


POPULATION_VALUES = {
    "omitted": ("revenue", {}),
    "assigned": ("revenue", {"population": "assigned"}),
    "triggered": ("revenue", {"population": "triggered"}),
    "all": ("revenue", {"population": "all"}),
    "ASSIGNED": ("revenue", {"population": "ASSIGNED"}),
    "none": ("revenue", {"population": None}),
    "ratio.assigned": ("revenue_per_session", {"population": "assigned"}),
    "ratio.triggered": ("revenue_per_session", {"population": "triggered"}),
}


def trigger_site(**cohort_options: Any) -> list[dict[str, Any]]:
    """The default triggered study: every third user of an arm never sees the surface."""
    options = {"never_trigger_every": 3, **cohort_options}
    return event_rows(cohort(**options), background(), trigger=True)


@call(
    "options.population.trigger_declared",
    "population= on an experiment with a trigger and snapshot evidence",
)
def options_population_trigger_declared() -> Any:
    return native(
        definitions(trigger="saw_surface"),
        trigger_site(),
        POPULATION_VALUES,
        source_snapshot_evidence=evidence(),
    )


@call(
    "options.population.no_trigger",
    "population= on an experiment without a trigger, with and without evidence",
)
def options_population_no_trigger() -> Any:
    return {
        "no_evidence": native(definitions(), trigger_site(), POPULATION_VALUES),
        "evidence": native(
            definitions(), trigger_site(), POPULATION_VALUES, source_snapshot_evidence=evidence()
        ),
    }


def metric(name: str = "m", **fields: Any) -> dict[str, Any]:
    return {**MEAN, "name": name, **fields}


def ratio(numerator: Mapping[str, Any], denominator: Mapping[str, Any], name: str = "m") -> dict:
    return {
        "name": name,
        "type": "ratio",
        "entity": "user_id",
        "numerator": {"fact": "revenue", **numerator},
        "denominator": {"fact": "sessions", **denominator},
    }


ACCEPTED_KINDS = (
    metric("sum"),
    metric("count", aggregation="count"),
    metric("count_sessions", fact="sessions", aggregation="count"),
    ratio({"aggregation": "sum"}, {"aggregation": "sum"}, "sum_per_sum"),
    ratio({"aggregation": "sum"}, {"aggregation": "count"}, "sum_per_count"),
    ratio({"aggregation": "count"}, {"aggregation": "sum"}, "count_per_sum"),
    ratio({"aggregation": "count"}, {"aggregation": "count"}, "count_per_count"),
    ratio({"aggregation": "sum"}, {"fact": "revenue", "aggregation": "count"}, "sum_per_own_count"),
)
KIND_REQUESTS = {kind["name"]: (kind["name"], {}) for kind in ACCEPTED_KINDS}


@call(
    "options.metric_kinds.unit",
    "every accepted metric kind, unit-randomized: sum, count and their ratios",
)
def options_metric_kinds_unit() -> Any:
    return native(definitions(ACCEPTED_KINDS), unit_site(), KIND_REQUESTS)


@call("options.metric_kinds.cluster", "every accepted metric kind, cluster-randomized")
def options_metric_kinds_cluster() -> Any:
    return native(definitions(ACCEPTED_KINDS, cluster="store_id"), cluster_site(), KIND_REQUESTS)


@call(
    "options.metric_kinds.triggered",
    "count and mixed sum/count ratio metrics on the triggered population",
)
def options_metric_kinds_triggered() -> Any:
    kinds = [
        kind
        for kind in ACCEPTED_KINDS
        if kind["name"] in ("count", "sum_per_count", "count_per_sum")
    ]
    requests = {kind["name"]: (kind["name"], {"population": "triggered"}) for kind in kinds}
    return native(
        definitions(kinds, trigger="saw_surface"),
        trigger_site(),
        requests,
        source_snapshot_evidence=evidence(),
    )


# --------------------------------------------------------------------------------------
# thresholds.*: one call on each side of every documented threshold
# --------------------------------------------------------------------------------------


def stores_site(control: int, treatment: int, size: int = 2) -> list[dict[str, Any]]:
    """Clusters of ``size`` users: ``control`` stores in one arm, ``treatment`` in the other."""
    counts = {"control": control, "treatment": treatment}
    return cluster_site({arm: k * size for arm, k in counts.items()}, counts)


@call("thresholds.total_clusters", "the 40-cluster warning: 38, 39, 40 and 41 clusters in total")
def thresholds_total_clusters() -> Any:
    one = {"mean": BOTH["mean"]}
    return {
        f"{control}+{treatment}": native(
            definitions(cluster="store_id"), stores_site(control, treatment), requests
        )
        for control, treatment, requests in (
            (19, 19, one),
            (20, 19, BOTH),
            (20, 20, BOTH),
            (21, 20, one),
        )
    }


@call(
    "thresholds.clusters_per_arm",
    "two clusters in every enrolled arm: one or two, in each arm's place",
)
def thresholds_clusters_per_arm() -> Any:
    def site(**stores: int) -> list[dict[str, Any]]:
        return cluster_site(
            {arm: k * 6 for arm, k in stores.items()}, stores, arms=tuple(stores), lift={"b": 2.0}
        )

    both = {
        "mean": ("revenue", {"arm": "treatment"}),
        "ratio": ("revenue_per_session", {"arm": "treatment"}),
    }
    defs = definitions(cluster="store_id")
    return {
        "2+2": native(defs, site(control=2, treatment=2), both),
        "1+2": native(defs, site(control=1, treatment=2), both),
        "2+1": native(defs, site(control=2, treatment=1), both),
        "1+1": native(defs, site(control=1, treatment=1), both),
        "2+2+2": native(defs, site(control=2, treatment=2, b=2), both),
        "2+2+1": native(defs, site(control=2, treatment=2, b=1), both),
    }


@call(
    "thresholds.cluster_size_gap",
    "the 20% gap in mean cluster size between control and the scored arm",
)
def thresholds_cluster_size_gap() -> Any:
    def site(**units: int) -> list[dict[str, Any]]:
        return cluster_site(units, 10, arms=tuple(units), lift={"treatment": 4.0, "b": 1.0})

    one = {"mean": BOTH["mean"]}
    defs = definitions(cluster="store_id")
    return {
        "5.0 vs 6.0 (0.2)": native(defs, site(control=50, treatment=60), BOTH),
        "5.0 vs 6.1 (0.22)": native(defs, site(control=50, treatment=61), BOTH),
        "6.0 vs 5.0 (0.2)": native(defs, site(control=60, treatment=50), one),
        "6.0 vs 4.9 (0.224)": native(defs, site(control=60, treatment=49), one),
        "third arm twice the size": native(
            defs,
            site(control=50, treatment=50, b=100),
            {"treatment": ("revenue", {"arm": "treatment"}), "b": ("revenue", {"arm": "b"})},
        ),
    }


def exact_site(
    control: float = 0.0,
    treatment: float = 8.0,
    bystander_revenue: float | None = None,
    sessions: tuple[float, float] = (1.0, 1.0),
    bystander_sessions: float | None = None,
) -> list[dict[str, Any]]:
    """Thirty users per arm, each with one purchase and one session of the arm's exact value.

    With every value an integer the totals, lifts and baselines are exact, so a baseline can
    be put on zero and one step to either side of it.
    """
    units = cohort()
    for unit in units:
        treated = unit["arm"] == "treatment"
        unit["revenue"] = [(2, treatment if treated else control)]
        unit["sessions"] = [(1, sessions[1] if treated else sessions[0])]
    extra = []
    if bystander_revenue is not None:
        extra.append(
            event(START + dt.timedelta(hours=5), "bystander", "revenue", bystander_revenue)
        )
    if bystander_sessions is not None:
        extra.append(
            event(START + dt.timedelta(hours=5), "bystander", "sessions", bystander_sessions)
        )
    return event_rows(units, extra)


@call(
    "thresholds.baseline_volume",
    "a mean metric's counterfactual baseline: positive, zero, negative",
)
def thresholds_baseline_volume() -> Any:
    one = {"mean": BOTH["mean"]}
    return {
        "+0.5": native(definitions(), exact_site(bystander_revenue=0.5), one),
        "0": native(definitions(), exact_site(), one),
        "-0.5": native(definitions(), exact_site(bystander_revenue=-0.5), one),
        "+1e-9": native(definitions(), exact_site(bystander_revenue=1e-9), one),
    }


@call(
    "thresholds.ratio_baselines",
    "a ratio metric's baseline and shipped denominators and baseline numerator",
)
def thresholds_ratio_baselines() -> Any:
    one = {"ratio": BOTH["ratio"]}

    def site(sessions: tuple[float, float] = (5.0, 1.0), **options: Any) -> list[dict[str, Any]]:
        return exact_site(2.0, 3.0, sessions=sessions, **options)

    # Sixty users; revenue 2 in control and 3 in treatment, so N0 = 120 + bystander revenue.
    # Sessions (5, 1): D0 = 300 + bystander sessions and D1 = 60 + bystander sessions.
    # Sessions (1, 5): D0 = 60 + bystander sessions and D1 = 300 + bystander sessions.
    return {
        "all positive": native(definitions(), site(), one),
        "D1 = +1": native(definitions(), site(bystander_sessions=-59.0), one),
        "D1 = 0": native(definitions(), site(bystander_sessions=-60.0), one),
        "D1 = -1": native(definitions(), site(bystander_sessions=-61.0), one),
        "D0 = +1": native(definitions(), site((1.0, 5.0), bystander_sessions=-59.0), one),
        "D0 = 0": native(definitions(), site((1.0, 5.0), bystander_sessions=-60.0), one),
        "D0 = -1": native(definitions(), site((1.0, 5.0), bystander_sessions=-61.0), one),
        "D0 < 0 and D1 < 0": native(definitions(), site(bystander_sessions=-301.0), one),
        "N0 = +1": native(definitions(), site(bystander_revenue=-119.0), one),
        "N0 = 0": native(definitions(), site(bystander_revenue=-120.0), one),
        "N0 = -1": native(definitions(), site(bystander_revenue=-121.0), one),
        "N0 = 0 and D1 = 0": native(
            definitions(), site(bystander_revenue=-120.0, bystander_sessions=-60.0), one
        ),
    }


@call(
    "thresholds.completeness",
    "outcome completeness at the experiment end day (March 10), both populations",
)
def thresholds_completeness() -> Any:
    end = dt.datetime(2025, 3, 10, tzinfo=UTC)
    later = dt.datetime(2025, 3, 12, tzinfo=UTC)
    cases = {
        "cutoff Mar 9": evidence(9),
        "cutoff Mar 10 00:00": evidence(10),
        "cutoff Mar 10 23:00": evidence(10, hour=23),
        "cutoff Mar 11 00:00": evidence(11),
        "no watermark": evidence(12, feeds={}),
        "watermark None": evidence(12, feeds={"events": None}),
        "watermark for another feed": evidence(12, feeds={"other": later}),
        "watermark Mar 10, cutoff Mar 12": evidence(12, feeds={"events": end}),
        "watermark Mar 11, cutoff Mar 12": evidence(
            12, feeds={"events": end + dt.timedelta(days=1)}
        ),
        "watermark past the cutoff": evidence(10, feeds={"events": later}),
    }
    return {
        label: native(
            definitions(trigger="saw_surface"),
            trigger_site(),
            POPULATIONS,
            source_snapshot_evidence=item,
        )
        for label, item in cases.items()
    } | {
        "no evidence": native(definitions(trigger="saw_surface"), trigger_site(), POPULATIONS),
    }


@call(
    "thresholds.completeness_artifact",
    "outcome completeness read from an adopted artifact's published edges",
)
def thresholds_completeness_artifact() -> Any:
    later = dt.datetime(2025, 3, 12, tzinfo=UTC)
    cases = {
        "cutoff Mar 9": evidence(9),
        "cutoff Mar 11": evidence(11),
        "no watermark": evidence(12, feeds={}),
        "watermark Mar 10, cutoff Mar 12": evidence(
            12, feeds={"events": later - dt.timedelta(days=2)}
        ),
    }
    return {
        label: native(
            definitions(trigger="saw_surface"),
            trigger_site(),
            lambda experiment, reader, con: adopted(experiment, reader, con, POPULATIONS),
            source_snapshot_evidence=item,
        )
        for label, item in cases.items()
    }


def uneven_trigger_site(control_never: int, per_arm: int = 60) -> list[dict[str, Any]]:
    """Sixty users per arm; the first ``control_never`` control users never see the surface."""
    units = cohort(per_arm=per_arm)
    for index, unit in enumerate(units):
        unit["trigger"] = None if unit["arm"] == "control" and index < control_never else 0.5
    return event_rows(units, background(), trigger=True)


@call("thresholds.allocation_balance", "the triggered allocation-balance check at its 0.001 level")
def thresholds_allocation_balance() -> Any:
    defs = definitions(trigger="saw_surface", allocation=EVEN)
    one = {"triggered": POPULATIONS["triggered"]}
    return {
        f"{60 - never} vs 60": native(
            defs, uneven_trigger_site(never), one, source_snapshot_evidence=evidence()
        )
        for never in (0, 31, 32, 40)
    }


# --------------------------------------------------------------------------------------
# unavailable.*: every field that comes back without a number, and why
# --------------------------------------------------------------------------------------


@call("unavailable.allocation_balance", "the triggered balance check and each reason it is not run")
def unavailable_allocation_balance() -> Any:
    one = {"mean.triggered": EVERY["mean.triggered"]}

    def read(requests: Mapping[str, Any] = one, **experiment: Any) -> Any:
        return native(
            definitions(trigger="saw_surface", **experiment),
            trigger_site(),
            requests,
            source_snapshot_evidence=evidence(),
        )

    return {
        "nothing declared": read(EVERY),
        "allocation": read(EVERY, allocation=EVEN),
        "allocation, uneven": read(allocation={"control": 0.9, "treatment": 0.1}),
        "scheme only": read(allocation_scheme="independent"),
        "allocation and scheme": read(allocation=EVEN, allocation_scheme="independent"),
        "blocked scheme": read(allocation=EVEN, allocation_scheme="blocked"),
    }


@call(
    "unavailable.provenance", "window, snapshot id, membership cutoff and cluster fields left empty"
)
def unavailable_provenance() -> Any:
    one = {"mean": BOTH["mean"]}
    return {
        "no end, no evidence": native(definitions(end=None), unit_site()),
        "no end, evidence": native(
            definitions(end=None), unit_site(), one, source_snapshot_evidence=evidence()
        ),
        "end, no evidence": native(definitions(), unit_site(), one),
        "end, evidence": native(definitions(), unit_site(), source_snapshot_evidence=evidence()),
        "end, evidence without watermark": native(
            definitions(), unit_site(), one, source_snapshot_evidence=evidence(feeds={})
        ),
    }


@call(
    "unavailable.no_variance",
    "arms without any spread: zero standard errors, unit and cluster grain",
)
def unavailable_no_variance() -> Any:
    def constant(units: list[dict[str, Any]]) -> list[dict[str, Any]]:
        for unit in units:
            unit["revenue"] = [(2, 10.0 if unit["arm"] == "treatment" else 6.0)]
            unit["sessions"] = [(1, 2.0)]
        return event_rows(units)

    def one_arm_varies(units: list[dict[str, Any]]) -> list[dict[str, Any]]:
        for unit in units:
            if unit["arm"] == "control":
                unit["revenue"] = [(2, 6.0)]
                unit["sessions"] = [(1, 2.0)]
        return event_rows(units)

    clustered = definitions(cluster="store_id")
    return {
        "unit": native(definitions(), constant(cohort())),
        "cluster": native(clustered, constant(cohort(per_arm=40, stores=4))),
        "unit, control constant": native(definitions(), one_arm_varies(cohort())),
        "cluster, control constant": native(
            clustered, one_arm_varies(cohort(per_arm=40, stores=4))
        ),
    }


# --------------------------------------------------------------------------------------
# refusals.*: declarations, metric kinds, populations, arms, values, argument types
# --------------------------------------------------------------------------------------


@call("refusals.designs", "observational and encouragement designs refuse before any data is read")
def refusals_designs() -> Any:
    encouragement = {"mechanism": "encouragement", "uptake": {"fact": "saw_surface"}}
    with_tenure = definitions(
        design={"mechanism": "observational", "covariates": [{"property": "tenure"}]}
    )
    with_tenure["fact_sources"][0]["properties"] = [
        {"name": "tenure", "column": "tenure", "dtype": "float", "as_of": "static"}
    ]
    requests = {**EVERY, "unknown metric": ("nope", {}), "alpha": ("revenue", {"alpha": 2.0})}
    return {
        "encouragement": native(definitions(design=encouragement), trigger_site(), requests),
        "observational": native(with_tenure, table(trigger_site(), tenure=pa.float64()), requests),
    }


REFUSED_KINDS = (
    {"name": "conversion", "type": "conversion", "entity": "user_id", "fact": "revenue"},
    {
        "name": "retention",
        "type": "retention",
        "entity": "user_id",
        "fact": "revenue",
        "threshold_days": [1, 3],
    },
    {**MEAN, "name": "quantile", "type": "quantile", "quantile": 0.5},
    metric("windowed", window_days=3),
    metric("windowed_count", aggregation="count", window_days=3),
    metric("avg_event", aggregation="avg_event"),
    metric("avg_calendar_day", aggregation="avg_calendar_day"),
    metric("min", aggregation="min"),
    metric("max", aggregation="max"),
    metric("count_distinct", aggregation="count_distinct"),
    metric("winsorized", winsorization={"upper_percentile": 0.99}),
    metric("winsorized_windowed", winsorization={"upper_percentile": 0.99}, window_days=3),
    ratio({"aggregation": "sum"}, {"aggregation": "max"}, "ratio_max_denominator"),
    ratio({"aggregation": "avg_event"}, {"aggregation": "sum"}, "ratio_avg_numerator"),
    ratio(
        {"aggregation": "sum", "window_days": 3},
        {"aggregation": "sum", "window_days": 3},
        "ratio_windowed",
    ),
)
REFUSED_REQUESTS = {kind["name"]: (kind["name"], {}) for kind in REFUSED_KINDS}


@call("refusals.metric_kinds.unit", "every metric kind sitewide does not take, unit-randomized")
def refusals_metric_kinds_unit() -> Any:
    return native(definitions(REFUSED_KINDS), unit_site(), REFUSED_REQUESTS)


@call(
    "refusals.metric_kinds.cluster", "every metric kind sitewide does not take, cluster-randomized"
)
def refusals_metric_kinds_cluster() -> Any:
    return native(definitions(REFUSED_KINDS, cluster="store_id"), cluster_site(), REFUSED_REQUESTS)


@call(
    "refusals.metric_kinds.triggered",
    "every metric kind sitewide does not take, triggered population",
)
def refusals_metric_kinds_triggered() -> Any:
    requests = {name: (name, {"population": "triggered"}) for name in REFUSED_REQUESTS}
    return native(
        definitions(REFUSED_KINDS, trigger="saw_surface"),
        trigger_site(),
        requests,
        source_snapshot_evidence=evidence(),
    )


@call(
    "refusals.metric_kinds.artifact", "metric kinds sitewide does not take, on an adopted artifact"
)
def refusals_metric_kinds_artifact() -> Any:
    kinds = [
        *(
            k
            for k in REFUSED_KINDS
            if k["name"] in ("conversion", "windowed", "avg_event", "ratio_windowed", "winsorized")
        ),
        MEAN,
    ]
    requests = {
        f"{kind['name']}.{population}": (kind["name"], {"population": population})
        for kind in kinds
        for population in ("assigned", "triggered")
    }
    return native(
        definitions(kinds, trigger="saw_surface"),
        trigger_site(),
        lambda experiment, reader, con: adopted(experiment, reader, con, requests),
        source_snapshot_evidence=evidence(),
    )


@call(
    "refusals.report_only_kinds", "total and active metrics cannot be put on an experiment at all"
)
def refusals_report_only_kinds() -> Any:
    total = {"name": "m", "type": "total", "fact": "revenue", "aggregation": "sum"}
    active = {"name": "m", "type": "active", "entity": "user_id", "fact": "revenue"}
    one = {"m": ("m", {})}
    return {
        "total": native(definitions([total]), unit_site(), one),
        "active": native(definitions([active]), unit_site(), one),
    }


@call(
    "refusals.triggered",
    "triggered population: cluster, sequential plan, no end, no trigger, no evidence",
)
def refusals_triggered() -> Any:
    sequential = {"primary": "revenue", "inference": {"kind": "asymptotic_mean"}}
    rows = trigger_site()
    clustered = event_rows(
        cohort(per_arm=40, stores=10, never_trigger_every=3), background(), trigger=True
    )
    proof = {"source_snapshot_evidence": evidence()}
    return {
        "cluster": native(
            definitions(trigger="saw_surface", cluster="store_id"), clustered, POPULATIONS, **proof
        ),
        "sequential plan": native(
            definitions([MEAN], trigger="saw_surface", allocation=EVEN, plan=sequential),
            rows,
            POPULATIONS,
            **proof,
        ),
        "no end": native(definitions(trigger="saw_surface", end=None), rows, POPULATIONS, **proof),
        "no end, no trigger": native(definitions(end=None), rows, POPULATIONS),
        "no trigger": native(definitions(), rows, POPULATIONS, **proof),
        "no evidence": native(definitions(trigger="saw_surface"), rows, POPULATIONS),
        "cluster, sequential, no end": native(
            definitions(
                [MEAN],
                trigger="saw_surface",
                cluster="store_id",
                end=None,
                allocation=EVEN,
                plan=sequential,
            ),
            clustered,
            POPULATIONS,
            **proof,
        ),
        "sequential, no end": native(
            definitions([MEAN], trigger="saw_surface", end=None, allocation=EVEN, plan=sequential),
            rows,
            POPULATIONS,
            **proof,
        ),
        "nobody triggered": native(
            definitions(trigger="saw_surface"), unit_site(), POPULATIONS, **proof
        ),
        "no control user triggered": native(
            definitions(trigger="saw_surface", allocation=EVEN),
            uneven_trigger_site(60),
            POPULATIONS,
            **proof,
        ),
    }


@call(
    "refusals.arms",
    "no control arm, no treatment arm, nobody enrolled, a control group that is not there",
)
def refusals_arms() -> Any:
    return {
        "only control": native(definitions(), unit_site(arms=("control",))),
        "only treatment": native(definitions(), unit_site(arms=("treatment",))),
        "nobody enrolled": native(definitions(), background()),
        "no events at all": native(definitions(), []),
        "control group not enrolled": native(definitions(control_group="holdout"), unit_site()),
        "control group is the treatment": native(
            definitions(control_group="treatment"), unit_site()
        ),
    }


@call("refusals.values", "an undeclared metric, a metric outside the plan, a NULL value")
def refusals_values() -> Any:
    nulls = unit_site()
    next(row for row in nulls if row["event"] == "revenue")["value"] = None
    return {
        "undeclared": native(
            definitions(),
            unit_site(),
            {"unknown": ("nope", {}), "empty": ("", {}), "case": ("Revenue", {})},
        ),
        "outside the plan": native(definitions(plan={"primary": "revenue"}), unit_site()),
        "null value": native(definitions(), nulls),
    }


@call(
    "refusals.argument_types", "wrong types for each argument, a closed reader, a mismatched pair"
)
def refusals_argument_types() -> Any:
    def body(experiment: Any, reader: Any, con: Any) -> Any:
        def read(*args: Any, **options: Any) -> Any:
            return observe(lambda: sitewide(*args, **options))

        out = {
            "metric None": read(experiment, reader, None),
            "metric int": read(experiment, reader, 3),
            "metric list": read(experiment, reader, ["revenue"]),
            "arm int": read(experiment, reader, "revenue", arm=3),
            "alpha str": read(experiment, reader, "revenue", alpha="0.05"),
            "alpha None": read(experiment, reader, "revenue", alpha=None),
            "alpha Decimal": read(experiment, reader, "revenue", alpha=Decimal("0.05")),
            "population int": read(experiment, reader, "revenue", population=1),
            "population list": read(experiment, reader, "revenue", population=["assigned"]),
            "experiment and reader swapped": read(reader, experiment, "revenue"),
            "experiment None": read(None, reader, "revenue"),
            "reader None": read(experiment, None, "revenue"),
            "reader is the connection": read(experiment, con, "revenue"),
            "arm positional": read(experiment, reader, "revenue", "treatment"),
            "unknown keyword": read(experiment, reader, "revenue", confidence=0.95),
            "metric missing": read(experiment, reader),
            "metric by keyword": read(experiment, reader, metric="revenue"),
            "reader of another binding": native(
                definitions(), unit_site(), lambda _, other, __: read(experiment, other, "revenue")
            ),
        }
        reader.close()
        out["closed reader"] = read(experiment, reader, "revenue")
        out["closed reader, bad alpha"] = read(experiment, reader, "revenue", alpha=2.0)
        return out

    return native(definitions(), unit_site(), body)


@call("refusals.precedence", "which refusal is reported when a request has several faults")
def refusals_precedence() -> Any:
    bad = {"alpha": 2.0, "population": "all", "arm": "nope"}
    frame_experiment, frame_reader = from_frame(
        pl.DataFrame(unit_summary(cohort())),
        shape="summary",
        unit="user_id",
        group="group",
        control="control",
        metrics=[MetricSpec(name="revenue")],
    )
    kinds = [
        MEAN,
        RATIO,
        *(
            k
            for k in REFUSED_KINDS
            if k["name"] in ("windowed", "winsorized_windowed", "quantile", "conversion")
        ),
    ]
    clustered = definitions(kinds, cluster="store_id", trigger="saw_surface")
    return {
        "frame": ask(
            frame_experiment,
            frame_reader,
            {
                "alpha, population, metric": ("nope", bad),
                "population, metric": ("nope", {"population": "all"}),
                "metric": ("nope", {}),
            },
        ),
        "definitions": native(
            definitions(kinds),
            unit_site(),
            {
                "alpha, population, metric, arm": ("nope", bad),
                "population, metric, arm": ("nope", {"population": "all", "arm": "nope"}),
                "metric, arm": ("nope", {"arm": "nope"}),
                "windowed, arm": ("windowed", {"arm": "nope"}),
                "winsorized and windowed": ("winsorized_windowed", {}),
                "windowed, triggered without a trigger": ("windowed", {"population": "triggered"}),
                "arm, triggered without a trigger": (
                    "revenue",
                    {"population": "triggered", "arm": "nope"},
                ),
            },
        ),
        "cluster and trigger": native(
            clustered,
            event_rows(cohort(per_arm=40, stores=10), background(), trigger=True),
            {
                "quantile, triggered": ("quantile", {"population": "triggered"}),
                "conversion, triggered": ("conversion", {"population": "triggered"}),
                "windowed, triggered": ("windowed", {"population": "triggered"}),
                "mean, triggered, arm": ("revenue", {"population": "triggered", "arm": "nope"}),
            },
            source_snapshot_evidence=evidence(),
        ),
        "one cluster and an unknown arm": native(
            definitions(cluster="store_id"),
            stores_site(1, 1, 30),
            {"arm": ("revenue", {"arm": "nope"})},
        ),
        "one cluster and a size gap": native(
            definitions(cluster="store_id"),
            cluster_site({"control": 30, "treatment": 60}, {"control": 1, "treatment": 1}),
            {"mean": BOTH["mean"]},
        ),
        "size gap and a negative baseline": native(
            definitions(cluster="store_id"),
            event_rows(
                flat(cohort(per_arm={"control": 50, "treatment": 70}, stores=10), lambda i, u: -5.0)
            ),
            {"mean": BOTH["mean"]},
        ),
    }


# --------------------------------------------------------------------------------------
# frames.* and paths.*: each dataframe library, and each public way data comes in
# --------------------------------------------------------------------------------------

FRAME_METRICS = [
    MetricSpec(name="revenue"),
    MetricSpec(
        name="revenue_per_session", type="ratio", numerator="revenue", denominator="sessions"
    ),
]


def summary_binding(frame: Any, **options: Any) -> tuple[Any, Any]:
    return from_frame(
        frame,
        shape="summary",
        unit="user_id",
        group="group",
        control="control",
        metrics=FRAME_METRICS,
        **options,
    )


def unit_panel(units: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Two days per unit: the unit-panel shape of the same purchases and sessions."""
    rows = []
    for unit in units:
        exposed = dt.date(2025, 3, 1) + dt.timedelta(days=unit["day"])
        for day in range(2):
            rows.append(
                {
                    "user_id": unit["user"],
                    "group": unit["arm"],
                    "date": exposed + dt.timedelta(days=day),
                    "exposure_date": exposed,
                    "revenue": math.fsum(
                        v for hours, v in unit["revenue"] if (hours >= 15) == bool(day)
                    ),
                    "sessions": math.fsum(v for _, v in unit["sessions"]) if day == 0 else 0.0,
                }
            )
    return rows


@call(
    "frames.unit_summary", "a unit summary from polars, pandas and pyarrow: sitewide refuses each"
)
def frames_unit_summary() -> Any:
    rows = unit_summary(cohort(never_trigger_every=3))
    libraries = {
        "polars": pl.DataFrame(rows),
        "pandas": pd.DataFrame(rows),
        "pyarrow": pa.Table.from_pylist(rows),
    }
    return {name: ask(*summary_binding(frame), EVERY) for name, frame in libraries.items()}


@call("frames.warehouse_load", "the event table loaded from polars, pandas, pyarrow and plain rows")
def frames_warehouse_load() -> Any:
    rows = unit_site()
    arrow = table(rows)
    loaded = {
        "pyarrow": arrow,
        "polars": pl.from_arrow(arrow),
        "pandas": arrow.to_pandas(),
    }

    def read(data: Any) -> Any:
        with TemporaryDirectory() as directory:
            Path(directory, "definitions.yaml").write_text(
                json.dumps(definitions()), encoding="utf-8"
            )
            con = connect()
            try:
                con.create_table("events", data)
                experiment, reader = from_definitions(directory, con, experiment_name="exp")
                with reader:
                    return ask(experiment, reader, BOTH)
            finally:
                con.disconnect()

    out = {name: attempt(lambda d=data: read(d)) for name, data in loaded.items()}
    out["beyond_1e-9"] = {name: gaps(out["pyarrow"], out[name]) for name in ("polars", "pandas")}
    return out


@call(
    "paths.unit",
    "the same units through warehouse definitions and an adopted artifact, both populations",
)
def paths_unit() -> Any:
    return both_paths(
        definitions(trigger="saw_surface", allocation=EVEN),
        trigger_site(),
        EVERY,
        source_snapshot_evidence=evidence(),
    )


@call(
    "paths.cluster",
    "the same stores through warehouse definitions and an adopted artifact, three arms",
)
def paths_cluster() -> Any:
    requests = {
        "mean.treatment_a": ("revenue", {"arm": "treatment_a"}),
        "ratio.treatment_b": ("revenue_per_session", {"arm": "treatment_b"}),
        "mean.omitted": ("revenue", {}),
    }
    return both_paths(definitions(cluster="store_id"), cluster_site(**THREE_ARMS), requests)


@call(
    "paths.no_snapshot_evidence",
    "definitions bound without snapshot evidence, then published and adopted",
)
def paths_no_snapshot_evidence() -> Any:
    return both_paths(definitions(), unit_site(), BOTH)


@call(
    "paths.refused", "unit summary, unit panel, switchback panel and moments: no site total to read"
)
def paths_refused() -> Any:
    units = cohort(never_trigger_every=3)
    summary = summary_binding(pl.DataFrame(unit_summary(units)))
    with TemporaryDirectory() as directory:
        path = Path(directory, "moments.parquet")
        export_moments(*summary, path)
        moment_rows = pl.read_parquet(path).to_dicts()
    switchback = [
        {
            "unit": f"market{market}",
            "cycle": cycle,
            "period": period,
            "step": 0,
            "group": "treatment" if (market + cycle + period) % 2 else "control",
            "revenue": float(10 + market + 2 * cycle + period),
        }
        for market in range(4)
        for cycle in range(6)
        for period in range(2)
    ]
    assignment = SwitchbackAssignment(
        sequence=IndependentBernoulliOrder(probability_ct=0.5),
        window=SwitchbackWindow(
            washout_steps=0, observation_steps=1, carryover_order=0, burnout_steps=0
        ),
    )
    bindings = {
        "from_unit_summary": lambda: summary,
        "from_unit_panel": lambda: from_frame(
            pl.DataFrame(unit_panel(units)),
            shape="panel",
            unit="user_id",
            group="group",
            date="date",
            exposure_date="exposure_date",
            control="control",
            metrics=FRAME_METRICS,
        ),
        "from_switchback_panel": lambda: from_switchback_frame(
            pl.DataFrame(switchback),
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics=[MetricSpec(name="revenue")],
            identification=Randomized(control_group="control", allocation=EVEN),
            assignment=assignment,
        ),
        "from_moments": lambda: from_moments(moment_rows, metrics=FRAME_METRICS, control="control"),
        "from_unit_summary, triggered plan": lambda: summary_binding(
            pl.DataFrame(unit_summary(units)), plan=AnalysisPlan(primary="revenue")
        ),
    }
    out = {}
    for name, bind in bindings.items():
        try:
            experiment, reader = bind()
        except Exception as error:
            out[name] = {"bind": {"$raised": raised(error)}}
            continue
        requests = {
            **POPULATIONS,
            "unknown metric": ("nope", {}),
            "bad alpha": ("revenue", {"alpha": 0}),
        }
        out[name] = ask(experiment, reader, requests)
    return out


@call(
    "paths.artifact_extensions", "which published extensions an artifact needs for each population"
)
def paths_artifact_extensions() -> Any:
    sets = {
        "site_volume, trigger_population, assignment_counts": ALL_KINDS,
        "site_volume": ("site_volume",),
        "site_volume, trigger_population": ("site_volume", "trigger_population"),
        "site_volume, assignment_counts": ("site_volume", "assignment_counts"),
        "trigger_population, assignment_counts": ("trigger_population", "assignment_counts"),
        "none": (),
    }
    requests = {**POPULATIONS, "ratio": BOTH["ratio"], "unknown metric": ("nope", {})}

    def body(experiment: Any, reader: Any, con: Any) -> Any:
        return {
            label: adopted(experiment, reader, con, requests, kinds)
            for label, kinds in sets.items()
        }

    return native(
        definitions(trigger="saw_surface"),
        trigger_site(),
        body,
        source_snapshot_evidence=evidence(),
    )


@call(
    "paths.artifact_extensions_cluster",
    "a clustered artifact with and without its cluster identity",
)
def paths_artifact_extensions_cluster() -> Any:
    sets = {
        "site_volume, cluster_identity, assignment_counts": ALL_KINDS,
        "site_volume, cluster_identity": ("site_volume", "cluster_identity"),
        "site_volume": ("site_volume",),
    }

    def body(experiment: Any, reader: Any, con: Any) -> Any:
        return {
            label: adopted(experiment, reader, con, BOTH, kinds) for label, kinds in sets.items()
        }

    return native(definitions(cluster="store_id"), cluster_site(), body)


@call(
    "paths.artifact_with_other_kinds",
    "an artifact of an experiment that also declares a conversion, retention or quantile metric",
)
def paths_artifact_with_other_kinds() -> Any:
    by_name = {kind["name"]: kind for kind in REFUSED_KINDS}
    out = {}
    for name in ("conversion", "retention", "quantile"):
        requests = {"mean": BOTH["mean"], name: (name, {})}

        def body(experiment: Any, reader: Any, con: Any, requests: Any = requests) -> Any:
            catalog = unit_day_artifact_extension_catalog(artifact_context(experiment, reader))
            return {
                "catalogued": sorted(
                    f"{entry.request.kind}:{','.join(getattr(entry.request, 'metric_names', ()))}"
                    for entry in catalog
                ),
                "definitions": ask(experiment, reader, requests),
                "artifact": adopted(experiment, reader, con, requests),
            }

        out[name] = native(definitions([MEAN, by_name[name]]), unit_site(), body)
    return out


# --------------------------------------------------------------------------------------
# edges.*: missing data and numeric edges, through the warehouse
# --------------------------------------------------------------------------------------


@call(
    "edges.missing_values",
    "NULL fact values under each declared policy, for a sum, a count and a ratio",
)
def edges_missing_values() -> Any:
    def site(*nulled: str) -> list[dict[str, Any]]:
        rows = unit_site()
        for name in nulled:
            # One enrolled user's value and one bystander's: an arm outcome and site volume.
            next(r for r in rows if r["event"] == name and r["user_id"].startswith("u"))[
                "value"
            ] = None
            next(r for r in rows if r["event"] == name and r["user_id"].startswith("bg"))[
                "value"
            ] = None
        return rows

    def defs(**policies: str) -> dict[str, Any]:
        facts = [
            {**fact, **({"missing": policies[fact["name"]]} if fact["name"] in policies else {})}
            for fact in FACTS
        ]
        kinds = [MEAN, metric("count", aggregation="count"), RATIO]
        return definitions(kinds, facts=facts)

    requests = {"sum": ("revenue", {}), "count": ("count", {}), "ratio": BOTH["ratio"]}
    one = {"ratio": BOTH["ratio"]}
    return {
        "no nulls": native(defs(), site(), requests),
        "revenue null, error": native(defs(), site("revenue"), requests),
        "revenue null, zero": native(defs(revenue="zero"), site("revenue"), requests),
        "revenue null, skip": native(defs(revenue="skip"), site("revenue"), requests),
        "sessions null, error": native(defs(), site("sessions"), requests),
        "sessions null, zero": native(defs(sessions="zero"), site("sessions"), one),
        "sessions null, skip": native(defs(sessions="skip"), site("sessions"), one),
        "both null, revenue skip only": native(
            defs(revenue="skip"), site("revenue", "sessions"), one
        ),
        "both null, both skip": native(
            defs(revenue="skip", sessions="skip"), site("revenue", "sessions"), one
        ),
    }


@call(
    "edges.null_outside_scope",
    "a NULL value outside the window or the fact does not refuse the read",
)
def edges_null_outside_scope() -> Any:
    def site(*extra: dict[str, Any]) -> list[dict[str, Any]]:
        return [*unit_site(), *extra]

    after = dt.datetime(2025, 3, 20, 12)
    before = dt.datetime(2025, 2, 20, 12)
    inside = START + dt.timedelta(days=2)
    return {
        "bystander, after the window": native(definitions(), site(event(after, "late", "revenue"))),
        "bystander, before the window": native(
            definitions(), site(event(before, "early", "revenue"))
        ),
        "bystander, inside the window": native(
            definitions(), site(event(inside, "inside", "revenue"))
        ),
        "enrolled user, after the window": native(
            definitions(), site(event(after, "u0_000", "revenue"))
        ),
        "enrolled user, before the window": native(
            definitions(), site(event(before, "u0_000", "revenue"))
        ),
    }


@call("edges.units_without_events", "enrolled users with no purchase, no session, or neither")
def edges_units_without_events() -> Any:
    def site(change: Callable[[dict[str, Any]], None]) -> list[dict[str, Any]]:
        units = cohort()
        for unit in units:
            change(unit)
        return event_rows(units, background())

    def no_sessions_in(arm: str) -> Callable[[dict[str, Any]], None]:
        return lambda unit: unit.update(sessions=[]) if unit["arm"] == arm else None

    return {
        "nobody buys": native(definitions(), site(lambda unit: unit.update(revenue=[]))),
        "control has no sessions": native(definitions(), site(no_sessions_in("control"))),
        "treatment has no sessions": native(definitions(), site(no_sessions_in("treatment"))),
        "nobody has sessions": native(definitions(), site(lambda unit: unit.update(sessions=[]))),
        "enrolled users only, no events": native(
            definitions(), [row for row in unit_site() if row["event"] == "enrolled"]
        ),
    }


@call("edges.integers_above_2_53", "neighbouring integers above 2**53 as purchase values")
def edges_integers_above_2_53() -> Any:
    units = flat(cohort(), lambda i, u: 2**53 + 2 * i + (64 if u["arm"] == "treatment" else 0))
    odd = flat(cohort(), lambda i, u: 2**53 + 1 + i + (64 if u["arm"] == "treatment" else 0))
    return {
        "bigint column, even": native(definitions(), table(event_rows(units), value=pa.int64())),
        "bigint column, odd and even": native(
            definitions(), table(event_rows(odd), value=pa.int64())
        ),
        "double column": native(
            definitions(), event_rows(flat(cohort(), lambda i, u: float(2**53 + 2 * i)))
        ),
        "decimal column": native(
            definitions(),
            table(
                [
                    {**r, "value": None if r["value"] is None else Decimal(r["value"])}
                    for r in event_rows(odd)
                ],
                value=pa.decimal128(20, 0),
            ),
        ),
    }


@call("edges.decimals", "purchase values in a DECIMAL column, beside the same values as doubles")
def edges_decimals() -> Any:
    rows = unit_site()
    as_decimal = [
        {**row, "value": None if row["value"] is None else Decimal(str(row["value"]))}
        for row in rows
    ]
    out = {
        "double": native(definitions(), rows),
        "decimal(18,2)": native(definitions(), table(as_decimal, value=pa.decimal128(18, 2))),
        "decimal(38,10)": native(definitions(), table(as_decimal, value=pa.decimal128(38, 10))),
    }
    out["beyond_1e-9"] = {name: gaps(out["double"], out[name]) for name in out if name != "double"}
    return out


@call("edges.large_offset", "small differences on a large common offset")
def edges_large_offset() -> Any:
    def site(offset: float) -> list[dict[str, Any]]:
        return event_rows(
            flat(
                cohort(),
                lambda i, u: offset + (i % 7) * 0.25 + (1.0 if u["arm"] == "treatment" else 0.0),
            )
        )

    return {
        "0": native(definitions(), site(0.0)),
        "1e9": native(definitions(), site(1e9)),
        "1e12": native(definitions(), site(1e12)),
        "1e15": native(definitions(), site(1e15)),
        "-1e12": native(definitions(), site(-1e12)),
    }


@call("edges.near_overflow", "values whose sums or squares approach the largest double")
def edges_near_overflow() -> Any:
    def site(scale: float) -> list[dict[str, Any]]:
        return event_rows(
            flat(cohort(), lambda i, u: scale * (1 + i % 3 + (1 if u["arm"] == "treatment" else 0)))
        )

    return {
        "1e150": native(definitions(), site(1e150)),
        "1e154": native(definitions(), site(1e154)),
        "1e160": native(definitions(), site(1e160)),
        "1e306": native(definitions(), site(1e306)),
        "1e308": native(definitions(), site(1e308)),
        "1e-160": native(definitions(), site(1e-160)),
        "5e-324": native(definitions(), site(5e-324)),
    }


@call("edges.row_order", "the same event rows in another order")
def edges_row_order() -> Any:
    rows = unit_site()
    shuffled = list(rows)
    random.Random(1).shuffle(shuffled)
    clustered = cluster_site()
    clustered_shuffled = list(clustered)
    random.Random(2).shuffle(clustered_shuffled)
    cluster = definitions(cluster="store_id")
    out = {
        "unit, as built": native(definitions(), rows),
        "unit, reversed": native(definitions(), rows[::-1]),
        "unit, shuffled": native(definitions(), shuffled),
        "cluster, as built": native(cluster, clustered),
        "cluster, shuffled": native(cluster, clustered_shuffled),
    }
    out["beyond_1e-9"] = {
        "unit, reversed": gaps(out["unit, as built"], out["unit, reversed"]),
        "unit, shuffled": gaps(out["unit, as built"], out["unit, shuffled"]),
        "cluster, shuffled": gaps(out["cluster, as built"], out["cluster, shuffled"]),
    }
    return out


@call("edges.signed_totals", "negative purchase values: a negative lift, a negative site total")
def edges_signed_totals() -> Any:
    def site(
        control: float, treatment: float, bystander: float | None = None
    ) -> list[dict[str, Any]]:
        return exact_site(control, treatment, bystander)

    return {
        "negative lift, positive baseline": native(definitions(), site(8.0, 5.0)),
        "refunds in treatment only": native(definitions(), site(0.0, -2.0, 500.0)),
        "all values negative": native(definitions(), site(-5.0, -7.0)),
        "negative site total, positive lift": native(definitions(), site(-5.0, -3.0)),
        "zero lift": native(definitions(), site(4.0, 4.0)),
        "zero everywhere": native(definitions(), site(0.0, 0.0)),
    }


@call(
    "edges.window",
    "events at the window's edges, late enrollment, a later observation end, a day boundary",
)
def edges_window() -> Any:
    edges = [
        event(dt.datetime(2025, 2, 28, 23, 59, 59), "before", "revenue", 1000.0),
        event(dt.datetime(2025, 3, 1, 0, 0), "first", "revenue", 70.0),
        event(dt.datetime(2025, 3, 10, 23, 59, 59), "last", "revenue", 300.0),
        event(dt.datetime(2025, 3, 11, 0, 0), "after", "revenue", 2000.0),
    ]
    units = cohort()
    late = cohort()
    late[0]["revenue"] = [(24 * 12, 500.0)]  # a control user's purchase after the end day
    late[1]["day"] = 12  # a control user enrolled after the end day
    late[31]["revenue"] = [(2, 9.0), (24 * 3, 40.0)]  # day 7 + 3: on the end day
    one = {"mean": BOTH["mean"]}
    return {
        "no edge events": native(definitions(), event_rows(units), one),
        "edge events": native(definitions(), event_rows(units, edges), one),
        "edge events, no end": native(definitions(end=None), event_rows(units, edges), one),
        "edge events, UTC-08:00": native(
            definitions(day_boundary="UTC-08:00"), event_rows(units, edges), one
        ),
        "edge events, UTC+05:30": native(
            definitions(day_boundary="UTC+05:30"), event_rows(units, edges), one
        ),
        "late users": native(definitions(), event_rows(late)),
        "late users, observation end later": native(
            definitions(observation_end="2025-03-20"), event_rows(late)
        ),
        "late users, no end": native(definitions(end=None), event_rows(late)),
        "end at a time of day": native(
            definitions(end="2025-03-10T12:00:00"), event_rows(units, edges), one
        ),
        "start at a time of day": native(
            definitions(start="2025-03-01T12:00:00"), event_rows(units, edges), one
        ),
        "one-day window": native(definitions(end="2025-03-01"), event_rows(units, edges), one),
        "end before start": native(definitions(end="2025-02-20"), event_rows(units, edges), one),
    }


@call("edges.tiny_arms", "arms of one and two users")
def edges_tiny_arms() -> Any:
    def site(control: int, treatment: int, **options: Any) -> list[dict[str, Any]]:
        return unit_site(
            per_arm={"control": control, "treatment": treatment}, buy_rate=1.0, **options
        )

    return {
        "1 vs 30": native(definitions(), site(1, 30)),
        "30 vs 1": native(definitions(), site(30, 1)),
        "2 vs 2": native(definitions(), site(2, 2)),
        "1 vs 1": native(definitions(), site(1, 1)),
    }


@call(
    "edges.repeated_exposure", "users enrolled twice in one arm, and in two arms under each policy"
)
def edges_repeated_exposure() -> Any:
    rows = trigger_site()
    again = [*rows, event(START + dt.timedelta(days=3), "u0_001", "enrolled", None, "control")]
    mixed = [*rows, event(START + dt.timedelta(days=3), "u0_001", "enrolled", None, "treatment")]
    defs = definitions(trigger="saw_surface")
    out = {"same arm twice": native(defs, again, POPULATIONS, source_snapshot_evidence=evidence())}
    for policy in ("error", "warn", "exclude"):
        out[f"two arms, {policy}"] = native(
            defs,
            mixed,
            POPULATIONS,
            source_snapshot_evidence=evidence(),
            on_mixed_assignment=policy,
        )
    return out


# --------------------------------------------------------------------------------------
# state.*: sequences over a published artifact, each step and what it carries to the next
# --------------------------------------------------------------------------------------

TRIGGERED_MEAN = {"assigned": POPULATIONS["assigned"], "triggered": POPULATIONS["triggered"]}


def _raw_id(experiment: Any, reader: Any) -> Any:
    """The unreshaped snapshot id of an assigned read, for comparing two steps; never recorded."""
    return sitewide(experiment, reader, "revenue").snapshot_id


@call(
    "state.artifact_sequence",
    "publish site volume, adopt, refuse triggered, republish, recover, change the source, close",
)
def state_artifact_sequence() -> Any:
    def body(experiment: Any, reader: Any, con: Any) -> Any:
        out: dict[str, Any] = {"1 definitions": ask(experiment, reader, TRIGGERED_MEAN)}
        store, first, context = publish(experiment, reader, con, ("site_volume",))
        first_experiment, first_reader = from_unit_day_artifact(
            store, first, expected_context=context
        )
        out["2 site volume only"] = ask(first_experiment, first_reader, TRIGGERED_MEAN)
        _, second, _ = publish(experiment, reader, con, ALL_KINDS)
        second_experiment, second_reader = from_unit_day_artifact(
            store, second, expected_context=context
        )
        out["3 republished"] = ask(second_experiment, second_reader, TRIGGERED_MEAN)
        out["3 first reference still reads"] = ask(first_experiment, first_reader, TRIGGERED_MEAN)
        out["carried"] = {
            "generations share a snapshot id": _raw_id(first_experiment, first_reader)
            == _raw_id(second_experiment, second_reader),
            "one generation, two reads share a snapshot id": _raw_id(
                second_experiment, second_reader
            )
            == _raw_id(second_experiment, second_reader),
        }
        con.raw_sql("UPDATE events SET value = value * 2 WHERE event = 'revenue'")
        out["4 source doubled, definitions"] = ask(experiment, reader, TRIGGERED_MEAN)
        out["4 source doubled, adopted reader"] = ask(
            second_experiment, second_reader, TRIGGERED_MEAN
        )
        again_experiment, again_reader = from_unit_day_artifact(
            store, second, expected_context=context
        )
        out["4 source doubled, adopted again"] = ask(again_experiment, again_reader, TRIGGERED_MEAN)
        _, third, _ = publish(experiment, reader, con, ALL_KINDS)
        third_experiment, third_reader = from_unit_day_artifact(
            store, third, expected_context=context
        )
        out["5 published after the change"] = ask(third_experiment, third_reader, TRIGGERED_MEAN)
        for item in (first_reader, second_reader, again_reader, third_reader):
            item.close()
        out["6 closed reader"] = ask(third_experiment, third_reader, TRIGGERED_MEAN)
        out["6 definitions still read"] = ask(
            experiment, reader, {"assigned": POPULATIONS["assigned"]}
        )
        return out

    return native(
        definitions(trigger="saw_surface", allocation=EVEN),
        trigger_site(),
        body,
        source_snapshot_evidence=evidence(),
    )


@call(
    "state.artifact_refresh",
    "a refresh of a published artifact, read beside the generation it replaced",
)
def state_artifact_refresh() -> Any:
    def body(experiment: Any, reader: Any, con: Any) -> Any:
        store, first, context = publish(experiment, reader, con)
        first_experiment, first_reader = from_unit_day_artifact(
            store, first, expected_context=context
        )
        out: dict[str, Any] = {
            "1 first generation": ask(first_experiment, first_reader, TRIGGERED_MEAN)
        }
        con.raw_sql("UPDATE events SET value = value + 1 WHERE event = 'revenue'")
        try:
            _, refreshed, _ = publish(experiment, reader, con, refresh_of=first)
        except Exception as error:
            out["2 refresh"] = {"$raised": raised(error)}
            return out
        refreshed_experiment, refreshed_reader = from_unit_day_artifact(
            store, refreshed, expected_context=context
        )
        out["2 refreshed generation"] = ask(refreshed_experiment, refreshed_reader, TRIGGERED_MEAN)
        out["3 first generation, open reader"] = ask(first_experiment, first_reader, TRIGGERED_MEAN)
        try:
            stale_experiment, stale_reader = from_unit_day_artifact(
                store, first, expected_context=context
            )
            out["3 first generation, adopted again"] = ask(
                stale_experiment, stale_reader, TRIGGERED_MEAN
            )
        except Exception as error:
            out["3 first generation, adopted again"] = {"adopt": {"$raised": raised(error)}}
        out["carried"] = {
            "refresh keeps the artifact id": str(first.artifact_id) == str(refreshed.artifact_id),
            "refresh keeps the generation id": str(first.generation_id)
            == str(refreshed.generation_id),
        }
        return out

    return native(
        definitions(trigger="saw_surface", allocation=EVEN),
        trigger_site(),
        body,
        source_snapshot_evidence=evidence(),
    )


@call(
    "state.artifact_edited", "published relations edited after publication: each one sitewide reads"
)
def state_artifact_edited() -> Any:
    edits = {
        "site_volume": "UPDATE {t} SET sum_value = sum_value + 1",
        "site_volume, a day removed": "DELETE FROM {t} WHERE ds = DATE '2025-03-02'",
        "exposures": "UPDATE {t} SET group_id = 'control' WHERE group_id = 'treatment'",
        "measure_stats": "DELETE FROM {t} WHERE ds = DATE '2025-03-02'",
        "trigger_population": "DELETE FROM {t} WHERE unit_id = 'u0_001'",
        "assignment_counts": "DELETE FROM {t}",
    }

    def body(experiment: Any, reader: Any, con: Any) -> Any:
        out = {}
        for label, statement in edits.items():
            role = label.split(",")[0]
            store, reference, context = publish(experiment, reader, con)
            open_experiment, open_reader = from_unit_day_artifact(
                store, reference, expected_context=context
            )
            before = ask(open_experiment, open_reader, TRIGGERED_MEAN)
            relation = next(
                name
                for name in con.list_tables(database="sitewide_artifacts")
                if name.startswith(f"ud_{str(reference.artifact_id)[:8]}") and name.endswith(role)
            )
            con.raw_sql(statement.format(t=f'sitewide_artifacts."{relation}"'))
            step: dict[str, Any] = {"1 before": before}
            step["2 reader opened before the edit"] = ask(
                open_experiment, open_reader, TRIGGERED_MEAN
            )
            try:
                new_experiment, new_reader = from_unit_day_artifact(
                    store, reference, expected_context=context
                )
                step["3 adopted after the edit"] = ask(new_experiment, new_reader, TRIGGERED_MEAN)
            except Exception as error:
                step["3 adopted after the edit"] = {"adopt": {"$raised": raised(error)}}
            out[label] = step
        return out

    return native(
        definitions(trigger="saw_surface", allocation=EVEN),
        trigger_site(),
        body,
        source_snapshot_evidence=evidence(),
    )


@call("state.repeated_reads", "one reader asked five times, populations and metrics interleaved")
def state_repeated_reads() -> Any:
    def body(experiment: Any, reader: Any, con: Any) -> Any:
        sequence = [
            ("1 mean", "revenue", {}),
            ("2 ratio, triggered", "revenue_per_session", {"population": "triggered"}),
            ("3 mean again", "revenue", {}),
            ("4 mean, triggered", "revenue", {"population": "triggered"}),
            ("5 mean, a third time", "revenue", {}),
        ]
        out = {
            label: observe(lambda m=m, o=o: sitewide(experiment, reader, m, **o))
            for label, m, o in sequence
        }
        out["carried"] = {
            "first and third equal": out["1 mean"] == out["3 mean again"],
            "first and fifth equal": out["1 mean"] == out["5 mean, a third time"],
        }
        return out

    return native(
        definitions(trigger="saw_surface", allocation=EVEN),
        trigger_site(),
        body,
        source_snapshot_evidence=evidence(),
    )


# --------------------------------------------------------------------------------------
# combos.*: sitewide beside the other units its guide and reference page name
# --------------------------------------------------------------------------------------


@call(
    "combos.plan",
    "the plan's alpha, roles, multiplicity and a sequential plan leave an assigned read alone",
)
def combos_plan() -> Any:
    direction = {"preferred_direction": "increase"}
    kinds = [{**MEAN, **direction}, {**RATIO, **direction}]
    plans = {
        "secondaries": {"secondaries": ["revenue", "revenue_per_session"]},
        "primary and guardrail, alpha 0.01": {
            "primary": "revenue",
            "guardrails": [{"metric": "revenue_per_session", "margin": 0.1}],
            "alpha": 0.01,
        },
        "two primaries, one-sided": {
            "primary": ["revenue", "revenue_per_session"],
            "alternative": "greater",
        },
        "sequential": {
            "primary": "revenue",
            "secondaries": ["revenue_per_session"],
            "inference": {"kind": "asymptotic_mean"},
        },
    }
    return {
        label: native(definitions(kinds, plan=plan, allocation=EVEN), unit_site())
        for label, plan in plans.items()
    }


@call(
    "combos.cuped",
    "a metric with a CUPED decision method and a pre-period: sitewide stays unadjusted",
)
def combos_cuped() -> Any:
    covariate = {
        "name": "prior_revenue",
        "kind": "continuous",
        "measure": {"fact": "revenue", "aggregation": "sum"},
    }
    method = {"name": "cuped", "variance_reduction": "cuped", "covariates": [covariate]}
    plan = {"primary": {"metric": "revenue", "decision_method": method}}
    pre = [
        event(START - dt.timedelta(days=3 + index % 4), unit["user"], "revenue", 5.0 + index % 6)
        for index, unit in enumerate(cohort())
    ]
    return {
        "plain plan, pre-period rows": native(
            definitions([MEAN]), [*unit_site(), *pre], {"mean": BOTH["mean"]}
        ),
        "cuped plan": native(
            definitions([MEAN], plan=plan, n_pre_periods=7),
            [*unit_site(), *pre],
            {"mean": BOTH["mean"]},
        ),
    }


@call(
    "combos.multi_arm_triggered",
    "three arms on the triggered population, with a declared allocation",
)
def combos_multi_arm_triggered() -> Any:
    arms = ("control", "a", "b")
    rows = event_rows(
        cohort(per_arm=40, arms=arms, lift={"a": 5.0, "b": 1.0}, never_trigger_every=4),
        background(),
        trigger=True,
    )
    requests = {
        "mean.a": ("revenue", {"population": "triggered", "arm": "a"}),
        "ratio.b": ("revenue_per_session", {"population": "triggered", "arm": "b"}),
        "mean.omitted": ("revenue", {"population": "triggered"}),
        "mean.a.assigned": ("revenue", {"arm": "a"}),
    }
    return both_paths(
        definitions(trigger="saw_surface", allocation={"control": 0.5, "a": 0.25, "b": 0.25}),
        rows,
        requests,
        source_snapshot_evidence=evidence(),
    )


@call(
    "combos.cluster_and_trigger",
    "a clustered experiment that also declares a trigger: assigned reads only",
)
def combos_cluster_and_trigger() -> Any:
    rows = event_rows(
        cohort(per_arm=40, stores=10, never_trigger_every=3), background(), trigger=True
    )
    return both_paths(
        definitions(trigger="saw_surface", cluster="store_id"),
        rows,
        EVERY,
        source_snapshot_evidence=evidence(),
    )


@call(
    "combos.late_trigger",
    "users who trigger after the end day are members; their outcomes stay in the window",
)
def combos_late_trigger() -> Any:
    units = cohort(per_arm=40)
    for index, unit in enumerate(units):
        # A fifth trigger eleven days in (after the end day), a fifth never, the rest at once.
        unit["trigger"] = 24 * 11 if index % 5 == 0 else None if index % 5 == 1 else 0.5
        if index % 5 == 0:
            unit["revenue"] = [*unit["revenue"], (24 * 11 + 1, 100.0)]
    rows = event_rows(units, background(), trigger=True)
    late = SourceSnapshotEvidence(
        observation_cutoff_ts=dt.datetime(2025, 3, 25, tzinfo=UTC),
        complete_through_by_feed={"events": dt.datetime(2025, 3, 25, tzinfo=UTC)},
    )
    return {
        "observation ends with the experiment": native(
            definitions(trigger="saw_surface", allocation=EVEN),
            rows,
            EVERY,
            source_snapshot_evidence=late,
        ),
        "observation ends two weeks later": both_paths(
            definitions(trigger="saw_surface", allocation=EVEN, observation_end="2025-03-24"),
            rows,
            EVERY,
            source_snapshot_evidence=late,
        ),
        "cutoff before the late triggers": native(
            definitions(trigger="saw_surface", allocation=EVEN),
            rows,
            EVERY,
            source_snapshot_evidence=evidence(),
        ),
    }


# --------------------------------------------------------------------------------------
# kernel.*: the data-only kernels of ``increment.estimation.sitewide`` on per-arm moments
# --------------------------------------------------------------------------------------


def total(values: Any) -> float:
    """An exactly rounded sum; where the exact sum overflows, the infinity a plain sum gives."""
    values = list(values)
    try:
        return math.fsum(values)
    except OverflowError:
        return sum(values)


def centered(values: Sequence[float]) -> tuple[float, list[float]]:
    ref = total(values) / len(values)
    return ref, [value - ref for value in values]


def arm(
    group: str,
    y: Sequence[float],
    *,
    den: Sequence[float] | None = None,
    x: Sequence[float] | None = None,
    x_role: str | None = None,
    metric: str = "m",
    study: str = "s",
) -> Any:
    """One arm's centered moments from its rows: units, or clusters when ``x`` holds sizes.

    ``y`` is the outcome (or ratio numerator); ``den`` the ratio denominator, or the cluster
    size once more for a clustered sum metric; ``x`` the cluster size with its ``x_role``.
    """
    ref_y, cy = centered(y)
    fields: dict[str, Any] = {
        "study_id": study,
        "metric": metric,
        "group_id": group,
        "n": len(y),
        "ref_y": ref_y,
        "cy1": total(cy),
        "cy2": total(v * v for v in cy),
    }
    if x is not None:
        ref_x, cx = centered(x)
        fields.update(
            ref_x=ref_x,
            cx1=total(cx),
            cx2=total(v * v for v in cx),
            cxy=total(a * b for a, b in zip(cx, cy, strict=True)),
            x_role=x_role,
        )
    if den is not None:
        ref_den, cd = centered(den)
        fields.update(
            ref_den=ref_den,
            cden1=total(cd),
            cden2=total(v * v for v in cd),
            cyden=total(a * b for a, b in zip(cy, cd, strict=True)),
        )
        if x is not None:
            fields["cxden"] = total(a * b for a, b in zip(cx, cd, strict=True))
    return ArmStats(**fields)


def draws(seed: int, n: int, low: float = 0.0, high: float = 20.0) -> list[float]:
    rng = random.Random(seed)
    return [round(rng.uniform(low, high), 2) for _ in range(n)]


def counts(seed: int, n: int, low: int = 1, high: int = 4) -> list[float]:
    rng = random.Random(seed)
    return [float(rng.randint(low, high)) for _ in range(n)]


def unit_arm(
    group: str, seed: int, n: int, shift: float = 0.0, *, ratio: bool = False, **more: Any
) -> Any:
    """A unit-grain arm of ``n`` seeded outcomes; with ``ratio`` a seeded denominator as well."""
    y = [value + shift for value in draws(seed, n)]
    return arm(group, y, den=counts(seed + 100, n) if ratio else None, **more)


def cluster_arm(
    group: str, seed: int, k: int, shift: float = 0.0, *, ratio: bool = False, **more: Any
) -> Any:
    """A cluster-grain arm of ``k`` clusters: seeded sizes, outcome totals, session totals."""
    rng = random.Random(seed)
    sizes = [float(rng.randint(4, 8)) for _ in range(k)]
    totals = [round(sum(rng.uniform(0, 20) + shift for _ in range(int(m))), 2) for m in sizes]
    sessions = [float(sum(rng.randint(1, 3) for _ in range(int(m)))) for m in sizes]
    return arm(
        group, totals, den=sessions if ratio else sizes, x=sizes, x_role="cluster_size", **more
    )


def built(thunk: Callable[[], Any]) -> Any:
    """A sub-result whose arms may themselves be refused: that refusal, under ``arms``."""
    try:
        return thunk()
    except Exception as error:
        return {"arms": {"$raised": raised(error)}}


def sum_iid(*arms: Any, total: float = 5000.0, **options: Any) -> Any:
    control, target, *others = arms
    return observe(
        lambda: sitewide_impact(
            SitewideContrast.from_iid(control, target, others), site_total_volume=total, **options
        )
    )


def sum_clusters(*arms: Any, total: float = 9000.0, **options: Any) -> Any:
    control, target, *others = arms
    return observe(
        lambda: sitewide_impact(
            SitewideContrast.from_clusters(control, target, others, cluster="store"),
            site_total_volume=total,
            **options,
        )
    )


def ratio_iid(
    *arms: Any, numerator: float = 5000.0, denominator: float = 900.0, **options: Any
) -> Any:
    control, target, *others = arms
    return observe(
        lambda: sitewide_impact_ratio(
            SitewideRatioContrast.from_iid(control, target, others),
            site_total_numerator=numerator,
            site_total_denominator=denominator,
            **options,
        )
    )


def ratio_clusters(
    *arms: Any, numerator: float = 9000.0, denominator: float = 1500.0, **options: Any
) -> Any:
    control, target, *others = arms
    return observe(
        lambda: sitewide_impact_ratio(
            SitewideRatioContrast.from_clusters(control, target, others, cluster="store"),
            site_total_numerator=numerator,
            site_total_denominator=denominator,
            **options,
        )
    )


@call("kernel.sum.units", "sitewide_impact on unit-grain moments: two, three and four arms, alphas")
def kernel_sum_units() -> Any:
    c, t, b, d = (
        unit_arm("c", 1, 50),
        unit_arm("t", 2, 60, 3.0),
        unit_arm("b", 3, 40, 1.0),
        unit_arm("d", 4, 25, -2.0),
    )
    return {
        "two arms": sum_iid(c, t),
        "three arms": sum_iid(c, t, b),
        "four arms": sum_iid(c, t, b, d),
        "four arms, others reordered": sum_iid(c, t, d, b),
        "two arms, alpha 0.1": sum_iid(c, t, alpha=0.1),
        "three arms, alpha 0.001": sum_iid(c, t, b, alpha=0.001),
        "the other arm scored": sum_iid(c, b, t),
        "a negative lift": sum_iid(c, d),
        "a larger site total": sum_iid(c, t, total=5e6),
        "an integer site total": sum_iid(c, t, total=5000),
    }


@call("kernel.sum.clusters", "sitewide_impact on cluster-grain moments: both degrees of freedom")
def kernel_sum_clusters() -> Any:
    c, t, b = cluster_arm("c", 1, 12), cluster_arm("t", 2, 15, 3.0), cluster_arm("b", 3, 14, 1.0)
    return {
        "two arms": sum_clusters(c, t),
        "three arms": sum_clusters(c, t, b),
        "three arms, alpha 0.1": sum_clusters(c, t, b, alpha=0.1),
        "the other arm scored": sum_clusters(c, b, t),
        "equal arms": sum_clusters(cluster_arm("c", 5, 20), cluster_arm("t", 5, 20)),
        "2 and 30 clusters": sum_clusters(cluster_arm("c", 6, 2), cluster_arm("t", 7, 30, 3.0)),
        "30 and 2 clusters": sum_clusters(cluster_arm("c", 6, 30), cluster_arm("t", 7, 2, 3.0)),
        "a third arm of 2 clusters": sum_clusters(c, t, cluster_arm("b", 8, 2, 1.0)),
    }


@call("kernel.ratio.units", "sitewide_impact_ratio on unit-grain moments: two, three and four arms")
def kernel_ratio_units() -> Any:
    c, t, b, d = (
        unit_arm("c", 1, 50, ratio=True),
        unit_arm("t", 2, 60, 3.0, ratio=True),
        unit_arm("b", 3, 40, 1.0, ratio=True),
        unit_arm("d", 4, 25, -2.0, ratio=True),
    )
    return {
        "two arms": ratio_iid(c, t),
        "three arms": ratio_iid(c, t, b),
        "four arms": ratio_iid(c, t, b, d),
        "two arms, alpha 0.1": ratio_iid(c, t, alpha=0.1),
        "the other arm scored": ratio_iid(c, b, t),
        "a negative lift": ratio_iid(c, d),
        "a covariate in the x family": ratio_iid(
            arm("c", draws(1, 50), den=counts(101, 50), x=draws(9, 50), x_role="covariate"), t
        ),
    }


@call(
    "kernel.ratio.clusters",
    "sitewide_impact_ratio on cluster-grain moments: both degrees of freedom",
)
def kernel_ratio_clusters() -> Any:
    c, t, b = (
        cluster_arm("c", 1, 12, ratio=True),
        cluster_arm("t", 2, 15, 3.0, ratio=True),
        cluster_arm("b", 3, 14, 1.0, ratio=True),
    )
    return {
        "two arms": ratio_clusters(c, t),
        "three arms": ratio_clusters(c, t, b),
        "three arms, alpha 0.1": ratio_clusters(c, t, b, alpha=0.1),
        "the other arm scored": ratio_clusters(c, b, t),
        "2 and 30 clusters": ratio_clusters(
            cluster_arm("c", 6, 2, ratio=True), cluster_arm("t", 7, 30, 3.0, ratio=True)
        ),
    }


@call("kernel.contrast", "the normalized contrast each constructor returns, before any site total")
def kernel_contrast() -> Any:
    return {
        "sum, units": attempt(
            lambda: SitewideContrast.from_iid(unit_arm("c", 1, 50), unit_arm("t", 2, 60, 3.0))
        ),
        "sum, clusters": observe(
            lambda: SitewideContrast.from_clusters(
                cluster_arm("c", 1, 12),
                cluster_arm("t", 2, 15, 3.0),
                [cluster_arm("b", 3, 14)],
                cluster="store",
            )
        ),
        "ratio, units": attempt(
            lambda: SitewideRatioContrast.from_iid(
                unit_arm("c", 1, 50, ratio=True), unit_arm("t", 2, 60, 3.0, ratio=True)
            )
        ),
        "ratio, clusters": observe(
            lambda: SitewideRatioContrast.from_clusters(
                cluster_arm("c", 1, 12, ratio=True),
                cluster_arm("t", 2, 15, 3.0, ratio=True),
                cluster="store",
            )
        ),
    }


@call(
    "kernel.refusals.arms", "arms that do not belong in one contrast: metric, study, repeated group"
)
def kernel_refusals_arms() -> Any:
    c, t, b = unit_arm("c", 1, 50), unit_arm("t", 2, 60), unit_arm("b", 3, 40)
    rc, rt = unit_arm("c", 1, 50, ratio=True), unit_arm("t", 2, 60, ratio=True)
    kc, kt = cluster_arm("c", 1, 12), cluster_arm("t", 2, 15)
    return {
        "control of another metric": sum_iid(unit_arm("c", 1, 50, metric="other"), t),
        "control of another study": sum_iid(unit_arm("c", 1, 50, study="other"), t),
        "control and target the same group": sum_iid(c, unit_arm("c", 2, 60)),
        "other arm of another metric": sum_iid(c, t, unit_arm("b", 3, 40, metric="other")),
        "other arm of another study": sum_iid(c, t, unit_arm("b", 3, 40, study="other")),
        "other arm repeats the target": sum_iid(c, t, unit_arm("t", 3, 40)),
        "other arm repeats the control": sum_iid(c, t, unit_arm("c", 3, 40)),
        "other arm twice": sum_iid(c, t, b, unit_arm("b", 4, 40)),
        "metric and study both differ": sum_iid(
            unit_arm("c", 1, 50, metric="other", study="other"), t
        ),
        "ratio: control of another metric": ratio_iid(
            unit_arm("c", 1, 50, ratio=True, metric="other"), rt
        ),
        "ratio: other arm repeats the target": ratio_iid(rc, rt, unit_arm("t", 3, 40, ratio=True)),
        "clusters: control of another study": sum_clusters(
            cluster_arm("c", 1, 12, study="other"), kt
        ),
        "clusters: other arm repeats the control": sum_clusters(kc, kt, cluster_arm("c", 3, 14)),
        "ratio clusters: same group": ratio_clusters(
            cluster_arm("c", 1, 12, ratio=True), cluster_arm("c", 2, 15, ratio=True)
        ),
    }


@call("kernel.refusals.rows", "moment rows of the wrong grain or family for the constructor")
def kernel_refusals_rows() -> Any:
    c, t = unit_arm("c", 1, 50), unit_arm("t", 2, 60)
    rc, rt = unit_arm("c", 1, 50, ratio=True), unit_arm("t", 2, 60, ratio=True)
    kc, kt = cluster_arm("c", 1, 12), cluster_arm("t", 2, 15)
    krc = cluster_arm("c", 1, 12, ratio=True)
    uptake = arm("t", draws(2, 60), den=counts(102, 60), x=counts(202, 60), x_role="uptake_total")
    bare = {"group_id": "c", "n_units": 5.0, "mean": 1.0, "var_mean": 0.1}
    return {
        "sum units: control carries a denominator": sum_iid(rc, t),
        "sum units: target carries a denominator": sum_iid(c, rt),
        "sum units: other arm carries a denominator": sum_iid(
            c, t, unit_arm("b", 3, 40, ratio=True)
        ),
        "sum units: clustered rows": sum_iid(kc, kt),
        "sum clusters: unit rows": sum_clusters(c, t),
        "sum clusters: ratio unit rows": sum_clusters(rc, rt),
        "ratio units: sum rows": ratio_iid(c, t),
        "ratio units: clustered control": ratio_iid(krc, rt),
        "ratio units: clustered other arm": ratio_iid(rc, rt, cluster_arm("b", 3, 14, ratio=True)),
        "ratio units: uptake target": ratio_iid(rc, uptake),
        "ratio clusters: unit rows": ratio_clusters(rc, rt),
        "ratio clusters: sum rows": ratio_clusters(c, t),
        "ratio contrast built without denominators": attempt(
            lambda: SitewideRatioContrast(
                metric="m", control=bare, target={**bare, "group_id": "t"}
            )
        ),
        "one unit in control, sum": sum_iid(arm("c", [4.0]), t),
        "one unit in control, ratio": ratio_iid(arm("c", [4.0], den=[2.0]), rt),
        "one cluster in control, sum": sum_clusters(cluster_arm("c", 1, 1), kt),
        "one cluster in target, ratio": ratio_clusters(krc, cluster_arm("t", 2, 1, ratio=True)),
        "one cluster in the other arm, sum": sum_clusters(kc, kt, cluster_arm("b", 3, 1)),
        "zero denominators in control, ratio": ratio_iid(
            arm("c", draws(1, 50), den=[0.0] * 50), rt
        ),
        "zero sizes in control, clusters": sum_clusters(
            arm("c", draws(1, 12), den=[0.0] * 12, x=[0.0] * 12, x_role="cluster_size"), kt
        ),
    }


@call("kernel.refusals.totals", "site totals that are not finite, and alpha outside (0, 1)")
def kernel_refusals_totals() -> Any:
    c, t = unit_arm("c", 1, 50), unit_arm("t", 2, 60, 3.0)
    rc, rt = unit_arm("c", 1, 50, ratio=True), unit_arm("t", 2, 60, 3.0, ratio=True)
    inf, nan = float("inf"), float("nan")
    return {
        "sum: inf": sum_iid(c, t, total=inf),
        "sum: -inf": sum_iid(c, t, total=-inf),
        "sum: nan": sum_iid(c, t, total=nan),
        "ratio: numerator inf": ratio_iid(rc, rt, numerator=inf),
        "ratio: denominator nan": ratio_iid(rc, rt, denominator=nan),
        "ratio: both nan": ratio_iid(rc, rt, numerator=nan, denominator=nan),
        "sum: alpha 0": sum_iid(c, t, alpha=0.0),
        "sum: alpha 1": sum_iid(c, t, alpha=1.0),
        "sum: alpha nan": sum_iid(c, t, alpha=nan),
        "ratio: alpha 0": ratio_iid(rc, rt, alpha=0.0),
        "ratio: alpha 1.5": ratio_iid(rc, rt, alpha=1.5),
        "sum: alpha 0 and total nan": sum_iid(c, t, total=nan, alpha=0.0),
        "sum: total as text": sum_iid(c, t, total="5000"),
    }


@call(
    "kernel.thresholds.baselines",
    "each baseline on zero and one step to either side, from exact moments",
)
def kernel_thresholds_baselines() -> Any:
    # Control 2, 4, 6 (mean 4); target 6, 8, 10 (mean 8): lift 4 on three units, so V0 = V - 12.
    c, t = arm("c", [2.0, 4.0, 6.0]), arm("t", [6.0, 8.0, 10.0])
    b = arm("b", [3.0, 5.0, 7.0])  # lift 1 on three units: V0 = V - 15 with it enrolled
    # Denominators: control mean 2, target mean 4: D0 = D - 6 and D1 = D0 + 12; N0 = N - 12.
    rc = arm("c", [2.0, 4.0, 6.0], den=[1.0, 2.0, 3.0])
    rt = arm("t", [6.0, 8.0, 10.0], den=[3.0, 4.0, 5.0])
    rd = arm("t", [6.0, 8.0, 10.0], den=[0.5, 1.0, 1.5])  # denominator lift -1: D1 = D0 - 6
    return {
        "V0 = +1": sum_iid(c, t, total=13.0),
        "V0 = 0": sum_iid(c, t, total=12.0),
        "V0 = -1": sum_iid(c, t, total=11.0),
        "V0 = 5e-324": sum_iid(c, t, total=math.nextafter(12.0, 13.0)),
        "V0 = 0 with a third arm": sum_iid(c, t, b, total=15.0),
        "V0 = +1 with a third arm": sum_iid(c, t, b, total=16.0),
        "D0 = +1": ratio_iid(rc, rt, numerator=100.0, denominator=7.0),
        "D0 = 0": ratio_iid(rc, rt, numerator=100.0, denominator=6.0),
        "D0 = -1": ratio_iid(rc, rt, numerator=100.0, denominator=5.0),
        "D1 = +1": ratio_iid(rc, rd, numerator=100.0, denominator=4.0),
        "D1 = 0": ratio_iid(rc, rd, numerator=100.0, denominator=3.0),
        "D1 = -1": ratio_iid(rc, rd, numerator=100.0, denominator=2.0),
        "N0 = +1": ratio_iid(rc, rt, numerator=13.0, denominator=100.0),
        "N0 = 0": ratio_iid(rc, rt, numerator=12.0, denominator=100.0),
        "N0 = -1": ratio_iid(rc, rt, numerator=11.0, denominator=100.0),
        "N0 < 0 and D0 < 0": ratio_iid(rc, rt, numerator=0.0, denominator=0.0),
    }


@call("kernel.thresholds.clusters", "39 and 40 clusters in total, one and two clusters in an arm")
def kernel_thresholds_clusters() -> Any:
    def pair(control: int, target: int) -> Any:
        return cluster_arm("c", 11, control), cluster_arm("t", 12, target, 3.0)

    return {
        "19 + 20": sum_clusters(*pair(19, 20)),
        "20 + 20": sum_clusters(*pair(20, 20)),
        "19 + 20, ratio": ratio_clusters(
            cluster_arm("c", 11, 19, ratio=True), cluster_arm("t", 12, 20, 3.0, ratio=True)
        ),
        "20 + 20, ratio": ratio_clusters(
            cluster_arm("c", 11, 20, ratio=True), cluster_arm("t", 12, 20, 3.0, ratio=True)
        ),
        "13 + 13 + 13": sum_clusters(*pair(13, 13), cluster_arm("b", 13, 13)),
        "13 + 13 + 14": sum_clusters(*pair(13, 13), cluster_arm("b", 13, 14)),
        "2 + 2": sum_clusters(*pair(2, 2)),
        "2 + 1": sum_clusters(*pair(2, 1)),
        "1 + 2": sum_clusters(*pair(1, 2)),
    }


@call(
    "kernel.edges.no_variance",
    "arms without spread: zero standard errors and the fallback degrees of freedom",
)
def kernel_edges_no_variance() -> Any:
    def flat_units(group: str, value: float, n: int = 10, **more: Any) -> Any:
        return arm(group, [value] * n, **more)

    def flat_clusters(group: str, value: float, k: int = 6, *, ratio: bool = False) -> Any:
        sizes = [5.0] * k
        totals = [value * 5.0] * k
        return arm(
            group, totals, den=[10.0] * k if ratio else sizes, x=sizes, x_role="cluster_size"
        )

    return {
        "units, both flat": sum_iid(flat_units("c", 4.0), flat_units("t", 6.0), total=500.0),
        "units, control flat": sum_iid(flat_units("c", 4.0), unit_arm("t", 2, 60), total=5000.0),
        "units, ratio, both flat": ratio_iid(
            flat_units("c", 4.0, den=[2.0] * 10), flat_units("t", 6.0, den=[2.0] * 10)
        ),
        "clusters, both flat": sum_clusters(
            flat_clusters("c", 4.0), flat_clusters("t", 6.0), total=500.0
        ),
        "clusters, control flat": sum_clusters(flat_clusters("c", 4.0), cluster_arm("t", 2, 15)),
        "clusters, target flat": sum_clusters(cluster_arm("c", 1, 12), flat_clusters("t", 12.0)),
        "clusters, ratio, both flat": ratio_clusters(
            flat_clusters("c", 4.0, ratio=True),
            flat_clusters("t", 6.0, ratio=True),
            numerator=500.0,
            denominator=200.0,
        ),
        "clusters, three arms, all flat": sum_clusters(
            flat_clusters("c", 4.0),
            flat_clusters("t", 6.0),
            flat_clusters("b", 5.0, 4),
            total=900.0,
        ),
        "units, zero lift": sum_iid(unit_arm("c", 1, 50), arm("t", draws(1, 50))),
    }


@call(
    "kernel.edges.magnitudes",
    "integers above 2**53, large offsets, values near overflow and underflow",
)
def kernel_edges_magnitudes() -> Any:
    def scaled(scale: float, offset: float = 0.0) -> tuple[Any, Any]:
        return (
            arm("c", [offset + scale * v for v in draws(1, 50)]),
            arm("t", [offset + scale * (v + 3.0) for v in draws(2, 60)]),
        )

    big = float(2**53)
    return {
        "site total 2**53": built(lambda: sum_iid(*scaled(1.0), total=big)),
        "site total 2**53 + 2": built(lambda: sum_iid(*scaled(1.0), total=big + 2.0)),
        "site total 2**53 + 1 as an int": built(lambda: sum_iid(*scaled(1.0), total=2**53 + 1)),
        "outcomes above 2**53": built(
            lambda: sum_iid(
                arm("c", [big + 2.0 * i for i in range(50)]),
                arm("t", [big + 2.0 * i + 64.0 for i in range(60)]),
                total=big * 200,
            )
        ),
        "offset 1e12": built(lambda: sum_iid(*scaled(1.0, 1e12), total=2e14)),
        "offset 1e15": built(lambda: sum_iid(*scaled(1.0, 1e15), total=2e17)),
        "scale 1e150": built(lambda: sum_iid(*scaled(1e150), total=5e153)),
        "scale 1e153": built(lambda: sum_iid(*scaled(1e153), total=5e156)),
        "scale 1e160": built(lambda: sum_iid(*scaled(1e160), total=5e163)),
        "site total 1e308": built(lambda: sum_iid(*scaled(1.0), total=1e308)),
        "site total 1e308, ratio": built(
            lambda: ratio_iid(
                unit_arm("c", 1, 50, ratio=True),
                unit_arm("t", 2, 60, 3.0, ratio=True),
                numerator=1e308,
            )
        ),
        "scale 1e-150": built(lambda: sum_iid(*scaled(1e-150), total=5e-147)),
        "scale 1e-170": built(lambda: sum_iid(*scaled(1e-170), total=5e-167)),
        "a million units": built(
            lambda: sum_iid(
                ArmStats(
                    study_id="s", metric="m", group_id="c", n=10**6, ref_y=4.0, cy1=0.0, cy2=9.0e6
                ),
                ArmStats(
                    study_id="s", metric="m", group_id="t", n=10**6, ref_y=4.01, cy1=0.0, cy2=9.0e6
                ),
                total=1e9,
            )
        ),
    }


@call(
    "kernel.edges.rounding",
    "the same arms with their rows in another order, and scored units rounded",
)
def kernel_edges_rounding() -> Any:
    y_c, y_t = draws(1, 50), [v + 3.0 for v in draws(2, 60)]
    shuffled_c, shuffled_t = list(y_c), list(y_t)
    random.Random(3).shuffle(shuffled_c)
    random.Random(4).shuffle(shuffled_t)
    as_built = sum_iid(arm("c", y_c), arm("t", y_t))
    shuffled = sum_iid(arm("c", shuffled_c), arm("t", shuffled_t))

    def sized(group: str, seed: int, sizes: list[float]) -> Any:
        return arm(
            group, draws(seed, len(sizes), 20, 60), den=sizes, x=sizes, x_role="cluster_size"
        )

    # Fractional cluster sizes make n_enrolled end in .5; scaled_units is its rounding.
    return {
        "as built": as_built,
        "shuffled": shuffled,
        "beyond_1e-9": gaps(as_built, shuffled),
        "15.5 enrolled": sum_clusters(
            sized("c", 5, [2.5, 2.5, 2.5]), sized("t", 6, [4.0, 4.0]), total=2000.0
        ),
        "16.5 enrolled": sum_clusters(
            sized("c", 5, [2.5, 2.5, 2.5]), sized("t", 6, [4.5, 4.5]), total=2000.0
        ),
        "16.5 enrolled, ratio": ratio_clusters(
            arm(
                "c",
                draws(5, 3, 20, 60),
                den=[9.0, 8.0, 7.0],
                x=[2.5, 2.5, 2.5],
                x_role="cluster_size",
            ),
            arm("t", draws(6, 2, 20, 60), den=[9.0, 9.0], x=[4.5, 4.5], x_role="cluster_size"),
            numerator=2000.0,
            denominator=400.0,
        ),
    }


# --------------------------------------------------------------------------------------
# directed.*: behaviours that only one call saw, or none. Later lanes append theirs here.
# --------------------------------------------------------------------------------------


@call(
    "directed.zero_trigger_arm",
    "an enrolled arm in which nobody triggered: a zero in the balance check, not a scorable arm",
)
def directed_zero_trigger_arm() -> Any:
    arms = ("control", "a", "b")
    units = cohort(per_arm=40, arms=arms, lift={"a": 5.0, "b": 1.0}, never_trigger_every=4)
    for unit in units:
        if unit["arm"] == "b":
            unit["trigger"] = None
    requests = {
        "a.triggered": ("revenue", {"population": "triggered", "arm": "a"}),
        "b.triggered": ("revenue", {"population": "triggered", "arm": "b"}),
        "omitted.triggered": ("revenue", {"population": "triggered"}),
        "ratio.omitted.triggered": ("revenue_per_session", {"population": "triggered"}),
        "a.assigned": ("revenue", {"arm": "a"}),
    }
    return both_paths(
        definitions(trigger="saw_surface", allocation={"control": 0.5, "a": 0.25, "b": 0.25}),
        event_rows(units, background(), trigger=True),
        requests,
        source_snapshot_evidence=evidence(),
    )


@call(
    "directed.allocation_names_absent_arm",
    "a declared allocation that names an arm nobody enrolled in, or omits an enrolled arm",
)
def directed_allocation_names_absent_arm() -> Any:
    def read(allocation: Mapping[str, float], rows: Any, requests: Any = POPULATIONS) -> Any:
        return native(
            definitions(trigger="saw_surface", allocation=allocation),
            rows,
            requests,
            source_snapshot_evidence=evidence(),
        )

    three = {
        "a.triggered": ("revenue", {"population": "triggered", "arm": "treatment_a"}),
        "a.assigned": ("revenue", {"arm": "treatment_a"}),
    }
    return {
        "names a third arm": read({"control": 0.4, "treatment": 0.4, "ghost": 0.2}, trigger_site()),
        "omits an enrolled arm": read(EVEN, trigger_site(**THREE_ARMS), three),
        "does not sum to one": read({"control": 0.5, "treatment": 0.3}, trigger_site()),
    }


@call(
    "directed.arm_names_unsorted",
    "four arms enrolled in an order that is not alphabetical: the order of the netted-out arms",
)
def directed_arm_names_unsorted() -> Any:
    arms = ("zulu", "control", "mike", "alpha")
    rows = unit_site(arms=arms, per_arm=20, lift={"zulu": 3.0, "mike": 1.0, "alpha": -1.0})
    requests = {
        f"{kind}.{arm}": (metric, {"arm": arm})
        for kind, metric in (("mean", "revenue"), ("ratio", "revenue_per_session"))
        for arm in ("zulu", "mike", "alpha")
    }
    return {
        "unit": native(definitions(), rows, requests),
        "arm required": native(definitions(), rows, {"mean.omitted": ("revenue", {})}),
    }


@call(
    "directed.unassigned_exposure",
    "an enrollment row without a group: refused before any sitewide arithmetic",
)
def directed_unassigned_exposure() -> Any:
    rows = trigger_site()
    rows.append({**event(START, "nogroup", "enrolled"), "experiment_id": "exp"})
    return native(
        definitions(trigger="saw_surface"), rows, POPULATIONS, source_snapshot_evidence=evidence()
    )


@call(
    "directed.end_day_enrollment",
    "users enrolled on the end day and after it, and a user without any event, on both entry points",
)
def directed_end_day_enrollment() -> Any:
    units = cohort(never_trigger_every=3)
    units[1]["day"] = 12  # after the end day: not enrolled
    units[2]["day"] = 9  # on the end day: enrolled, outcomes in the same day's hours
    units[4]["revenue"], units[4]["sessions"] = [], []  # enrolled, no outcome events
    late = SourceSnapshotEvidence(
        observation_cutoff_ts=dt.datetime(2025, 3, 25, tzinfo=UTC),
        complete_through_by_feed={"events": dt.datetime(2025, 3, 25, tzinfo=UTC)},
    )
    return both_paths(
        definitions(trigger="saw_surface", allocation=EVEN, observation_end="2025-03-20"),
        event_rows(units, background(), trigger=True),
        EVERY,
        source_snapshot_evidence=late,
    )


@call(
    "directed.baseline_rounding_noise",
    "a baseline that is zero in exact arithmetic and comes out as a rounding residue",
)
def directed_baseline_rounding_noise() -> Any:
    # Control users buy nothing and there are no bystanders, so the site total is the
    # treatment arm's own revenue and the counterfactual baseline is exactly zero.
    units = cohort()
    for unit in units:
        if unit["arm"] == "control":
            unit["revenue"] = []
    return native(definitions(), event_rows(units))


@call(
    "directed.cluster_warnings",
    "the two cluster warnings as Python sees them: how many, and under which warning classes",
)
def directed_cluster_warnings() -> Any:
    def body(experiment: Any, reader: Any, con: Any) -> Any:
        out = {}
        for label, (name, options) in BOTH.items():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                attempt(lambda n=name, o=options: sitewide(experiment, reader, n, **o))
            out[label] = [
                {
                    "class": type(item.message).__name__,
                    "code": str(getattr(item.message, "code", "")),
                    "is_user_warning": isinstance(item.message, UserWarning),
                    "is_runtime_warning": isinstance(item.message, RuntimeWarning),
                    "starts_as_the_guide_filters": str(item.message).startswith(
                        "sitewide under a declared cluster:"
                    ),
                }
                for item in caught
                if type(item.message).__module__.startswith("increment")
            ]
        return out

    return native(definitions(cluster="store_id"), cluster_site(), body)


@call(
    "directed.round_trips",
    "a refusal and a result through pickle and deepcopy, and a result as JSON",
)
def directed_round_trips() -> Any:
    import copy
    import pickle

    def refusal(thunk: Callable[[], Any]) -> Any:
        try:
            thunk()
        except Exception as error:
            return {
                "raised": raised(error),
                "pickled": raised(pickle.loads(pickle.dumps(error))),
                "deepcopied": raised(copy.deepcopy(error)),
                "same_text_after_pickle": str(pickle.loads(pickle.dumps(error))) == str(error),
            }
        return "accepted"

    c, t = unit_arm("c", 1, 50), unit_arm("t", 2, 60, 3.0)
    contrast = SitewideContrast.from_iid(c, t)
    result = sitewide_impact(contrast, site_total_volume=5000.0)
    frame = summary_binding(pl.DataFrame(unit_summary(cohort())))

    def triggered(experiment: Any, reader: Any, con: Any) -> Any:
        read = sitewide(experiment, reader, "revenue_per_session", population="triggered")
        return {
            "json": read.model_dump_json(),
            "equal_after_pickle": pickle.loads(pickle.dumps(read)) == read,
            "equal_after_json": type(read).model_validate_json(read.model_dump_json()) == read,
        }

    return {
        "kernel refusal": refusal(lambda: sitewide_impact(contrast, site_total_volume=10.0)),
        "arm refusal": refusal(lambda: SitewideContrast.from_iid(c, unit_arm("c", 2, 60))),
        "entry point refusal": refusal(lambda: sitewide(*frame, "revenue")),
        "alpha refusal": refusal(lambda: sitewide(*frame, "revenue", alpha=2.0)),
        "result": {
            "equal_after_pickle": pickle.loads(pickle.dumps(result)) == result,
            "equal_after_deepcopy": copy.deepcopy(result) == result,
            "json": result.model_dump_json(),
            "frozen": attempt(lambda: setattr(result, "alpha", 0.1)),
        },
        "triggered result": native(
            definitions(trigger="saw_surface", allocation=EVEN),
            trigger_site(),
            triggered,
            source_snapshot_evidence=evidence(),
        ),
    }


@call(
    "directed.zero_trigger_arm_outside_allocation",
    "an enrolled arm in which nobody triggered and that the declared allocation leaves out",
)
def directed_zero_trigger_arm_outside_allocation() -> Any:
    # An arm the allocation names is filled with a zero whatever the facade does, so only an
    # arm it leaves out shows whether the facade itself counts that arm.
    units = cohort(never_trigger_every=3, **THREE_ARMS)
    for unit in units:
        if unit["arm"] == "treatment_b":
            unit["trigger"] = None
    return both_paths(
        definitions(trigger="saw_surface", allocation={"control": 0.5, "treatment_a": 0.5}),
        event_rows(units, background(), trigger=True),
        {
            "triggered": ("revenue", {"population": "triggered"}),
            "assigned": ("revenue", {"arm": "treatment_a"}),
        },
        source_snapshot_evidence=evidence(),
    )


@call(
    "directed.users_after_the_last_event",
    "users enrolled after the metric's last event: left out of the scaled units and counted as such",
)
def directed_users_after_the_last_event() -> Any:
    # A metric's data reach only to the day of its own latest event. Whoever enrolled later is
    # dropped from the arms and shows in ``unobserved_members``. The default study hides this:
    # its bystanders buy on every day of the window.
    def rows(last_day: int, *, trigger: bool = False) -> list[dict[str, Any]]:
        """No purchase after day ``last_day`` of the experiment (day 0 is March 1)."""
        close = dt.datetime(2025, 3, 1) + dt.timedelta(days=last_day + 1)
        built = event_rows(cohort(per_arm=40, never_trigger_every=3), background(), trigger=trigger)
        return [row for row in built if row["event"] != "revenue" or row["ts"] < close]

    snapshot = {"source_snapshot_evidence": evidence()}
    return {
        "purchases to day 7": native(definitions(), rows(7)),
        "purchases to day 6": both_paths(definitions(), rows(6)),
        "purchases to day 3": both_paths(definitions(), rows(3)),
        "purchases to day 3, evidence": both_paths(definitions(), rows(3), **snapshot),
        "purchases to day 3, triggered": both_paths(
            definitions(trigger="saw_surface", allocation=EVEN),
            rows(3, trigger=True),
            EVERY,
            **snapshot,
        ),
    }


@call(
    "directed.events_outside_every_unit",
    "a purchase without a user, one at the instant of enrollment, one before it: site volume alone",
)
def directed_events_outside_every_unit() -> Any:
    plain = trigger_site()
    alone = [event(START + dt.timedelta(days=1), "u0_001", "revenue", 50.0) | {"user_id": None}]
    enrolled = next(row for row in plain if row["user_id"] == "u0_001")["ts"]
    instant = [event(enrolled, "u0_001", "revenue", 60.0)]
    before = [event(enrolled - dt.timedelta(minutes=1), "u0_001", "revenue", 70.0)]
    defs = definitions(trigger="saw_surface")
    extra = {"plain": [], "no user": alone, "at the instant": instant, "before": before}
    return {
        label: native(defs, [*plain, *rows], EVERY, source_snapshot_evidence=evidence())
        for label, rows in extra.items()
    }


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
