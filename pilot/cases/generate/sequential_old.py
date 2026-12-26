"""Numeric snapshot of the public behaviour of registered sequential inference in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as
``pilot/cases/sequential_old.json.xz``; a path ending in ``.xz`` is written and read
compressed. Recording, comparing and the command line are shared with the other reference
scripts: ``_record.py`` beside this file.

    python sequential_old.py write <path.json>      record every call's public output
    python sequential_old.py compare <path>         recompute and print every difference; exit 1 if any
    python sequential_old.py list                   print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

Scope: registering a monitoring plan, capturing and continuing its state between looks,
and the sequential tests themselves (exact Bernoulli ``always_valid`` and count-clock
``asymptotic_mean``). Sizing a sequential plan (``increment.power``) is the
``sequential_sizing`` lane's script.

Only public entry points are imported: ``increment``, ``increment.estimators``,
``increment.workflows``, ``increment.artifacts``, ``increment.evidence`` and
``increment.tables``; one call also reads ``native_observation_mapping`` from
``increment.sequential_source``, as the reference page's manual registration of a definitions
file requires. Each immediately-called lambda in a loop binds its loop variables as defaults.
Inputs are literal or seeded. The warehouse path runs on an in-memory DuckDB connection;
definitions and exported moments are written to a temporary directory. Nothing touches the
network or a clock.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from random import Random
from typing import Any

import ibis
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

import increment
import increment.tables
from increment import (
    AdjustmentSet,
    AnalysisPlan,
    CupedCovariate,
    Encouragement,
    ExclusionRestriction,
    ExperimentMetric,
    InferenceSpec,
    Method,
    MetricSpec,
    MultiplicitySpec,
    Observational,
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
from increment.estimators import (
    AlwaysValid,
    AsymptoticMean,
    IndependentBernoulliOrder,
    JointReveal,
    PredeclaredAdjustment,
    PredictivePrior,
    ScalarMeanModel,
    SequentialCell,
    SequentialCompliancePolicy,
    SequentialModel,
    SequentialRegistration,
    SwitchbackAssignment,
    SwitchbackWindow,
    UnitCycleTApproximation,
    capture_sequential_snapshot,
    declare_sequential_freeze,
    estimate_sequential,
    fit_predeclared_adjustment,
    frame_observation_mapping,
    sequential_definition_id,
    snapshot_from_json,
    synthesise_metric,
)
from increment.evidence import BreakoutIdentity
from increment.workflows import (
    capture_sequential,
    export_moments,
    health_check,
    sequential_snapshot,
)

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()


# --------------------------------------------------------------------------------------
# Inputs: one cohort of units, shown as a summary frame, a panel frame and an event log.
# --------------------------------------------------------------------------------------

START = datetime(2025, 1, 1)
ARMS = ("control", "treatment")
HALF = {"control": 0.5, "treatment": 0.5}
DESIGN = Randomized(control_group="control", allocation=HALF, allocation_scheme="independent")


def jitter(*key: int) -> float:
    """A fixed pseudo-random value in [0, 1) from integer keys; no global state."""
    state = 1469598103934665603
    for part in key:
        state = ((state ^ (part + 0x9E3779B9)) * 1099511628211) % (1 << 64)
        state ^= state >> 29
    return (state % 100003) / 100003


def cohort(
    n: int = 24,
    *,
    days: int = 4,
    arms: Sequence[str] = ARMS,
    rates: Sequence[float] = (0.35, 0.6, 0.45),
    shift: float = 1.5,
    salt: int = 0,
) -> list[dict[str, Any]]:
    """``n`` units per arm, exposed over ``days`` days from 2025-01-01 at 09:00.

    Each unit has a 0/1 ``purchase``; ``revenue`` (zero without a purchase), earned as ``r0``
    on the exposure day and ``r1`` the day after; ``visits``; a pre-exposure ``pre`` revenue;
    a 0/1 ``clicked`` uptake; a ``country`` and a Boolean ``member`` fixed before assignment;
    and ``triggered``, which does not depend on the arm.
    """
    units = []
    for i in range(n):
        for a, arm in enumerate(arms):
            k = (i, a, salt)
            day = (i * 7 + a) % days
            purchase = int(jitter(*k, 1) < rates[a])
            level = jitter(*k, 2)
            r1 = round(1.0 + 2.0 * jitter(*k, 8), 2) if purchase and jitter(*k, 9) < 0.5 else 0.0
            r0 = round(4.0 + 6.0 * level + shift * a, 2) if purchase else 0.0
            units.append(
                {
                    "unit": f"u{i:03d}-{arm}",
                    "arm": arm,
                    "day": day,
                    "exposed": START + timedelta(days=day, hours=9),
                    "purchase": purchase,
                    "r0": r0,
                    "r1": r1,
                    "revenue": r0 + r1,
                    "visits": 1 + int(3 * jitter(*k, 3)),
                    "pre": round(2.0 + 4.0 * level + jitter(*k, 5), 2),
                    "clicked": int(jitter(*k, 6) < (0.25, 0.7, 0.5)[a]),
                    "country": ("US", "CA", "GB")[i % 3],
                    "member": i % 2 == 0,
                    "triggered": jitter(i, salt, 7) < 0.7,
                }
            )
    return units


def summary_rows(units: Sequence[Mapping[str, Any]], *columns: str) -> list[dict[str, Any]]:
    """One row per unit: its id, arm and exposure date, then the named columns."""
    return [
        {
            "user_id": unit["unit"],
            "variant": unit["arm"],
            "enrolled_on": unit["exposed"].date(),
            **{column: unit[column] for column in columns},
        }
        for unit in units
    ]


def panel_rows(
    units: Sequence[Mapping[str, Any]], *columns: str, span: int = 2
) -> list[dict[str, Any]]:
    """One row per unit and day for ``span`` days from exposure; day-level values of ``columns``.

    Revenue lands as ``r0`` then ``r1``; purchases, visits and clicks land on the exposure
    day; ``pre``, ``country`` and ``member`` repeat on every row.
    """

    def value(unit: Mapping[str, Any], column: str, offset: int) -> Any:
        if column == "revenue":
            return (unit["r0"], unit["r1"])[offset] if offset < 2 else 0.0
        if column in ("purchase", "visits", "clicked"):
            return unit[column] if offset == 0 else 0
        return unit[column]

    return [
        {
            "user_id": unit["unit"],
            "variant": unit["arm"],
            "enrolled_on": unit["exposed"].date(),
            "ds": unit["exposed"].date() + timedelta(days=offset),
            **{column: value(unit, column, offset) for column in columns},
        }
        for unit in units
        for offset in range(span)
    ]


def event_rows(units: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The event log of the same units: exposure, purchases, visits, clicks and triggers."""

    def event(unit: Mapping[str, Any], at: datetime, name: str, **values: Any) -> dict[str, Any]:
        return {
            "user_id": unit["unit"],
            "event_at": at,
            "event": name,
            "group_id": values.get("group_id"),
            "amount": values.get("amount"),
            "country": unit["country"],
        }

    rows = []
    for unit in units:
        at = unit["exposed"]
        rows.append(event(unit, at, "exposure", group_id=unit["arm"]))
        rows.append(event(unit, at - timedelta(days=3), "purchase", amount=unit["pre"]))
        if unit["r0"]:
            rows.append(event(unit, at + timedelta(hours=5), "purchase", amount=unit["r0"]))
        if unit["r1"]:
            rows.append(event(unit, at + timedelta(hours=25), "purchase", amount=unit["r1"]))
        for visit in range(unit["visits"]):
            rows.append(event(unit, at + timedelta(hours=6, minutes=visit), "visit", amount=1.0))
        if unit["clicked"]:
            rows.append(event(unit, at + timedelta(hours=7), "click"))
        if unit["triggered"]:
            rows.append(event(unit, at + timedelta(minutes=30), "trigger"))
    return rows


def table(rows: Sequence[Mapping[str, Any]], backend: str = "polars") -> Any:
    """Rows as a dataframe of the named library."""
    if backend == "polars":
        return pl.DataFrame(list(rows))
    if backend == "pandas":
        return pd.DataFrame(list(rows))
    return pa.Table.from_pylist(list(rows))


def day(number: int) -> date:
    """A day of January 2025."""
    return date(2025, 1, number)


# --------------------------------------------------------------------------------------
# Metrics and plans
# --------------------------------------------------------------------------------------

PURCHASE = MetricSpec(name="purchase", type="conversion")
REVENUE = MetricSpec(name="revenue", type="mean")
PER_VISIT = MetricSpec(
    name="revenue_per_visit", type="ratio", numerator="revenue", denominator="visits"
)
ADJUSTED = MetricSpec(
    name="revenue",
    type="mean",
    decision_method=Method.cuped(covariates=CupedCovariate(name="pre", kind="continuous")),
)
ADJUSTED_RATIO = MetricSpec(
    name="revenue_per_visit",
    type="ratio",
    numerator="revenue",
    denominator="visits",
    decision_method=Method.cuped(covariates=CupedCovariate(name="pre", kind="continuous")),
)


def exact(**options: Any) -> InferenceSpec:
    return InferenceSpec(kind="always_valid", **options)


def asymptotic(**options: Any) -> InferenceSpec:
    return InferenceSpec(kind="asymptotic_mean", **options)


def plan(primary: Any, inference: InferenceSpec | None, **options: Any) -> AnalysisPlan:
    return AnalysisPlan(primary=primary, inference=inference, **options)


def windowed(spec: MetricSpec, days: int = 2) -> MetricSpec:
    """The panel form of a metric: the same declaration over a bounded window."""
    return MetricSpec.model_validate({**spec.model_dump(), "window_days": days})


# --------------------------------------------------------------------------------------
# Binding: summary frame, panel frame, definitions over DuckDB, artifact, saved moments
# --------------------------------------------------------------------------------------


def summary(
    rows: Any,
    metrics: Sequence[MetricSpec],
    analysis_plan: AnalysisPlan | None,
    *,
    backend: str = "polars",
    **binding: Any,
) -> tuple[Any, Any]:
    """Bind a unit-summary frame; ``rows`` is a list of rows or a ready frame."""
    options: dict[str, Any] = {
        "shape": "summary",
        "unit": "user_id",
        "group": "variant",
        "design": DESIGN,
        "metrics": list(metrics),
        "experiment_id": "exp",
        "plan": analysis_plan,
        "exposure_date": "enrolled_on",
        **binding,
    }
    frame = table(rows, backend) if isinstance(rows, list) else rows
    return from_frame(frame, **{k: v for k, v in options.items() if v is not ...})


def panel(
    rows: Any,
    metrics: Sequence[MetricSpec],
    analysis_plan: AnalysisPlan | None,
    *,
    backend: str = "polars",
    **binding: Any,
) -> tuple[Any, Any]:
    """Bind a unit-panel frame: one row per unit and day."""
    options: dict[str, Any] = {
        "shape": "panel",
        "unit": "user_id",
        "group": "variant",
        "date": "ds",
        "design": DESIGN,
        "metrics": list(metrics),
        "experiment_id": "exp",
        "plan": analysis_plan,
        "exposure_date": "enrolled_on",
        **binding,
    }
    frame = table(rows, backend) if isinstance(rows, list) else rows
    return from_frame(frame, **{k: v for k, v in options.items() if v is not ...})


FACTS = [
    {"name": "exposure", "column": None},
    {"name": "purchase", "column": "amount"},
    {"name": "visit", "column": "amount"},
    {"name": "click", "column": None},
    {"name": "trigger", "column": None},
]
NATIVE_METRICS: dict[str, dict[str, Any]] = {
    "purchase": {"type": "conversion", "fact": "purchase", "window_days": 2},
    "revenue": {"type": "mean", "fact": "purchase", "aggregation": "sum", "window_days": 2},
    "revenue_per_visit": {
        "type": "ratio",
        "numerator": {"fact": "purchase", "aggregation": "sum", "window_days": 2},
        "denominator": {"fact": "visit", "aggregation": "count", "window_days": 2},
    },
}


def definition(
    analysis_plan: Mapping[str, Any] | AnalysisPlan,
    metrics: Sequence[str | Mapping[str, Any]] = ("revenue",),
    **experiment: Any,
) -> dict[str, Any]:
    """Warehouse definitions over the ``events`` table for the named or given metrics."""
    if isinstance(analysis_plan, AnalysisPlan):
        analysis_plan = analysis_plan.model_dump(mode="json")
    declared = [
        {"name": m, "entity": "user_id", **NATIVE_METRICS[m]} if isinstance(m, str) else dict(m)
        for m in metrics
    ]
    return {
        "dialect": "duckdb",
        "fact_sources": [
            {
                "name": "events",
                "sql": "SELECT * FROM events",
                "timestamp_column": "event_at",
                "entities": ["user_id"],
                "facts": FACTS,
                "properties": [
                    {"name": "country", "column": "country", "dtype": "string", "as_of": "static"}
                ],
            }
        ],
        "exposures": [{"name": "assignment", "fact": "exposure"}],
        "metrics": declared,
        "experiments": [
            {
                "name": "exp",
                "exposure": "assignment",
                "unit": "user_id",
                "start": "2025-01-01",
                "end": "2025-01-20",
                "control_group": "control",
                "allocation": dict(HALF),
                "plan": dict(analysis_plan),
                **experiment,
            }
        ],
    }


@contextmanager
def warehouse(rows: Sequence[Mapping[str, Any]], **tables: Any) -> Iterator[tuple[Any, Path]]:
    """An in-memory DuckDB connection holding ``events`` (and other tables), and a scratch folder."""
    connection = ibis.duckdb.connect()
    try:
        connection.create_table("events", pd.DataFrame(list(rows)))
        for name, frame in tables.items():
            connection.create_table(name, frame)
        with tempfile.TemporaryDirectory() as folder:
            yield connection, Path(folder)
    finally:
        connection.disconnect()


def native(
    connection: Any, folder: Path, declared: Mapping[str, Any], **options: Any
) -> tuple[Any, Any]:
    """Bind definitions through the public builder, from a YAML file in the scratch folder."""
    path = folder / f"definitions-{len(list(folder.iterdir()))}.yaml"
    path.write_text(yaml.safe_dump(dict(declared)), encoding="utf-8")
    return from_definitions(path, connection, experiment_name="exp", store="none", **options)


def published(connection: Any, pair: tuple[Any, Any], kinds: Sequence[str] = ()) -> tuple[Any, Any]:
    """Publish a definitions binding as a unit-day artifact and reopen it from the store.

    ``kinds`` names the catalog extensions to publish with it, such as ``cuped_preperiod``.
    """
    context = artifact_context(*pair)
    store = WarehouseArtifactStore(connection, schema_name="artifacts")
    requests = [
        entry.request
        for entry in unit_day_artifact_extension_catalog(context)
        if entry.request.kind in kinds
    ]
    reference = publish_unit_day_artifact(*pair, store, extensions=requests)
    return from_unit_day_artifact(store, reference, expected_context=context)


def saved_moments(experiment: Any, reader: Any) -> list[dict[str, Any]]:
    """The rows ``export_moments`` writes for a reader that holds a checkpoint."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "moments.parquet"
        export_moments(experiment, reader, path)
        return pq.read_table(path).to_pylist()


def replayed(
    rows: Sequence[Mapping[str, Any]], metrics: Sequence[MetricSpec], **binding: Any
) -> tuple[Any, Any]:
    """Saved moments reopened through ``from_moments``."""
    return from_moments(list(rows), metrics=list(metrics), **{"control": "control", **binding})


# --------------------------------------------------------------------------------------
# Reading: what a user reads at one look
# --------------------------------------------------------------------------------------

SCRATCH_FOLDER = re.compile(re.escape(tempfile.gettempdir().rstrip("/")) + r"/tmp[^/\\]+")
ARTIFACT_KEY = re.compile(r"^artifact:[0-9a-f-]{36}:[0-9a-f-]{36}$")
ARTIFACT_DIGESTS = frozenset({"source_snapshot_id", "family_id", "identity_hash"})


def refusal(error: BaseException) -> dict[str, Any]:
    """``raised(error)`` with this script's own scratch folder, which is random, named ``<scratch>``."""

    def placed(value: Any) -> Any:
        if isinstance(value, str):
            return SCRATCH_FOLDER.sub("<scratch>", value)
        if isinstance(value, dict):
            return {key: placed(item) for key, item in value.items()}
        if isinstance(value, list):
            return [placed(item) for item in value]
        return value

    return placed(raised(error))


def artifact_look(tree: Any) -> Any:
    """A look at a published artifact without what follows its random artifact and generation ids.

    The ids are drawn at publication, and the snapshot, family and decision identities of a
    readout hash them. Today's package lists families in the order of those identities, so
    ``families`` and ``retained_family`` are recorded sorted by their own content here, and only
    here. Everything else a look records is kept.
    """

    def by_content(items: list[Any]) -> list[Any]:
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True))

    if isinstance(tree, dict):
        out = {}
        for key, value in tree.items():
            name = "artifact:<artifact id>:<generation id>" if ARTIFACT_KEY.match(key) else key
            followed = name in ARTIFACT_DIGESTS and isinstance(value, str)
            kept = "<follows the artifact id>" if followed else artifact_look(value)
            if name == "families" and isinstance(kept, list):
                kept = by_content(kept)
            if name == "retained_family" and isinstance(kept, dict):
                kept = {part: by_content(listed) for part, listed in kept.items()}
            out[name] = kept
        return out
    if isinstance(tree, list):
        return [artifact_look(item) for item in tree]
    return tree


def checkpoint(snapshot: Any, *, brief: bool = False) -> Any:
    """A snapshot as recorded: whole, or without its per-unit proofs when ``brief``."""
    if not brief:
        return norm(snapshot)
    digest = hashlib.sha256(
        "".join(f"{r.unit_id}|{r.group_id}|{r.digest};" for r in snapshot.records).encode()
    ).hexdigest()
    kept = ("version", "registration", "registration_id", "parent_id", "ancestors", "prefix_id")
    kept += ("states", "finalized", "reveal_cursor", "frozen", "assignment_counts", "population")
    return {
        **{name: norm(getattr(snapshot, name)) for name in kept},
        "n_records": len(snapshot.records),
        "records_digest": digest,
        "first_record": norm(snapshot.records[0]) if snapshot.records else None,
        "last_record": norm(snapshot.records[-1]) if snapshot.records else None,
        "triggered": None
        if snapshot.triggered is None
        else checkpoint(snapshot.triggered, brief=True),
    }


def carried(snapshot: Any) -> dict[str, Any]:
    """What one look hands to the next: identities, counts, retained states and freezes."""
    return {
        "version": snapshot.version,
        "prefix_id": snapshot.prefix_id,
        "parent_id": snapshot.parent_id,
        "registration_id": snapshot.registration_id,
        "ancestors": norm(snapshot.ancestors),
        "n_records": len(snapshot.records),
        "units": [proof.unit_id for proof in snapshot.records],
        "states": norm(snapshot.states),
        "frozen": norm(snapshot.frozen),
        "reveal_cursor": norm(snapshot.reveal_cursor),
        "assignment_counts": norm(snapshot.assignment_counts),
        "triggered": None if snapshot.triggered is None else carried(snapshot.triggered),
    }


def observe(result: Any, view: Any = None, *, backend: str = "polars") -> dict[str, Any]:
    """The readout rows of one run (of one view when given), its effects and its decisions."""
    readout = (lambda: result.readout()) if view is None else (lambda: result.readout(view))
    return {
        "readout": attempt(lambda: readout().to_frame(backend=backend)),
        "effects": attempt(lambda: result.effects),
        "decisions": attempt(lambda: result.decisions),
    }


def look(
    experiment: Any,
    reader: Any,
    *,
    views: Sequence[Any] = (),
    backend: str = "polars",
    snapshot: str | None = "carried",
    then: Callable[[Any, Any], Any] | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Run the experiment as bound and record what the look shows and what it carries on.

    ``views`` are declared on the experiment and read one by one. ``snapshot`` selects how the
    reader's checkpoint is recorded: ``"carried"``, ``"whole"``, ``"brief"`` or ``None``.
    ``then(experiment, reader)`` adds whatever else the call reads from the same reader.
    """
    out: dict[str, Any] = {}
    try:
        if views:
            experiment = experiment.with_views(
                *(v for v in views if v.hash() not in {d.hash() for d in experiment.views})
            )
            result = run(experiment, reader, views=tuple(views), **options)
        else:
            result = run(experiment, reader, **options)
    except Exception as error:
        out["run"] = {"$raised": refusal(error)}
    else:
        if views:
            for index, view in enumerate(views):
                out[f"view{index}"] = observe(result, view, backend=backend)
        else:
            out.update(observe(result, backend=backend))
    if snapshot is not None:
        shape = {
            "carried": carried,
            "whole": checkpoint,
            "brief": lambda s: checkpoint(s, brief=True),
        }[snapshot]
        out["snapshot"] = attempt(lambda: shape(sequential_snapshot(experiment, reader)))
    if then is not None:
        out["then"] = attempt(lambda: then(experiment, reader))
    return out


def closing(pair: tuple[Any, Any], read: Callable[[Any, Any], Any]) -> Any:
    """Read from a bound pair and close its reader."""
    experiment, reader = pair
    with reader:
        return read(experiment, reader)


def frame_look(pair_of: Callable[[], tuple[Any, Any]], **reading: Any) -> Any:
    """Bind (a refusal at binding is the result) and take one look."""
    try:
        pair = pair_of()
    except Exception as error:
        return {"bind": {"$raised": refusal(error)}}
    return closing(pair, lambda experiment, reader: look(experiment, reader, **reading))


# --------------------------------------------------------------------------------------
# Documented examples: docs/guides/sequential-inference.md
# --------------------------------------------------------------------------------------


def _guide_arms(n: int = 2000) -> tuple[Random, list[str]]:
    rng = Random(21)
    return rng, ["treatment" if rng.random() < 0.5 else "control" for _ in range(n)]


def guide_conversion_frame() -> tuple[Random, list[str], pl.DataFrame]:
    """The guide's finalized 0/1 purchase frame: 2,000 units, seed 21."""
    rng, arms = _guide_arms()
    frame = pl.DataFrame(
        {
            "user_id": [f"u{i:04d}" for i in range(len(arms))],
            "variant": arms,
            "enrolled_on": list(range(len(arms))),
            "purchase": [
                int(rng.random() < (0.045 if arm == "treatment" else 0.03)) for arm in arms
            ],
        }
    )
    return rng, arms, frame


def guide_revenue_frame() -> pl.DataFrame:
    """The guide's revenue frame, drawn from the same generator after the purchases."""
    rng, arms, finalized = guide_conversion_frame()
    return finalized.select("user_id", "variant", "enrolled_on").with_columns(
        pl.Series("revenue", [10.0 + rng.uniform(-2, 2) + (arm == "treatment") for arm in arms])
    )


@call("doc.conversion_always_valid", "Guide: 2,000 units, exact conversion with baseline_rate=0.03")
def _doc_conversion() -> Any:
    _, _, finalized = guide_conversion_frame()
    experiment, reader = from_frame(
        finalized,
        shape="summary",
        unit="user_id",
        group="variant",
        design=DESIGN,
        metrics=[MetricSpec(name="purchase", type="conversion")],
        experiment_id="checkout-experiment",
        plan=plan("purchase", exact(baseline_rate=0.03)),
        exposure_date="enrolled_on",
    )
    with reader:
        result = run(experiment, reader)
        results = result.readout()
        return {
            **observe(result),
            "stat_sig": attempt(lambda: results[0].stat_sig()),
            "bounds": attempt(lambda: results[0].require_sequential_result().bounds),
            "asymptotic_accessor": attempt(
                lambda: results[0].require_asymptotic_sequential_result()
            ),
            "snapshot": attempt(
                lambda: checkpoint(sequential_snapshot(experiment, reader), brief=True)
            ),
        }


@call("doc.continuous_asymptotic_mean", "Guide: revenue mean, expected_decision_sample_size=5000")
def _doc_continuous() -> Any:
    experiment, reader = from_frame(
        guide_revenue_frame(),
        shape="summary",
        unit="user_id",
        group="variant",
        design=DESIGN,
        metrics=[MetricSpec(name="revenue", type="mean")],
        experiment_id="revenue-experiment",
        plan=plan("revenue", asymptotic(expected_decision_sample_size=5000)),
        exposure_date="enrolled_on",
    )
    with reader:
        result = run(experiment, reader)
        mean_row = result.readout()[0]
        return {
            **observe(result),
            "stat_sig": attempt(mean_row.stat_sig),
            "confidence_set": attempt(
                lambda: mean_row.require_asymptotic_sequential_result().bounds
            ),
            "exact_accessor": attempt(mean_row.require_sequential_result),
            "snapshot": attempt(
                lambda: checkpoint(sequential_snapshot(experiment, reader), brief=True)
            ),
        }


# --------------------------------------------------------------------------------------
# Documented examples: docs/reference/sequential-contracts.md
# --------------------------------------------------------------------------------------

FLAT = PredictivePrior(kind="beta", a=1, b=1)


def reveal(days: int = 14, filtration: str = "finalized-randomization-units-v1") -> JointReveal:
    return JointReveal(
        filtration_id=filtration,
        independent_unit_vectors=True,
        simultaneous_metrics=True,
        outcome_independent_order=True,
        immutable_finalized_outcomes=True,
        longest_window_days=days,
    )


def bernoulli_model(metric: str = "conversion", **changes: Any) -> SequentialModel:
    return SequentialModel(
        **{
            "metric": metric,
            "law": "bernoulli",
            "control_prior": FLAT,
            "treatment_prior": FLAT,
            "positive_population_control": True,
            **changes,
        }
    )


def manual_registration(**changes: Any) -> SequentialRegistration:
    """The reference page's hand-written Bernoulli registration, with optional changes."""
    return SequentialRegistration(
        **{
            "source_id": "checkout-experiment",
            "definitions_id": "immutable-observation-definition-v1",
            "control_group": "control",
            "committed_before_data": True,
            "reveal": reveal(),
            "models": (bernoulli_model(),),
            "roster": (
                SequentialCell(metric="conversion", group_id="treatment", alpha=Fraction(1, 20)),
            ),
            **changes,
        }
    )


def unit_records(
    control: Sequence[Any],
    treatment: Sequence[Any],
    *,
    metric: str = "conversion",
    offset: int = 0,
    segments: Mapping[str, str] | None = None,
    arms: Sequence[str] = ARMS,
) -> list[dict[str, Any]]:
    """Finalized joint records, interleaved control then treatment; ids sort in reveal order."""
    return [
        {
            "unit_id": f"{offset + i:06d}-{arm}",
            "group_id": arm,
            "values": {metric: values[i]},
            "segments": dict(segments or {}),
        }
        for i in range(max(len(control), len(treatment)))
        for arm, values in zip(arms, (control, treatment), strict=True)
        if i < len(values)
    ]


def capture(registration: Any, records: Any, **options: Any) -> Any:
    """``capture_sequential_snapshot`` under the registration's own identities."""
    return capture_sequential_snapshot(
        registration,
        records,
        **{
            "source_id": registration.source_id,
            "definitions_id": registration.definitions_id,
            "finalized": True,
            **options,
        },
    )


def computation(snapshot: Any, policy: Any, *, evidence: bool = True) -> dict[str, Any]:
    """What ``estimate_sequential`` returns: each row with its verdict, and the retained evidence."""
    decision = estimate_sequential(snapshot, policy)
    out: dict[str, Any] = {
        "results": [
            {
                "row": norm(row),
                "stat_sig": attempt(row.stat_sig),
                "decision_available": attempt(row.decision_available),
            }
            for row in decision.results
        ],
        "advisories": norm(decision.advisories),
        "failures": norm(decision.failures),
    }
    if evidence:
        out["evidence"] = norm(decision.evidence)
    return out


def estimated(
    registration_of: Callable[[], Any],
    records: Any,
    *,
    policy: Any = AlwaysValid,
    evidence: bool = False,
    **options: Any,
) -> Any:
    """Register, capture raw records and estimate; a refusal at any step is the result."""

    def steps() -> Any:
        registration = registration_of()
        snapshot = capture(registration, records, **options)
        return computation(snapshot, policy(registration=registration), evidence=evidence)

    return attempt(steps)


@call("doc.manual_registration", "Reference: hand-written Bernoulli registration, two records")
def _doc_manual() -> Any:
    registration = manual_registration()
    policy = AlwaysValid(registration=registration)
    finalized_joint_records = [
        {
            "unit_id": "u-control",
            "group_id": "control",
            "values": {"conversion": 0},
            "segments": {},
        },
        {
            "unit_id": "u-treatment",
            "group_id": "treatment",
            "values": {"conversion": 1},
            "segments": {},
        },
    ]
    snapshot = capture_sequential_snapshot(
        registration,
        finalized_joint_records,
        source_id=registration.source_id,
        definitions_id=registration.definitions_id,
        finalized=True,
    )
    return {
        "registration": attempt(lambda: registration),
        "snapshot": attempt(lambda: snapshot),
        "decision": attempt(lambda: computation(snapshot, policy)),
    }


CONTINUED_ROWS = {
    "user_id": [f"u{i}" for i in range(8)],
    "variant": ["control", "treatment"] * 4,
    "enrolled_on": list(range(8)),
    "purchase": [0, 1, 1, 0, 0, 0, 1, 1],
}


def continued(frame: Any, analysis_plan: AnalysisPlan | None = None) -> tuple[Any, Any]:
    """The reference page's ``bind``: eight-unit conversion frame, automatic registration."""
    return from_frame(
        frame,
        shape="summary",
        unit="user_id",
        group="variant",
        design=DESIGN,
        metrics=[MetricSpec(name="purchase", type="conversion")],
        experiment_id="continued-checkout",
        plan=analysis_plan or plan("purchase", exact()),
        exposure_date="enrolled_on",
    )


@call("doc.capture_and_continuation", "Reference: save four units, continue with eight")
def _doc_continuation() -> Any:
    frame = pl.DataFrame(CONTINUED_ROWS)
    out: dict[str, Any] = {}
    experiment, reader = continued(frame.head(4))
    with reader:
        first = sequential_snapshot(experiment, reader)
        saved = first.model_dump_json()
        out["first"] = checkpoint(first)
        out["saved"] = norm(saved)
    experiment, reader = continued(frame)
    with reader:
        parent = snapshot_from_json(saved)
        out["parent_round_trip"] = parent == first
        following = capture_sequential(experiment, reader, finalized=True, previous=parent)
        out["continued"] = checkpoint(following)
        out["parent_matches"] = following.parent_id == parent.prefix_id
        out["again"] = attempt(
            lambda: (
                capture_sequential(experiment, reader, finalized=True, previous=parent) == following
            )
        )
        out.update(look(experiment, reader, snapshot=None))
    return out


# --------------------------------------------------------------------------------------
# Automatic registration on a unit-summary frame: each route and metric kind
# --------------------------------------------------------------------------------------

COHORT = cohort(60)
COLUMNS = ("purchase", "revenue", "visits", "pre", "clicked", "country", "member")
ROWS = summary_rows(COHORT, *COLUMNS)
# The tuning target used wherever a call is not about the tuning itself: 120 units decide.
TUNED = {"expected_decision_sample_size": 200}


def tuned(**options: Any) -> InferenceSpec:
    return asymptotic(**TUNED, **options)


def summary_look(
    metrics: Sequence[MetricSpec],
    plan_of: Callable[[], AnalysisPlan | None],
    *,
    rows: Any = None,
    reading: Mapping[str, Any] | None = None,
    **binding: Any,
) -> Any:
    """One look at the shared cohort as a summary frame; the plan is built inside the attempt."""
    return frame_look(
        lambda: summary(ROWS if rows is None else rows, metrics, plan_of(), **binding),
        **{"snapshot": None, **dict(reading or {})},
    )


@call("auto.exact_conversion", "Automatic exact Bernoulli registration on a conversion metric")
def _auto_exact_conversion() -> Any:
    return summary_look(
        [PURCHASE], lambda: plan("purchase", exact()), reading={"snapshot": "whole"}
    )


@call("auto.exact_one_sided", "Exact conversion, one-sided greater and less")
def _auto_exact_one_sided() -> Any:
    return {
        side: summary_look([PURCHASE], lambda s=side: plan("purchase", exact(), alternative=s))
        for side in ("greater", "less")
    }


def directed(name: str, kind: str = "conversion") -> MetricSpec:
    return MetricSpec(name=name, type=kind, preferred_direction="increase")


@call(
    "auto.exact_roles", "Exact route: primary, two e-BH secondaries and a guardrail with a margin"
)
def _auto_exact_roles() -> Any:
    specs = [directed("purchase"), directed("clicked"), directed("member")]
    return {
        "secondaries": summary_look(
            specs,
            lambda: AnalysisPlan(
                primary="purchase", secondaries=("clicked", "member"), inference=exact()
            ),
            reading={"snapshot": "whole"},
        ),
        "guardrail": summary_look(
            specs,
            lambda: AnalysisPlan(
                primary="purchase",
                secondaries=("clicked",),
                guardrails=(ExperimentMetric(metric="member", margin=0.2),),
                inference=exact(),
            ),
        ),
        "two_primaries": summary_look(
            specs, lambda: AnalysisPlan(primary=("purchase", "clicked"), inference=exact())
        ),
        "secondaries_only": summary_look(
            specs[:2], lambda: AnalysisPlan(secondaries=("purchase", "clicked"), inference=exact())
        ),
        "secondaries_not_the_remainder": summary_look(
            specs, lambda: AnalysisPlan(secondaries=("purchase", "clicked"), inference=exact())
        ),
    }


THREE_ARMS = ("control", "treatment", "treatment_b")
THIRDS = Randomized(
    control_group="control",
    allocation={"control": 0.5, "treatment": 0.25, "treatment_b": 0.25},
    allocation_scheme="independent",
)


@call("auto.exact_three_arms", "Exact conversion with two treatment arms: alpha split across arms")
def _auto_exact_three_arms() -> Any:
    rows = summary_rows(cohort(40, arms=THREE_ARMS), "purchase", "clicked", "revenue")
    return {
        "primary": summary_look(
            [PURCHASE],
            lambda: plan("purchase", exact()),
            rows=rows,
            design=THIRDS,
            reading={"snapshot": "whole"},
        ),
        "with_secondary": summary_look(
            [PURCHASE, MetricSpec(name="clicked", type="conversion")],
            lambda: AnalysisPlan(primary="purchase", secondaries=("clicked",), inference=exact()),
            rows=rows,
            design=THIRDS,
        ),
        "asymptotic_refused": summary_look(
            [REVENUE], lambda: plan("revenue", tuned()), rows=rows, design=THIRDS
        ),
    }


@call("auto.asymptotic_mean", "Automatic asymptotic registration on a continuous mean")
def _auto_asymptotic_mean() -> Any:
    return summary_look([REVENUE], lambda: plan("revenue", tuned()), reading={"snapshot": "whole"})


@call("auto.asymptotic_conversion", "A 0/1 conversion as a scalar mean on the asymptotic route")
def _auto_asymptotic_conversion() -> Any:
    return summary_look(
        [PURCHASE], lambda: plan("purchase", tuned()), reading={"snapshot": "carried"}
    )


@call("auto.asymptotic_ratio", "Ratio metric: the ratio_mean law over (numerator, denominator)")
def _auto_asymptotic_ratio() -> Any:
    return summary_look(
        [PER_VISIT], lambda: plan("revenue_per_visit", tuned()), reading={"snapshot": "whole"}
    )


@call("auto.asymptotic_cuped", "CUPED mean: the adjusted_mean law fitted from retained (Y, X)")
def _auto_asymptotic_cuped() -> Any:
    return summary_look([ADJUSTED], lambda: plan("revenue", tuned()), reading={"snapshot": "whole"})


@call("auto.asymptotic_ratio_cuped", "CUPED ratio: the adjusted_ratio_mean law over (N, D, X)")
def _auto_asymptotic_ratio_cuped() -> Any:
    return summary_look(
        [ADJUSTED_RATIO], lambda: plan("revenue_per_visit", tuned()), reading={"snapshot": "whole"}
    )


@call("auto.asymptotic_one_sided", "Asymptotic mean, one-sided greater and less: a ray at 2*alpha")
def _auto_asymptotic_one_sided() -> Any:
    return {
        side: summary_look([REVENUE], lambda s=side: plan("revenue", tuned(), alternative=s))
        for side in ("greater", "less")
    }


@call("auto.asymptotic_roles", "Asymptotic route: primary, e-BH secondaries, guardrail with margin")
def _auto_asymptotic_roles() -> Any:
    specs = [
        directed("revenue", "mean"),
        directed("purchase"),
        directed("clicked"),
        directed("visits", "mean"),
    ]
    return {
        "all_roles": summary_look(
            specs,
            lambda: AnalysisPlan(
                primary="revenue",
                secondaries=("purchase", "clicked"),
                guardrails=(ExperimentMetric(metric="visits", margin=0.1),),
                inference=tuned(),
            ),
            reading={"snapshot": "whole"},
        ),
        "one_sided_secondaries": summary_look(
            specs,
            lambda: AnalysisPlan(
                secondaries=("revenue", "purchase", "clicked", "visits"),
                alternative="greater",
                inference=tuned(),
            ),
        ),
        "every_kind_primary": summary_look(
            [REVENUE, PURCHASE, PER_VISIT],
            lambda: AnalysisPlan(
                primary=("revenue", "purchase", "revenue_per_visit"), inference=tuned()
            ),
        ),
    }


@call(
    "auto.fixed_winsorization", "Fixed-value winsorization is predictable; a percentile is refused"
)
def _auto_winsorization() -> Any:
    def spec(**thresholds: Any) -> MetricSpec:
        return MetricSpec(name="revenue", winsorization=Winsorization(**thresholds))

    go = lambda **t: summary_look([spec(**t)], lambda: plan("revenue", tuned()))  # noqa: E731
    return {
        "upper_value": go(upper_value=8.0),
        "lower_and_upper": go(lower_value=1.0, upper_value=8.0),
        "lower_value": go(lower_value=5.0),
        "upper_percentile": go(upper_percentile=0.9),
        "lower_percentile": go(lower_percentile=0.1),
        "on_conversion": attempt(
            lambda: MetricSpec(
                name="purchase", type="conversion", winsorization=Winsorization(upper_value=1.0)
            )
        ),
    }


def pre_period_frame(backend: str = "polars") -> Any:
    """Pre-period rows: the metric before exposure and the covariate it will be adjusted by."""
    return table(
        [
            {
                "user_id": unit["unit"],
                "variant": unit["arm"],
                "revenue": round(1.0 + 1.5 * unit["pre"] + jitter(index, 31), 2),
                "pre": unit["pre"],
            }
            for index, unit in enumerate(COHORT)
        ],
        backend,
    )


def fitted_adjustment(**options: Any) -> Any:
    return fit_predeclared_adjustment(
        pre_period_frame(options.pop("backend", "polars")),
        **{
            "unit": "user_id",
            "group": "variant",
            "control": "control",
            "metric": "revenue",
            "covariate": "pre",
            **options,
        },
    )


@call("auto.predeclared_adjustment", "fit_predeclared_adjustment, then InferenceSpec.adjustments")
def _auto_predeclared_adjustment() -> Any:
    fixed = PredeclaredAdjustment(coefficient=Fraction(1, 2), center=Fraction(4))
    return {
        "fit": attempt(fitted_adjustment),
        "fit_pandas": attempt(lambda: fitted_adjustment(backend="pandas")),
        "fit_pyarrow": attempt(lambda: fitted_adjustment(backend="pyarrow")),
        "fit_missing_zero": attempt(lambda: fitted_adjustment(covariate_missing="zero")),
        "fit_missing_error": attempt(lambda: fitted_adjustment(covariate_missing="error")),
        "fit_unknown_column": attempt(lambda: fitted_adjustment(covariate="absent")),
        "fit_unknown_control": attempt(lambda: fitted_adjustment(control="holdout")),
        "fitted": summary_look(
            [ADJUSTED],
            lambda: plan("revenue", tuned(adjustments={"revenue": fitted_adjustment()})),
            reading={"snapshot": "whole"},
        ),
        "declared": summary_look(
            [ADJUSTED], lambda: plan("revenue", tuned(adjustments={"revenue": fixed}))
        ),
        "without_cuped_method": summary_look(
            [REVENUE], lambda: plan("revenue", tuned(adjustments={"revenue": fixed}))
        ),
        "unknown_metric": summary_look(
            [ADJUSTED], lambda: plan("revenue", tuned(adjustments={"absent": fixed}))
        ),
        "exact_route": summary_look(
            [PURCHASE], lambda: plan("purchase", exact(adjustments={"purchase": fixed}))
        ),
        "on_ratio": summary_look(
            [ADJUSTED_RATIO],
            lambda: plan("revenue_per_visit", tuned(adjustments={"revenue_per_visit": fixed})),
        ),
    }


# --------------------------------------------------------------------------------------
# Options: defaults, typical values, both ends of the range and just outside
# --------------------------------------------------------------------------------------


@call("option.alpha", "AnalysisPlan.alpha on both routes: default, typical, ends, outside")
def _option_alpha() -> Any:
    values = (0.05, 0.1, 0.01, 0.5, 1e-9, 0.999999, 0.0, 1.0, -0.1, 1.5)
    return {
        route: {
            repr(alpha): summary_look(
                [spec], lambda a=alpha, i=inference, s=spec: plan(s.name, i(), alpha=a)
            )
            for alpha in values
        }
        for route, spec, inference in (("exact", PURCHASE, exact), ("asymptotic", REVENUE, tuned))
    }


@call("option.alpha_split", "Alpha shared by two primaries, and acting alone on one")
def _option_alpha_split() -> Any:
    return {
        "exact_alone": summary_look([PURCHASE], lambda: plan("purchase", exact(), alpha=0.1)),
        "exact_shared": summary_look(
            [PURCHASE, MetricSpec(name="clicked", type="conversion")],
            lambda: plan(("purchase", "clicked"), exact(), alpha=0.1),
        ),
        "asymptotic_alone": summary_look([REVENUE], lambda: plan("revenue", tuned(), alpha=0.1)),
        "asymptotic_shared": summary_look(
            [REVENUE, PURCHASE], lambda: plan(("revenue", "purchase"), tuned(), alpha=0.1)
        ),
    }


@call("option.q", "AnalysisPlan.q for the secondary family: default, typical, ends, outside")
def _option_q() -> Any:
    specs = [PURCHASE, MetricSpec(name="clicked", type="conversion")]
    values = (0.1, 0.2, 0.01, 1e-9, 0.999999, 0.0, 1.0, 1.5, None)

    def family(route: Callable[[], InferenceSpec], q: Any) -> AnalysisPlan:
        options = {} if q is None else {"q": q}
        return AnalysisPlan(secondaries=("purchase", "clicked"), inference=route(), **options)

    return {
        name: {repr(q): summary_look(specs, lambda q=q, r=route: family(r, q)) for q in values}
        for name, route in (("exact", exact), ("asymptotic", tuned))
    }


@call("option.baseline_rate", "baseline_rate: omitted, typical, spellings, ends and outside")
def _option_baseline_rate() -> Any:
    values: tuple[Any, ...] = (
        None,
        0.03,
        0.3,
        Fraction(3, 10),
        "0.3",
        Decimal("0.3"),
        "3/10",
        0.5,
        1e-9,
        1 - 1e-9,
        0,
        1,
        -0.1,
        1.2,
        float("nan"),
        True,
        "high",
    )
    return {
        repr(rate): summary_look(
            [PURCHASE],
            lambda r=rate: plan("purchase", exact(baseline_rate=r)),
        )
        for rate in values
    }


@call("option.expected_decision_sample_size", "Asymptotic tuning target: default 5000 to refusals")
def _option_expected_size() -> Any:
    values: tuple[Any, ...] = (
        None,
        5000,
        200,
        120,
        40,
        4,
        3,
        2,
        1,
        0,
        -5,
        10**9,
        10**30,
        200.0,
        "200",
        True,
    )
    return {
        repr(size): summary_look(
            [REVENUE],
            lambda n=size: plan("revenue", asymptotic(expected_decision_sample_size=n)),
        )
        for size in values
    } | {
        "exact_route": summary_look(
            [PURCHASE], lambda: plan("purchase", exact(expected_decision_sample_size=200))
        )
    }


@call("option.allocation", "Declared allocation: balanced, unequal, unnormalised, extreme, invalid")
def _option_allocation() -> Any:
    allocations: dict[str, Any] = {
        "half": {"control": 0.5, "treatment": 0.5},
        "one_to_four": {"control": 0.2, "treatment": 0.8},
        "unnormalised": {"control": 1, "treatment": 1},
        "extreme": {"control": 0.001, "treatment": 0.999},
        "sums_below_one": {"control": 0.3, "treatment": 0.3},
        "zero_share": {"control": 0.0, "treatment": 1.0},
        "negative": {"control": -0.5, "treatment": 1.5},
        "missing_arm": {"control": 1.0},
        "extra_arm": {"control": 0.4, "treatment": 0.4, "treatment_b": 0.2},
        "none": None,
    }

    def design(allocation: Any, scheme: Any = "independent") -> Any:
        return Randomized(control_group="control", allocation=allocation, allocation_scheme=scheme)

    return {
        route: {
            name: frame_look(
                lambda a=allocation, i=inference, s=spec: summary(
                    ROWS, [s], plan(s.name, i()), design=design(a)
                ),
                snapshot=None,
            )
            for name, allocation in allocations.items()
        }
        for route, spec, inference in (("exact", PURCHASE, exact), ("asymptotic", REVENUE, tuned))
    }


@call("option.allocation_scheme", "Declared assignment schemes: independent, undeclared, refused")
def _option_allocation_scheme() -> Any:
    schemes = ("independent", None, "blocked", "adaptive", "quota", "fixed_counts")
    return {
        route: {
            repr(scheme): frame_look(
                lambda c=scheme, i=inference, s=spec: summary(
                    ROWS,
                    [s],
                    plan(s.name, i()),
                    design=Randomized(
                        control_group="control", allocation=HALF, allocation_scheme=c
                    ),
                ),
                snapshot=None,
            )
            for scheme in schemes
        }
        for route, spec, inference in (("exact", PURCHASE, exact), ("asymptotic", REVENUE, tuned))
    }


@call("option.guardrail_margin", "Guardrail margins become the registered null: sizes and kinds")
def _option_guardrail_margin() -> Any:
    binary = [directed("purchase"), directed("clicked")]
    specs = [directed("purchase"), directed("visits", "mean")]

    def guarded(route: Callable[[], InferenceSpec], metric: str, **margin: Any) -> AnalysisPlan:
        return AnalysisPlan(
            primary="clicked" if route is exact else "purchase",
            guardrails=(ExperimentMetric(metric=metric, **margin),),
            inference=route(),
        )

    margins: dict[str, dict[str, Any]] = {
        "none": {},
        "margin_0.1": {"margin": 0.1},
        "margin_0": {"margin": 0.0},
        "margin_0.99": {"margin": 0.99},
        "margin_1": {"margin": 1.0},
        "margin_2": {"margin": 2.0},
        "margin_negative": {"margin": -0.1},
        "margin_abs": {"margin_abs": 0.5},
    }
    return {
        "exact": {
            name: summary_look(binary, lambda m=margin: guarded(exact, "purchase", **m))
            for name, margin in margins.items()
        },
        "asymptotic": {
            name: summary_look(specs, lambda m=margin: guarded(tuned, "visits", **m))
            for name, margin in margins.items()
        },
        "decreasing_metric": summary_look(
            [directed("purchase"), MetricSpec(name="visits", preferred_direction="decrease")],
            lambda: AnalysisPlan(
                primary="purchase",
                guardrails=(ExperimentMetric(metric="visits", margin=0.1),),
                inference=tuned(),
            ),
        ),
        "no_direction": summary_look(
            [PURCHASE, MetricSpec(name="visits")],
            lambda: AnalysisPlan(primary="purchase", guardrails=("visits",), inference=tuned()),
        ),
    }


# --------------------------------------------------------------------------------------
# Hand-written registrations over raw records: every declared field
# --------------------------------------------------------------------------------------

BINARY_C = [0, 1, 0, 0] * 30
BINARY_T = [1, 1, 0, 1] * 30
MEAN_C = [1, 2, 3, 4, 2, 3] * 20
MEAN_T = [2, 3, 4, 5, 3, 4] * 20


def mean_model(metric: str = "outcome", **changes: Any) -> ScalarMeanModel:
    """A count-clock asymptotic model with every assumption declared; ``changes`` override."""
    return ScalarMeanModel(
        **{
            "metric": metric,
            "rho": Fraction(1, 10),
            "start_count": 2,
            "assignment": "iid_fixed_bernoulli_randomization",
            "treatment_probability": Fraction(1, 2),
            "consistency_and_no_interference": True,
            "segment_membership": "pre_assignment",
            "unit_model": "iid_stationary_potential_outcomes",
            "moments": "finite_2_plus_delta",
            "positive_limiting_variance": True,
            "positive_population_control": True,
            **changes,
        }
    )


def cell(metric: str = "outcome", **changes: Any) -> SequentialCell:
    return SequentialCell(**{"metric": metric, "group_id": "treatment", **changes})


def mean_registration(models: Any = None, cells: Any = None, **changes: Any) -> Any:
    return manual_registration(
        **{
            "models": (mean_model(),) if models is None else models,
            "roster": (cell(),) if cells is None else cells,
            **changes,
        }
    )


def binary(n: int = 24, **options: Any) -> list[dict[str, Any]]:
    return unit_records(BINARY_C[:n], BINARY_T[:n], **options)


def means(n: int = 40, **options: Any) -> list[dict[str, Any]]:
    return unit_records(MEAN_C[:n], MEAN_T[:n], metric="outcome", **options)


def exact_with(**cell_changes: Any) -> Any:
    """Estimate the Bernoulli records under one changed cell."""
    return estimated(
        lambda: manual_registration(roster=(cell("conversion", **cell_changes),)), binary()
    )


def mean_with(records: Any = None, *, models: Any = None, **cell_changes: Any) -> Any:
    """Estimate the mean records under one changed cell or model."""
    return estimated(
        lambda: mean_registration(
            models=None if models is None else models(), cells=(cell(**cell_changes),)
        ),
        means() if records is None else records,
        policy=AsymptoticMean,
    )


@call("manual.cell_alpha", "SequentialCell.alpha: default, typical, ends, outside; spellings")
def _manual_cell_alpha() -> Any:
    values: tuple[Any, ...] = (
        Fraction(1, 20),
        Fraction(1, 10),
        Fraction(1, 1000),
        Fraction(999, 1000),
        Fraction(1, 10**12),
        "0.05",
        "1/20",
        Decimal("0.05"),
        0.05,
        1,
        0,
        Fraction(-1, 20),
        Fraction(3, 2),
        "1e-5",
        True,
        None,
    )
    return {
        "exact": {repr(a): exact_with(alpha=a) for a in values},
        "asymptotic": {repr(a): mean_with(alpha=a) for a in values},
    }


@call("manual.cell_null_lift", "SequentialCell.null_lift: zero, margins, the -1 end and beyond")
def _manual_cell_null_lift() -> Any:
    values: tuple[Any, ...] = (
        0,
        Fraction(1, 10),
        Fraction(-1, 10),
        Fraction(1, 2),
        3,
        Fraction(-999, 1000),
        -1,
        Fraction(-11, 10),
        -2,
        "0.25",
        0.1,
    )
    return {
        "exact": {repr(v): exact_with(null_lift=v) for v in values},
        "asymptotic": {repr(v): mean_with(null_lift=v) for v in values},
    }


@call("manual.cell_alternative", "Cell alternative with and without family membership")
def _manual_cell_alternative() -> Any:
    sides = ("two-sided", "greater", "less", "upper")
    return {
        route: {
            f"{side}{'_family' if family else ''}": go(alternative=side, family=family)
            for side in sides
            for family in (False, True)
        }
        for route, go in (("exact", exact_with), ("asymptotic", mean_with))
    }


@call(
    "manual.one_sided_alpha_half", "One-sided asymptotic cell: alpha below, at and above one half"
)
def _manual_one_sided_alpha_half() -> Any:
    return {
        f"{side}_{alpha}{'_family' if family else ''}": mean_with(
            alternative=side, alpha=alpha, family=family
        )
        for side in ("greater", "less")
        for alpha, family in (
            (Fraction(49, 100), False),
            (Fraction(1, 2), False),
            (Fraction(51, 100), False),
            (Fraction(1, 20), True),
        )
    } | {
        "two_sided_1/2": mean_with(alpha=Fraction(1, 2)),
        "exact_greater_1/2": exact_with(alternative="greater", alpha=Fraction(1, 2)),
        "family_greater_1/2_q_too_small": mean_with(
            alternative="greater", alpha=Fraction(1, 2), family=True
        ),
        "family_greater_1/2": estimated(
            lambda: mean_registration(
                cells=(cell(alternative="greater", alpha=Fraction(1, 2), family=True),),
                q=Fraction(3, 5),
            ),
            means(),
            policy=AsymptoticMean,
        ),
    }


@call("manual.beta_prior", "Beta prior hyperparameters: flat, Jeffreys, informative, tiny, invalid")
def _manual_beta_prior() -> Any:
    def prior(a: Any, b: Any, **more: Any) -> PredictivePrior:
        return PredictivePrior(kind="beta", a=a, b=b, **more)

    def with_priors(control: Callable[[], Any], treatment: Callable[[], Any] | None = None) -> Any:
        return estimated(
            lambda: manual_registration(
                models=(
                    bernoulli_model(
                        control_prior=control(), treatment_prior=(treatment or control)()
                    ),
                )
            ),
            binary(),
        )

    pairs: dict[str, tuple[Any, Any]] = {
        "flat": (1, 1),
        "jeffreys": (Fraction(1, 2), Fraction(1, 2)),
        "informative": (3, 7),
        "weighted_baseline": (Fraction(3, 10), Fraction(97, 10)),
        "tiny": (Fraction(1, 10**9), Fraction(1, 10**9)),
        "large": (1000, 3000),
        "decimal_strings": ("0.3", "9.7"),
        "zero_a": (0, 1),
        "negative_b": (1, -1),
        "missing_b": (1, None),
    }
    return {name: with_priors(lambda p=pair: prior(*p)) for name, pair in pairs.items()} | {
        "different_arms": with_priors(lambda: prior(1, 1), lambda: prior(2, 5)),
        "beta_with_gaussian_fields": with_priors(lambda: prior(1, 1, kappa=1)),
        "nig_on_bernoulli": with_priors(
            lambda: PredictivePrior(kind="nig", kappa=1, nu=2, mean=(0,), scale=((2,),))
        ),
    }


@call("manual.scalar_tuning", "ScalarMeanModel rho, start_count and treatment_probability")
def _manual_scalar_tuning() -> Any:
    def tuned_model(**changes: Any) -> Any:
        return mean_with(models=lambda: (mean_model(**changes),))

    return {
        "rho": {
            repr(rho): tuned_model(rho=rho)
            for rho in (
                Fraction(1, 10),
                Fraction(1, 100),
                Fraction(1, 10**6),
                5,
                "0.25",
                0.1,
                0,
                Fraction(-1, 10),
            )
        },
        "start_count": {
            repr(start): tuned_model(start_count=start)
            for start in (2, 5, 40, 41, 1000, 1, 0, -3, 2.0, "2", True)
        },
        "treatment_probability": {
            repr(p): tuned_model(treatment_probability=p)
            for p in (
                Fraction(1, 2),
                Fraction(1, 5),
                Fraction(999, 1000),
                Fraction(1, 1000),
                0,
                1,
                Fraction(3, 2),
            )
        },
    }


@call("manual.registration_fields", "Registration q, reveal window, identities and declared flags")
def _manual_registration_fields() -> Any:
    def registered(**changes: Any) -> Any:
        return estimated(lambda: manual_registration(**changes), binary())

    def revealed(**changes: Any) -> Any:
        def build() -> Any:
            base = {
                "filtration_id": "finalized-randomization-units-v1",
                "independent_unit_vectors": True,
                "simultaneous_metrics": True,
                "outcome_independent_order": True,
                "immutable_finalized_outcomes": True,
                "longest_window_days": 14,
            }
            return manual_registration(reveal=JointReveal(**{**base, **changes}))

        return estimated(build, binary())

    return {
        "q": {
            repr(q): registered(q=q)
            for q in (
                Fraction(1, 10),
                Fraction(1, 5),
                Fraction(1, 10**9),
                Fraction(999, 1000),
                0,
                1,
                2,
            )
        },
        "longest_window_days": {
            repr(days): revealed(longest_window_days=days)
            for days in (14, 0, 1, 3650, -1, 1.5, "14")
        },
        "reveal_flags": {
            flag: revealed(**{flag: False})
            for flag in (
                "independent_unit_vectors",
                "simultaneous_metrics",
                "outcome_independent_order",
                "immutable_finalized_outcomes",
            )
        },
        "empty_filtration": revealed(filtration_id=""),
        "not_committed": registered(committed_before_data=False),
        "empty_source": registered(source_id=""),
        "empty_definitions": registered(definitions_id=""),
        "version_1": registered(version=1),
        "version_3": registered(version=3),
        "finite_looks": attempt(
            lambda: SequentialRegistration.model_validate(
                {**manual_registration().model_dump(), "finite_looks": 5}
            )
        ),
        "unknown_field": registered(schedule="weekly"),
        "population_triggered": registered(population="triggered"),
        "no_models": registered(models=()),
        "no_roster": registered(roster=()),
        "control_in_roster": registered(roster=(cell("conversion", group_id="control"),)),
        "unmodelled_cell": registered(roster=(cell("conversion"), cell("other"))),
        "unused_model": registered(
            models=(bernoulli_model(), bernoulli_model("other")), roster=(cell("conversion"),)
        ),
        "duplicate_model": registered(models=(bernoulli_model(), bernoulli_model())),
        "duplicate_cell": registered(roster=(cell("conversion"), cell("conversion"))),
        "model_without_positive_control": attempt(
            lambda: bernoulli_model(positive_population_control=False)
        ),
        "bernoulli_with_denominators": attempt(
            lambda: bernoulli_model(positive_population_denominators=True)
        ),
        "uptake_model_itt_cell": registered(models=(bernoulli_model(observable="uptake"),)),
        "compliance_cell_outcome_model": registered(
            roster=(cell("conversion", estimand="compliance"),)
        ),
        "two_segment_dimensions": attempt(
            lambda: cell("conversion", segment=(("country", "US"), ("plan", "pro")))
        ),
        "duplicate_segment_dimension": attempt(
            lambda: cell("conversion", segment=(("country", "US"), ("country", "CA")))
        ),
    }


@call("manual.asymptotic_laws", "The four asymptotic laws on raw vectors, and what each refuses")
def _manual_asymptotic_laws() -> Any:
    ratio = lambda: (mean_model(law="ratio_mean", positive_population_denominators=True),)  # noqa: E731
    adjusted = lambda: (mean_model(law="adjusted_mean"),)  # noqa: E731
    adjusted_ratio = lambda: (  # noqa: E731
        mean_model(law="adjusted_ratio_mean", positive_population_denominators=True),
    )
    c, t = MEAN_C[:40], MEAN_T[:40]
    pairs = unit_records(
        [(y, 2 + i % 2) for i, y in enumerate(c)],
        [(y, 2 + (i + 1) % 2) for i, y in enumerate(t)],
        metric="outcome",
    )
    with_x = unit_records(
        [(y, y + i % 3) for i, y in enumerate(c)],
        [(y, y - 1 + i % 3) for i, y in enumerate(t)],
        metric="outcome",
    )
    triples = unit_records(
        [(y, 2 + i % 2, y + i % 3) for i, y in enumerate(c)],
        [(y, 2 + (i + 1) % 2, y - 1 + i % 3) for i, y in enumerate(t)],
        metric="outcome",
    )
    fixed = PredeclaredAdjustment(coefficient=Fraction(1, 2), center=2)
    return {
        "scalar_mean": estimated(mean_registration, means(), policy=AsymptoticMean, evidence=True),
        "ratio_mean": estimated(
            lambda: mean_registration(models=ratio()), pairs, policy=AsymptoticMean, evidence=True
        ),
        "adjusted_mean": estimated(
            lambda: mean_registration(models=adjusted()),
            with_x,
            policy=AsymptoticMean,
            evidence=True,
        ),
        "adjusted_ratio_mean": estimated(
            lambda: mean_registration(models=adjusted_ratio()),
            triples,
            policy=AsymptoticMean,
            evidence=True,
        ),
        "predeclared_adjustment": mean_with(models=lambda: (mean_model(adjustment=fixed),)),
        "scalar_given_pairs": mean_with(pairs),
        "ratio_given_scalars": mean_with(models=ratio),
        "ratio_given_triples": mean_with(triples, models=ratio),
        "adjusted_ratio_given_pairs": mean_with(pairs, models=adjusted_ratio),
        "ratio_without_denominator_flag": mean_with(
            pairs, models=lambda: (mean_model(law="ratio_mean"),)
        ),
        "scalar_with_denominator_flag": mean_with(
            models=lambda: (mean_model(positive_population_denominators=True),)
        ),
        "adjustment_on_adjusted_law": mean_with(
            with_x, models=lambda: (mean_model(law="adjusted_mean", adjustment=fixed),)
        ),
        "direct_construction_on_ratio": mean_with(
            pairs,
            models=lambda: (
                mean_model(
                    law="ratio_mean",
                    positive_population_denominators=True,
                    construction="direct_shifted_contrast_v1",
                ),
            ),
        ),
        "gaussian_law": estimated(
            lambda: manual_registration(
                models=(
                    bernoulli_model(
                        law="gaussian",
                        control_prior=PredictivePrior(
                            kind="nig", kappa=1, nu=2, mean=(0,), scale=((2,),)
                        ),
                        treatment_prior=PredictivePrior(
                            kind="nig", kappa=1, nu=2, mean=(0,), scale=((2,),)
                        ),
                    ),
                )
            ),
            unit_records(MEAN_C[:12], MEAN_T[:12]),
        ),
        "gaussian_ratio_law": estimated(
            lambda: manual_registration(
                models=(
                    bernoulli_model(
                        law="gaussian_ratio",
                        positive_population_denominators=True,
                        control_prior=PredictivePrior(
                            kind="niw", kappa=1, nu=4, mean=(0, 1), scale=((2, 0), (0, 2))
                        ),
                        treatment_prior=PredictivePrior(
                            kind="niw", kappa=1, nu=4, mean=(0, 1), scale=((2, 0), (0, 2))
                        ),
                    ),
                )
            ),
            unit_records([(y, 2) for y in MEAN_C[:12]], [(y, 2) for y in MEAN_T[:12]]),
        ),
        "bernoulli_under_asymptotic_policy": estimated(
            manual_registration, binary(), policy=AsymptoticMean
        ),
        "scalar_under_always_valid_policy": estimated(mean_registration, means()),
        "mixed_exact_and_asymptotic": estimated(
            lambda: mean_registration(
                models=(mean_model(), bernoulli_model()), cells=(cell(), cell("conversion"))
            ),
            means(),
            policy=AsymptoticMean,
        ),
        "two_treatment_arms": estimated(
            lambda: mean_registration(cells=(cell(), cell(group_id="treatment_b"))),
            means(),
            policy=AsymptoticMean,
        ),
        "unequal_probabilities": estimated(
            lambda: mean_registration(
                models=(mean_model(), mean_model("other", treatment_probability=Fraction(1, 3))),
                cells=(cell(), cell("other")),
            ),
            means(),
            policy=AsymptoticMean,
        ),
        "family_allocations_exceed_q": estimated(
            lambda: mean_registration(
                models=(mean_model(), mean_model("other")),
                cells=(
                    cell(family=True, alpha=Fraction(2, 25)),
                    cell("other", family=True, alpha=Fraction(2, 25)),
                ),
            ),
            means(),
            policy=AsymptoticMean,
        ),
    }


@call("manual.records", "Raw record shapes capture accepts and refuses")
def _manual_records() -> Any:
    def captured(
        records: Any, registration: Callable[[], Any] = manual_registration, **o: Any
    ) -> Any:
        return attempt(lambda: carried(capture(registration(), records, **o)))

    base = binary(4)

    def changed(index: int, **changes: Any) -> list[dict[str, Any]]:
        return [{**r, **changes} if i == index else r for i, r in enumerate(base)]

    def without(index: int, key: str) -> list[dict[str, Any]]:
        return [{k: v for k, v in r.items() if i != index or k != key} for i, r in enumerate(base)]

    return {
        "accepted": captured(base),
        "generator": captured(r for r in base),
        "empty": captured([]),
        "not_finalized": captured(base, finalized=False),
        "other_source_id": captured(base, source_id="other"),
        "other_definitions_id": captured(base, definitions_id="other"),
        "duplicate_unit": captured([*base, base[0]]),
        "unknown_group": captured(changed(1, group_id="holdout")),
        "integer_unit_id": captured(changed(0, unit_id=7)),
        "integer_group_id": captured(changed(0, group_id=0)),
        "missing_values": captured(without(0, "values")),
        "missing_segments": captured(without(0, "segments")),
        "missing_metric": captured(changed(0, values={})),
        "extra_metric": captured(changed(0, values={"conversion": 0, "other": 1})),
        "extra_key": captured(changed(0, weight=2)),
        "undeclared_segment": captured(changed(0, segments={"country": "US"})),
        "value_two": captured(changed(0, values={"conversion": 2})),
        "value_negative": captured(changed(0, values={"conversion": -1})),
        "value_half": captured(changed(0, values={"conversion": 0.5})),
        "value_true": captured(changed(0, values={"conversion": True})),
        "value_one_float": captured(changed(0, values={"conversion": 1.0})),
        "value_none": captured(changed(0, values={"conversion": None})),
        "value_text": captured(changed(0, values={"conversion": "1"})),
        "value_nan": captured(changed(0, values={"conversion": float("nan")})),
        "reveal_cursor": captured(base, reveal_cursor=day(3)),
        "assignment_counts": captured(base, assignment_counts={"control": 5, "treatment": 4}),
        "assignment_counts_short": captured(base, assignment_counts={"control": 1, "treatment": 4}),
        "assignment_counts_unknown_arm": captured(base, assignment_counts={"holdout": 3}),
        "mean_values": {
            "fraction": captured(
                unit_records([Fraction(1, 3)] * 2, [Fraction(2, 3), 1], metric="outcome"),
                mean_registration,
            ),
            "decimal": captured(
                unit_records([Decimal("0.1")] * 2, [Decimal("0.2"), 1], metric="outcome"),
                mean_registration,
            ),
            "float": captured(
                unit_records([0.1, 0.2], [0.3, 1e300], metric="outcome"), mean_registration
            ),
            "infinity": captured(
                unit_records([0.1, 0.2], [0.3, float("inf")], metric="outcome"), mean_registration
            ),
            "nan": captured(
                unit_records([0.1, 0.2], [0.3, float("nan")], metric="outcome"), mean_registration
            ),
            "text": captured(
                unit_records([0.1, 0.2], [0.3, "4"], metric="outcome"), mean_registration
            ),
            "bool": captured(
                unit_records([0.1, 0.2], [0.3, True], metric="outcome"), mean_registration
            ),
            "none": captured(
                unit_records([0.1, 0.2], [0.3, None], metric="outcome"), mean_registration
            ),
        },
    }


# --------------------------------------------------------------------------------------
# Thresholds: one look on each side
# --------------------------------------------------------------------------------------


@call("threshold.exact_crossing", "Exact conversion looks either side of each boundary crossing")
def _threshold_exact_crossing() -> Any:
    return {
        f"pairs_{n}": estimated(manual_registration, binary(n), evidence=n == 21)
        for n in (20, 21, 22, 23, 24)
    }


@call("threshold.asymptotic_start_and_crossing", "Asymptotic set by look: start, shape, crossing")
def _threshold_asymptotic() -> Any:
    return (
        {
            f"pairs_{n}": estimated(mean_registration, means(n), policy=AsymptoticMean)
            for n in (0, 1, 2, 4, 5, 8, 9, 31, 32)
        }
        | {
            f"start_4_pairs_{n}": mean_with(means(n), models=lambda: (mean_model(start_count=4),))
            for n in (3, 4)
        }
        | {
            "start_4_uneven_arms": mean_with(
                unit_records(MEAN_C[:6], MEAN_T[:3], metric="outcome"),
                models=lambda: (mean_model(start_count=4),),
            ),
            "start_41_at_40": mean_with(means(40), models=lambda: (mean_model(start_count=41),)),
        }
    )


@call(
    "threshold.variance_and_means", "Zero variance, a missing arm, zero and negative control means"
)
def _threshold_variance() -> Any:
    def of(control: Sequence[Any], treatment: Sequence[Any]) -> Any:
        return mean_with(unit_records(control, treatment, metric="outcome"))

    varied = MEAN_T[:12]
    return {
        "both_constant": of([2] * 6, [3] * 6),
        "control_constant": of([2] * 6, varied[:6]),
        "treatment_constant": of(varied[:6], [3] * 6),
        "one_unit_differs": of([2] * 5 + [2.000001], [3] * 5 + [3.000001]),
        "control_mean_zero": of([-1, 1] * 6, varied),
        "control_mean_negative": of([-1, -2] * 6, varied),
        "treatment_mean_negative": of(varied, [-1, -2] * 6),
        "both_means_negative": of([-1, -2] * 6, [-2, -4] * 6),
        "all_zero": of([0] * 6, [0] * 6),
        "no_treatment": of(varied[:6], []),
        "no_control": of([], varied[:6]),
        "single_treatment": of(varied[:6], [3]),
    }


@call(
    "threshold.ratio_denominators",
    "Ratio law: zero, near-zero, negative and separated denominators",
)
def _threshold_denominators() -> Any:
    ratio = lambda: (mean_model(law="ratio_mean", positive_population_denominators=True),)  # noqa: E731
    c, t = MEAN_C[:30], MEAN_T[:30]

    def of(
        control_den: Callable[[int], Any], treatment_den: Callable[[int], Any], **cells: Any
    ) -> Any:
        return mean_with(
            unit_records(
                [(y, control_den(i)) for i, y in enumerate(c)],
                [(y, treatment_den(i)) for i, y in enumerate(t)],
                metric="outcome",
            ),
            models=ratio,
            **cells,
        )

    steady = lambda i: 2 + i % 2  # noqa: E731
    return {
        "steady": of(steady, steady),
        "control_zero": of(lambda i: 0, steady),
        "treatment_zero": of(steady, lambda i: 0),
        "control_mean_zero": of(lambda i: (-1) ** i, steady),
        "control_near_zero": of(lambda i: (-1) ** i + 0.01, steady),
        "control_weak": of(lambda i: (-1) ** i + 0.4, steady),
        "control_moderate": of(lambda i: (-1) ** i + 0.8, steady),
        "treatment_near_zero": of(steady, lambda i: (-1) ** i + 0.01),
        "control_negative": of(lambda i: -steady(i), steady),
        "constant_denominators": of(lambda i: 2, lambda i: 2),
        "near_zero_wide_alpha": of(lambda i: (-1) ** i + 0.4, steady, alpha=Fraction(1, 2)),
        "near_zero_tight_alpha": of(lambda i: (-1) ** i + 0.4, steady, alpha=Fraction(1, 1000)),
        "near_zero_family": of(lambda i: (-1) ** i + 0.4, steady, family=True),
    }


@call(
    "threshold.adjusted_covariates", "Adjusted laws: constant, collinear and imbalanced covariates"
)
def _threshold_covariates() -> Any:
    adjusted = lambda: (mean_model(law="adjusted_mean"),)  # noqa: E731
    c, t = MEAN_C[:30], MEAN_T[:30]

    def of(control_x: Callable[[int, Any], Any], treatment_x: Callable[[int, Any], Any]) -> Any:
        return estimated(
            lambda: mean_registration(models=adjusted()),
            unit_records(
                [(y, control_x(i, y)) for i, y in enumerate(c)],
                [(y, treatment_x(i, y)) for i, y in enumerate(t)],
                metric="outcome",
            ),
            policy=AsymptoticMean,
        )

    noisy = lambda i, y: y + i % 3  # noqa: E731
    return {
        "informative": of(noisy, lambda i, y: y - 1 + i % 3),
        "both_constant": of(lambda i, y: 1, lambda i, y: 1),
        "control_constant": of(lambda i, y: 1, noisy),
        "collinear_with_outcome": of(lambda i, y: 2 * y, lambda i, y: 2 * y),
        "uncorrelated": of(lambda i, y: i % 2, lambda i, y: (i + 1) % 2),
        "imbalanced": of(noisy, lambda i, y: y + 40 + i % 3),
    }


@call("threshold.exact_arms_and_events", "Exact rows with an empty arm, no events or only events")
def _threshold_exact_arms() -> Any:
    def of(control: Sequence[int], treatment: Sequence[int], **cells: Any) -> Any:
        return estimated(
            lambda: manual_registration(roster=(cell("conversion", **cells),)),
            unit_records(control, treatment),
            evidence=False,
        )

    return {
        "no_records": of([], []),
        "treatment_only": of([], [1, 0, 1, 1]),
        "control_only": of([0, 1, 0, 0], []),
        "one_each": of([0], [1]),
        "control_no_events": of([0] * 12, [1, 0, 1, 1] * 3),
        "treatment_no_events": of([1, 0, 1, 1] * 3, [0] * 12),
        "no_events": of([0] * 12, [0] * 12),
        "all_events": of([1] * 12, [1] * 12),
        "control_all_events": of([1] * 12, [1, 0, 1, 1] * 3),
        "control_no_events_greater": of([0] * 12, [1, 0, 1, 1] * 3, alternative="greater"),
        "treatment_no_events_less": of([1, 0, 1, 1] * 3, [0] * 12, alternative="less"),
        "strong_effect": of([0] * 40, [1] * 40),
        "strong_harm": of([1] * 40, [0] * 40),
    }


# --------------------------------------------------------------------------------------
# State between looks: summary frames
# --------------------------------------------------------------------------------------

LOOKS = 6
ENROLLING = cohort(90, days=LOOKS, rates=(0.5, 0.8), shift=2.0, salt=3)
ENROLLING_COLUMNS = ("purchase", "revenue", "clicked", "visits", "pre")


def enrolled_by(
    last_day: int, units: Sequence[Mapping[str, Any]] = ENROLLING
) -> list[dict[str, Any]]:
    """Summary rows of the units exposed on or before a day index: one look's finalized frame."""
    return summary_rows([u for u in units if u["day"] <= last_day], *ENROLLING_COLUMNS)


def through_json(snapshot: Any) -> Any:
    """A snapshot as a later process holds it: saved as JSON and read back."""
    return None if snapshot is None else snapshot_from_json(snapshot.model_dump_json())


def frame_looks(
    metrics: Sequence[MetricSpec],
    plan_of: Callable[[], AnalysisPlan],
    *,
    freeze: Mapping[int, Sequence[str]] | None = None,
    looks: Sequence[int] = tuple(range(LOOKS)),
    rows_of: Callable[[int], Any] = enrolled_by,
    carry: Callable[[Any], Any] = through_json,
    **binding: Any,
) -> dict[str, Any]:
    """Capture look after look on a fresh frame, handing each snapshot to the next as ``previous``."""
    out: dict[str, Any] = {}
    previous = None
    for index in looks:
        step: dict[str, Any] = {}
        out[f"look{index}"] = step
        try:
            experiment, reader = summary(rows_of(index), metrics, plan_of(), **binding)
        except Exception as error:
            step["bind"] = {"$raised": refusal(error)}
            continue
        with reader:
            try:
                snapshot = capture_sequential(
                    experiment,
                    reader,
                    finalized=True,
                    previous=carry(previous),
                    freeze=list((freeze or {}).get(index, ())),
                )
            except Exception as error:
                step["capture"] = {"$raised": refusal(error)}
                continue
            step["capture"] = carried(snapshot)
            step.update(look(experiment, reader, snapshot=None))
            previous = snapshot
    return out


@call("state.summary_looks_exact", "Six looks of exact conversion, each continuing the saved one")
def _state_summary_exact() -> Any:
    return frame_looks([PURCHASE], lambda: plan("purchase", exact()))


@call(
    "state.summary_looks_asymptotic",
    "Six looks of an asymptotic mean, each continuing the saved one",
)
def _state_summary_asymptotic() -> Any:
    return frame_looks([REVENUE], lambda: plan("revenue", tuned()))


@call(
    "state.freeze_then_three_more_looks",
    "Stop a metric at look 2; three later looks keep its evidence",
)
def _state_freeze() -> Any:
    return {
        "asymptotic": frame_looks(
            [REVENUE], lambda: plan("revenue", tuned()), freeze={2: ["revenue"]}
        ),
        "exact": frame_looks(
            [PURCHASE], lambda: plan("purchase", exact()), freeze={2: ["purchase"]}
        ),
    }


@call("state.freeze_family_members", "Freeze one secondary, then another: e-BH is redone each look")
def _state_freeze_family() -> Any:
    clicked = MetricSpec(name="clicked", type="conversion")
    return {
        "exact": frame_looks(
            [PURCHASE, clicked],
            lambda: AnalysisPlan(secondaries=("purchase", "clicked"), inference=exact()),
            freeze={1: ["clicked"], 3: ["purchase"]},
        ),
        "asymptotic": frame_looks(
            [REVENUE, PURCHASE, clicked],
            lambda: AnalysisPlan(
                primary="revenue", secondaries=("purchase", "clicked"), inference=tuned()
            ),
            freeze={1: ["clicked"], 3: ["revenue", "purchase"]},
        ),
    }


@call(
    "state.freeze_refusals",
    "Freezes that name nothing, an absent metric or a metric already stopped",
)
def _state_freeze_refusals() -> Any:
    go = lambda **o: frame_looks([REVENUE], lambda: plan("revenue", tuned()), **o)  # noqa: E731
    one_arm = lambda index: [  # noqa: E731
        r for r in enrolled_by(index) if index > 0 or r["variant"] == "control"
    ]
    return {
        "absent_metric": go(freeze={1: ["absent"]}, looks=(0, 1, 2)),
        "twice": go(freeze={1: ["revenue"], 2: ["revenue"]}, looks=(0, 1, 2, 3)),
        "empty_list": go(freeze={1: []}, looks=(0, 1)),
        "duplicate_names": go(freeze={1: ["revenue", "revenue"]}, looks=(0, 1, 2)),
        "before_both_arms": go(
            freeze={0: ["revenue"], 1: ["revenue"]}, looks=(0, 1, 2), rows_of=one_arm
        ),
        "before_control_arrives": go(
            freeze={0: ["revenue"], 1: ["revenue"]},
            looks=(0, 1, 2),
            rows_of=lambda index: [
                r for r in enrolled_by(index) if index > 0 or r["variant"] == "treatment"
            ],
        ),
    }


@call("state.same_look_and_restart", "The same look again, a look without previous, a skipped look")
def _state_same_look() -> Any:
    out: dict[str, Any] = {}
    experiment, reader = summary(enrolled_by(1), [REVENUE], plan("revenue", tuned()))
    with reader:
        first = capture_sequential(experiment, reader, finalized=True)
        out["first"] = carried(first)
        out["again_equal"] = attempt(
            lambda: capture_sequential(experiment, reader, finalized=True) == first
        )
        out["own_parent_equal"] = attempt(
            lambda: capture_sequential(experiment, reader, finalized=True, previous=first) == first
        )
        out["snapshot_with_previous_equal"] = attempt(
            lambda: sequential_snapshot(experiment, reader, previous=first) == first
        )
    experiment, reader = summary(enrolled_by(3), [REVENUE], plan("revenue", tuned()))
    with reader:
        out["skipped_look"] = attempt(
            lambda: carried(capture_sequential(experiment, reader, finalized=True, previous=first))
        )
    experiment, reader = summary(enrolled_by(3), [REVENUE], plan("revenue", tuned()))
    with reader:
        out["restart_without_previous"] = attempt(
            lambda: carried(capture_sequential(experiment, reader, finalized=True))
        )
        out["restart_then_link"] = attempt(
            lambda: carried(capture_sequential(experiment, reader, finalized=True, previous=first))
        )
        out["run"] = look(experiment, reader, snapshot="carried")
    return out


def _continue_from(parent_rows: Any, child_rows: Any, **changes: Any) -> Any:
    """Capture a parent look, then continue it on other rows or under changed declarations."""
    metrics = changes.pop("metrics", [REVENUE])
    child_metrics = changes.pop("child_metrics", metrics)
    plan_of = changes.pop("plan_of", lambda: plan(metrics[0].name, tuned()))
    child_plan_of = changes.pop("child_plan_of", plan_of)
    experiment, reader = summary(parent_rows, metrics, plan_of())
    with reader:
        parent = capture_sequential(experiment, reader, finalized=True)

    def continued_look() -> Any:
        child, child_reader = summary(child_rows, child_metrics, child_plan_of(), **changes)
        with child_reader:
            return carried(
                capture_sequential(
                    child, child_reader, finalized=True, previous=through_json(parent)
                )
            )

    return attempt(continued_look)


@call(
    "state.refuse_rewritten_prefix", "Continuations whose earlier records changed: what and where"
)
def _state_refuse_rewrite() -> Any:
    parent, child = enrolled_by(2), enrolled_by(3)

    def edited(index: int, **changes: Any) -> list[dict[str, Any]]:
        return [{**row, **changes} if i == index else row for i, row in enumerate(child)]

    late = {**child[-1], "user_id": "late-unit", "enrolled_on": day(1)}
    early = {**child[-1], "user_id": "a-first", "enrolled_on": day(1) - timedelta(days=3)}
    newest = {**child[-1], "user_id": "newest-unit", "enrolled_on": day(4)}
    flipped = "treatment" if child[20]["variant"] == "control" else "control"
    return {
        "unchanged": _continue_from(parent, child),
        "value_changed": _continue_from(parent, edited(40, revenue=99.0)),
        "value_changed_by_one_ulp": _continue_from(
            parent, edited(40, revenue=float(child[40]["revenue"]) + 1e-15 + 8.9e-16)
        ),
        "unit_deleted": _continue_from(parent, [r for i, r in enumerate(child) if i != 10]),
        "unit_reassigned": _continue_from(parent, edited(20, variant=flipped)),
        "unit_renamed": _continue_from(parent, edited(7, user_id="renamed")),
        "late_unit_inside_prefix": _continue_from(parent, [*child, late]),
        "early_unit_before_prefix": _continue_from(parent, [*child, early]),
        "new_unit_after_prefix": _continue_from(parent, [*child, newest]),
        "exposure_moved_later": _continue_from(parent, edited(3, enrolled_on=day(4))),
        "rows_reordered": _continue_from(parent, child[::-1]),
        "fewer_units_than_parent": _continue_from(parent, enrolled_by(1)),
        "same_units_as_parent": _continue_from(parent, parent),
        "unrelated_column_changed": _continue_from(
            parent, edited(40, clicked=1 - child[40]["clicked"])
        ),
    }


@call("state.refuse_changed_declarations", "Continuations under a changed plan, metric or design")
def _state_refuse_declarations() -> Any:
    parent, child = enrolled_by(2), enrolled_by(3)
    go = lambda **c: _continue_from(parent, child, **c)  # noqa: E731
    exact_plan = lambda **o: lambda: plan("purchase", exact(**o))  # noqa: E731
    return {
        "alpha": go(child_plan_of=lambda: plan("revenue", tuned(), alpha=0.1)),
        "alternative": go(child_plan_of=lambda: plan("revenue", tuned(), alternative="greater")),
        "tuning": go(
            child_plan_of=lambda: plan("revenue", asymptotic(expected_decision_sample_size=300))
        ),
        "route": go(child_metrics=[PURCHASE], child_plan_of=exact_plan()),
        "metric_renamed": go(
            child_metrics=[MetricSpec(name="sales", value_column="revenue")],
            child_plan_of=lambda: plan("sales", tuned()),
        ),
        "metric_added": go(
            child_metrics=[REVENUE, PURCHASE],
            child_plan_of=lambda: AnalysisPlan(
                primary="revenue", secondaries=("purchase",), inference=tuned()
            ),
        ),
        "missing_policy": go(child_metrics=[MetricSpec(name="revenue", missing="zero")]),
        "winsorized": go(
            child_metrics=[MetricSpec(name="revenue", winsorization=Winsorization(upper_value=9.0))]
        ),
        "experiment_id": go(experiment_id="other"),
        "allocation": go(
            design=Randomized(
                control_group="control",
                allocation={"control": 0.4, "treatment": 0.6},
                allocation_scheme="independent",
            )
        ),
        "scheme_undeclared": go(design=Randomized(control_group="control", allocation=HALF)),
        "baseline_rate": _continue_from(
            parent,
            child,
            metrics=[PURCHASE],
            plan_of=exact_plan(),
            child_plan_of=exact_plan(baseline_rate=0.3),
        ),
        "exact_unchanged": _continue_from(parent, child, metrics=[PURCHASE], plan_of=exact_plan()),
    }


def _edit_json(saved: str, edit: Callable[[dict[str, Any]], None]) -> str:
    payload = json.loads(saved)
    edit(payload)
    return json.dumps(payload)


@call("state.refuse_edited_file", "A saved snapshot edited before it is read back or continued")
def _state_refuse_edited() -> Any:
    experiment, reader = summary(enrolled_by(1), [REVENUE], plan("revenue", tuned()))
    with reader:
        saved = capture_sequential(
            experiment, reader, finalized=True, freeze=["revenue"]
        ).model_dump_json()

    def continued_from(text: str) -> Any:
        def steps() -> Any:
            parent = snapshot_from_json(text)
            child, child_reader = summary(enrolled_by(2), [REVENUE], plan("revenue", tuned()))
            with child_reader:
                return carried(
                    capture_sequential(child, child_reader, finalized=True, previous=parent)
                )

        return attempt(steps)

    def edit(change: Callable[[dict[str, Any]], None]) -> Any:
        return continued_from(_edit_json(saved, change))

    def set_in(*path: Any, value: Any) -> Callable[[dict[str, Any]], None]:
        def change(payload: dict[str, Any]) -> None:
            target: Any = payload
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value

        return change

    def drop(*path: Any) -> Callable[[dict[str, Any]], None]:
        def change(payload: dict[str, Any]) -> None:
            target: Any = payload
            for key in path[:-1]:
                target = target[key]
            del target[path[-1]]

        return change

    payload = json.loads(saved)
    duplicated = saved.replace('"version":2,', '"version":2,"version":2,', 1)
    return {
        "keys": sorted(payload),
        "unedited": continued_from(saved),
        "state_count": edit(set_in("states", 0, "n", value=payload["states"][0]["n"] + 1)),
        "state_mean": edit(set_in("states", 0, "mean", value=["1/3"])),
        "record_digest": edit(set_in("records", 0, "digest", value="0" * 64)),
        "record_group": edit(set_in("records", 0, "group_id", value="treatment")),
        "record_dropped": edit(lambda p: p["records"].pop()),
        "records_swapped": edit(lambda p: p["records"].reverse()),
        "prefix_id": edit(set_in("prefix_id", value="0" * 64)),
        "registration_id": edit(set_in("registration_id", value="0" * 64)),
        "registration_alpha": edit(set_in("registration", "roster", 0, "alpha", value="1/2")),
        "registration_source": edit(set_in("registration", "source_id", value="other")),
        "registration_version": edit(set_in("registration", "version", value=1)),
        "snapshot_version_1": edit(set_in("version", value=1)),
        "snapshot_version_3": edit(set_in("version", value=3)),
        "not_finalized": edit(set_in("finalized", value=False)),
        "frozen_removed": edit(set_in("frozen", value=[])),
        "frozen_status_current": edit(set_in("frozen", 0, "status", value="current")),
        "ancestors_removed": edit(set_in("ancestors", value=[])),
        "parent_id_set": edit(set_in("parent_id", value="0" * 64)),
        "assignment_counts": edit(
            set_in("assignment_counts", value={"control": 1, "treatment": 1})
        ),
        "population_triggered": edit(set_in("population", value="triggered")),
        "unknown_key": edit(set_in("looks", value=3)),
        "missing_states": edit(drop("states")),
        "missing_registration": edit(drop("registration")),
        "float_alpha": continued_from(saved.replace('"alpha":"', '"alpha":0.05,"x":"', 1)),
        "duplicate_key": continued_from(duplicated),
        "not_json": continued_from(saved[:-20]),
        "empty_text": continued_from(""),
        "json_list": continued_from("[]"),
        "json_null": continued_from("null"),
        "bytes": attempt(lambda: checkpoint(snapshot_from_json(saved.encode()), brief=True)),  # type: ignore[arg-type]
        "round_trip_equal": attempt(lambda: snapshot_from_json(saved).model_dump_json() == saved),
    }


@call("state.stale_parent_after_freeze", "A parent captured before a freeze cannot undo it")
def _state_stale_parent() -> Any:
    out: dict[str, Any] = {}
    experiment, reader = summary(enrolled_by(1), [REVENUE], plan("revenue", tuned()))
    with reader:
        before = capture_sequential(experiment, reader, finalized=True)
    experiment, reader = summary(enrolled_by(2), [REVENUE], plan("revenue", tuned()))
    with reader:
        unfrozen = capture_sequential(experiment, reader, finalized=True, previous=before)
        frozen = capture_sequential(
            experiment, reader, finalized=True, previous=unfrozen, freeze=["revenue"]
        )
        out["frozen"] = carried(frozen)
        out["link_to_earlier_parent"] = attempt(
            lambda: carried(capture_sequential(experiment, reader, finalized=True, previous=before))
        )
        out["link_to_unfrozen_same_look"] = attempt(
            lambda: carried(
                capture_sequential(experiment, reader, finalized=True, previous=unfrozen)
            )
        )
        out["after"] = attempt(lambda: carried(sequential_snapshot(experiment, reader)))
    experiment, reader = summary(enrolled_by(3), [REVENUE], plan("revenue", tuned()))
    with reader:
        out["later_from_unfrozen_parent"] = attempt(
            lambda: carried(
                capture_sequential(experiment, reader, finalized=True, previous=unfrozen)
            )
        )
    experiment, reader = summary(enrolled_by(3), [REVENUE], plan("revenue", tuned()))
    with reader:
        out["later_from_frozen_parent"] = attempt(
            lambda: carried(capture_sequential(experiment, reader, finalized=True, previous=frozen))
        )
        out["later_run"] = look(experiment, reader, snapshot=None)
    return out


# --------------------------------------------------------------------------------------
# State between looks: raw records
# --------------------------------------------------------------------------------------


@call(
    "state.raw_append_and_full_prefix",
    "Raw records: append new units, or recapture the whole prefix",
)
def _state_raw_append() -> Any:
    registration = manual_registration()
    policy = AlwaysValid(registration=registration)
    cuts = (0, 8, 20, 21, 24)
    out: dict[str, Any] = {}
    appended = full = None
    for index, (start, stop) in enumerate(zip(cuts, cuts[1:], strict=False)):
        new = unit_records(BINARY_C[start:stop], BINARY_T[start:stop], offset=start)
        appended = capture(
            registration, new, previous=through_json(appended), append=appended is not None
        )
        full = capture(registration, binary(stop), previous=full)
        out[f"step{index}"] = {
            "appended": carried(appended),
            "same_as_full_prefix": appended == full,
            "decision": attempt(lambda s=appended: computation(s, policy, evidence=False)),
        }
    assert appended is not None
    stopped = declare_sequential_freeze(appended, ["conversion"])
    out["frozen"] = {
        "snapshot": carried(stopped),
        "decision": attempt(lambda: computation(stopped, policy, evidence=False)),
        "freeze_again": attempt(
            lambda: carried(declare_sequential_freeze(stopped, ["conversion"]))
        ),
        "freeze_nothing_equal": attempt(
            lambda: declare_sequential_freeze(appended, []) == appended
        ),
        "freeze_absent": attempt(lambda: carried(declare_sequential_freeze(appended, ["absent"]))),
    }
    more = unit_records(BINARY_C[24:40], BINARY_T[24:40], offset=24)
    after = capture(registration, more, previous=through_json(stopped), append=True)
    out["after_freeze"] = {
        "snapshot": carried(after),
        "decision": attempt(lambda: computation(after, policy, evidence=False)),
    }
    return out


@call("state.raw_refusals", "Raw continuations that repeat, rewrite or mismatch the parent")
def _state_raw_refusals() -> Any:
    registration = manual_registration()
    parent = capture(registration, binary(8))
    new = unit_records(BINARY_C[8:12], BINARY_T[8:12], offset=8)
    other = manual_registration(roster=(cell("conversion", alpha=Fraction(1, 10)),))

    def go(records: Any, **options: Any) -> Any:
        return attempt(
            lambda: carried(capture(registration, records, **{"previous": parent, **options}))
        )

    flipped = [
        {**r, "values": {"conversion": 1 - r["values"]["conversion"]}} if i == 3 else r
        for i, r in enumerate(binary(12))
    ]
    return {
        "append_new": go(new, append=True),
        "append_nothing": go([], append=True),
        "append_repeats_old_unit": go([*new, binary(8)[0]], append=True),
        "append_whole_prefix": go(binary(12), append=True),
        "append_without_parent": go(new, append=True, previous=None),
        "full_prefix": go(binary(12)),
        "full_prefix_only_new_units": go(new),
        "full_prefix_value_flipped": go(flipped),
        "full_prefix_shorter": go(binary(4)),
        "full_prefix_reordered": go(binary(12)[::-1]),
        "parent_of_other_registration": attempt(
            lambda: carried(capture(other, binary(12), previous=parent))
        ),
        "parent_is_json_text": go(binary(12), previous=parent.model_dump_json()),
        "parent_is_dict": go(binary(12), previous=parent.model_dump()),
        "estimate_with_other_registration": attempt(
            lambda: computation(parent, AlwaysValid(registration=other), evidence=False)
        ),
    }


# --------------------------------------------------------------------------------------
# Every entry point: the same units as a summary, a panel, definitions, an artifact, moments
# --------------------------------------------------------------------------------------

AS_OF = day(9)  # every two-day window of the four-day cohort has closed
CUPED_PLAN_ENTRY = {"decision_method": {"name": "cuped", "variance_reduction": "cuped"}}


def captured_look(
    pair_of: Callable[[], tuple[Any, Any]],
    *,
    as_of: Any = None,
    capture_options: Mapping[str, Any] | None = None,
    after: Callable[[Any, Any], Any] | None = None,
    **reading: Any,
) -> dict[str, Any]:
    """Bind, capture a finalized checkpoint (at ``as_of`` where the source needs one) and look."""
    try:
        experiment, reader = pair_of()
    except Exception as error:
        return {"bind": {"$raised": refusal(error)}}
    out: dict[str, Any] = {}
    with reader:
        horizon = {} if as_of is None else {"as_of": as_of}
        out["capture"] = attempt(
            lambda: carried(
                capture_sequential(
                    experiment, reader, finalized=True, **horizon, **dict(capture_options or {})
                )
            )
        )
        out.update(look(experiment, reader, **{"snapshot": None, **reading}))
        if after is not None:
            out["after"] = attempt(lambda: after(experiment, reader))
    return out


def through_paths(  # noqa: PLR0913
    metrics: Sequence[MetricSpec],
    plan_of: Callable[[], AnalysisPlan],
    *,
    native_metrics: Sequence[str | Mapping[str, Any]],
    native_plan: Mapping[str, Any] | None = None,
    panel_metrics: Sequence[MetricSpec] | None = None,
    replay_metrics: Sequence[MetricSpec] | None = None,
    experiment: Mapping[str, Any] | None = None,
    extensions: Sequence[str] = (),
    units: Sequence[Mapping[str, Any]] = COHORT,
    columns: Sequence[str] = COLUMNS,
    events: Sequence[Mapping[str, Any]] | None = None,
    as_of: Any = AS_OF,
    frame_binding: Mapping[str, Any] | None = None,
    panel_binding: Mapping[str, Any] | None = None,
    native_binding: Mapping[str, Any] | None = None,
    replay_binding: Mapping[str, Any] | None = None,
    paths: Sequence[str] = ("summary", "panel", "definitions", "artifact", "moments"),
    **reading: Any,
) -> dict[str, Any]:
    """One request over the same units through each entry point; each path's capture and look.

    The moments path replays the checkpoint exported from every summary and definitions
    reader among ``paths``.
    """
    out: dict[str, Any] = {}
    frames = dict(frame_binding or {})
    panels = {**frames, **dict(panel_binding or {})}
    saved: dict[str, Any] = {}

    def at_horizon(experiment: Any, reader: Any) -> Any:
        return carried(capture_sequential(experiment, reader, finalized=True, as_of=as_of))

    def keep_moments(name: str) -> Callable[[Any, Any], Any]:
        def after(experiment: Any, reader: Any) -> Any:
            saved[name] = saved_moments(experiment, reader)
            if name == "summary":
                return {
                    "rows": len(saved[name]),
                    "capture_at_horizon": attempt(lambda: at_horizon(experiment, reader)),
                }
            return {"rows": len(saved[name])}

        return after

    if "summary" in paths:
        out["summary"] = captured_look(
            lambda: summary(summary_rows(units, *columns), metrics, plan_of(), **frames),
            after=keep_moments("summary"),
            **reading,
        )
    if "panel" in paths:
        windows = [windowed(m) for m in metrics] if panel_metrics is None else panel_metrics
        out["panel"] = captured_look(
            lambda: panel(panel_rows(units, *columns), windows, plan_of(), **panels),
            as_of=as_of,
            **reading,
        )
    if "definitions" in paths or "artifact" in paths:
        with warehouse(event_rows(units) if events is None else events) as (connection, folder):

            def bind() -> tuple[Any, Any]:
                declared = definition(
                    plan_of() if native_plan is None else native_plan,
                    native_metrics,
                    **dict(experiment or {}),
                )
                return native(connection, folder, declared, **dict(native_binding or {}))

            if "definitions" in paths:
                out["definitions"] = captured_look(
                    bind, as_of=as_of, after=keep_moments("definitions"), **reading
                )
            if "artifact" in paths:
                out["artifact"] = artifact_look(
                    captured_look(
                        lambda: published(connection, bind(), extensions),
                        as_of=as_of,
                        **reading,
                    )
                )
    if "moments" in paths:
        for name, rows in saved.items():
            out[f"moments_from_{name}"] = frame_look(
                lambda r=rows: replayed(
                    r,
                    metrics if replay_metrics is None else replay_metrics,
                    **dict(replay_binding or {}),
                ),
                **{"snapshot": "carried", "then": at_horizon, **reading},
            )
    return out


@call("route.mean", "An asymptotic mean through every entry point")
def _route_mean() -> Any:
    return through_paths([REVENUE], lambda: plan("revenue", tuned()), native_metrics=["revenue"])


def native_inference(inference: InferenceSpec) -> dict[str, Any]:
    """An inference declaration as a definitions file spells it."""
    return {k: v for k, v in inference.model_dump(mode="json").items() if v is not None}


@call(
    "route.conversion_asymptotic", "A bounded conversion as a scalar mean through every entry point"
)
def _route_conversion_asymptotic() -> Any:
    return through_paths([PURCHASE], lambda: plan("purchase", tuned()), native_metrics=["purchase"])


@call("route.conversion_exact", "A bounded conversion on the exact route through every entry point")
def _route_conversion_exact() -> Any:
    return through_paths(
        [PURCHASE],
        lambda: plan("purchase", exact(baseline_rate=Fraction(3, 10))),
        native_plan={
            "primary": "purchase",
            "inference": {"kind": "always_valid", "baseline_rate": 0.3},
        },
        native_metrics=["purchase"],
    )


@call("route.ratio", "A ratio metric through every entry point")
def _route_ratio() -> Any:
    return through_paths(
        [PER_VISIT],
        lambda: plan("revenue_per_visit", tuned()),
        native_metrics=["revenue_per_visit"],
    )


@call("route.cuped", "A CUPED mean through every entry point: the panel has no covariate")
def _route_cuped() -> Any:
    return through_paths(
        [ADJUSTED],
        lambda: plan("revenue", tuned()),
        native_plan={
            "primary": {"metric": "revenue", **CUPED_PLAN_ENTRY},
            "inference": native_inference(tuned()),
        },
        native_metrics=["revenue"],
        experiment={"n_pre_periods": 7},
        extensions=("cuped_preperiod",),
        replay_metrics=[REVENUE],
    )


@call("route.cuped_artifact_without_extension", "A CUPED artifact published without its covariate")
def _route_cuped_no_extension() -> Any:
    return through_paths(
        [ADJUSTED],
        lambda: plan("revenue", tuned()),
        native_plan={
            "primary": {"metric": "revenue", **CUPED_PLAN_ENTRY},
            "inference": native_inference(tuned()),
        },
        native_metrics=["revenue"],
        experiment={"n_pre_periods": 7},
        paths=("artifact",),
    )


@call("route.ratio_cuped", "A CUPED ratio through every entry point")
def _route_ratio_cuped() -> Any:
    return through_paths(
        [ADJUSTED_RATIO],
        lambda: plan("revenue_per_visit", tuned()),
        native_plan={
            "primary": {"metric": "revenue_per_visit", **CUPED_PLAN_ENTRY},
            "inference": native_inference(tuned()),
        },
        native_metrics=["revenue_per_visit"],
        experiment={"n_pre_periods": 7},
        extensions=("cuped_preperiod",),
        replay_metrics=[PER_VISIT],
    )


@call("route.winsor_fixed", "Fixed-threshold winsorization through every entry point")
def _route_winsor_fixed() -> Any:
    clipped = MetricSpec(name="revenue", winsorization=Winsorization(upper_value=8.0))
    return through_paths(
        [clipped],
        lambda: plan("revenue", tuned()),
        native_metrics=[
            {
                "name": "revenue",
                "entity": "user_id",
                **NATIVE_METRICS["revenue"],
                "winsorization": {"upper_value": 8.0},
            }
        ],
    )


RETURNED = MetricSpec(
    name="returned", type="retention", value_column="revenue", threshold_days=(1, 2)
)
NATIVE_RETURNED = {
    "name": "returned",
    "entity": "user_id",
    "type": "retention",
    "fact": "purchase",
    "threshold_days": [1, 2],
}


def _retention(inference: Callable[[], InferenceSpec], **more: Any) -> Any:
    return {
        "summary_declaration": attempt(
            lambda: summary(ROWS, [RETURNED], plan("returned", inference()))[0].experiment_id
        ),
        **through_paths(
            [RETURNED],
            lambda: plan("returned", inference()),
            panel_metrics=[RETURNED],
            native_metrics=[NATIVE_RETURNED],
            paths=("panel", "definitions", "artifact", "moments"),
            **more,
        ),
    }


@call(
    "route.retention_asymptotic", "A bounded retention band on the asymptotic route, by entry point"
)
def _route_retention_asymptotic() -> Any:
    return _retention(tuned)


@call("route.retention_exact", "A bounded retention band on the exact route, by entry point")
def _route_retention_exact() -> Any:
    return _retention(exact)


@call("route.unbounded_windows", "Metrics without a bounded window: refused on dated sources")
def _route_unbounded() -> Any:
    open_conversion = {
        "name": "purchase",
        "entity": "user_id",
        "type": "conversion",
        "fact": "purchase",
    }
    open_mean = {
        "name": "revenue",
        "entity": "user_id",
        "type": "mean",
        "fact": "purchase",
        "aggregation": "sum",
    }
    open_retention = {**NATIVE_RETURNED, "threshold_days": 1}
    long_window = {**open_conversion, "window_days": 30}
    stay = MetricSpec(name="returned", type="retention", value_column="revenue", threshold_days=1)
    return {
        "conversion": through_paths(
            [PURCHASE],
            lambda: plan("purchase", exact()),
            panel_metrics=[PURCHASE],
            native_metrics=[open_conversion],
        ),
        "mean": through_paths(
            [REVENUE],
            lambda: plan("revenue", tuned()),
            panel_metrics=[REVENUE],
            native_metrics=[open_mean],
            paths=("panel", "definitions"),
        ),
        "retention": through_paths(
            [stay],
            lambda: plan("returned", exact()),
            panel_metrics=[stay],
            native_metrics=[open_retention],
        ),
        "window_longer_than_the_data": through_paths(
            [PURCHASE],
            lambda: plan("purchase", exact()),
            panel_metrics=[windowed(PURCHASE, 30)],
            native_metrics=[long_window],
            paths=("panel", "definitions"),
        ),
    }


def switchback_rows() -> list[dict[str, Any]]:
    """Eight units by four cycles of two periods and two steps, with a 0/1 outcome per step."""
    rows = []
    for unit in range(8):
        for cycle in range(4):
            first = "control" if jitter(unit, cycle, 41) < 0.5 else "treatment"
            order = (first, "treatment" if first == "control" else "control")
            for period, group in enumerate(order):
                for step in range(2):
                    rate = 0.42 if group == "treatment" else 0.30
                    rows.append(
                        {
                            "unit": f"u{unit:02d}",
                            "cycle": cycle,
                            "period": period,
                            "step": step,
                            "group": group,
                            "purchase": int(jitter(unit, cycle, period, step) < rate),
                            "revenue": round(5.0 + 3.0 * jitter(unit, cycle, period, step, 2), 2),
                        }
                    )
    return rows


@call("route.switchback_refused", "A switchback frame refuses every sequential plan before reading")
def _route_switchback() -> Any:
    def bound(metric: MetricSpec, inference: InferenceSpec | None) -> Any:
        experiment, reader = from_switchback_frame(
            table(switchback_rows()),
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics=[metric],
            identification=DESIGN,
            assignment=SwitchbackAssignment(
                sequence=IndependentBernoulliOrder(probability_ct=0.5),
                window=SwitchbackWindow(washout_steps=1, observation_steps=1),
            ),
            experiment_id="exp",
            plan=plan(metric.name, inference),
            contrast_references={metric.name: UnitCycleTApproximation()},
        )
        with reader:
            return experiment.experiment_id

    return {
        "always_valid_conversion": attempt(lambda: bound(PURCHASE, exact())),
        "asymptotic_conversion": attempt(lambda: bound(PURCHASE, tuned())),
        "asymptotic_mean": attempt(lambda: bound(REVENUE, tuned())),
        "fixed_horizon": attempt(lambda: bound(REVENUE, None)),
    }


# --------------------------------------------------------------------------------------
# Encouragement: intent-to-treat and uptake under a registered plan
# --------------------------------------------------------------------------------------


def encouraged(window: int | None = None, **changes: Any) -> Encouragement:
    return Encouragement(
        **{
            "control_group": "control",
            "uptake": UptakeSpec(fact="clicked", window_days=window),
            "allocation": HALF,
            "allocation_scheme": "independent",
            **changes,
        }
    )


NATIVE_ENCOURAGEMENT = {"mechanism": "encouragement", "uptake": {"fact": "click", "window_days": 2}}


def uptake_policy(**changes: Any) -> SequentialCompliancePolicy:
    """The reference page's explicit uptake policy, with optional changes."""
    return SequentialCompliancePolicy(
        **{
            "alpha": Fraction(1, 20),
            "alternative": "two-sided",
            "null_lift": 0,
            "family": False,
            **changes,
        }
    )


def encouragement_paths(
    metrics: Sequence[MetricSpec],
    plan_of: Callable[[], AnalysisPlan],
    native_metrics: Sequence[Any],
    **more: Any,
) -> Any:
    return through_paths(
        metrics,
        plan_of,
        native_metrics=native_metrics,
        experiment={"design": NATIVE_ENCOURAGEMENT, **more.pop("experiment", {})},
        frame_binding={"design": encouraged(), "uptake": "clicked"},
        panel_binding={"design": encouraged(2)},
        replay_binding={"design": encouraged(2), "control": None},
        extensions=("encouragement_uptake", *more.pop("extensions", ())),
        **more,
    )


@call(
    "route.encouragement_itt", "Encouragement without an exclusion declaration: ITT by entry point"
)
def _route_encouragement_itt() -> Any:
    return encouragement_paths(
        [REVENUE],
        lambda: AnalysisPlan(primary="revenue", inference=tuned(), compliance=uptake_policy()),
        ["revenue"],
        estimands=("itt",),
    )


@call("route.encouragement_compliance", "Encouragement uptake as its own registered Bernoulli cell")
def _route_encouragement_compliance() -> Any:
    return encouragement_paths(
        [REVENUE],
        lambda: AnalysisPlan(primary="revenue", inference=tuned(), compliance=uptake_policy()),
        ["revenue"],
        estimands=("compliance",),
    )


@call("route.encouragement_joint_family", "Asymptotic ITT and exact uptake in one e-BH family")
def _route_encouragement_joint() -> Any:
    return {
        "itt_and_uptake": encouragement_paths(
            [REVENUE],
            lambda: AnalysisPlan(
                secondaries=("revenue",), inference=tuned(), compliance=uptake_policy(family=True)
            ),
            ["revenue"],
            estimands=("itt", "compliance"),
        ),
        "with_secondaries": encouragement_paths(
            [REVENUE, PURCHASE],
            lambda: AnalysisPlan(
                primary="revenue",
                secondaries=("purchase",),
                inference=tuned(),
                compliance=uptake_policy(family=True),
            ),
            ["revenue", "purchase"],
            estimands=("itt", "compliance"),
        ),
    }


@call("route.uptake_only", "Uptake-only compliance with no outcome metric, by entry point")
def _route_uptake_only() -> Any:
    return encouragement_paths(
        [],
        lambda: AnalysisPlan(inference=exact(), compliance=uptake_policy()),
        [],
        estimands=("compliance",),
    )


@call(
    "route.uptake_only_unbounded_retention", "Uptake-only compliance beside an unbounded retention"
)
def _route_uptake_only_retention() -> Any:
    stay = MetricSpec(name="returned", type="retention", value_column="revenue", threshold_days=1)
    native_stay = {**NATIVE_RETURNED, "threshold_days": 1}
    asof = View.asof(completion_policy=True)
    plan_of = lambda: AnalysisPlan(inference=exact(), compliance=uptake_policy())  # noqa: E731
    go = lambda **reading: encouragement_paths(  # noqa: E731
        [stay], plan_of, [native_stay], panel_metrics=[stay], **reading
    )
    return {
        "compliance": go(estimands=("compliance",), replay_metrics=[]),
        "compliance_replay_declaring_retention": go(
            estimands=("compliance",), paths=("definitions", "moments")
        ),
        "itt": go(
            estimands=("itt",), replay_metrics=[], paths=("definitions", "artifact", "moments")
        ),
        "asof_compliance": go(
            estimands=("compliance",),
            views=[asof],
            replay_metrics=[],
            paths=("definitions", "artifact", "moments"),
        ),
        "asof_itt": go(
            estimands=("itt",),
            views=[asof],
            replay_metrics=[],
            paths=("definitions", "artifact", "moments"),
        ),
    }


# --------------------------------------------------------------------------------------
# Predeclared segments: a registered family read through a breakout view
# --------------------------------------------------------------------------------------

COUNTRIES = {"country": ("US", "CA", "GB")}
BY_COUNTRY = View.breakout((BreakoutIdentity("country", source=None),))
EVERY_BREAKOUT = View.breakout(())


@call("route.segments", "Predeclared country segments: frames read them, warehouse paths refuse")
def _route_segments() -> Any:
    return {
        "exact": through_paths(
            [PURCHASE],
            lambda: plan("purchase", exact(segments=COUNTRIES)),
            native_metrics=["purchase"],
            experiment={"breakouts": [{"property": "country"}]},
            extensions=("breakout_dimension",),
            views=[BY_COUNTRY],
        ),
        "asymptotic": through_paths(
            [REVENUE],
            lambda: plan("revenue", tuned(segments=COUNTRIES)),
            native_metrics=["revenue"],
            experiment={"breakouts": [{"property": "country"}]},
            extensions=("breakout_dimension",),
            views=[BY_COUNTRY],
        ),
    }


@call("segments.views_and_corrections", "Segmented family: breakout, whole-window, corrections")
def _segments_views() -> Any:
    def go(
        spec: MetricSpec,
        inference: Callable[..., InferenceSpec],
        *,
        segments: Any = COUNTRIES,
        correction: Any = ...,
        **reading: Any,
    ) -> Any:
        options = {} if correction is ... else {"view_multiplicity": correction}
        return summary_look(
            [spec],
            lambda: plan(spec.name, inference(segments=segments), **options),
            reading=reading,
        )

    none, bh, bonferroni = (MultiplicitySpec(correction=c) for c in ("none", "bh", "bonferroni"))
    return {
        route: {
            "breakout": go(spec, inference, views=[BY_COUNTRY], snapshot="whole"),
            "every_breakout": go(spec, inference, views=[EVERY_BREAKOUT]),
            "whole_window": go(spec, inference),
            "asof": go(spec, inference, views=[View.asof()]),
            "uncorrected": go(spec, inference, correction=none, views=[BY_COUNTRY]),
            "bh": go(spec, inference, correction=bh, views=[BY_COUNTRY]),
            "bonferroni": go(spec, inference, correction=bonferroni, views=[BY_COUNTRY]),
            "bh_q_0.2": go(
                spec,
                inference,
                correction=MultiplicitySpec(correction="bh", q=0.2),
                views=[BY_COUNTRY],
            ),
            "absent_and_unseen_levels": go(
                spec, inference, segments={"country": ("US", "CA", "FR")}, views=[BY_COUNTRY]
            ),
            "one_level": go(spec, inference, segments={"country": ("US",)}, views=[BY_COUNTRY]),
            "other_dimension_view": go(
                spec,
                inference,
                views=[View.breakout((BreakoutIdentity("member", source=None),))],
            ),
        }
        for route, spec, inference in (("exact", PURCHASE, exact), ("asymptotic", REVENUE, tuned))
    }


@call("segments.declarations", "Segment declarations that are refused, by reason")
def _segments_declarations() -> Any:
    def go(segments: Any, **binding: Any) -> Any:
        return summary_look(
            [PURCHASE], lambda: plan("purchase", exact(segments=segments)), **binding
        )

    return {
        "two_dimensions": go({"country": ("US",), "member": ("true",)}),
        "empty_mapping": go({}),
        "no_levels": go({"country": ()}),
        "duplicate_level": go({"country": ("US", "US")}),
        "empty_level": go({"country": ("US", "")}),
        "integer_level": go({"country": ("US", 1)}),
        "string_for_levels": go({"country": "US"}),
        "empty_dimension": go({"": ("US",)}),
        "absent_column": go({"region": ("north", "south")}),
        "reserved_name": frame_look(
            lambda: summary(
                [{**row, "unit_id": row["country"]} for row in ROWS],
                [PURCHASE],
                plan("purchase", exact(segments={"unit_id": ("US", "CA", "GB")})),
            ),
            views=[EVERY_BREAKOUT],
            snapshot=None,
        ),
        "underscore_name": frame_look(
            lambda: summary(
                [{**row, "_tier": row["country"]} for row in ROWS],
                [PURCHASE],
                plan("purchase", exact(segments={"_tier": ("US", "CA", "GB")})),
            ),
            views=[EVERY_BREAKOUT],
            snapshot=None,
        ),
        "reserved_name_on_panel": captured_look(
            lambda: panel(
                [{**row, "y": "US"} for row in panel_rows(COHORT, "purchase")],
                [windowed(PURCHASE)],
                plan("purchase", exact(segments={"y": ("US",)})),
            ),
            as_of=AS_OF,
            views=[EVERY_BREAKOUT],
        ),
        "ordinary_short_name_on_panel": captured_look(
            lambda: panel(
                [{**row, "v0": "US"} for row in panel_rows(COHORT, "purchase")],
                [windowed(PURCHASE)],
                plan("purchase", exact(segments={"v0": ("US",)})),
            ),
            as_of=AS_OF,
            views=[EVERY_BREAKOUT],
        ),
        "with_manual_registration": attempt(
            lambda: exact(registration=manual_registration(), segments=COUNTRIES)
        ),
        "with_breakouts_keyword": go(COUNTRIES, breakouts=["country"]),
        "with_compliance_family": summary_look(
            [PURCHASE],
            lambda: AnalysisPlan(
                primary="purchase",
                inference=exact(segments=COUNTRIES),
                compliance=uptake_policy(family=True),
            ),
            design=encouraged(),
            uptake="clicked",
            reading={"views": [BY_COUNTRY], "estimands": ("itt", "compliance")},
        ),
        "with_compliance_separate": summary_look(
            [PURCHASE],
            lambda: AnalysisPlan(
                primary="purchase",
                inference=exact(segments=COUNTRIES),
                compliance=uptake_policy(),
            ),
            design=encouraged(),
            uptake="clicked",
            reading={"views": [BY_COUNTRY]},
        ),
        "with_compliance_and_exclusion": summary_look(
            [PURCHASE],
            lambda: AnalysisPlan(
                primary="purchase",
                inference=exact(segments=COUNTRIES),
                compliance=uptake_policy(),
            ),
            design=encouraged(
                exclusion_restriction=ExclusionRestriction(justification="acts through clicks")
            ),
            uptake="clicked",
            reading={"views": [BY_COUNTRY]},
        ),
        "breakout_with_estimands": summary_look(
            [PURCHASE],
            lambda: AnalysisPlan(
                primary="purchase",
                inference=exact(segments=COUNTRIES),
                compliance=uptake_policy(),
            ),
            design=encouraged(),
            uptake="clicked",
            reading={"views": [BY_COUNTRY], "estimands": ("itt",)},
        ),
    }


def labelled_rows(kind: str) -> list[dict[str, Any]]:
    """The cohort with a segment column of one label kind: Boolean, nullable, text or number."""
    labels: dict[str, Callable[[Mapping[str, Any], int], Any]] = {
        "boolean": lambda unit, i: unit["member"],
        "nullable_boolean": lambda unit, i: None if i % 5 == 0 else unit["member"],
        "canonical_text": lambda unit, i: "__null__" if i % 5 == 0 else str(unit["member"]).lower(),
        "python_text": lambda unit, i: str(unit["member"]),
        "integer": lambda unit, i: int(unit["member"]),
        "float": lambda unit, i: 1.5 if unit["member"] else 2.0,
    }
    return [
        {**row, "tier": labels[kind](unit, index)}
        for index, (row, unit) in enumerate(zip(ROWS, COHORT, strict=True))
    ]


@call("segments.label_kinds", "Boolean, null, text and numeric segment labels on each library")
def _segments_labels() -> Any:
    view = View.breakout((BreakoutIdentity("tier", source=None),))

    def go(
        kind: str, levels: Sequence[str], backend: str = "polars", shape: str = "summary"
    ) -> Any:
        declared = plan("purchase", exact(segments={"tier": tuple(levels)}))
        if shape == "summary":
            return frame_look(
                lambda: summary(labelled_rows(kind), [PURCHASE], declared, backend=backend),
                views=[view],
                backend=backend,
                snapshot=None,
            )
        tiers = {row["user_id"]: row["tier"] for row in labelled_rows(kind)}
        rows = [{**row, "tier": tiers[row["user_id"]]} for row in panel_rows(COHORT, "purchase")]
        return captured_look(
            lambda: panel(rows, [windowed(PURCHASE)], declared, backend=backend),
            as_of=AS_OF,
            views=[view],
            backend=backend,
        )

    canonical = ("true", "false")
    return {
        "boolean": {b: go("boolean", canonical, b) for b in ("polars", "pandas", "pyarrow")},
        "boolean_panel": {b: go("boolean", canonical, b, "panel") for b in ("polars", "pandas")},
        "nullable_boolean": {
            b: go("nullable_boolean", (*canonical, "__null__"), b)
            for b in ("polars", "pandas", "pyarrow")
        },
        "canonical_text": go("canonical_text", (*canonical, "__null__")),
        "boolean_declared_python_spelling": go("boolean", ("True", "False")),
        "python_text_declared_canonical": go("python_text", canonical),
        "python_text": go("python_text", ("True", "False")),
        "integer": go("integer", ("1", "0")),
        "float": go("float", ("1.5", "2.0")),
        "null_undeclared": go("nullable_boolean", canonical),
    }


# --------------------------------------------------------------------------------------
# Triggered populations: an assigned chain and a triggered chain in one capture
# --------------------------------------------------------------------------------------

CERTIFIED = datetime(2025, 1, 31, tzinfo=UTC)
TRIGGERED = View.overall(population="triggered")
TRIGGER_EXTENSIONS = ("trigger_population", "trigger_measure_stats", "assignment_counts")


def trigger_definition(
    analysis_plan: Any, metrics: Sequence[Any], **experiment: Any
) -> dict[str, Any]:
    """Definitions whose experiment declares the ``trigger`` fact as its trigger."""
    declared = definition(analysis_plan, metrics, trigger="first_trigger", **experiment)
    declared["exposures"].append({"name": "first_trigger", "fact": "trigger"})
    return declared


def evidence(through: datetime | None = CERTIFIED, cutoff: datetime = CERTIFIED) -> Any:
    return SourceSnapshotEvidence(cutoff, {"events": through})


def triggered_paths(
    analysis_plan: Any,
    metrics: Sequence[Any] = ("revenue",),
    *,
    replay: Sequence[MetricSpec] = (REVENUE,),
    certified: Any = ...,
    as_of: Any = AS_OF,
    paths: Sequence[str] = ("definitions", "artifact", "moments"),
    extensions: Sequence[str] = TRIGGER_EXTENSIONS,
    replay_binding: Mapping[str, Any] | None = None,
    then: Callable[[Any, Any], Any] | None = None,
    **experiment: Any,
) -> dict[str, Any]:
    """A trigger-declared experiment through the warehouse paths, read in both populations."""
    out: dict[str, Any] = {}
    reading: dict[str, Any] = {"views": [View.overall(), TRIGGERED], "snapshot": None}
    reading |= {k: experiment.pop(k) for k in ("estimands", "views") if k in experiment}
    snapshot_evidence = evidence() if certified is ... else certified
    saved: list[Any] = []

    def keep(pair_experiment: Any, reader: Any) -> Any:
        saved.append(saved_moments(pair_experiment, reader))
        return {
            "rows": len(saved[-1]),
            **({} if then is None else {"then": then(pair_experiment, reader)}),
        }

    with warehouse(event_rows(COHORT)) as (connection, folder):

        def bind() -> tuple[Any, Any]:
            return native(
                connection,
                folder,
                trigger_definition(analysis_plan, metrics, **experiment),
                source_snapshot_evidence=snapshot_evidence,
            )

        if "definitions" in paths:
            out["definitions"] = captured_look(bind, as_of=as_of, after=keep, **reading)
        if "artifact" in paths:
            out["artifact"] = artifact_look(
                captured_look(
                    lambda: published(connection, bind(), extensions), as_of=as_of, **reading
                )
            )
    if "moments" in paths and saved:
        out["moments"] = frame_look(
            lambda: replayed(saved[0], list(replay), **dict(replay_binding or {})),
            **{**reading, "snapshot": "carried"},
        )
    return out


@call(
    "route.triggered", "Trigger-declared experiment: assigned and triggered chains by entry point"
)
def _route_triggered() -> Any:
    declared = {"primary": "revenue", "inference": native_inference(tuned())}
    exact_plan = {"primary": "purchase", "inference": {"kind": "always_valid"}}

    def health(experiment: Any, reader: Any) -> Any:
        return health_check(experiment, reader).checks

    return {
        "asymptotic": triggered_paths(declared, then=health),
        "exact": triggered_paths(exact_plan, ["purchase"], replay=[PURCHASE]),
        "frame_summary": summary_look(
            [REVENUE], lambda: plan("revenue", tuned()), reading={"views": [TRIGGERED]}
        ),
        "frame_panel": captured_look(
            lambda: panel(
                panel_rows(COHORT, "revenue"), [windowed(REVENUE)], plan("revenue", tuned())
            ),
            as_of=AS_OF,
            views=[TRIGGERED],
        ),
        "moments_without_triggered_chain": frame_look(
            lambda: replayed(
                closing(
                    summary(ROWS, [REVENUE], plan("revenue", tuned())),
                    lambda experiment, reader: saved_moments(experiment, reader),
                ),
                [REVENUE],
            ),
            views=[TRIGGERED],
            snapshot=None,
        ),
    }


@call("triggered.feeds_and_views", "Uncertified feeds, an undeclared trigger feed, triggered as-of")
def _triggered_feeds() -> Any:
    declared = {"primary": "revenue", "inference": native_inference(tuned())}
    early = datetime(2025, 1, 5, tzinfo=UTC)
    during = datetime(2025, 1, 9, 12, tzinfo=UTC)
    go = lambda **o: triggered_paths(declared, paths=("definitions",), **o)  # noqa: E731
    return {
        "no_evidence": go(certified=None),
        "feed_unknown": go(certified=evidence(None)),
        "feed_certified_too_early": go(certified=evidence(early)),
        "feed_certified_during_as_of": go(certified=evidence(during, during)),
        "feed_certified_through_as_of": go(
            certified=evidence(datetime(2025, 1, 10, tzinfo=UTC), datetime(2025, 1, 10, tzinfo=UTC))
        ),
        "feed_certified_through_the_day_before": go(
            certified=evidence(datetime(2025, 1, 9, tzinfo=UTC), datetime(2025, 1, 9, tzinfo=UTC))
        ),
        "other_feed_only": go(certified=SourceSnapshotEvidence(CERTIFIED, {"other": CERTIFIED})),
        "artifact_without_extensions": triggered_paths(
            declared, paths=("artifact",), extensions=()
        ),
        "artifact_without_counts": triggered_paths(
            declared, paths=("artifact",), extensions=TRIGGER_EXTENSIONS[:2]
        ),
        "asof_views": go(views=[View.asof(), View.asof(population="triggered")]),
        "triggered_breakout": go(
            views=[View.breakout((), population="triggered")], breakouts=[{"property": "country"}]
        ),
        "early_look": go(as_of=day(2)),
        "before_start": go(as_of=date(2024, 12, 30)),
    }


@call(
    "route.triggered_uptake",
    "Triggered encouragement: assigned uptake is monitored, triggered is not",
)
def _route_triggered_uptake() -> Any:
    analysis_plan = AnalysisPlan(primary="revenue", inference=tuned(), compliance=uptake_policy())
    uptake_only = AnalysisPlan(inference=exact(), compliance=uptake_policy())
    replay = {"design": encouraged(2), "control": None}
    return {
        "itt_and_compliance": triggered_paths(
            analysis_plan,
            design=NATIVE_ENCOURAGEMENT,
            estimands=("itt", "compliance"),
            extensions=(*TRIGGER_EXTENSIONS, "encouragement_uptake"),
            replay_binding=replay,
        ),
        "uptake_only": triggered_paths(
            uptake_only,
            [],
            replay=[],
            design=NATIVE_ENCOURAGEMENT,
            estimands=("compliance",),
            extensions=(*TRIGGER_EXTENSIONS, "encouragement_uptake"),
            replay_binding=replay,
        ),
    }


@call(
    "route.mixed_covariate_cuped", "Multi-covariate CUPED under a sequential plan, by entry point"
)
def _route_mixed_covariates() -> Any:
    linear = Method.cuped_multicovariate(
        name="linear",
        covariates=[
            CupedCovariate(name="pre", kind="continuous"),
            CupedCovariate(name="country", kind="categorical"),
        ],
    )
    plan_entry = {
        "metric": "revenue",
        "decision_method": {
            "name": "linear",
            "variance_reduction": "cuped_multicovariate",
            "covariates": [{"name": "country", "kind": "categorical"}],
        },
    }
    return {
        "requested_at_run": through_paths(
            [REVENUE],
            lambda: plan("revenue", tuned()),
            native_metrics=["revenue"],
            experiment={"n_pre_periods": 7},
            decision_method=linear,
        ),
        "declared_on_the_metric": through_paths(
            [MetricSpec(name="revenue", decision_method=linear)],
            lambda: plan("revenue", tuned()),
            native_plan={"primary": plan_entry, "inference": native_inference(tuned())},
            native_metrics=["revenue"],
            experiment={"n_pre_periods": 7},
            paths=("summary", "panel", "definitions"),
        ),
        "exact_route_scalar_cuped": summary_look(
            [
                MetricSpec(
                    name="purchase",
                    type="conversion",
                    decision_method=Method.cuped(
                        covariates=CupedCovariate(name="pre", kind="continuous")
                    ),
                )
            ],
            lambda: plan("purchase", exact()),
        ),
        "asymptotic_sensitivity_cuped": summary_look(
            [
                MetricSpec(
                    name="revenue",
                    sensitivity_methods=(
                        Method.cuped(covariates=CupedCovariate(name="pre", kind="continuous")),
                    ),
                )
            ],
            lambda: plan("revenue", tuned()),
        ),
        "categorical_scalar_cuped_method": attempt(
            lambda: Method.cuped(covariates=CupedCovariate(name="country", kind="categorical"))
        ),
    }


# --------------------------------------------------------------------------------------
# State between looks: panels, definitions, artifacts and saved moments
# --------------------------------------------------------------------------------------

PANEL_COLUMNS = ("purchase", "revenue", "visits", "clicked")


def horizon_looks(
    pair_of: Callable[[], tuple[Any, Any]],
    horizons: Sequence[Any],
    *,
    freeze: Mapping[int, Sequence[str]] | None = None,
    fresh_reader: bool = True,
    carry: Callable[[Any], Any] = through_json,
    **reading: Any,
) -> dict[str, Any]:
    """Capture at each horizon in turn, handing each snapshot on as ``previous``.

    A fresh reader per look is the saved-file workflow; one live reader re-captures in place.
    """
    out: dict[str, Any] = {}
    previous = None
    pair = None
    try:
        for index, horizon in enumerate(horizons):
            step: dict[str, Any] = {}
            out[f"look{index}"] = step
            if pair is None or fresh_reader:
                if pair is not None:
                    pair[1].close()
                try:
                    pair = pair_of()
                except Exception as error:
                    step["bind"] = {"$raised": refusal(error)}
                    pair = None
                    continue
            experiment, reader = pair
            try:
                snapshot = capture_sequential(
                    experiment,
                    reader,
                    finalized=True,
                    as_of=horizon,
                    previous=carry(previous),
                    freeze=list((freeze or {}).get(index, ())),
                )
            except Exception as error:
                step["capture"] = {"$raised": refusal(error)}
                continue
            step["capture"] = carried(snapshot)
            step.update(look(experiment, reader, **{"snapshot": None, **reading}))
            previous = snapshot
    finally:
        if pair is not None:
            pair[1].close()
    return out


def revenue_panel(**binding: Any) -> tuple[Any, Any]:
    metrics = binding.pop("metrics", [windowed(REVENUE)])
    plan_of = binding.pop("plan_of", lambda: plan(metrics[0].name, tuned()))
    return panel(panel_rows(COHORT, *PANEL_COLUMNS), metrics, plan_of(), **binding)


@call("state.panel_looks", "A panel captured day by day: enrolment, maturity and reveal by horizon")
def _state_panel_looks() -> Any:
    days = [day(d) for d in (1, 2, 3, 4, 5, 9)]
    return {
        "fresh_readers": horizon_looks(revenue_panel, days),
        "one_live_reader": horizon_looks(
            revenue_panel, days, fresh_reader=False, carry=lambda s: None
        ),
        "exact": horizon_looks(
            lambda: revenue_panel(
                metrics=[windowed(PURCHASE)], plan_of=lambda: plan("purchase", exact())
            ),
            days,
        ),
        "freeze_at_third_look": horizon_looks(revenue_panel, days, freeze={2: ["revenue"]}),
    }


@call("state.panel_horizons", "Panel horizons: before enrolment, backwards, beyond the data, types")
def _state_panel_horizons() -> Any:
    def one(as_of: Any, **binding: Any) -> Any:
        return captured_look(lambda: revenue_panel(**binding), as_of=as_of)

    return {
        "before_first_exposure": one(date(2024, 12, 25)),
        "first_exposure_day": one(day(1)),
        "after_everything": one(date(2025, 3, 1)),
        "backwards": horizon_looks(revenue_panel, [day(4), day(2), day(4)]),
        "backwards_live_reader": horizon_looks(
            revenue_panel, [day(4), day(2), day(4)], fresh_reader=False, carry=lambda s: None
        ),
        "same_horizon_twice": horizon_looks(revenue_panel, [day(3), day(3)]),
        "observation_end_before_horizon": one(day(9), observation_end=day(3)),
        "observation_end_after_horizon": one(day(3), observation_end=day(20)),
        "as_of_datetime": one(datetime(2025, 1, 4, 12)),
        "as_of_aware_datetime": one(datetime(2025, 1, 4, 12, tzinfo=UTC)),
        "as_of_iso_text": one("2025-01-04"),
        "as_of_integer": one(4),
        "as_of_none": one(None),
        "as_of_text": one("soon"),
        "not_finalized": closing(
            revenue_panel(),
            lambda experiment, reader: attempt(
                lambda: carried(
                    capture_sequential(experiment, reader, finalized=False, as_of=day(4))
                )
            ),
        ),
        "run_before_capture": closing(
            revenue_panel(), lambda experiment, reader: look(experiment, reader)
        ),
        "snapshot_before_capture": closing(
            revenue_panel(),
            lambda experiment, reader: attempt(
                lambda: carried(sequential_snapshot(experiment, reader))
            ),
        ),
    }


@call("state.panel_stale_parent", "A live panel reader refuses a parent from before its freeze")
def _state_panel_stale_parent() -> Any:
    out: dict[str, Any] = {}
    experiment, reader = revenue_panel()
    with reader:
        before = capture_sequential(experiment, reader, finalized=True, as_of=day(3))
        stale = through_json(before)
        frozen = capture_sequential(
            experiment, reader, finalized=True, as_of=day(3), freeze=["revenue"]
        )
        out["frozen"] = carried(frozen)
        out["stale_parent_refused"] = attempt(
            lambda: carried(
                capture_sequential(experiment, reader, finalized=True, as_of=day(5), previous=stale)
            )
        )
        out["live_after_refusal"] = attempt(
            lambda: carried(sequential_snapshot(experiment, reader))
        )
        out["restored_parent"] = attempt(
            lambda: carried(
                capture_sequential(
                    experiment, reader, finalized=True, as_of=day(5), previous=through_json(frozen)
                )
            )
        )
        out["rewind_refused"] = attempt(
            lambda: carried(
                capture_sequential(experiment, reader, finalized=True, as_of=day(2), previous=stale)
            )
        )
        out.update(look(experiment, reader, snapshot=None))
    out["fresh_reader_accepts_stale_parent"] = closing(
        revenue_panel(),
        lambda e, r: attempt(
            lambda: carried(capture_sequential(e, r, finalized=True, as_of=day(5), previous=stale))
        ),
    )
    return out


def native_revenue(connection: Any, folder: Path, **experiment: Any) -> tuple[Any, Any]:
    declared = {"primary": "revenue", "inference": native_inference(tuned())}
    return native(connection, folder, definition(declared, ["revenue"], **experiment))


@call("state.definitions_looks", "Definitions captured at four horizons, each continuing the last")
def _state_definitions_looks() -> Any:
    horizons = [day(d) for d in (1, 2, 3, 4, 9)]
    with warehouse(event_rows(COHORT)) as (connection, folder):
        out = {
            "fresh_readers": horizon_looks(lambda: native_revenue(connection, folder), horizons),
            "one_live_reader": horizon_looks(
                lambda: native_revenue(connection, folder),
                horizons,
                fresh_reader=False,
                carry=lambda s: None,
            ),
            "freeze_at_third_look": horizon_looks(
                lambda: native_revenue(connection, folder), horizons, freeze={2: ["revenue"]}
            ),
            "backwards": horizon_looks(
                lambda: native_revenue(connection, folder), [day(4), day(2)]
            ),
            "no_horizon": closing(
                native_revenue(connection, folder),
                lambda e, r: attempt(lambda: carried(capture_sequential(e, r, finalized=True))),
            ),
            "horizon_datetime": closing(
                native_revenue(connection, folder),
                lambda e, r: attempt(
                    lambda: carried(
                        capture_sequential(e, r, finalized=True, as_of=datetime(2025, 1, 4, 12))
                    )
                ),
            ),
            "horizon_text": closing(
                native_revenue(connection, folder),
                lambda e, r: attempt(
                    lambda: carried(capture_sequential(e, r, finalized=True, as_of="2025-01-04"))
                ),
            ),
            "not_finalized": closing(
                native_revenue(connection, folder),
                lambda e, r: attempt(
                    lambda: carried(capture_sequential(e, r, finalized=False, as_of=day(4)))
                ),
            ),
        }
        out["artifact"] = artifact_look(
            horizon_looks(
                lambda: published(connection, native_revenue(connection, folder)), horizons[1:4]
            )
        )
    return out


@call("state.definitions_late_rows", "Rows that arrive later: appended units pass, rewrites refuse")
def _state_definitions_late_rows() -> Any:
    base = event_rows(COHORT)
    first_unit = COHORT[0]

    def event(unit: Mapping[str, Any], at: datetime, name: str, **values: Any) -> dict[str, Any]:
        return {
            "user_id": unit["unit"],
            "event_at": at,
            "event": name,
            "group_id": values.get("group_id"),
            "amount": values.get("amount"),
            "country": unit["country"],
        }

    newcomer = {**first_unit, "unit": "z-newcomer", "exposed": START + timedelta(days=5, hours=9)}
    variants = {
        "unchanged": base,
        "late_purchase_for_revealed_unit": [
            *base,
            event(first_unit, first_unit["exposed"] + timedelta(hours=8), "purchase", amount=3.5),
        ],
        "purchase_outside_window": [
            *base,
            event(first_unit, first_unit["exposed"] + timedelta(days=5), "purchase", amount=3.5),
        ],
        "new_unit_later": [
            *base,
            event(newcomer, newcomer["exposed"], "exposure", group_id="control"),
            event(newcomer, newcomer["exposed"] + timedelta(hours=2), "purchase", amount=4.0),
        ],
        "new_unit_inside_prefix": [
            *base,
            event(
                {**newcomer, "unit": "a-early"},
                START + timedelta(hours=1),
                "exposure",
                group_id="control",
            ),
        ],
        "second_arm_for_revealed_unit": [
            *base,
            event(
                first_unit,
                first_unit["exposed"] + timedelta(hours=1),
                "exposure",
                group_id="treatment",
            ),
        ],
    }
    with warehouse(base) as (connection, folder):
        experiment, reader = native_revenue(connection, folder)
        with reader:
            parent = capture_sequential(experiment, reader, finalized=True, as_of=day(4))
    out: dict[str, Any] = {"parent": carried(parent)}
    for name, rows in variants.items():
        with warehouse(rows) as (connection, folder):
            out[name] = captured_look(
                lambda c=connection, f=folder: native_revenue(c, f),
                as_of=day(9),
                capture_options={"previous": through_json(parent)},
            )
    with warehouse(variants["second_arm_for_revealed_unit"]) as (connection, folder):
        for policy in ("error", "warn", "exclude"):
            out[f"mixed_assignment_{policy}"] = captured_look(
                lambda c=connection, f=folder, p=policy: native(
                    c,
                    f,
                    definition(
                        {"primary": "revenue", "inference": native_inference(tuned())}, ["revenue"]
                    ),
                    on_mixed_assignment=p,
                ),
                as_of=day(9),
            )
    return out


@call(
    "state.moments_replay",
    "A saved checkpoint reopened: what it replays and what it cannot continue",
)
def _state_moments_replay() -> Any:
    out: dict[str, Any] = {}
    experiment, reader = summary(enrolled_by(2), [REVENUE], plan("revenue", tuned()))
    with reader:
        original = capture_sequential(experiment, reader, finalized=True, freeze=["revenue"])
        rows = saved_moments(experiment, reader)
        out["envelope"] = norm(rows)
        out["original"] = carried(original)
    experiment, reader = replayed(rows, [REVENUE])
    with reader:
        replay = sequential_snapshot(experiment, reader)
        out["replay_equal"] = replay == original
        out.update(look(experiment, reader, snapshot=None))
        out["capture_again"] = attempt(
            lambda: capture_sequential(experiment, reader, finalized=True) == original
        )
        out["capture_with_previous"] = attempt(
            lambda: carried(capture_sequential(experiment, reader, finalized=True, previous=replay))
        )
        out["freeze_on_replay"] = attempt(
            lambda: carried(
                capture_sequential(experiment, reader, finalized=True, freeze=["revenue"])
            )
        )
        out["export_again_equal"] = attempt(lambda: saved_moments(experiment, reader) == rows)
    experiment, reader = summary(enrolled_by(3), [REVENUE], plan("revenue", tuned()))
    with reader:
        out["frame_continues_replayed_snapshot"] = attempt(
            lambda: carried(capture_sequential(experiment, reader, finalized=True, previous=replay))
        )

    def reopened(change: Callable[[dict[str, Any]], None], **binding: Any) -> Any:
        edited = [dict(row) for row in rows]
        change(edited[0])
        return frame_look(lambda: replayed(edited, [REVENUE], **binding), snapshot=None)

    def text_edit(field: str, old: str, new: str) -> Callable[[dict[str, Any]], None]:
        def change(row: dict[str, Any]) -> None:
            assert old in row[field], (field, old)
            row[field] = row[field].replace(old, new, 1)

        return change

    out["edited"] = {
        "unedited": reopened(lambda row: None),
        "format_9": reopened(lambda row: row.update(moments_format=9)),
        "format_8": reopened(lambda row: row.update(moments_format=8)),
        "format_11": reopened(lambda row: row.update(moments_format=11)),
        "experiment_id": reopened(lambda row: row.update(experiment_id="other")),
        "record_kind": reopened(lambda row: row.update(record_kind="moments")),
        "snapshot_count": reopened(text_edit("sequential_snapshot", '"n":', '"n":1')),
        "plan_alpha": reopened(text_edit("decision_plan", '"alpha":0.05', '"alpha":0.1')),
        "assignment_counts": reopened(
            lambda row: row.update(assignment_counts='{"control":1,"treatment":1}')
        ),
        "assignment_counts_removed": reopened(lambda row: row.update(assignment_counts=None)),
        "source_identity": reopened(
            lambda row: row.update(source_identity='{"artifacts":[],"study_id":"other"}')
        ),
        "duplicate_row": frame_look(lambda: replayed([*rows, *rows], [REVENUE]), snapshot=None),
        "no_rows": frame_look(lambda: replayed([], [REVENUE]), snapshot=None),
        "other_metric_declared": frame_look(lambda: replayed(rows, [PURCHASE]), snapshot=None),
        "renamed_control": reopened(lambda row: None, control="holdout"),
        "with_plan": frame_look(
            lambda: replayed(rows, [REVENUE], plan=plan("revenue", tuned())), snapshot=None
        ),
        "with_other_plan": frame_look(
            lambda: replayed(rows, [REVENUE], plan=plan("revenue", tuned(), alpha=0.1)),
            snapshot=None,
        ),
    }
    with warehouse(event_rows(COHORT)) as (connection, folder):
        experiment, reader = native_revenue(connection, folder)
        with reader:
            warehouse_snapshot = capture_sequential(
                experiment, reader, finalized=True, as_of=day(4)
            )
            warehouse_rows = saved_moments(experiment, reader)
        out["warehouse_envelope_versions"] = {
            "moments_format": warehouse_rows[0]["moments_format"],
            "snapshot_version": warehouse_snapshot.version,
        }
    out["frame_continues_warehouse_snapshot"] = closing(
        summary(ROWS, [REVENUE], plan("revenue", tuned())),
        lambda e, r: attempt(
            lambda: carried(capture_sequential(e, r, finalized=True, previous=warehouse_snapshot))
        ),
    )
    out["panel_continues_warehouse_snapshot"] = closing(
        revenue_panel(),
        lambda e, r: attempt(
            lambda: carried(
                capture_sequential(e, r, finalized=True, as_of=day(9), previous=warehouse_snapshot)
            )
        ),
    )
    out["export_without_checkpoint"] = closing(
        revenue_panel(), lambda e, r: attempt(lambda: len(saved_moments(e, r)))
    )
    return out


# --------------------------------------------------------------------------------------
# Views over a registered source: as-of rows, daily refusals, values
# --------------------------------------------------------------------------------------


@call(
    "view.registered_asof_and_daily", "As-of and daily views of a registered panel and definitions"
)
def _view_asof_daily() -> Any:
    views = {
        "asof": View.asof(),
        "asof_completed": View.asof(completion_policy=True),
        "asof_values": View.asof(values=True),
        "asof_through": View.asof(through_day=day(4)),
        "asof_cohort": View.asof(time_basis="cohort"),
        "daily": View.daily(),
        "daily_values": View.daily(values=True),
    }

    def each(pair_of: Callable[[], tuple[Any, Any]]) -> Any:
        return {
            name: captured_look(pair_of, as_of=day(5), views=[view]) for name, view in views.items()
        } | {
            "whole_and_asof": captured_look(
                pair_of, as_of=day(5), views=[View.overall(), View.asof(completion_policy=True)]
            )
        }

    out: dict[str, Any] = {"panel": each(revenue_panel)}
    out["panel_exact"] = {
        name: captured_look(
            lambda: revenue_panel(
                metrics=[windowed(PURCHASE)], plan_of=lambda: plan("purchase", exact())
            ),
            as_of=day(5),
            views=[views[name]],
        )
        for name in ("asof", "asof_completed", "daily")
    }
    with warehouse(event_rows(COHORT)) as (connection, folder):
        out["definitions"] = {
            name: captured_look(
                lambda: native_revenue(connection, folder), as_of=day(5), views=[views[name]]
            )
            for name in ("asof", "asof_completed", "daily")
        }
    out["summary"] = {
        name: summary_look(
            [REVENUE], lambda: plan("revenue", tuned()), reading={"views": [views[name]]}
        )
        for name in ("asof", "daily")
    }
    return out


@call("view.run_options", "Run options a registered plan refuses or ignores")
def _view_run_options() -> Any:
    go = lambda **options: summary_look(  # noqa: E731
        [REVENUE], lambda: plan("revenue", tuned()), reading=options
    )
    return {
        "value_scale_absolute": go(value_scale={"revenue": "absolute"}),
        "population_triggered": go(population="triggered"),
        "estimands_itt": go(estimands=("itt",)),
        "estimands_late": go(estimands=("late",)),
        "metrics_subset": go(metrics=["revenue"]),
        "unknown_metric": go(metrics=["absent"]),
        "exploratory_metrics": go(exploratory_metrics=["revenue"]),
        "decision_method_cuped": go(
            decision_method=Method.cuped(covariates=CupedCovariate(name="pre", kind="continuous"))
        ),
        "sensitivity_cuped": go(
            sensitivity_methods=[
                Method.cuped(covariates=CupedCovariate(name="pre", kind="continuous"))
            ]
        ),
        "prior": attempt(
            lambda: summary_look(
                [REVENUE],
                lambda: plan("revenue", tuned()),
                reading={"prior": increment.estimators.Normal(mu=0.0, sigma=0.1)},
            )
        ),
    }


# --------------------------------------------------------------------------------------
# Missing data, input values and reveal order on frames
# --------------------------------------------------------------------------------------


def edited_rows(index: int = 3, **changes: Any) -> list[dict[str, Any]]:
    """The shared summary rows with one row changed."""
    return [{**row, **changes} if i == index else row for i, row in enumerate(ROWS)]


def mean_look(rows: Any, spec: Callable[[], MetricSpec] = lambda: REVENUE, **binding: Any) -> Any:
    reading = binding.pop("reading", {"snapshot": "carried"})
    return frame_look(
        lambda: summary(rows, [spec()], plan(spec().name, tuned()), **binding), **reading
    )


def binary_look(
    rows: Any, spec: Callable[[], MetricSpec] = lambda: PURCHASE, **binding: Any
) -> Any:
    reading = binding.pop("reading", {"snapshot": "carried"})
    return frame_look(
        lambda: summary(rows, [spec()], plan(spec().name, exact()), **binding), **reading
    )


@call("missing.outcome_policies", "A null or NaN outcome under each MetricSpec.missing policy")
def _missing_outcomes() -> Any:
    policies = ("error", "zero", "skip", "impute", "drop")
    return {
        "mean_null": {
            p: mean_look(
                edited_rows(revenue=None), lambda p=p: MetricSpec(name="revenue", missing=p)
            )
            for p in policies
        },
        "mean_nan": {
            p: mean_look(
                edited_rows(revenue=float("nan")),
                lambda p=p: MetricSpec(name="revenue", missing=p),
            )
            for p in ("error", "zero")
        },
        "conversion_null": {
            p: binary_look(
                edited_rows(purchase=None),
                lambda p=p: MetricSpec(name="purchase", type="conversion", missing=p),
            )
            for p in policies
        },
        "ratio_null_numerator": {
            p: mean_look(
                edited_rows(revenue=None),
                lambda p=p: MetricSpec(
                    name="revenue_per_visit",
                    type="ratio",
                    numerator="revenue",
                    denominator="visits",
                    missing=p,
                ),
            )
            for p in ("error", "zero")
        },
        "ratio_null_denominator": {
            p: mean_look(
                edited_rows(visits=None),
                lambda p=p: MetricSpec(
                    name="revenue_per_visit",
                    type="ratio",
                    numerator="revenue",
                    denominator="visits",
                    missing=p,
                ),
            )
            for p in ("error", "zero")
        },
        "covariate_null": {
            p: mean_look(
                edited_rows(pre=None),
                lambda p=p: MetricSpec(
                    name="revenue",
                    decision_method=Method.cuped(
                        covariates=CupedCovariate(name="pre", kind="continuous", missing=p)
                    ),
                ),
            )
            for p in ("refuse", "impute", "zero", "impute-indicator")
        },
        "all_null_in_one_arm": mean_look(
            [{**r, "revenue": None if r["variant"] == "treatment" else r["revenue"]} for r in ROWS],
            lambda: MetricSpec(name="revenue", missing="zero"),
        ),
    }


@call(
    "missing.units_groups_and_exposures", "Null or repeated ids, null arms and exposures, by policy"
)
def _missing_identities() -> Any:
    other = ROWS[2]["user_id"]
    return {
        "null_unit": mean_look(edited_rows(user_id=None)),
        "repeated_unit": mean_look(edited_rows(user_id=other)),
        "null_group": mean_look(edited_rows(variant=None)),
        "null_group_excluded": mean_look(edited_rows(variant=None), on_unassigned="exclude"),
        "undeclared_group": mean_look(edited_rows(variant="holdout")),
        "null_exposure": mean_look(edited_rows(enrolled_on=None)),
        "null_exposure_excluded": mean_look(edited_rows(enrolled_on=None), on_unassigned="exclude"),
        "no_treatment_rows": mean_look([r for r in ROWS if r["variant"] == "control"]),
        "no_control_rows": binary_look([r for r in ROWS if r["variant"] == "treatment"]),
        "no_rows": mean_look(table(ROWS).head(0)),
        "one_row_per_arm": mean_look(ROWS[:2]),
        "panel_missing_day": captured_look(
            lambda: panel(
                [r for i, r in enumerate(panel_rows(COHORT, "revenue")) if i % 7],
                [windowed(REVENUE)],
                plan("revenue", tuned()),
            ),
            as_of=AS_OF,
        ),
        "panel_missing_day_zero_policy": captured_look(
            lambda: panel(
                [r for i, r in enumerate(panel_rows(COHORT, "revenue")) if i % 7],
                [MetricSpec(name="revenue", window_days=2, missing="zero")],
                plan("revenue", tuned()),
            ),
            as_of=AS_OF,
        ),
        "panel_null_value": captured_look(
            lambda: panel(
                [
                    {**r, "revenue": None if i == 5 else r["revenue"]}
                    for i, r in enumerate(panel_rows(COHORT, "revenue"))
                ],
                [windowed(REVENUE)],
                plan("revenue", tuned()),
            ),
            as_of=AS_OF,
        ),
    }


@call("refuse.values", "Outcome values a sequential capture refuses or accepts as they are")
def _refuse_values() -> Any:
    return {
        "mean_infinity": mean_look(edited_rows(revenue=float("inf"))),
        "mean_text": mean_look(edited_rows(revenue="9.5")),
        "mean_text_column": mean_look([{**r, "revenue": str(r["revenue"])} for r in ROWS]),
        "mean_boolean_column": mean_look([{**r, "revenue": r["purchase"] == 1} for r in ROWS]),
        "conversion_two": binary_look(edited_rows(purchase=2)),
        "conversion_negative": binary_look(edited_rows(purchase=-1)),
        "conversion_half": binary_look(edited_rows(purchase=0.5)),
        "conversion_boolean_column": binary_look(
            [{**r, "purchase": bool(r["purchase"])} for r in ROWS]
        ),
        "conversion_float_column": binary_look(
            [{**r, "purchase": float(r["purchase"])} for r in ROWS]
        ),
        "conversion_text_column": binary_look(
            [{**r, "purchase": str(r["purchase"])} for r in ROWS]
        ),
        "conversion_two_asymptotic": frame_look(
            lambda: summary(edited_rows(purchase=2), [PURCHASE], plan("purchase", tuned())),
            snapshot="carried",
        ),
        "ratio_negative_denominator": mean_look(edited_rows(visits=-2), lambda: PER_VISIT),
        "ratio_zero_denominators": mean_look([{**r, "visits": 0} for r in ROWS], lambda: PER_VISIT),
        "uptake_two": frame_look(
            lambda: summary(
                edited_rows(clicked=2),
                [REVENUE],
                AnalysisPlan(primary="revenue", inference=tuned(), compliance=uptake_policy()),
                design=encouraged(),
                uptake="clicked",
            ),
            estimands=("compliance",),
            snapshot=None,
        ),
    }


@call("refuse.columns_and_roles", "Missing columns and roles a sequential frame needs")
def _refuse_columns() -> Any:
    go = lambda **b: mean_look(ROWS, **b)  # noqa: E731
    return {
        "no_exposure_role": go(exposure_date=None),
        "absent_exposure_column": go(exposure_date="exposed"),
        "absent_metric_column": mean_look(ROWS, lambda: MetricSpec(name="sales")),
        "absent_unit_column": go(unit="unit"),
        "absent_group_column": go(group="arm"),
        "absent_uptake_column": go(design=encouraged(), uptake="opened"),
        "absent_covariate_column": mean_look(
            ROWS,
            lambda: MetricSpec(
                name="revenue",
                decision_method=Method.cuped(
                    covariates=CupedCovariate(name="history", kind="continuous")
                ),
            ),
        ),
        "panel_no_exposure_role": captured_look(
            lambda: panel(
                panel_rows(COHORT, "revenue"),
                [windowed(REVENUE)],
                plan("revenue", tuned()),
                exposure_date=None,
            ),
            as_of=AS_OF,
        ),
        "panel_no_date_role": captured_look(
            lambda: panel(
                panel_rows(COHORT, "revenue"),
                [windowed(REVENUE)],
                plan("revenue", tuned()),
                date=...,
            ),
            as_of=AS_OF,
        ),
        "panel_exposure_varies_within_unit": captured_look(
            lambda: panel(
                [
                    {**r, "enrolled_on": r["ds"]} if r["user_id"] == COHORT[0]["unit"] else r
                    for r in panel_rows(COHORT, "revenue")
                ],
                [windowed(REVENUE)],
                plan("revenue", tuned()),
            ),
            as_of=AS_OF,
        ),
        "panel_group_varies_within_unit": captured_look(
            lambda: panel(
                [
                    {**r, "variant": "treatment" if i == 1 else r["variant"]}
                    for i, r in enumerate(panel_rows(COHORT, "revenue"))
                ],
                [windowed(REVENUE)],
                plan("revenue", tuned()),
            ),
            as_of=AS_OF,
        ),
    }


@call("refuse.declarations", "Plans, designs and metric kinds a sequential plan does not take")
def _refuse_declarations() -> Any:
    quantile = MetricSpec(name="revenue", type="quantile", quantile=0.5)
    observational = Observational(
        control_group="control", adjustment=AdjustmentSet(covariates=("pre",))
    )
    return {
        "mean_under_always_valid": summary_look([REVENUE], lambda: plan("revenue", exact())),
        "ratio_under_always_valid": summary_look(
            [PER_VISIT], lambda: plan("revenue_per_visit", exact())
        ),
        "quantile_under_always_valid": summary_look([quantile], lambda: plan("revenue", exact())),
        "quantile_under_asymptotic": summary_look([quantile], lambda: plan("revenue", tuned())),
        "control_shortcut": summary_look(
            [PURCHASE], lambda: plan("purchase", exact()), design=None, control="control"
        ),
        "control_shortcut_asymptotic": summary_look(
            [REVENUE], lambda: plan("revenue", tuned()), design=None, control="control"
        ),
        "no_design": summary_look([REVENUE], lambda: plan("revenue", tuned()), design=None),
        "observational_design": summary_look(
            [REVENUE],
            lambda: plan("revenue", tuned()),
            design=observational,
        ),
        "clustered": summary_look([REVENUE], lambda: plan("revenue", tuned()), cluster="country"),
        "clustered_exact": summary_look(
            [PURCHASE], lambda: plan("purchase", exact()), cluster="country"
        ),
        "one_sided_encouragement_uptake": summary_look(
            [REVENUE],
            lambda: AnalysisPlan(primary="revenue", inference=tuned(), compliance=uptake_policy()),
            design=encouraged(one_sided=True),
            uptake="clicked",
            reading={"estimands": ("compliance",)},
        ),
        "compliance_on_randomized": summary_look(
            [REVENUE],
            lambda: AnalysisPlan(primary="revenue", inference=tuned(), compliance=uptake_policy()),
        ),
        "compliance_without_policy": summary_look(
            [REVENUE],
            lambda: plan("revenue", tuned()),
            design=encouraged(),
            uptake="clicked",
            reading={"estimands": ("compliance",)},
        ),
        "encouragement_default_estimands": summary_look(
            [REVENUE],
            lambda: AnalysisPlan(primary="revenue", inference=tuned(), compliance=uptake_policy()),
            design=encouraged(
                exclusion_restriction=ExclusionRestriction(justification="acts through clicks")
            ),
            uptake="clicked",
        ),
        "encouragement_late": summary_look(
            [REVENUE],
            lambda: AnalysisPlan(primary="revenue", inference=tuned(), compliance=uptake_policy()),
            design=encouraged(
                exclusion_restriction=ExclusionRestriction(justification="acts through clicks")
            ),
            uptake="clicked",
            reading={"estimands": ("late",)},
        ),
        "uptake_only_asymptotic": summary_look(
            [],
            lambda: AnalysisPlan(inference=tuned(), compliance=uptake_policy()),
            design=encouraged(),
            uptake="clicked",
            reading={"estimands": ("compliance",)},
        ),
        "uptake_only_without_policy": summary_look(
            [], lambda: AnalysisPlan(inference=exact()), design=encouraged(), uptake="clicked"
        ),
        "no_metrics_randomized": summary_look([], lambda: AnalysisPlan(inference=exact())),
        "no_primary": summary_look([REVENUE], lambda: AnalysisPlan(inference=tuned())),
        "primary_not_declared": summary_look([REVENUE], lambda: plan("sales", tuned())),
        "prior_on_metric": summary_look(
            [MetricSpec(name="revenue", prior=increment.estimators.Normal(mu=0.0, sigma=0.1))],
            lambda: plan("revenue", tuned()),
        ),
        "view_multiplicity_without_segments": summary_look(
            [REVENUE],
            lambda: plan("revenue", tuned(), view_multiplicity=MultiplicitySpec(correction="bh")),
        ),
        "compliance_policy_alpha_zero": attempt(lambda: uptake_policy(alpha=0)),
        "compliance_policy_alpha_one": attempt(lambda: uptake_policy(alpha=1)),
        "compliance_policy_null_below_minus_one": attempt(lambda: uptake_policy(null_lift=-2)),
        "compliance_policy_float_alpha": attempt(lambda: uptake_policy(alpha=0.05)),
        "compliance_policy_one_sided": attempt(
            lambda: uptake_policy(alternative="greater", null_lift=0.1)
        ),
        "inference_unknown_kind": attempt(lambda: InferenceSpec(kind="group_sequential")),
        "inference_fixed_kind": attempt(lambda: InferenceSpec(kind="fixed")),
        "inference_unknown_field": attempt(lambda: exact(looks=5)),
        "triggered_registration_by_hand": attempt(
            lambda: exact(
                registration=manual_registration(),
                triggered_registration=manual_registration(population="triggered"),
            )
        ),
        "triggered_registration_without_assigned": attempt(
            lambda: exact(triggered_registration=manual_registration(population="triggered"))
        ),
    }


@call("refuse.argument_types", "Wrong argument types on the public sequential calls")
def _refuse_types() -> Any:
    registration = manual_registration()
    snapshot = capture(registration, binary(8))
    policy = AlwaysValid(registration=registration)
    experiment, reader = summary(ROWS, [REVENUE], plan("revenue", tuned()))
    with reader:
        workflow = {
            "previous_text": attempt(
                lambda: capture_sequential(experiment, reader, finalized=True, previous="saved")
            ),
            "previous_dict": attempt(
                lambda: capture_sequential(
                    experiment, reader, finalized=True, previous=snapshot.model_dump()
                )
            ),
            "freeze_text": attempt(
                lambda: carried(
                    capture_sequential(experiment, reader, finalized=True, freeze="revenue")
                )
            ),
            "finalized_text": attempt(
                lambda: carried(capture_sequential(experiment, reader, finalized="yes"))
            ),
            "finalized_none": attempt(
                lambda: carried(capture_sequential(experiment, reader, finalized=None))
            ),
            "reader_swapped": attempt(
                lambda: capture_sequential(reader, experiment, finalized=True)
            ),
            "snapshot_previous_text": attempt(
                lambda: sequential_snapshot(experiment, reader, previous="saved")
            ),
        }
    return {
        "workflow": workflow,
        "capture_registration_dict": attempt(
            lambda: carried(
                capture(registration.model_dump(), binary(8), source_id="s", definitions_id="d")
            )
        ),
        "capture_records_none": attempt(lambda: carried(capture(registration, None))),
        "capture_records_frame": attempt(lambda: carried(capture(registration, table(binary(8))))),
        "capture_record_not_mapping": attempt(
            lambda: carried(capture(registration, [("u", "control", 1)]))
        ),
        "estimate_registration_only": attempt(lambda: estimate_sequential(snapshot, registration)),
        "estimate_snapshot_json": attempt(
            lambda: estimate_sequential(snapshot.model_dump_json(), policy)
        ),
        "estimate_none": attempt(lambda: estimate_sequential(None, policy)),
        "freeze_metric_text": attempt(
            lambda: carried(declare_sequential_freeze(snapshot, "conversion"))
        ),
        "freeze_snapshot_none": attempt(lambda: declare_sequential_freeze(None, ["conversion"])),
        "from_json_none": attempt(lambda: snapshot_from_json(None)),  # type: ignore[arg-type]
        "from_json_dict": attempt(lambda: snapshot_from_json(snapshot.model_dump())),  # type: ignore[arg-type]
        "policy_without_registration": attempt(lambda: AlwaysValid()),  # type: ignore[call-arg]
        "policy_registration_dict": attempt(
            lambda: AlwaysValid(registration=registration.model_dump()).registration == registration
        ),
        "definition_id_without_mapping": attempt(
            lambda: sequential_definition_id([synthesise_metric(PURCHASE)], DESIGN)  # type: ignore[call-arg]
        ),
        "definition_id_mapping_none": attempt(
            lambda: sequential_definition_id(
                [synthesise_metric(PURCHASE)],
                DESIGN,
                source_mapping=None,  # type: ignore[arg-type]
            )
        ),
        "mapping_without_unit": attempt(lambda: frame_observation_mapping(group="variant")),  # type: ignore[call-arg]
        "adjustment_text": attempt(lambda: PredeclaredAdjustment(coefficient="half", center=0)),
        "adjustment_float": attempt(lambda: PredeclaredAdjustment(coefficient=0.5, center=0.1)),
        "adjustment_missing_center": attempt(lambda: PredeclaredAdjustment(coefficient=1)),  # type: ignore[call-arg]
        "inference_registration_text": attempt(lambda: exact(registration="registered")),
        "inference_adjustments_list": attempt(lambda: asymptotic(adjustments=["revenue"])),
        "inference_segments_list": attempt(lambda: exact(segments=["country"])),
        "frame_lazy": attempt(
            lambda: (
                summary(table(ROWS).lazy(), [REVENUE], plan("revenue", tuned()))[0].experiment_id
            )
        ),
        "frame_rows_list": attempt(
            lambda: (
                from_frame(
                    ROWS,  # type: ignore[arg-type]
                    shape="summary",
                    unit="user_id",
                    group="variant",
                    design=DESIGN,
                    metrics=[REVENUE],
                    plan=plan("revenue", tuned()),
                    exposure_date="enrolled_on",
                )[0].experiment_id
            )
        ),
    }


# --------------------------------------------------------------------------------------
# Dataframe libraries, exposure kinds and row order
# --------------------------------------------------------------------------------------


@call("backend.summary", "pandas and pyarrow in and out on a summary: both routes, every law")
def _backend_summary() -> Any:
    specs = [PURCHASE, REVENUE, PER_VISIT]

    def go(backend: str) -> Any:
        return {
            "exact": frame_look(
                lambda: summary(ROWS, [PURCHASE], plan("purchase", exact()), backend=backend),
                backend=backend,
                snapshot="carried",
            ),
            "asymptotic": frame_look(
                lambda: summary(
                    ROWS,
                    specs,
                    plan(("purchase", "revenue", "revenue_per_visit"), tuned()),
                    backend=backend,
                ),
                backend=backend,
                snapshot="carried",
            ),
            "cuped": frame_look(
                lambda: summary(ROWS, [ADJUSTED], plan("revenue", tuned()), backend=backend),
                backend=backend,
                snapshot="carried",
            ),
        }

    return {backend: go(backend) for backend in ("pandas", "pyarrow", "polars")}


@call("backend.panel", "pandas and pyarrow in and out on a panel capture")
def _backend_panel() -> Any:
    rows = panel_rows(COHORT, *PANEL_COLUMNS)
    return {
        backend: captured_look(
            lambda b=backend: panel(
                rows,
                [windowed(REVENUE), windowed(PURCHASE), windowed(PER_VISIT)],
                plan(("revenue", "purchase", "revenue_per_visit"), tuned()),
                backend=b,
            ),
            as_of=day(4),
            backend=backend,
        )
        for backend in ("pandas", "pyarrow", "polars")
    }


@call(
    "order.exposure_kinds_and_rows", "Reveal order: exposure column kinds, ties and shuffled rows"
)
def _order_exposure() -> Any:
    rows = ROWS[:40]
    shuffled = sorted(rows, key=lambda r: jitter(int(r["user_id"][1:4]), 77, len(r["variant"])))

    def reveal(changed: Any, **binding: Any) -> Any:
        def read() -> Any:
            experiment, reader = summary(changed, [REVENUE], plan("revenue", tuned()), **binding)
            with reader:
                snapshot = sequential_snapshot(experiment, reader)
                return {
                    "units": [r.unit_id for r in snapshot.records],
                    "prefix_id": snapshot.prefix_id,
                    "reveal_cursor": norm(snapshot.reveal_cursor),
                    "states": norm(snapshot.states),
                }

        return attempt(read)

    def with_exposure(
        of: Callable[[int, Mapping[str, Any]], Any], source: Any = rows
    ) -> list[dict[str, Any]]:
        return [{**row, "enrolled_on": of(index, row)} for index, row in enumerate(source)]

    offset = lambda row: (row["enrolled_on"] - day(1)).days  # noqa: E731
    return {
        "date": reveal(rows),
        "date_rows_shuffled": reveal(shuffled),
        "date_rows_reversed": reveal(rows[::-1]),
        "datetime": reveal(with_exposure(lambda i, r: datetime(2025, 1, 1 + offset(r), 9, i % 60))),
        "aware_datetime": reveal(
            with_exposure(lambda i, r: datetime(2025, 1, 1 + offset(r), 9, i % 60, tzinfo=UTC))
        ),
        "integer": reveal(with_exposure(lambda i, r: offset(r))),
        "integer_descending": reveal(with_exposure(lambda i, r: 10 - offset(r))),
        "float": reveal(with_exposure(lambda i, r: offset(r) + 0.5)),
        "iso_text": reveal(with_exposure(lambda i, r: r["enrolled_on"].isoformat())),
        "day_labels": reveal(with_exposure(lambda i, r: f"d{offset(r) * 5 + 2}")),
        "day_labels_shuffled": reveal(
            with_exposure(lambda i, r: f"d{offset(r) * 5 + 2}", shuffled)
        ),
        "plain_text": reveal(with_exposure(lambda i, r: ("b", "a", "c", "aa")[offset(r)])),
        "all_tied": reveal(with_exposure(lambda i, r: 0)),
        "boolean": reveal(with_exposure(lambda i, r: offset(r) > 1)),
        "integer_unit_ids": reveal([{**r, "user_id": 100 - i} for i, r in enumerate(rows)]),
        "pandas_date": reveal(rows, backend="pandas"),
        "pyarrow_date": reveal(rows, backend="pyarrow"),
        "pandas_integer": reveal(with_exposure(lambda i, r: offset(r)), backend="pandas"),
    }


@call("order.boolean_group_labels", "Boolean arm labels: canonical true/false on every library")
def _order_boolean_groups() -> Any:
    rows = [{**r, "variant": r["variant"] == "treatment"} for r in ROWS]

    def design(control: str, treatment: str) -> Randomized:
        return Randomized(
            control_group=control,
            allocation={control: 0.5, treatment: 0.5},
            allocation_scheme="independent",
        )

    return {
        backend: {
            "canonical": mean_look(rows, design=design("false", "true"), backend=backend),
            "python_spelling": mean_look(rows, design=design("False", "True"), backend=backend),
        }
        for backend in ("polars", "pandas", "pyarrow")
    }


# --------------------------------------------------------------------------------------
# Numeric edges
# --------------------------------------------------------------------------------------


@call("numeric.float_edges", "Large offsets, neighbours above 2**53, tiny and huge magnitudes")
def _numeric_float_edges() -> Any:
    def of(control: Sequence[Any], treatment: Sequence[Any], **cells: Any) -> Any:
        return mean_with(unit_records(control, treatment, metric="outcome"), **cells)

    n = 12
    wiggle = [jitter(i, 5) for i in range(n)]
    big = 2**53
    return {
        "large_offset": of([1e12 + w for w in wiggle], [1e12 + 1 + w for w in wiggle]),
        "large_offset_tiny_spread": of(
            [1e15 + i % 2 for i in range(n)], [1e15 + 2 + i % 3 for i in range(n)]
        ),
        "integers_above_2**53": of(
            [big + i for i in range(n)], [big + 2 * i + 1 for i in range(n)]
        ),
        "floats_above_2**53": of(
            [float(big + 2 * i) for i in range(n)], [float(big + 4 * i + 2) for i in range(n)]
        ),
        "huge_integers": of([10**40 + i for i in range(n)], [10**40 + 3 * i for i in range(n)]),
        "tiny": of([1e-300 * (1 + w) for w in wiggle], [2e-300 * (1 + w) for w in wiggle]),
        "subnormal": of([5e-324 * (1 + i) for i in range(n)], [5e-324 * (3 + i) for i in range(n)]),
        "near_overflow": of([1e308 * w for w in wiggle], [1.7e308 * w for w in wiggle]),
        "alternating_extremes": of(
            [1.7e308 if i % 2 else 5e-324 for i in range(n)],
            [1.7e308 if i % 3 else 5e-324 for i in range(n)],
        ),
        "negative_zero": of([-0.0, 0.0] * 6, [1.0, 2.0] * 6),
        "fractions": of(
            [Fraction(i, 7) for i in range(1, n + 1)], [Fraction(i, 3) for i in range(1, n + 1)]
        ),
        "mixed_exact_types": of([1, 2.5, Fraction(7, 2), 4] * 3, [2, 3.5, Fraction(9, 2), 5] * 3),
        "one_ulp_apart": of([1.0, 1.0 + 2**-52] * 6, [2.0, 2.0 + 2**-51] * 6),
    }


@call("numeric.frame_edges", "The same edges through a summary frame: integers, decimals, offsets")
def _numeric_frame_edges() -> Any:
    n = 24
    big = 2**53

    def rows(value: Callable[[int, int], Any]) -> list[dict[str, Any]]:
        return [
            {
                "user_id": f"u{i:03d}-{arm}",
                "variant": arm,
                "enrolled_on": day(1 + i % 4),
                "revenue": value(i, a),
            }
            for i in range(n)
            for a, arm in enumerate(ARMS)
        ]

    def go(value: Callable[[int, int], Any], backend: str = "polars", **binding: Any) -> Any:
        return mean_look(rows(value), backend=backend, **binding)

    return {
        "large_offset": go(lambda i, a: 1e12 + a + jitter(i, a)),
        "integers_above_2**53": go(lambda i, a: big + 2 * i + a),
        "integers_above_2**53_pandas": go(lambda i, a: big + 2 * i + a, "pandas"),
        "integers_above_2**53_pyarrow": go(lambda i, a: big + 2 * i + a, "pyarrow"),
        "decimals": go(lambda i, a: Decimal("10.10") + Decimal(25 * i + 100 * a) / 100),
        "decimals_pandas": go(
            lambda i, a: Decimal("10.10") + Decimal(25 * i + 100 * a) / 100, "pandas"
        ),
        "decimals_pyarrow": go(
            lambda i, a: Decimal("10.10") + Decimal(25 * i + 100 * a) / 100, "pyarrow"
        ),
        "near_overflow": go(lambda i, a: 1e308 * jitter(i, a)),
        "tiny": go(lambda i, a: 1e-300 * (1 + a + jitter(i, a))),
        "small_integers": go(lambda i, a: i % 5 + a),
        "unsigned_integers": mean_look(
            table(rows(lambda i, a: i % 5 + a)).with_columns(pl.col("revenue").cast(pl.UInt8))
        ),
        "float32": mean_look(
            table(rows(lambda i, a: 1.1 * (i % 5) + a)).with_columns(
                pl.col("revenue").cast(pl.Float32)
            )
        ),
        "constant": go(lambda i, a: 3.0 + a),
        "constant_within_control": go(lambda i, a: 3.0 if a == 0 else 3.0 + i % 3),
        "all_zero": go(lambda i, a: 0.0),
        "rows_reversed_same_state": attempt(
            lambda: (lambda forward, backward: forward == backward)(
                *(
                    closing(
                        summary(r, [REVENUE], plan("revenue", tuned())),
                        lambda e, s: sequential_snapshot(e, s),
                    )
                    for r in (
                        rows(lambda i, a: 1e12 + a + jitter(i, a)),
                        rows(lambda i, a: 1e12 + a + jitter(i, a))[::-1],
                    )
                )
            )
        ),
    }


@call("numeric.exact_counts", "Exact route at larger counts, rare events and lopsided arms")
def _numeric_exact_counts() -> Any:
    def of(control: tuple[int, int], treatment: tuple[int, int], **changes: Any) -> Any:
        records = unit_records(
            [1] * control[0] + [0] * (control[1] - control[0]),
            [1] * treatment[0] + [0] * (treatment[1] - treatment[0]),
        )
        return estimated(lambda: manual_registration(**changes), records)

    rare = lambda: (  # noqa: E731
        bernoulli_model(
            control_prior=PredictivePrior(kind="beta", a=Fraction(1, 10), b=Fraction(99, 10)),
            treatment_prior=PredictivePrior(kind="beta", a=Fraction(1, 10), b=Fraction(99, 10)),
        ),
    )
    return {
        "balanced_600": of((90, 300), (120, 300)),
        "rare_events": of((3, 800), (9, 800)),
        "rare_events_weighted_prior": estimated(
            lambda: manual_registration(models=rare()),
            unit_records([1] * 3 + [0] * 797, [1] * 9 + [0] * 791),
        ),
        "lopsided_arms": of((10, 40), (200, 900)),
        "single_event": of((0, 50), (1, 50)),
        "tight_alpha": of(
            (90, 300), (150, 300), roster=(cell("conversion", alpha=Fraction(1, 10**6)),)
        ),
    }


# --------------------------------------------------------------------------------------
# Hand-written registrations bound to a source
# --------------------------------------------------------------------------------------

SUMMARY_MAPPING = frame_observation_mapping(
    unit="user_id", group="variant", exposure_date="enrolled_on"
)
PANEL_MAPPING = frame_observation_mapping(
    unit="user_id", group="variant", uptake=None, date="ds", exposure_date="enrolled_on"
)


def frame_registration(
    specs: Sequence[MetricSpec],
    models: Sequence[Any],
    cells: Sequence[Any],
    *,
    design: Any = DESIGN,
    mapping: Mapping[str, Any] = SUMMARY_MAPPING,
    **changes: Any,
) -> Any:
    """A hand-written registration bound to a frame's metrics, design and column roles."""
    return manual_registration(
        **{
            "source_id": "exp",
            "definitions_id": sequential_definition_id(
                [synthesise_metric(spec) for spec in specs],
                design,
                transformations=list(specs),
                source_mapping=mapping,
            ),
            "models": tuple(models),
            "roster": tuple(cells),
            **changes,
        }
    )


def registered_look(
    specs: Sequence[MetricSpec],
    registration_of: Callable[[], Any],
    *,
    kind: str = "always_valid",
    plan_options: Mapping[str, Any] | None = None,
    reading: Mapping[str, Any] | None = None,
    **binding: Any,
) -> Any:
    """Bind a hand-written registration to the shared summary frame and look."""
    options = {"primary": specs[0].name if specs else None, **dict(plan_options or {})}
    return frame_look(
        lambda: summary(
            ROWS,
            specs,
            AnalysisPlan(
                inference=InferenceSpec(kind=kind, registration=registration_of()), **options
            ),
            **binding,
        ),
        **{"snapshot": None, **dict(reading or {})},
    )


@call("doc.bind_manual_registration", "Reference: definition identity, then binding by plan")
def _doc_bind_manual() -> Any:
    def bernoulli(**changes: Any) -> Any:
        return frame_registration(
            [PURCHASE], [bernoulli_model("purchase")], [cell("purchase")], **changes
        )

    return {
        "summary_mapping": norm(SUMMARY_MAPPING),
        "panel_mapping": norm(PANEL_MAPPING),
        "uptake_mapping": attempt(
            lambda: frame_observation_mapping(
                unit="user_id", group="variant", uptake="clicked", exposure_date="enrolled_on"
            )
        ),
        "definition_ids": {
            "summary": bernoulli().definitions_id,
            "panel": bernoulli(mapping=PANEL_MAPPING).definitions_id,
            "other_allocation": bernoulli(
                design=Randomized(
                    control_group="control", allocation={"control": 0.4, "treatment": 0.6}
                )
            ).definitions_id,
            "triggered_population": attempt(
                lambda: sequential_definition_id(
                    [synthesise_metric(PURCHASE)],
                    DESIGN,
                    transformations=[PURCHASE],
                    source_mapping=SUMMARY_MAPPING,
                    population="triggered",
                )
            ),
            "without_transformations": attempt(
                lambda: sequential_definition_id(
                    [synthesise_metric(PURCHASE)], DESIGN, source_mapping=SUMMARY_MAPPING
                )
            ),
        },
        "bound": registered_look([PURCHASE], bernoulli, reading={"snapshot": "whole"}),
        "other_definitions_id": registered_look(
            [PURCHASE], lambda: bernoulli(definitions_id="immutable-observation-definition-v1")
        ),
        "other_source_id": registered_look([PURCHASE], lambda: bernoulli(source_id="checkout")),
        "panel_mapping_on_summary": registered_look(
            [PURCHASE], lambda: bernoulli(mapping=PANEL_MAPPING)
        ),
        "with_baseline_rate": attempt(lambda: exact(registration=bernoulli(), baseline_rate=0.03)),
    }


@call(
    "registered.frame_mismatches", "A hand-written registration that disagrees with plan or frame"
)
def _registered_mismatches() -> Any:
    def bernoulli(*cells: Any, **changes: Any) -> Callable[[], Any]:
        return lambda: frame_registration(
            [PURCHASE], [bernoulli_model("purchase")], cells or [cell("purchase")], **changes
        )

    def scalar(
        *cells: Any, model: Mapping[str, Any] | None = None, **changes: Any
    ) -> Callable[[], Any]:
        return lambda: frame_registration(
            [REVENUE],
            [mean_model("revenue", **dict(model or {}))],
            cells or [cell("revenue")],
            **changes,
        )

    asym = {"kind": "asymptotic_mean"}
    return {
        "scalar_bound": registered_look([REVENUE], scalar(), **asym, reading={"snapshot": "whole"}),
        "scalar_under_always_valid": registered_look([REVENUE], scalar()),
        "bernoulli_under_asymptotic": registered_look([PURCHASE], bernoulli(), **asym),
        "cell_alpha_above_plan": registered_look(
            [PURCHASE], bernoulli(cell("purchase", alpha=Fraction(1, 10)))
        ),
        "cell_alpha_below_plan": registered_look(
            [PURCHASE], bernoulli(cell("purchase", alpha=Fraction(1, 100)))
        ),
        "cell_alpha_equals_wider_plan": registered_look(
            [PURCHASE],
            bernoulli(cell("purchase", alpha=Fraction(1, 10))),
            plan_options={"alpha": 0.1},
        ),
        "cell_alternative_differs": registered_look(
            [PURCHASE], bernoulli(cell("purchase", alternative="greater"))
        ),
        "cell_alternative_matches": registered_look(
            [PURCHASE],
            bernoulli(cell("purchase", alternative="greater")),
            plan_options={"alternative": "greater"},
        ),
        "cell_null_differs": registered_look(
            [PURCHASE], bernoulli(cell("purchase", null_lift=Fraction(1, 10)))
        ),
        "primary_cell_in_family": registered_look(
            [PURCHASE], bernoulli(cell("purchase", family=True))
        ),
        "secondary_cell_outside_family": registered_look(
            [PURCHASE], bernoulli(), plan_options={"primary": None, "secondaries": ("purchase",)}
        ),
        "secondary_cell_in_family": registered_look(
            [PURCHASE],
            bernoulli(cell("purchase", family=True)),
            plan_options={"primary": None, "secondaries": ("purchase",)},
            reading={"snapshot": "whole"},
        ),
        "registration_q_differs_exact": registered_look(
            [PURCHASE],
            bernoulli(cell("purchase", family=True), q=Fraction(1, 5)),
            plan_options={"primary": None, "secondaries": ("purchase",)},
        ),
        "registration_q_differs_explicit_plan_q": registered_look(
            [PURCHASE],
            bernoulli(cell("purchase", family=True), q=Fraction(1, 5)),
            plan_options={"primary": None, "secondaries": ("purchase",), "q": 0.1},
        ),
        "registration_q_differs_asymptotic": registered_look(
            [REVENUE], scalar(q=Fraction(1, 5)), **asym
        ),
        "registration_q_matches_asymptotic": registered_look(
            [REVENUE], scalar(q=Fraction(1, 5)), **asym, plan_options={"q": 0.2}
        ),
        "control_differs": registered_look([PURCHASE], bernoulli(control_group="holdout")),
        "treatment_arm_differs": registered_look(
            [PURCHASE], bernoulli(cell("purchase", group_id="variant_b"))
        ),
        "treatment_probability_differs": registered_look(
            [REVENUE], scalar(model={"treatment_probability": Fraction(1, 3)}), **asym
        ),
        "metric_not_registered": registered_look(
            [PURCHASE, MetricSpec(name="clicked", type="conversion")],
            lambda: frame_registration(
                [PURCHASE, MetricSpec(name="clicked", type="conversion")],
                [bernoulli_model("purchase")],
                [cell("purchase")],
            ),
            plan_options={"primary": ("purchase", "clicked"), "alpha": 0.1},
        ),
        "registered_metric_not_in_frame": registered_look(
            [PURCHASE],
            lambda: frame_registration(
                [PURCHASE],
                [bernoulli_model("purchase"), bernoulli_model("clicked")],
                [cell("purchase"), cell("clicked")],
            ),
        ),
        "scalar_law_on_ratio_metric": registered_look(
            [PER_VISIT],
            lambda: frame_registration(
                [PER_VISIT], [mean_model("revenue_per_visit")], [cell("revenue_per_visit")]
            ),
            **asym,
        ),
        "ratio_law_on_mean_metric": registered_look(
            [REVENUE],
            scalar(model={"law": "ratio_mean", "positive_population_denominators": True}),
            **asym,
        ),
        "ratio_law_on_ratio_metric": registered_look(
            [PER_VISIT],
            lambda: frame_registration(
                [PER_VISIT],
                [
                    mean_model(
                        "revenue_per_visit", law="ratio_mean", positive_population_denominators=True
                    )
                ],
                [cell("revenue_per_visit")],
            ),
            **asym,
        ),
        "bernoulli_law_on_mean_metric": registered_look(
            [REVENUE],
            lambda: frame_registration([REVENUE], [bernoulli_model("revenue")], [cell("revenue")]),
        ),
        "adjusted_law_without_cuped_method": registered_look(
            [REVENUE], scalar(model={"law": "adjusted_mean"}), **asym
        ),
        "adjusted_law_with_cuped_method": registered_look(
            [ADJUSTED],
            lambda: frame_registration(
                [ADJUSTED], [mean_model("revenue", law="adjusted_mean")], [cell("revenue")]
            ),
            **asym,
        ),
        "scalar_law_with_cuped_method": registered_look(
            [ADJUSTED],
            lambda: frame_registration([ADJUSTED], [mean_model("revenue")], [cell("revenue")]),
            **asym,
        ),
        "predeclared_adjustment_registered": registered_look(
            [ADJUSTED],
            lambda: frame_registration(
                [ADJUSTED],
                [
                    mean_model(
                        "revenue",
                        adjustment=PredeclaredAdjustment(coefficient=Fraction(1, 2), center=4),
                    )
                ],
                [cell("revenue")],
            ),
            **asym,
        ),
        "gaussian_law": registered_look(
            [REVENUE],
            lambda: frame_registration(
                [REVENUE],
                [
                    bernoulli_model(
                        "revenue",
                        law="gaussian",
                        control_prior=PredictivePrior(
                            kind="nig", kappa=1, nu=2, mean=(0,), scale=((2,),)
                        ),
                        treatment_prior=PredictivePrior(
                            kind="nig", kappa=1, nu=2, mean=(0,), scale=((2,),)
                        ),
                    )
                ],
                [cell("revenue")],
            ),
        ),
        "uptake_model_on_randomized": registered_look(
            [PURCHASE],
            lambda: frame_registration(
                [PURCHASE],
                [bernoulli_model("purchase"), bernoulli_model("uptake", observable="uptake")],
                [cell("purchase"), cell("uptake", estimand="compliance")],
            ),
        ),
        "skip_policy": registered_look(
            [MetricSpec(name="revenue", missing="skip")],
            lambda: frame_registration(
                [MetricSpec(name="revenue", missing="skip")],
                [mean_model("revenue")],
                [cell("revenue")],
            ),
            **asym,
        ),
        "percentile_winsorization": registered_look(
            [MetricSpec(name="revenue", winsorization=Winsorization(upper_percentile=0.9))],
            lambda: frame_registration(
                [MetricSpec(name="revenue", winsorization=Winsorization(upper_percentile=0.9))],
                [mean_model("revenue")],
                [cell("revenue")],
            ),
            **asym,
        ),
        "clustered": registered_look([PURCHASE], bernoulli(), cluster="country"),
        "blocked_scheme": registered_look(
            [PURCHASE],
            bernoulli(),
            design=Randomized(
                control_group="control", allocation=HALF, allocation_scheme="blocked"
            ),
        ),
    }


@call("registered.segments_and_arms", "Hand-written rosters: segments, several arms, compliance")
def _registered_rosters() -> Any:
    countries = ("US", "CA", "GB")

    def segmented(spec: MetricSpec, model: Any, **cells: Any) -> Callable[[], Any]:
        return lambda: frame_registration(
            [spec],
            [model],
            [cell(spec.name, segment=(("country", level),), **cells) for level in countries],
        )

    views = {"views": [BY_COUNTRY]}
    three = summary_rows(cohort(40, arms=THREE_ARMS), "purchase", "clicked", "revenue")
    two_arm_cells = [
        cell("purchase", group_id=arm, alpha=Fraction(1, 40))
        for arm in ("treatment", "treatment_b")
    ]
    compliance_models = [
        bernoulli_model("purchase"),
        bernoulli_model("uptake", observable="uptake"),
    ]
    return {
        "exact_bh_family": registered_look(
            [PURCHASE], segmented(PURCHASE, bernoulli_model("purchase"), family=True), reading=views
        ),
        "exact_family_read_uncorrected": registered_look(
            [PURCHASE],
            segmented(PURCHASE, bernoulli_model("purchase"), family=True),
            plan_options={"view_multiplicity": MultiplicitySpec(correction="none")},
            reading=views,
        ),
        "exact_uncorrected_cells": registered_look(
            [PURCHASE],
            segmented(PURCHASE, bernoulli_model("purchase")),
            plan_options={"view_multiplicity": MultiplicitySpec(correction="none")},
            reading=views,
        ),
        "exact_uncorrected_cells_read_corrected": registered_look(
            [PURCHASE], segmented(PURCHASE, bernoulli_model("purchase")), reading=views
        ),
        "asymptotic_bonferroni_family": registered_look(
            [REVENUE],
            segmented(REVENUE, mean_model("revenue"), family=True, alpha=Fraction(1, 60)),
            kind="asymptotic_mean",
            plan_options={"view_multiplicity": MultiplicitySpec(correction="bonferroni")},
            reading=views,
        ),
        "asymptotic_segment_alpha_too_wide": registered_look(
            [REVENUE],
            segmented(REVENUE, mean_model("revenue"), family=True, alpha=Fraction(1, 30)),
            kind="asymptotic_mean",
            plan_options={"view_multiplicity": MultiplicitySpec(correction="bonferroni")},
            reading=views,
        ),
        "segmented_read_whole_window": registered_look(
            [PURCHASE], segmented(PURCHASE, bernoulli_model("purchase"), family=True)
        ),
        "two_treatment_arms": frame_look(
            lambda: summary(
                three,
                [PURCHASE],
                plan(
                    "purchase",
                    exact(
                        registration=frame_registration(
                            [PURCHASE], [bernoulli_model("purchase")], two_arm_cells, design=THIRDS
                        )
                    ),
                ),
                design=THIRDS,
            ),
            snapshot="carried",
        ),
        "one_of_two_treatment_arms": frame_look(
            lambda: summary(
                three,
                [PURCHASE],
                plan(
                    "purchase",
                    exact(
                        registration=frame_registration(
                            [PURCHASE],
                            [bernoulli_model("purchase")],
                            two_arm_cells[:1],
                            design=THIRDS,
                        )
                    ),
                ),
                design=THIRDS,
            ),
            snapshot="carried",
        ),
        "compliance_cell": frame_look(
            lambda: summary(
                ROWS,
                [PURCHASE],
                AnalysisPlan(
                    primary="purchase",
                    compliance=uptake_policy(),
                    inference=exact(
                        registration=frame_registration(
                            [PURCHASE],
                            compliance_models,
                            [cell("purchase"), cell("uptake", estimand="compliance")],
                            design=encouraged(),
                            mapping=frame_observation_mapping(
                                unit="user_id",
                                group="variant",
                                uptake="clicked",
                                exposure_date="enrolled_on",
                            ),
                        )
                    ),
                ),
                design=encouraged(),
                uptake="clicked",
            ),
            estimands=("itt", "compliance"),
            snapshot="carried",
        ),
        "compliance_cell_alpha_above_policy": frame_look(
            lambda: summary(
                ROWS,
                [PURCHASE],
                AnalysisPlan(
                    primary="purchase",
                    compliance=uptake_policy(alpha=Fraction(1, 100)),
                    inference=exact(
                        registration=frame_registration(
                            [PURCHASE],
                            compliance_models,
                            [cell("purchase"), cell("uptake", estimand="compliance")],
                            design=encouraged(),
                            mapping=frame_observation_mapping(
                                unit="user_id",
                                group="variant",
                                uptake="clicked",
                                exposure_date="enrolled_on",
                            ),
                        )
                    ),
                ),
                design=encouraged(),
                uptake="clicked",
            ),
            estimands=("compliance",),
            snapshot=None,
        ),
    }


@call(
    "registered.panel_and_definitions",
    "Hand-written registrations on a panel and in a definitions file",
)
def _registered_other_sources() -> Any:
    from increment import load_definitions
    from increment.sequential_source import native_observation_mapping

    spec = windowed(PURCHASE)

    def panel_registered(window: int, **changes: Any) -> Any:
        return captured_look(
            lambda: panel(
                panel_rows(COHORT, "purchase"),
                [spec],
                plan(
                    "purchase",
                    exact(
                        registration=frame_registration(
                            [spec],
                            [bernoulli_model("purchase")],
                            [cell("purchase")],
                            mapping=PANEL_MAPPING,
                            reveal=reveal(window),
                            **changes,
                        )
                    ),
                ),
            ),
            as_of=AS_OF,
        )

    out: dict[str, Any] = {
        "panel_window_covered": panel_registered(2),
        "panel_window_longer_than_needed": panel_registered(14),
        "panel_window_too_short": panel_registered(1),
        "panel_summary_mapping": captured_look(
            lambda: panel(
                panel_rows(COHORT, "purchase"),
                [spec],
                plan(
                    "purchase",
                    exact(
                        registration=frame_registration(
                            [spec],
                            [bernoulli_model("purchase")],
                            [cell("purchase")],
                            reveal=reveal(2),
                        )
                    ),
                ),
            ),
            as_of=AS_OF,
        ),
    }
    with warehouse(event_rows(COHORT)) as (connection, folder):
        automatic = definition(
            {"primary": "purchase", "inference": {"kind": "always_valid"}}, ["purchase"]
        )
        path = folder / "automatic.yaml"
        path.write_text(yaml.safe_dump(automatic), encoding="utf-8")
        loaded = load_definitions(path)
        mapping = native_observation_mapping(loaded, loaded.experiments[0])
        out["native_mapping"] = norm(mapping)
        identity = sequential_definition_id(
            loaded.metrics,
            Randomized(control_group="control", allocation=HALF),
            source_mapping=mapping,
        )

        def native_registered(**changes: Any) -> Any:
            def bind() -> tuple[Any, Any]:
                registration = manual_registration(
                    **{
                        "source_id": "exp",
                        "definitions_id": identity,
                        "models": (bernoulli_model("purchase"),),
                        "roster": (cell("purchase"),),
                        "reveal": reveal(2),
                        **changes,
                    }
                )
                declared = {
                    "primary": "purchase",
                    "inference": {
                        "kind": "always_valid",
                        "registration": registration.model_dump(mode="json"),
                    },
                }
                return native(connection, folder, definition(declared, ["purchase"]))

            return captured_look(bind, as_of=AS_OF)

        out["definitions_bound"] = native_registered()
        out["definitions_other_identity"] = native_registered(definitions_id="hand-written")
        out["definitions_other_source"] = native_registered(source_id="checkout")
        out["definitions_window_too_short"] = native_registered(reveal=reveal(1))
        out["definitions_frame_identity"] = native_registered(
            definitions_id=frame_registration(
                [PURCHASE], [bernoulli_model("purchase")], [cell("purchase")]
            ).definitions_id
        )
    return out


# --------------------------------------------------------------------------------------
# Definitions files and the rational grammar of saved checkpoints
# --------------------------------------------------------------------------------------


@call("doc.yaml_inference", "Reference: inference written in a definitions file")
def _doc_yaml() -> Any:
    def go(
        declared_plan: Mapping[str, Any],
        metrics: Sequence[Any] = ("purchase",),
        reading: Mapping[str, Any] | None = None,
        **experiment: Any,
    ) -> Any:
        with warehouse(event_rows(COHORT)) as (connection, folder):
            return captured_look(
                lambda: native(
                    connection, folder, definition(declared_plan, metrics, **experiment)
                ),
                as_of=AS_OF,
                **{"snapshot": "carried", **dict(reading or {})},
            )

    exact_plan = {
        "primary": "purchase",
        "inference": {"kind": "always_valid", "baseline_rate": 0.03},
    }
    return {
        "always_valid_baseline_rate": go(exact_plan),
        "baseline_rate_as_text": go(
            {"primary": "purchase", "inference": {"kind": "always_valid", "baseline_rate": "0.03"}}
        ),
        "mean_under_always_valid": go(
            {"primary": "revenue", "inference": {"kind": "always_valid"}}, ["revenue"]
        ),
        "baseline_rate_under_asymptotic": go(
            {"primary": "revenue", "inference": {"kind": "asymptotic_mean", "baseline_rate": 0.03}},
            ["revenue"],
        ),
        "without_allocation": go(exact_plan, allocation=None),
        "allocation_scheme_blocked": go(exact_plan, allocation_scheme="blocked"),
        "allocation_scheme_independent": go(exact_plan, allocation_scheme="independent"),
        "compliance_policy": go(
            {
                "primary": "revenue",
                "inference": {"kind": "asymptotic_mean", "expected_decision_sample_size": 200},
                "compliance": {
                    "alpha": 0.05,
                    "alternative": "two-sided",
                    "null_lift": 0,
                    "family": False,
                },
            },
            ["revenue"],
            {"estimands": ("itt", "compliance")},
            design=NATIVE_ENCOURAGEMENT,
        ),
        "secondaries_and_guardrail": go(
            {
                "primary": "revenue",
                "secondaries": ["purchase"],
                "guardrails": [{"metric": "revenue_per_visit", "margin": 0.2}],
                "q": 0.2,
                "inference": {"kind": "asymptotic_mean", "expected_decision_sample_size": 200},
            },
            [
                "purchase",
                "revenue",
                {
                    "name": "revenue_per_visit",
                    "entity": "user_id",
                    "preferred_direction": "increase",
                    **NATIVE_METRICS["revenue_per_visit"],
                },
            ],
        ),
        "clustered": go(exact_plan, cluster="country", intervention_grain="cluster"),
    }


@call("wire.rational_grammar", "Rational spellings a saved snapshot accepts and refuses")
def _wire_rationals() -> Any:
    saved = capture(manual_registration(), binary(4)).model_dump_json()
    alpha = '"alpha":"1/20"'
    assert saved.count(alpha) == 1

    def spelled(text: str) -> Any:
        def read() -> Any:
            snapshot = snapshot_from_json(saved.replace(alpha, f'"alpha":{text}'))
            return {
                "alpha": norm(snapshot.registration.roster[0].alpha),
                "same_text": snapshot.model_dump_json() == saved,
            }

        return attempt(read)

    spellings = {
        "quotient": '"1/20"',
        "decimal": '"0.05"',
        "unreduced_quotient": '"2/40"',
        "padded_decimal": '"0.0500"',
        "leading_plus": '"+1/20"',
        "spaces": '" 1/20"',
        "inner_spaces": '"1 / 20"',
        "negative_denominator": '"1/-20"',
        "zero_denominator": '"1/0"',
        "scientific": '"5e-2"',
        "scientific_huge": '"1e5000000"',
        "percent": '"5%"',
        "fullwidth_digits": '"１/２０"',
        "empty": '""',
        "integer_literal_zero": "0",
        "integer_literal_one": "1",
        "float_literal": "0.05",
        "float_literal_scientific": "5e-2",
        "true_literal": "true",
        "null_literal": "null",
        "list_literal": "[1, 20]",
        "digits_4096": '"1/1' + "0" * 4095 + '"',
        "digits_4097": '"1/1' + "0" * 4096 + '"',
        "integer_literal_4097_digits": "1" + "0" * 4096,
        "nan_text": '"nan"',
        "infinity_text": '"inf"',
        "other_value": '"1/10"',
    }
    return {name: spelled(text) for name, text in spellings.items()} | {
        "declared_in_process": {
            name: attempt(lambda v=value: norm(cell("conversion", alpha=v).alpha))
            for name, value in {
                "fraction": Fraction(1, 20),
                "decimal": Decimal("0.05"),
                "float": 0.05,
                "float_tenth": 0.1,
                "text_decimal": "0.05",
                "integer_ratio_text": "1/20",
                "numpy_float": __import__("numpy").float64(0.05),
                "decimal_nan": Decimal("NaN"),
                "float_infinity": float("inf"),
                "huge_fraction": Fraction(1, 10**5000),
                "bytes": b"1/20",
            }.items()
        },
        "compliance_policy_float": attempt(lambda: norm(uptake_policy(alpha=0.05).alpha)),
        "compliance_policy_fraction": attempt(
            lambda: norm(uptake_policy(alpha=Fraction(1, 20)).alpha)
        ),
        "baseline_rate_float": attempt(lambda: norm(exact(baseline_rate=0.03).baseline_rate)),
        "baseline_rate_fraction": attempt(
            lambda: norm(exact(baseline_rate=Fraction(3, 100)).baseline_rate)
        ),
        "adjustment_float": attempt(
            lambda: norm(PredeclaredAdjustment(coefficient=0.1, center=0.5).coefficient)
        ),
    }


@call("wire.registration_round_trip", "Registrations and policies through JSON, pickle and copy")
def _wire_round_trip() -> Any:
    import copy
    import pickle

    exact_registration = manual_registration()
    scalar = mean_registration(
        models=(mean_model(law="ratio_mean", positive_population_denominators=True),),
        cells=(cell(family=True, alpha=Fraction(1, 40)),),
    )

    def trips(value: Any) -> Any:
        model = type(value)
        return {
            "json": attempt(lambda: model.model_validate_json(value.model_dump_json()) == value),
            "python": attempt(lambda: model.model_validate(value.model_dump()) == value),
            "json_mode": attempt(
                lambda: model.model_validate(value.model_dump(mode="json")) == value
            ),
            "pickle": attempt(lambda: pickle.loads(pickle.dumps(value)) == value),
            "deepcopy": attempt(lambda: copy.deepcopy(value) == value),
            "dump": attempt(lambda: value.model_dump(mode="json")),
        }

    def refusal_trips(thunk: Callable[[], Any]) -> Any:
        try:
            thunk()
        except Exception as error:
            copied, pickled = copy.deepcopy(error), pickle.loads(pickle.dumps(error))
            return {
                "raised": refusal(error),
                "deepcopy_same": raised(copied) == refusal(error),
                "pickle_same": raised(pickled) == refusal(error),
            }
        return "accepted"

    snapshot = capture(exact_registration, binary(8))
    return {
        "bernoulli_registration": trips(exact_registration),
        "ratio_registration": trips(scalar),
        "always_valid_policy": trips(AlwaysValid(registration=exact_registration)),
        "asymptotic_policy": trips(AsymptoticMean(registration=scalar)),
        "inference_spec": trips(exact(baseline_rate=0.03, segments=COUNTRIES)),
        "compliance_policy": trips(uptake_policy(family=True)),
        "adjustment": trips(PredeclaredAdjustment(coefficient=Fraction(1, 3), center=2)),
        "snapshot": {
            "json": attempt(lambda: snapshot_from_json(snapshot.model_dump_json()) == snapshot),
            "pickle": attempt(lambda: pickle.loads(pickle.dumps(snapshot)) == snapshot),
            "deepcopy": attempt(lambda: copy.deepcopy(snapshot) == snapshot),
        },
        "refusals": {
            "registration": refusal_trips(lambda: manual_registration(q=2)),
            "rewrite": refusal_trips(
                lambda: capture(exact_registration, binary(8)[::-1], previous=snapshot)
            ),
            "rational": refusal_trips(lambda: cell("conversion", alpha="1e-5")),
            "capture_required": refusal_trips(
                lambda: closing(revenue_panel(), lambda e, r: run(e, r))
            ),
            "freeze": refusal_trips(lambda: declare_sequential_freeze(snapshot, ["absent"])),
            "route": refusal_trips(
                lambda: summary(
                    ROWS,
                    [REVENUE],
                    plan("revenue", tuned()),
                    design=Randomized(
                        control_group="control", allocation=HALF, allocation_scheme="quota"
                    ),
                )
            ),
        },
    }


# --------------------------------------------------------------------------------------
# Advisories and assignment integrity under a registered plan
# --------------------------------------------------------------------------------------


@call("advisory.covariate_balance_and_integrity", "Covariate imbalance advisory; assignment checks")
def _advisory_balance() -> Any:
    imbalanced = [
        {**row, "pre": row["pre"] + (40.0 if row["variant"] == "treatment" else 0.0)}
        for row in ROWS
    ]
    lopsided = [row for i, row in enumerate(ROWS) if row["variant"] == "treatment" or i % 6 == 0]
    return {
        "balanced_covariate": mean_look(ROWS, lambda: ADJUSTED, reading={"snapshot": None}),
        "imbalanced_covariate": mean_look(imbalanced, lambda: ADJUSTED, reading={"snapshot": None}),
        "imbalanced_covariate_ratio": mean_look(
            imbalanced, lambda: ADJUSTED_RATIO, reading={"snapshot": None}
        ),
        "lopsided_enrolment": mean_look(lopsided),
        "lopsided_enrolment_exact": binary_look(lopsided),
        "lopsided_enrolment_undeclared_scheme": mean_look(
            lopsided, design=Randomized(control_group="control", allocation=HALF)
        ),
        "health_check": closing(
            summary(lopsided, [REVENUE], plan("revenue", tuned())),
            lambda experiment, reader: attempt(lambda: health_check(experiment, reader).checks),
        ),
    }


# --------------------------------------------------------------------------------------
# Directed cases: behaviours only one input reaches
# --------------------------------------------------------------------------------------


@call("directed.baseline_rate_tiny", "A baseline rate of 1e-12 binds, then the readout fails")
def _directed_baseline_tiny() -> Any:
    return summary_look([PURCHASE], lambda: plan("purchase", exact(baseline_rate=1e-12)))


# --------------------------------------------------------------------------------------
# More declarations, raw segmented families, saved results and day axes
# --------------------------------------------------------------------------------------


@call("manual.gaussian_priors", "NIG and NIW prior declarations: proper ones and each refusal")
def _manual_gaussian_priors() -> Any:
    def nig(**changes: Any) -> Any:
        return attempt(
            lambda: PredictivePrior(
                **{"kind": "nig", "kappa": 1, "nu": 2, "mean": (0,), "scale": ((2,),), **changes}
            )
        )

    def niw(**changes: Any) -> Any:
        base = {"kind": "niw", "kappa": 1, "nu": 4, "mean": (0, 1), "scale": ((2, 0), (0, 2))}
        return attempt(lambda: PredictivePrior(**{**base, **changes}))

    return {
        "nig": nig(),
        "niw": niw(),
        "nig_with_beta_fields": nig(a=1, b=1),
        "nig_zero_kappa": nig(kappa=0),
        "nig_nu_too_small": nig(nu=0),
        "nig_missing_nu": nig(nu=None),
        "nig_two_means": nig(mean=(0, 1)),
        "nig_zero_scale": nig(scale=((0,),)),
        "niw_nu_too_small": niw(nu=1),
        "niw_scalar_scale": niw(scale=((2,),)),
        "niw_asymmetric": niw(scale=((2, 1), (0, 2))),
        "niw_not_positive_definite": niw(scale=((1, 2), (2, 1))),
        "unknown_kind": attempt(lambda: PredictivePrior(kind="gamma", a=1, b=1)),
        "uptake_gaussian_model": attempt(
            lambda: bernoulli_model(
                law="gaussian",
                observable="uptake",
                control_prior=PredictivePrior(kind="nig", kappa=1, nu=2, mean=(0,), scale=((2,),)),
                treatment_prior=PredictivePrior(
                    kind="nig", kappa=1, nu=2, mean=(0,), scale=((2,),)
                ),
            )
        ),
        "compliance_cell_on_scalar_model": attempt(
            lambda: mean_registration(cells=(cell(estimand="compliance"),))
        ),
    }


def segment_records(
    control: Sequence[Any], treatment: Sequence[Any], levels: Sequence[str], **options: Any
) -> list[dict[str, Any]]:
    """Raw records split over segment levels by position."""
    out = []
    size = len(control) // len(levels)
    for index, level in enumerate(levels):
        part = slice(index * size, (index + 1) * size)
        out.extend(
            unit_records(
                control[part],
                treatment[part],
                offset=index * size,
                segments={"country": level},
                **options,
            )
        )
    return out


@call("manual.segmented_records", "Raw records with a segmented roster: families, labels, freezes")
def _manual_segmented() -> Any:
    levels = ("CA", "GB", "US")

    def segmented(metric: str = "conversion", **changes: Any) -> tuple[Any, ...]:
        return tuple(cell(metric, segment=(("country", level),), **changes) for level in levels)

    exact_family = lambda **o: manual_registration(roster=segmented(family=True), **o)  # noqa: E731
    records = segment_records(BINARY_C[:90], BINARY_T[:90], levels)
    mean_records = segment_records(MEAN_C[:90], MEAN_T[:90], levels, metric="outcome")
    untagged = binary(30)
    out: dict[str, Any] = {
        "exact_e_bh_family": estimated(exact_family, records, evidence=True),
        "exact_separate_cells": estimated(lambda: manual_registration(roster=segmented()), records),
        "exact_family_q_wide": estimated(lambda: exact_family(q=Fraction(1, 2)), records),
        "asymptotic_bonferroni_family": estimated(
            lambda: mean_registration(
                cells=segmented("outcome", family=True, alpha=Fraction(1, 30))
            ),
            mean_records,
            policy=AsymptoticMean,
            evidence=True,
        ),
        "asymptotic_mixed_family_and_whole": estimated(
            lambda: mean_registration(
                models=(mean_model(), mean_model("other")),
                cells=(
                    *segmented("outcome", family=True, alpha=Fraction(1, 60)),
                    cell("other", family=True, alpha=Fraction(1, 60)),
                ),
            ),
            [
                {**r, "values": {**r["values"], "other": r["values"]["outcome"]}}
                for r in mean_records
            ],
            policy=AsymptoticMean,
        ),
        "one_level_absent": estimated(
            exact_family, [r for r in records if r["segments"]["country"] != "GB"]
        ),
        "undeclared_level": estimated(
            exact_family,
            [*records, *unit_records([0, 1], [1, 1], offset=500, segments={"country": "FR"})],
        ),
        "record_without_dimension": estimated(
            exact_family, [*records, *[{**r, "unit_id": "9" + r["unit_id"]} for r in untagged[:2]]]
        ),
        "label_not_text": estimated(
            exact_family,
            [{**r, "segments": {"country": 3}} if i == 0 else r for i, r in enumerate(records)],
        ),
        "extra_dimension": estimated(
            exact_family,
            [{**r, "segments": {**r["segments"], "plan": "pro"}} for r in records],
        ),
        "segments_on_unsegmented_roster": estimated(manual_registration, records),
    }
    registration = exact_family()
    snapshot = capture(registration, records)
    stopped = declare_sequential_freeze(snapshot, ["conversion"])
    more = segment_records(BINARY_C[90:120], BINARY_T[90:120], levels)
    more = [{**r, "unit_id": "9" + r["unit_id"]} for r in more]
    later = capture(registration, more, previous=stopped, append=True)
    out["freeze_every_segment"] = {
        "frozen": carried(stopped),
        "later": carried(later),
        "decision": attempt(
            lambda: computation(later, AlwaysValid(registration=registration), evidence=False)
        ),
    }
    return out


@call("wire.limits_cursors_and_export", "Digit limits, reveal-cursor kinds and the export ceiling")
def _wire_limits() -> Any:
    registration = manual_registration()
    records = binary(4)

    def cursor_round_trip(value: Any) -> Any:
        def trip() -> Any:
            snapshot = capture(registration, records, reveal_cursor=value)
            again = snapshot_from_json(snapshot.model_dump_json())
            return {
                "cursor": norm(again.reveal_cursor),
                "equal": again == snapshot,
                "saved": norm(json.loads(snapshot.model_dump_json())["reveal_cursor"]),
            }

        return attempt(trip)

    def declared(value: Any) -> Any:
        def build() -> Any:
            made = cell("conversion", null_lift=value)
            dumped = attempt(lambda: len(made.model_dump_json()))
            return {"digits": len(str(made.null_lift.denominator)), "dump": dumped}

        return attempt(build)

    return {
        "cursors": {
            "none": cursor_round_trip(None),
            "date": cursor_round_trip(day(3)),
            "datetime": cursor_round_trip(datetime(2025, 1, 3, 12, 30)),
            "aware_datetime": cursor_round_trip(datetime(2025, 1, 3, 12, 30, tzinfo=UTC)),
            "label": cursor_round_trip("d3"),
            "integer": cursor_round_trip(3),
            "float": cursor_round_trip(3.5),
            "boolean": cursor_round_trip(True),
            "list": cursor_round_trip([3]),
        },
        "declared": {
            "integer_text_4096_digits": declared("1" + "0" * 4095),
            "integer_text_4097_digits": declared("1" + "0" * 4096),
            "decimal_text_4096_digits": declared("0." + "0" * 4094 + "1"),
            "decimal_text_4097_digits": declared("0." + "0" * 4096 + "1"),
            "quotient_reducing_below_the_limit": declared("1" + "0" * 4096 + "/1" + "0" * 4096),
            "fraction_4096_digits": declared(Fraction(1, 10**4095)),
            "fraction_4200_digits": declared(Fraction(1, 10**4199)),
            "fraction_5000_digits": declared(Fraction(1, 10**4999)),
            "decimal_tiny": declared(Decimal("1e-4200")),
            "float_smallest": declared(5e-324),
            "float_largest": declared(1.7976931348623157e308),
        },
    }


@call("wire.saved_results", "A sequential row saved as JSON: replayed, and refused once edited")
def _wire_saved_results() -> Any:
    def rows(spec: MetricSpec, inference: InferenceSpec, **plan_options: Any) -> Any:
        experiment, reader = summary(ROWS, [spec], plan(spec.name, inference, **plan_options))
        with reader:
            return run(experiment, reader).readout()

    def trips(estimates: Any) -> Any:
        row = estimates[0]
        text = row.model_dump_json()
        model = type(row)

        def edited(old: str, new: str) -> Any:
            def read() -> Any:
                assert old in text, old
                return model.model_validate_json(text.replace(old, new, 1)) == row

            return attempt(read)

        saved = json.loads(text)
        result = saved["sequential_result"]
        return {
            "keys": sorted(saved),
            "result_keys": sorted(result),
            "round_trip_equal": attempt(lambda: model.model_validate_json(text) == row),
            "collection_json_rows": attempt(lambda: len(json.loads(estimates.model_dump_json()))),
            "decision_alpha_widened": edited(
                f'"decision_alpha":"{result["decision_alpha"]}"', '"decision_alpha":"1/2"'
            ),
            "alpha_ceiling_narrowed": edited(
                f'"alpha_ceiling":"{result["alpha_ceiling"]}"', '"alpha_ceiling":"1/1000"'
            ),
            "count_changed": edited('"n":60', '"n":61'),
            "status_frozen": edited('"status":"current"', '"status":"frozen"'),
            "table_row": attempt(lambda: increment.tables.estimates_to_readout(list(estimates))),
            "p_value": attempt(row.p_value),
            "rejection_side": attempt(row.rejection_side),
            "chance_to_beat": attempt(row.chance_to_beat),
            "require_lift": attempt(row.require_lift),
            "require_exact": attempt(lambda: row.require_exact_sequential_result().log_e),
        }

    def bounds_edit(estimates: Any, path: Sequence[Any], value: Any) -> Any:
        row = estimates[0]

        def read() -> Any:
            saved = json.loads(row.model_dump_json())
            target = saved["sequential_result"]
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            return type(row).model_validate_json(json.dumps(saved)) == row

        return attempt(read)

    exact_rows = rows(PURCHASE, exact())
    mean_rows = rows(REVENUE, tuned())
    ratio_rows = rows(PER_VISIT, tuned())
    return {
        "exact": trips(exact_rows)
        | {
            "lower_bound_moved": bounds_edit(exact_rows, ("bounds", "lower"), "1/1000"),
            "certificate_status": bounds_edit(exact_rows, ("certificate", "status"), "infinite"),
        },
        "asymptotic": trips(mean_rows)
        | {
            "component_moved": bounds_edit(
                mean_rows, ("bounds", "components"), [{"lower": "1/2", "upper": "2"}]
            ),
            "k_changed": bounds_edit(mean_rows, ("bounds", "k"), "9"),
            "made_unavailable": bounds_edit(mean_rows, ("bounds", "available"), False),
        },
        "ratio": trips(ratio_rows),
    }


def day_axis_panel(kind: str, backend: str = "polars") -> tuple[Any, Any]:
    """The revenue panel with its day and exposure columns as one kind of day label."""
    label: dict[str, Callable[[date], Any]] = {
        "date": lambda d: d,
        "datetime": lambda d: datetime(d.year, d.month, d.day),
        "integer": lambda d: (d - day(1)).days,
        "iso_text": lambda d: d.isoformat(),
        "day_labels": lambda d: f"d{(d - day(1)).days}",
        "float": lambda d: float((d - day(1)).days),
    }
    rows = [
        {**r, "ds": label[kind](r["ds"]), "enrolled_on": label[kind](r["enrolled_on"])}
        for r in panel_rows(COHORT, "revenue")
    ]
    return panel(rows, [windowed(REVENUE)], plan("revenue", tuned()), backend=backend)


@call("state.panel_day_axes", "Panel day columns as dates, datetimes, numbers and labels")
def _state_panel_day_axes() -> Any:
    horizons: dict[str, tuple[Any, Any, Any]] = {
        "date": (day(3), day(5), day(2)),
        "datetime": (datetime(2025, 1, 3), datetime(2025, 1, 5), datetime(2025, 1, 2)),
        "integer": (2, 4, 1),
        "iso_text": ("2025-01-03", "2025-01-05", "2025-01-02"),
        "day_labels": ("d2", "d4", "d1"),
        "float": (2.0, 4.0, 1.0),
    }
    out: dict[str, Any] = {
        kind: horizon_looks(lambda k=kind: day_axis_panel(k), looks)
        for kind, looks in horizons.items()
    }
    out["pandas_datetime"] = horizon_looks(
        lambda: day_axis_panel("datetime", "pandas"), horizons["datetime"][:2], backend="pandas"
    )
    out["pandas_day_labels"] = horizon_looks(
        lambda: day_axis_panel("day_labels", "pandas"), horizons["day_labels"][:2], backend="pandas"
    )
    out["label_horizon_unknown"] = horizon_looks(
        lambda: day_axis_panel("day_labels"), ("d99", "week1")
    )
    out["date_horizon_on_integer_axis"] = horizon_looks(
        lambda: day_axis_panel("integer"), (day(3),)
    )
    return out


@call("state.same_prefix_other_counts", "Same revealed units, more enrolled: linked, not rewritten")
def _state_same_prefix() -> Any:
    late = [
        {**unit, "unit": f"late-{i}", "exposed": START + timedelta(days=6, hours=9), "day": 6}
        for i, unit in enumerate(COHORT[:3])
    ]
    out: dict[str, Any] = {}
    experiment, reader = revenue_panel()
    with reader:
        parent = capture_sequential(experiment, reader, finalized=True, as_of=day(6))
        out["parent"] = carried(parent)
    experiment, reader = revenue_panel()
    with reader:
        capture_sequential(experiment, reader, finalized=True, as_of=day(7))
        out["later_cursor_linked"] = attempt(
            lambda: carried(sequential_snapshot(experiment, reader, previous=parent))
        )
    experiment, reader = panel(
        panel_rows([*COHORT, *late], *PANEL_COLUMNS), [windowed(REVENUE)], plan("revenue", tuned())
    )
    with reader:
        out["more_enrolled_same_prefix"] = attempt(
            lambda: carried(
                capture_sequential(
                    experiment, reader, finalized=True, as_of=day(7), previous=parent
                )
            )
        )
        out.update(look(experiment, reader, snapshot=None))
        out["then_they_mature"] = attempt(
            lambda: carried(capture_sequential(experiment, reader, finalized=True, as_of=day(8)))
        )
    experiment, reader = panel(
        [
            {**row, "variant": None} if row["user_id"] == COHORT[5]["unit"] else row
            for row in panel_rows(COHORT, *PANEL_COLUMNS)
        ],
        [windowed(REVENUE)],
        plan("revenue", tuned()),
        on_unassigned="exclude",
    )
    with reader:
        out["unassigned_unit_excluded"] = attempt(
            lambda: carried(capture_sequential(experiment, reader, finalized=True, as_of=day(7)))
        )
        out["unassigned_unit_excluded_run"] = look(experiment, reader, snapshot=None)
    return out


@call("state.triggered_looks", "A triggered chain look by look; committing or dropping it later")
def _state_triggered_looks() -> Any:
    declared = {"primary": "revenue", "inference": native_inference(tuned())}
    horizons = [day(2), day(3), day(4), day(9)]
    views = [View.overall(), TRIGGERED]
    out: dict[str, Any] = {}
    with warehouse(event_rows(COHORT)) as (connection, folder):
        with_trigger = lambda: native(  # noqa: E731
            connection,
            folder,
            trigger_definition(declared, ["revenue"]),
            source_snapshot_evidence=evidence(),
        )
        without_trigger = lambda: native_revenue(connection, folder)  # noqa: E731
        out["looks"] = horizon_looks(with_trigger, horizons, views=views)
        out["freeze_at_second_look"] = horizon_looks(
            with_trigger, horizons, freeze={1: ["revenue"]}, views=views
        )
        experiment, reader = with_trigger()
        with reader:
            committed = capture_sequential(experiment, reader, finalized=True, as_of=day(3))
        experiment, reader = without_trigger()
        with reader:
            assigned_only = capture_sequential(experiment, reader, finalized=True, as_of=day(3))
        out["same_assigned_identity"] = {
            "registration_id": committed.registration_id == assigned_only.registration_id,
            "prefix_id": committed.prefix_id == assigned_only.prefix_id,
        }
        out["attach_chain_to_assigned_only_parent"] = captured_look(
            with_trigger,
            as_of=day(4),
            capture_options={"previous": through_json(assigned_only)},
            views=views,
        )
        out["drop_committed_chain"] = captured_look(
            without_trigger, as_of=day(4), capture_options={"previous": through_json(committed)}
        )
        stripped = json.loads(committed.model_dump_json())
        stripped["triggered"] = None
        out["parent_file_without_its_chain"] = attempt(
            lambda: carried(snapshot_from_json(json.dumps(stripped)))
        )
    return out


@call("state.legacy_asymptotic_family", "A stored asymptotic family without its e-BH record")
def _state_legacy_family() -> Any:
    experiment, reader = summary(
        enrolled_by(1),
        [REVENUE, PURCHASE],
        AnalysisPlan(secondaries=("revenue", "purchase"), inference=tuned()),
    )
    with reader:
        saved = sequential_snapshot(experiment, reader).model_dump_json()
    assert '"asymptotic_family":"e_bh"' in saved

    def without(text: str) -> str:
        return text.replace('"asymptotic_family":"e_bh",', "").replace(
            ',"asymptotic_family":"e_bh"', ""
        )

    return {
        "current": attempt(lambda: carried(snapshot_from_json(saved))),
        "record_removed": attempt(lambda: carried(snapshot_from_json(without(saved)))),
        "record_changed": attempt(
            lambda: carried(snapshot_from_json(saved.replace('"e_bh"', '"bonferroni"')))
        ),
        "registration_without_record": attempt(
            lambda: (
                SequentialRegistration.model_validate(
                    {
                        k: v
                        for k, v in json.loads(saved)["registration"].items()
                        if k != "asymptotic_family"
                    }
                ).asymptotic_family
            )
        ),
    }


@call("state.refuse_edited_chain", "Edited records, states, ancestors and freezes of a saved chain")
def _state_refuse_edited_chain() -> Any:
    registration = manual_registration()
    first = capture(registration, binary(8))
    second = capture(registration, binary(16), previous=first)
    stopped = declare_sequential_freeze(second, ["conversion"])
    third = capture(registration, binary(24), previous=stopped)
    saved = third.model_dump_json()
    payload = json.loads(saved)

    def edit(change: Callable[[dict[str, Any]], None]) -> Any:
        return attempt(lambda: carried(snapshot_from_json(_edit_json(saved, change))))

    def state(index: int, **changes: Any) -> Callable[[dict[str, Any]], None]:
        return lambda p: p["states"][index].update(changes)

    return {
        "shape": {
            "ancestors": len(payload["ancestors"]),
            "frozen": len(payload["frozen"]),
            "state_keys": sorted(payload["states"][0]),
            "frozen_keys": sorted(payload["frozen"][0]),
            "ancestor_keys": sorted(payload["ancestors"][0]),
        },
        "unedited": edit(lambda p: None),
        "record_duplicated": edit(lambda p: p["records"].append(p["records"][0])),
        "state_duplicated": edit(lambda p: p["states"].append(p["states"][0])),
        "state_removed": edit(lambda p: p["states"].pop()),
        "bernoulli_state_with_mean": edit(state(0, mean=["1/2"])),
        "bernoulli_state_without_successes": edit(state(0, successes=None)),
        "state_successes_above_count": edit(state(0, successes=99)),
        "state_negative_count": edit(state(0, n=-1)),
        "state_law_changed": edit(state(0, law="scalar_mean")),
        "state_group_unknown": edit(state(0, group_id="holdout")),
        "state_segment_added": edit(state(0, segment=[["country", "US"]])),
        "ancestors_reversed": edit(lambda p: p["ancestors"].reverse()),
        "ancestor_duplicated": edit(lambda p: p["ancestors"].append(p["ancestors"][-1])),
        "ancestor_beyond_prefix": edit(lambda p: p["ancestors"][-1].update(n_records=99)),
        "ancestor_removed": edit(lambda p: p["ancestors"].pop(0)),
        "frozen_duplicated": edit(lambda p: p["frozen"].append(p["frozen"][0])),
        "frozen_at_other_look": edit(lambda p: p["frozen"][0].update(revealed_units=8)),
        "frozen_counts_changed": edit(lambda p: p["frozen"][0]["control"].update(n=3)),
        "frozen_same_arm_twice": edit(
            lambda p: p["frozen"][0].update(treatment=p["frozen"][0]["control"])
        ),
        "frozen_cell_alpha": edit(lambda p: p["frozen"][0]["cell"].update(alpha="1/2")),
        "frozen_version": edit(lambda p: p["frozen"][0].update(version=1)),
        "frozen_registration": edit(lambda p: p["frozen"][0].update(registration_id="0" * 64)),
        "frozen_removed_then_continued": attempt(
            lambda: carried(
                capture(
                    registration,
                    binary(30),
                    previous=snapshot_from_json(saved),
                )
            )
        ),
        "assignment_counts_below_revealed": attempt(
            lambda: carried(
                capture(registration, binary(8), assignment_counts={"control": 1, "treatment": 1})
            )
        ),
        "assignment_counts_negative": attempt(
            lambda: carried(
                capture(registration, binary(8), assignment_counts={"control": -1, "treatment": 9})
            )
        ),
        "capture_without_registration": attempt(
            lambda: capture_sequential_snapshot(
                None,  # type: ignore[arg-type]
                binary(8),
                source_id="checkout-experiment",
                definitions_id="immutable-observation-definition-v1",
                finalized=True,
            )
        ),
    }


@call("state.moments_adoption", "Saved moments reopened under a declared registration")
def _state_moments_adoption() -> Any:
    def registration(**changes: Any) -> Any:
        return frame_registration(
            [PURCHASE], [bernoulli_model("purchase")], [cell("purchase", **changes)]
        )

    experiment, reader = summary(
        ROWS, [PURCHASE], plan("purchase", exact(registration=registration()))
    )
    with reader:
        rows = saved_moments(experiment, reader)

    def reopened(**binding: Any) -> Any:
        return frame_look(lambda: replayed(rows, [PURCHASE], **binding), snapshot="carried")

    return {
        "no_plan": reopened(),
        "same_registration": reopened(plan=plan("purchase", exact(registration=registration()))),
        "other_registration": reopened(
            plan=plan("purchase", exact(registration=registration(alpha=Fraction(1, 100))))
        ),
        "automatic_plan": reopened(plan=plan("purchase", exact())),
        "fixed_horizon_plan": reopened(plan=plan("purchase", None)),
        "other_experiment_id": reopened(experiment_id="other"),
        "with_design": reopened(design=DESIGN, control=None),
        "with_other_design": reopened(
            design=Randomized(
                control_group="control", allocation={"control": 0.4, "treatment": 0.6}
            ),
            control=None,
        ),
    }


@call("refuse.sources_without_a_plan", "Sequential workflows on sources that hold no registration")
def _refuse_no_plan() -> Any:
    def on(pair: tuple[Any, Any]) -> Any:
        return closing(
            pair,
            lambda experiment, reader: {
                "snapshot": attempt(lambda: carried(sequential_snapshot(experiment, reader))),
                "capture": attempt(
                    lambda: carried(capture_sequential(experiment, reader, finalized=True))
                ),
                "capture_at_horizon": attempt(
                    lambda: carried(
                        capture_sequential(experiment, reader, finalized=True, as_of=AS_OF)
                    )
                ),
                "export": attempt(lambda: len(saved_moments(experiment, reader))),
            },
        )

    out = {
        "summary_fixed_horizon": on(summary(ROWS, [REVENUE], plan("revenue", None))),
        "panel_fixed_horizon": on(
            panel(panel_rows(COHORT, "revenue"), [windowed(REVENUE)], plan("revenue", None))
        ),
    }
    with warehouse(event_rows(COHORT)) as (connection, folder):
        out["definitions_fixed_horizon"] = on(
            native(connection, folder, definition({"primary": "revenue"}, ["revenue"]))
        )
    return out


# --------------------------------------------------------------------------------------
# Directed cases: behaviours the calls above reach from one side only
# --------------------------------------------------------------------------------------


@call(
    "directed.one_sided_set_shapes",
    "One-sided asymptotic sets where the two-sided set is unbounded",
)
def _directed_one_sided_shapes() -> Any:
    def of(control: Sequence[Any], treatment: Sequence[Any], **cells: Any) -> Any:
        return mean_with(unit_records(control, treatment, metric="outcome"), **cells)

    varied = MEAN_T[:12]
    return {
        f"{side}_{name}{'_family' if family else ''}": of(c, t, alternative=side, family=family)
        for side in ("greater", "less")
        for family in (False, True)
        for name, c, t in (
            ("disconnected_at_five_pairs", MEAN_C[:5], MEAN_T[:5]),
            ("full_at_two_pairs", MEAN_C[:2], MEAN_T[:2]),
            ("control_mean_zero", [-1, 1] * 6, varied),
            ("control_mean_zero_treatment_negative", [-1, 1] * 6, [-v for v in varied]),
            ("control_mean_negative", [-1, -2] * 6, varied),
            ("harm", MEAN_T[:40], MEAN_C[:40]),
            ("benefit", MEAN_C[:40], MEAN_T[:40]),
        )
    }


@call("directed.point_beyond_binary64", "A relative point too large for a float keeps its set")
def _directed_point_overflow() -> Any:
    n = 12
    wiggle = [1 + jitter(i, 5) for i in range(n)]

    def of(control: Sequence[Any], treatment: Sequence[Any]) -> Any:
        return mean_with(unit_records(control, treatment, metric="outcome"))

    return {
        "huge_over_tiny": of(
            [Fraction(1, 10**320) * int(1000 * w) for w in wiggle], [10**300 * w for w in wiggle]
        ),
        "exact_integers_huge_ratio": of([1, 2] * 6, [10**400 + i for i in range(n)]),
        "tiny_over_huge": of(
            [10**300 * w for w in wiggle], [Fraction(1, 10**320) * int(1000 * w) for w in wiggle]
        ),
    }


@call(
    "directed.ratio_family_evidence",
    "Ratio and CUPED-ratio secondaries in one asymptotic e-BH family",
)
def _directed_ratio_family() -> Any:
    weak = [
        {**row, "visits": (1 if i % 2 else -1) * row["visits"] + 0.5} for i, row in enumerate(ROWS)
    ]
    family = lambda: AnalysisPlan(  # noqa: E731
        primary="purchase", secondaries=("revenue", "revenue_per_visit"), inference=tuned()
    )
    return {
        "ratio_secondary": summary_look(
            [PURCHASE, REVENUE, PER_VISIT], family, reading={"snapshot": "carried"}
        ),
        "adjusted_ratio_secondary": summary_look([PURCHASE, ADJUSTED, ADJUSTED_RATIO], family),
        "ratio_secondary_weak_denominator": summary_look(
            [PURCHASE, REVENUE, PER_VISIT], family, rows=weak
        ),
        "ratio_secondaries_one_sided": summary_look(
            [REVENUE, PER_VISIT],
            lambda: AnalysisPlan(
                secondaries=("revenue", "revenue_per_visit"), alternative="less", inference=tuned()
            ),
        ),
        "raw_ratio_family": estimated(
            lambda: mean_registration(
                models=(
                    mean_model(law="ratio_mean", positive_population_denominators=True),
                    mean_model("other"),
                ),
                cells=(cell(family=True), cell("other", family=True, alternative="greater")),
            ),
            [
                {
                    **r,
                    "values": {
                        "outcome": (r["values"]["outcome"], 2 + i % 3),
                        "other": 10 - r["values"]["outcome"],
                    },
                }
                for i, r in enumerate(means())
            ],
            policy=AsymptoticMean,
            evidence=True,
        ),
    }


@call("directed.cuped_sources", "CUPED covariates a source lacks, imputes or fixes before the data")
def _directed_cuped_sources() -> Any:
    fixed = PredeclaredAdjustment(coefficient=Fraction(1, 2), center=Fraction(4))
    cuped_plan = {
        "primary": {"metric": "revenue", **CUPED_PLAN_ENTRY},
        "inference": native_inference(tuned()),
    }
    predeclared_plan = {
        "primary": {"metric": "revenue", **CUPED_PLAN_ENTRY},
        "inference": {
            **native_inference(tuned()),
            "adjustments": {"revenue": {"coefficient": "1/2", "center": "4"}},
        },
    }
    holes = edited_rows(pre=None)

    def impute(policy: str) -> MetricSpec:
        return MetricSpec(
            name="revenue",
            decision_method=Method.cuped(
                covariates=CupedCovariate(name="pre", kind="continuous", missing=policy)
            ),
        )

    out: dict[str, Any] = {
        "summary_predeclared_null_covariate": {
            policy: frame_look(
                lambda p=policy: summary(
                    holes, [impute(p)], plan("revenue", tuned(adjustments={"revenue": fixed}))
                ),
                snapshot="carried",
            )
            for policy in ("impute", "zero", "refuse")
        },
        "summary_fitted_null_covariate_zero": frame_look(
            lambda: summary(holes, [impute("zero")], plan("revenue", tuned())), snapshot="carried"
        ),
    }
    with warehouse(event_rows(COHORT)) as (connection, folder):
        go = lambda declared, **experiment: captured_look(  # noqa: E731
            lambda: native(connection, folder, definition(declared, ["revenue"], **experiment)),
            as_of=AS_OF,
            snapshot="carried",
        )
        out["definitions_without_pre_period"] = go(cuped_plan)
        out["definitions_predeclared"] = go(predeclared_plan, n_pre_periods=7)
        out["definitions_predeclared_without_pre_period"] = go(predeclared_plan)
        out["definitions_pre_period_without_cuped"] = go(
            {"primary": "revenue", "inference": native_inference(tuned())}, n_pre_periods=7
        )
    return out


@call("directed.panel_fixed_clip", "Lower and upper fixed clips applied on a panel capture")
def _directed_panel_clip() -> Any:
    def go(**thresholds: Any) -> Any:
        return captured_look(
            lambda: panel(
                panel_rows(COHORT, "revenue"),
                [
                    MetricSpec(
                        name="revenue", window_days=2, winsorization=Winsorization(**thresholds)
                    )
                ],
                plan("revenue", tuned()),
            ),
            as_of=AS_OF,
        )

    return {
        "lower": go(lower_value=5.0),
        "upper": go(upper_value=8.0),
        "both": go(lower_value=5.0, upper_value=8.0),
        "summary_both": summary_look(
            [
                MetricSpec(
                    name="revenue", winsorization=Winsorization(lower_value=5.0, upper_value=8.0)
                )
            ],
            lambda: plan("revenue", tuned()),
            reading={"snapshot": "carried"},
        ),
    }


@call("option.compliance_policy", "Uptake policy alpha, direction, null and family membership")
def _option_compliance_policy() -> Any:
    def go(metrics: Sequence[MetricSpec] = (REVENUE,), **policy: Any) -> Any:
        return summary_look(
            list(metrics),
            lambda: AnalysisPlan(
                primary=metrics[0].name if metrics else None,
                inference=tuned() if metrics else exact(),
                compliance=uptake_policy(**policy),
            ),
            design=encouraged(),
            uptake="clicked",
            reading={"estimands": ("compliance",)},
        )

    return {
        "default": go(),
        "alpha_1/10": go(alpha=Fraction(1, 10)),
        "alpha_1/1000": go(alpha=Fraction(1, 1000)),
        "alpha_999/1000": go(alpha=Fraction(999, 1000)),
        "alpha_float": go(alpha=0.05),
        "alpha_above_plan_alpha": go(alpha=Fraction(1, 2)),
        "greater": go(alternative="greater"),
        "less": go(alternative="less"),
        "null_lift_1/2": go(null_lift=Fraction(1, 2)),
        "null_lift_-1/2": go(null_lift=Fraction(-1, 2)),
        "null_lift_-1": go(null_lift=-1),
        "family_alone": go(family=True),
        "uptake_only_default": go(()),
        "uptake_only_family": go((), family=True),
        "uptake_only_baseline_rate": summary_look(
            [],
            lambda: AnalysisPlan(inference=exact(baseline_rate=0.3), compliance=uptake_policy()),
            design=encouraged(),
            uptake="clicked",
            reading={"estimands": ("compliance",)},
        ),
        "outcome_with_baseline_rate": summary_look(
            [PURCHASE],
            lambda: AnalysisPlan(
                primary="purchase", inference=exact(baseline_rate=0.3), compliance=uptake_policy()
            ),
            design=encouraged(),
            uptake="clicked",
            reading={"estimands": ("itt", "compliance"), "snapshot": "whole"},
        ),
        "three_arms": frame_look(
            lambda: summary(
                summary_rows(cohort(40, arms=THREE_ARMS), "purchase", "clicked"),
                [PURCHASE],
                AnalysisPlan(primary="purchase", inference=exact(), compliance=uptake_policy()),
                design=encouraged(
                    allocation={"control": 0.5, "treatment": 0.25, "treatment_b": 0.25}
                ),
                uptake="clicked",
            ),
            estimands=("itt", "compliance"),
            snapshot=None,
        ),
    }


@call("directed.declaration_edges", "Declarations refused for one reason each, not reached above")
def _directed_declaration_edges() -> Any:
    boolean_rows = [{**r, "variant": r["variant"] == "treatment"} for r in ROWS]
    booleans = Randomized(
        control_group="false",
        allocation={"false": 0.5, "true": 0.5},
        allocation_scheme="independent",
    )
    observational = Observational(
        control_group="control", adjustment=AdjustmentSet(covariates=("pre",))
    )
    scalar = lambda **o: frame_registration(  # noqa: E731
        [REVENUE], [mean_model("revenue")], [cell("revenue")], **o
    )
    return {
        "encouragement_without_allocation": summary_look(
            [REVENUE],
            lambda: AnalysisPlan(primary="revenue", inference=tuned(), compliance=uptake_policy()),
            design=encouraged(allocation=None),
            uptake="clicked",
        ),
        "encouragement_without_allocation_exact": summary_look(
            [PURCHASE],
            lambda: plan("purchase", exact()),
            design=encouraged(allocation=None),
            uptake="clicked",
        ),
        "outcome_named_uptake": frame_look(
            lambda: summary(
                [{**r, "uptake": r["purchase"]} for r in ROWS],
                [MetricSpec(name="uptake", type="conversion")],
                AnalysisPlan(primary="uptake", inference=exact(), compliance=uptake_policy()),
                design=encouraged(),
                uptake="clicked",
            ),
            estimands=("itt", "compliance"),
            snapshot=None,
        ),
        "registered_scalar_on_observational": registered_look(
            [REVENUE],
            lambda: scalar(design=observational),
            kind="asymptotic_mean",
            design=observational,
        ),
        "registered_scalar_other_arms": registered_look(
            [REVENUE],
            scalar,
            kind="asymptotic_mean",
            design=Randomized(
                control_group="control",
                allocation={"control": 0.5, "variant_b": 0.5},
                allocation_scheme="independent",
            ),
        ),
        "registered_python_boolean_control": frame_look(
            lambda: summary(
                boolean_rows,
                [REVENUE],
                plan(
                    "revenue",
                    asymptotic(
                        registration=frame_registration(
                            [REVENUE],
                            [mean_model("revenue")],
                            [cell("revenue", group_id="True")],
                            design=booleans,
                            control_group="False",
                        )
                    ),
                ),
                design=booleans,
            ),
            snapshot=None,
        ),
        "registered_python_boolean_control_exact": frame_look(
            lambda: summary(
                [{**r, "variant": r["variant"] == "treatment"} for r in ROWS],
                [PURCHASE],
                plan(
                    "purchase",
                    exact(
                        registration=frame_registration(
                            [PURCHASE],
                            [bernoulli_model("purchase")],
                            [cell("purchase", group_id="true")],
                            design=booleans,
                            control_group="False",
                        )
                    ),
                ),
                design=booleans,
            ),
            snapshot=None,
        ),
        "unsegmented_registration_read_as_breakout": registered_look(
            [PURCHASE],
            lambda: frame_registration(
                [PURCHASE], [bernoulli_model("purchase")], [cell("purchase")]
            ),
            reading={"views": [EVERY_BREAKOUT]},
        ),
        "panel_breakout_other_than_registered": captured_look(
            lambda: panel(
                panel_rows(COHORT, "purchase", "country", "member"),
                [windowed(PURCHASE)],
                plan("purchase", exact(segments=COUNTRIES)),
                breakouts=["member"],
            ),
            as_of=AS_OF,
            views=[View.breakout((BreakoutIdentity("member", source=None),))],
        ),
        "panel_registered_breakout": captured_look(
            lambda: panel(
                panel_rows(COHORT, "purchase", "country", "member"),
                [windowed(PURCHASE)],
                plan("purchase", exact(segments=COUNTRIES)),
            ),
            as_of=AS_OF,
            views=[BY_COUNTRY],
        ),
        "segmented_bh_other_q": registered_look(
            [PURCHASE],
            lambda: frame_registration(
                [PURCHASE],
                [bernoulli_model("purchase")],
                [
                    cell("purchase", segment=(("country", level),), family=True)
                    for level in ("US", "CA", "GB")
                ],
            ),
            plan_options={"view_multiplicity": MultiplicitySpec(correction="bh", q=0.2)},
            reading={"views": [BY_COUNTRY]},
        ),
        "paired_registrations_swapped": attempt(
            lambda: exact(
                registration=manual_registration(population="triggered"),
                triggered_registration=manual_registration(),
            )
        ),
    }


@call(
    "directed.definitions_instants",
    "Exposure instants: sub-microsecond, and a late unit on a closed day",
)
def _directed_definitions_instants() -> Any:
    base = event_rows(COHORT)
    first = COHORT[0]

    def exposure(unit: str, at: Any, arm: str = "control") -> dict[str, Any]:
        return {
            "user_id": unit,
            "event_at": at,
            "event": "exposure",
            "group_id": arm,
            "amount": None,
            "country": "US",
        }

    retime = (
        "CREATE OR REPLACE TABLE events AS SELECT user_id, CASE WHEN event = 'exposure' AND "
        "user_id = '{unit}' THEN TIMESTAMP_NS '{at}' ELSE event_at::TIMESTAMP_NS END AS event_at, "
        "event, group_id, amount, country FROM events"
    )
    out: dict[str, Any] = {}
    for name, at in (
        ("sub_microsecond_exposure", "2025-01-01 09:00:00.000000001"),
        ("microsecond_exposure", "2025-01-01 09:00:00.000001"),
    ):
        with warehouse(base) as (connection, folder):
            connection.raw_sql(retime.format(unit=first["unit"], at=at))
            out[name] = captured_look(
                lambda c=connection, f=folder: native_revenue(c, f), as_of=AS_OF
            )
    with warehouse(base) as (connection, folder):
        experiment, reader = native_revenue(connection, folder)
        with reader:
            parent = capture_sequential(experiment, reader, finalized=True, as_of=day(4))
    late = [*base, exposure("zz-late", START + timedelta(days=2, hours=23))]
    with warehouse(late) as (connection, folder):
        out["late_unit_on_a_closed_day"] = captured_look(
            lambda: native_revenue(connection, folder),
            as_of=day(9),
            capture_options={"previous": through_json(parent)},
        )
        out["late_unit_without_parent"] = captured_look(
            lambda: native_revenue(connection, folder), as_of=day(9)
        )
    naive, aware = (
        [dict(r) for r in base],
        [{**r, "event_at": r["event_at"].replace(tzinfo=UTC)} for r in base],
    )
    proofs = []
    for rows in (naive, aware):
        with warehouse(rows) as (connection, folder):
            experiment, reader = native_revenue(connection, folder)
            with reader:
                proofs.append(capture_sequential(experiment, reader, finalized=True, as_of=day(4)))
    out["naive_and_aware_prove_alike"] = {
        "prefix_id": proofs[0].prefix_id == proofs[1].prefix_id,
        "first_record": norm(proofs[1].records[0]),
    }
    return out


@call("directed.mixed_policy_refusal", "A scalar outcome beside Bernoulli uptake under each policy")
def _directed_mixed_policy() -> Any:
    def composed() -> Any:
        return mean_registration(
            models=(mean_model(), bernoulli_model("uptake", observable="uptake")),
            cells=(cell(), cell("uptake", estimand="compliance")),
        )

    records = [{**r, "values": {**r["values"], "uptake": i % 3 % 2}} for i, r in enumerate(means())]
    return {
        "registration": attempt(lambda: composed().asymptotic_family),
        "always_valid_policy": estimated(composed, records),
        "asymptotic_policy": estimated(composed, records, policy=AsymptoticMean),
        "always_valid_plan": attempt(lambda: exact(registration=composed()).kind),
        "asymptotic_plan": attempt(lambda: asymptotic(registration=composed()).kind),
    }


@call("directed.definition_identity_method_sets", "Definition identities of metric method sets")
def _directed_definition_identities() -> Any:
    def cuped(name: str, method: str = "cuped", **more: Any) -> Any:
        return Method.cuped(
            covariates=CupedCovariate(name=name, kind="continuous", **more), name=method
        )

    def revenue(**methods: Any) -> MetricSpec:
        return MetricSpec(name="revenue", **methods)

    def two_covariates() -> MetricSpec:
        return revenue(
            decision_method=cuped("pre"), sensitivity_methods=(cuped("visits", "cuped_visits"),)
        )

    def identity(*specs_of: Callable[[], MetricSpec]) -> Any:
        def compute() -> str:
            specs = [spec_of() for spec_of in specs_of]
            return sequential_definition_id(
                [synthesise_metric(spec) for spec in specs],
                DESIGN,
                transformations=specs,
                source_mapping=SUMMARY_MAPPING,
            )

        return attempt(compute)

    return {
        "plain": identity(lambda: REVENUE),
        "cuped": identity(lambda: ADJUSTED),
        "cuped_missing_zero": identity(
            lambda: revenue(decision_method=cuped("pre", missing="zero"))
        ),
        "decision_and_sensitivity_on_other_covariates": identity(two_covariates),
        "decision_and_sensitivity_on_one_covariate": identity(
            lambda: revenue(
                decision_method=cuped("pre"), sensitivity_methods=(cuped("pre", "cuped_again"),)
            )
        ),
        "sensitivity_only": identity(lambda: revenue(sensitivity_methods=(cuped("pre"),))),
        "winsorized": identity(lambda: revenue(winsorization=Winsorization(upper_value=8.0))),
        "two_metrics": identity(lambda: REVENUE, lambda: PURCHASE),
        "two_metrics_other_order": identity(lambda: PURCHASE, lambda: REVENUE),
        "two_covariates_bound": frame_look(
            lambda: summary(ROWS, [two_covariates()], plan("revenue", tuned())), snapshot="carried"
        ),
    }


@call(
    "directed.uncommitted_triggered_parent", "A checkpoint without its triggered chain, continued"
)
def _directed_uncommitted_parent() -> Any:
    declared = {"primary": "revenue", "inference": native_inference(tuned())}
    views = [View.overall(), TRIGGERED]
    late = {
        "user_id": "zz-late",
        "event_at": START + timedelta(days=2, hours=23),
        "event": "exposure",
        "group_id": "control",
        "amount": None,
        "country": "US",
    }

    def bound(connection: Any, folder: Path) -> tuple[Any, Any]:
        return native(
            connection,
            folder,
            trigger_definition(declared, ["revenue"]),
            source_snapshot_evidence=evidence(),
        )

    out: dict[str, Any] = {}
    with warehouse(event_rows(COHORT)) as (connection, folder):
        experiment, reader = bound(connection, folder)
        with reader:
            committed = capture_sequential(experiment, reader, finalized=True, as_of=day(4))
        payload = json.loads(committed.model_dump_json())
        payload["triggered"] = None
        assigned_only = snapshot_from_json(json.dumps(payload))
        out["assigned_only_parent"] = captured_look(
            lambda: bound(connection, folder),
            as_of=day(9),
            capture_options={"previous": assigned_only},
            views=views,
        )
        out["committed_parent"] = captured_look(
            lambda: bound(connection, folder),
            as_of=day(9),
            capture_options={"previous": through_json(committed)},
            views=views,
        )
        experiment, reader = bound(connection, folder)
        with reader:
            capture_sequential(
                experiment, reader, finalized=True, as_of=day(4), previous=assigned_only
            )
            out["committed_parent_on_an_uncommitted_reader"] = attempt(
                lambda: carried(
                    capture_sequential(
                        experiment, reader, finalized=True, as_of=day(9), previous=committed
                    )
                )
            )
    with warehouse([*event_rows(COHORT), late]) as (connection, folder):
        out["late_unit_on_a_closed_day"] = captured_look(
            lambda: bound(connection, folder),
            as_of=day(9),
            capture_options={"previous": through_json(committed)},
            views=views,
        )
    return out


@call(
    "directed.three_arm_secondary_family",
    "Two arms, two secondaries: family size, and a selected row reported below its ceiling",
)
def _directed_three_arm_family() -> Any:
    rows = summary_rows(cohort(120, arms=THREE_ARMS), "purchase", "clicked", "member")
    specs = [MetricSpec(name=n, type="conversion") for n in ("purchase", "clicked", "member")]
    return {
        repr(q): summary_look(
            specs,
            lambda q=q: AnalysisPlan(
                primary="purchase", secondaries=("clicked", "member"), q=q, inference=exact()
            ),
            rows=rows,
            design=THIRDS,
        )
        for q in (0.04, 0.2)
    }


@call(
    "directed.snapshot_methods", "What a saved snapshot answers: arms, chains, parents, checkpoints"
)
def _directed_snapshot_methods() -> Any:
    registration, other = manual_registration(), manual_registration(source_id="another")
    first = capture(registration, binary(24)[:20])
    second = capture(registration, binary(24), previous=first)
    frozen = declare_sequential_freeze(second, ["conversion"])
    shorter = capture(registration, binary(24)[:10])
    alone = capture(registration, binary(24))
    elsewhere = capture(other, binary(24)[:20])
    changed = [
        {**row, "values": {"conversion": 1}} if i == 0 else row for i, row in enumerate(binary(24))
    ]
    rewritten = capture(registration, changed)
    held = estimated_checkpoint(second, registration)
    stopped = frozen.frozen[0]
    return {
        "content_id": attempt(second.content_id),
        "content_id_equals_prefix_id": second.content_id() == second.prefix_id,
        "arm": attempt(lambda: norm(second.arm("conversion", "control"))),
        "arm_absent_metric": attempt(lambda: second.arm("absent", "control")),
        "arm_absent_group": attempt(lambda: second.arm("conversion", "holdout")),
        "arm_absent_segment": attempt(
            lambda: second.arm("conversion", "control", (("country", "US"),))
        ),
        "chain_assigned": attempt(lambda: second.chain("assigned") is second),
        "chain_triggered": attempt(lambda: second.chain("triggered")),
        "parent": {
            "itself": attempt(lambda: second.verify_parent(second)),
            "earlier": attempt(lambda: second.verify_parent(first)),
            "earlier_through_a_freeze": attempt(lambda: frozen.verify_parent(first)),
            "later": attempt(lambda: first.verify_parent(second)),
            "other_source": attempt(lambda: second.verify_parent(elsewhere)),
            "not_an_ancestor": attempt(lambda: alone.verify_parent(shorter)),
            "rewritten_records": attempt(lambda: rewritten.verify_parent(first)),
            "before_its_freeze": attempt(lambda: second.verify_parent(frozen)),
        },
        "checkpoint": {
            "id": attempt(lambda: held.checkpoint_id),
            "on_its_snapshot": attempt(lambda: held.verify_snapshot(second)),
            "on_a_later_snapshot": attempt(lambda: held.verify_snapshot(frozen)),
            "on_another_source": attempt(lambda: held.verify_snapshot(elsewhere)),
            "on_other_data": attempt(lambda: held.verify_snapshot(rewritten)),
            "frozen_on_its_snapshot": attempt(lambda: stopped.verify_snapshot(frozen)),
            "frozen_before_the_freeze": attempt(lambda: stopped.verify_snapshot(second)),
            "frozen_on_an_earlier_look": attempt(lambda: stopped.verify_snapshot(first)),
        },
    }


def estimated_checkpoint(snapshot: Any, registration: Any) -> Any:
    """The checkpoint behind the only row of an exact estimate."""
    found = estimate_sequential(snapshot, AlwaysValid(registration=registration))
    return found.results[0].require_sequential_result().checkpoint


@call("directed.adjusted_ratio_edges", "An adjusted ratio whose covariate or denominator vanishes")
def _directed_adjusted_ratio_edges() -> Any:
    def looked(vector: Callable[[int, int], list[float]]) -> Any:
        records = [
            {**row, "values": {"outcome": vector(i, int(row["group_id"] == "treatment"))}}
            for i, row in enumerate(means(12))
        ]
        return estimated(
            lambda: mean_registration(
                models=(
                    mean_model(law="adjusted_ratio_mean", positive_population_denominators=True),
                )
            ),
            records,
            policy=AsymptoticMean,
        )

    return {
        "varying": looked(lambda i, t: [i % 5 + t, 1 + i % 3, i % 7]),
        "constant_covariate": looked(lambda i, t: [i % 5 + t, 1 + i % 3, 2]),
        "zero_denominators": looked(lambda i, t: [i % 5 + t, 0, i % 7]),
        "denominator_is_noise_around_zero": looked(lambda i, t: [i % 5 + t, i % 2 - 0.5, i % 7]),
    }


@call("directed.reveal_labels", "Text and mixed reveal cursors, forwards and backwards")
def _directed_reveal_labels() -> Any:
    registration = manual_registration()

    def step(before: Any, after: Any) -> Any:
        def steps() -> Any:
            parent = capture(registration, binary(24)[:20], reveal_cursor=before)
            return carried(capture(registration, binary(24), previous=parent, reveal_cursor=after))

        return attempt(steps)

    pairs: dict[str, tuple[Any, Any]] = {
        "labels_forwards": ("day 1", "day 2"),
        "labels_backwards": ("day 2", "day 1"),
        "iso_text_forwards": ("2025-01-01", "2025-01-02"),
        "iso_text_backwards": ("2025-01-02", "2025-01-01"),
        "unlike_labels": ("week one", "2025-01-01"),
        "number_then_text": (3, "day 2"),
        "date_then_datetime": (day(3), datetime(2025, 1, 1, 12)),
        "datetimes_backwards": (datetime(2025, 1, 2), datetime(2025, 1, 1)),
        "numbers_backwards": (3, 2.5),
        "dropped": (3, None),
    }
    return {name: step(*pair) for name, pair in pairs.items()}


@call(
    "directed.proof_versions", "A dataframe proof and a warehouse proof do not continue each other"
)
def _directed_proof_versions() -> Any:
    declared = {"primary": "revenue", "inference": native_inference(tuned())}
    out: dict[str, Any] = {}
    with warehouse(event_rows(COHORT)) as (connection, folder):
        experiment, reader = native(connection, folder, definition(declared))
        with reader:
            saved = capture_sequential(experiment, reader, finalized=True, as_of=day(4))
        registration = saved.registration
        records = [
            {
                "unit_id": f"raw-{i}",
                "group_id": ARMS[i % 2],
                "values": {"revenue": float(i % 5)},
                "segments": {},
            }
            for i in range(8)
        ]
        raw = capture(registration, records)
        out["versions"] = [saved.version, raw.version]
        out["warehouse_then_records"] = attempt(
            lambda: carried(capture(registration, records, previous=saved))
        )
        out["records_then_warehouse"] = captured_look(
            lambda: native(connection, folder, definition(declared)),
            as_of=day(9),
            capture_options={"previous": raw},
        )
    return out


@call(
    "directed.declared_shapes", "Declarations of the wrong shape, and quantiles where none is read"
)
def _directed_declared_shapes() -> Any:
    composed = {
        "segments_pairs": lambda: asymptotic(segments=(("country", ("US", "CA")),)),
        "segments_levels_as_text": lambda: asymptotic(segments={"country": "US"}),
        "segments_level_number": lambda: asymptotic(segments={"country": (1, 2)}),
        "segments_levels_a_set": lambda: asymptotic(segments={"country": {"US"}}),
    }
    quantile = MetricSpec(name="revenue", type="quantile", quantile=0.5)
    frames = {
        "quantile": lambda: summary(ROWS, [quantile], plan("revenue", tuned())),
        "quantile_clustered": lambda: summary(
            ROWS, [quantile], plan("revenue", tuned()), cluster="country"
        ),
        "mean_clustered": lambda: summary(
            ROWS, [REVENUE], plan("revenue", tuned()), cluster="country"
        ),
    }
    policies = {
        "always_valid": lambda: AlwaysValid(registration=manual_registration()),
        "asymptotic_mean": lambda: AsymptoticMean(registration=mean_registration()),
    }
    return {
        **{name: attempt(lambda build=build: norm(build())) for name, build in composed.items()},
        **{name: frame_look(build, snapshot=None) for name, build in frames.items()},
        "labels": {name: attempt(lambda b=build: b().label) for name, build in policies.items()},
        "allocated_alpha": {
            name: attempt(lambda b=build: b().allocated_alpha(Fraction(1, 20), 7))
            for name, build in policies.items()
        },
    }


@call(
    "directed.native_allocation_and_quantile",
    "Definitions without an allocation; a quantile metric",
)
def _directed_native_allocation() -> Any:
    declared = {"primary": "revenue", "inference": native_inference(tuned())}
    exact_uptake = {
        "primary": "purchase",
        "inference": {"kind": "always_valid"},
        "compliance": {
            "alpha": "1/20",
            "alternative": "two-sided",
            "null_lift": "0",
            "family": False,
        },
    }
    with warehouse(event_rows(COHORT)) as (connection, folder):
        return {
            "randomized": captured_look(
                lambda: native(connection, folder, definition(declared, allocation=None)),
                as_of=AS_OF,
            ),
            "encouragement": captured_look(
                lambda: native(
                    connection,
                    folder,
                    definition(
                        exact_uptake,
                        ["purchase"],
                        allocation=None,
                        design=NATIVE_ENCOURAGEMENT,
                    ),
                ),
                as_of=AS_OF,
            ),
        }


@call(
    "directed.replay_without_enrolment_counts", "A saved checkpoint that holds no enrolment counts"
)
def _directed_replay_without_counts() -> Any:
    experiment, reader = summary(enrolled_by(2), [REVENUE], plan("revenue", tuned()))
    with reader:
        original = capture_sequential(experiment, reader, finalized=True)
        rows = saved_moments(experiment, reader)
    records = [
        {
            "unit_id": row["user_id"],
            "group_id": row["variant"],
            "values": {"revenue": row["revenue"]},
            "segments": {},
        }
        for row in enrolled_by(2)
    ]
    counted = {arm: sum(r["group_id"] == arm for r in records) for arm in ARMS}

    def reopened(**options: Any) -> Any:
        snapshot = capture(original.registration, records, **options)
        edited = {
            **rows[0],
            "sequential_snapshot": snapshot.model_dump_json(),
            "assignment_counts": None if not options else json.dumps(counted, sort_keys=True),
        }
        return frame_look(lambda: replayed([edited], [REVENUE]), snapshot="carried")

    return {
        "envelope_counts": rows[0]["assignment_counts"],
        "without_counts": attempt(reopened),
        "with_counts": attempt(lambda: reopened(assignment_counts=counted)),
    }


@call(
    "directed.three_arm_segments",
    "A segmented exact family over two treatment arms and three levels",
)
def _directed_three_arm_segments() -> Any:
    rows = summary_rows(cohort(90, arms=THREE_ARMS), "purchase", "country")
    return {
        repr(q): summary_look(
            [PURCHASE],
            lambda q=q: plan("purchase", exact(segments=COUNTRIES), q=q),
            rows=rows,
            design=THIRDS,
            reading={"views": [BY_COUNTRY], "snapshot": "carried"},
        )
        for q in (0.05, 0.3)
    }


@call(
    "directed.one_float_apart",
    "A continuation whose earlier outcome moved to the next float; an alpha saved as a float",
)
def _directed_one_float() -> Any:
    parent, child = enrolled_by(2), enrolled_by(3)
    value = float(child[40]["revenue"])
    moved = [
        {**row, "revenue": math.nextafter(value, math.inf)} if i == 40 else row
        for i, row in enumerate(child)
    ]
    experiment, reader = summary(parent, [REVENUE], plan("revenue", tuned()))
    with reader:
        saved = capture_sequential(experiment, reader, finalized=True).model_dump_json()

    def alpha_as(value: Any) -> Any:
        def change(payload: dict[str, Any]) -> None:
            payload["registration"]["roster"][0]["alpha"] = value

        return attempt(lambda: carried(snapshot_from_json(_edit_json(saved, change))))

    return {
        "outcome_at_the_next_float": _continue_from(parent, moved),
        "alpha_as_a_float": alpha_as(0.05),
        "alpha_as_another_spelling": alpha_as("7205759403792794/144115188075855872"),
        "alpha_as_decimal_text": alpha_as("0.05"),
    }


# Four deviations over one denominator, whose squares sum to exactly 16/K for 16 units at
# alpha 1/20 and rho 1/10: scaled by whole numbers they put the asymptotic set of ratios on
# the cases its quadratic only meets by equality.
BOUNDARY_DENOMINATOR = (
    890283260072807013403569075138219592280494450447745938833636606494371514011177
)
BOUNDARY_NUMERATORS = (
    110059894516644186720262081315897414771020390653528225201611567373157429936128,
    258602620277072783506090291282026197057733272609770837596956665281625794281472,
    399462252213209784763064794955842612314335451249184681728867458521159606206464,
    215248825048745569261078995746979722895777648242725092802980238824561501536256,
)


@call(
    "directed.set_on_its_boundary",
    "Fraction outcomes whose asymptotic set is a ray, touches itself, or ends on the null",
)
def _directed_boundary_set() -> Any:
    a, b, c, d = (Fraction(v, BOUNDARY_DENOMINATOR) for v in BOUNDARY_NUMERATORS)
    base, turned = (a, b, c, d), (a + b, a - b, c + d, c - d)

    def around(mean: int, steps: Sequence[Fraction], by: int = 1) -> list[Fraction]:
        return [mean + sign * by * step for step in steps for sign in (1, -1)]

    varied = [1, 2, 3, 2, 1, 3, 2, 2]

    def of(control: Sequence[Any], treatment: Sequence[Any], **cells: Any) -> Any:
        return mean_with(unit_records(control, treatment, metric="outcome"), **cells)

    return {
        "control_on_the_boundary": of(around(1, turned), varied),
        "control_on_the_boundary_treatment_negative": of(
            around(1, turned), [-value for value in varied]
        ),
        "control_on_the_boundary_treatment_mean_zero": of(around(1, turned), [1, -1] * 4),
        "both_arms_touching": of(around(1, base, 2), around(2, base, 4)),
        "null_on_the_edge": of(around(1, base), around(2, base)),
        "null_on_the_edge_nearly": of(
            around(1, base), [value + Fraction(1, 10**30) for value in around(2, base)]
        ),
    }


@call(
    "directed.exact_evidence_ties",
    "An exact e-value equal to 1/alpha, at the null and at a probed ratio; an end never found",
)
def _directed_exact_ties() -> Any:
    n, few, many = 96, 24, 48

    def sequence(successes: int) -> Fraction:
        """The flat-prior chance of one arm's outcomes in their order."""
        ways = math.factorial(successes) * math.factorial(n - successes)
        return Fraction(ways, math.factorial(n + 1))

    pooled = Fraction(few + many, 2 * n)
    likelihood = pooled ** (few + many) * (1 - pooled) ** (2 * n - few - many)
    tie = likelihood / (sequence(few) * sequence(many))
    control, treatment = ([1] * s + [0] * (n - s) for s in (few, many))

    def of(c: Sequence[int], t: Sequence[int], **cells: Any) -> Any:
        return estimated(
            lambda: manual_registration(roster=(cell("conversion", **cells),)),
            unit_records(c, t),
            evidence=True,
        )

    nudge = Fraction(1, 10**40)
    return {
        "alpha": norm(tie),
        "at_the_tie": of(control, treatment, alpha=tie),
        "alpha_just_above": of(control, treatment, alpha=tie * (1 + nudge)),
        "alpha_just_below": of(control, treatment, alpha=tie * (1 - nudge)),
        "at_the_tie_greater": of(control, treatment, alpha=tie, alternative="greater"),
        "upper_end_beyond_every_doubling": of(
            [1] + [0] * 39, [0] + [1] * 39, alpha=Fraction(1, 10**12)
        ),
        "upper_end_beyond_every_doubling_less": of(
            [1] + [0] * 39, [0] + [1] * 39, alpha=Fraction(1, 10**12), alternative="less"
        ),
        "upper_end_beyond_every_doubling_greater": of(
            [1] + [0] * 39, [0] + [1] * 39, alpha=Fraction(1, 10**12), alternative="greater"
        ),
    }


@call(
    "directed.late_links", "A look captured without its parent, frozen, then linked to one or not"
)
def _directed_late_links() -> Any:
    def captured(last_day: int, **options: Any) -> Any:
        experiment, reader = summary(enrolled_by(last_day), [REVENUE], plan("revenue", tuned()))
        with reader:
            return capture_sequential(experiment, reader, finalized=True, **options)

    plain, stopped = captured(1), captured(1, freeze=["revenue"])

    def then_linked(parent: Any, **options: Any) -> Any:
        experiment, reader = summary(enrolled_by(3), [REVENUE], plan("revenue", tuned()))
        with reader:
            capture_sequential(experiment, reader, finalized=True, **options)
            linked = attempt(
                lambda: carried(sequential_snapshot(experiment, reader, previous=parent))
            )
            return {"linked": linked, **look(experiment, reader)}

    def panel_at(horizons: Sequence[int], parent: Any = None, freeze_at: int | None = None) -> Any:
        experiment, reader = revenue_panel()
        with reader:
            for horizon in horizons:
                last = capture_sequential(
                    experiment,
                    reader,
                    finalized=True,
                    as_of=day(horizon),
                    freeze=["revenue"] if horizon == freeze_at else [],
                )
            if parent is None:
                return last
            return carried(sequential_snapshot(experiment, reader, previous=parent))

    return {
        "unfrozen_look": then_linked(plain),
        "frozen_look_to_an_unfrozen_parent": then_linked(plain, freeze=["revenue"]),
        "frozen_look_to_a_parent_frozen_earlier": then_linked(stopped, freeze=["revenue"]),
        "unfrozen_look_to_a_frozen_parent": then_linked(stopped),
        "freeze_at_a_look_the_parent_lacks": attempt(
            lambda: panel_at((4, 6), parent=panel_at((3,)), freeze_at=4)
        ),
        "freeze_kept_on_a_linked_chain": attempt(
            lambda: panel_at((4, 6), parent=panel_at((4,)), freeze_at=4)
        ),
    }


@call(
    "directed.two_metric_segments",
    "How two metrics' segment families share q; segments with uptake; the prior of uptake alone",
)
def _directed_two_metric_segments() -> Any:
    clicked = MetricSpec(name="clicked", type="conversion")
    pair = ("purchase", "clicked")
    reading = {"views": [BY_COUNTRY], "snapshot": "carried"}
    exposed = {"design": encouraged(), "uptake": "clicked"}
    corrections = {
        "bh": MultiplicitySpec(correction="bh", q=0.2),
        "bonferroni": MultiplicitySpec(correction="bonferroni"),
        "none": MultiplicitySpec(correction="none"),
    }

    def both(inference: Callable[..., InferenceSpec], **options: Any) -> Any:
        return summary_look(
            [PURCHASE, clicked],
            lambda: AnalysisPlan(primary=pair, inference=inference(segments=COUNTRIES), **options),
            reading=reading,
        )

    def uptake_beside_segments(**options: Any) -> Any:
        return summary_look(
            [PURCHASE],
            lambda: AnalysisPlan(
                primary="purchase",
                inference=exact(segments=COUNTRIES),
                compliance=uptake_policy(),
                **options,
            ),
            reading={"estimands": ("itt",), "snapshot": "whole"},
            **exposed,
        )

    def uptake_only(**options: Any) -> Any:
        return summary_look(
            [],
            lambda: AnalysisPlan(inference=exact(**options), compliance=uptake_policy()),
            reading={"estimands": ("compliance",), "snapshot": "carried"},
            **exposed,
        )

    return {
        "exact_default": both(exact),
        "asymptotic_default": both(tuned),
        **{
            f"{route}_{name}": both(inference, view_multiplicity=rule)
            for route, inference in (("exact", exact), ("asymptotic", tuned))
            for name, rule in corrections.items()
        },
        "segments_with_uptake": uptake_beside_segments(),
        "segments_with_uptake_bonferroni": uptake_beside_segments(
            view_multiplicity=corrections["bonferroni"]
        ),
        "uptake_alone": uptake_only(),
        "uptake_alone_with_a_rate": uptake_only(baseline_rate=0.25),
        "uptake_beside_a_rate": summary_look(
            [PURCHASE],
            lambda: AnalysisPlan(
                primary="purchase",
                inference=exact(baseline_rate=0.25),
                compliance=uptake_policy(),
            ),
            reading={"estimands": ("itt", "compliance"), "snapshot": "carried"},
            **exposed,
        ),
    }


@call(
    "directed.direction_of_a_rejection",
    "Which way a rejection points: harm, a negative control, a set in two pieces, a margin",
)
def _directed_direction() -> Any:
    def frame(control: Sequence[Any], treatment: Sequence[Any]) -> list[dict[str, Any]]:
        return [
            {
                "user_id": f"{i:03d}-{arm}",
                "variant": arm,
                "enrolled_on": day(1 + i % 4),
                "outcome": float(values[i]),
            }
            for i in range(len(control))
            for arm, values in (("control", control), ("treatment", treatment))
        ]

    around_zero = [1.0, -1.0, 1.25, -0.75] * 30
    shapes = {
        "benefit": (MEAN_C, MEAN_T),
        "harm": (MEAN_T, MEAN_C),
        "negative_control_up": ([-v for v in MEAN_T], [-v for v in MEAN_C]),
        "negative_control_down": ([-v for v in MEAN_C], [-v for v in MEAN_T]),
        "control_near_zero": (around_zero, MEAN_T),
        "control_near_zero_down": (around_zero, [-v for v in MEAN_T]),
    }
    out: dict[str, Any] = {}
    for name, (control, treatment) in shapes.items():
        for good in ("increase", "decrease"):
            spec = MetricSpec(name="outcome", type="mean", preferred_direction=good)
            out[f"{name}_{good}"] = summary_look(
                [spec], lambda: plan("outcome", tuned()), rows=frame(control, treatment)
            )
    spec = MetricSpec(name="outcome", type="mean", preferred_direction="increase")
    for name, (control, treatment) in shapes.items():
        out[f"{name}_guardrail"] = summary_look(
            [spec],
            lambda: AnalysisPlan(
                guardrails=(ExperimentMetric(metric="outcome", margin=0.2),), inference=tuned()
            ),
            rows=frame(control, treatment),
        )
    return out


@call(
    "directed.families_in_every_view",
    "Two e-BH secondaries read whole, as of each day and among triggered units; numeric ids",
)
def _directed_family_views() -> Any:
    pair = ("purchase", "revenue")
    asof = View.asof(completion_policy=True)
    declared = {"secondaries": list(pair), "inference": native_inference(tuned()), "q": 0.2}
    out: dict[str, Any] = {
        "panel": captured_look(
            lambda: panel(
                panel_rows(COHORT, *PANEL_COLUMNS),
                [windowed(PURCHASE), windowed(REVENUE)],
                AnalysisPlan(secondaries=pair, q=0.2, inference=tuned()),
            ),
            as_of=AS_OF,
            views=[View.overall(), asof],
        )
    }
    with warehouse(event_rows(COHORT)) as (connection, folder):
        out["triggered"] = captured_look(
            lambda: native(
                connection,
                folder,
                trigger_definition(declared, list(pair)),
                source_snapshot_evidence=evidence(),
            ),
            as_of=AS_OF,
            views=[View.overall(), TRIGGERED],
        )
    out["numeric_ids_reveal_as_text"] = summary_look(
        [REVENUE],
        lambda: plan("revenue", tuned()),
        rows=[{**row, "user_id": i} for i, row in enumerate(ROWS[:24])],
        reading={"snapshot": "carried"},
    )
    return out


@call("directed.sequential_refusals", "Refusals of this route that no other call reaches")
def _directed_sequential_refusals() -> Any:
    registration = manual_registration()

    def cursors(before: Any, after: Any) -> Any:
        def steps() -> Any:
            parent = capture(registration, binary(24)[:20], reveal_cursor=before)
            return carried(capture(registration, binary(24), previous=parent, reveal_cursor=after))

        return attempt(steps)

    observed = Observational(control_group="control", adjustment=AdjustmentSet(covariates=("pre",)))
    noon = datetime(2025, 1, 1, 12)
    experiment, reader = summary(enrolled_by(2), [REVENUE], plan("revenue", tuned()))
    with reader:
        capture_sequential(experiment, reader, finalized=True)
        saved = saved_moments(experiment, reader)[0]
    experiment, reader = summary(enrolled_by(2), [REVENUE], plan("revenue", None))
    with reader:
        fixed = saved_moments(experiment, reader)

    def reopened(**changes: Any) -> Any:
        return frame_look(lambda: replayed([{**saved, **changes}], [REVENUE]), snapshot=None)

    def plan_wire(**changes: Any) -> str:
        return json.dumps({**json.loads(saved["decision_plan"]), **changes})

    def by_sql() -> Any:
        declared = trigger_definition(
            {"primary": "revenue", "inference": native_inference(tuned())}, ["revenue"]
        )
        declared["exposures"][-1] = {
            "name": "first_trigger",
            "sql": "SELECT user_id, event_at AS timestamp, NULL AS group_id FROM events"
            " WHERE event = 'trigger'",
        }
        with warehouse(event_rows(COHORT)) as (connection, folder):
            return captured_look(
                lambda: native(connection, folder, declared, source_snapshot_evidence=evidence()),
                as_of=AS_OF,
                views=[View.overall(), TRIGGERED],
            )

    return {
        "naive_then_aware_cursor": cursors(noon, noon.replace(tzinfo=UTC)),
        "exact_observational": summary_look(
            [PURCHASE], lambda: plan("purchase", exact()), design=observed
        ),
        "asymptotic_observational": summary_look(
            [REVENUE], lambda: plan("revenue", tuned()), design=observed
        ),
        "compliance_without_sequential_inference": attempt(
            lambda: norm(AnalysisPlan(primary="purchase", compliance=uptake_policy()))
        ),
        "family_share_underflows": summary_look(
            [PURCHASE, REVENUE],
            lambda: AnalysisPlan(secondaries=("purchase", "revenue"), q=5e-324, inference=tuned()),
        ),
        "asof_over_segments": captured_look(
            lambda: panel(
                panel_rows(COHORT, "purchase", "country"),
                [windowed(PURCHASE)],
                plan("purchase", exact(segments=COUNTRIES)),
            ),
            as_of=AS_OF,
            views=[View.asof(completion_policy=True)],
        ),
        "trigger_written_as_sql": attempt(by_sql),
        "envelope": {
            "counts_not_json": reopened(assignment_counts="{"),
            "counts_as_a_list": reopened(assignment_counts="[45, 45]"),
            "no_snapshot": reopened(sequential_snapshot=None),
            "plan_version_4": reopened(decision_plan=plan_wire(wire_version=4)),
            "plan_version_2": reopened(decision_plan=plan_wire(wire_version=2)),
            "plan_turned_fixed": reopened(decision_plan=plan_wire(inference={"kind": "fixed"})),
            "sequential_plan_on_moment_rows": frame_look(
                lambda: replayed(
                    [{**row, "decision_plan": saved["decision_plan"]} for row in fixed], [REVENUE]
                ),
                snapshot=None,
            ),
        },
    }


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
