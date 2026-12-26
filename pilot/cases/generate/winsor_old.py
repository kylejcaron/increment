"""Numeric snapshot of the public behaviour of winsorization in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as ``pilot/cases/winsor_old.json.xz``;
a path ending in ``.xz`` is written and read compressed. Recording, comparing and the command
line are shared with the other reference scripts: ``_record.py`` beside this file.

    python winsor_old.py write <path.json>      record every call's public output
    python winsor_old.py compare <path>         recompute and print every difference; exit 1 if any
    python winsor_old.py list                   print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

Scope: a mean metric capped at fixed values (``lower_value``/``upper_value``) or at a pooled
upper percentile, on every public way data comes in; the percentile cap's three confidence-set
constructions (positive-log bootstrap-t, analytic influence, joint rank projection), the size
route between the first two, the stored references and their re-inversion, and the conditional
permutation test.

Randomness: the bootstrap and the randomized permutation test draw from
``PCG64DXSM(SeedSequence(seed, spawn_key=...))``. Every call fixes ``seed`` and ``stream``
through the public ``inference`` argument (or takes the documented defaults 1729/0 and
2729/0), so the 1,999 roots are recorded: in full where a call says so, otherwise as a count,
a content digest, the extremes, the exact sum and fixed order statistics.

Only modules and names without a leading underscore are imported: ``increment``,
``increment.artifacts``, ``increment.estimators``, ``increment.frame``, ``increment.power``,
``increment.results``, ``increment.winsor``, ``increment.workflows`` and the estimator modules
``increment.estimation.adjust``, ``increment.estimation.engine``,
``increment.estimation.results`` and ``increment.estimation.winsor``. Inputs are literal or seeded. The warehouse path runs on an
in-memory DuckDB connection; definitions and exported moments are written to a temporary
directory. Nothing touches the network or a clock.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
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
import pandas as pd
import polars as pl
import pyarrow.parquet as pq
import yaml

import increment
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
    load_definitions,
    run,
)
from increment.artifacts import (
    SourceSnapshotEvidence,
    WarehouseArtifactStore,
    artifact_context,
    publish_unit_day_artifact,
    unit_day_artifact_extension_catalog,
)
from increment.estimation import winsor as winsor_estimation
from increment.estimation.adjust import estimate_ate
from increment.estimation.engine import estimate_lift
from increment.estimation.results import estimate_winsor_lift
from increment.estimators import (
    ComparisonResult,
    IndependentBernoulliOrder,
    MetricTrends,
    Normal,
    PairwiseComparison,
    SwitchbackAssignment,
    SwitchbackWindow,
    required_sample_size,
    sitewide,
    snapshot_from_json,
)
from increment.frame import from_unit_panel, from_unit_summary
from increment.power import ArmPlanningProcedure
from increment.results import LiftEstimate, WinsorConfidenceSet
from increment.winsor import (
    BootstrapReference,
    InfluenceReference,
    PositiveLogPilot,
    RankReference,
    RawArm,
    SetEndpoint,
    SetInterval,
    WinsorInferenceSpec,
    WinsorPermutationTest,
    WinsorRawState,
    WinsorSupport,
    bootstrap_point,
    bootstrap_root_interval,
    influence_interval,
    influence_p_value,
    positive_log_bandwidth,
    raw_arm_zero_counts,
    refuse_cutoff_in_zero_atom,
)
from increment.workflows import capture_sequential, export_moments, sequential_snapshot

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()

C, T = "control", "treatment"
HALF = Randomized(control_group=C, allocation={C: 0.5, T: 0.5}, allocation_scheme="independent")
START = datetime(2025, 1, 1)
CERTIFIED = datetime(2025, 1, 31, tzinfo=UTC)
PROVENANCE = "Revenue is nonnegative by definition"


# --------------------------------------------------------------------------------------
# Recording helpers: a confidence set as a user reads it, with its draws.
# --------------------------------------------------------------------------------------

# Positions of the sorted usable roots kept when the roots are not recorded in full.
ROOT_RANKS = (0, 1, 9, 24, 49, 99, 499, 999, 1499, 1899, 1949, 1974, 1989, 1997, 1998)


def digest(values: Sequence[float | None]) -> dict[str, Any]:
    """A tuple of numbers reduced to what moves when any of them moves."""
    present = [float(v) for v in values if v is not None]
    text = ",".join("None" if v is None else repr(float(v)) for v in values)
    ordered = sorted(present)
    return {
        "n": len(values),
        "missing": len(values) - len(present),
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "min": ordered[0] if ordered else None,
        "max": ordered[-1] if ordered else None,
        "fsum": attempt(lambda: math.fsum(present)),
        "sorted_at": {str(rank): ordered[rank] for rank in ROOT_RANKS if rank < len(ordered)},
    }


def numbers(values: Sequence[float | None], *, full: bool) -> Any:
    return list(values) if full else digest(values)


def state_view(raw: Any, detail: str = "digest") -> dict[str, Any]:
    """A raw winsor state: every field, with the per-arm outcomes in full or digested."""
    plain = (
        "version outcome_stage metric study_id population missingness unit_grain quantile "
        "sample_quantile target support inference allocation counts weights executed_method"
    ).split()
    return {
        **{name: getattr(raw, name) for name in plain},
        "arms": {arm.group_id: numbers(arm.values, full=detail == "full") for arm in raw.arms},
    }


def series_view(series: Any, detail: str) -> dict[str, Any]:
    out = {name: getattr(series, name) for name in type(series).model_fields if name != "roots"}
    if hasattr(series, "roots"):
        out["roots"] = numbers(series.roots, full=detail in ("full", "roots"))
    return out


def reference_view(reference: Any, detail: str = "digest") -> Any:
    """A stored reference without its copy of the raw state (compared separately)."""
    if isinstance(reference, RankReference):
        return reference
    out: dict[str, Any] = {
        name: getattr(reference, name)
        for name in type(reference).model_fields
        if name not in ("raw", "pilots", "log_relative", "additive")
    }
    out["log_relative"] = series_view(reference.log_relative, detail)
    out["additive"] = series_view(reference.additive, detail)
    if isinstance(reference, BootstrapReference):
        out["pilots"] = [
            {
                "group_id": pilot.group_id,
                "bandwidth": pilot.bandwidth,
                "zero_count": pilot.zero_count,
                "log_centers": numbers(pilot.log_centers, full=detail == "full"),
            }
            for pilot in reference.pilots
        ]
    return out


def set_view(region: Any, detail: str = "digest") -> Any:
    """A winsor confidence set: endpoints, points, labels, raw state and reference."""
    if region is None:
        return None
    reference = region.reference
    return {
        **{
            name: getattr(region, name)
            for name in (
                "method qualification level lower upper null_kind control treatment alpha "
                "relative additive cutoff point additive_point"
            ).split()
        },
        "raw": state_view(region.raw, detail),
        "reference": reference_view(reference, detail),
        "reference_raw_is_set_raw": getattr(reference, "raw", region.raw) == region.raw,
    }


def frame_of(rows: Any, backend: str = "polars") -> Any:
    """A result list as a frame, without the ``confidence_set`` repr text column."""
    frame = rows.to_frame(backend=backend)
    if backend == "polars":
        return frame.drop("confidence_set", strict=False)
    if backend == "pandas":
        return frame.drop(columns=["confidence_set"], errors="ignore")
    return frame.drop_columns([c for c in frame.column_names if c == "confidence_set"])


def rows_view(rows: Any, detail: str = "digest") -> list[dict[str, Any]]:
    """What the row objects answer beyond the frame: the set, the test and the cap rates."""
    return [
        {
            "metric": row.metric,
            "group_id": row.group_id,
            "method": getattr(row, "method", None),
            "p_value": attempt(row.p_value),
            "stat_sig": attempt(row.stat_sig),
            "cap_fractions": {
                f"{arm}_{side}": getattr(row, f"winsor_{arm}_fraction_{side}", None)
                for arm in ("control", "treatment")
                for side in ("lower", "upper")
            },
            "set": attempt(lambda row=row: set_view(getattr(row, "confidence_set", None), detail)),
        }
        for row in rows
    ]


def read(
    experiment: Any,
    reader: Any,
    *,
    backend: str = "polars",
    detail: str = "digest",
    view: Any = None,
    metadata: bool = False,
    run_options: Mapping[str, Any] | None = None,
    then: Callable[[Any, Any, Any], Any] | None = None,
) -> dict[str, Any]:
    """Run the experiment and record the readout frame, the row objects, effects and decisions.

    ``view`` declares and reads one extra view. ``then(experiment, reader, result)`` adds
    whatever else the call reads afterwards.
    """
    out: dict[str, Any] = {}
    options = dict(run_options or {})
    try:
        if view is not None:
            experiment = experiment.with_views(view)
            options["views"] = (view,)
        result = run(experiment, reader, **options)
    except Exception as error:
        out["run"] = {"$raised": raised(error)}
        return out
    rows = (lambda: result.readout()) if view is None else (lambda: result.readout(view))
    out["readout"] = attempt(lambda: frame_of(rows(), backend))
    out["rows"] = attempt(lambda: rows_view(rows(), detail))
    out["effects"] = attempt(lambda: result.effects)
    out["decisions"] = attempt(lambda: result.decisions)
    if metadata:
        out["metadata"] = attempt(lambda: result.metadata)
    if then is not None:
        out["then"] = attempt(lambda: then(experiment, reader, result))
    return out


def reading(pair_of: Callable[[], tuple[Any, Any]], **options: Any) -> dict[str, Any]:
    """Bind (a refusal at binding is the result), read, and close the reader."""
    try:
        experiment, reader = pair_of()
    except Exception as error:
        return {"bind": {"$raised": raised(error)}}
    with reader:
        return read(experiment, reader, **options)


def refused(thunk: Callable[[], Any]) -> Any:
    """``accepted`` or the refusal: for requests whose result is not the point."""
    try:
        thunk()
    except Exception as error:
        return {"$raised": raised(error)}
    return "accepted"


# --------------------------------------------------------------------------------------
# Inputs: seeded per-unit rows. Revenue lands on a grid of eighths, so a unit's total splits
# exactly into the day and event amounts the panel and warehouse paths sum back.
# --------------------------------------------------------------------------------------

_NORMAL = statistics.NormalDist()


def _standard_normal(rng: random.Random) -> float:
    return _NORMAL.inv_cdf(min(max(rng.random(), 1e-12), 1 - 1e-12))


def unit_columns(
    n: int = 120,
    seed: int = 5,
    *,
    arms: Sequence[str] = (C, T),
    zero: float = 0.0,
    effect: float = 0.25,
    sigma: float = 0.9,
    grid: int | None = 8,
) -> dict[str, list[Any]]:
    """One row per unit, arms in rotation: a lognormal ``revenue`` with a share of exact zeros.

    Also ``orders`` (a count), ``converted`` (0/1), ``pre_revenue`` (correlated with revenue),
    ``segment``, ``took`` (0/1 uptake) and ``cluster`` (ten units of one arm per label).
    """
    rng = random.Random(seed)
    out: dict[str, list[Any]] = {
        name: []
        for name in (
            "user_id variant revenue orders converted pre_revenue segment took cluster enrolled_on"
        ).split()
    }
    for index in range(n):
        arm = arms[index % len(arms)]
        level, noise, draw = _standard_normal(rng), _standard_normal(rng), rng.random()
        orders, segment = 1 + int(rng.random() * 4), ("a", "b", "c")[int(rng.random() * 3)]
        lifted = 1.0 + (effect if arm != arms[0] else 0.0)
        value = 0.0 if draw < zero else math.exp(2.0 + sigma * level) * lifted
        revenue = round(value, 6) if grid is None else math.ceil(value * grid) / grid
        pre = math.exp(2.0 + sigma * (0.7 * level + 0.7 * noise))
        for name, item in (
            ("user_id", f"u{index:05d}"),
            ("variant", arm),
            ("revenue", revenue),
            ("orders", float(orders)),
            ("converted", int(revenue > 8.0)),
            ("pre_revenue", math.ceil(pre * 8) / 8),
            ("segment", segment),
            ("took", int(rng.random() < (0.7 if arm != arms[0] else 0.2))),
            ("cluster", f"{arm}-{(index // len(arms)) % 10}"),
            ("enrolled_on", date(2025, 1, 1)),
        ):
            out[name].append(item)
    return out


def units(n: int = 120, seed: int = 5, **options: Any) -> pl.DataFrame:
    return pl.DataFrame(unit_columns(n, seed, **options))


def table(frame: pl.DataFrame, backend: str = "polars") -> Any:
    """The same rows in the named dataframe library."""
    if backend == "polars":
        return frame
    return frame.to_pandas() if backend == "pandas" else frame.to_arrow()


def two_arms(control: Sequence[Any], treatment: Sequence[Any], **more: Any) -> pl.DataFrame:
    """A literal two-arm unit frame; ``more`` adds columns."""
    n = len(control) + len(treatment)
    return pl.DataFrame(
        {
            "user_id": [f"u{i:05d}" for i in range(n)],
            "variant": [C] * len(control) + [T] * len(treatment),
            "revenue": [*control, *treatment],
            **more,
        },
        strict=False,
    )


def arm_values(frame: pl.DataFrame, arm: str, column: str = "revenue") -> list[float]:
    return frame.filter(pl.col("variant") == arm)[column].to_list()


def panel_of(frame: pl.DataFrame) -> pl.DataFrame:
    """Two rows per unit: three quarters of its revenue on day one, one quarter on day two."""
    return pl.concat(
        [
            frame.select(
                "user_id",
                "variant",
                "enrolled_on",
                (pl.col("enrolled_on") + pl.duration(days=offset)).alias("ds"),
                (pl.col("revenue") * share).alias("revenue"),
                (pl.col("pre_revenue")).alias("pre_revenue"),
            )
            for offset, share in ((0, 0.75), (1, 0.25))
        ]
    ).sort("user_id", "ds")


def is_triggered(index: int) -> bool:
    """Seven units in ten reach the trigger, whatever their arm."""
    return (index // 2) % 10 < 7


def event_rows(frame: pl.DataFrame) -> list[dict[str, Any]]:
    """The event log of the same units: an exposure, a trigger for seven in ten, two purchases."""
    rows = []
    for index, unit in enumerate(frame.iter_rows(named=True)):
        at = START + timedelta(hours=9 + index % 5)
        if is_triggered(index):
            rows.append(
                {
                    "user_id": unit["user_id"],
                    "event_at": at + timedelta(minutes=30),
                    "event": "trigger",
                    "group_id": None,
                    "amount": None,
                }
            )
        rows.append(
            {
                "user_id": unit["user_id"],
                "event_at": at,
                "event": "exposure",
                "group_id": unit["variant"],
                "amount": None,
            }
        )
        for hours, share in ((2, 0.75), (26, 0.25)):
            if unit["revenue"] != 0.0:
                rows.append(
                    {
                        "user_id": unit["user_id"],
                        "event_at": at + timedelta(hours=hours),
                        "event": "purchase",
                        "group_id": None,
                        "amount": unit["revenue"] * share,
                    }
                )
    return rows


# --------------------------------------------------------------------------------------
# Metrics and binding: summary frame, panel frame, definitions over DuckDB, artifact, moments
# --------------------------------------------------------------------------------------

FIXED = {"upper_value": 20.0}
P90 = {"upper_percentile": 0.9}
SUPPORT = {"lower": 0.0, "provenance": PROVENANCE}
BOOTSTRAP = "positive-log-kernel-bootstrap-t-v1"
INFLUENCE = "influence-normal-v1"
RANK = "joint-rank-projection-v1"
ROUTE = "pooled-size-route-v1"
PRE = CupedCovariate(name="pre_revenue", kind="continuous")


def percentile(q: float = 0.9, method: str | None = None, **more: Any) -> dict[str, Any]:
    """A pooled upper-percentile declaration; ``method`` selects the inference construction."""
    out: dict[str, Any] = {"upper_percentile": q, **more}
    if method is not None:
        out["inference"] = {"method": method, **dict(out.get("inference", {}))}
    if method == RANK and "support" not in out:
        out["support"] = dict(SUPPORT)
    return out


def revenue(winsorization: Any = None, **more: Any) -> MetricSpec:
    return MetricSpec(name="revenue", type="mean", winsorization=winsorization, **more)


def summary(frame: Any, metrics: Any, **binding: Any) -> tuple[Any, Any]:
    """Bind a unit-summary frame; ``control`` by label unless a design is given."""
    options: dict[str, Any] = {"shape": "summary", "unit": "user_id", "group": "variant"}
    if "design" not in binding:
        options["control"] = C
    metrics = [metrics] if isinstance(metrics, MetricSpec) else metrics
    return from_frame(frame, metrics=metrics, **{**options, **binding})


def analyze(frame: Any, winsorization: Any, *, bind: Mapping[str, Any] | None = None, **options):
    """The usual call: one capped ``revenue`` metric over a summary frame."""
    return reading(lambda: summary(frame, revenue(winsorization), **dict(bind or {})), **options)


def panel(frame: pl.DataFrame, metrics: Any, **binding: Any) -> tuple[Any, Any]:
    """Bind the unit-day form of a unit frame."""
    options: dict[str, Any] = {
        "shape": "panel",
        "unit": "user_id",
        "group": "variant",
        "date": "ds",
        "design": HALF,
        "exposure_date": "enrolled_on",
        "experiment_id": "exp",
    }
    metrics = [metrics] if isinstance(metrics, MetricSpec) else metrics
    return from_frame(panel_of(frame), metrics=metrics, **{**options, **binding})


def definition(
    winsorization: Mapping[str, Any] | None,
    analysis_plan: AnalysisPlan | None = None,
    *,
    metric: Mapping[str, Any] | None = None,
    trigger: bool = False,
) -> dict[str, Any]:
    """Warehouse definitions over ``events``: revenue per user, summed over two days."""
    declared = {
        "name": "revenue",
        "entity": "user_id",
        "type": "mean",
        "fact": "purchase",
        "aggregation": "sum",
        "window_days": 2,
        **({} if winsorization is None else {"winsorization": dict(winsorization)}),
        **dict(metric or {}),
    }
    plan = analysis_plan or AnalysisPlan(primary=declared["name"])
    return {
        "dialect": "duckdb",
        "fact_sources": [
            {
                "name": "events",
                "sql": "SELECT * FROM events",
                "timestamp_column": "event_at",
                "entities": ["user_id"],
                "facts": [
                    {"name": "exposure", "column": None},
                    {"name": "purchase", "column": "amount"},
                    {"name": "trigger", "column": None},
                ],
            }
        ],
        "exposures": [
            {"name": "assignment", "fact": "exposure"},
            *([{"name": "first_trigger", "fact": "trigger"}] if trigger else []),
        ],
        "metrics": [declared],
        "experiments": [
            {
                "name": "exp",
                "exposure": "assignment",
                "unit": "user_id",
                "start": "2025-01-01",
                "end": "2025-01-20",
                "control_group": C,
                "allocation": {C: 0.5, T: 0.5},
                "plan": plan.model_dump(mode="json"),
                **({"trigger": "first_trigger"} if trigger else {}),
            }
        ],
    }


@contextmanager
def warehouse(frame: pl.DataFrame) -> Iterator[tuple[Any, Path]]:
    """An in-memory DuckDB connection holding the units' ``events``, and a scratch folder.

    One DuckDB thread: with more, the order in which it adds a unit's amounts, and so the last
    bits of a fixed-cap mean on the warehouse path, changes from run to run.
    """
    connection = ibis.duckdb.connect(threads=1)
    try:
        connection.create_table("events", pd.DataFrame(event_rows(frame)))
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

    ``kinds`` names the catalog extensions to publish with it, such as ``trigger_population``.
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
    """The rows ``export_moments`` writes."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "moments.parquet"
        export_moments(experiment, reader, path)
        return pq.read_table(path).to_pylist()


_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_HASH = re.compile(r"^(sha256:)?[0-9a-f]{64}$")


def without_run_ids(value: Any) -> Any:
    """A recorded reading without the identifiers a freshly published artifact draws at random.

    The artifact's id is a new UUID on every publication, and the snapshot id, the family ids
    and the identity hashes of a reading are digests over it.
    """
    if isinstance(value, dict):
        return {_UUID.sub("<uuid>", key): without_run_ids(item) for key, item in value.items()}
    if isinstance(value, list):
        return [without_run_ids(item) for item in value]
    if isinstance(value, str):
        return "<digest>" if _HASH.match(value) else _UUID.sub("<uuid>", value)
    return value


def with_sorted(value: Any, name: str) -> Any:
    """A recorded value with every list under the key ``name`` sorted (its order is a set's)."""
    if isinstance(value, dict):
        return {
            key: sorted(item) if key == name and isinstance(item, list) else with_sorted(item, name)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [with_sorted(item, name) for item in value]
    return value


def without_paths(error_or_value: Any) -> Any:
    """A recorded refusal without the scratch-folder path its context repeats."""
    if isinstance(error_or_value, dict):
        return {
            key: without_paths(value)
            for key, value in error_or_value.items()
            if key not in ("path", "file")
        }
    if isinstance(error_or_value, list):
        return [without_paths(item) for item in error_or_value]
    return error_or_value


# --------------------------------------------------------------------------------------
# guide.*: the examples of docs/guides/metric-types.md (Winsorization),
# docs/reference/result-fields.md and docs/reference/variance-reduction.md, as written there.
# --------------------------------------------------------------------------------------


@call(
    "guide.metric_types_yaml_percentile", "Metric types: the YAML mean with upper_percentile 0.99"
)
def _guide_yaml() -> Any:
    frame = units(400, 11)
    declared = definition(
        None,
        AnalysisPlan(primary="revenue_per_user"),
        metric={
            "name": "revenue_per_user",
            "window_days": None,
            "winsorization": {"upper_percentile": 0.99},
        },
    )
    declared["metrics"][0].pop("window_days")
    with warehouse(frame) as (connection, folder):
        return {
            "definitions": reading(lambda: native(connection, folder, declared), detail="roots"),
            "same_units_as_frame": analyze(frame, {"upper_percentile": 0.99}),
        }


@call("guide.metric_types_metricspec_fixed", "Metric types: MetricSpec with upper_value 500")
def _guide_metricspec() -> Any:
    spec = increment.MetricSpec(
        name="revenue_per_user",
        type="mean",
        winsorization={"upper_value": 500.0},
    )
    frame = units(200, 12).with_columns((pl.col("revenue") * 40).alias("revenue_per_user"))
    return {
        "spec": attempt(lambda: spec),
        "read": reading(lambda: summary(frame, spec), metadata=True),
    }


@call("guide.result_fields_zero_control", "Result fields: control sums to zero, rank set")
def _guide_zero_control() -> Any:
    k = 40
    zero_control = pl.DataFrame(
        {
            "user_id": [f"u{i:03d}" for i in range(2 * k)],
            "variant": ["control"] * k + ["treatment"] * k,
            "revenue": [0.0] * k + [float(1 + (i * 7) % 5) for i in range(k)],
        }
    )
    experiment, reader = increment.from_frame(
        zero_control,
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics=[
            increment.MetricSpec(
                name="revenue",
                type="mean",
                winsorization={
                    "upper_percentile": 0.9,
                    "support": {"lower": 0.0, "provenance": "Revenue is nonnegative by definition"},
                    "inference": {"method": "joint-rank-projection-v1"},
                },
            )
        ],
    )

    def asserted(e: Any, r: Any, result: Any) -> dict[str, Any]:
        winsorized = result.readout()[0]
        relative = winsorized.confidence_set.relative
        return {
            "lift_is_none": winsorized.lift is None,
            "reference_kind": winsorized.reference_kind,
            "relative_statuses": (relative.lower.status, relative.upper.status),
            "additive_ordered": winsorized.abs_lb < winsorized.abs_diff < winsorized.abs_ub,
            "require_lift": attempt(winsorized.require_lift),
            "repr_is_text": isinstance(repr(winsorized), str),
        }

    return read(experiment, reader, detail="full", then=asserted)


@call(
    "guide.result_fields_live_result",
    "Result fields: a live percentile result refuses to serialize; the readout rows do not",
)
def _guide_live_result() -> Any:
    experiment, reader = summary(units(), revenue(P90))
    result = run(experiment, reader)
    rows = result.readout()
    frame = rows.to_frame(backend="polars")
    text = rows.model_dump_json()
    return {
        "pickle_result": refused(lambda: pickle.dumps(result)),
        "deepcopy_result": refused(lambda: copy.deepcopy(result)),
        "portable_cells": attempt(lambda: result.cells),
        "result_frame": attempt(lambda: frame_of(result)),
        "readout_json_length_positive": len(text) > 0,
        "row_json_round_trip": attempt(
            lambda: LiftEstimate.model_validate_json(rows[0].model_dump_json()) == rows[0]
        ),
        "frame_set_column": {
            "dtype": str(frame["confidence_set"].dtype),
            "starts": frame["confidence_set"][0][:20],
        },
        "row_reason": attempt(lambda: rows[0].reason),
    }


@call(
    "guide.variance_reduction_predictable",
    "Variance reduction: on the sequential route a fixed cap is accepted, a percentile is not",
)
def _guide_predictable() -> Any:
    plan = AnalysisPlan(primary="revenue", inference=InferenceSpec(kind="asymptotic_mean"))
    frame = units()
    bind = {"design": HALF, "plan": plan, "exposure_date": "enrolled_on", "experiment_id": "exp"}
    return {
        "fixed": analyze(frame, FIXED, bind=bind),
        "fixed_both_sides": analyze(frame, {"lower_value": 2.0, "upper_value": 20.0}, bind=bind),
        "percentile": analyze(frame, P90, bind=bind),
        "lower_percentile": analyze(frame, {"lower_percentile": 0.1}, bind=bind),
        "percentile_and_fixed": analyze(
            frame, {"lower_value": 2.0, "upper_percentile": 0.9}, bind=bind
        ),
    }


# --------------------------------------------------------------------------------------
# option.*: every documented option of the declaration, each value or range
# --------------------------------------------------------------------------------------


def declared(**fields: Any) -> Any:
    """A ``Winsorization`` as declared, or the refusal."""
    return attempt(lambda: Winsorization(**fields))


@call(
    "option.fixed_caps", "Fixed caps: upper, lower, both, and caps that clip nothing or everything"
)
def _option_fixed_caps() -> Any:
    frame = units()
    low, high = frame["revenue"].min(), frame["revenue"].max()
    cases = {
        "upper": {"upper_value": 20.0},
        "lower": {"lower_value": 3.0},
        "both": {"lower_value": 3.0, "upper_value": 20.0},
        "upper_above_all": {"upper_value": high + 1.0},
        "upper_at_maximum": {"upper_value": high},
        "upper_just_below_maximum": {"upper_value": math.nextafter(high, 0.0)},
        "lower_below_all": {"lower_value": low - 1.0},
        "lower_at_minimum": {"lower_value": low},
        "lower_just_above_minimum": {"lower_value": math.nextafter(low, math.inf)},
        "upper_at_minimum": {"upper_value": low},
        "lower_at_maximum": {"lower_value": high},
        "negative_lower": {"lower_value": -5.0},
        "integer_cap": {"upper_value": 20},
    }
    return {name: analyze(frame, w, metadata=name == "upper") for name, w in cases.items()}


@call(
    "option.fixed_cap_values", "Fixed cap value: typical, the ends of the float range, non-finite"
)
def _option_fixed_cap_values() -> Any:
    frame = units()
    out: dict[str, Any] = {}
    for name, value in (
        ("typical", 20.0),
        ("zero", 0.0),
        ("smallest_positive", 5e-324),
        ("largest_finite", sys.float_info.max),
        ("most_negative", -sys.float_info.max),
        ("infinite", math.inf),
        ("negative_infinite", -math.inf),
        ("nan", math.nan),
    ):
        out[f"upper_{name}"] = {
            "declared": declared(upper_value=value),
            "read": attempt(lambda v=value: analyze(frame, {"upper_value": v})),
        }
        out[f"lower_{name}"] = attempt(lambda v=value: analyze(frame, {"lower_value": v}))
    return out


@call("option.percentile_levels", "upper_percentile: typical values, both ends and outside (0, 1)")
def _option_percentile_levels() -> Any:
    frame = units()
    out: dict[str, Any] = {}
    for q in (0.5, 0.75, 0.9, 0.95, 0.99, 0.999, 1e-9, 1 - 1e-9, 0.0, 1.0, -0.1, 1.5):
        out[repr(q)] = {
            "declared": declared(upper_percentile=q),
            "read": attempt(lambda q=q: analyze(frame, {"upper_percentile": q})),
        }
    out["lower_ends"] = {
        repr(q): declared(lower_percentile=q) for q in (1e-9, 0.5, 1 - 1e-9, 0.0, 1.0)
    }
    return out


@call("option.percentile_methods", "inference.method: the size route and the three constructions")
def _option_percentile_methods() -> Any:
    frame = units()
    return {
        "default": analyze(frame, P90, detail="full", metadata=True),
        "route_named": analyze(frame, percentile(0.9, ROUTE)),
        "bootstrap": analyze(frame, percentile(0.9, BOOTSTRAP)),
        "influence": analyze(frame, percentile(0.9, INFLUENCE), detail="full"),
        "rank": analyze(frame, percentile(0.9, RANK), detail="full"),
        "unknown": attempt(lambda: analyze(frame, percentile(0.9, "bootstrap"))),
        "method_missing_in_mapping": attempt(
            lambda: analyze(frame, {"upper_percentile": 0.9, "inference": {}})
        ),
    }


def _roots(result: Mapping[str, Any]) -> Any:
    """The digest of the recorded log-relative roots of a one-row reading."""
    return result["rows"][0]["set"]["reference"]["log_relative"]["roots"]


@call("option.seed_and_stream", "inference.seed and stream: defaults, other values, the range ends")
def _option_seed_and_stream() -> Any:
    frame = units()

    def with_stream(**inference: Any) -> Any:
        return attempt(lambda: analyze(frame, {"upper_percentile": 0.9, "inference": inference}))

    out = {
        "default": with_stream(),
        "default_spelled": with_stream(seed=1729, stream=0),
        "seed_7": with_stream(seed=7),
        "stream_3": with_stream(stream=3),
        "seed_7_stream_3": with_stream(seed=7, stream=3),
        "seed_0": with_stream(seed=0),
        "seed_2**53-1": with_stream(seed=2**53 - 1),
        "seed_2**53": with_stream(seed=2**53),
        "seed_2**64": with_stream(seed=2**64),
        "seed_2**53_direct_state": attempt(
            lambda: set_view(
                winsor_estimation.bootstrap_confidence_set(
                    winsor_estimation.full_procedure_bootstrap_reference(
                        raw_state(
                            {C: arm_values(frame, C), T: arm_values(frame, T)},
                            inference={"seed": 2**53},
                        ),
                        C,
                        T,
                    )
                )
            )
        ),
        "stream_max": with_stream(stream=4294967295),
        "stream_above_max": with_stream(stream=4294967296),
        "seed_negative": with_stream(seed=-1),
        "stream_negative": with_stream(stream=-1),
        "seed_float": with_stream(seed=7.0),
        "seed_bool": with_stream(seed=True),
        "seed_text": with_stream(seed="7"),
        "seed_none": with_stream(seed=None),
        "influence_ignores_seed": with_stream(method=INFLUENCE, seed=7, stream=3),
        "rank_ignores_seed": attempt(
            lambda: analyze(frame, percentile(0.9, RANK, inference={"seed": 7, "stream": 3}))
        ),
        "fixed_cap_ignores_seed": attempt(
            lambda: analyze(frame, {"upper_value": 20.0, "inference": {"seed": 7, "stream": 3}})
        ),
    }
    out["same_draws"] = attempt(
        lambda: {
            "default_vs_spelled": _roots(out["default"]) == _roots(out["default_spelled"]),
            "default_vs_seed_7": _roots(out["default"]) == _roots(out["seed_7"]),
            "default_vs_stream_3": _roots(out["default"]) == _roots(out["stream_3"]),
            "seed_7_vs_seed_7_stream_3": _roots(out["seed_7"]) == _roots(out["seed_7_stream_3"]),
        }
    )
    return out


@call("option.inference_literals", "WinsorInferenceSpec: the fixed fields accept one value each")
def _option_inference_literals() -> Any:
    def spec(**fields: Any) -> Any:
        return attempt(lambda: WinsorInferenceSpec(**fields))

    return {
        "default": spec(),
        "each_method": {m: spec(method=m) for m in (ROUTE, BOOTSTRAP, INFLUENCE, RANK)},
        "qualification_matching": spec(
            method=INFLUENCE, qualification="pointwise_asymptotic_influence_v1"
        ),
        "qualification_contradicting": spec(
            method=INFLUENCE, qualification="uniform_support_conditioned_v1"
        ),
        "qualification_unknown": spec(qualification="exact"),
        "replicates_1999": spec(replicates=1999),
        "replicates_2000": spec(replicates=2000),
        "replicates_1998": spec(replicates=1998),
        "status_stable": spec(status="stable"),
        "rng_other": spec(rng="MT19937"),
        "bandwidth_other": spec(bandwidth="silverman"),
        "alternative_greater": spec(alternative="greater"),
        "sampling_other": spec(sampling="clustered"),
        "numerical_policy_other": spec(numerical_policy="drop-failed-roots"),
        "unknown_field": spec(tolerance=1e-9),
        "frozen": attempt(lambda: setattr(WinsorInferenceSpec(), "seed", 3)),
    }


@call("option.support", "support: lower, upper, quantile_upper, control_mean_lower and provenance")
def _option_support() -> Any:
    frame = units(100, 9)
    top = frame["revenue"].max()

    def ranked(**support: Any) -> Any:
        return attempt(
            lambda: analyze(
                frame, percentile(0.9, RANK, support={**SUPPORT, **support}), detail="digest"
            )
        )

    def declared_support(**fields: Any) -> Any:
        return attempt(lambda: WinsorSupport(**fields))

    return {
        "lower_only": ranked(),
        "upper_above_data": ranked(upper=top + 50.0),
        "upper_at_maximum": ranked(upper=top),
        "upper_below_maximum": ranked(upper=top - 1.0),
        "lower_above_minimum": ranked(lower=frame["revenue"].min() + 1.0),
        "lower_at_minimum": ranked(lower=frame["revenue"].min()),
        "lower_negative": ranked(lower=-10.0),
        "quantile_upper": ranked(quantile_upper=40.0),
        "quantile_upper_below_observed_cutoff": ranked(quantile_upper=10.0),
        "control_mean_lower": ranked(control_mean_lower=5.0),
        "control_mean_lower_above_data": ranked(control_mean_lower=1000.0),
        "all_declared": ranked(upper=top + 50.0, quantile_upper=40.0, control_mean_lower=5.0),
        "bootstrap_with_support": attempt(
            lambda: analyze(frame, percentile(0.9, BOOTSTRAP, support=dict(SUPPORT)))
        ),
        "bootstrap_with_violated_support": attempt(
            lambda: analyze(
                frame, percentile(0.9, BOOTSTRAP, support={**SUPPORT, "upper": top - 1.0})
            )
        ),
        "fixed_cap_with_support": attempt(
            lambda: analyze(frame, {"upper_value": 20.0, "support": dict(SUPPORT)})
        ),
        "declarations": {
            "minimal": declared_support(lower=0.0, provenance=PROVENANCE),
            "provenance_missing": declared_support(lower=0.0),
            "provenance_empty": declared_support(lower=0.0, provenance=""),
            "provenance_blank": declared_support(lower=0.0, provenance="   "),
            "lower_missing": declared_support(provenance=PROVENANCE),
            "lower_infinite": declared_support(lower=-math.inf, provenance=PROVENANCE),
            "upper_below_lower": declared_support(lower=1.0, upper=0.5, provenance=PROVENANCE),
            "upper_equals_lower": declared_support(lower=1.0, upper=1.0, provenance=PROVENANCE),
            "quantile_upper_below_lower": declared_support(
                lower=1.0, quantile_upper=0.5, provenance=PROVENANCE
            ),
            "control_mean_lower_zero": declared_support(
                lower=0.0, control_mean_lower=0.0, provenance=PROVENANCE
            ),
            "control_mean_lower_above_upper": declared_support(
                lower=0.0, upper=5.0, control_mean_lower=6.0, provenance=PROVENANCE
            ),
            "control_mean_lower_above_quantile_upper": declared_support(
                lower=0.0, quantile_upper=5.0, control_mean_lower=6.0, provenance=PROVENANCE
            ),
            "sampling_other": declared_support(
                lower=0.0, provenance=PROVENANCE, sampling="clustered"
            ),
        },
    }


@call("option.alpha", "The plan's alpha on a percentile cap: default, typical, the tail threshold")
def _option_alpha() -> Any:
    frame = units()

    def at(alpha: float, w: Any = P90) -> Any:
        return attempt(
            lambda: analyze(frame, w, bind={"plan": AnalysisPlan(alpha=alpha, primary="revenue")})
        )

    return {
        "bootstrap": {
            repr(alpha): at(alpha)
            for alpha in (0.05, 0.1, 0.2, 0.01, 0.002, 0.001, 0.000999, 0.0005, 0.5, 0.999)
        },
        "influence": {
            repr(alpha): at(alpha, percentile(0.9, INFLUENCE))
            for alpha in (0.05, 0.1, 0.001, 1e-12, 1e-300, 0.999)
        },
        "rank": {
            repr(alpha): at(alpha, percentile(0.9, RANK)) for alpha in (0.05, 0.1, 0.001, 0.5)
        },
        "fixed": {repr(alpha): at(alpha, FIXED) for alpha in (0.05, 0.1, 0.001)},
        "outside": {repr(alpha): at(alpha) for alpha in (0.0, 1.0)},
        "no_plan": analyze(frame, P90),
    }


@call("option.level_split", "alpha split over two primary metrics, and the capped metric alone")
def _option_level_split() -> Any:
    frame = units(240)
    orders = MetricSpec(name="orders", type="mean", preferred_direction="increase")

    def both(w: Any, **plan: Any) -> Any:
        capped = revenue(w, preferred_direction="increase")
        return reading(
            lambda: summary(frame, [capped, orders], plan=AnalysisPlan(**plan)), metadata=True
        )

    return {
        "percentile_two_primaries": both(P90, primary=("revenue", "orders")),
        "percentile_alone": both(P90, primary="revenue"),
        "percentile_secondary": both(P90, primary="orders", secondaries=("revenue",)),
        "percentile_guardrail": both(P90, primary="orders", guardrails=("revenue",)),
        "fixed_two_primaries": both(FIXED, primary=("revenue", "orders")),
        "fixed_alone": both(FIXED, primary="revenue"),
        "fixed_guardrail": both(FIXED, primary="orders", guardrails=("revenue",)),
    }


# --------------------------------------------------------------------------------------
# route.*: the size route between the bootstrap and the analytic interval, and the pool
# sizes at which the bootstrap changes its arithmetic
# --------------------------------------------------------------------------------------


def raw_state(
    arms: Mapping[str, Sequence[float]], q: float = 0.9, method: str | None = None, **more: Any
) -> Any:
    """A typed raw state built directly, as ``raw_outcomes=`` takes it."""
    fields: dict[str, Any] = {
        "metric": "revenue",
        "study_id": "frame",
        "missingness": "error",
        "quantile": q,
        "arms": [{"group_id": group, "values": tuple(values)} for group, values in arms.items()],
        **more,
    }
    if method is not None:
        fields["inference"] = {"method": method, **dict(fields.get("inference", {}))}
    if method == RANK and "support" not in fields:
        fields["support"] = dict(SUPPORT)
    return WinsorRawState(**fields)


@call("route.size_thresholds", "executed_method at 20,000 units and 100 expected above the cutoff")
def _route_size_thresholds() -> Any:
    def routed(total: int, q: float, arms: int = 2) -> Any:
        sizes = [total // arms + (1 if index < total % arms else 0) for index in range(arms)]
        state = raw_state(
            {f"arm{index}": [1.0 + i for i in range(size)] for index, size in enumerate(sizes)}, q
        )
        return {"executed_method": state.executed_method, "counts": state.counts}

    grid = (
        (19_998, 0.9, 2),
        (19_999, 0.9, 2),
        (20_000, 0.9, 2),
        (20_001, 0.9, 3),
        (20_000, 0.99, 2),
        (20_000, 0.995, 2),
        (20_000, 0.9950001, 2),
        (20_000, 0.996, 2),
        (20_001, 0.995, 2),
        (40_000, 0.9975, 2),
        (40_000, 0.998, 4),
        (100, 0.5, 2),
    )
    out: dict[str, Any] = {
        f"n={n},q={q!r},arms={arms}": attempt(lambda n=n, q=q, arms=arms: routed(n, q, arms))
        for n, q, arms in grid
    }
    explicit = raw_state({C: [1.0, 2.0, 3.0], T: [2.0, 3.0, 5.0]}, 0.9, INFLUENCE)
    out["explicit_method_is_not_routed"] = explicit.executed_method
    return out


@call("route.analytic_at_scale", "20,000 units at p99: the default route runs influence-normal")
def _route_analytic_at_scale() -> Any:
    frame = units(20_000, 31)
    return {
        "default": analyze(frame, {"upper_percentile": 0.99}),
        "zero_inclusive": analyze(units(20_000, 32, zero=0.5), {"upper_percentile": 0.99}),
        "tail_below_100": analyze(frame.head(19_998), {"upper_percentile": 0.99}),
        "three_arms": analyze(units(21_000, 33, arms=(C, "t1", "t2")), {"upper_percentile": 0.99}),
    }


@call("route.bootstrap_pool_sizes", "Bootstrap pools around 4,000 units and above 16,384")
def _route_bootstrap_pool_sizes() -> Any:
    frame = units(16_500, 34, zero=0.2)
    positive = units(4_002, 35)
    return {
        "n=4000,q=0.9": analyze(frame.head(4_000), P90),
        "n=4002,q=0.9": analyze(frame.head(4_002), P90),
        "n=4002,q=0.8": analyze(frame.head(4_002), {"upper_percentile": 0.8}),
        "n=4002,q=0.9,positive": analyze(positive, P90),
        "n=16500,q=0.99": analyze(frame, {"upper_percentile": 0.99}),
        "n=4002,q=0.9,near_overflow": analyze(
            positive.with_columns(pl.col("revenue") * (1.7e308 / positive["revenue"].max())), P90
        ),
        "n=4010,q=0.9,gap_at_cutoff": analyze(gapped_units(), P90),
    }


def gapped_units(n: int = 4_010, high: int = 403) -> pl.DataFrame:
    """Two clusters of outcomes a hundredfold apart, the p90 cutoff two units into the upper."""
    rng = random.Random(36)
    values = [
        math.ceil(
            (100.0 if index % 10 == 0 and index // 10 < high else 1.0)
            * math.exp(0.3 * _standard_normal(rng))
            * 64
        )
        / 64
        for index in range(n)
    ]
    return pl.DataFrame(
        {
            "user_id": [f"u{index:05d}" for index in range(n)],
            "variant": [(C, T)[(index // 3) % 2] for index in range(n)],
            "revenue": values,
        }
    )


# --------------------------------------------------------------------------------------
# missing.*: every way a result comes back with a number missing
# --------------------------------------------------------------------------------------

LOW_SPEND = [float(1 + (i * 7) % 5) for i in range(40)]


@call("missing.bootstrap_replicate_failure", "Failed roots: zero share just below the percentile")
def _missing_replicate_failure() -> Any:
    near_atom = units(400, 5, zero=0.85)
    return {
        "near_zero_atom": analyze(near_atom, P90, detail="roots"),
        "near_zero_atom_influence": analyze(near_atom, percentile(0.9, INFLUENCE)),
        "near_overflow": analyze(units().with_columns(pl.col("revenue") * 1e306), P90),
        "direct_row": attempt(
            lambda: direct_row(
                raw_state({C: arm_values(near_atom, C), T: arm_values(near_atom, T)})
            )
        ),
    }


@call("missing.bootstrap_tail_unresolved", "alpha finer than 2/2000: the bootstrap tail is open")
def _missing_tail_unresolved() -> Any:
    frame = units()
    state = raw_state({C: arm_values(frame, C), T: arm_values(frame, T)})
    reference = winsor_estimation.full_procedure_bootstrap_reference(state, C, T)
    return {
        repr(alpha): attempt(
            lambda alpha=alpha: {
                "relative": bootstrap_root_interval(reference, alpha, relative=True),
                "additive": bootstrap_root_interval(reference, alpha, relative=False),
                "row": direct_row(state, alpha=alpha, reference=reference),
            }
        )
        for alpha in (0.001, 0.000999, 0.0005, 1e-12)
    }


@call("missing.endpoint_unrepresentable", "Outcomes hundreds of orders of magnitude apart")
def _missing_endpoint_unrepresentable() -> Any:
    tiny = [float(i) * 1e-300 for i in range(1, 41)]
    huge = [float(i) * 1e298 for i in range(1, 41)]
    wild = two_arms([1e-100, 1e100, 1.0, 2.0], [1e-100, 2e100, 3.0, 5.0])
    out: dict[str, Any] = {
        f"wide_spread:{method}:alpha={alpha!r}": analyze(
            wild,
            percentile(0.5, method),
            bind={"plan": AnalysisPlan(alpha=alpha, primary="revenue")},
        )
        for method in (INFLUENCE, BOOTSTRAP)
        for alpha in (0.05, 1e-300)
    }
    rng = random.Random(3)
    spread = [math.exp(rng.gauss(0.0, 0.5)) for _ in range(40)]
    far_below = two_arms([y * 1e20 for y in spread[:20]], spread[20:])
    overflowing = two_arms([1e-300, 1e300, 1.0, 2.0], [1e-300, 1.5e300, 3.0, 5.0])
    for method in (BOOTSTRAP, INFLUENCE):
        for q in (0.5, 0.9):
            out[f"ratio_rounds_to_minus_one:{method}:q={q!r}"] = analyze(
                far_below, percentile(q, method)
            )
            out[f"pilot_cutoff_overflows:{method}:q={q!r}"] = analyze(
                overflowing, percentile(q, method)
            )
    underflowing = two_arms(
        [1e-307, 1e-306, 1e-300, 1.0, 2.0, 1e100], [2e-307, 3e-306, 1e-290, 3.0, 5.0, 1e120]
    )
    for q in (0.1, 0.3):
        out[f"pilot_cutoff_underflows:q={q!r}"] = {
            method: analyze(underflowing, percentile(q, method))
            for method in (BOOTSTRAP, INFLUENCE)
        }
    for name, control, treatment in (("up", tiny, huge), ("down", huge, tiny)):
        for method in (BOOTSTRAP, INFLUENCE, RANK):
            out[f"{name}:{method}"] = analyze(two_arms(control, treatment), percentile(0.5, method))
    return out


@call("missing.rank_endpoints", "Rank sets: unbounded, undefined and empty regions by reason")
def _missing_rank_endpoints() -> Any:
    small = units(40, 9)
    control, treatment = arm_values(small, C), arm_values(small, T)

    def ranked(frame: pl.DataFrame, q: float = 0.9, alpha: float | None = None, **support: Any):
        bind = {} if alpha is None else {"plan": AnalysisPlan(alpha=alpha, primary="revenue")}
        return analyze(
            frame, percentile(q, RANK, support={**SUPPORT, **support}), bind=bind, detail="full"
        )

    return {
        "finite": ranked(small),
        "zero_control": ranked(two_arms([0.0] * 20, treatment)),
        "zero_treatment": ranked(two_arms(control, [0.0] * 20)),
        "all_zero": ranked(two_arms([0.0] * 20, [0.0] * 20)),
        "all_zero_support_zero": ranked(two_arms([0.0] * 20, [0.0] * 20), upper=0.0),
        "signed_support": ranked(
            two_arms([y - 5 for y in control], [y - 5 for y in treatment]), lower=-10.0
        ),
        "signed_support_negative_control_mean": ranked(
            two_arms([y - 20 for y in control], [y - 5 for y in treatment]), lower=-25.0
        ),
        "quantile_upper_below_data": ranked(small, quantile_upper=1.0),
        "control_mean_lower_above_data": ranked(small, control_mean_lower=1000.0),
        "two_per_arm": ranked(two_arms([1.0, 2.0], [2.0, 4.0])),
        "one_per_arm": ranked(two_arms([1.0], [2.0])),
        "alpha_1e-6": ranked(small, alpha=1e-6),
        "alpha_0.5": ranked(small, alpha=0.5),
        "median_cap": ranked(small, q=0.5),
        "with_ties": ranked(two_arms(LOW_SPEND, [y + 1 for y in LOW_SPEND])),
    }


@call("missing.fixed_cap_no_relative", "Fixed caps: an arm mean of zero or below, no variance")
def _missing_fixed_no_relative() -> Any:
    frame = units()
    control, treatment = arm_values(frame, C), arm_values(frame, T)
    return {
        "cap_at_zero": analyze(frame, {"upper_value": 0.0}),
        "cap_below_zero": analyze(frame, {"upper_value": -1.0}),
        "zero_control": analyze(two_arms([0.0] * 60, treatment), FIXED),
        "negative_control_mean": analyze(two_arms([-y for y in control], treatment), FIXED),
        "all_clipped_to_one_value": analyze(frame, {"upper_value": 0.5}),
        "floor_above_all": analyze(frame, {"lower_value": 1000.0}),
        "one_unit_per_arm": analyze(two_arms([3.0], [30.0]), FIXED),
        "two_units_per_arm": analyze(two_arms([3.0, 30.0], [4.0, 40.0]), FIXED),
    }


# --------------------------------------------------------------------------------------
# refuse.*: declarations; columns and domains; values; unsupported options; argument types
# --------------------------------------------------------------------------------------


@call("refuse.declarations", "Winsorization declarations that cannot be built")
def _refuse_declarations() -> Any:
    def spec(**fields: Any) -> Any:
        return refused(lambda: MetricSpec(**{"name": "m", **fields}))

    return {
        "no_bound": declared(),
        "no_bound_with_support": declared(support=dict(SUPPORT)),
        "upper_percentile_and_value": declared(upper_percentile=0.9, upper_value=20.0),
        "lower_percentile_and_value": declared(lower_percentile=0.1, lower_value=2.0),
        "percentiles_crossed": declared(lower_percentile=0.9, upper_percentile=0.1),
        "percentiles_equal": declared(lower_percentile=0.5, upper_percentile=0.5),
        "values_crossed": declared(lower_value=20.0, upper_value=2.0),
        "values_equal": declared(lower_value=2.0, upper_value=2.0),
        "unknown_field": declared(upper_value=20.0, clip="both"),
        "accepted_shapes": {
            "lower_percentile": declared(lower_percentile=0.1),
            "both_percentiles": declared(lower_percentile=0.1, upper_percentile=0.9),
            "percentile_and_other_side_value": declared(lower_value=2.0, upper_percentile=0.9),
            "has_percentile": [
                Winsorization(**fields).has_percentile
                for fields in ({"upper_value": 1.0}, {"lower_percentile": 0.1}, P90)
            ],
            "serialized_fixed": attempt(lambda: Winsorization(**FIXED).model_dump(mode="json")),
            "serialized_rank": attempt(
                lambda: Winsorization(**percentile(0.9, RANK)).model_dump(mode="json")
            ),
        },
        "metric_kinds": {
            kind: spec(type=kind, winsorization=FIXED, **more)
            for kind, more in (
                ("mean", {}),
                ("conversion", {}),
                ("ratio", {"numerator": "a", "denominator": "b"}),
                ("retention", {"threshold_days": 7}),
                ("quantile", {"quantile": 0.5}),
            )
        },
        "metric_kinds_percentile": {
            kind: spec(type=kind, winsorization=P90, **more)
            for kind, more in (("conversion", {}), ("quantile", {"quantile": 0.5}))
        },
    }


@call("refuse.definitions_yaml", "Warehouse definitions: winsorization on a metric that cannot cap")
def _refuse_definitions_yaml() -> Any:
    frame = units(40)

    def bound(metric: Mapping[str, Any]) -> Any:
        with warehouse(frame) as (connection, folder):
            declared_ = definition(None, metric=metric)
            return without_paths(refused(lambda: native(connection, folder, declared_)))

    return {
        "mean_fixed": bound({"winsorization": dict(FIXED)}),
        "mean_no_bound": bound({"winsorization": {}}),
        "mean_percentile_outside": bound({"winsorization": {"upper_percentile": 1.0}}),
        "mean_same_side": bound({"winsorization": {"upper_percentile": 0.9, "upper_value": 1.0}}),
        "mean_rank_without_support": bound({"winsorization": percentile(0.9, RANK, support=None)}),
        "conversion": bound({"type": "conversion", "winsorization": dict(FIXED)}),
        "mean_count_aggregation": bound({"aggregation": "count", "winsorization": dict(FIXED)}),
    }


@call("refuse.percentile_shape", "Percentile caps other than one pooled upper percentile")
def _refuse_percentile_shape() -> Any:
    frame = units()
    return {
        "lower_percentile": analyze(frame, {"lower_percentile": 0.1}),
        "both_percentiles": analyze(frame, {"lower_percentile": 0.1, "upper_percentile": 0.9}),
        "upper_percentile_lower_value": analyze(
            frame, {"lower_value": 2.0, "upper_percentile": 0.9}
        ),
        "lower_percentile_upper_value": analyze(
            frame, {"lower_percentile": 0.1, "upper_value": 20.0}
        ),
        "rank_without_support": analyze(
            frame, {"upper_percentile": 0.9, "inference": {"method": RANK}}
        ),
        "rank_above_64_per_arm": analyze(units(130, 9), percentile(0.9, RANK)),
        "rank_at_64_per_arm": analyze(units(128, 9), percentile(0.9, RANK)),
        "rank_uneven_65_and_10": analyze(
            two_arms(arm_values(units(130, 9), C), arm_values(units(20, 9), T)),
            percentile(0.9, RANK),
        ),
    }


def unsupported_requests(winsorization: Any) -> dict[str, Any]:
    """One capped metric under each design, method and view the percentile cap refuses."""
    frame = units(240)
    cuped = Method.cuped(covariates=PRE)
    linear = Method.cuped_multicovariate(
        name="linear", covariates=[PRE, CupedCovariate(name="segment", kind="categorical")]
    )

    def one(metric: MetricSpec | None = None, **options: Any) -> Any:
        bind = options.pop("bind", {})
        return reading(lambda: summary(frame, metric or revenue(winsorization), **bind), **options)

    return {
        "plain": one(),
        "design_declared": one(bind={"design": HALF}),
        "cluster": one(bind={"cluster": "cluster", "intervention_grain": "cluster"}),
        "cuped_decision": one(revenue(winsorization, decision_method=cuped)),
        "cuped_sensitivity": one(revenue(winsorization, sensitivity_methods=(cuped,))),
        "cuped_mixed_covariates": one(revenue(winsorization, decision_method=linear)),
        "prior_on_run": one(run_options={"prior": Normal(mu=0.0, sigma=0.05)}),
        "prior_on_metric": one(revenue(winsorization, prior=Normal(mu=0.0, sigma=0.05))),
        "one_sided_greater": one(
            bind={"plan": AnalysisPlan(alternative="greater", primary="revenue")}
        ),
        "one_sided_less": one(bind={"plan": AnalysisPlan(alternative="less", primary="revenue")}),
        "observational": one(
            bind={
                "design": Observational(
                    control_group=C, adjustment=AdjustmentSet(covariates=("pre_revenue",))
                )
            }
        ),
        "breakout": one(bind={"breakouts": ["segment"]}, view=View.breakout(())),
        "renamed_decision_method": one(
            run_options={"decision_method": Method.unadjusted(name="plain")}
        ),
        "second_unadjusted_method": one(
            revenue(winsorization, sensitivity_methods=(Method.unadjusted(name="again"),))
        ),
        "sequential": one(
            bind={
                "design": HALF,
                "exposure_date": "enrolled_on",
                "plan": AnalysisPlan(
                    primary="revenue", inference=InferenceSpec(kind="asymptotic_mean")
                ),
            }
        ),
        "sequential_exact": one(
            bind={
                "design": HALF,
                "exposure_date": "enrolled_on",
                "plan": AnalysisPlan(
                    primary="revenue", inference=InferenceSpec(kind="always_valid")
                ),
            }
        ),
        "panel_daily": reading(
            lambda: panel(frame, revenue(winsorization, window_days=2)), view=View.daily()
        ),
        "panel_asof": reading(
            lambda: panel(frame, revenue(winsorization, window_days=2)), view=View.asof()
        ),
        "panel_cohort": reading(
            lambda: panel(frame, revenue(winsorization, window_days=2)),
            view=View.daily(time_basis="cohort"),
        ),
        "triggered_population": one(view=View.overall(population="triggered")),
    }


def adjusted_directly(winsorization: Any) -> Any:
    """``estimate_ate`` on an observational unit-summary source with one capped metric."""
    design = Observational(control_group=C, adjustment=AdjustmentSet(covariates=("pre_revenue",)))
    source = from_unit_summary(
        units(240),
        unit="user_id",
        group="variant",
        control=C,
        metrics=[revenue(winsorization)],
        design=design,
    )
    return attempt(lambda: computation_view(estimate_ate(source, design)))


@call("refuse.percentile_unsupported", "Percentile cap under designs, methods and views it refuses")
def _refuse_percentile_unsupported() -> Any:
    out = unsupported_requests(P90)
    out["estimate_ate"] = adjusted_directly(P90)
    return out


@call("direct.panel_day_moments", "A panel source's daily moments of a capped metric")
def _direct_panel_day_moments() -> Any:
    frame = units(40, 5)

    def daily(winsorization: Any, grain: str = "daily") -> Any:
        source = from_unit_panel(
            panel_of(frame),
            unit="user_id",
            group="variant",
            date="ds",
            control=C,
            metrics=[revenue(winsorization)],
        )
        return attempt(lambda: source.moments(source.context.metrics[0], grain=grain))

    return {
        "fixed:total": daily(FIXED, "total"),
        "fixed:daily": daily(FIXED),
        "percentile:total": daily(P90, "total"),
        "percentile:daily": daily(P90),
        "percentile_collapsing:daily": daily({"lower_percentile": 0.49, "upper_percentile": 0.51}),
    }


@call("refuse.columns_and_domains", "Percentile cap: outcomes the log-kernel pilot cannot take")
def _refuse_columns_and_domains() -> Any:
    frame = units()
    control, treatment = arm_values(frame, C), arm_values(frame, T)

    def both(frame_: pl.DataFrame, q: float = 0.9, **more: Any) -> dict[str, Any]:
        return {
            "bootstrap": analyze(frame_, percentile(q, BOOTSTRAP), **more),
            "influence": analyze(frame_, percentile(q, INFLUENCE), **more),
        }

    zero_inflated = two_arms([0.0] * 54 + control[:6], [0.0] * 54 + treatment[:6])
    return {
        "negative_outcome": both(two_arms([-1.0, *control[1:]], treatment)),
        "negative_outcome_rank": analyze(
            two_arms([-1.0, *control[1:39]], treatment[:39]),
            percentile(0.9, RANK, support={"lower": -5.0, "provenance": PROVENANCE}),
        ),
        "all_zero_control": both(two_arms([0.0] * 60, treatment)),
        "one_positive_in_control": both(two_arms([0.0] * 59 + [3.0], treatment)),
        "two_positive_in_control": both(two_arms([0.0] * 58 + [3.0, 4.0], treatment), 0.99),
        "constant_positive_arm": both(two_arms([3.0] * 60, treatment)),
        "constant_everywhere": both(two_arms([3.0] * 60, [3.0] * 60)),
        "two_values_per_arm": both(two_arms([3.0, 4.0] * 30, [3.0, 5.0] * 30)),
        "cutoff_in_zero_atom": both(zero_inflated),
        "cutoff_one_rank_above_atom": both(zero_inflated, 0.91),
        "cutoff_two_ranks_above_atom": both(zero_inflated, 0.92),
        "cutoff_interpolates_from_zero": both(zero_inflated, 0.905),
        "one_unit_in_control": both(two_arms([3.0], treatment)),
        "two_units_per_arm": both(two_arms([1.0, 2.0], [2.0, 3.5])),
        "text_outcome": analyze(two_arms(["a"] * 4, ["b"] * 4), P90),
        "boolean_outcome": analyze(two_arms([True, False] * 4, [True, True] * 4), P90),
        "missing_column": refused(lambda: summary(frame.drop("revenue"), revenue(P90))),
        "duplicate_units": with_sorted(analyze(pl.concat([frame, frame.head(2)]), P90), "units"),
        "null_group": analyze(
            frame.with_columns(
                pl.when(pl.int_range(pl.len()) == 0)
                .then(None)
                .otherwise("variant")
                .alias("variant")
            ),
            P90,
        ),
        "control_only": analyze(frame.filter(pl.col("variant") == C), P90),
        "infinite_outcome": analyze(two_arms([math.inf, *control[1:]], treatment), P90),
        "nan_outcome": analyze(two_arms([math.nan, *control[1:]], treatment), P90),
        "empty_frame": analyze(frame.head(0), P90),
    }


@call("refuse.fixed_columns", "Fixed cap: the same unusable columns")
def _refuse_fixed_columns() -> Any:
    frame = units()
    control, treatment = arm_values(frame, C), arm_values(frame, T)
    return {
        "text_outcome": analyze(two_arms(["a"] * 4, ["b"] * 4), FIXED),
        "boolean_outcome": analyze(two_arms([True, False] * 4, [True, True] * 4), FIXED),
        "missing_column": refused(lambda: summary(frame.drop("revenue"), revenue(FIXED))),
        "duplicate_units": with_sorted(analyze(pl.concat([frame, frame.head(2)]), FIXED), "units"),
        "control_only": analyze(frame.filter(pl.col("variant") == C), FIXED),
        "infinite_outcome": analyze(two_arms([math.inf, *control[1:]], treatment), FIXED),
        "nan_outcome": analyze(two_arms([math.nan, *control[1:]], treatment), FIXED),
        "empty_frame": analyze(frame.head(0), FIXED),
        "negative_outcomes_are_fine": analyze(
            two_arms([-y for y in control], [-y for y in treatment]),
            {"lower_value": -20.0, "upper_value": -3.0},
        ),
    }


@call("refuse.argument_types", "Wrong argument types in the declaration and the estimators")
def _refuse_argument_types() -> Any:
    frame = units()
    state = raw_state({C: arm_values(frame, C), T: arm_values(frame, T)})

    def spec(value: Any) -> Any:
        return refused(lambda: MetricSpec(name="revenue", type="mean", winsorization=value))

    return {
        "upper_value_text": declared(upper_value="twenty"),
        "upper_value_numeric_text": declared(upper_value="20"),
        "upper_value_bool": declared(upper_value=True),
        "upper_value_none": declared(upper_value=None),
        "upper_value_decimal": declared(upper_value=Decimal("20.5")),
        "upper_value_list": declared(upper_value=[20.0]),
        "upper_percentile_text": declared(upper_percentile="high"),
        "upper_percentile_percent": declared(upper_percentile=90),
        "inference_text": declared(upper_percentile=0.9, inference=BOOTSTRAP),
        "inference_method_number": declared(upper_percentile=0.9, inference={"method": 1}),
        "support_text": declared(upper_percentile=0.9, support="nonnegative"),
        "support_lower_text": declared(
            upper_percentile=0.9, support={"lower": "zero", "provenance": PROVENANCE}
        ),
        "winsorization_number": spec(20.0),
        "winsorization_text": spec("p99"),
        "winsorization_list": spec([0.9]),
        "winsorization_true": spec(True),
        "winsorization_model": spec(Winsorization(upper_value=20.0)),
        "winsorization_empty_mapping": spec({}),
        "alpha_text": refused(lambda: winsor_estimation.joint_confidence_set(state, C, T, "0.05")),
        "raw_outcomes_mapping_of_lists": refused(
            lambda: estimate_lift(
                [metric_of(P90)], [], C, raw_outcomes={"revenue": arm_values(frame, C)}
            )
        ),
        "raw_outcomes_missing": refused(lambda: estimate_lift([metric_of(P90)], [], C)),
        "raw_arm_values_text": refused(lambda: RawArm(group_id=C, values=("a", "b"))),
        "raw_arm_values_bool": refused(lambda: RawArm(group_id=C, values=(True, False))),
        "raw_arm_values_empty": refused(lambda: RawArm(group_id=C, values=())),
        "raw_arm_values_nan": refused(lambda: RawArm(group_id=C, values=(1.0, math.nan))),
        "raw_arm_values_infinite": refused(lambda: RawArm(group_id=C, values=(1.0, math.inf))),
        "raw_arm_group_empty": refused(lambda: RawArm(group_id="", values=(1.0,))),
        "raw_arm_values_integers": attempt(lambda: RawArm(group_id=C, values=(3, 1, 2))),
        "raw_arm_values_list": attempt(lambda: RawArm(group_id=C, values=[3.0, 1.0, 2.0])),
        "raw_arm_values_unsorted": attempt(lambda: RawArm(group_id=C, values=(3.0, 1.0, 2.0))),
    }


# --------------------------------------------------------------------------------------
# direct.*: the estimator calls of ``increment.estimation.winsor``, ``increment.winsor``
# and ``estimate_lift(raw_outcomes=...)``
# --------------------------------------------------------------------------------------


def source_of(frame: Any, winsorization: Any, *more: MetricSpec, **binding: Any) -> Any:
    """A unit-summary source, as ``raw_state_from_source`` and ``unit_frame`` take it."""
    options = {"unit": "user_id", "group": "variant", "control": C, **binding}
    return from_unit_summary(frame, metrics=[revenue(winsorization), *more], **options)


def metric_of(winsorization: Any) -> Any:
    """The compiled metric a source holds for one capped ``revenue`` declaration."""
    return source_of(two_arms([1.0, 2.0], [2.0, 3.0]), winsorization).context.metrics[0]


def row_record(row: Any, detail: str = "digest") -> dict[str, Any]:
    """A lift row built outside ``run``: its fields, its test and its confidence set."""
    return {
        "fields": {
            name: getattr(row, name) for name in type(row).model_fields if name != "confidence_set"
        },
        "p_value": attempt(row.p_value),
        "stat_sig": attempt(row.stat_sig),
        "set": attempt(lambda: set_view(row.confidence_set, detail)),
    }


def direct_row(state: Any, *, detail: str = "digest", **options: Any) -> dict[str, Any]:
    """``estimate_winsor_lift`` on a raw state for treatment against control."""
    return row_record(estimate_winsor_lift(state, C, T, **options), detail)


def computation_view(computation: Any, detail: str = "digest") -> dict[str, Any]:
    """What ``estimate_lift`` returns: rows, retained evidence, failures and advisories."""
    return {
        "results": [row_record(row, detail) for row in computation.results],
        "evidence": computation.evidence,
        "failures": computation.failures,
        "advisories": computation.advisories,
    }


def pool(frame: pl.DataFrame, q: float = 0.9, method: str | None = None, **more: Any) -> Any:
    """The raw state of a unit frame's ``revenue``, every arm in the cutoff pool."""
    arms = {arm: arm_values(frame, arm) for arm in frame["variant"].unique(maintain_order=True)}
    return raw_state(arms, q, method, **more)


@call("direct.raw_state_from_source", "raw_state_from_source and unit_frame(outcome_stage=...)")
def _direct_raw_state_from_source() -> Any:
    frame = units(12, 3)

    def captured(backend: str, winsorization: Any = P90, **binding: Any) -> Any:
        source = source_of(table(frame, backend), winsorization, **binding)
        metric = source.context.metrics[0]
        state = winsor_estimation.raw_state_from_source(source, metric)
        return {
            "state": state_view(state, "full"),
            "raw_frame": source.unit_frame(metric, outcome_stage="raw"),
            "transformed_frame": source.unit_frame(metric),
            "json_round_trip": WinsorRawState.model_validate_json(state.model_dump_json()) == state,
            "pickle_round_trip": pickle.loads(pickle.dumps(state)) == state,
        }

    def after_mutation() -> Any:
        native = frame.to_pandas()
        source = source_of(native, P90)
        metric = source.context.metrics[0]
        before = winsor_estimation.raw_state_from_source(source, metric)
        native.loc[0, "revenue"] = 999.0
        return winsor_estimation.raw_state_from_source(source, metric) == before

    def staged(stage: str, winsorization: Any = P90, **binding: Any) -> Any:
        source = source_of(frame, winsorization, **binding)
        return source.unit_frame(source.context.metrics[0], outcome_stage=stage)

    with_null = two_arms([None, 1.0, 2.0, 4.0], [2.0, 3.0, 5.0, 9.0])

    def missing(policy: str) -> Any:
        source = from_unit_summary(
            with_null,
            unit="user_id",
            group="variant",
            control=C,
            metrics=[revenue(P90, missing=policy)],
        )
        metric = source.context.metrics[0]
        return {
            "state": state_view(winsor_estimation.raw_state_from_source(source, metric), "full"),
            "account": source.missing_value_account(metric),
        }

    def panel_source() -> Any:
        source = from_unit_panel(
            panel_of(units(12, 3)),
            unit="user_id",
            group="variant",
            date="ds",
            control=C,
            metrics=[revenue(P90)],
        )
        return winsor_estimation.raw_state_from_source(source, source.context.metrics[0])

    return {
        "polars": attempt(lambda: captured("polars")),
        "pandas": attempt(lambda: captured("pandas")),
        "pyarrow": attempt(lambda: captured("pyarrow")),
        "rank_with_support": attempt(lambda: captured("polars", percentile(0.9, RANK))),
        "experiment_id": attempt(lambda: captured("polars", experiment_id="checkout-7")),
        "snapshot_survives_caller_mutation": attempt(after_mutation),
        "unknown_stage": attempt(lambda: staged("clipped")),
        "raw_stage_with_covariates": attempt(
            lambda: source_of(frame, P90).unit_frame(
                metric_of(P90), covariates=("pre_revenue",), outcome_stage="raw"
            )
        ),
        "raw_stage_on_fixed_cap": attempt(lambda: staged("raw", FIXED)),
        "transformed_stage_on_fixed_cap": attempt(lambda: staged("transformed", FIXED)),
        "fixed_cap_metric": attempt(lambda: captured("polars", FIXED)),
        "lower_percentile_metric": attempt(lambda: captured("polars", {"lower_percentile": 0.1})),
        "rank_without_support": attempt(
            lambda: captured("polars", {"upper_percentile": 0.9, "inference": {"method": RANK}})
        ),
        "clustered_source": attempt(
            lambda: captured("polars", cluster="cluster", intervention_grain="cluster")
        ),
        "observational_source": attempt(
            lambda: winsor_estimation.raw_state_from_source(
                from_unit_summary(
                    frame,
                    unit="user_id",
                    group="variant",
                    control=C,
                    metrics=[revenue(P90)],
                    design=Observational(
                        control_group=C, adjustment=AdjustmentSet(covariates=("pre_revenue",))
                    ),
                ),
                metric_of(P90),
            )
        ),
        "metric_from_another_source": attempt(
            lambda: winsor_estimation.raw_state_from_source(
                source_of(frame, P90), metric_of({"upper_percentile": 0.8})
            )
        ),
        "missing_zero": attempt(lambda: missing("zero")),
        "missing_skip": attempt(lambda: missing("skip")),
        "missing_error": attempt(lambda: missing("error")),
        "panel_source": attempt(panel_source),
    }


@call("direct.raw_state_from_frame", "raw_state_from_frame: rows it accepts and refuses")
def _direct_raw_state_from_frame() -> Any:
    source = source_of(units(12, 3), P90)
    metric, context = source.context.metrics[0], source.context

    def built(rows: Mapping[str, Sequence[Any]], backend: str = "polars", **options: Any) -> Any:
        if backend == "pandas-object":
            frame = pd.DataFrame(
                {name: pd.Series(list(v), dtype=object) for name, v in rows.items()}
            )
            frame["y"] = frame["y"].astype(float)
        else:
            frame = table(pl.DataFrame(dict(rows), strict=False), backend)
        return attempt(
            lambda: state_view(
                winsor_estimation.raw_state_from_frame(
                    frame,
                    metric,
                    context=context,
                    **{"population": "assigned", "missingness": "error", **options},
                ),
                "full",
            )
        )

    good = {"unit_id": [1, 2, 3, 4], "group_id": ["b", "a", "b", "a"], "y": [4.0, 1.0, 2.0, 3.0]}
    return {
        "polars": built(good),
        "pandas": built(good, "pandas"),
        "pyarrow": built(good, "pyarrow"),
        "triggered": built(good, population="triggered", missingness="zero"),
        "integer_outcomes_and_labels": built({**good, "group_id": [1, 0, 1, 0], "y": [4, 1, 2, 3]}),
        "text_unit_ids": built({**good, "unit_id": ["a", "b", "c", "d"]}),
        "duplicate_unit": built({**good, "unit_id": [1, 1, 3, 4]}),
        "duplicate_text_unit": built({**good, "unit_id": ["a", "a", "c", "d"]}),
        "duplicate_unit_pandas": built({**good, "unit_id": [1, 1, 3, 4]}, "pandas"),
        "null_unit": built({**good, "unit_id": [1, None, 3, 4]}),
        "null_unit_pandas": built({**good, "unit_id": ["a", None, "c", "d"]}, "pandas"),
        "null_unit_pandas_object": built(
            {**good, "unit_id": ["a", None, "c", "d"]}, "pandas-object"
        ),
        "null_group_pandas_object": built(
            {**good, "group_id": ["b", None, "b", "a"]}, "pandas-object"
        ),
        "pandas_object": built(good, "pandas-object"),
        "null_group": built({**good, "group_id": ["b", None, "b", "a"]}),
        "null_outcome": built({**good, "y": [4.0, None, 2.0, 3.0]}),
        "nan_outcome": built({**good, "y": [4.0, math.nan, 2.0, 3.0]}),
        "infinite_outcome": built({**good, "y": [4.0, math.inf, 2.0, 3.0]}),
        "decimal_outcomes": built(
            {**good, "y": [Decimal("4.5"), Decimal(1), Decimal(2), Decimal(3)]}
        ),
        "one_arm": built({**good, "group_id": ["a"] * 4}),
        "missing_column": built({"unit_id": [1, 2], "group_id": ["a", "b"]}),
        "missingness_empty": built(good, missingness=""),
        "population_other": built(good, population="exposed"),
        "preflight_other_metric": attempt(
            lambda: winsor_estimation.winsor_preflight(
                metric_of({"upper_percentile": 0.8}), context
            )
        ),
        "preflight": attempt(lambda: winsor_estimation.winsor_preflight(metric, context)),
        "validate_fixed_cap": attempt(
            lambda: winsor_estimation.validate_winsor_metric(metric_of(FIXED))
        ),
        "validate_uncapped": attempt(
            lambda: winsor_estimation.validate_winsor_metric(metric_of(None))
        ),
    }


@call("direct.estimate_lift_raw", "estimate_lift(raw_outcomes=...): options and refusals")
def _direct_estimate_lift_raw() -> Any:
    frame = units(90, 6, arms=(C, T, "t2"))
    state = pool(frame)
    metric = metric_of(P90)

    def estimated(*, metrics: Any = None, raw: Any = None, **options: Any) -> Any:
        return attempt(
            lambda: computation_view(
                estimate_lift(
                    metrics or [metric],
                    [],
                    C,
                    raw_outcomes={"revenue": state} if raw is None else raw,
                    **options,
                )
            )
        )

    other = WinsorRawState(**{**state.model_dump(), "study_id": "other"})
    triggered = WinsorRawState(**{**state.model_dump(), "population": "triggered"})
    second = MetricSpec(name="spend", value_column="revenue", winsorization=P90)
    second_metric = source_of(units(8), None, second).context.metrics[1]
    spend = WinsorRawState(**{**state.model_dump(), "metric": "spend"})
    return {
        "default": estimated(),
        "alpha_0.1": estimated(alpha=0.1),
        "null_lift_0.1": estimated(null_lift=0.1),
        "null_abs_1": estimated(null_abs=1.0),
        "preferred_direction": estimated(preferred_direction="decrease"),
        "named_method": estimated(methods=[Method.unadjusted(name="plain")]),
        "two_methods": estimated(
            methods=[Method.unadjusted(name="plain"), Method.unadjusted(name="again")],
            method_roles={"plain": "decision", "again": "sensitivity"},
        ),
        "no_methods": estimated(methods=[]),
        "control_other_arm": attempt(
            lambda: computation_view(
                estimate_lift([metric], [], "t2", raw_outcomes={"revenue": state})
            )
        ),
        "control_absent": attempt(
            lambda: estimate_lift([metric], [], "holdout", raw_outcomes={"revenue": state})
        ),
        "two_percentile_metrics": estimated(
            metrics=[metric, second_metric], raw={"revenue": state, "spend": spend}
        ),
        "refused": {
            "cluster": estimated(cluster="cluster"),
            "prior": estimated(prior=Normal(mu=0.0, sigma=0.05)),
            "alternative_greater": estimated(alternative="greater"),
            "cuped_method": estimated(methods=[Method.cuped(covariates=PRE)]),
            "metric_name_differs": estimated(metrics=[second_metric], raw={"spend": state}),
            "quantile_differs": estimated(metrics=[metric_of({"upper_percentile": 0.8})]),
            "support_differs": estimated(
                metrics=[metric_of(percentile(0.9, support=dict(SUPPORT)))]
            ),
            "seed_differs": estimated(metrics=[metric_of(percentile(0.9, inference={"seed": 7}))]),
            "method_differs": estimated(metrics=[metric_of(percentile(0.9, INFLUENCE))]),
            "studies_differ": estimated(
                metrics=[metric, second_metric],
                raw={
                    "revenue": state,
                    "spend": WinsorRawState(**{**spend.model_dump(), "study_id": "other"}),
                },
            ),
            "populations_differ": estimated(
                metrics=[metric, second_metric],
                raw={"revenue": triggered, "spend": spend},
            ),
            "state_for_another_metric_only": estimated(raw={"spend": spend}),
            "lower_percentile_metric": estimated(metrics=[metric_of({"lower_percentile": 0.1})]),
            "fixed_cap_metric_without_summary": estimated(metrics=[metric_of(FIXED)]),
            "other_study_alone_is_fine": estimated(raw={"revenue": other}),
        },
    }


@call("direct.estimate_lift_mixed", "estimate_lift mixing a percentile metric with summary rows")
def _direct_estimate_lift_mixed() -> Any:
    frame = units(90, 6)
    orders = MetricSpec(name="orders", type="mean")
    source = source_of(frame, P90, orders)
    capped, plain = source.context.metrics
    state = winsor_estimation.raw_state_from_source(source, capped)
    rows = source.moments(plain)
    fixed_source = source_of(frame, FIXED)
    fixed = fixed_source.context.metrics[0]
    fixed_rows = fixed_source.moments(fixed)

    def mixed(summary_rows: Any = None, **options: Any) -> Any:
        return attempt(
            lambda: computation_view(
                estimate_lift(
                    [capped, plain],
                    rows if summary_rows is None else summary_rows,
                    C,
                    raw_outcomes={"revenue": state},
                    **options,
                )
            )
        )

    return {
        "summary_rows": rows,
        "assigned": mixed(summary_population="assigned"),
        "population_missing": mixed(),
        "population_triggered": mixed(summary_population="triggered"),
        "population_unknown": mixed(summary_population="exposed"),
        "rows_as_frame": mixed(pl.DataFrame(rows), summary_population="assigned"),
        "rows_as_one_use_iterable": mixed(iter(rows), summary_population="assigned"),
        "rows_without_experiment_id": mixed(
            [{k: v for k, v in row.items() if k != "experiment_id"} for row in rows],
            summary_population="assigned",
        ),
        "frame_without_experiment_id": mixed(
            pl.DataFrame(rows).drop("experiment_id"), summary_population="assigned"
        ),
        "rows_of_another_study": mixed(
            [{**row, "experiment_id": "other"} for row in rows], summary_population="assigned"
        ),
        "fixed_cap_rows": attempt(lambda: computation_view(estimate_lift([fixed], fixed_rows, C))),
        "fixed_cap_metadata_on_one_arm": attempt(
            lambda: computation_view(
                estimate_lift(
                    [fixed],
                    [
                        fixed_rows[0],
                        {**fixed_rows[1], **{k: None for k in fixed_rows[1] if "winsor" in k}},
                    ],
                    C,
                )
            )
        ),
        "fixed_cap_bounds_differ_by_arm": attempt(
            lambda: computation_view(
                estimate_lift(
                    [fixed], [fixed_rows[0], {**fixed_rows[1], "winsor_upper_bound": 25.0}], C
                )
            )
        ),
        "ordinary_only_needs_no_population": attempt(
            lambda: computation_view(estimate_lift([plain], rows, C))
        ),
        "percentile_summary_rows_without_raw": attempt(
            lambda: computation_view(estimate_lift([capped], source.moments(capped), C))
        ),
        "percentile_rows_declared_fixed": attempt(
            lambda: computation_view(estimate_lift([metric_of(FIXED)], source.moments(capped), C))
        ),
    }


@call("direct.references", "build_winsor_references, winsor_references= and winsor_lift_parts")
def _direct_references() -> Any:
    frame = units(90, 6, arms=(C, T, "t2"))
    metric = metric_of(P90)
    out: dict[str, Any] = {}
    for method in (None, INFLUENCE, RANK):
        state = pool(frame.head(60 if method == RANK else 90), 0.9, method)
        references = winsor_estimation.build_winsor_references(state, C, (T, "t2"))
        out[method or "default"] = {
            "references": {
                group: reference_view(reference) for group, reference in references.items()
            },
            "parts": attempt(
                lambda state=state, references=references: _parts(
                    winsor_estimation.winsor_lift_parts(
                        state, C, T, alpha=0.05, reference=references.get(T)
                    )
                )
            ),
        }
    state = pool(frame)
    references = winsor_estimation.build_winsor_references(state, C, (T, "t2"))
    other_state = pool(frame.head(60))
    out["stored_references_reused"] = attempt(
        lambda: computation_view(
            estimate_lift(
                [metric],
                [],
                C,
                raw_outcomes={"revenue": state},
                winsor_references={("revenue", g): r for g, r in references.items()},
            )
        )
    )
    out["refused"] = {
        "reference_of_another_pool": refused(
            lambda: estimate_winsor_lift(other_state, C, T, reference=references[T])
        ),
        "reference_of_another_contrast": refused(
            lambda: estimate_winsor_lift(state, C, T, reference=references["t2"])
        ),
        "reference_given_to_rank": refused(
            lambda: estimate_winsor_lift(
                pool(frame.head(60), 0.9, RANK), C, T, reference=references[T]
            )
        ),
        "influence_reference_for_bootstrap_state": refused(
            lambda: estimate_winsor_lift(
                state,
                C,
                T,
                reference=winsor_estimation.influence_reference(pool(frame, 0.9, INFLUENCE), C, T),
            )
        ),
        "no_treatments": refused(lambda: winsor_estimation.build_winsor_references(state, C, ())),
        "control_among_treatments": refused(
            lambda: winsor_estimation.build_winsor_references(state, C, (C, T))
        ),
        "repeated_treatment": refused(
            lambda: winsor_estimation.build_winsor_references(state, C, (T, T))
        ),
        "unknown_treatment": refused(
            lambda: winsor_estimation.build_winsor_references(state, C, ("holdout",))
        ),
        "unknown_control": refused(
            lambda: winsor_estimation.build_winsor_references(state, "holdout", (T,))
        ),
        "influence_no_treatments": refused(
            lambda: winsor_estimation.build_winsor_references(pool(frame, 0.9, INFLUENCE), C, ())
        ),
    }
    return out


def _parts(parts: Any) -> dict[str, Any]:
    return {
        "cutoff": parts.cutoff,
        "control_n_upper": parts.control_n_upper,
        "treatment_n_upper": parts.treatment_n_upper,
        "control_n": parts.control_n,
        "treatment_n": parts.treatment_n,
        "region": set_view(parts.region),
    }


@call("direct.bootstrap_reference", "The bootstrap reference, its pilot and its inversion")
def _direct_bootstrap_reference() -> Any:
    frame = units(60, 8, zero=0.2)
    state = pool(frame)
    reference = winsor_estimation.full_procedure_bootstrap_reference(state, C, T)
    return {
        "reference": reference_view(reference, "full"),
        "state": state_view(state, "full"),
        "pilot": attempt(lambda: winsor_estimation.fit_positive_log_pilot(state)),
        "zero_counts": attempt(lambda: raw_arm_zero_counts(state)),
        "bandwidth": attempt(lambda: positive_log_bandwidth(reference.pilots[0].log_centers)),
        "bandwidth_two_points": attempt(lambda: positive_log_bandwidth((0.0, 1.0))),
        "bandwidth_one_point": attempt(lambda: positive_log_bandwidth((0.0,))),
        "point": attempt(lambda: bootstrap_point(reference)),
        "sets": {
            repr(alpha): attempt(
                lambda alpha=alpha: set_view(
                    winsor_estimation.bootstrap_confidence_set(reference, alpha)
                )
            )
            for alpha in (0.05, 0.1, 0.5, 0.001, 0.0009, 0.0, 1.0, -0.1)
        },
        "default_alpha": attempt(
            lambda: winsor_estimation.bootstrap_confidence_set(reference).alpha
        ),
        "atom_check": {
            "zeros_below_cutoff_rank": refused(lambda: refuse_cutoff_in_zero_atom(state, 10)),
            "zeros_at_cutoff_rank": refused(lambda: refuse_cutoff_in_zero_atom(state, 53)),
            "zeros_above_cutoff_rank": refused(lambda: refuse_cutoff_in_zero_atom(state, 54)),
        },
        "row_with_all_zero_arm": attempt(
            lambda: direct_row(raw_state({C: [0.0] * 5, T: [1.0, 2.0, 3.0, 5.0, 8.0]}))
        ),
        "refused": {
            "same_arm": refused(
                lambda: winsor_estimation.full_procedure_bootstrap_reference(state, C, C)
            ),
            "unknown_arm": refused(
                lambda: winsor_estimation.full_procedure_bootstrap_reference(state, C, "t9")
            ),
            "influence_state": refused(
                lambda: winsor_estimation.full_procedure_bootstrap_reference(
                    pool(frame, 0.9, INFLUENCE), C, T
                )
            ),
            "rank_state": refused(
                lambda: winsor_estimation.full_procedure_bootstrap_reference(
                    pool(frame, 0.9, RANK), C, T
                )
            ),
        },
    }


@call("direct.influence_reference", "The analytic reference, its interval, test and variance")
def _direct_influence_reference() -> Any:
    frame = units(60, 8, zero=0.2)
    state = pool(frame, 0.9, INFLUENCE)
    reference = winsor_estimation.influence_reference(state, C, T)
    arms = {
        C: winsor_estimation.InfluenceArm(n=400, weight=0.4, mean=9.0, variance=30.0, cdf=0.92),
        T: winsor_estimation.InfluenceArm(n=600, weight=0.6, mean=10.0, variance=36.0, cdf=0.88),
    }

    def variance(contrast: str = "log_ratio", **changes: Any) -> Any:
        options = {"cutoff": 24.0, "density": 0.01, "contrast": contrast, **changes}
        return attempt(
            lambda: _variance(
                winsor_estimation.influence_variance(
                    options.pop("arms", arms),
                    options.pop("control", C),
                    options.pop("treatment", T),
                    **options,
                )
            )
        )

    def studentized(contrast: str = "log_ratio", **changes: Any) -> Any:
        options = {"density": 0.01, "contrast": contrast, **changes}
        return attempt(
            lambda: winsor_estimation.influence_studentization(
                options.pop("state", state),
                options.pop("control", C),
                options.pop("treatment", T),
                **options,
            )
        )

    def arm(**fields: Any) -> Any:
        base = {"n": 10, "weight": 0.5, "mean": 1.0, "variance": 1.0, "cdf": 0.9}
        return refused(lambda: winsor_estimation.InfluenceArm(**{**base, **fields}))

    return {
        "reference": reference_view(reference, "full"),
        "sets": {
            repr(alpha): attempt(
                lambda alpha=alpha: set_view(
                    winsor_estimation.influence_confidence_set(reference, alpha)
                )
            )
            for alpha in (0.05, 0.1, 0.999, 1e-12, 5e-324, 0.0, 1.0)
        },
        "intervals": {
            repr(alpha): attempt(
                lambda alpha=alpha: {
                    "relative": influence_interval(reference, alpha, relative=True),
                    "additive": influence_interval(reference, alpha, relative=False),
                }
            )
            for alpha in (0.05, 1e-300)
        },
        "p_values": {
            f"{scale}:{null!r}": attempt(
                lambda null=null, scale=scale: influence_p_value(
                    reference, null, relative=scale == "relative"
                )
            )
            for scale in ("relative", "additive")
            for null in (0.0, 0.1, -0.5, -1.0, -2.0, 10.0)
        },
        "point": attempt(lambda: bootstrap_point(reference)),
        "variance": {
            "log_ratio": variance(),
            "difference": variance("difference"),
            "third_arm": variance(
                arms={
                    C: winsor_estimation.InfluenceArm(
                        n=250, weight=0.25, mean=9.0, variance=30.0, cdf=0.92
                    ),
                    T: winsor_estimation.InfluenceArm(
                        n=250, weight=0.25, mean=10.0, variance=36.0, cdf=0.88
                    ),
                    "t2": winsor_estimation.InfluenceArm(
                        n=500, weight=0.5, mean=11.0, variance=40.0, cdf=0.9
                    ),
                }
            ),
            "same_arm": variance(treatment=C),
            "unknown_arm": variance(treatment="t9"),
            "unknown_contrast": variance("ratio"),
            "infinite_cutoff": variance(cutoff=math.inf),
            "zero_density": variance(density=0.0),
            "infinite_density": variance(density=math.inf),
            "weights_off_allocation": variance(
                arms={
                    **arms,
                    C: winsor_estimation.InfluenceArm(
                        n=400, weight=0.5, mean=9.0, variance=30.0, cdf=0.92
                    ),
                }
            ),
            "nonpositive_mean_log_ratio": variance(
                arms={
                    **arms,
                    C: winsor_estimation.InfluenceArm(
                        n=400, weight=0.4, mean=0.0, variance=30.0, cdf=0.92
                    ),
                }
            ),
            "nonpositive_mean_difference": variance(
                "difference",
                arms={
                    **arms,
                    C: winsor_estimation.InfluenceArm(
                        n=400, weight=0.4, mean=0.0, variance=30.0, cdf=0.92
                    ),
                },
            ),
        },
        "arm_validation": {
            "valid": arm(),
            "n_zero": arm(n=0),
            "n_bool": arm(n=True),
            "n_float": arm(n=10.0),
            "weight_zero": arm(weight=0.0),
            "weight_one": arm(weight=1.0),
            "weight_above_one": arm(weight=1.5),
            "variance_negative": arm(variance=-1.0),
            "variance_zero": arm(variance=0.0),
            "cdf_above_one": arm(cdf=1.5),
            "cdf_ends": [arm(cdf=0.0), arm(cdf=1.0)],
            "mean_nan": arm(mean=math.nan),
        },
        "studentization": {
            "log_ratio": studentized(),
            "difference": studentized("difference"),
            "scaled_density_of_reference": studentized(
                density=reference.scaled_density / reference.observed_cutoff
            ),
            "same_arm": studentized(treatment=C),
            "unknown_arm": studentized(treatment="t9"),
            "unknown_contrast": studentized("ratio"),
            "zero_density": studentized(density=0.0),
            "infinite_density": studentized(density=math.inf),
            "zero_control_mean": studentized(
                state=raw_state({C: [0.0, 0.0, 0.0], T: [1.0, 2.0, 5.0]})
            ),
            "zero_control_mean_difference": studentized(
                "difference", state=raw_state({C: [0.0, 0.0, 0.0], T: [1.0, 2.0, 5.0]})
            ),
            "one_unit_arm": studentized(state=raw_state({C: [1.0], T: [1.0, 2.0, 5.0]})),
            "overflowing_scores": studentized(
                "difference", state=raw_state({C: [1e200, 2e200, 9e200], T: [1e200, 3e200, 8e200]})
            ),
        },
        "refused": {
            "same_arm": refused(lambda: winsor_estimation.influence_reference(state, C, C)),
            "unknown_arm": refused(lambda: winsor_estimation.influence_reference(state, C, "t9")),
            "bootstrap_state": refused(
                lambda: winsor_estimation.influence_reference(pool(frame), C, T)
            ),
        },
    }


def _variance(value: Any) -> dict[str, float]:
    return {
        "fixed": value.fixed,
        "cutoff": value.cutoff,
        "cross": value.cross,
        "total": value.total,
    }


@call("direct.rank_projection", "joint_confidence_set, project_bands and pooled_max_error")
def _direct_rank_projection() -> Any:
    frame = units(24, 8, zero=0.2)
    state = pool(frame, 0.75, RANK)
    band = winsor_estimation.RankBand

    def projected(lower: float, upper: float, state_: Any = state, **options: Any) -> Any:
        return attempt(
            lambda: winsor_estimation.project_bands(
                state_,
                options.pop("control", C),
                options.pop("treatment", T),
                [
                    band((lower,) * len(arm.values), (upper,) * len(arm.values), 0.01, "literal")
                    for arm in state_.arms
                ][: options.pop("bands", None)],
                **options,
            )
        )

    return {
        "state": state_view(state, "full"),
        "sets": {
            repr(alpha): attempt(
                lambda alpha=alpha: set_view(
                    winsor_estimation.joint_confidence_set(state, C, T, alpha), "digest"
                )
            )
            for alpha in (0.05, 0.1, 0.01, 0.9, 1e-12, 5e-324, 0.0, 1.0)
        },
        "reversed_contrast": attempt(
            lambda: set_view(winsor_estimation.joint_confidence_set(state, T, C))
        ),
        "three_arms": attempt(
            lambda: set_view(
                winsor_estimation.joint_confidence_set(
                    pool(units(36, 8, arms=(C, T, "t2")), 0.75, RANK), C, "t2"
                )
            )
        ),
        "projection": {
            "full_bands": projected(0.0, 1.0),
            "full_bands_capped": projected(0.0, 1.0, cutoff_upper=30.0),
            "narrow_bands": projected(0.2, 0.8),
            "narrow_bands_capped": projected(0.2, 0.8, cutoff_upper=30.0),
            "cutoff_upper_below_support": projected(0.0, 1.0, cutoff_upper=-1.0),
            "cutoff_upper_nan": projected(0.0, 1.0, cutoff_upper=math.nan),
            "one_band_missing": projected(0.0, 1.0, bands=1),
            "same_arm": projected(0.0, 1.0, treatment=C),
            "without_support": projected(0.0, 1.0, pool(frame, 0.75)),
            "band_of_other_size": attempt(
                lambda: winsor_estimation.project_bands(
                    state, C, T, [band((0.0,), (1.0,), 0.01, "literal")] * 2
                )
            ),
        },
        "band_validation": {
            "empty": refused(lambda: band((), (), 0.01, "literal")),
            "lengths_differ": refused(lambda: band((0.0,), (1.0, 1.0), 0.01, "literal")),
            "error_one": refused(lambda: band((0.0,), (1.0,), 1.0, "literal")),
            "error_negative": refused(lambda: band((0.0,), (1.0,), -0.1, "literal")),
            "valid": attempt(lambda: band((0, 0.1), (0.9, 1), 0.0, "literal")),
        },
        "pooled_max_error": {
            f"q={q!r},counts={counts}": attempt(
                lambda q=q, counts=counts: winsor_estimation.pooled_max_error(q, counts)
            )
            for q, counts in (
                (0.9, (20, 20)),
                (0.99, (10, 10, 10)),
                (0.5, (1,)),
                (0.9, (5000,)),
                (0.0, (20,)),
                (1.0, (20,)),
                (0.9, ()),
                (0.9, (0, 20)),
            )
        },
        "refused": {
            "bootstrap_state": refused(
                lambda: winsor_estimation.joint_confidence_set(pool(frame, 0.75), C, T)
            ),
            "same_arm": refused(lambda: winsor_estimation.joint_confidence_set(state, C, C)),
            "unknown_arm": refused(lambda: winsor_estimation.joint_confidence_set(state, C, "t9")),
        },
    }


@call("direct.permutation_test", "conditional_permutation_test: exact, randomized, seed and stream")
def _direct_permutation_test() -> Any:
    small = pool(units(16, 8), 0.75)
    large = pool(units(60, 8), 0.9)
    test = winsor_estimation.conditional_permutation_test

    def tested(state: Any, control: str = C, treatment: str = T, **options: Any) -> Any:
        def run_test() -> dict[str, Any]:
            result = test(state, control, treatment, **options)
            return {
                **{
                    name: getattr(result, name)
                    for name in type(result).model_fields
                    if name != "raw"
                },
                "p_value": result.p_value,
                "raw_is_input": result.raw == state,
            }

        return attempt(run_test)

    edge = [1.0, 50.0]
    return {
        "exact_8_and_8": tested(small),
        "exact_ignores_seed": tested(small, seed=7, stream=3),
        "exact_reversed": tested(small, T, C),
        "exact_99681_assignments": tested(
            raw_state({C: edge, T: [float(1 + i % 17) for i in range(445)]}, 0.9)
        ),
        "randomized_100128_assignments": tested(
            raw_state({C: edge, T: [float(1 + i % 17) for i in range(446)]}, 0.9)
        ),
        "randomized_default": tested(large),
        "randomized_default_spelled": tested(large, seed=2729, stream=0),
        "randomized_seed_7": tested(large, seed=7),
        "randomized_stream_3": tested(large, stream=3),
        "randomized_seed_0": tested(large, seed=0),
        "randomized_strong_effect": tested(
            raw_state(
                {C: [float(1 + i % 7) for i in range(30)], T: [float(9 + i % 7) for i in range(30)]}
            )
        ),
        "three_arm_pool": tested(pool(units(24, 8, arms=(C, T, "t2")), 0.75), C, "t2"),
        "identical_arms": tested(
            raw_state({C: [1.0, 2.0, 3.0, 9.0], T: [1.0, 2.0, 3.0, 9.0]}, 0.75)
        ),
        "all_zero": tested(raw_state({C: [0.0] * 4, T: [0.0] * 4}, 0.75)),
        "negative_outcomes": tested(raw_state({C: [-3.0, -1.0, 2.0], T: [-2.0, 4.0, 5.0]}, 0.5)),
        "rank_state": tested(pool(units(16, 8), 0.75, RANK)),
        "refused": {
            "same_arm": tested(small, C, C),
            "unknown_arm": tested(small, C, "t9"),
            "seed_negative": tested(small, seed=-1),
            "stream_negative": tested(small, stream=-1),
            "seed_positional": refused(lambda: test(small, C, T, 7)),
        },
    }


@call("direct.row_tests", "p_value() and stat_sig() of a row built outside run()")
def _direct_row_tests() -> Any:
    frame = units(120, 5)
    strong = units(120, 5, effect=1.5)
    out: dict[str, Any] = {}
    for method in (None, INFLUENCE, RANK):
        name = method or "default"
        sized = (lambda f: f.head(100)) if method == RANK else (lambda f: f)
        for label, data in (("weak", frame), ("strong", strong)):
            state = pool(sized(data), 0.9, method)
            out[f"{name}:{label}"] = {
                "null_0": attempt(lambda state=state: direct_row(state)),
                "null_lift_0.5": attempt(lambda state=state: direct_row(state, null_lift=0.5)),
                "null_lift_-1": attempt(lambda state=state: direct_row(state, null_lift=-1.0)),
                "null_abs_2": attempt(lambda state=state: direct_row(state, null_abs=2.0)),
                "alpha_0.2": attempt(lambda state=state: direct_row(state, alpha=0.2)),
                "sensitivity_role": attempt(
                    lambda state=state: direct_row(state, method="again", method_role="sensitivity")
                ),
            }
    return out


# --------------------------------------------------------------------------------------
# state.*: what a row keeps between calls. A saved row is re-inverted at other levels
# from its stored roots; an edited or stale one must be refused.
# --------------------------------------------------------------------------------------


def brief_row(row: Any) -> dict[str, Any]:
    """The interval-bearing fields of a row and a digest of the roots it carries."""
    region = row.confidence_set
    reference = region.reference
    return {
        "lift": row.lift,
        "abs": (row.abs_diff, row.abs_lb, row.abs_ub, row.abs_alpha),
        "relative": region.relative,
        "additive": region.additive,
        "cutoff": region.cutoff,
        "alpha": region.alpha,
        "level": region.level,
        "p_value": attempt(row.p_value),
        "stat_sig": attempt(row.stat_sig),
        "failure_code": row.failure_code,
        "roots_sha256": digest(reference.log_relative.roots)["sha256"]
        if isinstance(reference, BootstrapReference)
        else None,
        "reference": reference if isinstance(reference, RankReference) else None,
    }


def saved(row: Any) -> Any:
    """A row written to JSON and read back."""
    return LiftEstimate.model_validate_json(row.model_dump_json())


@call("state.reintervalize_sequence", "One reference, five levels: stored roots are re-inverted")
def _state_reintervalize_sequence() -> Any:
    frame = units(120, 5)
    out: dict[str, Any] = {}
    for method in (None, INFLUENCE, RANK):
        state = pool(frame.head(100) if method == RANK else frame, 0.9, method)
        row = estimate_winsor_lift(state, C, T)
        steps: dict[str, Any] = {"0:alpha=0.05": brief_row(row)}
        for index, alpha in enumerate((0.1, 0.001, 0.0005, 0.05, 0.999), start=1):
            try:
                row = saved(row.reintervalize(alpha))
            except Exception as error:
                steps[f"{index}:alpha={alpha!r}"] = {"$raised": raised(error)}
                continue
            steps[f"{index}:alpha={alpha!r}"] = brief_row(row)
        steps["back_at_0.05_equals_start"] = attempt(
            lambda row=row, state=state: (
                saved(row.reintervalize(0.05)) == estimate_winsor_lift(state, C, T)
            )
        )
        steps["outside"] = {
            repr(alpha): refused(lambda alpha=alpha, row=row: row.reintervalize(alpha))
            for alpha in (0.0, 1.0)
        }
        out[method or "default"] = steps
    experiment, reader = summary(frame, revenue(P90))
    live = run(experiment, reader).readout()[0]
    out["live_run_row"] = {
        "0:alpha=0.05": brief_row(live),
        "1:alpha=0.1": attempt(lambda: brief_row(live.reintervalize(0.1))),
        "2:saved_then_0.01": attempt(lambda: brief_row(saved(live).reintervalize(0.01))),
    }
    fixed_experiment, fixed_reader = summary(frame, revenue(FIXED))
    fixed = run(fixed_experiment, fixed_reader).readout()[0]
    out["fixed_cap_row"] = {
        repr(alpha): attempt(lambda alpha=alpha: _interval(fixed.reintervalize(alpha)))
        for alpha in (0.05, 0.1, 0.001)
    }
    return out


def _interval(row: Any) -> dict[str, Any]:
    return {
        "lift": row.lift,
        "abs": (row.abs_diff, row.abs_se, row.abs_lb, row.abs_ub, row.abs_alpha),
        "caps": (row.winsor_upper_bound, row.winsor_control_n_upper, row.winsor_treatment_n_upper),
    }


@call("state.saved_row_round_trip", "A row saved as JSON, pickled and copied, for each method")
def _state_saved_round_trip() -> Any:
    frame = units(120, 5, zero=0.1)
    out: dict[str, Any] = {}
    for method in (None, INFLUENCE, RANK):
        state = pool(frame.head(100) if method == RANK else frame, 0.9, method)
        row = estimate_winsor_lift(state, C, T)
        region = row.confidence_set
        out[method or "default"] = {
            "row_json": attempt(lambda row=row: saved(row) == row),
            "row_pickle": attempt(lambda row=row: pickle.loads(pickle.dumps(row)) == row),
            "row_deepcopy": attempt(lambda row=row: copy.deepcopy(row) == row),
            "set_json": attempt(
                lambda region=region: (
                    WinsorConfidenceSet.model_validate_json(region.model_dump_json()) == region
                )
            ),
            "set_python_dump": attempt(
                lambda region=region: (
                    WinsorConfidenceSet.model_validate(region.model_dump()) == region
                )
            ),
            "state_json": attempt(
                lambda state=state: (
                    WinsorRawState.model_validate_json(state.model_dump_json()) == state
                )
            ),
            "saved_keys": attempt(
                lambda row=row: sorted(json.loads(row.model_dump_json())["confidence_set"])
            ),
            "save_load_reinterval_twice": attempt(
                lambda row=row: brief_row(
                    saved(saved(saved(row).reintervalize(0.1)).reintervalize(0.01))
                )
            ),
        }
    return out


def edited(row: Any, edit: Callable[[dict[str, Any]], None]) -> Any:
    """``accepted`` or the refusal when a saved row is edited and read back."""
    payload = json.loads(row.model_dump_json())
    edit(payload)
    return refused(lambda: LiftEstimate.model_validate(payload))


def put(path: str, value: Any) -> Callable[[dict[str, Any]], None]:
    """An edit that sets ``a.b.0.c`` in a saved payload."""

    def edit(payload: dict[str, Any]) -> None:
        *parents, last = path.split(".")
        target: Any = payload
        for part in parents:
            target = target[int(part) if part.isdigit() else part]
        target[int(last) if last.isdigit() else last] = value

    return edit


def both_raw(edit: Callable[[dict[str, Any]], None]) -> Callable[[dict[str, Any]], None]:
    """Apply one edit to the set's raw state and to its reference's copy."""

    def apply(payload: dict[str, Any]) -> None:
        edit(payload["confidence_set"]["raw"])
        if "raw" in payload["confidence_set"]["reference"]:
            edit(payload["confidence_set"]["reference"]["raw"])

    return apply


@call("state.edited_rows", "A saved row with one field edited: what is refused, what is not")
def _state_edited_rows() -> Any:
    frame = units(120, 5, zero=0.1)
    out: dict[str, Any] = {}
    row = estimate_winsor_lift(pool(frame), C, T)
    ref = "confidence_set.reference"
    out["bootstrap"] = {
        "unedited": edited(row, lambda payload: None),
        "root_changed": edited(row, put(f"{ref}.log_relative.roots.0", 0.123)),
        "root_changed_in_the_middle": edited(row, put(f"{ref}.additive.roots.1000", 0.0)),
        "root_removed": edited(
            row, lambda p: p["confidence_set"]["reference"]["log_relative"]["roots"].pop()
        ),
        "root_made_null": edited(row, put(f"{ref}.log_relative.roots.5", None)),
        "root_made_null_with_failure_index": edited(
            row,
            lambda p: (
                put(f"{ref}.log_relative.roots.5", None)(p),
                put(f"{ref}.failure_indices", [5])(p),
            ),
        ),
        "failure_index_added": edited(row, put(f"{ref}.failure_indices", [5])),
        "standard_error_changed": edited(row, put(f"{ref}.log_relative.se", 0.5)),
        "pilot_target_changed": edited(row, put(f"{ref}.log_relative.pilot_target", 0.0)),
        "pilot_cutoff_changed": edited(row, put(f"{ref}.pilot_cutoff", 1.0)),
        "observed_cutoff_changed": edited(row, put(f"{ref}.observed_cutoff", 1.0)),
        "observed_point_changed": edited(row, put(f"{ref}.log_relative.point", 0.0)),
        "pilot_bandwidth_changed": edited(row, put(f"{ref}.pilots.0.bandwidth", 0.5)),
        "pilot_center_changed": edited(row, put(f"{ref}.pilots.0.log_centers.0", 0.0)),
        "pilot_zero_count_changed": edited(row, put(f"{ref}.pilots.0.zero_count", 0)),
        "pilot_zero_traded_for_a_center": edited(
            row,
            lambda p: (
                p["confidence_set"]["reference"]["pilots"][0].__setitem__(
                    "zero_count", p["confidence_set"]["reference"]["pilots"][0]["zero_count"] - 1
                ),
                p["confidence_set"]["reference"]["pilots"][0]["log_centers"].insert(0, -1.0),
            ),
        ),
        "reference_control_changed": edited(row, put(f"{ref}.control", T)),
        "centering_changed": edited(row, put(f"{ref}.centering", "observed")),
        "reference_method_relabelled": edited(row, put(f"{ref}.method", INFLUENCE)),
        "reference_seed_changed": edited(row, put(f"{ref}.spec.seed", 7)),
        "seed_changed_everywhere": edited(
            row,
            lambda p: (
                put(f"{ref}.spec.seed", 7)(p),
                both_raw(lambda raw: raw["inference"].__setitem__("seed", 7))(p),
            ),
        ),
        "raw_value_changed": edited(row, put("confidence_set.raw.arms.0.values.0", 0.5)),
        "raw_value_changed_everywhere": edited(
            row, both_raw(lambda raw: raw["arms"][0]["values"].__setitem__(-1, 1e6))
        ),
        "raw_quantile_changed_everywhere": edited(
            row, both_raw(lambda raw: raw.__setitem__("quantile", 0.8))
        ),
        "raw_study_changed_everywhere": edited(
            row, both_raw(lambda raw: raw.__setitem__("study_id", "other"))
        ),
        "raw_allocation_changed": edited(
            row, put("confidence_set.raw.allocation", [[C, 59, 120], [T, 61, 120]])
        ),
        "relative_endpoint_changed": edited(row, put("confidence_set.relative.lower.value", -0.5)),
        "additive_endpoint_changed": edited(row, put("confidence_set.additive.upper.value", 99.0)),
        "set_alpha_changed": edited(row, put("confidence_set.alpha", 0.1)),
        "set_point_changed": edited(row, put("confidence_set.point", 0.0)),
        "cutoff_region_added": edited(
            row,
            lambda p: p["confidence_set"].__setitem__("cutoff", p["confidence_set"]["relative"]),
        ),
        "set_treatment_changed": edited(row, put("confidence_set.treatment", C)),
        "row_lift_changed": edited(row, put("lift.value", 0.0)),
        "row_lift_bound_changed": edited(row, put("lift.lb", -0.9)),
        "row_abs_lb_changed": edited(row, put("abs_lb", -99.0)),
        "row_abs_diff_changed": edited(row, put("abs_diff", 0.0)),
        "row_abs_se_added": edited(row, put("abs_se", 1.0)),
        "row_group_changed": edited(row, put("group_id", "t9")),
        "row_metric_changed": edited(row, put("metric", "orders")),
        "row_alternative_changed": edited(row, put("alternative", "greater")),
        "row_population_changed": edited(row, put("analysis_population", "triggered")),
        "row_reference_kind_changed": edited(row, put("reference_kind", "t")),
        "row_set_removed": edited(row, lambda p: p.pop("confidence_set")),
        "row_cap_changed": edited(row, put("winsor_upper_bound", 1.0)),
        "row_capped_count_changed": edited(row, put("winsor_control_n_upper", 0)),
        "row_cap_percentile_changed": edited(row, put("winsor_upper_percentile", 0.5)),
    }
    row = estimate_winsor_lift(pool(frame, 0.9, INFLUENCE), C, T)
    out["influence"] = {
        "unedited": edited(row, lambda payload: None),
        "standard_error_changed": edited(row, put(f"{ref}.log_relative.se", 0.5)),
        "standard_error_and_endpoints_consistent": attempt(
            lambda: _widened(row, log_se=1e3, additive_se=1e308)
        ),
        "scaled_density_changed": edited(row, put(f"{ref}.scaled_density", 1.0)),
        "observed_cutoff_changed": edited(row, put(f"{ref}.observed_cutoff", 1.0)),
        "observed_point_changed": edited(row, put(f"{ref}.additive.point", 0.0)),
        "studentization_changed": edited(row, put(f"{ref}.studentization", "other")),
        "reference_control_changed": edited(row, put(f"{ref}.control", T)),
        "method_relabelled_as_route_everywhere": edited(
            row,
            lambda p: (
                both_raw(lambda raw: raw["inference"].update(_ROUTED))(p),
                p["confidence_set"]["reference"]["spec"].update(_ROUTED),
            ),
        ),
        "relative_endpoint_changed": edited(row, put("confidence_set.relative.upper.value", 9.0)),
        "raw_value_changed_everywhere": edited(
            row, both_raw(lambda raw: raw["arms"][0]["values"].__setitem__(-1, 1e6))
        ),
    }
    row = estimate_winsor_lift(pool(frame.head(100), 0.9, RANK), C, T)
    out["rank"] = {
        "unedited": edited(row, lambda payload: None),
        "band_alpha_changed": edited(row, put(f"{ref}.band_alpha", 0.01)),
        "cutoff_alpha_changed": edited(row, put(f"{ref}.cutoff_alpha", 0.01)),
        "allocation_above_alpha": edited(row, put(f"{ref}.band_alpha", 0.04)),
        "band_identity_changed": edited(row, put(f"{ref}.band_identity.0", "exact-rank-v1:full")),
        "band_identity_shortened": edited(row, put(f"{ref}.band_identity", ["exact-rank-v1:full"])),
        "relative_endpoint_changed": edited(row, put("confidence_set.relative.lower.value", -0.5)),
        "additive_endpoint_changed": edited(row, put("confidence_set.additive.upper.value", 99.0)),
        "cutoff_endpoint_changed": edited(row, put("confidence_set.cutoff.upper.value", 999.0)),
        "cutoff_removed": edited(row, put("confidence_set.cutoff", None)),
        "set_alpha_changed": edited(row, put("confidence_set.alpha", 0.1)),
        "set_point_changed": edited(row, put("confidence_set.point", 0.0)),
        "raw_value_changed": edited(row, put("confidence_set.raw.arms.0.values.0", 0.5)),
        "support_removed": edited(row, put("confidence_set.raw.support", None)),
        "support_lower_raised": edited(row, put("confidence_set.raw.support.lower", 0.5)),
    }
    return out


_ROUTED = {"method": ROUTE, "qualification": "pointwise_asymptotic_size_routed_v1"}


def _widened(row: Any, *, log_se: float, additive_se: float) -> dict[str, Any]:
    """A stored influence reference whose standard errors were replaced before inversion."""
    reference = row.confidence_set.reference
    payload = reference.model_dump()
    payload["log_relative"]["se"], payload["additive"]["se"] = log_se, additive_se
    widened = InfluenceReference.model_validate(payload)
    return {
        "reference_accepted": True,
        "relative": influence_interval(widened, 0.05, relative=True),
        "additive": influence_interval(widened, 0.05, relative=False),
        "set": set_view(winsor_estimation.influence_confidence_set(widened, 0.05)),
        "p_value": influence_p_value(widened, 0.0, relative=True),
    }


@call("state.raw_state_validation", "WinsorRawState: what a typed state accepts and refuses")
def _state_raw_state_validation() -> Any:
    def built(arms: Mapping[str, Sequence[float]] | None = None, **fields: Any) -> Any:
        pool_ = {T: [5.0, 2.0, 3.0], C: [1.0, 9.0, 3.0]} if arms is None else arms
        return attempt(lambda: state_view(raw_state(pool_, **fields), "full"))

    return {
        "sorted_arms_and_values": built(),
        "three_arms": built({C: [1.0, 2.0], "b": [2.0, 3.0, 4.0], "a": [9.0]}),
        "one_arm": built({C: [1.0, 2.0]}),
        "duplicate_arm": attempt(
            lambda: WinsorRawState(
                metric="revenue",
                study_id="frame",
                missingness="error",
                quantile=0.9,
                arms=[{"group_id": C, "values": (1.0,)}, {"group_id": C, "values": (2.0,)}],
            )
        ),
        "allocation_matching": built(allocation=((C, 3, 6), (T, 3, 6))),
        "allocation_contradicting": built(allocation=((C, 2, 6), (T, 4, 6))),
        "quantile_zero": built(q=0.0),
        "quantile_one": built(q=1.0),
        "rank_without_support": built(method=RANK, support=None),
        "rank_with_support": built(method=RANK),
        "support_lower_violated": built(support={"lower": 2.0, "provenance": PROVENANCE}),
        "support_upper_violated": built(support={**SUPPORT, "upper": 8.0}),
        "support_at_extremes": built(
            support={"lower": 1.0, "upper": 9.0, "provenance": PROVENANCE}
        ),
        "quantile_upper_below_data_allowed": built(support={**SUPPORT, "quantile_upper": 2.0}),
        "population_triggered": built(population="triggered"),
        "population_other": built(population="exposed"),
        "outcome_stage_transformed": built(outcome_stage="transformed"),
        "unit_grain_cluster": built(unit_grain="cluster"),
        "sample_quantile_other": built(sample_quantile="nearest"),
        "version_other": built(version="pooled-winsor-raw-v2"),
        "missingness_empty": built(missingness=""),
        "unknown_field": built(note="x"),
        "arm_lookup_unknown": attempt(lambda: raw_state({C: [1.0], T: [2.0]}).arm("holdout")),
        "weights_uneven": attempt(lambda: raw_state({C: [1.0], T: [2.0, 3.0, 4.0]}).weights),
    }


@call("state.endpoint_models", "SetEndpoint, SetInterval and WinsorPermutationTest validation")
def _state_endpoint_models() -> Any:
    def endpoint(**fields: Any) -> Any:
        return attempt(lambda: SetEndpoint(**fields))

    finite = {"status": "finite", "value": 1.0}

    def interval(lower: Mapping[str, Any], upper: Mapping[str, Any]) -> Any:
        return attempt(lambda: SetInterval(lower=dict(lower), upper=dict(upper)))

    def excludes(lower: Mapping[str, Any], upper: Mapping[str, Any], null: float) -> Any:
        return attempt(lambda: SetInterval(lower=dict(lower), upper=dict(upper)).excludes(null))

    open_ = {"status": "unbounded", "reason": "open"}
    undefined = {"status": "undefined", "reason": "none"}
    state = raw_state({C: [1.0, 2.0, 3.0], T: [2.0, 3.0, 5.0]}, 0.5)

    def permutation(**fields: Any) -> Any:
        base = {
            "raw": state,
            "control": C,
            "treatment": T,
            "exact": True,
            "assignments": 20,
            "at_least_as_extreme": 4,
        }
        return attempt(
            lambda: {
                "p_value": WinsorPermutationTest(**{**base, **fields}).p_value,
            }
        )

    return {
        "finite": endpoint(**finite),
        "finite_without_value": endpoint(status="finite"),
        "finite_with_reason": endpoint(status="finite", value=1.0, reason="note"),
        "finite_nan": endpoint(status="finite", value=math.nan),
        "finite_infinite": endpoint(status="finite", value=math.inf),
        "unbounded": endpoint(**open_),
        "unbounded_with_value": endpoint(status="unbounded", value=1.0, reason="open"),
        "unbounded_without_reason": endpoint(status="unbounded"),
        "undefined_empty_reason": endpoint(status="undefined", reason=""),
        "status_unknown": endpoint(status="open", reason="x"),
        "from_bound": {
            name: attempt(lambda value=value: SetEndpoint.from_bound(value, "why"))
            for name, value in (
                ("finite", 1.5),
                ("infinite", math.inf),
                ("negative_infinite", -math.inf),
                ("nan", math.nan),
            )
        },
        "interval_ordered": interval({"status": "finite", "value": 0.0}, finite),
        "interval_degenerate": interval(finite, finite),
        "interval_inverted": interval({"status": "finite", "value": 2.0}, finite),
        "excludes": {
            "null_below": excludes({"status": "finite", "value": 0.5}, finite, 0.0),
            "null_at_lower": excludes({"status": "finite", "value": 0.0}, finite, 0.0),
            "null_inside": excludes({"status": "finite", "value": -1.0}, finite, 0.0),
            "null_at_upper": excludes({"status": "finite", "value": 0.0}, finite, 1.0),
            "null_above": excludes({"status": "finite", "value": 0.0}, finite, 2.0),
            "open_upper_null_below": excludes({"status": "finite", "value": 0.5}, open_, 0.0),
            "open_upper_null_above": excludes({"status": "finite", "value": 0.5}, open_, 9.0),
            "undefined_lower": excludes(undefined, finite, 9.0),
            "undefined_upper": excludes({"status": "finite", "value": 0.5}, undefined, 0.0),
            "both_open": excludes(open_, open_, 0.0),
        },
        "permutation": {
            "exact": permutation(),
            "exact_zero_extreme": permutation(at_least_as_extreme=0),
            "exact_wrong_assignment_count": permutation(assignments=19),
            "exact_with_seed": permutation(seed=1),
            "exact_with_stream": permutation(stream=0),
            "extreme_above_assignments": permutation(at_least_as_extreme=21),
            "same_arm": permutation(treatment=C),
            "unknown_arm": permutation(treatment="t9"),
            "randomized": permutation(exact=False, assignments=1999, seed=1, stream=0),
            "randomized_zero_extreme": permutation(
                exact=False, assignments=1999, seed=1, stream=0, at_least_as_extreme=0
            ),
            "randomized_other_budget": permutation(exact=False, assignments=999, seed=1, stream=0),
            "randomized_without_seed": permutation(exact=False, assignments=1999, stream=0),
            "randomized_without_stream": permutation(exact=False, assignments=1999, seed=1),
            "method_other": permutation(method="exact-v2"),
            "null_kind_other": permutation(null_kind="effect"),
        },
        "pilot_model": {
            "valid": attempt(
                lambda: PositiveLogPilot(group_id=C, log_centers=(0.0, 1.0), bandwidth=0.5)
            ),
            "one_center": attempt(
                lambda: PositiveLogPilot(group_id=C, log_centers=(0.0,), bandwidth=0.5)
            ),
            "zero_bandwidth": attempt(
                lambda: PositiveLogPilot(group_id=C, log_centers=(0.0, 1.0), bandwidth=0.0)
            ),
            "negative_zero_count": attempt(
                lambda: PositiveLogPilot(
                    group_id=C, log_centers=(0.0, 1.0), bandwidth=0.5, zero_count=-1
                )
            ),
            "nonfinite_center": attempt(
                lambda: PositiveLogPilot(group_id=C, log_centers=(0.0, math.inf), bandwidth=0.5)
            ),
            "centers_as_list_of_integers": attempt(
                lambda: PositiveLogPilot(group_id=C, log_centers=[0, 1], bandwidth=0.5)
            ),
        },
    }


# --------------------------------------------------------------------------------------
# frames.*: each dataframe library, in and out
# --------------------------------------------------------------------------------------


@call("frames.libraries", "polars, pandas and pyarrow in and out, fixed and percentile caps")
def _frames_libraries() -> Any:
    frame = units(120, 5, zero=0.1)
    out: dict[str, Any] = {}
    for name, winsorization in (("fixed", FIXED), ("percentile", P90)):
        for backend in ("polars", "pandas", "pyarrow"):
            out[f"{name}:{backend}"] = analyze(
                table(frame, backend), winsorization, backend=backend
            )
    out["mixed"] = {
        f"{inside}->{outside}": analyze(table(frame, inside), P90, backend=outside)
        for inside, outside in (("pandas", "polars"), ("pyarrow", "pandas"), ("polars", "pyarrow"))
    }
    out["panel"] = {
        backend: reading(
            lambda backend=backend: from_frame(
                table(panel_of(frame), backend),
                shape="panel",
                unit="user_id",
                group="variant",
                date="ds",
                control=C,
                metrics=[revenue(FIXED)],
            ),
            backend=backend,
        )
        for backend in ("polars", "pandas", "pyarrow")
    }
    out["unknown_backend"] = analyze(frame, FIXED, backend="numpy")
    return out


# --------------------------------------------------------------------------------------
# edge.*: missing data and numeric edges
# --------------------------------------------------------------------------------------


def numeric_edges() -> dict[str, pl.DataFrame]:
    """Unit frames at the numeric edges; the same units as ``units()`` where they can be."""
    frame = units()
    control, treatment = arm_values(frame, C), arm_values(frame, T)
    big = 2**53
    return {
        "baseline": frame.select("user_id", "variant", "revenue"),
        "reversed_rows": frame.select("user_id", "variant", "revenue").reverse(),
        "arms_interleaved_then_sorted": frame.select("user_id", "variant", "revenue").sort(
            "revenue"
        ),
        "large_offset": two_arms([1e9 + y for y in control], [1e9 + y for y in treatment]),
        "scaled_1e300": two_arms([y * 1e300 for y in control], [y * 1e300 for y in treatment]),
        "scaled_1e-300": two_arms([y * 1e-300 for y in control], [y * 1e-300 for y in treatment]),
        "integers_above_2**53": two_arms(
            [big + 2 * i for i in range(60)], [big + 2 * i + 2 for i in range(60)]
        ),
        "small_integers": two_arms([int(y) + 1 for y in control], [int(y) + 1 for y in treatment]),
        "decimals_polars": two_arms(
            [Decimal(repr(y)) for y in control], [Decimal(repr(y)) for y in treatment]
        ),
        "float32": two_arms(control, treatment).with_columns(pl.col("revenue").cast(pl.Float32)),
        "integer_unit_ids": two_arms(control, treatment).with_columns(
            pl.int_range(pl.len()).alias("user_id")
        ),
        "unbalanced_100_to_20": two_arms(arm_values(units(200), C), treatment[:20]),
        "two_units_per_arm": two_arms([1.0, 2.0], [2.0, 3.5]),
        "heavy_ties": two_arms(LOW_SPEND, [y + 1 for y in LOW_SPEND]),
        "no_variance_in_control": two_arms([3.0] * 60, treatment),
        "no_variance_anywhere": two_arms([3.0] * 60, [4.0] * 60),
    }


@call("edge.fixed_numeric", "Fixed cap at numeric edges: order, offsets, big integers, decimals")
def _edge_fixed_numeric() -> Any:
    caps = {
        "large_offset": {"upper_value": 1e9 + 20.0},
        "scaled_1e300": {"upper_value": 2e301},
        "scaled_1e-300": {"upper_value": 2e-299},
        "integers_above_2**53": {"upper_value": float(2**53 + 100)},
    }
    out = {
        name: analyze(frame, caps.get(name, {"lower_value": 3.0, "upper_value": 20.0}))
        for name, frame in numeric_edges().items()
    }
    out["decimals_pandas"] = analyze(
        numeric_edges()["decimals_polars"].to_pandas(), {"lower_value": 3.0, "upper_value": 20.0}
    )
    out["cap_between_neighbours_above_2**53"] = analyze(
        numeric_edges()["integers_above_2**53"], {"upper_value": 2**53 + 101}
    )
    out["integer_cap_above_2**53_as_int"] = attempt(lambda: declared(upper_value=2**53 + 1))
    return out


@call("edge.percentile_numeric", "Percentile cap at numeric edges, by each construction")
def _edge_percentile_numeric() -> Any:
    out: dict[str, Any] = {}
    for name, frame in numeric_edges().items():
        small = frame.height <= 128 and name != "unbalanced_100_to_20"
        out[name] = {
            "bootstrap": analyze(frame, percentile(0.9, BOOTSTRAP)),
            "influence": analyze(frame, percentile(0.9, INFLUENCE)),
            "rank": analyze(frame, percentile(0.9, RANK)) if small else None,
        }
    decimals = numeric_edges()["decimals_polars"].to_pandas()
    out["decimals_pandas"] = {
        "bootstrap": analyze(decimals, percentile(0.9, BOOTSTRAP)),
        "influence": analyze(decimals, percentile(0.9, INFLUENCE)),
        "rank": analyze(decimals, percentile(0.9, RANK)),
    }
    return out


@call(
    "edge.cutoff_interpolation", "The pooled type-7 cutoff on, between and beside order statistics"
)
def _edge_cutoff_interpolation() -> Any:
    def cut(n: int, q: float, **more: Any) -> Any:
        control = [float(1 + 2 * i) for i in range(n)]
        treatment = [float(2 + 2 * i) for i in range(n)]
        result = analyze(two_arms(control, treatment, **more), percentile(q, INFLUENCE))
        if "readout" not in result or "$rows" not in result["readout"]:
            return result
        row = result["readout"]["$rows"][0]
        return {
            name: row[name]
            for name in (
                "winsor_upper_bound winsor_control_n_upper winsor_treatment_n_upper "
                "winsor_control_n winsor_treatment_n lift abs_diff"
            ).split()
        }

    return {
        "rank_integral:n=11,q=0.9": cut(11, 0.9),
        "rank_integral:n=6,q=0.5": cut(6, 0.5),
        "rank_fractional:n=10,q=0.9": cut(10, 0.9),
        "rank_fractional:n=10,q=0.95": cut(10, 0.95),
        "rank_fractional:n=10,q=0.5": cut(10, 0.5),
        "top_rank:n=10,q=1-1e-9": cut(10, 1 - 1e-9),
        "bottom_rank:n=10,q=1e-9": cut(10, 1e-9),
        "third_arm_moves_the_cutoff": attempt(lambda: _three_arm_cutoffs()),
    }


def _three_arm_cutoffs() -> dict[str, Any]:
    frame = units(180, 14, arms=(C, T, "t2"))
    spiked = frame.with_columns(
        pl.when(pl.col("variant") == "t2")
        .then(pl.col("revenue") * 10)
        .otherwise("revenue")
        .alias("revenue")
    )
    return {
        "three_arms": analyze(frame, P90),
        "third_arm_scaled_tenfold": analyze(spiked, P90),
        "third_arm_dropped": analyze(frame.filter(pl.col("variant") != "t2"), P90),
        "three_arms_fixed": analyze(spiked, FIXED),
    }


@call("edge.missing_values", "Null and NaN outcomes under missing= error, zero and skip")
def _edge_missing_values() -> Any:
    frame = units(120, 5)
    holes = frame.with_columns(
        pl.when(pl.int_range(pl.len()) % 10 == 0).then(None).otherwise("revenue").alias("revenue")
    )
    one_arm_holes = frame.with_columns(
        pl.when((pl.int_range(pl.len()) % 6 == 0) & (pl.col("variant") == C))
        .then(None)
        .otherwise("revenue")
        .alias("revenue")
    )
    nans = frame.with_columns(
        pl.when(pl.int_range(pl.len()) % 10 == 0)
        .then(float("nan"))
        .otherwise("revenue")
        .alias("revenue")
    )
    out: dict[str, Any] = {}
    for cap, winsorization in (
        ("fixed", FIXED),
        ("percentile", P90),
        ("rank", percentile(0.9, RANK)),
    ):
        for policy in ("error", "zero", "skip"):
            out[f"{cap}:{policy}"] = reading(
                lambda w=winsorization, policy=policy: summary(holes, revenue(w, missing=policy))
            )
    for policy in ("zero", "skip"):
        out[f"percentile:one_arm:{policy}"] = reading(
            lambda policy=policy: summary(one_arm_holes, revenue(P90, missing=policy))
        )
        out[f"fixed:one_arm:{policy}"] = reading(
            lambda policy=policy: summary(one_arm_holes, revenue(FIXED, missing=policy))
        )
        out[f"percentile:nan:{policy}"] = reading(
            lambda policy=policy: summary(nans, revenue(P90, missing=policy))
        )
    out["percentile:drop"] = refused(lambda: revenue(P90, missing="drop"))
    out["percentile:impute"] = refused(lambda: revenue(P90, missing="impute"))
    out["all_null_in_control"] = reading(
        lambda: summary(
            two_arms([None] * 4, [1.0, 2.0, 3.0, 4.0]).with_columns(
                pl.col("revenue").cast(pl.Float64)
            ),
            revenue(P90, missing="skip"),
        )
    )
    return out


# --------------------------------------------------------------------------------------
# path.*: every public way the same units come in, for each capability row of
# docs/reference/capabilities-by-entry-point.md that names winsorization
# --------------------------------------------------------------------------------------

LAST_DAY = date(2025, 1, 4)


def switchback(metric: MetricSpec) -> Any:
    """Bind a small valid switchback panel with one metric: ``accepted`` or the refusal."""
    rows = [
        {
            "unit": f"s{unit}",
            "cycle": cycle,
            "period": period,
            "step": 0,
            "group": (C, T)[(period + unit + cycle) % 2],
            "revenue": float(10 + unit + cycle + 3 * period),
        }
        for unit in range(4)
        for cycle in range(6)
        for period in range(2)
    ]
    return refused(
        lambda: from_switchback_frame(
            pl.DataFrame(rows),
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics=[metric],
            identification=Randomized(control_group=C, allocation={C: 0.5, T: 0.5}),
            assignment=SwitchbackAssignment(
                sequence=IndependentBernoulliOrder(probability_ct=0.5),
                window=SwitchbackWindow(
                    washout_steps=0, observation_steps=1, carryover_order=0, burnout_steps=0
                ),
            ),
        )
    )


def paths(
    frame: pl.DataFrame,
    winsorization: Mapping[str, Any],
    *,
    plan: AnalysisPlan | None = None,
    decision_method: Method | None = None,
    **options: Any,
) -> dict[str, Any]:
    """The same units through each ingress; a sequential plan is captured where it must be."""
    sequential = plan is not None and plan.inference is not None
    methods = {} if decision_method is None else {"decision_method": decision_method}
    metric = revenue(dict(winsorization), **methods)
    windowed = revenue(dict(winsorization), window_days=2, **methods)
    bind = {"design": HALF, "experiment_id": "exp", "exposure_date": "enrolled_on", "plan": plan}
    out: dict[str, Any] = {}

    def look(pair_of: Callable[[], tuple[Any, Any]], *, capture: bool = False) -> Any:
        try:
            experiment, reader = pair_of()
        except Exception as error:
            return {"bind": {"$raised": raised(error)}}
        with reader:
            if capture and sequential:
                try:
                    capture_sequential(experiment, reader, finalized=True, as_of=LAST_DAY)
                except Exception as error:
                    return {"capture": {"$raised": raised(error)}}
            result = read(experiment, reader, **options)
            if sequential:
                result["retained"] = attempt(lambda: sequential_snapshot(experiment, reader).states)
            return result

    out["summary"] = look(lambda: summary(frame, metric, **bind))
    out["panel"] = look(lambda: panel(frame, windowed, plan=plan), capture=True)
    out["switchback"] = switchback(revenue(dict(winsorization)))
    with warehouse(frame) as (connection, folder):
        declared_ = definition(winsorization, plan)
        out["definitions"] = look(lambda: native(connection, folder, declared_), capture=True)
        out["artifact"] = without_run_ids(
            look(lambda: published(connection, native(connection, folder, declared_)), capture=True)
        )

    def moments() -> tuple[Any, Any]:
        experiment, reader = summary(frame, metric, **bind)
        with reader:
            rows = saved_moments(experiment, reader)
        return from_moments(rows, metrics=[metric], design=HALF)

    out["moments"] = look(moments)
    return out


def path_frame(n: int = 120, seed: int = 5, **options: Any) -> pl.DataFrame:
    return units(n, seed, **options)


@call("path.fixed_cap_fixed_horizon", "Fixed cap, one analysis: the same units through each path")
def _path_fixed() -> Any:
    out = paths(path_frame(zero=0.1), {"lower_value": 2.0, "upper_value": 20.0})
    out["exported_moment_rows"] = attempt(
        lambda: saved_moments(*summary(path_frame(zero=0.1), revenue(FIXED), design=HALF))
    )
    return out


@call(
    "path.fixed_cap_sequential", "Fixed cap under asymptotic_mean sequential inference, each path"
)
def _path_fixed_sequential() -> Any:
    plan = AnalysisPlan(primary="revenue", inference=InferenceSpec(kind="asymptotic_mean"))
    return paths(path_frame(zero=0.1), {"upper_value": 20.0}, plan=plan)


@call("path.percentile_positive_below_route", "Percentile cap, positive pool below the size route")
def _path_percentile_positive() -> Any:
    return paths(path_frame(), P90)


@call(
    "path.percentile_zero_inclusive_below_route", "Percentile cap, zero-inclusive pool, bootstrap"
)
def _path_percentile_zeros() -> Any:
    return paths(path_frame(zero=0.3), P90)


@call("path.percentile_zero_inclusive_analytic_route", "Percentile cap, 20,000 units with zeros")
def _path_percentile_analytic() -> Any:
    return paths(path_frame(20_000, 41, zero=0.3), {"upper_percentile": 0.99})


@call("path.percentile_explicit_methods", "influence-normal and rank named explicitly, each path")
def _path_percentile_methods() -> Any:
    return {
        "influence": paths(path_frame(zero=0.1), percentile(0.9, INFLUENCE)),
        "rank": paths(path_frame(100, 9, zero=0.1), percentile(0.9, RANK)),
    }


@call("path.percentile_sequential", "Percentile cap under a sequential plan: refused at each path")
def _path_percentile_sequential() -> Any:
    plan = AnalysisPlan(primary="revenue", inference=InferenceSpec(kind="asymptotic_mean"))
    return paths(path_frame(), P90, plan=plan)


def triggered_artifact(pair_of: Callable[[], tuple[Any, Any]], **options: Any) -> Any:
    return without_run_ids(reading(pair_of, **options))


@call("path.triggered_population", "A declared trigger: assigned and triggered pools, each capped")
def _path_triggered() -> Any:
    frame = path_frame(240, 5, zero=0.1)
    triggered = View.overall(population="triggered")
    kept = frame.with_row_index("row").filter(
        pl.col("row").map_elements(is_triggered, return_dtype=pl.Boolean)
    )
    out: dict[str, Any] = {}
    for name, winsorization in (("percentile", P90), ("fixed", FIXED)):
        with warehouse(frame) as (connection, folder):
            declared_ = definition(winsorization, trigger=True)
            certified = SourceSnapshotEvidence(CERTIFIED, {"events": CERTIFIED})
            bound = lambda d=declared_, c=connection, f=folder, e=certified: native(  # noqa: E731
                c, f, d, source_snapshot_evidence=e
            )
            out[name] = {
                "definitions_assigned": reading(bound),
                "definitions_triggered": reading(bound, view=triggered),
                "definitions_without_snapshot_evidence": reading(
                    lambda d=declared_, c=connection, f=folder: native(c, f, d), view=triggered
                ),
                "artifact_triggered": triggered_artifact(
                    lambda c=connection, bound=bound: published(
                        c,
                        bound(),
                        ("trigger_population", "trigger_measure_stats", "assignment_counts"),
                    ),
                    view=triggered,
                ),
                "artifact_without_trigger_extensions": triggered_artifact(
                    lambda c=connection, bound=bound: published(c, bound()), view=triggered
                ),
                "triggered_units_as_a_frame": analyze(kept.drop("row"), winsorization),
            }
    return out


@call(
    "path.mixed_cuped_with_caps", "Mixed-covariate CUPED with fixed and percentile caps, by frame"
)
def _path_mixed_cuped() -> Any:
    frame = path_frame(240, 5)
    linear = Method.cuped_multicovariate(
        name="linear", covariates=[PRE, CupedCovariate(name="segment", kind="categorical")]
    )
    scalar = Method.cuped(covariates=PRE)
    out: dict[str, Any] = {}
    for cap, winsorization in (
        ("fixed", {"lower_value": 2.0, "upper_value": 20.0}),
        ("percentile", P90),
    ):
        for name, method in (("mixed", linear), ("scalar", scalar)):
            metric = revenue(winsorization, decision_method=method)
            windowed = revenue(winsorization, decision_method=method, window_days=2)
            out[f"{cap}:{name}:summary"] = reading(lambda metric=metric: summary(frame, metric))
            out[f"{cap}:{name}:panel"] = reading(
                lambda metric=metric: from_frame(
                    panel_of(frame).join(frame.select("user_id", "segment"), on="user_id"),
                    shape="panel",
                    unit="user_id",
                    group="variant",
                    date="ds",
                    control=C,
                    metrics=[metric],
                )
            )
            out[f"{cap}:{name}:panel_windowed"] = refused(
                lambda windowed=windowed: panel(frame, windowed)
            )
            out[f"{cap}:{name}:switchback"] = switchback(metric)
            out[f"{cap}:{name}:moments"] = attempt(
                lambda metric=metric: reading(
                    lambda: from_moments(
                        saved_moments(*summary(frame, metric)), metrics=[metric], control=C
                    )
                )
            )
    return out


# --------------------------------------------------------------------------------------
# combo.*: the fixed cap with the other units the guide combines it with, and the surfaces
# that refuse any winsorized metric
# --------------------------------------------------------------------------------------


@call("combo.fixed_cap_designs", "Fixed cap under each design, method and view of the refusal list")
def _combo_fixed_designs() -> Any:
    out = unsupported_requests({"lower_value": 2.0, "upper_value": 20.0})
    out["estimate_ate"] = adjusted_directly({"lower_value": 2.0, "upper_value": 20.0})
    return out


@call("combo.mixed_readout", "A percentile metric beside ordinary and fixed-cap metrics in one run")
def _combo_mixed_readout() -> Any:
    frame = units(240, 5)
    metrics = [
        revenue(P90),
        MetricSpec(name="revenue_capped", value_column="revenue", winsorization=FIXED),
        MetricSpec(name="revenue_raw", value_column="revenue"),
        MetricSpec(
            name="revenue_p80", value_column="revenue", winsorization={"upper_percentile": 0.8}
        ),
        MetricSpec(name="orders", type="mean"),
        MetricSpec(name="converted", type="conversion"),
        MetricSpec(name="per_order", type="ratio", numerator="revenue", denominator="orders"),
    ]
    return {
        "all": reading(lambda: summary(frame, metrics), metadata=True),
        "selected_percentile_only": reading(
            lambda: summary(frame, metrics), run_options={"metrics": ["revenue"]}
        ),
        "selected_ordinary_only": reading(
            lambda: summary(frame, metrics), run_options={"metrics": ["orders", "revenue_capped"]}
        ),
        "three_arms": reading(lambda: summary(units(240, 5, arms=(C, T, "t2")), metrics[:3])),
    }


def _capped_procedure(kind: str, alternative: str) -> Any:
    """The standard mean planning procedure with its metric marked as winsorized."""
    standard = ArmPlanningProcedure.standard("mean", alternative=alternative)
    return standard.model_copy(
        update={"metric": standard.metric.model_copy(update={"winsorization": kind})}
    )


class _MeanDifference(PairwiseComparison):
    def compare(self, treatment: Any, control: Any) -> Any:
        return ComparisonResult(estimate=float(treatment.mean() - control.mean()), p_value=0.5)


@call(
    "combo.other_surfaces", "Sitewide, trends, custom comparisons and planning with a capped mean"
)
def _combo_other_surfaces() -> Any:
    frame = units(120, 5)
    out: dict[str, Any] = {}
    for name, winsorization in (("fixed", FIXED), ("percentile", P90), ("uncapped", None)):
        entry: dict[str, Any] = {
            "comparisons": refused(
                lambda w=winsorization: run(
                    *summary(frame, revenue(w)), comparisons={"revenue": [_MeanDifference()]}
                )
            ),
            "sitewide_frame": refused(
                lambda w=winsorization: sitewide(*summary(frame, revenue(w)), "revenue")
            ),
        }
        with warehouse(frame) as (connection, folder):
            declared_ = definition(winsorization)
            entry["sitewide_definitions"] = refused(
                lambda declared_=declared_: sitewide(
                    *native(connection, folder, declared_), "revenue"
                )
            )
            path = folder / "trend.yaml"
            path.write_text(yaml.safe_dump(declared_), encoding="utf-8")
            entry["metric_trends"] = without_paths(
                refused(
                    lambda path=path: MetricTrends(load_definitions(path), connection).metric(
                        "revenue", start=date(2025, 1, 1), end=date(2025, 1, 3)
                    )
                )
            )
            entry["definitions_daily"] = reading(
                lambda declared_=declared_: native(connection, folder, declared_),
                view=View.daily(),
            )
        out[name] = entry
    out["planning"] = {
        f"{kind}:{alternative}": attempt(
            lambda kind=kind, alternative=alternative: required_sample_size(
                0.05,
                increment.estimators.Baseline(mean=10.0, var=64.0),
                _capped_procedure(kind, alternative),
            )
        )
        for kind in ("none", "fixed", "percentile")
        for alternative in ("two-sided", "greater")
    }
    return out


# --------------------------------------------------------------------------------------
# directed.*: one behaviour each, where the calls above see it once or only as wording
# --------------------------------------------------------------------------------------


@call("directed.cap_on_a_data_value", "A cap equal to an observed outcome, through each path")
def _directed_cap_on_value() -> Any:
    frame = path_frame(60, 7)
    ordered = sorted(frame["revenue"].to_list())
    out = paths(frame, {"lower_value": ordered[10], "upper_value": ordered[45]})
    out["caps"] = (ordered[10], ordered[45])
    out["units_at_the_caps"] = (
        frame.filter(pl.col("revenue") == ordered[10]).height,
        frame.filter(pl.col("revenue") == ordered[45]).height,
    )
    return out


@call(
    "directed.route_tail_boundary", "20,000 units at p99.5: exactly 100 expected above the cutoff"
)
def _directed_route_tail() -> Any:
    return analyze(units(20_000, 31), {"upper_percentile": 0.995})


@call("directed.rank_arm_size_limit", "joint_confidence_set at 64 and at 65 units in an arm")
def _directed_rank_size() -> Any:
    frame = units(130, 9)
    control, treatment = arm_values(frame, C), arm_values(frame, T)

    def ranked(n_control: int, n_treatment: int) -> Any:
        state = raw_state({C: control[:n_control], T: treatment[:n_treatment]}, 0.9, RANK)
        return attempt(lambda: set_view(winsor_estimation.joint_confidence_set(state, C, T)))

    return {"64_and_64": ranked(64, 64), "65_and_64": ranked(65, 64), "10_and_65": ranked(10, 65)}


@call("directed.unusable_studentization", "Observed statistics no pivot can be formed from")
def _directed_unusable_studentization() -> Any:
    apart = {C: [1.0 + i / 1000 for i in range(20)], T: [1e6 + i for i in range(20)]}
    far = {
        C: [float(i) * 1e-300 for i in range(1, 41)],
        T: [float(i) * 1e298 for i in range(1, 41)],
    }
    out: dict[str, Any] = {}
    for name, arms, q in (
        ("cutoff_in_a_gap_between_arms", apart, 0.5),
        ("arms_far_apart", far, 0.5),
    ):
        out[name] = {
            "bootstrap": refused(
                lambda arms=arms, q=q: winsor_estimation.full_procedure_bootstrap_reference(
                    raw_state(arms, q), C, T
                )
            ),
            "influence": refused(
                lambda arms=arms, q=q: winsor_estimation.influence_reference(
                    raw_state(arms, q, INFLUENCE), C, T
                )
            ),
            "rank": attempt(
                lambda arms=arms, q=q: set_view(
                    winsor_estimation.joint_confidence_set(raw_state(arms, q, RANK), C, T)
                )
            ),
        }
    return out


# --------------------------------------------------------------------------------------
# moments.*: the cap a saved moments row carries, and what from_moments checks about it
# --------------------------------------------------------------------------------------


@call("moments.cap_metadata", "Exported moments carry the cap; from_moments checks it on return")
def _moments_cap_metadata() -> Any:
    frame = units(120, 5)
    both = {"lower_value": 2.0, "upper_value": 20.0}

    def exported(winsorization: Any) -> list[dict[str, Any]]:
        experiment, reader = summary(frame, revenue(winsorization))
        with reader:
            return saved_moments(experiment, reader)

    rows = exported(both)

    def replay(rows_: Sequence[Mapping[str, Any]], winsorization: Any = both) -> Any:
        return reading(
            lambda: from_moments(list(rows_), metrics=[revenue(winsorization)], control=C)
        )

    def changed(**fields: Any) -> list[dict[str, Any]]:
        return [{**row, **fields} for row in rows]

    return {
        "rows_fixed": rows,
        "rows_percentile": attempt(lambda: exported(P90)),
        "rows_uncapped": attempt(lambda: exported(None)),
        "replay": replay(rows),
        "declared_uncapped": replay(rows, None),
        "declared_other_upper": replay(rows, {"lower_value": 2.0, "upper_value": 25.0}),
        "declared_upper_only": replay(rows, FIXED),
        "declared_percentile": replay(rows, P90),
        "uncapped_rows_declared_capped": replay(exported(None), both),
        "percentile_rows_declared_percentile": attempt(lambda: replay(exported(P90), P90)),
        "percentile_rows_declared_fixed": attempt(lambda: replay(exported(P90), FIXED)),
        "percentile_rows_declared_uncapped": attempt(lambda: replay(exported(P90), None)),
        "bound_differs_in_one_arm": replay([rows[0], {**rows[1], "winsor_upper_bound": 25.0}]),
        "capped_count_above_n": replay(changed(winsor_n_upper=10_000)),
        "capped_count_negative": replay(changed(winsor_n_upper=-1)),
        "capped_count_missing": replay(changed(winsor_n_upper=None)),
        "winsor_n_missing": replay(changed(winsor_n=None)),
        "winsor_n_zero": replay(changed(winsor_n=0)),
        "winsor_n_differs_from_n": replay(changed(winsor_n=5)),
        "bounds_missing": replay(changed(winsor_lower_bound=None, winsor_upper_bound=None)),
        "bounds_crossed": replay(changed(winsor_lower_bound=30.0)),
        "bound_infinite": replay(changed(winsor_upper_bound=math.inf)),
        "percentile_without_bound": replay(
            changed(winsor_upper_percentile=0.9, winsor_upper_bound=None), P90
        ),
        "fields_absent": replay(
            [{k: v for k, v in row.items() if not k.startswith("winsor_")} for row in rows]
        ),
        "one_field_absent": replay(
            [{k: v for k, v in row.items() if k != "winsor_n_lower"} for row in rows]
        ),
    }


# --------------------------------------------------------------------------------------
# directed.*, appended after the first saved output
# --------------------------------------------------------------------------------------

SEQUENTIAL = AnalysisPlan(primary="revenue", inference=InferenceSpec(kind="asymptotic_mean"))


@call("directed.guardrail_with_margin", "A capped metric as a guardrail that declares its margin")
def _directed_guardrail() -> Any:
    frame = units(240)
    orders = MetricSpec(name="orders", type="mean", preferred_direction="increase")

    def guarded(winsorization: Any, direction: str) -> Any:
        capped = revenue(winsorization, preferred_direction=direction)
        plan = AnalysisPlan(
            primary="orders", guardrails=(ExperimentMetric(metric="revenue", margin=0.05),)
        )
        return reading(lambda: summary(frame, [capped, orders], plan=plan), metadata=True)

    return {
        f"{cap}:{direction}": guarded(winsorization, direction)
        for cap, winsorization in (("fixed", FIXED), ("percentile", P90))
        for direction in ("increase", "decrease")
    }


@call(
    "directed.sequential_cap_continuation",
    "Fixed cap over four looks, past the decision; then a changed cap or outcome",
)
def _directed_sequential_continuation() -> Any:
    frame = units(120, 5, effect=4.0).with_columns(
        (pl.lit(START.date()) + pl.duration(days=pl.int_range(pl.len()) // 20)).alias("enrolled_on")
    )

    def bound(rows: pl.DataFrame, winsorization: Any = FIXED) -> tuple[Any, Any]:
        return summary(
            rows,
            revenue(winsorization),
            design=HALF,
            plan=SEQUENTIAL,
            exposure_date="enrolled_on",
            experiment_id="exp",
        )

    def look(rows: pl.DataFrame, text: str | None, winsorization: Any = FIXED) -> Any:
        """One look: capture on top of the saved text, read, and save again."""
        experiment, reader = bound(rows, winsorization)
        with reader:
            if text is not None:
                parent = snapshot_from_json(text)
                capture_sequential(experiment, reader, finalized=True, previous=parent)
            snapshot = sequential_snapshot(experiment, reader)
            shown = read(experiment, reader)
            shown["carried"] = attempt(
                lambda: {
                    "prefix_id": snapshot.prefix_id,
                    "parent_id": snapshot.parent_id,
                    "registration_id": snapshot.registration_id,
                    "n_records": len(snapshot.records),
                    "states": snapshot.states,
                }
            )
            return shown, snapshot.model_dump_json()

    out: dict[str, Any] = {}
    text: str | None = None
    saved_texts = []
    for size in (20, 60, 100, 120):
        out[f"look_at_{size}"], text = look(frame.head(size), text)
        saved_texts.append(text)
    second = saved_texts[1]
    changed_below = frame.head(100).with_columns(
        pl.when(pl.int_range(pl.len()) == 0)
        .then(pl.col("revenue") / 2)
        .otherwise("revenue")
        .alias("revenue")
    )
    capped = [i for i, y in enumerate(frame["revenue"].to_list()[:60]) if y > 20.0][0]
    changed_above = frame.head(100).with_columns(
        pl.when(pl.int_range(pl.len()) == capped)
        .then(pl.col("revenue") + 100.0)
        .otherwise("revenue")
        .alias("revenue")
    )
    out["continued_from_second"] = {
        "cap_raised": attempt(lambda: look(frame.head(100), second, {"upper_value": 25.0})[0]),
        "floor_added": attempt(
            lambda: look(frame.head(100), second, {"lower_value": 2.0, "upper_value": 20.0})[0]
        ),
        "cap_removed": attempt(lambda: look(frame.head(100), second, None)[0]),
        "earlier_outcome_changed": attempt(lambda: look(changed_below, second)[0]),
        "outcome_changed_above_the_cap": attempt(lambda: look(changed_above, second)[0]),
        "fewer_units": attempt(lambda: look(frame.head(40), second)[0]),
    }
    return out


@call(
    "directed.sequential_replay_other_cap",
    "Saved sequential moments reopened with another declared cap, or with none",
)
def _directed_sequential_replay() -> Any:
    experiment, reader = summary(
        units(),
        revenue(FIXED),
        design=HALF,
        plan=SEQUENTIAL,
        exposure_date="enrolled_on",
        experiment_id="exp",
    )
    with reader:
        rows = saved_moments(experiment, reader)
    return {
        name: reading(lambda w=w: from_moments(rows, metrics=[revenue(w)], control=C))
        for name, w in (
            ("same_cap", FIXED),
            ("cap_25", {"upper_value": 25.0}),
            ("no_cap", None),
            ("percentile", P90),
        )
    }


@call("directed.missing_identity_as_nan", "pandas text columns hold a missing unit or arm as NaN")
def _directed_missing_identity() -> Any:
    source = source_of(units(12, 3), P90)
    metric, context = source.context.metrics[0], source.context
    good = {"unit_id": ["a", "b", "c", "d"], "group_id": [C, T, C, T], "y": [4.0, 1.0, 2.0, 3.0]}

    def built(**changes: Any) -> Any:
        frame = pd.DataFrame({**good, **changes})
        return attempt(
            lambda: state_view(
                winsor_estimation.raw_state_from_frame(
                    frame, metric, context=context, population="assigned", missingness="error"
                ),
                "full",
            )
        )

    nan = math.nan
    unit_frame = units(12, 3).select("user_id", "variant", "revenue").to_pandas()
    no_unit, no_arm = unit_frame.copy(), unit_frame.copy()
    no_unit.loc[0, "user_id"] = None
    no_arm.loc[0, "variant"] = None
    return {
        "missing_unit": built(unit_id=pd.Series(["a", nan, "c", "d"], dtype=object)),
        "two_missing_units": built(unit_id=pd.Series(["a", nan, nan, "d"], dtype=object)),
        "missing_arm": built(group_id=pd.Series([C, nan, C, T], dtype=object)),
        "from_frame_missing_unit": analyze(no_unit, P90),
        "from_frame_missing_arm": analyze(no_arm, P90),
    }


@call(
    "directed.failed_roots_row", "A row whose bootstrap has failed roots: its test and re-inversion"
)
def _directed_failed_roots() -> Any:
    positive = [2.0, 3.0, 5.0, 8.0, 13.0, 21.0]
    state = raw_state({C: [0.0] * 54 + positive, T: [0.0] * 54 + [y + 1 for y in positive]}, 0.91)
    row = estimate_winsor_lift(state, C, T)
    return {
        "row": row_record(row),
        "null_abs_0.5": attempt(lambda: direct_row(state, null_abs=0.5)),
        "null_lift_-1": attempt(lambda: direct_row(state, null_lift=-1.0)),
        "reintervalized_0.2": attempt(lambda: brief_row(row.reintervalize(0.2))),
        "saved_equals_row": attempt(lambda: saved(row) == row),
    }


@call(
    "directed.encouragement_with_cap",
    "A capped metric under an encouragement: assignment, uptake and takers, and the counts",
)
def _directed_encouragement() -> Any:
    frame = units(240, 5, zero=0.1)
    design = Encouragement(
        control_group=C,
        uptake=UptakeSpec(fact="took"),
        exclusion_restriction=ExclusionRestriction(justification="nothing else changes"),
    )
    options = {"estimands": ("itt", "compliance", "late")}

    def moved(metric: MetricSpec, **bind: Any) -> Any:
        return reading(
            lambda: summary(frame, metric, design=design, **bind), run_options=dict(options)
        )

    both = {"lower_value": 2.0, "upper_value": 20.0}
    return {
        "upper": moved(revenue(FIXED)),
        "both": moved(revenue(both)),
        "cuped": moved(revenue(both, decision_method=Method.cuped(covariates=PRE))),
        "cluster": moved(revenue(both), cluster="cluster"),
        "percentile": moved(revenue(P90)),
    }


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
