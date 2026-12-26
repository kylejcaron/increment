"""Numeric snapshot of the public behaviour of quantile metrics in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as
``pilot/cases/quantile_old.json.xz``; a path ending in ``.xz`` is written and read compressed.
Recording, comparing and the command line are shared with the other reference scripts:
``_record.py`` beside this file.

    python quantile_old.py write <path.json>      record every call's public output
    python quantile_old.py compare <path>         recompute and print every difference; exit 1 if any
    python quantile_old.py list                   print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

Scope: a metric declared ``type="quantile"`` read by ``run`` from a dataframe (one row per
unit, or one row per unit per day), from warehouse definitions on an in-memory DuckDB
connection and from a reopened unit-day artifact; the refusals of every source and option a
quantile does not support; the order-statistic functions of ``increment.estimation.quantile``;
and sizing through ``increment.power`` with a quantile baseline.

Only modules and names without a leading underscore are imported: ``increment``,
``increment.artifacts``, ``increment.errors``, ``increment.estimators``,
``increment.estimation.quantile``, ``increment.power``, ``increment.power.core`` (the only
place ``QuantileBaseline`` is importable from), ``increment.sequential_source`` and
``increment.workflows``.
Inputs are literal or seeded; nothing touches the network, and the only files are warehouse
definitions and moments cubes inside a temporary directory.

Four things are recorded otherwise than ``_record`` would by default:

- the readout wraps an arm's order-statistic refusal in
  ``estimation.quantile.estimate_quantile.metric_arm``, whose context ``error`` is the wrapped
  refusal's message (prose, recorded as present) and whose ``__context__`` is the wrapped
  refusal itself (recorded under ``cause`` with its code and context); see ``refusal``;
- the path of a temporary directory inside an error's context is recorded as ``<tmp>``;
- a reopened artifact's publication identifier is random, so it and every digest read through
  an artifact are recorded as ``artifact:<id>`` and ``<digest>``; see ``without_identity``;
- a mean read from the warehouse beside a quantile differs in its last digits between two
  runs, so warehouse calls that declare one keep only the quantile's rows; see ``read``.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import random
import re
import statistics
import sys
import tempfile
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any

import ibis
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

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
    load_definitions,
    run,
)
from increment.artifacts import (
    AssignmentCountsRequest,
    SourceSnapshotEvidence,
    TriggerMeasureStatsRequest,
    TriggerPopulationRequest,
    WarehouseArtifactStore,
    artifact_context,
    publish_unit_day_artifact,
)
from increment.errors import IncrementWarning
from increment.estimation.quantile import (
    RESOLVED_REPEATED_VALUES,
    QuantileArm,
    estimate_quantile_lift,
    estimate_quantile_lift_computation,
    log_quantile_se,
    quantile_half_width,
    quantile_lift_from_rows,
)
from increment.estimators import (
    JointReveal,
    Normal,
    PredictivePrior,
    RelativeLiftPrior,
    SequentialCell,
    SequentialModel,
    SequentialRegistration,
    frame_observation_mapping,
    sequential_definition_id,
    synthesise_metric,
)
from increment.power import (
    ArmPlanningProcedure,
    Baseline,
    PowerDesign,
    achieved_power,
    minimum_detectable_effect,
    power_curve,
    required_sample_size,
    segment_pairwise_achieved_power,
    segment_pairwise_minimum_detectable_effect,
    segment_pairwise_required_sample_size,
)
from increment.power.core import QuantileBaseline
from increment.sequential_source import native_observation_mapping
from increment.workflows import (
    capture_sequential,
    export_moments,
    factor_summaries,
    planning_baseline,
    sequential_snapshot,
)
from increment.workflows import (
    metrics as catalog_metrics,
)

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()

C, T = "control", "treatment"
HALF = Randomized(control_group=C, allocation={C: 0.5, T: 0.5})


# --------------------------------------------------------------------------------------
# Recording helpers
# --------------------------------------------------------------------------------------

TMP_PREFIX = "quantile_old_"
_TMP_PATH = re.compile(r"[^\s'\"]*" + TMP_PREFIX + r"[A-Za-z0-9_]+")
# The readout's wrapper around an arm's order-statistic refusal; see the module docstring.
WRAPPED = "estimation.quantile.estimate_quantile.metric_arm"


def _without_tmp(value: Any) -> Any:
    if isinstance(value, str):
        return _TMP_PATH.sub("<tmp>", value)
    if isinstance(value, dict):
        return {key: _without_tmp(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_without_tmp(item) for item in value]
    return value


def refusal(error: BaseException) -> dict[str, Any]:
    """An error as this script records it: ``_record.raised`` with two additions.

    The wrapped arm refusal keeps its code and context under ``cause`` and its message as
    present; temporary paths become ``<tmp>``.
    """
    out = raised(error)
    if out.get("code") == WRAPPED:
        out["context"]["error"] = "<prose present>"
        if error.__context__ is not None:
            out["cause"] = raised(error.__context__)
    return _without_tmp(out)


_ARTIFACT_ID = re.compile(r"artifact:[0-9a-f-]{36}:[0-9a-f-]{36}")
_DIGEST = re.compile(r"^(sha256:)?[0-9a-f]{64}$")


def without_identity(value: Any) -> Any:
    """A recorded value without the identifiers of one artifact publication.

    Publishing an artifact draws a random generation, so its identifier, and every digest
    derived from it (snapshot, family and verdict identities), differs between two runs.
    Decision families come back ordered by their family identity, so they are recorded in
    the order of their remaining content.
    """
    if isinstance(value, str):
        return "<digest>" if _DIGEST.match(value) else _ARTIFACT_ID.sub("artifact:<id>", value)
    if isinstance(value, dict):
        out = {without_identity(key): without_identity(item) for key, item in value.items()}
        families = out.get("families")
        if isinstance(families, list):
            out["families"] = sorted(families, key=lambda item: json.dumps(item, sort_keys=True))
        return out
    if isinstance(value, list):
        return [without_identity(item) for item in value]
    return value


def tried(thunk: Callable[[], Any]) -> Any:
    """A sub-result of a call: its normalised value, or the refusal it raised."""
    try:
        return norm(thunk())
    except Exception as error:
        return {"$raised": refusal(error)}


def each(cases: Mapping[str, Callable[[], Any]]) -> dict[str, Any]:
    """Named sub-results, each tried on its own."""
    return {name: tried(thunk) for name, thunk in cases.items()}


def codes(thunk: Callable[[], Any]) -> dict[str, Any]:
    """A sub-result together with the coded warnings it alone emitted."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = tried(thunk)
    emitted = sorted(
        {
            (type(item.message).__name__, str(getattr(item.message, "code", "")))
            for item in caught
            if type(item.message).__module__.startswith("increment")
        }
    )
    contexts = [
        _without_tmp(norm(dict(getattr(item.message, "context", {}) or {})))
        for item in caught
        if type(item.message).__module__.startswith("increment")
    ]
    return {"value": value, "warnings": [list(item) for item in emitted], "contexts": contexts}


_NOTE_RATIO = re.compile(r"is ([0-9.]+) times as wide")


def describe(row: Any) -> dict[str, Any]:
    """One readout row: the row itself, and what a user computes from it.

    ``note_ratio`` is the widening a widened row states in its ``note``; ``note`` itself is
    kept verbatim on the row.
    """
    note = getattr(row, "note", None)
    ratio = _NOTE_RATIO.search(note) if isinstance(note, str) else None
    return {
        "row": row,
        "p_value": tried(row.p_value),
        "stat_sig": tried(row.stat_sig),
        "reason": tried(lambda: row.reason),
        "note_ratio": None if ratio is None else float(ratio.group(1)),
    }


def read(
    experiment: Any,
    reader: Any,
    *,
    full: bool = False,
    backend: str = "polars",
    view: Any = None,
    only: Sequence[str] | None = None,
    run_options: Mapping[str, Any] | None = None,
    then: Callable[[Any, Any, Any], Any] | None = None,
) -> dict[str, Any]:
    """Run the experiment and record its rows and decisions.

    ``full`` adds the readout frame, the effects and the metadata. ``view`` is declared on
    the experiment and read alone. ``only`` keeps the rows of the named metrics: a mean read
    from the warehouse beside a quantile differs in its last digits between two runs.
    ``then(experiment, reader, result)`` adds whatever else the call reads afterwards.
    """
    out: dict[str, Any] = {}
    options = dict(run_options or {})
    try:
        if view is not None:
            experiment = experiment.with_views(view)
            options.setdefault("views", (view,))
        result = run(experiment, reader, **options)
    except Exception as error:
        return {"run": {"$raised": refusal(error)}}
    rows = (lambda: result.readout(view)) if view is not None else result.readout
    out["rows"] = tried(
        lambda: [describe(row) for row in rows() if only is None or row.metric in only]
    )
    out["decisions"] = tried(lambda: result.decisions)
    if full:
        out["readout"] = tried(lambda: rows().to_frame(backend=backend))
        out["effects"] = tried(lambda: result.effects)
        out["metadata"] = tried(lambda: result.metadata)
    if then is not None:
        out["then"] = tried(lambda: then(experiment, reader, result))
    return out


def analyze(frame: Any, *, reading: Mapping[str, Any] | None = None, **binding: Any) -> Any:
    """Bind a frame and read it; a refusal at binding is recorded under ``bind``."""
    try:
        experiment, reader = from_frame(frame, **binding)
    except Exception as error:
        return {"bind": {"$raised": refusal(error)}}
    try:
        return read(experiment, reader, **dict(reading or {}))
    finally:
        reader.close()


def summary(
    columns: Any,
    metrics: Any = None,
    *,
    backend: str = "polars",
    reading: Mapping[str, Any] | None = None,
    **more: Any,
) -> Any:
    """The usual unit-summary binding of this script's columns."""
    binding = {"shape": "summary", "unit": "user_id", "group": "variant", "control": C}
    binding.update(more)
    if "design" in binding:
        binding.pop("control")
    frame = as_frame(columns, backend) if isinstance(columns, Mapping) else columns
    return analyze(frame, reading=reading, metrics=[P90] if metrics is None else metrics, **binding)


def quantile(q: Any = 0.9, name: str = "latency", **more: Any) -> MetricSpec:
    """A quantile metric over the ``latency`` column."""
    if name != "latency":
        more.setdefault("value_column", "latency")
    return MetricSpec(name=name, type="quantile", quantile=q, **more)


def as_frame(columns: Mapping[str, Sequence[Any]], backend: str = "polars") -> Any:
    """Columns as a dataframe of the named library."""
    if backend == "polars":
        return pl.DataFrame(dict(columns), strict=False)
    if backend == "pandas":
        return pd.DataFrame(dict(columns))
    if backend == "pyarrow":
        return pa.table(dict(columns))
    raise ValueError(backend)


@contextmanager
def scratch() -> Iterator[Path]:
    """A temporary directory whose path ``refusal`` recognises."""
    with tempfile.TemporaryDirectory(prefix=TMP_PREFIX) as directory:
        yield Path(directory)


# --------------------------------------------------------------------------------------
# Inputs: seeded per-unit values that do not depend on the numpy version; the guide's own
# examples keep the numpy generator they are written with.
# --------------------------------------------------------------------------------------

_NORMAL = statistics.NormalDist()


def draws(
    n: int, seed: int, *, sigma: float = 0.6, scale: float = 1.0, decimals: int | None = None
) -> list[float]:
    """``n`` log-normal values, optionally rounded to ``decimals`` places."""
    rng = random.Random(seed)
    values = [
        scale * math.exp(sigma * _NORMAL.inv_cdf(min(max(rng.random(), 1e-12), 1 - 1e-12)))
        for _ in range(n)
    ]
    return values if decimals is None else [round(value, decimals) for value in values]


def units(arms: Mapping[str, Sequence[Any]], **extra: Sequence[Any]) -> dict[str, list[Any]]:
    """One row per unit: ``user_id``, ``variant`` and ``latency``, arm after arm."""
    columns: dict[str, list[Any]] = {"user_id": [], "variant": [], "latency": []}
    for arm, values in arms.items():
        columns["user_id"] += [f"{arm}-{index:05d}" for index in range(len(values))]
        columns["variant"] += [arm] * len(values)
        columns["latency"] += list(values)
    for name, values in extra.items():
        columns[name] = list(values)
    return columns


def two_arms(
    n: int = 400,
    *,
    seed: int = 11,
    lift: float = 1.25,
    sigma: float = 0.6,
    decimals: int | None = None,
) -> dict[str, list[Any]]:
    """Control and one treatment arm of ``n`` units each; treatment is scaled by ``lift``."""
    return units(
        {
            C: draws(n, seed, sigma=sigma, decimals=decimals),
            T: draws(n, seed + 1, sigma=sigma, scale=lift, decimals=decimals),
        }
    )


def three_arms(n: int = 300) -> dict[str, list[Any]]:
    """Control and two treatment arms, with a mean and a conversion column beside latency."""
    columns = units(
        {
            C: draws(n, 21),
            T: draws(n, 22, scale=1.15),
            "variant_b": draws(n, 23, scale=1.15**2),
        }
    )
    columns["revenue"] = [3.0 * value + 1.0 for value in columns["latency"]]
    columns["converted"] = [int(value > 1.0) for value in columns["latency"]]
    return columns


def shuffled(columns: Mapping[str, Sequence[Any]], seed: int) -> dict[str, list[Any]]:
    """The same rows in another order."""
    order = list(range(len(next(iter(columns.values())))))
    random.Random(seed).shuffle(order)
    return {name: [values[index] for index in order] for name, values in columns.items()}


def with_values(values: Sequence[Any], n: int = 60) -> dict[str, list[Any]]:
    """Two arms of ``n`` units holding ``values`` (control first)."""
    assert len(values) == 2 * n
    return units({C: values[:n], T: values[n:]})


P90 = quantile(0.9)
P50 = quantile(0.5)
BASE = two_arms()
SMALL = two_arms(60, seed=31)


def guide_frame() -> pl.DataFrame:
    """The frame of the quantile guide's example, as written there."""
    rng = np.random.default_rng(12)
    n = 2000
    variant = np.where(rng.random(n) < 0.5, "treatment", "control")
    latency = np.exp(rng.normal(4.5, 0.5, n)) + np.where(variant == "treatment", -15.0, 0.0)
    latency = np.clip(latency, 1.0, None)
    return pl.DataFrame(
        {"user_id": [f"u{i}" for i in range(n)], "variant": variant, "latency_ms": latency}
    )


# --------------------------------------------------------------------------------------
# guide: the examples of the guide and reference pages, as written there
# --------------------------------------------------------------------------------------


@call("guide.quantile_metrics.p90", "the quantile guide's example: p90 latency, 2,000 units")
def _guide_p90() -> Any:
    experiment, reader = from_frame(
        guide_frame(),
        shape="summary",
        unit="user_id",
        group="variant",
        control="control",
        metrics=[MetricSpec(name="latency_ms", type="quantile", quantile=0.9)],
    )
    return read(
        experiment,
        reader,
        full=True,
        then=lambda _e, _r, result: {
            "printed": [
                f"p90 relative lift: {r.lift.value:+.2%} [{r.lift.lb:+.2%}, {r.lift.ub:+.2%}]"
                for r in result.readout()
            ],
            "cells": result.cells,
            "result_frame": result.to_frame(backend="polars"),
        },
    )


HEAVY_METRIC = [{"name": "latency", "type": "quantile", "quantile": 0.5}]


def heavy_pilot() -> np.ndarray:
    """The heavy-tailed pilot of the planning reference's example."""
    return np.random.default_rng(0).lognormal(0.0, 2.0, 1_000)


def latency_experiment(groups: Any, values: Any) -> Any:
    """``latency_experiment`` of the planning reference's example."""
    frame = pd.DataFrame({"unit": range(len(values)), "group": groups, "latency": values})
    return from_frame(
        frame, shape="summary", unit="unit", group="group", control="control", metrics=HEAVY_METRIC
    )


def unavailable_share(
    pilot: np.ndarray, n_per_arm: int, relative_lift: float, draws: int = 40, seed: int = 1
) -> dict[str, Any]:
    """``unavailable_share`` of the planning reference's example, with its tallies."""
    rng = np.random.default_rng(seed)
    unavailable = 0
    failure_codes: dict[str, int] = {}
    for _ in range(draws):
        drawn = rng.choice(pilot, 2 * n_per_arm, replace=False)
        drawn[n_per_arm:] *= 1.0 + relative_lift
        groups = ["control"] * n_per_arm + ["treatment"] * n_per_arm
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", IncrementWarning)  # the per-cell refusal notice
            (cell,) = run(*latency_experiment(groups, drawn)).readout()
        failure_codes[str(cell.failure_code)] = failure_codes.get(str(cell.failure_code), 0) + 1
        if cell.failure_code == "estimation.engine.lift_guard":
            unavailable += cell.reason == "delta_method_unreliable"
    return {
        "share": unavailable / draws,
        "printed": f"{n_per_arm} per arm: {unavailable / draws:.0%} report no lift",
        "failure_codes": failure_codes,
    }


@call(
    "guide.planning_methods.plan_against_readout",
    "the planning reference's example: a heavy-tailed median planned at the log-SE limit",
)
def _guide_plan_against_readout() -> Any:
    pilot = heavy_pilot()
    baseline = planning_baseline(*latency_experiment("control", pilot), "latency")
    plan = codes(lambda: required_sample_size(5.0, baseline))  # a sixfold median
    planned = plan["value"].get("n_per_arm")
    return {
        "baseline": tried(lambda: baseline.model_dump(exclude={"pilot_values"})),
        "pilot_values": len(baseline.pilot_values),
        "plan": plan,
        "at_plan": tried(lambda: unavailable_share(pilot, planned, 5.0)),
        "at_100": tried(lambda: unavailable_share(pilot, 100, 5.0)),
    }


@call(
    "guide.power_analysis.save_and_reload",
    "the power guide's example: a quantile baseline saved as JSON and restored",
)
def _guide_save_and_reload() -> Any:
    latency = np.round(np.random.default_rng(3).lognormal(3.0, 0.5, 400), 2)
    pilot = pd.DataFrame(
        {"unit": range(400), "group": ["control", "treatment"] * 200, "latency": latency}
    )
    experiment, reader = from_frame(
        pilot,
        shape="summary",
        unit="unit",
        group="group",
        control="control",
        metrics=[{"name": "latency", "type": "quantile", "quantile": 0.5}],
    )
    latency_baseline = planning_baseline(experiment, reader, "latency")
    text = latency_baseline.model_dump_json()
    restored = Baseline.model_validate_json(text)
    return {
        "baseline": tried(lambda: latency_baseline),
        "saved": tried(lambda: json.loads(text)),
        "restored_class": type(restored).__name__,
        "restored_equal": restored == latency_baseline,
        "plans_as_before": each(
            {
                "original": lambda: required_sample_size(0.2, latency_baseline),
                "restored": lambda: required_sample_size(0.2, restored),
            }
        ),
        "without_pilot_values": tried(
            lambda: Baseline.model_validate_json(
                json.dumps({k: v for k, v in json.loads(text).items() if k != "pilot_values"})
            )
        ),
    }


# --------------------------------------------------------------------------------------
# option: every documented option of a quantile metric on the dataframe path
# --------------------------------------------------------------------------------------


@call("option.default", "p90 of two 400-unit arms, no plan: the default alpha and methods")
def _option_default() -> Any:
    return summary(BASE, reading={"full": True})


@call(
    "option.quantile.values",
    "q at a median, typical tails, the smallest and largest representable, and outside (0, 1)",
)
def _option_quantile_values() -> Any:
    levels = {
        "0.5": 0.5,
        "0.9": 0.9,
        "0.99": 0.99,
        "0.25": 0.25,
        "0.01": 0.01,
        "0.999_too_few_units": 0.999,
        "smallest": 5e-324,
        "largest": math.nextafter(1.0, 0.0),
        "0.0": 0.0,
        "1.0": 1.0,
        "-0.1": -0.1,
        "1.5": 1.5,
        "none": None,
    }
    return each({name: (lambda q=q: summary(BASE, [quantile(q)])) for name, q in levels.items()})


def arm_se(values: Any, q: Any, *alpha: Any) -> dict[str, Any]:
    """``log_quantile_se`` as plain floats, with the types it returned."""
    point, se = log_quantile_se(values, q, *alpha)
    return {
        "point": float(point),
        "se": float(se),
        "types": [type(point).__name__, type(se).__name__],
    }


def floor_case(q: float, n: int, alpha: float = 0.05) -> Any:
    """Arms of ``n`` units at quantile ``q``: the readout and the arm function, side by side."""
    values = draws(n, 41)
    return {
        "run": summary(
            units({C: values, T: draws(n, 42, scale=1.3)}),
            [quantile(q)],
            **({} if alpha == 0.05 else {"plan": AnalysisPlan(alpha=alpha)}),
        ),
        "arm": tried(lambda: arm_se(np.asarray(values), q, alpha)),
    }


@call(
    "option.quantile.feasibility_floor",
    "the smallest arm with a bracket, and one unit fewer, per (q, alpha)",
)
def _option_feasibility_floor() -> Any:
    cases = {
        "q0.5_alpha0.05": (0.5, 6, 0.05),
        "q0.9_alpha0.05": (0.9, 36, 0.05),
        "q0.1_alpha0.05": (0.1, 36, 0.05),
        "q0.99_alpha0.05": (0.99, 368, 0.05),
        "q0.5_alpha0.01": (0.5, 8, 0.01),
        "q0.9_alpha0.01": (0.9, 51, 0.01),
    }
    out: dict[str, Any] = {}
    for name, (q, n, alpha) in cases.items():
        out[f"{name}.at_{n}"] = floor_case(q, n, alpha)
        out[f"{name}.at_{n - 1}"] = floor_case(q, n - 1, alpha)
    return out


@call(
    "option.quantile.floor_in_one_arm",
    "only the treatment arm, then only the control arm, is below the floor",
)
def _option_floor_one_arm() -> Any:
    return {
        "treatment_short": summary(units({C: draws(60, 41), T: draws(5, 42)}), [P50]),
        "control_short": summary(units({C: draws(5, 41), T: draws(60, 42)}), [P50]),
    }


@call(
    "option.alpha.values",
    "plan alpha at its default, typical values, both ends and just outside (0, 1)",
)
def _option_alpha_values() -> Any:
    alphas = {
        "0.05": 0.05,
        "0.1": 0.1,
        "0.01": 0.01,
        "0.5": 0.5,
        "1e-06": 1e-6,
        "0.999_guarded": 0.999,
        "largest": math.nextafter(1.0, 0.0),
        "1e-300_no_bracket": 1e-300,
        "smallest_half_underflows": 5e-324,
        "0.0": 0.0,
        "1.0": 1.0,
        "-0.1": -0.1,
        "1.5": 1.5,
    }
    return each(
        {
            name: (lambda a=a: summary(BASE, plan=AnalysisPlan(primary="latency", alpha=a)))
            for name, a in alphas.items()
        }
    )


@call(
    "option.alpha.unassigned_plan",
    "a plan that names no role: the metric is read as a secondary, at the plan's alpha",
)
def _option_alpha_unassigned() -> Any:
    return each(
        {
            "0.05": lambda: summary(BASE, plan=AnalysisPlan()),
            "0.1": lambda: summary(BASE, plan=AnalysisPlan(alpha=0.1)),
            "0.999_guarded": lambda: summary(BASE, plan=AnalysisPlan(alpha=0.999)),
        }
    )


THREE = three_arms()
THREE_METRICS = [
    quantile(0.9),
    quantile(0.5, "p50"),
    MetricSpec(name="revenue"),
    MetricSpec(name="converted", type="conversion"),
]


@call("option.alpha.alone", "one quantile primary, one treatment arm: alpha is not divided")
def _option_alpha_alone() -> Any:
    return summary(BASE, plan=AnalysisPlan(primary="latency"), reading={"full": True})


@call("option.alpha.split_over_arms", "one quantile primary, two treatment arms: alpha / 2")
def _option_alpha_arms() -> Any:
    return summary(THREE, plan=AnalysisPlan(primary="latency"), reading={"full": True})


@call(
    "option.alpha.split_over_primaries",
    "a quantile and a mean primary, two treatment arms: alpha / 4 on each cell",
)
def _option_alpha_primaries() -> Any:
    return summary(THREE, THREE_METRICS, plan=AnalysisPlan(primary=("latency", "revenue")))


@call(
    "option.alpha.secondary_family",
    "quantiles among secondaries: selection by the inverted p-value, selected cells reissued",
)
def _option_alpha_secondaries() -> Any:
    plan = {"primary": "revenue", "secondaries": ("latency", "p50", "converted")}
    return each(
        {
            "q0.1": lambda: summary(
                THREE, THREE_METRICS, plan=AnalysisPlan(**plan), reading={"full": True}
            ),
            "q0.01": lambda: summary(THREE, THREE_METRICS, plan=AnalysisPlan(**plan, q=0.01)),
            "alpha0.01": lambda: summary(
                THREE, THREE_METRICS, plan=AnalysisPlan(**plan, alpha=0.01)
            ),
            "largest_q": lambda: summary(
                THREE, THREE_METRICS, plan=AnalysisPlan(**plan, q=math.nextafter(1.0, 0.0))
            ),
            "run_metrics_subset": lambda: summary(
                THREE,
                THREE_METRICS,
                plan=AnalysisPlan(**plan),
                reading={"run_options": {"metrics": ["latency"]}},
            ),
        }
    )


@call("option.alpha.view_multiplicity", "the plan's view_multiplicity, each correction")
def _option_view_multiplicity() -> Any:
    return each(
        {
            name: (
                lambda spec=spec: summary(
                    THREE,
                    THREE_METRICS,
                    plan=AnalysisPlan(primary="latency", view_multiplicity=spec),
                )
            )
            for name, spec in {
                "none": MultiplicitySpec(correction="none"),
                "bh": MultiplicitySpec(correction="bh", q=0.1),
                "bonferroni": MultiplicitySpec(correction="bonferroni"),
            }.items()
        }
    )


def with_holes(columns: Mapping[str, Sequence[Any]], hole: Any = None) -> dict[str, list[Any]]:
    """Every tenth unit's latency (from the fourth) replaced by ``hole``."""
    out = {name: list(values) for name, values in columns.items()}
    out["latency"] = [hole if i % 10 == 3 else v for i, v in enumerate(out["latency"])]
    return out


@call("option.missing", "null and NaN outcomes under each missing= policy")
def _option_missing() -> Any:
    policies = ("error", "zero", "skip", "impute", "drop")
    out = {
        f"null.{policy}": tried(
            lambda p=policy: summary(with_holes(SMALL), [quantile(0.5, missing=p)])
        )
        for policy in policies
    }
    out.update(
        {
            f"nan.{policy}": tried(
                lambda p=policy: summary(
                    with_holes(SMALL, float("nan")), [quantile(0.5, missing=p)]
                )
            )
            for policy in ("error", "zero", "skip")
        }
    )
    out["pandas_nan.skip"] = tried(
        lambda: summary(with_holes(SMALL), [quantile(0.5, missing="skip")], backend="pandas")
    )
    return out


@call("option.preferred_direction", "each preferred_direction, as a primary")
def _option_direction() -> Any:
    return each(
        {
            str(direction): (
                lambda d=direction: summary(
                    BASE,
                    [quantile(0.9, preferred_direction=d)],
                    plan=AnalysisPlan(primary="latency"),
                )
            )
            for direction in (None, "increase", "decrease", "neutral")
        }
    )


@call("option.declaration_forms", "a MetricSpec, a mapping, a value_column and a text q")
def _option_declaration_forms() -> Any:
    return each(
        {
            "metric_spec": lambda: summary(
                BASE, [MetricSpec(name="latency", type="quantile", quantile=0.5)]
            ),
            "mapping": lambda: summary(
                BASE, [{"name": "latency", "type": "quantile", "quantile": 0.5}]
            ),
            "value_column": lambda: summary(BASE, [quantile(0.5, "median_latency")]),
            "text_q": lambda: summary(BASE, [quantile("0.5")]),
            "two_quantiles_one_column": lambda: summary(
                BASE, [quantile(0.5, "p50"), quantile(0.9, "p90")]
            ),
            "shorthand_type_name": lambda: summary(BASE, {"latency": "quantile"}),
        }
    )


@call("option.methods", "decision and sensitivity methods: declared on the metric and at run")
def _option_methods() -> Any:
    return each(
        {
            "sensitivity_declared": lambda: summary(
                BASE, [quantile(0.9, sensitivity_methods=(Method(name="check"),))]
            ),
            "decision_and_two_sensitivity": lambda: summary(
                BASE,
                [
                    quantile(
                        0.9,
                        decision_method=Method(name="a"),
                        sensitivity_methods=(Method(name="b"), Method(name="c")),
                    )
                ],
                plan=AnalysisPlan(primary="latency"),
                reading={"full": True},
            ),
            "run_sensitivity": lambda: summary(
                BASE, reading={"run_options": {"sensitivity_methods": [Method(name="check")]}}
            ),
            "run_no_sensitivity": lambda: summary(
                BASE,
                [quantile(0.9, sensitivity_methods=(Method(name="check"),))],
                reading={"run_options": {"sensitivity_methods": []}},
            ),
            "run_decision_renamed": lambda: summary(
                BASE, reading={"run_options": {"decision_method": Method(name="renamed")}}
            ),
            "explicit_unadjusted_procedure": lambda: summary(
                BASE,
                reading={
                    "run_options": {"decision_method": Method(name="plain", procedure="unadjusted")}
                },
            ),
        }
    )


@call("option.run", "run options a quantile accepts: metrics, estimands, coherence")
def _option_run() -> Any:
    return each(
        {
            "metrics": lambda: summary(
                BASE,
                [quantile(0.9), quantile(0.5, "p50")],
                reading={"run_options": {"metrics": ["p50"]}},
            ),
            "estimands_itt": lambda: summary(BASE, reading={"run_options": {"estimands": ["itt"]}}),
            "coherence_live": lambda: summary(BASE, reading={"run_options": {"coherence": "live"}}),
        }
    )


# --------------------------------------------------------------------------------------
# tie: tied and rounded outcomes, and the threshold of twelve repeated values
# --------------------------------------------------------------------------------------


@call("tie.rounded", "log-normal outcomes rounded to 2, 1 and 0 places: widened rows and notes")
def _tie_rounded() -> Any:
    return each(
        {
            f"{decimals}dp.q{q}": (
                lambda d=decimals, q=q: summary(two_arms(decimals=d), [quantile(q)])
            )
            for decimals in (2, 1, 0)
            for q in (0.5, 0.9)
        }
    )


def repeated_arm(repeats: int, lead: int, *, scale: float = 1.0, values: int = 100) -> list[float]:
    """``values`` recorded values from 100, each ``repeats`` times, after ``lead`` singletons."""
    grid = [scale * (100.0 + k) for k in range(values) for _ in range(repeats)]
    return [scale * (0.5 + 0.001 * k) for k in range(lead)] + grid


@call(
    "tie.resolved_threshold",
    "the 95% bracket spans 12 repeated values (classical) or 11 (widened), per arm",
)
def _tie_resolved_threshold() -> Any:
    twelve, eleven = repeated_arm(4, 0), repeated_arm(4, 1)
    return {
        "arm_facts": each(
            {
                "twelve": lambda: QuantileArm.of(np.sort(np.asarray(twelve)), 0.5),
                "eleven": lambda: QuantileArm.of(np.sort(np.asarray(eleven)), 0.5),
                "threshold": lambda: RESOLVED_REPEATED_VALUES,
            }
        ),
        "both_resolved": summary(units({C: twelve, T: repeated_arm(4, 0, scale=1.02)}), [P50]),
        "control_unresolved": summary(units({C: eleven, T: repeated_arm(4, 0, scale=1.02)}), [P50]),
        "treatment_unresolved": summary(
            units({C: twelve, T: repeated_arm(4, 1, scale=1.02)}), [P50]
        ),
        "both_unresolved": summary(units({C: eleven, T: repeated_arm(4, 1, scale=1.02)}), [P50]),
    }


@call("tie.collapsed_bracket", "a bracket collapsed onto one value: zero classical width")
def _tie_collapsed() -> Any:
    counts = [1.0] * 10 + [2.0] * 80 + [3.0] * 10
    spread = [1.0] * 30 + [2.0] * 40 + [3.0] * 30
    return {
        "both_collapsed": summary(units({C: counts, T: [2.0 * v for v in counts]}), [P50]),
        "one_collapsed": summary(units({C: counts, T: spread}), [P50]),
        "two_recorded_values": summary(with_values([5.0, 6.0] * 60), [P50]),
        "arm": each(
            {
                "collapsed": lambda: arm_se(np.asarray(counts), 0.5),
                "facts": lambda: QuantileArm.of(np.asarray(counts), 0.5),
            }
        ),
    }


@call("tie.off_grid", "a recording grid with values off it, and prices ending in .99 and .00")
def _tie_off_grid() -> Any:
    grid = draws(300, 51, decimals=1)
    off = draws(300, 52)
    mixed = [g if i % 5 else o for i, (g, o) in enumerate(zip(grid, off, strict=True))]
    prices = [
        (math.floor(4.0 * v) + (0.99 if i % 2 else 0.0)) for i, v in enumerate(draws(300, 53))
    ]
    treatment = draws(300, 54, scale=1.1)
    return {
        "one_fifth_off_grid": summary(units({C: mixed, T: treatment}), [P50]),
        "single_coincidental_tie": summary(units({C: [*off[:-1], off[0]], T: treatment}), [P50]),
        "price_endings": summary(
            units({C: [p + 1.0 for p in prices], T: [1.1 * (p + 1.0) for p in prices]}), [P50]
        ),
    }


# --------------------------------------------------------------------------------------
# unavailable: every way a row comes back without a number, and each warning
# --------------------------------------------------------------------------------------


def geometric(n: int, step: float, *, shift: float = 0.0, centre: int = 0) -> list[float]:
    """``exp(shift + step * (k - centre))`` for ``k = 1..n``: log-spaced by ``step``."""
    return [math.exp(shift + step * (k - centre)) for k in range(1, n + 1)]


GUARD_ARMS = units(
    {C: geometric(200, 0.01), "narrow": geometric(200, 0.01), "wide": geometric(40, 0.2)}
)


@call(
    "unavailable.lift_guard",
    "an arm whose log-scale SE is 0.5 or more: an unavailable row, by method role and plan role",
)
def _unavailable_lift_guard() -> Any:
    check = [quantile(0.5, sensitivity_methods=(Method(name="check"),))]
    return {
        "no_plan": summary(GUARD_ARMS, check, reading={"full": True}),
        "primary": summary(GUARD_ARMS, check, plan=AnalysisPlan(primary="latency")),
        "secondary": summary(GUARD_ARMS, check, plan=AnalysisPlan(secondaries=("latency",))),
        "only_treatment_arm": summary(
            units({C: geometric(200, 0.01), T: geometric(40, 0.2)}),
            check,
            plan=AnalysisPlan(primary="latency"),
        ),
    }


@call(
    "unavailable.lift_guard_threshold",
    "combined log SE just below and just above 0.5: 10 and 12 bracket steps of 0.19 at n=25",
)
def _unavailable_guard_threshold() -> Any:
    tight = geometric(25, 0.001)

    def at(step: float) -> Any:
        return summary(units({C: tight, T: geometric(25, step, centre=13)}), [P50])

    return {"step_0.19": at(0.19), "step_0.196": at(0.196), "step_0.2": at(0.2)}


def family_arms(wide_shift: float, *, null_arm: bool = False) -> dict[str, list[Any]]:
    """A tight control, a far-shifted tight arm and a wide arm; optionally an arm like control."""
    arms = {
        C: geometric(25, 0.001),
        "shifted": geometric(25, 0.001, shift=5.0),
        "wide": geometric(25, 0.19, shift=wide_shift, centre=13),
    }
    if null_arm:
        arms["same"] = geometric(25, 0.001)
    return units(arms)


@call(
    "unavailable.family_reissue",
    "a secondary family: an unselected arm keeps its nominal cell; a selected one is reissued",
)
def _unavailable_family_reissue() -> Any:
    plan = AnalysisPlan(secondaries=["latency"], alpha=0.05, q=0.05)
    return {
        "wide_unselected": summary(family_arms(0.0), [P50], plan=plan),
        "wide_selected_two_of_two": summary(family_arms(5.0), [P50], plan=plan),
        "wide_selected_two_of_three": summary(
            family_arms(5.0, null_arm=True), [P50], plan=plan, reading={"full": True}
        ),
        "wide_primary_split_alpha": summary(
            family_arms(5.0), [P50], plan=AnalysisPlan(primary="latency")
        ),
    }


@call("unavailable.p_value_ends", "the p-value at its ceiling of one and its floor of 1e-300")
def _unavailable_p_value_ends() -> Any:
    ramp = [1.0 + k / 2400 for k in range(2400)]
    return {
        "equal_arms_p_one": summary(units({C: draws(100, 61), T: draws(100, 61)}), [P50]),
        "equal_quantiles_p_one": summary(
            units({C: geometric(41, 0.01, centre=21), T: geometric(41, 0.03, centre=21)}), [P50]
        ),
        "disjoint_arms_floor": summary(units({C: ramp, T: [9.0 + v for v in ramp]}), [P50]),
        "disjoint_arms_no_bracket_at_floor": summary(
            units({C: ramp[:900], T: [9.0 + v for v in ramp[:900]]}), [P50]
        ),
        "secondary_p_one_unselected": summary(
            units({C: draws(100, 61), T: draws(100, 61)}),
            [P50],
            plan=AnalysisPlan(secondaries=("latency",), q=math.nextafter(1.0, 0.0)),
        ),
    }


# --------------------------------------------------------------------------------------
# refuse: declarations, columns and domains, values, unsupported options, argument types
# --------------------------------------------------------------------------------------

PRE = CupedCovariate(name="pre", kind="continuous")
CUPED = Method(name="cuped", variance_reduction="cuped", covariates=(PRE,))


def covariates(columns: Mapping[str, Sequence[Any]]) -> dict[str, list[Any]]:
    """The columns with a covariate, a segment, a cluster, an uptake flag and exposure order."""
    out = {name: list(values) for name, values in columns.items()}
    n = len(out["latency"])
    out["pre"] = [0.5 * value + 1.0 for value in out["latency"]]
    out["country"] = [("US", "CA", "GB")[i % 3] for i in range(n)]
    out["store"] = [f"s{i % 40:02d}" for i in range(n)]
    out["took"] = [i % 2 for i in range(n)]
    out["converted"] = [int((i * 7) % 10 < 4) for i in range(n)]
    out["exposure"] = list(range(n))
    return out


RICH = covariates(BASE)


@call("refuse.declaration", "declarations a quantile metric does not accept, on MetricSpec")
def _refuse_declaration() -> Any:
    return each(
        {
            "q_zero": lambda: summary(BASE, [quantile(0.0)]),
            "q_one": lambda: summary(BASE, [quantile(1.0)]),
            "q_missing": lambda: summary(BASE, [MetricSpec(name="latency", type="quantile")]),
            "q_nan": lambda: summary(BASE, [quantile(float("nan"))]),
            "q_on_a_mean": lambda: summary(BASE, [MetricSpec(name="latency", quantile=0.5)]),
            "window_days": lambda: summary(BASE, [quantile(0.9, window_days=7)]),
            "threshold_days": lambda: summary(BASE, [quantile(0.9, threshold_days=7)]),
            "numerator": lambda: summary(BASE, [quantile(0.9, numerator="latency")]),
            "denominator": lambda: summary(BASE, [quantile(0.9, denominator="latency")]),
            "winsorization": lambda: summary(
                BASE, [quantile(0.9, winsorization=Winsorization(upper_percentile=0.99))]
            ),
            "cuped_decision": lambda: summary(RICH, [quantile(0.9, decision_method=CUPED)]),
            "cuped_sensitivity": lambda: summary(
                RICH, [quantile(0.9, sensitivity_methods=(CUPED,))]
            ),
            "unknown_field": lambda: summary(
                BASE, [{"name": "latency", "type": "quantile", "quantile": 0.5, "percentile": 50}]
            ),
            "mapping_without_q": lambda: summary(BASE, [{"name": "latency", "type": "quantile"}]),
            "unknown_type": lambda: summary(BASE, [{"name": "latency", "type": "p90"}]),
        }
    )


def panel_columns(
    columns: Mapping[str, Sequence[Any]], *, exposure: bool = True
) -> dict[str, list[Any]]:
    """One row per unit per day: nothing on the first day, the unit's value on the second."""
    n = len(columns["latency"])
    out: dict[str, list[Any]] = {
        name: list(values) + list(values) for name, values in columns.items()
    }
    out["latency"] = [0.0] * n + list(columns["latency"])
    out["date"] = [dt.date(2024, 1, 3)] * n + [dt.date(2024, 1, 5)] * n
    if exposure:
        out["enrolled_on"] = [dt.date(2024, 1, 2)] * (2 * n)
    return out


def panel(
    columns: Mapping[str, Sequence[Any]],
    metrics: Any = None,
    *,
    exposure: bool = True,
    reading: Mapping[str, Any] | None = None,
    **more: Any,
) -> Any:
    """The unit-panel binding of this script's columns."""
    binding: dict[str, Any] = {"shape": "panel", "date": "date"}
    if exposure:
        binding["exposure_date"] = "enrolled_on"
    binding.update(more)
    return summary(
        as_frame(panel_columns(columns, exposure=exposure)), metrics, reading=reading, **binding
    )


@call("refuse.window_days", "window_days on a quantile, on a summary and on a panel")
def _refuse_window_days() -> Any:
    windowed = {"name": "latency", "type": "quantile", "quantile": 0.5, "window_days": 3}
    return each(
        {
            "metric_spec": lambda: quantile(0.5, window_days=3),
            "summary": lambda: summary(SMALL, [windowed]),
            "panel": lambda: panel(SMALL, [windowed]),
            "panel_without_exposure_date": lambda: panel(SMALL, [windowed], exposure=False),
            "panel_windowed_mean_accepted": lambda: panel(
                SMALL, [MetricSpec(name="latency", window_days=3)]
            ),
        }
    )


@call("refuse.columns", "columns a quantile cannot read: absent, text, boolean, decimal, infinite")
def _refuse_columns() -> Any:
    values = SMALL["latency"]

    def swapped(latency: Sequence[Any], backend: str = "polars") -> Any:
        return summary({**SMALL, "latency": list(latency)}, [P50], backend=backend)

    return each(
        {
            "absent": lambda: summary(SMALL, [quantile(0.5, "missing", value_column="nope")]),
            "text_words": lambda: swapped(["fast" if v < 1 else "slow" for v in values]),
            "text_numbers": lambda: swapped([str(v) for v in values]),
            "boolean": lambda: swapped([v > 1.0 for v in values]),
            "decimal_polars": lambda: swapped([Decimal(str(round(v, 3))) for v in values]),
            "decimal_pandas": lambda: swapped(
                [Decimal(str(round(v, 3))) for v in values], "pandas"
            ),
            "decimal_pyarrow": lambda: swapped(
                [Decimal(str(round(v, 3))) for v in values], "pyarrow"
            ),
            "positive_infinity": lambda: swapped([math.inf, *values[1:]]),
            "negative_infinity": lambda: swapped([-math.inf, *values[1:]]),
            "nan": lambda: swapped([math.nan, *values[1:]]),
            "null": lambda: swapped([None, *values[1:]]),
        }
    )


@call(
    "refuse.values",
    "values without a log-scale interval: too few, non-positive, constant, one arm, no control",
)
def _refuse_values() -> Any:
    values = SMALL["latency"]
    control, treatment = values[:60], values[60:]
    spacing = float(np.spacing(1e300))
    adjacent = [1e300 + k * spacing for k in range(60)]
    return each(
        {
            "negative": lambda: summary(with_values([-v for v in values]), [P50]),
            "zero_quantile": lambda: summary(
                with_values([0.0 if i % 3 else v for i, v in enumerate(values)]), [P50]
            ),
            "zero_lower_bracket_end": lambda: summary(
                with_values([0.0 if i % 9 < 4 else v for i, v in enumerate(values)]), [P50]
            ),
            "zeros_below_the_bracket": lambda: summary(
                with_values([0.0 if i % 3 == 0 else v for i, v in enumerate(values)]), [P50]
            ),
            "zero_quantile_treatment_only": lambda: summary(
                units({C: control, T: [0.0 if i % 3 else v for i, v in enumerate(treatment)]}),
                [P50],
            ),
            "constant_both": lambda: summary(with_values([5.0] * 120), [P50]),
            "constant_control": lambda: summary(units({C: [5.0] * 60, T: treatment}), [P50]),
            "constant_treatment": lambda: summary(units({C: control, T: [5.0] * 60}), [P50]),
            "adjacent_doubles_same_log": lambda: summary(units({C: adjacent, T: adjacent}), [P50]),
            "control_only": lambda: summary(units({C: control}), [P50]),
            "control_not_in_frame": lambda: summary(SMALL, [P50], control="holdout"),
            "empty_frame": lambda: summary(units({C: [], T: []}), [P50]),
        }
    )


def run_with(**options: Any) -> dict[str, Any]:
    return {"run_options": options}


@call("refuse.cuped", "variance reduction requested at run: decision, sensitivity, unknown")
def _refuse_cuped() -> Any:
    return each(
        {
            "decision": lambda: summary(RICH, reading=run_with(decision_method=CUPED)),
            "sensitivity": lambda: summary(RICH, reading=run_with(sensitivity_methods=[CUPED])),
            "beside_a_mean": lambda: summary(
                RICH,
                [MetricSpec(name="pre"), quantile(0.9)],
                reading=run_with(decision_method=CUPED),
            ),
            "unknown_reduction": lambda: summary(
                RICH,
                reading=run_with(decision_method=Method(name="m", variance_reduction="cupac")),
            ),
            "finite_sample_conversion_inference": lambda: summary(
                RICH,
                reading=run_with(
                    decision_method=Method(name="m", conversion_inference="finite_sample")
                ),
            ),
        }
    )


@call("refuse.cluster", "a declared cluster: on the summary, with and without other metrics")
def _refuse_cluster() -> Any:
    return each(
        {
            "quantile_alone": lambda: summary(RICH, cluster="store"),
            "beside_a_mean": lambda: summary(
                RICH, [MetricSpec(name="pre"), quantile(0.9)], cluster="store"
            ),
            "cluster_grain": lambda: summary(RICH, cluster="store", intervention_grain="cluster"),
            "panel": lambda: panel(RICH, cluster="store"),
        }
    )


@call("refuse.breakout", "breakout, daily and as-of views of a quantile, summary and panel")
def _refuse_views() -> Any:
    segments = View(view="breakout")
    daily = View(view="daily", grain="daily")
    daily_values = View(view="daily", grain="daily", values=True)
    asof = View(view="asof", grain="asof")
    asof_values = View(view="asof", grain="asof", values=True)
    out = {
        "summary.breakout": lambda: summary(
            RICH, breakouts=["country"], reading={"view": segments}
        ),
        "summary.breakout_declared_whole_run": lambda: summary(RICH, breakouts=["country"]),
        "summary.breakout_beside_a_mean": lambda: summary(
            RICH,
            [MetricSpec(name="pre"), quantile(0.9)],
            breakouts=["country"],
            reading={"view": segments},
        ),
        "panel.breakout": lambda: panel(RICH, breakouts=["country"], reading={"view": segments}),
    }
    for name, view in {
        "daily": daily,
        "daily_values": daily_values,
        "asof": asof,
        "asof_values": asof_values,
    }.items():
        out[f"summary.{name}"] = lambda v=view: summary(RICH, reading={"view": v})
        out[f"panel.{name}"] = lambda v=view: panel(RICH, reading={"view": v})
        out[f"panel_without_exposure_date.{name}"] = lambda v=view: panel(
            RICH, exposure=False, reading={"view": v}
        )
    return each(out)


@call(
    "refuse.alternative",
    "one-sided alternatives, guardrail margins, a relative null and value_scale",
)
def _refuse_alternative() -> Any:
    lower = [quantile(0.9, preferred_direction="decrease")]

    def guard(**margin: Any) -> AnalysisPlan:
        return AnalysisPlan(guardrails=(ExperimentMetric(metric="latency", **margin),))

    return each(
        {
            "greater": lambda: summary(BASE, plan=AnalysisPlan(alternative="greater")),
            "less": lambda: summary(BASE, plan=AnalysisPlan(alternative="less")),
            "greater_primary": lambda: summary(
                BASE, plan=AnalysisPlan(primary="latency", alternative="greater")
            ),
            "guardrail_relative_margin": lambda: summary(BASE, lower, plan=guard(margin=0.05)),
            "guardrail_absolute_margin": lambda: summary(BASE, lower, plan=guard(margin_abs=5.0)),
            "guardrail_without_margin": lambda: summary(
                BASE, lower, plan=AnalysisPlan(guardrails=("latency",))
            ),
            "guardrail_without_direction": lambda: summary(
                BASE, plan=AnalysisPlan(guardrails=("latency",))
            ),
            "guardrail_zero_absolute_margin": lambda: summary(
                BASE, lower, plan=guard(margin_abs=0.0)
            ),
            "primary_with_margin": lambda: summary(
                BASE,
                lower,
                plan=AnalysisPlan(primary=ExperimentMetric(metric="latency", margin=0.05)),
            ),
            "primary_with_margin_no_direction": lambda: summary(
                BASE,
                plan=AnalysisPlan(primary=ExperimentMetric(metric="latency", margin=0.05)),
            ),
            "secondary_with_absolute_margin": lambda: summary(
                BASE,
                lower,
                plan=AnalysisPlan(
                    secondaries=(ExperimentMetric(metric="latency", margin_abs=1.0),)
                ),
            ),
            "value_scale_absolute": lambda: summary(
                BASE, reading=run_with(value_scale={"latency": "absolute"})
            ),
            "value_scale_relative": lambda: summary(
                BASE, reading=run_with(value_scale={"latency": "relative"})
            ),
            "value_scale_absolute_itt": lambda: summary(
                BASE, reading=run_with(value_scale={"itt": "absolute"})
            ),
        }
    )


OBSERVED = Observational(control_group=C, adjustment=AdjustmentSet(covariates=("pre",)))


@call(
    "refuse.observational",
    "an observational design: no estimator; the order of refusals with alternatives and margins",
)
def _refuse_observational() -> Any:
    lower = [quantile(0.9, preferred_direction="decrease")]

    def guard(**margin: Any) -> AnalysisPlan:
        return AnalysisPlan(guardrails=(ExperimentMetric(metric="latency", **margin),))

    def both(**more: Any) -> dict[str, Any]:
        metrics = more.pop("metrics", None)
        return {
            "summary": summary(RICH, metrics, design=OBSERVED, **more),
            "panel": panel(RICH, metrics, design=OBSERVED, **more),
        }

    return {
        "two_sided_zero_null": both(),
        "one_sided": both(plan=AnalysisPlan(alternative="greater")),
        "absolute_margin": both(metrics=lower, plan=guard(margin_abs=0.05)),
        "relative_margin": both(metrics=lower, plan=guard(margin=0.05)),
        "guardrail_without_margin": both(metrics=lower, plan=AnalysisPlan(guardrails=("latency",))),
        "beside_a_mean": both(metrics=[MetricSpec(name="converted"), quantile(0.9)]),
    }


@call("refuse.encouragement", "an encouragement design with a quantile metric")
def _refuse_encouragement() -> Any:
    design = Encouragement(
        control_group=C,
        uptake=UptakeSpec(fact="took"),
        exclusion_restriction=ExclusionRestriction(justification="fixture"),
    )
    return {
        "summary": summary(RICH, design=design, uptake="took"),
        "panel": panel(RICH, design=design, uptake="took"),
    }


def registered_plan(
    specs: Sequence[MetricSpec], *, exposure: str = "exposure", date: str | None = None
) -> AnalysisPlan:
    """A registered Bernoulli plan for ``converted`` over a frame's catalog ``specs``."""
    definitions_id = sequential_definition_id(
        [synthesise_metric(spec) for spec in specs],
        HALF,
        transformations=specs,
        source_mapping=frame_observation_mapping(
            unit="user_id", group="variant", date=date, exposure_date=exposure
        ),
    )
    return conversion_plan(definitions_id, source_id="experiment")


def conversion_plan(definitions_id: str, *, source_id: str) -> AnalysisPlan:
    """An always-valid plan whose registration models ``converted`` alone."""
    prior = PredictivePrior(kind="beta", a=1, b=1)
    registration = SequentialRegistration(
        source_id=source_id,
        definitions_id=definitions_id,
        control_group=C,
        committed_before_data=True,
        reveal=JointReveal(
            filtration_id="joint-units-v1",
            independent_unit_vectors=True,
            simultaneous_metrics=True,
            outcome_independent_order=True,
            immutable_finalized_outcomes=True,
            longest_window_days=14,
        ),
        models=(
            SequentialModel(
                metric="converted",
                law="bernoulli",
                control_prior=prior,
                treatment_prior=prior,
                positive_population_control=True,
                positive_population_denominators=False,
            ),
        ),
        roster=(SequentialCell(metric="converted", group_id=T, alpha="1/20"),),
    )
    return AnalysisPlan(
        primary="converted", inference=InferenceSpec(kind="always_valid", registration=registration)
    )


MIXED_CATALOG = [MetricSpec(name="converted", type="conversion"), quantile(0.9)]


def mixed_catalog(*, registered: bool, columns: Mapping[str, Sequence[Any]] | None = None) -> Any:
    """A conversion beside a quantile: under a registered sequential plan, or fixed-horizon."""
    plan = registered_plan(MIXED_CATALOG) if registered else AnalysisPlan(primary="converted")
    return from_frame(
        as_frame(RICH if columns is None else columns),
        shape="summary",
        unit="user_id",
        group="variant",
        design=HALF,
        metrics=MIXED_CATALOG,
        experiment_id="experiment",
        plan=plan,
        exposure_date="exposure",
    )


@call(
    "refuse.sequential",
    "sequential inference: automatic registration, and a quantile under an explicit one",
)
def _refuse_sequential() -> Any:
    def automatic(kind: str, plan: Mapping[str, Any], metrics: Any = None) -> Any:
        return summary(
            RICH,
            metrics,
            design=HALF,
            exposure_date="exposure",
            plan=AnalysisPlan(**plan, inference=InferenceSpec(kind=kind)),
        )

    def explicit() -> Any:
        pair: list[Any] = []
        bound = codes(lambda: pair.extend(mixed_catalog(registered=True)))
        if not pair:
            return bound
        experiment, reader = pair
        try:
            return {
                "declaration_warnings": bound["warnings"],
                "catalog": tried(
                    lambda: [(m.name, m.type) for m in catalog_metrics(experiment, reader)]
                ),
                "run_all": read(experiment, reader),
                "run_quantile": read(experiment, reader, run_options={"metrics": ["latency"]}),
                "run_conversion": read(experiment, reader, run_options={"metrics": ["converted"]}),
            }
        finally:
            reader.close()

    return {
        "always_valid.primary": automatic("always_valid", {"primary": "latency"}),
        "always_valid.secondary": automatic(
            "always_valid", {"primary": "converted", "secondaries": ("latency",)}, MIXED_CATALOG
        ),
        "always_valid.unassigned": automatic(
            "always_valid", {"primary": "converted"}, MIXED_CATALOG
        ),
        "asymptotic_mean.primary": automatic("asymptotic_mean", {"primary": "latency"}),
        "asymptotic_mean.secondary": automatic(
            "asymptotic_mean",
            {"primary": "pre", "secondaries": ("latency",)},
            [MetricSpec(name="pre"), quantile(0.9)],
        ),
        "without_allocation": summary(
            RICH,
            exposure_date="exposure",
            plan=AnalysisPlan(primary="latency", inference=InferenceSpec(kind="always_valid")),
        ),
        "explicit_registration": explicit(),
    }


@call("refuse.run_options", "run options a quantile on a dataframe does not accept")
def _refuse_run_options() -> Any:
    return each(
        {
            "population_triggered": lambda: summary(BASE, reading=run_with(population="triggered")),
            "estimands_late": lambda: summary(BASE, reading=run_with(estimands=["late"])),
            "exploratory_metrics": lambda: summary(
                BASE, reading=run_with(exploratory_metrics=["latency"])
            ),
            "unknown_metric": lambda: summary(BASE, reading=run_with(metrics=["p99"])),
        }
    )


@call("refuse.types", "wrong argument types: q, type, alpha, and the arm function's inputs")
def _refuse_types() -> Any:
    values = np.asarray(SMALL["latency"][:60])
    return each(
        {
            "q_word": lambda: quantile("median"),
            "q_list": lambda: quantile([0.5]),
            "q_complex": lambda: quantile(1j),
            "q_true": lambda: summary(SMALL, [quantile(True)]),
            "q_false": lambda: summary(SMALL, [quantile(False)]),
            "q_decimal": lambda: summary(SMALL, [quantile(Decimal("0.5"))]),
            "q_numpy": lambda: summary(SMALL, [quantile(np.float64(0.5))]),
            "q_infinite": lambda: summary(SMALL, [quantile(math.inf)]),
            "type_p90": lambda: MetricSpec(name="latency", type="p90"),
            "unknown_keyword": lambda: MetricSpec(name="latency", type="quantile", q=0.5),
            "alpha_word": lambda: AnalysisPlan(alpha="strict"),
            "arm.values_text": lambda: arm_se(["a", "b"], 0.5),
            "arm.values_none": lambda: arm_se(None, 0.5),
            "arm.q_text": lambda: arm_se(values, "0.5"),
            "arm.q_none": lambda: arm_se(values, None),
            "arm.alpha_text": lambda: arm_se(values, 0.5, "0.05"),
            "arm.alpha_none": lambda: arm_se(values, 0.5, None),
        }
    )


# --------------------------------------------------------------------------------------
# frame: each dataframe library, in and out
# --------------------------------------------------------------------------------------


def _backend(backend: str) -> Any:
    return summary(
        THREE,
        THREE_METRICS[:2],
        backend=backend,
        plan=AnalysisPlan(primary="latency", secondaries=("p50",)),
        reading={
            "full": True,
            "backend": backend,
            "then": lambda _e, _r, result: {
                "frame_type": type(result.readout().to_frame(backend=backend)).__name__,
                "result_frame": result.to_frame(backend=backend),
            },
        },
    )


@call("frame.polars", "a polars frame in, polars frames out")
def _frame_polars() -> Any:
    return _backend("polars")


@call("frame.pandas", "a pandas frame in, pandas frames out")
def _frame_pandas() -> Any:
    return _backend("pandas")


@call("frame.pyarrow", "a pyarrow table in, pyarrow tables out")
def _frame_pyarrow() -> Any:
    return _backend("pyarrow")


@call("frame.lazy_and_dtypes", "a lazy polars frame, and integer, float32 and int8 outcome columns")
def _frame_dtypes() -> Any:
    cents = [int(round(100 * v)) + 1 for v in SMALL["latency"]]
    return each(
        {
            "polars_lazy": lambda: summary(pl.DataFrame(SMALL).lazy(), [P50]),
            "int64": lambda: summary({**SMALL, "latency": cents}, [P50]),
            "int64_pandas": lambda: summary({**SMALL, "latency": cents}, [P50], backend="pandas"),
            "float32": lambda: summary(
                pl.DataFrame(SMALL).with_columns(pl.col("latency").cast(pl.Float32)), [P50]
            ),
            "uint8": lambda: summary(
                pl.DataFrame({**SMALL, "latency": [1 + c % 200 for c in cents]}).with_columns(
                    pl.col("latency").cast(pl.UInt8)
                ),
                [P50],
            ),
            "integer_group_labels": lambda: summary(
                {**SMALL, "variant": [0 if g == C else 1 for g in SMALL["variant"]]},
                [P50],
                control=0,
            ),
        }
    )


# --------------------------------------------------------------------------------------
# edge: numeric edges and input order
# --------------------------------------------------------------------------------------


@call("edge.row_order", "the same units in two other orders give the same rows")
def _edge_row_order() -> Any:
    def lifts(columns: Any) -> Any:
        out = summary(columns, [P50, quantile(0.9, "p90")])
        return [flatten(row["row"]["lift"]) for row in out["rows"]], out

    (base, recorded), (once, _), (twice, _) = (
        lifts(SMALL),
        lifts(shuffled(SMALL, 5)),
        lifts(shuffled(SMALL, 6)),
    )
    return {"ordered": recorded, "shuffled_equal": [once == base, twice == base]}


@call(
    "edge.magnitudes",
    "integers above 2**53, a large offset, values near overflow and subnormal values",
)
def _edge_magnitudes() -> Any:
    values = SMALL["latency"]
    above = [2**53 + 2 * k for k in range(120)]
    return each(
        {
            "int_above_2**53": lambda: summary(with_values(above), [P50]),
            "int_above_2**53_as_float": lambda: summary(
                with_values([float(v) for v in above]), [P50]
            ),
            "neighbouring_int_above_2**53": lambda: summary(
                with_values([2**53 + k for k in range(120)]), [P50]
            ),
            "offset_1e12": lambda: summary(with_values([1e12 + v for v in values]), [P50]),
            "offset_1e15": lambda: summary(with_values([1e15 + v for v in values]), [P50]),
            "scaled_1e300": lambda: summary(with_values([1e300 * v for v in values]), [P50]),
            "near_overflow_ramp": lambda: summary(
                with_values([1.7e308 - 1e305 * k for k in range(120)]), [P50]
            ),
            "scaled_1e-300": lambda: summary(with_values([1e-300 * v for v in values]), [P50]),
            "subnormal": lambda: summary(
                with_values([5e-324 * (k + 1) for k in range(120)]), [P50]
            ),
        }
    )


@call("edge.decimals", "outcomes with three decimals as floats, and as decimals through pandas")
def _edge_decimals() -> Any:
    rounded = [round(v, 3) for v in SMALL["latency"]]
    return each(
        {
            "float": lambda: summary({**SMALL, "latency": rounded}, [P50]),
            "decimal_objects_pandas": lambda: summary(
                {**SMALL, "latency": [Decimal(str(v)) for v in rounded]}, [P50], backend="pandas"
            ),
        }
    )


# --------------------------------------------------------------------------------------
# arm: the order-statistic functions of ``increment.estimation.quantile``
# --------------------------------------------------------------------------------------


@call("arm.log_quantile_se", "the sample quantile and its log-scale SE: q, alpha, inputs")
def _arm_log_quantile_se() -> Any:
    values = np.asarray(draws(400, 71))
    rounded = np.asarray(draws(400, 71, decimals=1))
    return each(
        {
            "default_alpha": lambda: arm_se(values, 0.5),
            "alpha_0.01": lambda: arm_se(values, 0.5, 0.01),
            "alpha_0.5": lambda: arm_se(values, 0.5, 0.5),
            "alpha_keyword": lambda: log_quantile_se(values, 0.9, alpha=0.1)[1].item(),
            "q_0.9": lambda: arm_se(values, 0.9),
            "q_0.1": lambda: arm_se(values, 0.1),
            "q_0.99": lambda: arm_se(values, 0.99),
            "list_input": lambda: arm_se(list(values), 0.5),
            "integer_input": lambda: arm_se(np.arange(1, 101), 0.5),
            "unsorted_input": lambda: arm_se(values[::-1].copy(), 0.5),
            "rounded": lambda: arm_se(rounded, 0.5),
            "rounded_q_0.9": lambda: arm_se(rounded, 0.9),
            "interpolated_point": lambda: arm_se(np.asarray([1.0, 2.0, 4.0, 8.0, 16.0, 32.0]), 0.5),
            "two_dimensional": lambda: arm_se(values.reshape(20, 20), 0.5),
            "column_vector": lambda: arm_se(values.reshape(-1, 1), 0.5),
            "nan_and_infinities": lambda: arm_se(
                np.asarray([1.0, math.nan, -math.inf, math.inf, *values[:20]]), 0.5
            ),
            "one_nan": lambda: arm_se(np.asarray([math.nan, *values[:20]]), 0.5),
            "empty": lambda: arm_se(np.asarray([]), 0.5),
            "one_value": lambda: arm_se(np.asarray([3.0]), 0.5),
            "five_values": lambda: arm_se(values[:5], 0.5),
            "constant": lambda: arm_se(np.full(50, 3.0), 0.5),
            "negative": lambda: arm_se(-values, 0.5),
            "zero_lower_end": lambda: arm_se(np.concatenate([np.zeros(180), values[:220]]), 0.5),
            "q_0": lambda: arm_se(values, 0.0),
            "q_1": lambda: arm_se(values, 1.0),
            "q_negative": lambda: arm_se(values, -0.5),
            "q_nan": lambda: arm_se(values, math.nan),
            "alpha_0": lambda: arm_se(values, 0.5, 0.0),
            "alpha_1": lambda: arm_se(values, 0.5, 1.0),
            "alpha_nan": lambda: arm_se(values, 0.5, math.nan),
            "alpha_half_underflows": lambda: arm_se(values, 0.5, 5e-324),
            "alpha_1e-300": lambda: arm_se(values, 0.5, 1e-300),
            "alpha_checked_before_q": lambda: arm_se(values, 2.0, 0.0),
            "q_checked_before_values": lambda: arm_se(np.asarray([math.nan]), 2.0),
        }
    )


def bracket_ranks(n: int, q: float, alpha: float) -> dict[str, Any]:
    """The bracket ranks ``(a, b)`` at ``(n, q, alpha)``, read off two log-spaced samples.

    On ``exp(c k)`` the half-width is ``c (b - a) / 2``; on ``exp(c k**2)`` it is
    ``c (b - a)(b + a) / 2``. The pair gives ``a`` and ``b``.
    """
    z = -_NORMAL.inv_cdf(alpha / 2.0)  # the lower tail: 1 - alpha / 2 rounds to one
    k = np.arange(1, n + 1, dtype=float)
    linear = float(log_quantile_se(np.exp(k / n), q, alpha)[1])
    squared = float(log_quantile_se(np.exp((k / n) ** 2), q, alpha)[1])
    width = 2.0 * z * linear * n
    total = 2.0 * z * squared * n * n / width
    return {
        "linear_se": linear,
        "squared_se": squared,
        "a": round((total - width) / 2.0),
        "b": round((total + width) / 2.0),
    }


@call(
    "arm.bracket_ranks",
    "the bracket ranks over n, q and alpha, from 6 units to a million",
)
def _arm_bracket_ranks() -> Any:
    grid = [
        (n, q, alpha)
        for n in (6, 7, 8, 10, 20, 36, 37, 50, 100, 368, 1000, 4097, 10000, 100000)
        for q in (0.5, 0.9, 0.1, 0.99, 0.25)
        for alpha in (0.05, 0.01, 0.1, 1e-6)
    ]
    grid += [(1_000_000, q, alpha) for q in (0.5, 0.999) for alpha in (0.05, 1e-12)]
    grid += [(5000, 0.5, alpha) for alpha in (0.5, 0.9, 0.2, 1e-3, 1e-9, 1e-30, 1e-100, 1e-300)]
    grid += [(n, 0.5, 0.05) for n in range(11, 20)]
    return {
        f"n{n}.q{q}.alpha{alpha}": tried(lambda n=n, q=q, a=alpha: bracket_ranks(n, q, a))
        for n, q, alpha in grid
    }


@call("arm.facts", "QuantileArm.of: point, floor, cell and repeated values of a sorted sample")
def _arm_facts() -> Any:
    def facts(values: Sequence[float], q: float = 0.5) -> Any:
        arm = QuantileArm.of(np.sort(np.asarray(values, dtype=float)), q)
        return {"arm": arm, "resolved": arm.resolved}

    return each(
        {
            "continuous": lambda: facts(draws(400, 71)),
            "rounded_2dp": lambda: facts(draws(400, 71, decimals=2)),
            "rounded_1dp": lambda: facts(draws(400, 71, decimals=1)),
            "rounded_1dp_q0.9": lambda: facts(draws(400, 71, decimals=1), 0.9),
            "whole": lambda: facts([1.0 + v for v in draws(400, 71, decimals=0)]),
            "twelve_repeated": lambda: facts(repeated_arm(4, 0)),
            "eleven_repeated": lambda: facts(repeated_arm(4, 1)),
            "one_repeated_value": lambda: facts([*draws(50, 72), 1.0, 1.0]),
            "point_between_values": lambda: facts([1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]),
            "point_at_the_largest": lambda: facts([1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0], 0.9),
            "point_at_the_smallest": lambda: facts([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0], 0.1),
            "zeros_below": lambda: facts([0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
            "negative_point": lambda: facts([-3.0, -2.0, -1.0, 1.0]),
            "constant": lambda: facts([3.0] * 20),
            "too_few_for_a_bracket": lambda: facts([1.0, 2.0, 2.0, 3.0]),
            "empty": lambda: facts([]),
            "one_value": lambda: facts([3.0]),
        }
    )


@call(
    "arm.half_width",
    "quantile_half_width: untied, tied, resolved, the allowance, the floor and its refusals",
)
def _arm_half_width() -> Any:
    def arm(**facts: Any) -> QuantileArm:
        return QuantileArm(
            **{"q": 0.5, "point": 3.0, "floor": 0.1, "cell": 1.0, "repeated": 0, **facts}
        )

    return each(
        {
            "untied": lambda: quantile_half_width(arm(), 2.0, 4.0, tied=False),
            "tied": lambda: quantile_half_width(arm(), 2.0, 4.0, tied=True),
            "tied_resolved": lambda: quantile_half_width(arm(repeated=12), 2.0, 4.0, tied=True),
            "tied_eleven_repeated": lambda: quantile_half_width(
                arm(repeated=11), 2.0, 4.0, tied=True
            ),
            "allowance_capped_by_bracket": lambda: quantile_half_width(
                arm(cell=100.0), 2.0, 4.0, tied=True
            ),
            "no_cell": lambda: quantile_half_width(arm(cell=0.0), 2.0, 4.0, tied=True),
            "point_off_centre_low": lambda: quantile_half_width(
                arm(point=2.0), 2.0, 4.0, tied=True
            ),
            "point_off_centre_high": lambda: quantile_half_width(
                arm(point=4.0), 2.0, 4.0, tied=True
            ),
            "floor_wins": lambda: quantile_half_width(arm(floor=2.0), 2.0, 4.0, tied=True),
            "collapsed_keeps_floor": lambda: quantile_half_width(arm(), 3.0, 3.0, tied=True),
            "collapsed_no_floor": lambda: quantile_half_width(arm(floor=0.0), 3.0, 3.0, tied=True),
            "collapsed_untied": lambda: quantile_half_width(arm(), 3.0, 3.0, tied=False),
            "collapsed_resolved": lambda: quantile_half_width(
                arm(repeated=12), 3.0, 3.0, tied=True
            ),
            "allowance_reaches_zero": lambda: quantile_half_width(
                arm(cell=8.0), 0.5, 4.0, tied=True
            ),
            "inverted_bracket": lambda: quantile_half_width(arm(), 4.0, 2.0, tied=False),
            "wider_at_smaller_alpha": lambda: [
                quantile_half_width(arm(), lower, upper, tied=True)
                for lower, upper in ((2.9, 3.1), (2.5, 3.5), (2.0, 4.0), (1.0, 6.0))
            ],
        }
    )


@call(
    "arm.lift_from_rows",
    "quantile_lift_from_rows on per-unit rows: methods, roles, alpha, a prior and its refusals",
)
def _arm_lift_from_rows() -> Any:
    metric = synthesise_metric(P50)
    rows = {"group_id": SMALL["variant"], "y": SMALL["latency"]}

    def lifts(frame: Any = None, control: Any = C, **more: Any) -> Any:
        more.setdefault("design", None)
        frame = pl.DataFrame(rows) if frame is None else frame
        return [describe(row) for row in quantile_lift_from_rows(frame, metric, control, **more)]

    def guarded(**more: Any) -> Any:
        frame = pl.DataFrame({"group_id": GUARD_ARMS["variant"], "y": GUARD_ARMS["latency"]})
        return lifts(frame, **more)

    two = [Method(name="first"), Method(name="second")]
    return each(
        {
            "default": lifts,
            "alpha_0.01": lambda: lifts(alpha=0.01),
            "two_methods": lambda: lifts(methods=two),
            "roles_declared": lambda: lifts(
                methods=two, method_roles={"first": "sensitivity", "second": "decision"}
            ),
            "no_methods": lambda: lifts(methods=[]),
            "cuped_method": lambda: lifts(methods=[CUPED]),
            "pandas": lambda: lifts(pd.DataFrame(rows)),
            "pyarrow": lambda: lifts(pa.table(rows)),
            "integer_group_labels": lambda: lifts(
                pl.DataFrame({**rows, "group_id": [int(g == T) for g in rows["group_id"]]}),
                control="0",
            ),
            "integer_control_label": lambda: lifts(
                pl.DataFrame({**rows, "group_id": [int(g == T) for g in rows["group_id"]]}),
                control=0,
            ),
            "control_absent": lambda: lifts(control="holdout"),
            "randomized_design": lambda: lifts(design=HALF),
            "observational_design": lambda: lifts(design=OBSERVED),
            "always_valid": lambda: lifts(inference=InferenceSpec(kind="always_valid")),
            "normal_prior": lambda: lifts(prior=Normal(mu=0.0, sigma=0.1)),
            "relative_prior": lambda: lifts(
                prior=RelativeLiftPrior(distribution=Normal(mu=0.0, sigma=0.1))
            ),
            "alpha_0": lambda: lifts(alpha=0.0),
            "alpha_half_underflows": lambda: lifts(alpha=5e-324),
            "nan_value": lambda: lifts(pl.DataFrame({**rows, "y": [math.nan, *rows["y"][1:]]})),
            "guarded_arm": guarded,
            "guarded_arm_two_methods": lambda: guarded(methods=two),
            "guarded_arm_roles": lambda: guarded(
                methods=two, method_roles={"first": "sensitivity", "second": "decision"}
            ),
            "missing_columns": lambda: lifts(pl.DataFrame({"arm": ["a"], "value": [1.0]})),
        }
    )


# --------------------------------------------------------------------------------------
# path: each public way data comes in, on the same per-unit values
# --------------------------------------------------------------------------------------

ENROLLED_AT = dt.datetime(2024, 1, 2)
OBSERVED_AT = dt.datetime(2024, 1, 5, 1)
# The guide's tied and rounded outcomes: 200 units an arm, recorded to two decimals.
PATH_UNITS = covariates(two_arms(200, seed=81, lift=1.2, sigma=0.5, decimals=2))
PATH_PLAN = AnalysisPlan(secondaries=("latency",))


def events(
    columns: Mapping[str, Sequence[Any]],
    *,
    triggered: Callable[[int], bool] | None = None,
    opened_at: dt.datetime = ENROLLED_AT,
) -> pa.Table:
    """The units as warehouse events: an enrolment, the outcome, and optionally an opening."""
    rows: list[dict[str, Any]] = []
    names = [name for name in columns if name not in ("user_id", "variant", "latency")]
    for index, (unit, arm, value) in enumerate(
        zip(columns["user_id"], columns["variant"], columns["latency"], strict=True)
    ):
        common = {"user_id": unit, "experiment_id": "exp", "group_id": arm}
        common.update({name: columns[name][index] for name in names})
        rows.append({**common, "ts": ENROLLED_AT, "event": "enrolled", "value": None})
        if triggered is not None and triggered(index):
            rows.append({**common, "ts": opened_at, "event": "opened", "value": None})
        rows.append({**common, "ts": OBSERVED_AT, "event": "latency", "value": value})
    return pa.Table.from_pylist(rows)


def definitions(
    metrics: Sequence[Mapping[str, Any]] | None = None,
    *,
    plan: Mapping[str, Any] | None = None,
    properties: Sequence[Mapping[str, Any]] = (),
    **experiment: Any,
) -> dict[str, Any]:
    """Warehouse definitions over the ``events`` table for the experiment ``exp``."""
    source: dict[str, Any] = {
        "name": "events",
        "sql": "SELECT * FROM events",
        "timestamp_column": "ts",
        "entities": ["user_id"],
        "facts": [
            {"name": "latency", "column": "value"},
            {"name": "enrolled", "column": None},
            {"name": "opened", "column": None},
        ],
    }
    if properties:
        source["properties"] = list(properties)
    return {
        "dialect": "duckdb",
        "fact_sources": [source],
        "exposures": [
            {"name": "assignment", "fact": "enrolled"},
            {"name": "opening", "fact": "opened"},
        ],
        "metrics": list(metrics if metrics is not None else [warehouse_quantile()]),
        "experiments": [
            {
                "name": "exp",
                "exposure": "assignment",
                "unit": "user_id",
                "start": "2024-01-01T00:00:00",
                "end": "2024-01-08T00:00:00",
                "control_group": C,
                "plan": dict(plan if plan is not None else {"secondaries": ["latency"]}),
                **experiment,
            }
        ],
    }


def warehouse_quantile(name: str = "latency", q: Any = 0.9, **more: Any) -> dict[str, Any]:
    """A quantile metric as warehouse definitions declare it."""
    return {
        "name": name,
        "type": "quantile",
        "quantile": q,
        "entity": "user_id",
        "fact": "latency",
        "aggregation": "sum",
        **more,
    }


WAREHOUSE_MEAN = {
    "name": "mean_latency",
    "type": "mean",
    "entity": "user_id",
    "fact": "latency",
    "aggregation": "sum",
}
COUNTRY = {"name": "country", "column": "country", "dtype": "string", "as_of": "static"}
PRE_PROPERTY = {"name": "pre", "column": "pre", "dtype": "float", "as_of": "static"}


CUTOFF = dt.datetime(2030, 1, 1, tzinfo=dt.UTC)


@contextmanager
def warehouse(
    table: pa.Table, definition: Mapping[str, Any] | str, *, evidence: bool = False
) -> Iterator[Any]:
    """An in-memory DuckDB holding ``events``, the directory of definitions, and the binding.

    Yields ``(con, experiment, reader)``. The definitions are YAML text, or a mapping written
    as JSON, which YAML reads. ``evidence`` states an event-time cutoff for the source, which
    a declared trigger needs.
    """
    con = ibis.duckdb.connect()
    try:
        con.create_table("events", table)
        with scratch() as directory:
            text = definition if isinstance(definition, str) else json.dumps(definition, indent=1)
            path = directory / "definitions.yaml"
            path.write_text(text, encoding="utf-8")
            options: dict[str, Any] = {}
            if evidence:
                options["source_snapshot_evidence"] = SourceSnapshotEvidence(
                    CUTOFF, {"events": CUTOFF}
                )
            experiment, reader = from_definitions(path, con, experiment_name="exp", **options)
            with reader:
                yield con, experiment, reader
    finally:
        con.disconnect()


@contextmanager
def reopened(con: Any, experiment: Any, reader: Any, *requests: Any) -> Iterator[Any]:
    """The experiment's unit-day artifact, published to ``con`` and reopened."""
    store = WarehouseArtifactStore(con, schema_name="artifacts")
    context = artifact_context(experiment, reader)
    reference = publish_unit_day_artifact(experiment, reader, store, extensions=requests)
    artifact_experiment, artifact_reader = from_unit_day_artifact(
        store, reference, expected_context=context
    )
    with artifact_reader:
        yield artifact_experiment, artifact_reader


def baseline_facts(baseline: Any) -> dict[str, Any]:
    """A planning baseline without its pilot values, which are summarised."""
    values = list(getattr(baseline, "pilot_values", ()))
    return {
        "class": type(baseline).__name__,
        "fields": baseline.model_dump(exclude={"pilot_values"}),
        "pilot_n": len(values),
        "pilot_ascending": values == sorted(values),
        "pilot_ends": [values[0], values[-1]] if values else [],
        "pilot_sum": math.fsum(values),
    }


def through(experiment: Any, reader: Any, *, metric: str = "latency", **reading: Any) -> Any:
    """What every path is asked: the readout, the planning baseline and a moments export."""
    with scratch() as directory:
        path = directory / "moments.parquet"
        return {
            "read": read(experiment, reader, **{"full": True, **reading}),
            "baseline": tried(
                lambda: baseline_facts(planning_baseline(experiment, reader, metric))
            ),
            "export": tried(lambda: export_moments(experiment, reader, path)),
            "export_wrote_a_file": path.exists(),
        }


def bound_frame(shape: str, columns: Mapping[str, Sequence[Any]], metrics: Any, **more: Any) -> Any:
    """``from_frame`` on this script's columns, as a summary or as a panel."""
    binding: dict[str, Any] = {"unit": "user_id", "group": "variant", "control": C, **more}
    if "design" in binding:
        binding.pop("control")
    if shape == "panel":
        columns = panel_columns(columns)
        binding.update({"date": "date", "exposure_date": "enrolled_on"})
    return from_frame(as_frame(columns), shape=shape, metrics=metrics, **binding)


def on_frame(shape: str, ask: Callable[[Any, Any], Any], **binding: Any) -> Any:
    """Bind the path's units as a frame and ask; a refusal at binding is recorded."""
    binding.setdefault("plan", PATH_PLAN)
    metrics = binding.pop("metrics", [P90])
    columns = binding.pop("columns", PATH_UNITS)
    try:
        experiment, reader = bound_frame(shape, columns, metrics, **binding)
    except Exception as error:
        return {"bind": {"$raised": refusal(error)}}
    try:
        return ask(experiment, reader)
    finally:
        reader.close()


def on_warehouse(
    ask: Callable[[Any, Any], Any],
    definition: Mapping[str, Any] | None = None,
    *,
    artifact: bool = False,
    requests: Sequence[Any] = (),
    table: pa.Table | None = None,
    evidence: bool = False,
) -> Any:
    """Bind the path's units through definitions (or the reopened artifact) and ask."""
    try:
        with warehouse(
            events(PATH_UNITS) if table is None else table,
            definitions() if definition is None else definition,
            evidence=evidence,
        ) as (con, experiment, reader):
            if not artifact:
                return ask(experiment, reader)
            try:
                with reopened(con, experiment, reader, *requests) as (again, artifact_reader):
                    return without_identity(ask(again, artifact_reader))
            except Exception as error:
                return {"publish": {"$raised": refusal(error)}}
    except Exception as error:
        return {"bind": {"$raised": refusal(error)}}


@call("path.summary", "one row per unit: readout, planning baseline, moments export refused")
def _path_summary() -> Any:
    return on_frame("summary", through)


@call("path.panel", "one row per unit per day: the same units, unwindowed")
def _path_panel() -> Any:
    return on_frame("panel", through)


@call("path.definitions", "warehouse definitions on DuckDB: the same units as events")
def _path_definitions() -> Any:
    return on_warehouse(through)


@call("path.artifact", "the unit-day artifact published from those definitions and reopened")
def _path_artifact() -> Any:
    return on_warehouse(through, artifact=True)


# Row fields that name the source or its capture, not the analysis.
SOURCE_FIELDS = frozenset({"source_snapshot_id", "family_id"})


def analysis_rows(recorded: Mapping[str, Any]) -> Any:
    """The rows of a ``through`` record without the fields that name their source."""
    rows = recorded.get("read", {}).get("rows")
    if not isinstance(rows, list):
        return recorded
    return [
        {
            **{key: value for key, value in row.items() if key != "row"},
            "row": {k: v for k, v in row["row"].items() if k not in SOURCE_FIELDS},
        }
        for row in rows
    ]


@call("path.agreement", "whether the four paths give identical rows and baselines")
def _path_agreement() -> Any:
    recorded = {
        "summary": on_frame("summary", through),
        "panel": on_frame("panel", through),
        "definitions": on_warehouse(through),
        "artifact": on_warehouse(through, artifact=True),
    }
    reference = recorded["summary"]
    return {
        name: {
            "rows_equal_summary": analysis_rows(other) == analysis_rows(reference),
            "baseline_equal_summary": other.get("baseline") == reference.get("baseline"),
            "export_equal_summary": other.get("export") == reference.get("export"),
            "source_snapshot_equal_summary": [
                row["row"]["source_snapshot_id"] for row in other["read"]["rows"]
            ]
            == [row["row"]["source_snapshot_id"] for row in reference["read"]["rows"]],
        }
        for name, other in recorded.items()
    }


def switchback_frame() -> pl.DataFrame:
    """Two units, two cycles, each cycle one control and one treatment period."""
    rows = [
        {
            "unit": unit,
            "cycle": cycle,
            "period": period,
            "step": 0,
            "group": (C, T)[(period + cycle + index) % 2],
            "latency": 10.0 + index + cycle + 0.5 * period,
        }
        for index, unit in enumerate(("north", "south"))
        for cycle in range(2)
        for period in range(2)
    ]
    return pl.DataFrame(rows)


@call("path.switchback", "a switchback frame refuses a quantile metric when it is declared")
def _path_switchback() -> Any:
    from increment.estimators import (  # only this call needs them
        IndependentBernoulliOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )

    assignment = SwitchbackAssignment(
        sequence=IndependentBernoulliOrder(probability_ct=0.5),
        window=SwitchbackWindow(
            washout_steps=0, observation_steps=1, carryover_order=0, burnout_steps=0
        ),
    )

    def bind(metrics: Any, **more: Any) -> Any:
        return from_switchback_frame(
            switchback_frame(),
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics=metrics,
            identification=HALF,
            assignment=assignment,
            **more,
        )

    def baseline() -> Any:
        return planning_baseline(*bind([P50]), "latency")

    return each(
        {
            "quantile": lambda: bind([P50]),
            "quantile_beside_a_mean": lambda: bind(
                [MetricSpec(name="latency"), quantile(0.5, "p50")]
            ),
            "quantile_mapping": lambda: bind(
                [{"name": "latency", "type": "quantile", "quantile": 0.5}]
            ),
            "planning_baseline": baseline,
            "observational_identification": lambda: from_switchback_frame(
                switchback_frame(),
                unit="unit",
                cycle="cycle",
                period="period",
                step="step",
                group="group",
                metrics=[P50],
                identification=OBSERVED,
                assignment=assignment,
            ),
            "mean_accepted": lambda: type(bind([MetricSpec(name="latency")])[0]).__name__,
        }
    )


def scalar_cube(columns: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    """The rows of a moments cube exported for ``latency`` declared as a mean."""
    experiment, reader = bound_frame("summary", columns, [MetricSpec(name="latency")])
    try:
        with scratch() as directory:
            path = directory / "moments.parquet"
            export_moments(experiment, reader, path)
            return pq.read_table(path).to_pylist()
    finally:
        reader.close()


@call(
    "path.moments.scalar_cube",
    "a quantile declared over an exported scalar cube: every read refuses, in a fixed order",
)
def _path_scalar_cube() -> Any:
    rows = scalar_cube(PATH_UNITS)
    lower = [quantile(0.9, preferred_direction="decrease")]

    def bound(metrics: Any = None, **more: Any) -> Any:
        if "design" not in more:
            more["control"] = C
        return from_moments(rows, metrics=[P90] if metrics is None else metrics, **more)

    def ask(question: Callable[[Any, Any], Any], metrics: Any = None, **more: Any) -> Any:
        try:
            experiment, reader = bound(metrics, **more)
        except Exception as error:
            return {"bind": {"$raised": refusal(error)}}
        try:
            return question(experiment, reader)
        finally:
            reader.close()

    def guard(**margin: Any) -> AnalysisPlan:
        return AnalysisPlan(guardrails=(ExperimentMetric(metric="latency", **margin),))

    def view(scope: View) -> Callable[[Any, Any], Any]:
        return lambda experiment, reader: read(experiment, reader, view=scope)

    return {
        "cube_rows": len(rows),
        "randomized": {
            "two_sided": ask(through),
            "one_sided": ask(read, plan=AnalysisPlan(alternative="greater")),
            "absolute_margin": ask(read, lower, plan=guard(margin_abs=0.05)),
            "relative_margin": ask(read, lower, plan=guard(margin=0.05)),
            "guardrail_without_margin": ask(
                read, lower, plan=AnalysisPlan(guardrails=("latency",))
            ),
            "breakout": ask(view(View(view="breakout"))),
            "daily": ask(view(View(view="daily", grain="daily"))),
            "daily_values": ask(view(View(view="daily", grain="daily", values=True))),
            "asof": ask(view(View(view="asof", grain="asof"))),
            "cuped": ask(
                lambda e, r: read(e, r, run_options={"decision_method": CUPED}),
            ),
        },
        "observational": {
            "two_sided": ask(through, design=OBSERVED),
            "one_sided": ask(read, design=OBSERVED, plan=AnalysisPlan(alternative="greater")),
            "absolute_margin": ask(read, lower, design=OBSERVED, plan=guard(margin_abs=0.05)),
            "relative_margin": ask(read, lower, design=OBSERVED, plan=guard(margin=0.05)),
            "guardrail_without_margin": ask(
                read, lower, design=OBSERVED, plan=AnalysisPlan(guardrails=("latency",))
            ),
            "breakout": ask(view(View(view="breakout")), design=OBSERVED),
            "daily": ask(view(View(view="daily", grain="daily")), design=OBSERVED),
        },
        "mean_over_the_same_cube": ask(lambda e, r: read(e, r), [MetricSpec(name="latency")]),
    }


def observational_definition(**plan: Any) -> dict[str, Any]:
    """The path's definitions under an observational design adjusting for ``pre``."""
    return definitions(
        [WAREHOUSE_MEAN, warehouse_quantile(**plan.pop("quantile", {}))],
        plan=plan or {"secondaries": ["mean_latency", "latency"]},
        properties=[PRE_PROPERTY],
        design={
            "mechanism": "observational",
            "covariates": [{"property": "pre", "source": "events"}],
        },
    )


@call(
    "path.observational",
    "an observational design through definitions and the artifact: each documented condition",
)
def _path_observational() -> Any:
    lower = {"quantile": {"preferred_direction": "decrease"}}
    conditions = {
        "two_sided_zero_null": observational_definition(),
        "one_sided": observational_definition(
            secondaries=["mean_latency", "latency"], alternative="greater"
        ),
        "absolute_margin": observational_definition(
            **lower, guardrails=[{"metric": "latency", "margin_abs": 0.05}]
        ),
        "relative_margin": observational_definition(
            **lower, guardrails=[{"metric": "latency", "margin": 0.05}]
        ),
        "guardrail_without_margin": observational_definition(**lower, guardrails=["latency"]),
    }
    out: dict[str, Any] = {}
    for name, definition in conditions.items():
        out[f"definitions.{name}"] = on_warehouse(through, definition)
        out[f"artifact.{name}"] = on_warehouse(through, definition, artifact=True)
    return out


def trigger_definition() -> dict[str, Any]:
    return definitions(
        [WAREHOUSE_MEAN, warehouse_quantile(q=0.5)],
        plan={"primary": "mean_latency", "secondaries": ["latency"]},
        trigger="opening",
    )


def every_other(index: int) -> bool:
    return index % 2 == 0


def trigger_requests() -> tuple[Any, ...]:
    """What the artifact must carry for the triggered population of ``trigger_definition``."""
    return (
        TriggerPopulationRequest(trigger_name="opening"),
        AssignmentCountsRequest(populations=("assigned", "triggered")),
        TriggerMeasureStatsRequest(trigger_name="opening", metric_names=("latency",)),
        TriggerMeasureStatsRequest(trigger_name="opening", metric_names=("mean_latency",)),
    )


@call(
    "path.planning_baseline",
    "planning_baseline of a quantile on every path; a declared trigger on definitions and artifact",
)
def _path_planning_baseline() -> Any:
    def facts(experiment: Any, reader: Any) -> Any:
        return tried(lambda: baseline_facts(planning_baseline(experiment, reader, "latency")))

    table = events(PATH_UNITS, triggered=every_other)
    median = definitions([warehouse_quantile(q=0.5)])
    return {
        "summary": on_frame("summary", facts, metrics=[P50]),
        "panel": on_frame("panel", facts, metrics=[P50]),
        "definitions": on_warehouse(facts, median),
        "artifact": on_warehouse(facts, median, artifact=True),
        "definitions_triggered": on_warehouse(
            facts, trigger_definition(), table=table, evidence=True
        ),
        "artifact_triggered": on_warehouse(
            facts,
            trigger_definition(),
            table=table,
            evidence=True,
            artifact=True,
            requests=trigger_requests(),
        ),
        "artifact_triggered_without_trigger_extensions": on_warehouse(
            facts, trigger_definition(), table=table, evidence=True, artifact=True
        ),
        "definitions_triggered_without_cutoff": on_warehouse(
            facts, trigger_definition(), table=table
        ),
        "summary_unknown_metric": on_frame(
            "summary", lambda e, r: tried(lambda: planning_baseline(e, r, "p99"))
        ),
        "summary_control_too_small": on_frame(
            "summary", facts, metrics=[P50], columns=units({C: draws(5, 41), T: draws(60, 42)})
        ),
        "summary_control_not_positive": on_frame(
            "summary",
            facts,
            metrics=[P50],
            columns=units({C: [-v for v in draws(60, 41)], T: draws(60, 42)}),
        ),
        "summary_control_constant": on_frame(
            "summary", facts, metrics=[P50], columns=units({C: [5.0] * 60, T: draws(60, 42)})
        ),
        "summary_control_one_unit": on_frame(
            "summary", facts, metrics=[P50], columns=units({C: [2.0], T: draws(60, 42)})
        ),
        "summary_control_two_units": on_frame(
            "summary", facts, metrics=[P50], columns=units({C: [2.0, 3.0], T: draws(60, 42)})
        ),
        "summary_treatment_too_small_is_not_read": on_frame(
            "summary", facts, metrics=[P50], columns=units({C: draws(60, 41), T: draws(5, 42)})
        ),
    }


@call(
    "path.triggered_population",
    "the triggered population of a declared trigger: a quantile through definitions and artifact",
)
def _path_triggered_population() -> Any:
    table = events(PATH_UNITS, triggered=every_other)
    triggered = View(view="run", population="triggered")

    def both(experiment: Any, reader: Any) -> Any:
        return {
            "assigned": read(experiment, reader, only=("latency",)),
            "triggered": read(experiment, reader, view=triggered, only=("latency",)),
        }

    return {
        "definitions": on_warehouse(both, trigger_definition(), table=table, evidence=True),
        "artifact": on_warehouse(
            both,
            trigger_definition(),
            table=table,
            evidence=True,
            artifact=True,
            requests=trigger_requests(),
        ),
        "summary_has_no_trigger": on_frame(
            "summary", lambda e, r: read(e, r, view=triggered), metrics=[P50]
        ),
    }


def export_refusal(experiment: Any, reader: Any) -> Any:
    with scratch() as directory:
        return tried(lambda: export_moments(experiment, reader, directory / "moments.parquet"))


def prior_readout(experiment: Any, reader: Any, **options: Any) -> Any:
    return read(experiment, reader, full=True, run_options=options)


@call(
    "path.prior",
    "a relative Normal prior on a quantile: declared and at run, on every supported path",
)
def _path_prior() -> Any:
    prior = RelativeLiftPrior(distribution=Normal(mu=0.0, sigma=0.1))
    spec = [quantile(0.9, prior=prior)]
    declared = definitions(
        plan={
            "secondaries": [
                {
                    "metric": "latency",
                    "prior": {
                        "type": "relative_lift",
                        "distribution": {"type": "normal", "mu": 0.0, "sigma": 0.1},
                    },
                }
            ]
        }
    )
    return {
        "summary.declared": on_frame("summary", prior_readout, metrics=spec),
        "panel.declared": on_frame("panel", prior_readout, metrics=spec),
        "definitions.declared": on_warehouse(prior_readout, declared),
        "artifact.declared": on_warehouse(prior_readout, declared, artifact=True),
        "summary.declared.export": on_frame("summary", export_refusal, metrics=spec),
        "summary.at_run": on_frame("summary", lambda e, r: prior_readout(e, r, prior=prior)),
        "definitions.at_run": on_warehouse(lambda e, r: prior_readout(e, r, prior=prior)),
        "summary.unqualified_normal": on_frame(
            "summary", prior_readout, metrics=[quantile(0.9, prior=Normal(mu=0.0, sigma=0.1))]
        ),
        "summary.unqualified_normal_at_run": on_frame(
            "summary", lambda e, r: prior_readout(e, r, prior=Normal(mu=0.0, sigma=0.1))
        ),
    }


@call(
    "path.definitions.options",
    "definitions: q values, a missing q, a window, an aggregation, breakouts, factors, day views",
)
def _path_definitions_options() -> Any:
    segmented = definitions(
        [warehouse_quantile(), WAREHOUSE_MEAN],
        plan={"secondaries": ["latency", "mean_latency"]},
        properties=[COUNTRY],
        breakouts=[{"property": "country"}],
        factors=[{"property": "country"}],
    )

    def view(scope: View) -> Callable[[Any, Any], Any]:
        return lambda experiment, reader: read(experiment, reader, view=scope)

    def declared(**more: Any) -> Any:
        return on_warehouse(read, definitions([warehouse_quantile(**more)]))

    # A window is complete only when the data extend past it: a later event, no end date.
    extended = events(PATH_UNITS).to_pylist()
    extended += [
        {**row, "ts": dt.datetime(2024, 1, 20), "value": 0.0}
        for row in extended
        if row["event"] == "latency"
    ]
    open_ended = definitions([warehouse_quantile(window_days=7)])
    del open_ended["experiments"][0]["end"]

    return {
        "window_days_complete": on_warehouse(
            through, open_ended, table=pa.Table.from_pylist(extended)
        ),
        "window_days_complete.artifact": on_warehouse(
            through, open_ended, table=pa.Table.from_pylist(extended), artifact=True
        ),
        "q0.5": declared(q=0.5),
        "q_zero": declared(q=0.0),
        "q_one": declared(q=1.0),
        "q_missing": on_warehouse(
            read,
            definitions([{k: v for k, v in warehouse_quantile().items() if k != "quantile"}]),
        ),
        "window_days_censored": declared(window_days=7),
        "aggregation_avg_event": declared(aggregation="avg_event"),
        "aggregation_max": declared(aggregation="max"),
        "aggregation_count": declared(aggregation="count"),
        "preferred_direction": declared(preferred_direction="decrease"),
        "primary_alpha_0.01": on_warehouse(
            read, definitions(plan={"primary": "latency", "alpha": 0.01})
        ),
        "one_sided": on_warehouse(
            read, definitions(plan={"secondaries": ["latency"], "alternative": "less"})
        ),
        "cuped_method": on_warehouse(
            read,
            definitions(
                plan={
                    "secondaries": [
                        {
                            "metric": "latency",
                            "decision_method": {"name": "cuped", "variance_reduction": "cuped"},
                        }
                    ]
                }
            ),
        ),
        "always_valid": on_warehouse(
            read, definitions(plan={"primary": "latency", "inference": {"kind": "always_valid"}})
        ),
        "cluster": on_warehouse(read, definitions(cluster="store")),
        "segmented.whole_run": on_warehouse(lambda e, r: read(e, r, only=("latency",)), segmented),
        "segmented.breakout": on_warehouse(view(View(view="breakout")), segmented),
        "segmented.daily": on_warehouse(view(View(view="daily", grain="daily")), segmented),
        "segmented.daily_values": on_warehouse(
            view(View(view="daily", grain="daily", values=True)), segmented
        ),
        "segmented.asof": on_warehouse(view(View(view="asof", grain="asof")), segmented),
        "segmented.factor_summaries": on_warehouse(
            lambda e, r: tried(lambda: factor_summaries(e, r)), segmented
        ),
        "artifact.daily": on_warehouse(
            view(View(view="daily", grain="daily")), segmented, artifact=True
        ),
        "artifact.breakout": on_warehouse(view(View(view="breakout")), segmented, artifact=True),
    }


@call(
    "path.definitions.values",
    "definitions: units with no outcome event are zero; a non-positive quantile refuses",
)
def _path_definitions_values() -> Any:
    def without_outcome(keep: Callable[[int], bool]) -> pa.Table:
        table = events(PATH_UNITS).to_pylist()
        units_seen: dict[str, int] = {}
        kept = []
        for row in table:
            index = units_seen.setdefault(row["user_id"], len(units_seen))
            if row["event"] != "latency" or keep(index):
                kept.append(row)
        return pa.Table.from_pylist(kept)

    return {
        "one_in_ten_has_an_outcome": on_warehouse(
            read, table=without_outcome(lambda index: index % 10 == 0)
        ),
        "nine_in_ten_have_an_outcome": on_warehouse(
            read,
            definitions([warehouse_quantile(q=0.9)]),
            table=without_outcome(lambda i: i % 10 != 0),
        ),
        "nine_in_ten_q0.05": on_warehouse(
            read,
            definitions([warehouse_quantile(q=0.05)]),
            table=without_outcome(lambda i: i % 10 != 0),
        ),
    }


# --------------------------------------------------------------------------------------
# power: sizing with a quantile baseline
# --------------------------------------------------------------------------------------


def pilot(values: Sequence[float], q: float = 0.9, name: str = "latency") -> Any:
    """A quantile baseline from control values, as ``planning_baseline`` builds it."""
    return QuantileBaseline.from_control_values(
        synthesise_metric(quantile(q, name)), np.asarray(values, dtype=float)
    )


def continuous_pilot(q: float = 0.9) -> Any:
    return pilot(draws(400, 91), q)


def rounded_pilot(q: float = 0.9) -> Any:
    """Outcomes recorded to one decimal: power has a ceiling below one."""
    return pilot(draws(400, 91, decimals=1), q)


def whole_pilot() -> Any:
    """Whole-number outcomes from one: a median on a coarse grid."""
    return pilot([1.0 + v for v in draws(400, 91, decimals=0)], 0.5)


def one_or_three_pilot() -> Any:
    """A median of 1 whose next recorded value is 3."""
    return pilot([1.0] * 400 + [3.0] * 200, 0.5)


QUANTILE_PROCEDURE = ArmPlanningProcedure.standard("quantile")


def solved(thunk: Callable[[], Any]) -> dict[str, Any]:
    """A solver's answer with the coded warnings it emitted."""
    return codes(thunk)


def solvers(baseline: Any, lift: float, n: int, **more: Any) -> dict[str, Any]:
    """The three solvers on one baseline."""
    return {
        "required_sample_size": solved(lambda: required_sample_size(lift, baseline, **more)),
        "achieved_power": solved(lambda: achieved_power(n, lift, baseline, **more)),
        "minimum_detectable_effect": solved(lambda: minimum_detectable_effect(n, baseline, **more)),
    }


@call("power.baseline", "QuantileBaseline.from_control_values: what a pilot's values become")
def _power_baseline() -> Any:
    values = draws(400, 91)
    return each(
        {
            "continuous": lambda: baseline_facts(continuous_pilot()),
            "continuous_median": lambda: baseline_facts(continuous_pilot(0.5)),
            "rounded": lambda: baseline_facts(rounded_pilot()),
            "whole": lambda: baseline_facts(whole_pilot()),
            "one_or_three": lambda: baseline_facts(one_or_three_pilot()),
            "unsorted_input_is_sorted": lambda: pilot(values[::-1]) == pilot(values),
            "integer_input": lambda: baseline_facts(pilot(range(1, 101), 0.5)),
            "repr_omits_pilot_values": lambda: "pilot_values" in repr(continuous_pilot()),
            "frozen": lambda: setattr(continuous_pilot(), "mean", 2.0),
            "not_a_quantile_metric": lambda: QuantileBaseline.from_control_values(
                synthesise_metric(MetricSpec(name="latency")), np.asarray(values)
            ),
            "metric_spec_not_synthesised": lambda: QuantileBaseline.from_control_values(
                quantile(0.5), np.asarray(values)
            ),
            "two_dimensional": lambda: QuantileBaseline.from_control_values(
                synthesise_metric(P50), np.asarray(values).reshape(20, 20)
            ),
            "non_finite": lambda: pilot([math.nan, math.inf, *values]),
            "too_few_for_a_bracket": lambda: pilot(values[:5], 0.5),
            "one_value": lambda: pilot(values[:1], 0.5),
            "empty": lambda: pilot([], 0.5),
            "not_positive": lambda: pilot([-v for v in values], 0.5),
            "zero_lower_end": lambda: pilot([0.0] * 190 + values[:210], 0.5),
            "constant": lambda: pilot([3.0] * 50, 0.5),
            "constructed_directly": lambda: baseline_facts(
                QuantileBaseline(
                    metric_name="latency",
                    quantile_q=0.5,
                    mean=1.0,
                    var=1.0,
                    pilot_values=(3.0, 1.0, 2.0),
                )
            ),
            "constructed_without_values": lambda: QuantileBaseline(
                metric_name="latency", quantile_q=0.5, mean=1.0, var=1.0
            ),
            "constructed_with_one_value": lambda: QuantileBaseline(
                metric_name="latency", quantile_q=0.5, mean=1.0, var=1.0, pilot_values=(1.0,)
            ),
            "constructed_with_nan": lambda: QuantileBaseline(
                metric_name="latency",
                quantile_q=0.5,
                mean=1.0,
                var=1.0,
                pilot_values=(1.0, math.nan),
            ),
            "constructed_with_cuped_rho": lambda: QuantileBaseline(
                metric_name="latency",
                quantile_q=0.5,
                mean=1.0,
                var=1.0,
                cuped_rho=0.3,
                pilot_values=(1.0, 2.0, 3.0),
            ),
            "constructed_q_zero": lambda: QuantileBaseline(
                metric_name="latency",
                quantile_q=0.0,
                mean=1.0,
                var=1.0,
                pilot_values=(1.0, 2.0, 3.0),
            ),
            "constructed_q_one": lambda: QuantileBaseline(
                metric_name="latency",
                quantile_q=1.0,
                mean=1.0,
                var=1.0,
                pilot_values=(1.0, 2.0, 3.0),
            ),
            "plain_baseline_declared_quantile": lambda: Baseline(
                mean=1.0, var=1.0, metric_type="quantile"
            ),
        }
    )


@call("power.solvers.continuous", "the three solvers on an untied pilot, default procedure")
def _power_continuous() -> Any:
    return {
        "p90": solvers(continuous_pilot(), 0.1, 1000),
        "median": solvers(continuous_pilot(0.5), 0.1, 1000),
        "p10": solvers(continuous_pilot(0.1), 0.1, 1000),
        "explicit_procedure_same": solvers(
            continuous_pilot(), 0.1, 1000, procedure=QUANTILE_PROCEDURE
        ),
    }


@call("power.solvers.rounded", "the three solvers on tied pilots: a ceiling, a dip, the guard")
def _power_rounded() -> Any:
    return {
        "one_decimal": solvers(rounded_pilot(), 0.5, 1000),
        "one_decimal_median": solvers(rounded_pilot(0.5), 0.2, 1000),
        "whole": solvers(whole_pilot(), 0.5, 1000),
        "one_or_three": solvers(one_or_three_pilot(), 5.0, 600),
        "two_decimals": solvers(pilot(draws(400, 91, decimals=2)), 0.1, 1000),
    }


@call("power.required.lift", "required_sample_size over the lift: signs, sizes and refusals")
def _power_required_lift() -> Any:
    baseline = continuous_pilot()
    lifts = {
        "0.1": 0.1,
        "0.5": 0.5,
        "5.0": 5.0,
        "-0.1": -0.1,
        "-0.5": -0.5,
        "0.01": 0.01,
        "1e-05_billions_of_units": 1e-5,
        "1e-07_past_the_count_limit": 1e-7,
        "0.0": 0.0,
        "-1.0": -1.0,
        "-1.5": -1.5,
        "nan": math.nan,
        "inf": math.inf,
    }
    return {
        name: solved(lambda v=value: required_sample_size(v, baseline))
        for name, value in lifts.items()
    }


@call("power.required.unreachable", "targets no size reaches: the recording grid and the guard")
def _power_required_unreachable() -> Any:
    return {
        "rounded_ceiling_below_target": solved(lambda: required_sample_size(0.1, rounded_pilot())),
        "rounded_target_below_ceiling": solved(
            lambda: required_sample_size(0.1, rounded_pilot(), design=PowerDesign(power=0.3))
        ),
        "rounded_power_0.99": solved(
            lambda: required_sample_size(0.5, rounded_pilot(), design=PowerDesign(power=0.99))
        ),
        "whole_grid": solved(lambda: required_sample_size(0.5, whole_pilot())),
        "one_or_three_target_met_only_past_the_guard": solved(
            lambda: required_sample_size(50.0, one_or_three_pilot())
        ),
        "one_or_three_target_never_met": solved(
            lambda: required_sample_size(5.0, one_or_three_pilot())
        ),
        "heavy_tail_guard_sets_the_size": solved(
            lambda: required_sample_size(5.0, pilot(draws(1000, 92, sigma=2.0), 0.5))
        ),
        "heavy_tail_power_sets_the_size": solved(
            lambda: required_sample_size(0.5, pilot(draws(1000, 92, sigma=2.0), 0.5))
        ),
    }


@call("power.design", "PowerDesign: target power and allocation, ends and outside")
def _power_design() -> Any:
    baseline = continuous_pilot()

    def at(**design: Any) -> Any:
        return solved(lambda: required_sample_size(0.1, baseline, design=PowerDesign(**design)))

    out = {f"power_{value}": at(power=value) for value in (0.8, 0.5, 0.9, 0.99, 0.999999, 1e-9)}
    out.update(
        {f"allocation_{value}": at(allocation=value) for value in (0.5, 0.2, 0.8, 0.05, 0.95)}
    )
    out.update(
        {
            f"refused.{name}": tried(lambda d=design: PowerDesign(**d))
            for name, design in {
                "power_0": {"power": 0.0},
                "power_1": {"power": 1.0},
                "power_1.5": {"power": 1.5},
                "allocation_0": {"allocation": 0.0},
                "allocation_1": {"allocation": 1.0},
                "allocation_-0.1": {"allocation": -0.1},
            }.items()
        }
    )
    out["achieved_power.allocation_0.2"] = solved(
        lambda: achieved_power(1000, 0.1, baseline, design=PowerDesign(allocation=0.2))
    )
    out["achieved_power.allocation_0.9_small_control_arm"] = solved(
        lambda: achieved_power(300, 0.1, baseline, design=PowerDesign(allocation=0.9))
    )
    out["minimum_detectable_effect.power_0.5"] = solved(
        lambda: minimum_detectable_effect(1000, baseline, design=PowerDesign(power=0.5))
    )
    return out


@call("power.procedure", "ArmPlanningProcedure.standard('quantile'): each option")
def _power_procedure() -> Any:
    baseline = continuous_pilot()

    def at(**options: Any) -> Any:
        return solved(
            lambda: required_sample_size(
                0.1, baseline, ArmPlanningProcedure.standard("quantile", **options)
            )
        )

    return {
        "default": at(),
        "alpha_0.01": at(alpha=0.01),
        "alpha_0.1": at(alpha=0.1),
        "alpha_1e-06": at(alpha=1e-6),
        "alpha_0.9": at(alpha=0.9),
        "alpha_0": at(alpha=0.0),
        "alpha_1": at(alpha=1.0),
        "comparisons_2": at(comparisons=2),
        "comparisons_10": at(comparisons=10),
        "comparisons_0": at(comparisons=0),
        "secondary_of_3": at(role="secondary", secondaries=3),
        "secondary_of_3_q_0.01": at(role="secondary", secondaries=3, q=0.01),
        "secondary_without_count": at(role="secondary"),
        "greater": at(alternative="greater"),
        "less": at(alternative="less"),
        "null_lift_0.03": at(null_lift=0.03),
        "null_lift_0.0": at(null_lift=0.0),
        "guardrail": at(role="guardrail"),
        "guardrail_one_sided": at(role="guardrail", alternative="greater"),
        "guardrail_one_sided_null": at(role="guardrail", alternative="greater", null_lift=-0.05),
        "preferred_direction": at(preferred_direction="decrease"),
        "clustered": at(clustered=True),
        "absolute": at(value_scale="absolute"),
        "always_valid": at(inference=InferenceSpec(kind="always_valid")),
        "asymptotic_mean": at(inference=InferenceSpec(kind="asymptotic_mean")),
        "finite_sample": at(conversion_inference="finite_sample"),
        "planned_looks_fixed_horizon": solved(
            lambda: required_sample_size(0.1, baseline, planned_looks=3)
        ),
        "planned_looks_0": solved(lambda: required_sample_size(0.1, baseline, planned_looks=0)),
    }


@call(
    "power.procedure.mismatch",
    "a quantile baseline under another metric's procedure, and a plain baseline under a quantile's",
)
def _power_mismatch() -> Any:
    baseline = continuous_pilot()
    plain = Baseline(mean=1.0, var=1.0)

    def under(metric_type: str) -> Any:
        procedure = ArmPlanningProcedure.standard(metric_type)
        return solved(lambda: required_sample_size(0.1, baseline, procedure))

    out = {
        f"quantile_baseline.{kind}": under(kind)
        for kind in ("mean", "conversion", "retention", "ratio")
    }
    out["plain_baseline.quantile"] = solvers(plain, 0.1, 1000, procedure=QUANTILE_PROCEDURE)
    out["plain_baseline.quantile.one_sided"] = solved(
        lambda: required_sample_size(
            0.1, plain, ArmPlanningProcedure.standard("quantile", alternative="greater")
        )
    )
    out["not_a_procedure"] = solved(lambda: required_sample_size(0.1, baseline, "quantile"))
    out["not_a_baseline"] = solved(lambda: required_sample_size(0.1, {"mean": 1.0}))
    return out


@call("power.baseline_fields", "trigger_rate, compliance and cluster fields on a quantile baseline")
def _power_baseline_fields() -> Any:
    baseline = continuous_pilot()

    def changed(**update: Any) -> Any:
        return solvers(baseline.model_copy(update=update), 0.1, 1000)

    return {
        "trigger_rate_0.5": changed(trigger_rate=0.5),
        "trigger_rate_0.1": changed(trigger_rate=0.1),
        "compliance_0.5": changed(compliance=0.5),
        "trigger_and_compliance": changed(trigger_rate=0.5, compliance=0.5),
        "icc": changed(icc=0.1, avg_cluster_size=5.0),
        "cluster_icc": changed(cluster_icc=0.1, avg_cluster_size=5.0),
        "var_is_not_read": changed(var=1e-9),
        "mean_is_not_read": changed(mean=1000.0),
        "cuped_rho_after_construction": changed(cuped_rho=0.5),
        "another_metric_name_is_echoed": changed(metric_name="other"),
        "quantile_q_changes_the_plan": changed(quantile_q=0.5),
        "validated_copy_with_cuped_rho": tried(
            lambda: QuantileBaseline.model_validate({**baseline.model_dump(), "cuped_rho": 0.5})
        ),
    }


@call(
    "power.achieved.sizes",
    "achieved_power over n: the declared floor of 20, the bracket floor, the pilot's size, huge",
)
def _power_achieved_sizes() -> Any:
    out: dict[str, Any] = {}
    for name, baseline in {
        "p90": continuous_pilot(),
        "median": continuous_pilot(0.5),
        "rounded_p90": rounded_pilot(),
        "whole_median": whole_pilot(),
    }.items():
        for n in (1, 19, 20, 35, 36, 100, 399, 400, 401, 1000, 10**6, 2**41):
            out[f"{name}.n{n}"] = solved(lambda b=baseline, n=n: achieved_power(n, 0.2, b))
    out["p90.n2**60_decimal_overflow"] = solved(
        lambda: achieved_power(2**60, 1e-9, continuous_pilot())
    )
    out["p90.n_fractional"] = solved(lambda: achieved_power(400.5, 0.2, continuous_pilot()))
    out["p90.n_text"] = solved(lambda: achieved_power("400", 0.2, continuous_pilot()))
    out["p90.n0"] = solved(lambda: achieved_power(0, 0.2, continuous_pilot()))
    out["p90.n_negative"] = solved(lambda: achieved_power(-5, 0.2, continuous_pilot()))
    return out


@call("power.achieved.lift", "achieved_power over the lift at the pilot's size")
def _power_achieved_lift() -> Any:
    baseline = continuous_pilot()
    return {
        str(lift): solved(lambda v=lift: achieved_power(400, v, baseline))
        for lift in (0.0, 0.01, 0.1, 0.2, 0.5, 5.0, -0.1, -0.5, -0.99, -1.0, math.nan)
    }


@call(
    "power.mde",
    "minimum_detectable_effect over n and the pilot: an answer, no answer, and its refusals",
)
def _power_mde() -> Any:
    out: dict[str, Any] = {}
    for name, baseline in {
        "p90": continuous_pilot(),
        "rounded_p90": rounded_pilot(),
        "whole_median": whole_pilot(),
        "one_or_three": one_or_three_pilot(),
    }.items():
        for n in (19, 20, 36, 40, 60, 400, 10**4, 10**6):
            out[f"{name}.n{n}"] = solved(lambda b=baseline, n=n: minimum_detectable_effect(n, b))
    return out


@call("power.curve", "power_curve with a quantile baseline: by lift, by target power, by week")
def _power_curve() -> Any:
    baseline = continuous_pilot()
    sizes = [100, 400, 1600, 6400]
    return each(
        {
            "by_lift": lambda: power_curve(
                n_per_arm=sizes, baseline=baseline, relative_lift=[0.1, 0.2]
            ).to_frame(),
            "by_target_power": lambda: power_curve(
                n_per_arm=sizes, baseline=baseline, target_power=[0.8, 0.9]
            ).to_frame(),
            "points": lambda: list(
                power_curve(n_per_arm=[400], baseline=baseline, relative_lift=0.1)
            ),
            "units_per_week": lambda: power_curve(
                n_per_arm=sizes, baseline=baseline, relative_lift=0.1, units_per_week=200.0
            ).to_dicts(),
            "rounded_pilot": lambda: power_curve(
                n_per_arm=sizes, baseline=rounded_pilot(), relative_lift=0.5
            ).to_dicts(),
            "whole_pilot_no_mde": lambda: power_curve(
                n_per_arm=sizes, baseline=whole_pilot(), target_power=0.8
            ).to_dicts(),
            "two_procedures": lambda: power_curve(
                n_per_arm=[400, 1600],
                baseline=baseline,
                relative_lift=0.1,
                procedure=[
                    QUANTILE_PROCEDURE,
                    ArmPlanningProcedure.standard("quantile", alpha=0.01),
                ],
            ).to_dicts(),
            "scalar_size": lambda: power_curve(
                n_per_arm=400, baseline=baseline, relative_lift=0.1
            ).to_dicts(),
            "max_workers_2": lambda: power_curve(
                n_per_arm=sizes, baseline=baseline, relative_lift=0.1, max_workers=2
            ).to_dicts(),
            "size_below_the_floor": lambda: power_curve(
                n_per_arm=[10, 400], baseline=baseline, relative_lift=0.1
            ),
            "size_below_the_bracket": lambda: power_curve(
                n_per_arm=[30, 400], baseline=baseline, relative_lift=0.1
            ),
            "lift_and_target": lambda: power_curve(
                n_per_arm=sizes, baseline=baseline, relative_lift=0.1, target_power=0.8
            ),
            "neither_lift_nor_target": lambda: power_curve(n_per_arm=sizes, baseline=baseline),
            "one_sided_procedure": lambda: power_curve(
                n_per_arm=sizes,
                baseline=baseline,
                relative_lift=0.1,
                procedure=ArmPlanningProcedure.standard("quantile", alternative="greater"),
            ),
            "mean_procedure": lambda: power_curve(
                n_per_arm=sizes,
                baseline=baseline,
                relative_lift=0.1,
                procedure=ArmPlanningProcedure.standard("mean"),
            ),
        }
    )


@call("power.segment_pairwise", "the segment-pairwise solvers refuse a quantile baseline")
def _power_segment_pairwise() -> Any:
    baseline = continuous_pilot()
    plain = Baseline(mean=1.0, var=1.0)
    mean = ArmPlanningProcedure.standard("mean")
    return each(
        {
            "required_sample_size": lambda: segment_pairwise_required_sample_size(
                0.1, 0.2, 0.5, 0.5, baseline, QUANTILE_PROCEDURE
            ),
            "achieved_power": lambda: segment_pairwise_achieved_power(
                400, 0.1, 0.2, 0.5, 0.5, baseline, QUANTILE_PROCEDURE
            ),
            "minimum_detectable_effect": lambda: segment_pairwise_minimum_detectable_effect(
                400, 0.5, 0.5, baseline, QUANTILE_PROCEDURE
            ),
            "second_baseline_is_the_quantile": lambda: segment_pairwise_required_sample_size(
                0.1, 0.2, 0.5, 0.5, plain, mean, baseline
            ),
            "quantile_baseline_mean_procedure": lambda: segment_pairwise_required_sample_size(
                0.1, 0.2, 0.5, 0.5, baseline, mean
            ),
            "plain_baseline_quantile_procedure": lambda: segment_pairwise_required_sample_size(
                0.1, 0.2, 0.5, 0.5, plain, QUANTILE_PROCEDURE
            ),
        }
    )


@call(
    "power.matches_readout_at_pilot_size",
    "at the pilot's size the planned SE is the readout's: var, and power from the readout's SEs",
)
def _power_matches_readout() -> Any:
    out: dict[str, Any] = {}
    for name, values in {
        "continuous": draws(400, 91),
        "rounded": draws(400, 91, decimals=1),
    }.items():
        baseline = pilot(values)
        point, se = log_quantile_se(np.asarray(values), 0.9)
        out[name] = {
            "readout_point": float(point),
            "readout_se": float(se),
            "baseline_mean": baseline.mean,
            "baseline_var": baseline.var,
            "var_over_m_point_se_squared": baseline.var / (400 * (float(point) * float(se)) ** 2),
            "achieved_power_at_m": solved(lambda b=baseline: achieved_power(400, 0.2, b)),
            "minimum_detectable_effect_at_m": solved(
                lambda b=baseline: minimum_detectable_effect(400, b)
            ),
        }
    return out


# --------------------------------------------------------------------------------------
# state: a saved baseline read back, and a sequential checkpoint beside a quantile
# --------------------------------------------------------------------------------------


@call(
    "state.baseline.save_restore_plan",
    "a baseline saved, restored, planned, saved again and restored again: every step",
)
def _state_baseline_chain() -> Any:
    experiment, reader = bound_frame("summary", two_arms(400, seed=91, decimals=1), [P90])
    try:
        first = planning_baseline(experiment, reader, "latency")
    finally:
        reader.close()
    text = first.model_dump_json()
    second = Baseline.model_validate_json(text)
    plan_second = solved(lambda: required_sample_size(0.5, second))
    text_again = second.model_dump_json()
    third = Baseline.model_validate(json.loads(text_again))
    plan_third = solved(lambda: achieved_power(1000, 0.5, third))
    fourth = QuantileBaseline.model_validate(third.model_dump())
    strings = {
        key: [repr(item) for item in value] if isinstance(value, list) else str(value)
        for key, value in json.loads(text).items()
        if value is not None
    }
    return {
        "step1.built": tried(lambda: baseline_facts(first)),
        "step1.plan": solved(lambda: required_sample_size(0.5, first)),
        "step2.saved_keys": sorted(json.loads(text)),
        "step2.saved_fields": {k: v for k, v in json.loads(text).items() if k != "pilot_values"},
        "step3.restored": tried(lambda: baseline_facts(second)),
        "step3.restored_equal": second == first,
        "step3.plan": plan_second,
        "step4.saved_again_identical": text_again == text,
        "step5.restored_from_mapping": tried(lambda: baseline_facts(third)),
        "step5.restored_equal": third == first,
        "step5.plan": plan_third,
        "step6.restored_by_own_class_equal": fourth == first,
        "step7.restore_from_strings": tried(
            lambda: Baseline.model_validate_strings(strings) == first
        ),
        "step8.plan_after_planning_unchanged": solved(lambda: required_sample_size(0.5, first)),
        "step8.still_equal_after_planning": first == Baseline.model_validate_json(text),
    }


@call(
    "state.baseline.edited_file",
    "a saved baseline edited before it is restored: what refuses and what is accepted",
)
def _state_baseline_edited() -> Any:
    saved = json.loads(pilot(draws(400, 91, decimals=1)).model_dump_json())

    def restore(**edit: Any) -> Any:
        payload = {key: value for key, value in {**saved, **edit}.items() if value is not ...}
        return Baseline.model_validate_json(json.dumps(payload))

    def plan(**edit: Any) -> Any:
        return solved(lambda: required_sample_size(0.5, restore(**edit)))

    values = saved["pilot_values"]
    return {
        "unedited": plan(),
        "pilot_values_removed": tried(lambda: restore(pilot_values=...)),
        "pilot_values_null": tried(lambda: restore(pilot_values=None)),
        "pilot_values_empty": tried(lambda: restore(pilot_values=[])),
        "pilot_values_one": tried(lambda: restore(pilot_values=values[:1])),
        "pilot_values_two": tried(lambda: baseline_facts(restore(pilot_values=values[:2]))),
        "pilot_values_two.plan": plan(pilot_values=values[:2]),
        "pilot_values_text": tried(lambda: restore(pilot_values=["fast", "slow"])),
        "pilot_values_reversed_equal": tried(
            lambda: restore(pilot_values=values[::-1]) == restore()
        ),
        "pilot_values_truncated": plan(pilot_values=values[:200]),
        "pilot_value_changed": plan(pilot_values=[*values[:-1], values[-1] * 10.0]),
        "cuped_rho_added": tried(lambda: restore(cuped_rho=0.4)),
        "metric_type_mean": tried(lambda: type(restore(metric_type="mean")).__name__),
        "metric_type_removed": tried(lambda: type(restore(metric_type=...)).__name__),
        "metric_type_removed_own_class": tried(
            lambda: baseline_facts(
                QuantileBaseline.model_validate(
                    {k: v for k, v in saved.items() if k != "metric_type"}
                )
            )
        ),
        "metric_name_removed": tried(lambda: restore(metric_name=...)),
        "quantile_q_removed": tried(lambda: restore(quantile_q=...)),
        "quantile_q_out_of_range": tried(lambda: restore(quantile_q=1.0)),
        "quantile_q_changed": plan(quantile_q=0.5),
        "mean_and_var_changed": plan(mean=123.0, var=456.0),
        "unknown_field_added": tried(lambda: restore(pilot_size=400)),
        "not_json": tried(lambda: Baseline.model_validate_json("{pilot")),
        "plain_baseline_round_trip_class": tried(
            lambda: (
                type(
                    Baseline.model_validate_json(Baseline(mean=1.0, var=2.0).model_dump_json())
                ).__name__
            )
        ),
    }


@call(
    "state.checkpoint.mixed_catalog",
    "a registered conversion checkpoint beside an unmodeled quantile: export, replay, re-export",
)
def _state_checkpoint() -> Any:
    out: dict[str, Any] = {}
    pair: list[Any] = []
    out["step1.declare"] = codes(lambda: pair.extend(mixed_catalog(registered=True)) or "bound")
    if not pair:
        return out
    experiment, reader = pair
    with scratch() as directory:
        path = directory / "checkpoint.parquet"
        try:
            out["step2.read_conversion"] = read(
                experiment, reader, run_options={"metrics": ["converted"]}
            )
            out["step2.read_quantile"] = read(
                experiment, reader, run_options={"metrics": ["latency"]}
            )
            out["step3.export"] = tried(lambda: export_moments(experiment, reader, path))
            snapshot = sequential_snapshot(experiment, reader)
            out["step3.snapshot_states"] = tried(
                lambda: sorted((s.metric, s.group_id, s.n, s.successes) for s in snapshot.states)
            )
            out["step3.snapshot_models"] = tried(
                lambda: [(m.metric, m.law) for m in snapshot.registration.models]
            )
        finally:
            reader.close()
        if not path.exists():
            return out
        envelopes = pq.read_table(path).to_pylist()
        out["step3.exported"] = {
            "rows": len(envelopes),
            "record_kind": [row.get("record_kind") for row in envelopes],
            "moments_format": [row.get("moments_format") for row in envelopes],
            "moment_columns_present": sorted(
                {"metric", "group_id", "n", "sum", "sum_sq"} & set(envelopes[0])
            ),
        }
        replay: list[Any] = []
        out["step4.replay"] = codes(
            lambda: (
                replay.extend(from_moments(envelopes, metrics=MIXED_CATALOG, design=HALF))
                or "bound"
            )
        )
        if replay:
            replayed, replay_reader = replay
            try:
                out["step4.catalog"] = tried(
                    lambda: [(m.name, m.type) for m in catalog_metrics(replayed, replay_reader)]
                )
                out["step4.snapshot_equal"] = tried(
                    lambda: sequential_snapshot(replayed, replay_reader) == snapshot
                )
                out["step5.read_conversion"] = read(
                    replayed, replay_reader, run_options={"metrics": ["converted"]}
                )
                out["step5.read_quantile"] = read(
                    replayed, replay_reader, run_options={"metrics": ["latency"]}
                )
                again = directory / "again.parquet"
                out["step6.export_again"] = tried(
                    lambda: export_moments(replayed, replay_reader, again)
                )
                out["step6.wrote_a_file"] = again.exists()
                out["step6.planning_baseline"] = tried(
                    lambda: planning_baseline(replayed, replay_reader, "latency")
                )
            finally:
                replay_reader.close()
        out["edited.record_kind"] = tried(
            lambda: (
                from_moments(
                    [{**envelopes[0], "record_kind": "moments"}],
                    metrics=MIXED_CATALOG,
                    design=HALF,
                )
                and "accepted"
            )
        )
        out["edited.quantile_dropped_from_catalog"] = tried(
            lambda: from_moments(envelopes, metrics=MIXED_CATALOG[:1], design=HALF) and "accepted"
        )
        out["edited.quantile_level_changed"] = tried(
            lambda: (
                from_moments(envelopes, metrics=[MIXED_CATALOG[0], quantile(0.5)], design=HALF)
                and "accepted"
            )
        )
        fixed, fixed_reader = mixed_catalog(registered=False)
        try:
            cube = directory / "fixed.parquet"
            out["fixed_horizon.export"] = tried(lambda: export_moments(fixed, fixed_reader, cube))
            out["fixed_horizon.wrote_a_file"] = cube.exists()
            out["fixed_horizon.read"] = read(fixed, fixed_reader)
        finally:
            fixed_reader.close()
    return out


# --------------------------------------------------------------------------------------
# directed: behaviours that only one call saw, or that no call reached
# --------------------------------------------------------------------------------------


class UnitRows:
    """A source that serves per-unit rows, as ``estimate_quantile_lift`` reads one."""

    def __init__(self, columns: Mapping[str, Sequence[Any]]) -> None:
        self.columns = columns
        self.reads = 0

    def unit_frame(self, metric: Any) -> pl.DataFrame:
        self.reads += 1
        return pl.DataFrame({"group_id": self.columns["variant"], "y": self.columns["latency"]})


def computation(found: Any) -> dict[str, Any]:
    """A decision computation: its rows, and its evidence and failures by hypothesis."""

    def by_hypothesis(items: Mapping[Any, Any]) -> list[Any]:
        return [
            {"metric": key.metric, "group_id": key.group_id, "estimand": key.estimand, "is": item}
            for key, item in items.items()
        ]

    return {
        "results": [describe(row) for row in found.results],
        "evidence": by_hypothesis(found.evidence),
        "failures": by_hypothesis(found.failures),
        "advisories": found.advisories,
    }


@call(
    "directed.estimate_quantile_lift",
    "estimate_quantile_lift and its computation form on a source of unit rows; nothing in run uses them",
)
def _directed_estimate_quantile_lift() -> Any:
    metric = synthesise_metric(P50)
    two = [Method(name="first"), Method(name="second")]

    def rows(columns: Any = SMALL, **more: Any) -> Any:
        return [
            describe(row) for row in estimate_quantile_lift(UnitRows(columns), metric, C, **more)
        ]

    def decided(columns: Any = SMALL, **more: Any) -> Any:
        return computation(estimate_quantile_lift_computation(UnitRows(columns), metric, C, **more))

    def reads_before_refusal() -> Any:
        source = UnitRows(SMALL)
        refused = tried(lambda: estimate_quantile_lift(source, metric, C, methods=[CUPED]))
        return {"refusal": refused, "unit_frame_reads": source.reads}

    def supplied_rows() -> Any:
        source = UnitRows(SMALL)
        found = estimate_quantile_lift(source, metric, C, unit_rows=source.unit_frame(metric))
        return {"rows": [describe(row) for row in found], "unit_frame_reads": source.reads}

    return each(
        {
            "rows": rows,
            "rows.alpha_0.01": lambda: rows(alpha=0.01),
            "rows.two_methods": lambda: rows(methods=two),
            "rows.no_methods": lambda: rows(methods=[]),
            "rows.supplied_unit_rows": supplied_rows,
            "rows.cuped_refused_before_reading": reads_before_refusal,
            "rows.always_valid": lambda: rows(inference=InferenceSpec(kind="always_valid")),
            "rows.control_absent": lambda: [
                describe(row) for row in estimate_quantile_lift(UnitRows(SMALL), metric, "holdout")
            ],
            "computation": decided,
            "computation.two_methods": lambda: decided(methods=two),
            "computation.no_methods": lambda: decided(methods=[]),
            "computation.no_methods_three_arms": lambda: decided(THREE, methods=[]),
            "computation.guarded_arm": lambda: decided(GUARD_ARMS, methods=two),
            "computation.guarded_arm_roles": lambda: decided(
                GUARD_ARMS,
                methods=two,
                method_roles={"first": "sensitivity", "second": "decision"},
            ),
        }
    )


@call(
    "directed.alpha_at_a_binomial_tail",
    "alpha / 2 exactly equal to the binomial tail that decides the bracket, and one step below",
)
def _directed_exact_tail() -> Any:
    six, seven = np.asarray(draws(6, 41)), np.asarray(draws(7, 41))
    below = math.nextafter(0.03125, 0.0)
    return {
        "n6.alpha_2/64": tried(lambda: arm_se(six, 0.5, 0.03125)),
        "n6.one_step_below": tried(lambda: arm_se(six, 0.5, below)),
        "n7.alpha_2/128": tried(lambda: arm_se(seven, 0.5, 0.015625)),
        "n7.one_step_below": tried(lambda: arm_se(seven, 0.5, math.nextafter(0.015625, 0.0))),
        "n6.run_alpha_2/64": summary(
            units({C: draws(6, 41), T: draws(6, 42, scale=1.3)}),
            [P50],
            plan=AnalysisPlan(primary="latency", alpha=0.03125),
        ),
        "n6.run_one_step_below": summary(
            units({C: draws(6, 41), T: draws(6, 42, scale=1.3)}),
            [P50],
            plan=AnalysisPlan(primary="latency", alpha=below),
        ),
        "n6.disjoint_arms_p_value": summary(
            units({C: [1.0, 1.1, 1.2, 1.3, 1.4, 1.5], T: [9.0, 9.1, 9.2, 9.3, 9.4, 9.5]}), [P50]
        ),
    }


@call(
    "directed.allowance_below_zero",
    "all-positive values on two recorded levels: the tie allowance takes the lower end below zero",
)
def _directed_allowance_below_zero() -> Any:
    levels = [1.0] * 30 + [9.0] * 30
    close = [1.0] * 30 + [4.0] * 30
    return {
        "arm": tried(lambda: arm_se(np.asarray(levels), 0.5)),
        "arm_facts": tried(lambda: QuantileArm.of(np.asarray(levels), 0.5)),
        "run": summary(units({C: levels, T: levels}), [P50]),
        "run_treatment_only": summary(units({C: draws(60, 41), T: levels}), [P50]),
        "levels_1_and_4_accepted": summary(units({C: close, T: close}), [P50]),
    }


@call(
    "directed.control_absent_on_definitions",
    "the declared control arm has no units: the warehouse reaches the estimator's own refusal",
)
def _directed_control_absent() -> Any:
    absent = definitions()
    absent["experiments"][0]["control_group"] = "holdout"
    return {
        "definitions": on_warehouse(through, absent),
        "artifact": on_warehouse(through, absent, artifact=True),
        "summary": on_frame("summary", through, control="holdout"),
    }


@call(
    "directed.power_zero_values",
    "a pilot with zeros below its median: sizes whose projected bracket reaches zero",
)
def _directed_power_zero_values() -> Any:
    whole = pilot(draws(400, 91, decimals=0), 0.5)
    half_zero = pilot([0.0] * 150 + [1.0] * 150 + [2.0] * 100, 0.5)
    out: dict[str, Any] = {
        "whole.baseline": tried(lambda: baseline_facts(whole)),
        "half_zero.baseline": tried(lambda: baseline_facts(half_zero)),
    }
    for name, baseline, lift in (("whole", whole, 0.5), ("half_zero", half_zero, 1.0)):
        for n in (20, 40, 100, 399, 400, 401, 1000, 4000):
            out[f"{name}.achieved_power.n{n}"] = solved(
                lambda b=baseline, n=n, v=lift: achieved_power(n, v, b)
            )
        out[f"{name}.minimum_detectable_effect.n400"] = solved(
            lambda b=baseline: minimum_detectable_effect(400, b)
        )
        out[f"{name}.required_sample_size"] = solved(
            lambda b=baseline, v=lift: required_sample_size(v, b)
        )
    out["whole.required_sample_size.lift_3"] = solved(lambda: required_sample_size(3.0, whole))
    out["half_zero.required_sample_size.lift_20"] = solved(
        lambda: required_sample_size(20.0, half_zero)
    )
    out["whole.required_sample_size.power_0.1"] = solved(
        lambda: required_sample_size(0.5, whole, design=PowerDesign(power=0.1))
    )
    return out


def later_arm_converts_more(index: int) -> bool:
    """Four in ten control units convert, and six in ten treatment units (from unit 200)."""
    return index % 10 < (4 if index < 200 else 6)


CHECKPOINT_AS_OF = dt.date(2024, 1, 15)
CHECKPOINT_SPECS = [MetricSpec(name="converted", type="conversion", window_days=7), quantile(0.9)]


def checkpoint_definition() -> dict[str, Any]:
    """Definitions with a registered conversion plan beside an unmodeled quantile."""
    conversion = {
        "name": "converted",
        "type": "conversion",
        "entity": "user_id",
        "fact": "opened",
        "window_days": 7,
    }
    definition = definitions(
        [conversion, warehouse_quantile()],
        plan={"primary": "converted", "secondaries": ["latency"]},
        allocation={C: 0.5, T: 0.5},
    )
    with scratch() as directory:
        path = directory / "definitions.yaml"
        path.write_text(json.dumps(definition), encoding="utf-8")
        loaded = load_definitions(path)
    definitions_id = sequential_definition_id(
        list(loaded.metrics),
        HALF,
        source_mapping=native_observation_mapping(loaded, loaded.experiment("exp")),
    )
    plan = conversion_plan(definitions_id, source_id="exp")
    # A warehouse catalog holds the metrics its plan names, so the plan keeps the quantile.
    definition["experiments"][0]["plan"] = {
        **plan.model_dump(mode="json", exclude_none=True),
        "secondaries": ["latency"],
    }
    return definition


def checkpoint_steps(experiment: Any, reader: Any) -> dict[str, Any]:
    """Capture, export and replay a conversion checkpoint whose catalog holds a quantile."""
    out: dict[str, Any] = {}
    captured: list[Any] = []

    def capture() -> Any:
        snapshot = capture_sequential(experiment, reader, finalized=True, as_of=CHECKPOINT_AS_OF)
        captured.append(snapshot)
        return sorted((s.metric, s.group_id, s.n, s.successes) for s in snapshot.states)

    out["step1.capture"] = tried(capture)
    out["step1.read_quantile"] = read(experiment, reader, run_options={"metrics": ["latency"]})
    if not captured:
        return out
    with scratch() as directory:
        path = directory / "checkpoint.parquet"
        out["step2.export"] = tried(lambda: export_moments(experiment, reader, path))
        if not path.exists():
            return out
        envelopes = pq.read_table(path).to_pylist()
        out["step2.record_kinds"] = [row.get("record_kind") for row in envelopes]
        pair: list[Any] = []
        out["step3.replay"] = codes(
            lambda: pair.extend(from_moments(envelopes, metrics=CHECKPOINT_SPECS, design=HALF))
        )
        if not pair:
            return out
        try:
            out["step3.catalog"] = tried(lambda: [(m.name, m.type) for m in catalog_metrics(*pair)])
            out["step3.snapshot_equal"] = tried(lambda: sequential_snapshot(*pair) == captured[0])
            out["step3.read_quantile"] = read(*pair, run_options={"metrics": ["latency"]})
            out["step4.export_again"] = tried(
                lambda: export_moments(*pair, directory / "again.parquet")
            )
        finally:
            pair[1].close()
    return out


@call(
    "directed.checkpoint_on_every_path",
    "a registered conversion checkpoint keeps an unmodeled quantile: panel, definitions, artifact",
)
def _directed_checkpoint_paths() -> Any:
    # A conversion counts only after enrolment, so the openings come an hour later.
    table = events(
        PATH_UNITS,
        triggered=later_arm_converts_more,
        opened_at=ENROLLED_AT + dt.timedelta(hours=1),
    )
    converted = [int(later_arm_converts_more(i)) for i in range(len(PATH_UNITS["latency"]))]
    definition = checkpoint_definition()
    return {
        "panel": on_frame(
            "panel",
            checkpoint_steps,
            columns={**PATH_UNITS, "converted": converted},
            metrics=CHECKPOINT_SPECS,
            design=HALF,
            experiment_id="experiment",
            plan=registered_plan(CHECKPOINT_SPECS, exposure="enrolled_on", date="date"),
        ),
        "definitions": on_warehouse(checkpoint_steps, definition, table=table, evidence=True),
        "artifact": on_warehouse(
            checkpoint_steps, definition, table=table, evidence=True, artifact=True
        ),
    }


@call(
    "directed.alpha_underflow_and_exact_floor",
    "sizing at an alpha whose half underflows, and floors where alpha / 2 is a power of q",
)
def _directed_underflow_and_floor() -> Any:
    def sized(alpha: float) -> dict[str, Any]:
        procedure = ArmPlanningProcedure.standard("quantile", alpha=alpha)
        return {
            "required_sample_size": solved(
                lambda: required_sample_size(0.1, continuous_pilot(), procedure)
            ),
            "achieved_power": solved(
                lambda: achieved_power(1000, 0.1, continuous_pilot(), procedure)
            ),
        }

    return {
        "alpha_5e-324": sized(5e-324),
        "alpha_1e-323": sized(1e-323),
        "median_floors": {
            f"alpha_2**-{k}": tried(lambda k=k: arm_se([1.0], 0.5, 2.0**-k)) for k in range(2, 61)
        },
    }


# Directed cases of the method lane: rules of pilot/features/quantile/method.md no call above reaches.


def geometric_arms(**arms: tuple[int, float, float]) -> dict[str, list[Any]]:
    """Log-spaced arms from ``(n, step, shift)``, each centred on ``exp(shift)``."""
    return units(
        {
            name: geometric(n, step, shift=shift, centre=(n + 1) // 2)
            for name, (n, step, shift) in arms.items()
        }
    )


@call(
    "directed.level_of_its_own_p_value",
    "an interval read at the p-value's own tail, one float below it, and a family cut on it",
)
def _directed_own_level() -> Any:
    low, high = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5], [9.0, 9.1, 9.2, 9.3, 9.4, 9.5]
    arms = units({C: low, T: high})
    arms["same"] = [1.0 + (i % 7) / 10 for i in range(12)]
    pair = [P50, MetricSpec(name="same")]
    tail = 0.03125

    def secondary(q: float, metrics: Any = None) -> Any:
        return summary(arms, metrics or [P50], plan=AnalysisPlan(q=q))

    return each(
        {
            "alpha_is_the_tail": lambda: summary(
                arms, [P50], plan=AnalysisPlan(primary="latency", alpha=tail)
            ),
            "alpha_one_step_below": lambda: summary(
                arms,
                [P50],
                plan=AnalysisPlan(primary="latency", alpha=math.nextafter(tail, 0.0)),
            ),
            "family_cut_on_the_tail": lambda: secondary(tail),
            "family_cut_at_the_p_value": lambda: secondary(0.031250000000000014),
            "selected_near_the_smallest_level": lambda: secondary(0.07, pair),
        }
    )


@call(
    "directed.split_level_below_the_bracket",
    "six units an arm: readable alone, refused once the plan divides alpha; one arm stops all rows",
)
def _directed_split_level() -> Any:
    small = units({C: draws(6, 41, sigma=0.1), T: draws(6, 42, sigma=0.1, scale=1.3)})
    small["other"] = [1.0 + v for v in small["latency"]]
    both = [P50, MetricSpec(name="other")]
    three = units({C: draws(60, 41), T: draws(60, 42), "small": draws(5, 43)})
    return each(
        {
            "one_primary": lambda: summary(small, [P50], plan=AnalysisPlan(primary="latency")),
            "two_primaries": lambda: summary(
                small, both, plan=AnalysisPlan(primary=("latency", "other"))
            ),
            "secondary_beside_a_primary": lambda: summary(
                small, both, plan=AnalysisPlan(primary="other")
            ),
            "one_arm_too_small": lambda: summary(three, [P50]),
            "one_arm_too_small_beside_a_mean": lambda: summary(
                three,
                [MetricSpec(name="mean", value_column="latency"), P50],
                reading={"only": ("latency",)},
            ),
        }
    )


@call(
    "directed.arms_without_a_value",
    "missing='skip' with no value left in one arm: control, one treatment arm, one value left",
)
def _directed_no_value() -> Any:
    def emptied(arm: str, keep: int = 0) -> dict[str, list[Any]]:
        out = {name: list(values) for name, values in THREE.items()}
        seen = 0
        for index, label in enumerate(out["variant"]):
            if label == arm:
                seen += 1
                if seen > keep:
                    out["latency"][index] = None
        return out

    skip = [quantile(0.5, missing="skip")]
    primary = AnalysisPlan(primary="latency")
    return each(
        {
            "control": lambda: summary(emptied(C), skip, plan=primary),
            "one_treatment_arm.primary": lambda: summary(emptied(T), skip, plan=primary),
            "one_treatment_arm.secondary": lambda: summary(emptied(T), skip, plan=AnalysisPlan()),
            "one_treatment_arm.no_plan": lambda: summary(emptied(T), skip),
            "one_value_left": lambda: summary(emptied(T, keep=1), skip, plan=primary),
        }
    )


@call(
    "directed.selected_with_sensitivity",
    "a selected secondary with a sensitivity method: only the decision row moves to the cut",
)
def _directed_selected_with_sensitivity() -> Any:
    metric = [quantile(0.5, sensitivity_methods=(Method(name="check"),))]
    arms = geometric_arms(control=(101, 0.01, 0.0), far=(101, 0.01, 0.5), near=(101, 0.01, 0.02))
    return {
        "q0.05": summary(arms, metric, plan=AnalysisPlan(q=0.05)),
        "q0.05_alpha0.01": summary(arms, metric, plan=AnalysisPlan(q=0.05, alpha=0.01)),
    }


@call(
    "directed.large_ratios",
    "arms further than a factor of two apart, and a ratio whose lift has no float",
)
def _directed_large_ratios() -> Any:
    def against(low: float, high: float) -> Any:
        base = geometric(41, 0.01, centre=21)
        return summary(units({C: [low * v for v in base], T: [high * v for v in base]}), [P50])

    return {
        "down_to_a_tenth": against(1.0, 0.1),
        "exactly_half": against(1.0, 0.5),
        "exactly_double": against(1.0, 2.0),
        "up_past_the_floats": against(1e-200, 1e200),
        "down_to_total_loss": against(1e200, 1e-200),
    }


@call(
    "directed.panel_totals",
    "a panel's per-unit total is the exact sum of its days, null days skipped or refused",
)
def _directed_panel_totals() -> Any:
    n = 60
    days = [dt.date(2024, 1, 3) + dt.timedelta(days=k) for k in range(3)]
    parts = [[0.1, 0.2, 0.3], [0.3, 0.2, 0.1], [1e16, 1.0, -1e16]]

    def frame(*, hole: bool = False) -> pl.DataFrame:
        rows = [
            {
                "user_id": f"{arm}-{i:03d}",
                "variant": arm,
                "date": day,
                "latency": None if hole and k == 1 and i % 9 == 0 else parts[i % 3][k] + i * scale,
            }
            for arm, scale in ((C, 0.01), (T, 0.012))
            for i in range(n)
            for k, day in enumerate(days)
        ]
        return pl.DataFrame(rows)

    def bound(rows: pl.DataFrame, metric: MetricSpec) -> Any:
        return summary(rows, [metric], shape="panel", date="date")

    return {
        "three_days": bound(frame(), P50),
        "null_day.error": bound(frame(hole=True), P50),
        "null_day.skip": bound(frame(hole=True), quantile(0.5, missing="skip")),
        "null_day.zero": bound(frame(hole=True), quantile(0.5, missing="zero")),
    }


@call(
    "directed.first_refusal",
    "two faults in one request: which one refuses, at binding, at run and between arms",
)
def _directed_first_refusal() -> Any:
    one_sided = AnalysisPlan(alternative="greater")
    segments, daily = View(view="breakout"), View(view="daily", grain="daily")
    short = units({C: draws(5, 41), T: [-v for v in draws(60, 42)]})
    swapped = units({C: [-v for v in draws(60, 41)], T: draws(5, 42)})
    late = units({C: draws(60, 41), "b": draws(5, 42), "a": [-v for v in draws(60, 43)]})
    encouraged = Encouragement(
        control_group=C,
        uptake=UptakeSpec(fact="took"),
        exclusion_restriction=ExclusionRestriction(justification="fixture"),
    )
    cuped = run_with(decision_method=CUPED)
    return each(
        {
            "q_and_cuped": lambda: quantile(1.0, decision_method=CUPED),
            "cuped_and_window": lambda: quantile(0.5, decision_method=CUPED, window_days=3),
            "window_and_winsorization": lambda: quantile(
                0.5, window_days=3, winsorization=Winsorization(upper_percentile=0.99)
            ),
            "window_and_numerator": lambda: quantile(0.5, window_days=3, numerator="latency"),
            "cluster_and_one_sided": lambda: summary(RICH, cluster="store", plan=one_sided),
            "cuped_and_one_sided": lambda: summary(RICH, plan=one_sided, reading=cuped),
            "breakout_and_cuped": lambda: summary(
                RICH, breakouts=["country"], reading={"view": segments, **cuped}
            ),
            "breakout_and_one_sided": lambda: summary(
                RICH, plan=one_sided, breakouts=["country"], reading={"view": segments}
            ),
            "daily_and_one_sided": lambda: panel(RICH, plan=one_sided, reading={"view": daily}),
            "encouragement_and_one_sided": lambda: summary(
                RICH, design=encouraged, uptake="took", plan=one_sided
            ),
            "encouragement_and_cuped": lambda: summary(
                RICH, design=encouraged, uptake="took", reading=cuped
            ),
            "observational_and_cuped": lambda: summary(RICH, design=OBSERVED, reading=cuped),
            "value_scale_and_one_sided": lambda: summary(
                RICH, plan=one_sided, reading=run_with(value_scale={"latency": "absolute"})
            ),
            "estimands_and_one_sided": lambda: summary(
                RICH, plan=one_sided, reading=run_with(estimands=["late"])
            ),
            "finite_sample_and_one_sided": lambda: summary(
                RICH,
                plan=one_sided,
                reading=run_with(
                    decision_method=Method(name="m", conversion_inference="finite_sample")
                ),
            ),
            "control_before_treatment": lambda: summary(short, [P50]),
            "values_before_size": lambda: summary(swapped, [P50]),
            "arms_by_label": lambda: summary(late, [P50]),
            "one_sided_and_too_small": lambda: summary(short, [P50], plan=one_sided),
        }
    )


@call(
    "directed.finished_quantile_rows",
    "a finished quantile row cannot be cut again: exploratory selection over rows refuses",
)
def _directed_finished_rows() -> Any:
    from increment.estimators import exploratory_family_exclusion, select_exploratory_family

    experiment, reader = bound_frame("summary", BASE, [quantile(0.9), quantile(0.5, "p50")])
    try:
        rows = run(experiment, reader).readout()
    finally:
        reader.close()
    return {
        "select": tried(lambda: select_exploratory_family(rows, q=0.1)),
        "exclusion_given": tried(lambda: exploratory_family_exclusion(rows[0]) is not None),
    }


@call(
    "directed.definitions_aggregations",
    "definitions: how a unit without an outcome event counts under each aggregation",
)
def _directed_aggregations() -> Any:
    seen: dict[str, int] = {}
    kept = []
    for row in events(PATH_UNITS).to_pylist():
        index = seen.setdefault(row["user_id"], len(seen))
        if row["event"] != "latency" or index % 10 != 0:
            kept.append(row)
            if row["event"] == "latency" and index % 4 == 0:
                kept.append({**row, "value": 0.5 * row["value"]})
    table = pa.Table.from_pylist(kept)
    return {
        aggregation: on_warehouse(
            read, definitions([warehouse_quantile(q=0.5, aggregation=aggregation)]), table=table
        )
        for aggregation in ("sum", "avg_event", "max", "avg_calendar_day")
    }


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
