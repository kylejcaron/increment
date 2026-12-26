"""Snapshot of the public behaviour of decision plans, families and verdicts in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as
``pilot/cases/decisions_old.json.xz``; a path ending in ``.xz`` is written and read
compressed. Recording, comparing and the command line are shared with the other reference
scripts: ``_record.py`` beside this file.

    python decisions_old.py write <path>      record every call's public output
    python decisions_old.py compare <path>    recompute and print every difference; exit 1 if any
    python decisions_old.py list              print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

The feature: ``AnalysisPlan`` roles (primary, secondary, guardrail), ``ExperimentMetric``
margins, ``MultiplicitySpec`` for segmented views, the adjusted intervals and family fields
of the rows, ``RunResult.decisions``, ``workflows.compiled_decision_plan``,
``estimators.select_exploratory_family`` / ``exploratory_family_exclusion``, the selection
primitives of ``increment.estimation.family`` that the validation page names as public, and
``store.DecisionLog`` with a results store.

Only public entry points are imported: ``increment``, ``increment.estimators``,
``increment.workflows``, ``increment.store``, ``increment.evidence``, ``increment.artifacts``
and ``increment.estimation.family``. Inputs are literal or seeded; nothing touches the
network. The warehouse calls use an in-memory DuckDB database on one thread, and every file
is written under a temporary directory.

What a call records, beside what ``_record`` does:

- ``compiled``: ``workflows.compiled_decision_plan``; ``binding``: the portable plan the run
  keeps; ``decisions``: ``RunResult.decisions`` as returned, digests included.
- ``verdicts`` and ``families``: the same verdicts under each cell's own coordinates
  (``view|metric/arm/method:role/estimand/scale/population[/segment][/ds]``), so they can
  be read without a digest.
- ``readout``: each view's ``to_frame``, with every column name and, per row, only the
  values that are set (a missing key is a null). ``retained_family`` is left out of the
  frame, because it repeats every family scope on every row; ``families`` holds the scopes.
- A decision event is recorded without ``decided_at`` and ``evidence_digest``, which differ
  between two runs of the same code. A warehouse refusal is recorded without the temporary
  directory in its context, and the unit-day artifact path without its digests, which follow
  identifiers drawn at publication.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import os
import pickle
import re
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa

from increment import (
    AnalysisPlan,
    ExperimentMetric,
    InferenceSpec,
    Method,
    MethodSpec,
    MetricSpec,
    MultiplicitySpec,
    Randomized,
    RunResult,
    View,
    from_definitions,
    from_frame,
    from_moments,
    from_switchback_frame,
    from_unit_day_artifact,
    run,
)
from increment.estimation.family import (
    bh_select,
    bh_select_with_nonrejections,
    e_bh_select,
    log_e_threshold,
)
from increment.estimators import (
    exploratory_family_exclusion,
    moments_from_summaries,
    select_exploratory_family,
)
from increment.evidence import BreakoutIdentity
from increment.store import DecisionLog, ParquetResultsStore
from increment.workflows import available_metrics, compiled_decision_plan, export_moments

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()


# --------------------------------------------------------------------------------------
# Reading helpers: what a user reads after running an experiment with a decision plan.
# --------------------------------------------------------------------------------------


def label(key: Any, view: str | None = None) -> str:
    """A cell's coordinates as one readable string; digests never enter it."""
    parts = [
        key.metric,
        key.group_id,
        f"{key.method}:{key.method_role}",
        key.estimand,
        key.value_scale,
        str(key.analysis_population),
    ]
    if key.dimension is not None:
        parts.append(f"{key.dimension}={key.dimension_value}")
    if key.ds is not None:
        parts.append(f"ds={key.ds}")
    text = "/".join("-" if part is None else str(part) for part in parts)
    return text if view is None else f"{view}|{text}"


def _unique(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    """Pairs as a mapping; a repeated label gets ``#n`` in order of appearance."""
    out: dict[str, Any] = {}
    for name, value in pairs:
        key, n = name, 1
        while key in out:
            n += 1
            key = f"{name}#{n}"
        out[key] = value
    return out


def verdicts(result: Any) -> dict[str, Any]:
    """Each cell's verdict under the cell's own coordinates, without identity digests."""
    by_hash = {cell.identity.hash(): cell for cell in result.cells}
    pairs = []
    for verdict in result.decisions.cells:
        cell = by_hash.get(verdict.identity_hash)
        scope = None if cell is None else cell.identity.scope
        name = "?" if cell is None else label(cell.identity.key, getattr(scope, "view", None))
        pairs.append((name, _verdict(verdict)))
    return _unique(pairs)


def _verdict(verdict: Any) -> dict[str, Any]:
    return {
        "role": verdict.role,
        "status": verdict.status,
        "discovery": verdict.discovery,
        "direction": verdict.direction,
        "membership": verdict.membership,
        "in_family": verdict.family_id is not None,
        "reason_codes": list(verdict.reason_codes),
    }


def families(result: Any) -> dict[str, Any]:
    """Each family verdict under its scope's name, population, view and members."""
    metadata = result.metadata
    scopes = [] if metadata is None or metadata.scope is None else metadata.scope.families
    by_id = {(f.family_id, f.source_snapshot_id, str(f.analysis_population)): f for f in scopes}
    pairs = []
    for family in result.decisions.families:
        scope = by_id.get((family.family_id, family.source_snapshot_id, family.analysis_population))
        name = "?"
        described: dict[str, Any] = {}
        if scope is not None:
            name = "/".join(
                str(part)
                for part in (
                    scope.view,
                    scope.name,
                    scope.analysis_population,
                    scope.dimension,
                    scope.identity_metric,
                    scope.identity_look,
                )
                if part is not None
            )
            described = {
                "policy": scope.family,
                "complete": scope.complete,
                "members": [label(member) for member in scope.members],
            }
        pairs.append(
            (
                name,
                {
                    "procedure": family.procedure,
                    "status": family.status,
                    "reason_codes": list(family.reason_codes),
                    "verdicts": [_verdict(member) for member in family.members],
                    **described,
                },
            )
        )
    return _unique(pairs)


def evidence(result: Any) -> dict[str, Any]:
    """The run's per-cell sampling evidence, failure and advisories, and its integrity checks."""
    metadata = result.metadata
    if metadata is None:
        return {"metadata": None}
    cells = _unique(
        [
            (
                label(record_.cell),
                {
                    "alternative": record_.cell.alternative,
                    "inference": record_.cell.inference,
                    "sampling": record_.sampling,
                    "failure": record_.failure,
                    "advisories": record_.advisories,
                },
            )
            for record_ in metadata.cells
        ]
    )
    scope = metadata.scope
    sources = [] if scope is None else list(scope.by_source.values())
    return {
        "cells": cells,
        "partial": metadata.partial,
        "partial_reason": metadata.partial_reason,
        "populations": None if scope is None else scope.populations,
        "integrity": [source.integrity for source in sources],
        "decision_complete": [source.decision_complete_by_population for source in sources],
        "rosters": [source.rosters for source in sources],
    }


def without(frame: Any, column: str) -> Any:
    """A native frame without one column, whatever its library."""
    if isinstance(frame, pl.DataFrame):
        return frame.drop(column) if column in frame.columns else frame
    if isinstance(frame, pd.DataFrame):
        return frame.drop(columns=[column]) if column in frame.columns else frame
    if isinstance(frame, pa.Table):
        return frame.drop_columns([column]) if column in frame.column_names else frame
    return frame


def compact(frame: Any) -> Any:
    """A frame as recorded here: every column name, and per row only the values that are set.

    A result frame has some 145 columns, most of them null on any one row. A missing key in
    ``$rows`` is a null; ``$columns`` still pins the column set and its order.
    """
    table = norm(frame)
    if not isinstance(table, dict) or "$rows" not in table:
        return table
    rows = [
        {key: value for key, value in row.items() if value is not None} for row in table["$rows"]
    ]
    return {"$columns": table["$columns"], "$rows": rows}


def rows_of(collection: Any, *, backend: str = "polars", whole: bool = False) -> dict[str, Any]:
    """One view's rows: its frame and each row's levels.

    ``retained_family`` repeats every family scope on every row; the scopes are recorded once
    per run by ``families``. ``whole`` records the frame exactly as exported instead.
    """
    if whole:
        frame = attempt(lambda: collection.to_frame(backend=backend))
    else:
        frame = attempt(
            lambda: compact(without(collection.to_frame(backend=backend), "retained_family"))
        )
    levels = []
    for row in collection:
        lift = getattr(row, "lift", None)
        levels.append(
            {
                "metric": getattr(row, "metric", None),
                "group_id": getattr(row, "group_id", None),
                "method": getattr(row, "method", None),
                "segment": getattr(row, "dimension_value", None),
                "allocation_alpha": getattr(row, "allocation_alpha", None),
                "lift_alpha": None if lift is None else getattr(lift, "alpha", None),
                "stat_sig": attempt(row.stat_sig) if hasattr(row, "stat_sig") else None,
                "excluded": getattr(row, "excluded", None),
            }
        )
    return {"frame": frame, "levels": levels}


def reading(
    result: Any,
    experiment: Any,
    *,
    views: Sequence[Any] = (),
    backend: str = "polars",
    whole: bool = False,
) -> dict[str, Any]:
    """Everything the feature puts on a finished run."""
    out: dict[str, Any] = {
        "program": attempt(lambda: result.decisions.program),
        "decisions": attempt(lambda: result.decisions),
        "verdicts": attempt(lambda: verdicts(result)),
        "families": attempt(lambda: families(result)),
        "evidence": attempt(lambda: evidence(result)),
        "binding": attempt(lambda: binding_of(result)),
        "registration": attempt(lambda: experiment.registration),
    }
    if views:
        for view in views:
            name = view.view if not view.segment else f"{view.view}:{view.segment[0].property}"
            out[f"readout:{name}"] = attempt(
                lambda v=view: rows_of(result.readout(v), backend=backend, whole=whole)
            )
    else:
        out["readout"] = attempt(lambda: rows_of(result.readout(), backend=backend, whole=whole))
    return out


def binding_of(result: Any) -> dict[str, Any]:
    """The portable compiled plan a run keeps, or why it keeps none."""
    plan = result.run.decision_plan
    return {
        "unavailable_reason": result.run.decision_plan_unavailable_reason,
        "version": None if plan is None else plan.version,
        "payload": None if plan is None else plan.canonical_payload(),
    }


def read(
    experiment: Any,
    reader: Any,
    *,
    views: Sequence[Any] = (),
    backend: str = "polars",
    whole: bool = False,
    compiled: bool = True,
    options: Mapping[str, Any] | None = None,
    then: Callable[[Any, Any, Any], Any] | None = None,
) -> dict[str, Any]:
    """Compile the plan, run the experiment and record what the feature returns.

    ``then(experiment, reader, result)`` adds whatever else the call reads while the reader
    is open.
    """
    out: dict[str, Any] = {}
    with reader:
        if views:
            experiment = experiment.with_views(*views)
        if compiled:
            out["compiled"] = attempt(lambda: compiled_decision_plan(experiment, reader))
        try:
            result = run(experiment, reader, **dict(options or {}))
        except Exception as error:
            out["run"] = {"$raised": raised(error)}
        else:
            shown = (View.overall(), *views) if views else ()
            out.update(reading(result, experiment, views=shown, backend=backend, whole=whole))
            if then is not None:
                out["then"] = attempt(lambda: then(experiment, reader, result))
    return out


# --------------------------------------------------------------------------------------
# Inputs: one row per unit, built without global state.
# --------------------------------------------------------------------------------------

HALF = Randomized(
    control_group="control",
    allocation={"control": 0.5, "treatment": 0.5},
    allocation_scheme="independent",
)
THIRDS = Randomized(
    control_group="control",
    allocation={"control": 1 / 3, "t1": 1 / 3, "t2": 1 / 3},
    allocation_scheme="independent",
)
SHIFT = {"treatment": {"revenue": 0.8, "sessions": 0.02, "latency": 0.3, "converted": 0.1}}
SHIFT3 = {
    "t1": {"revenue": 0.8, "converted": 0.12},
    "t2": {"revenue": 0.1, "sessions": 0.5, "latency": 6.0},
}
COUNTRIES = ("US", "GB", "DE")


def jitter(*key: int) -> float:
    """A fixed pseudo-random value in [0, 1) from integer keys; no global state."""
    state = 1469598103934665603
    for part in key:
        state = ((state ^ (part + 0x9E3779B9)) * 1099511628211) % (1 << 64)
        state ^= state >> 29
    return (state % 100003) / 100003


def people(
    n: int = 600,
    *,
    arms: Sequence[str] = ("control", "treatment"),
    shifts: Mapping[str, Mapping[str, float]] | None = None,
    seed: int = 1,
) -> list[dict[str, Any]]:
    """Units in rotation over ``arms``; ``shifts[arm][column]`` moves that column in that arm."""
    moved = SHIFT if shifts is None else shifts
    rows = []
    for i in range(n):
        arm = arms[i % len(arms)]
        shift = moved.get(arm, {})
        noise = [jitter(seed, i, k) for k in range(1, 8)]
        visits = 2 + int(5 * noise[2])
        rows.append(
            {
                "unit": f"u{i:05d}",
                "arm": arm,
                "revenue": round(10.0 + 4.0 * noise[0] + shift.get("revenue", 0.0), 4),
                "sessions": round(3.0 + 2.0 * noise[1] + shift.get("sessions", 0.0), 4),
                "latency": round(100.0 + 10.0 * noise[2] + shift.get("latency", 0.0), 4),
                "converted": bool(noise[3] < 0.30 + shift.get("converted", 0.0)),
                "complaints": int(noise[4] < 0.05 + shift.get("complaints", 0.0)),
                "orders": 1 + int(3 * noise[5] + shift.get("orders", 0.0) * visits),
                "visits": visits,
                "revenue_pre": round(9.0 + 4.0 * noise[0] + noise[6], 4),
                "country": COUNTRIES[(i // len(arms)) % 3],
                "cluster": f"{arm}:{(i // len(arms)) % 40:02d}",
                "enrolled_on": i,
            }
        )
    return rows


def as_frame(rows: list[dict[str, Any]], backend: str = "polars") -> Any:
    if backend == "pandas":
        return pd.DataFrame(rows)
    if backend == "pyarrow":
        return pa.Table.from_pylist(rows)
    return pl.DataFrame(rows)


REVENUE = MetricSpec(name="revenue", type="mean", preferred_direction="increase")
SESSIONS = MetricSpec(name="sessions", type="mean")
LATENCY = MetricSpec(name="latency", type="mean", preferred_direction="decrease")
CONVERTED = MetricSpec(name="converted", type="conversion", preferred_direction="increase")
COMPLAINTS = MetricSpec(name="complaints", type="conversion", preferred_direction="decrease")
PER_VISIT = MetricSpec(
    name="orders_per_visit",
    type="ratio",
    numerator="orders",
    denominator="visits",
    preferred_direction="increase",
)
MEDIAN = MetricSpec(name="revenue_p50", type="quantile", value_column="revenue", quantile=0.5)
THREE = [REVENUE, SESSIONS, LATENCY]
KINDS = [REVENUE, SESSIONS, LATENCY, CONVERTED, PER_VISIT]
LATENCY_REL = ExperimentMetric(metric="latency", margin=0.05)
LATENCY_ABS = ExperimentMetric(metric="latency", margin_abs=2.0)
PLAN = AnalysisPlan(primary="revenue", guardrails=[LATENCY_REL])


def analyze(
    rows: list[dict[str, Any]],
    metrics: Any = None,
    plan: Any = PLAN,
    *,
    backend: str = "polars",
    reading_options: Mapping[str, Any] | None = None,
    **binding: Any,
) -> dict[str, Any]:
    """Bind a unit-summary frame and read it; a refused binding is the recorded result."""
    options: dict[str, Any] = {"shape": "summary", "unit": "unit", "group": "arm", **binding}
    if "design" not in options and "control" not in options:
        options["design"] = HALF
    experiment, reader = from_frame(
        as_frame(rows, backend), metrics=THREE if metrics is None else metrics, plan=plan, **options
    )
    return read(experiment, reader, backend=backend, **dict(reading_options or {}))


# --------------------------------------------------------------------------------------
# Documented examples: docs/guides/multiplicity.md, reading-results.md, metric-types.md
# (Margins), docs/reference/family-inference.md and result-fields.md (guardrails).
# --------------------------------------------------------------------------------------


def guide_frame() -> pl.DataFrame:
    """The seeded frame of the multiplicity guide."""
    rng = np.random.default_rng(9)
    n = 3000
    variant = np.where(rng.random(n) < 0.5, "treatment", "control")
    sessions = 4.0 + np.where(variant == "treatment", 0.6, 0.0) + rng.normal(0, 2.0, n)
    signups = 0.10 + rng.normal(0, 0.02, n)
    return pl.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(n)],
            "variant": variant,
            "enrolled_on": np.arange(n),
            "sessions": sessions,
            "signups": signups,
        }
    )


GUIDE_METRICS = [
    MetricSpec(name="sessions", type="mean"),
    MetricSpec(name="signups", type="mean"),
]


@call("guide.multiplicity_families", "multiplicity guide: one primary, one BH secondary at q=0.10")
def _guide_families() -> Any:
    experiment, reader = from_frame(
        guide_frame(),
        shape="summary",
        unit="user_id",
        group="variant",
        design=HALF,
        metrics=GUIDE_METRICS,
        plan=AnalysisPlan(primary="sessions", secondaries=["signups"], q=0.10),
    )

    def roles(experiment: Any, reader: Any, result: Any) -> Any:
        results = result.readout()
        return sorted((row.metric, row.role) for row in results)

    return read(experiment, reader, whole=True, then=roles)


@call(
    "guide.multiplicity_sequential",
    "multiplicity guide: the same plan under asymptotic_mean inference (e-BH secondary)",
)
def _guide_sequential() -> Any:
    experiment, reader = from_frame(
        guide_frame(),
        shape="summary",
        unit="user_id",
        group="variant",
        design=HALF,
        metrics=GUIDE_METRICS,
        plan=AnalysisPlan(
            primary="sessions",
            secondaries=["signups"],
            q=0.10,
            inference=InferenceSpec(kind="asymptotic_mean"),
        ),
        exposure_date="enrolled_on",
    )
    return read(experiment, reader)


def reading_results_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "unit": ["c1", "c2", "c3", "c4", "t1", "t2", "t3", "t4"],
            "arm": ["control"] * 4 + ["treatment"] * 4,
            "value": [1.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 5.0],
        }
    )


@call(
    "guide.reading_results_block",
    "reading-results guide: eight units, a primary that is not rejected blocks the program",
)
def _guide_reading_results() -> Any:
    experiment, reader = from_frame(
        reading_results_frame(),
        shape="summary",
        unit="unit",
        group="arm",
        design=HALF,
        metrics=[MetricSpec(name="value", type="mean", preferred_direction="increase")],
        plan=AnalysisPlan(primary="value"),
    )

    def frames(experiment: Any, reader: Any, result: Any) -> Any:
        return {
            "full": result.to_frame(backend="polars"),
            "compact": result.to_frame(backend="polars", columns="summary"),
        }

    return read(experiment, reader, then=frames)


def clustered_zero_frame() -> pl.DataFrame:
    """family-inference reference: a secondary with zero relative variance beside a strong one."""
    return pl.DataFrame(
        [
            {
                "unit": f"{arm}:{cluster}:{member}",
                "arm": arm,
                "cluster": f"{arm}:{cluster}",
                "zero": 1.0 + cluster % 3 if arm == "control" else 0.0,
                "strong": 10.0 + cluster / 10 + (2.0 if arm == "treatment" else 0.0),
            }
            for arm in ("control", "treatment")
            for cluster in range(20)
            for member in range(3)
        ]
    )


@call(
    "guide.family_zero_variance_member",
    "family-inference: a clustered secondary with zero relative variance stays counted, unselected",
)
def _guide_zero_variance() -> Any:
    experiment, reader = from_frame(
        clustered_zero_frame(),
        shape="summary",
        unit="unit",
        group="arm",
        control="control",
        cluster="cluster",
        metrics=[MetricSpec(name=name, type="mean") for name in ("zero", "strong")],
        plan=AnalysisPlan(secondaries=["zero", "strong"], q=0.05),
    )

    def filtered(experiment: Any, reader: Any, result: Any) -> Any:
        results = result.readout()
        zero = next(row for row in results if row.metric == "zero")
        kept = results.filter(lambda row: row.metric == "strong")
        return {
            "zero": [zero.relative_unavailable_reason, zero.discovery, zero.family_size],
            "families_kept": kept.metadata.scope.families == results.metadata.scope.families,
            "filtered_family_size": kept[0].family_size,
            "filtered_partial": kept.metadata.partial,
            "filtered_frame": compact(without(kept.to_frame(backend="polars"), "retained_family")),
        }

    return read(experiment, reader, then=filtered)


def billion_summaries() -> list[dict[str, Any]]:
    return [
        {"metric": "converted", "group_id": "control", "n": 1000, "successes": 100},
        {"metric": "converted", "group_id": "small", "n": 1000, "successes": 130},
        {
            "metric": "converted",
            "group_id": "large",
            "n": 1_000_000_001,
            "successes": 110_000_000,
        },
    ]


@call(
    "guide.family_incomplete_finite_sample",
    "family-inference: a finite-sample secondary family with one arm over the compute ceiling",
)
def _guide_incomplete() -> Any:
    moments = moments_from_summaries(
        billion_summaries(), metrics={"converted": "conversion"}, control="control"
    )
    experiment, reader = from_moments(
        moments,
        metrics={"converted": "conversion"},
        control="control",
        plan=AnalysisPlan(
            secondaries=[
                ExperimentMetric(
                    metric="converted",
                    decision_method=MethodSpec(
                        name="unadjusted", conversion_inference="finite_sample"
                    ),
                )
            ],
            q=0.10,
        ),
    )
    return read(experiment, reader)


def unchecked_guardrail_frame() -> pl.DataFrame:
    """result-fields reference: treatment-arm complaint values are missing."""
    from random import Random

    rng = Random(7)
    n = 500
    arms = ["treatment" if rng.random() < 0.5 else "control" for _ in range(2 * n)]
    revenue = [max(0.0, rng.gauss(10 + (arm == "treatment"), 4)) for arm in arms]
    complaints = [int(rng.random() < 0.04) for _ in arms]
    return pl.DataFrame(
        {
            "user_id": [f"u{i:04d}" for i in range(2 * n)],
            "variant": arms,
            "revenue": revenue,
            "complaints": [
                None if arm == "treatment" else value
                for arm, value in zip(arms, complaints, strict=True)
            ],
        }
    )


@call(
    "guide.guardrail_cannot_be_checked",
    "result-fields: a guardrail whose treatment values are missing leaves the program unevaluated",
)
def _guide_unchecked_guardrail() -> Any:
    experiment, reader = from_frame(
        unchecked_guardrail_frame(),
        shape="summary",
        unit="user_id",
        group="variant",
        design=HALF,
        metrics=[
            "revenue",
            MetricSpec(
                name="complaints", type="conversion", missing="skip", preferred_direction="decrease"
            ),
        ],
        plan=AnalysisPlan(
            primary="revenue",
            guardrails=[ExperimentMetric(metric="complaints", margin_abs=0.02)],
        ),
    )
    return read(experiment, reader)


# --------------------------------------------------------------------------------------
# Roles: which metrics decide, which are guardrails, which are a discovery family.
# --------------------------------------------------------------------------------------


def tag(value: Any) -> str:
    """A value as part of a sub-result's name; a name never holds the path separator."""
    return str(value).replace(".", "p")


def each(cases: Mapping[str, Callable[[], Any]]) -> dict[str, Any]:
    """Named sub-results of one call; one that raises is recorded, not fatal."""
    assert not any("." in name for name in cases), sorted(cases)
    return {name: attempt(thunk) for name, thunk in cases.items()}


@call("roles.no_plan", "no plan: every metric undeclared at alpha 0.05, no family, no program")
def _roles_no_plan() -> Any:
    return analyze(people(), KINDS, None)


@call("roles.empty_plan", "a plan with no roles: frame metrics become the secondary family")
def _roles_empty_plan() -> Any:
    return analyze(people(), KINDS, AnalysisPlan())


@call("roles.primary_each_kind", "one primary of each metric kind; the others fall to secondary")
def _roles_primary_each_kind() -> Any:
    return each(
        {
            spec.name: lambda spec=spec: analyze(people(), KINDS, AnalysisPlan(primary=spec.name))
            for spec in KINDS
        }
    )


@call("roles.primary_forms", "primary given as a name, a binding, a tuple and a list")
def _roles_primary_forms() -> Any:
    forms: dict[str, Any] = {
        "name": "revenue",
        "binding": ExperimentMetric(metric="revenue"),
        "tuple": ("revenue", "sessions"),
        "list": ["revenue", ExperimentMetric(metric="sessions")],
        "none": None,
        "empty_tuple": (),
    }
    return each(
        {
            name: lambda form=form: analyze(people(), THREE, AnalysisPlan(primary=form))
            for name, form in forms.items()
        }
    )


@call(
    "roles.five_primaries",
    "five primaries and one treatment arm: each tested at alpha/5 (0.01 at alpha 0.05)",
)
def _roles_five_primaries() -> Any:
    names = [spec.name for spec in KINDS]
    return analyze(people(), KINDS, AnalysisPlan(primary=tuple(names)))


@call("roles.five_undeclared", "five undeclared metrics each keep alpha 0.05, unadjusted")
def _roles_five_undeclared() -> Any:
    return analyze(people(), KINDS, None, control="control")


@call(
    "roles.three_arms",
    "two treatment arms: primary alpha split over arms, guardrail unsplit, secondaries by arm",
)
def _roles_three_arms() -> Any:
    rows = people(900, arms=("control", "t1", "t2"), shifts=SHIFT3)
    return each(
        {
            "one_primary": lambda: analyze(rows, KINDS, PLAN, design=THIRDS),
            "two_primaries": lambda: analyze(
                rows,
                KINDS,
                AnalysisPlan(primary=("revenue", "converted"), guardrails=[LATENCY_REL]),
                design=THIRDS,
            ),
            "no_plan": lambda: analyze(rows, KINDS, None, design=THIRDS),
        }
    )


@call(
    "roles.guardrail_each_kind",
    "a guardrail of each kind with a relative and an absolute margin, both directions",
)
def _roles_guardrail_each_kind() -> Any:
    down = {
        "revenue": MetricSpec(name="revenue", type="mean", preferred_direction="decrease"),
        "converted": MetricSpec(
            name="converted", type="conversion", preferred_direction="decrease"
        ),
        "orders_per_visit": MetricSpec(
            name="orders_per_visit",
            type="ratio",
            numerator="orders",
            denominator="visits",
            preferred_direction="decrease",
        ),
    }
    up = {"revenue": REVENUE, "converted": CONVERTED, "orders_per_visit": PER_VISIT}
    margins = {"revenue": 0.5, "converted": 0.05, "orders_per_visit": 0.05}
    cases: dict[str, Callable[[], Any]] = {}
    for name in up:
        for direction, specs in (("increase", up), ("decrease", down)):
            for scale, entry in (
                ("relative", ExperimentMetric(metric=name, margin=0.05)),
                ("absolute", ExperimentMetric(metric=name, margin_abs=margins[name])),
            ):
                cases[f"{name}:{direction}:{scale}"] = lambda s=specs[name], e=entry: analyze(
                    people(), [SESSIONS, s], AnalysisPlan(primary="sessions", guardrails=[e])
                )
    return each(cases)


@call("roles.quantile", "a quantile metric as primary, as secondary and as guardrail")
def _roles_quantile() -> Any:
    directed = MetricSpec(
        name="revenue_p50",
        type="quantile",
        value_column="revenue",
        quantile=0.5,
        preferred_direction="increase",
    )
    return each(
        {
            "primary": lambda: analyze(
                people(), [MEDIAN, SESSIONS], AnalysisPlan(primary="revenue_p50")
            ),
            "secondary": lambda: analyze(
                people(), [MEDIAN, SESSIONS], AnalysisPlan(primary="sessions")
            ),
            "guardrail_relative": lambda: analyze(
                people(),
                [directed, SESSIONS],
                AnalysisPlan(
                    primary="sessions",
                    guardrails=[ExperimentMetric(metric="revenue_p50", margin=0.05)],
                ),
            ),
            "guardrail_absolute": lambda: analyze(
                people(),
                [directed, SESSIONS],
                AnalysisPlan(
                    primary="sessions",
                    guardrails=[ExperimentMetric(metric="revenue_p50", margin_abs=0.5)],
                ),
            ),
        }
    )


@call(
    "roles.secondaries_forms",
    "secondaries omitted, named in full, named as bindings, and an explicit empty list",
)
def _roles_secondaries_forms() -> Any:
    return each(
        {
            "omitted": lambda: analyze(people(), THREE, AnalysisPlan(primary="revenue")),
            "named": lambda: analyze(
                people(),
                THREE,
                AnalysisPlan(primary="revenue", secondaries=["sessions", "latency"]),
            ),
            "bindings": lambda: analyze(
                people(),
                THREE,
                AnalysisPlan(
                    primary="revenue",
                    secondaries=[ExperimentMetric(metric="sessions"), "latency"],
                ),
            ),
            "reordered": lambda: analyze(
                people(),
                THREE,
                AnalysisPlan(primary="revenue", secondaries=["latency", "sessions"]),
            ),
            "only_secondaries": lambda: analyze(
                people(), THREE, AnalysisPlan(secondaries=["revenue", "sessions", "latency"])
            ),
            "no_secondary_left": lambda: analyze(
                people(),
                [REVENUE, LATENCY],
                AnalysisPlan(primary="revenue", guardrails=[LATENCY_REL]),
            ),
        }
    )


# --------------------------------------------------------------------------------------
# Levels: alpha, q, the alternative, and how other settings divide them.
# --------------------------------------------------------------------------------------


def plan_of(**fields: Any) -> Any:
    """An ``AnalysisPlan`` built inside the call, so a refused declaration is recorded."""
    return AnalysisPlan(**fields)


@call(
    "level.alpha_values",
    "alpha: default, typical, both ends of (0, 1), just outside each end, and wrong types",
)
def _level_alpha_values() -> Any:
    values: dict[str, Any] = {
        "default": None,
        "0p01": 0.01,
        "0p2": 0.2,
        "1e-12": 1e-12,
        "smallest": 5e-324,
        "0p999999": 0.999999,
        "below_one": float(np.nextafter(1.0, 0.0)),
        "zero": 0.0,
        "one": 1.0,
        "negative": -0.05,
        "above_one": 1.5,
        "nan": float("nan"),
        "inf": float("inf"),
        "text": "0.05",
        "none": "none",
        "bool": True,
    }

    def one(value: Any, *, guardrail: bool) -> Any:
        fields: dict[str, Any] = {"primary": "revenue"}
        if guardrail:
            fields["guardrails"] = [LATENCY_REL]
        if value == "none":
            fields["alpha"] = None
        elif value is not None:
            fields["alpha"] = value
        return analyze(people(), THREE, plan_of(**fields))

    # A guardrail is one-sided, so it masks alpha at and above 0.5: each value also acts alone.
    return each(
        {
            f"{form}:{name}": lambda value=value, guardrail=guardrail: one(
                value, guardrail=guardrail
            )
            for name, value in values.items()
            for form, guardrail in (("alone", False), ("with_guardrail", True))
        }
    )


@call(
    "level.alpha_alone_and_divided",
    "the same alpha acting alone, divided over two primaries, over two arms, and over both",
)
def _level_alpha_divided() -> Any:
    two = people()
    three = people(900, arms=("control", "t1", "t2"), shifts=SHIFT3)
    return each(
        {
            f"{tag(alpha)}:{name}": lambda rows=rows, design=design, primary=primary, alpha=alpha: (
                analyze(
                    rows,
                    THREE,
                    AnalysisPlan(alpha=alpha, primary=primary, guardrails=[LATENCY_REL]),
                    design=design,
                )
            )
            for alpha in (0.05, 0.02)
            for name, rows, design, primary in (
                ("alone", two, HALF, "revenue"),
                ("two_primaries", two, HALF, ("revenue", "sessions")),
                ("two_arms", three, THIRDS, "revenue"),
                ("two_primaries_two_arms", three, THIRDS, ("revenue", "sessions")),
            )
        }
    )


@call(
    "level.q_values",
    "q: default, typical, both ends of (0, 1), just outside each end, and wrong types",
)
def _level_q_values() -> Any:
    values: dict[str, Any] = {
        "default": None,
        "0p05": 0.05,
        "0p01": 0.01,
        "0p5": 0.5,
        "1e-12": 1e-12,
        "1e-300": 1e-300,
        "smallest": 5e-324,
        "0p999999": 0.999999,
        "below_one": float(np.nextafter(1.0, 0.0)),
        "zero": 0.0,
        "one": 1.0,
        "negative": -0.1,
        "above_one": 2.0,
        "nan": float("nan"),
        "text": "0.1",
    }

    def one(value: Any) -> Any:
        fields: dict[str, Any] = {"primary": "revenue"}
        if value is not None:
            fields["q"] = value
        return analyze(people(), KINDS, plan_of(**fields))

    return each({name: lambda value=value: one(value) for name, value in values.items()})


@call(
    "level.q_alone_and_shared",
    "q acting on one secondary alone, on four, and on four over two arms",
)
def _level_q_shared() -> Any:
    three = people(900, arms=("control", "t1", "t2"), shifts=SHIFT3)
    return each(
        {
            f"{tag(q)}:{name}": lambda rows=rows, design=design, metrics=metrics, q=q: analyze(
                rows, metrics, AnalysisPlan(primary="revenue", q=q), design=design
            )
            for q in (0.1, 0.02)
            for name, rows, design, metrics in (
                ("alone", people(), HALF, [REVENUE, SESSIONS]),
                ("four", people(), HALF, KINDS),
                ("four_two_arms", three, THIRDS, KINDS),
            )
        }
    )


@call(
    "level.alternative_values",
    "alternative: two-sided, greater, less; primaries with and without a declared direction",
)
def _level_alternative() -> Any:
    undirected = MetricSpec(name="revenue", type="mean")
    neutral = MetricSpec(name="revenue", type="mean", preferred_direction="neutral")
    down = MetricSpec(name="revenue", type="mean", preferred_direction="decrease")
    cases: dict[str, Callable[[], Any]] = {}
    for alternative in ("two-sided", "greater", "less", "both", None):
        for name, spec in (
            ("increase", REVENUE),
            ("decrease", down),
            ("undeclared", undirected),
            ("neutral", neutral),
        ):
            cases[f"{alternative}:{name}"] = lambda alternative=alternative, spec=spec: analyze(
                people(),
                [spec, SESSIONS, LATENCY, CONVERTED],
                plan_of(
                    primary="revenue",
                    guardrails=[LATENCY_REL],
                    **({} if alternative is None else {"alternative": alternative}),
                ),
            )
    return each(cases)


@call(
    "level.one_sided_alpha_threshold",
    "a one-sided plan refuses alpha at or above 0.5: 0.49, 0.5 and 0.6, and two-sided at 0.6",
)
def _level_one_sided_alpha() -> Any:
    return each(
        {
            f"{alternative}:{tag(alpha)}": lambda alternative=alternative, alpha=alpha: analyze(
                people(),
                THREE,
                AnalysisPlan(
                    alpha=alpha,
                    alternative=alternative,
                    primary="revenue",
                    guardrails=[LATENCY_REL],
                ),
            )
            for alternative, alpha in (
                ("greater", 0.49),
                ("greater", 0.4999999999),
                ("greater", 0.5),
                ("greater", 0.6),
                ("two-sided", 0.5),
                ("two-sided", 0.6),
            )
        }
    )


# --------------------------------------------------------------------------------------
# Guardrail margins.
# --------------------------------------------------------------------------------------


def guarded(entry: Callable[[], Any], rows: list[dict[str, Any]] | None = None) -> Any:
    """Revenue as primary and latency (lower is better) as the guardrail under one margin."""
    return analyze(
        people() if rows is None else rows,
        THREE,
        plan_of(primary="revenue", guardrails=[entry()]),
    )


@call(
    "margin.relative_values",
    "margin: typical, tiny, near and beyond 1, and zero, negative, non-finite and wrong types",
)
def _margin_relative() -> Any:
    values: dict[str, Any] = {
        "0p05": 0.05,
        "0p01": 0.01,
        "0p004": 0.004,
        "1e-12": 1e-12,
        "smallest": 5e-324,
        "0p5": 0.5,
        "0p999": 0.999,
        "1p0": 1.0,
        "1p5": 1.5,
        "1e308": 1e308,
        "zero": 0.0,
        "negative": -0.05,
        "inf": float("inf"),
        "nan": float("nan"),
        "text": "0.05",
    }
    return each(
        {
            name: lambda value=value: guarded(
                lambda: ExperimentMetric(metric="latency", margin=value)
            )
            for name, value in values.items()
        }
    )


@call(
    "margin.relative_increase_values",
    "a relative margin on a higher-is-better guardrail: the null reaches -1 at margin 1",
)
def _margin_relative_increase() -> Any:
    return each(
        {
            tag(value): lambda value=value: analyze(
                people(),
                [SESSIONS, REVENUE],
                plan_of(
                    primary="sessions",
                    guardrails=[ExperimentMetric(metric="revenue", margin=value)],
                ),
            )
            for value in (0.05, 0.5, 0.999, float(np.nextafter(1.0, 0.0)), 1.0, 1.5)
        }
    )


@call(
    "margin.absolute_values",
    "margin_abs: typical, tiny, huge, and zero, negative, non-finite and wrong types",
)
def _margin_absolute() -> Any:
    values: dict[str, Any] = {
        "2p0": 2.0,
        "1p0": 1.0,
        "0p5": 0.5,
        "1e-12": 1e-12,
        "smallest": 5e-324,
        "1e6": 1e6,
        "1e308": 1e308,
        "zero": 0.0,
        "negative": -1.0,
        "inf": float("inf"),
        "nan": float("nan"),
        "text": "2.0",
    }
    return each(
        {
            name: lambda value=value: guarded(
                lambda: ExperimentMetric(metric="latency", margin_abs=value)
            )
            for name, value in values.items()
        }
    )


@call(
    "margin.certification_threshold",
    "a guardrail certified or not as the margin crosses the interval's adverse bound",
)
def _margin_threshold() -> Any:
    # The latency interval's upper bounds at the one-sided level are read from the first two
    # sub-results; the margins on each side of them are fixed literals.
    return each(
        {
            f"{scale}:{tag(value)}": lambda scale=scale, value=value: guarded(
                lambda: ExperimentMetric(metric="latency", **{scale: value})
            )
            for scale, value in (
                ("margin", 0.0089),
                ("margin", 0.0090),
                ("margin", 0.0091),
                ("margin", 0.0092),
                ("margin_abs", 0.92),
                ("margin_abs", 0.93),
                ("margin_abs", 0.94),
                ("margin_abs", 0.95),
            )
        }
    )


@call(
    "margin.both_and_neither",
    "both margins on one binding, no margin, and a margin on a primary or secondary binding",
)
def _margin_both_neither() -> Any:
    return each(
        {
            "both": lambda: guarded(
                lambda: ExperimentMetric(metric="latency", margin=0.05, margin_abs=2.0)
            ),
            "neither_name": lambda: guarded(lambda: "latency"),
            "neither_binding": lambda: guarded(lambda: ExperimentMetric(metric="latency")),
            "primary_margin": lambda: analyze(
                people(),
                THREE,
                plan_of(primary=ExperimentMetric(metric="revenue", margin=0.02)),
            ),
            "primary_margin_abs": lambda: analyze(
                people(),
                THREE,
                plan_of(primary=ExperimentMetric(metric="revenue", margin_abs=0.2)),
            ),
            "secondary_margin": lambda: analyze(
                people(),
                THREE,
                plan_of(
                    primary="revenue",
                    secondaries=[ExperimentMetric(metric="latency", margin=0.05), "sessions"],
                ),
            ),
            "secondary_margin_abs": lambda: analyze(
                people(),
                THREE,
                plan_of(
                    primary="revenue",
                    secondaries=[ExperimentMetric(metric="latency", margin_abs=2.0), "sessions"],
                ),
            ),
        }
    )


@call(
    "margin.guardrail_direction",
    "a guardrail needs an explicit non-neutral direction: undeclared, neutral, increase, decrease",
)
def _margin_direction() -> Any:
    specs = {
        "undeclared": MetricSpec(name="latency", type="mean"),
        "neutral": MetricSpec(name="latency", type="mean", preferred_direction="neutral"),
        "increase": MetricSpec(name="latency", type="mean", preferred_direction="increase"),
        "decrease": LATENCY,
    }
    return each(
        {
            f"{name}:{scale}": lambda spec=spec, scale=scale, value=value: analyze(
                people(),
                [REVENUE, spec],
                plan_of(
                    primary="revenue",
                    guardrails=[ExperimentMetric(metric="latency", **{scale: value})],
                ),
            )
            for name, spec in specs.items()
            for scale, value in (("margin", 0.05), ("margin_abs", 2.0))
        }
    )


@call(
    "margin.plan_alternative_ignored",
    "a guardrail's tail follows its margin and direction, not the plan's alternative",
)
def _margin_alternative() -> Any:
    return each(
        {
            alternative: lambda alternative=alternative: analyze(
                people(),
                THREE,
                AnalysisPlan(primary="revenue", guardrails=[LATENCY_REL], alternative=alternative),
            )
            for alternative in ("two-sided", "greater")
        }
    )


# --------------------------------------------------------------------------------------
# The program verdict: every status and reason code the evaluator can give.
# --------------------------------------------------------------------------------------

QUIET = {"treatment": {}}
ADVERSE = {"treatment": {"revenue": -0.8, "latency": 3.0}}
MIXED = {"treatment": {"revenue": 0.8, "sessions": 0.25, "converted": 0.02}}


def lopsided(n: int = 600, shifts: Mapping[str, Mapping[str, float]] | None = None) -> Any:
    """Units declared 50/50 but observed one treatment unit in every four."""
    return people(n, arms=("treatment", "control", "control", "control"), shifts=shifts)


@call(
    "verdict.program_statuses",
    "the program verdict: pass, each block reason, and each reason it is not evaluated",
)
def _verdict_statuses() -> Any:
    undirected = MetricSpec(name="revenue", type="mean")
    skipped = MetricSpec(
        name="revenue", type="mean", missing="skip", preferred_direction="increase"
    )
    late = MetricSpec(name="latency", type="mean", missing="skip", preferred_direction="decrease")

    def blank(rows: list[dict[str, Any]], column: str, arm: str) -> list[dict[str, Any]]:
        return [{**row, column: None if row["arm"] == arm else row[column]} for row in rows]

    flat = [{**row, "revenue": 10.0} for row in people()]
    return each(
        {
            "pass": lambda: analyze(people(), THREE, PLAN),
            "primary_not_rejected": lambda: analyze(people(shifts=QUIET), THREE, PLAN),
            "primary_adverse": lambda: analyze(people(shifts=ADVERSE), THREE, PLAN),
            "primary_adverse_and_guardrail": lambda: analyze(
                people(shifts=ADVERSE),
                THREE,
                AnalysisPlan(primary=("revenue", "sessions"), guardrails=[LATENCY_REL]),
            ),
            "guardrail_not_certified": lambda: analyze(
                people(),
                THREE,
                AnalysisPlan(
                    primary="revenue", guardrails=[ExperimentMetric(metric="latency", margin=0.004)]
                ),
            ),
            "guardrail_adverse": lambda: analyze(
                people(shifts={"treatment": {"revenue": 0.8, "latency": 9.0}}), THREE, PLAN
            ),
            "direction_unspecified": lambda: analyze(
                people(), [undirected, SESSIONS, LATENCY], PLAN
            ),
            "direction_unspecified_not_rejected": lambda: analyze(
                people(shifts=QUIET), [undirected, SESSIONS, LATENCY], PLAN
            ),
            "no_primary": lambda: analyze(people(), THREE, AnalysisPlan(guardrails=[LATENCY_REL])),
            "no_primary_integrity_undeclared": lambda: analyze(
                people(), THREE, AnalysisPlan(guardrails=[LATENCY_REL]), control="control"
            ),
            "no_plan": lambda: analyze(people(), THREE, None),
            "primary_values_missing": lambda: analyze(
                blank(people(), "revenue", "treatment"), [skipped, SESSIONS, LATENCY], PLAN
            ),
            "primary_zero_variance": lambda: analyze(flat, THREE, PLAN),
            "guardrail_values_missing": lambda: analyze(
                blank(people(), "latency", "treatment"), [REVENUE, SESSIONS, late], PLAN
            ),
            "guardrail_control_missing": lambda: analyze(
                blank(people(), "latency", "control"), [REVENUE, SESSIONS, late], PLAN
            ),
            "integrity_undeclared": lambda: analyze(people(), THREE, PLAN, control="control"),
            "integrity_failed": lambda: analyze(lopsided(), THREE, PLAN),
            "integrity_failed_and_not_rejected": lambda: analyze(
                lopsided(shifts=QUIET), THREE, PLAN
            ),
        }
    )


@call(
    "verdict.multi_arm",
    "two treatment arms: one arm favourable and one not; a guardrail failing on one arm",
)
def _verdict_multi_arm() -> Any:
    both = {"t1": {"revenue": 0.8}, "t2": {"revenue": 0.9}}
    split = {"t1": {"revenue": 0.8}, "t2": {"revenue": -0.9}}
    harmed = {"t1": {"revenue": 0.8}, "t2": {"revenue": 0.9, "latency": 9.0}}
    return each(
        {
            name: lambda shifts=shifts: analyze(
                people(900, arms=("control", "t1", "t2"), shifts=shifts), THREE, PLAN, design=THIRDS
            )
            for name, shifts in (
                ("both_favourable", both),
                ("one_adverse", split),
                ("guardrail_one_arm", harmed),
            )
        }
    )


@call(
    "verdict.unenrolled_arm",
    "an allocated arm with no enrolled unit: its rows stay unavailable, outside every family",
)
def _verdict_unenrolled_arm() -> Any:
    rows = [
        row
        for row in people(900, arms=("control", "t1", "t2"), shifts=SHIFT3)
        if row["arm"] != "t2"
    ]
    return each(
        {
            "declared": lambda: analyze(rows, KINDS, PLAN, design=THIRDS),
            "control_only": lambda: analyze(
                [row for row in rows if row["arm"] == "control"], KINDS, PLAN, design=THIRDS
            ),
            "no_control": lambda: analyze(
                [row for row in rows if row["arm"] == "t1"], KINDS, PLAN, design=THIRDS
            ),
        }
    )


# --------------------------------------------------------------------------------------
# The secondary family: Benjamini-Hochberg selection and the selected rows' intervals.
# --------------------------------------------------------------------------------------


def named(count: int, column: str = "sessions") -> list[Any]:
    """``count`` mean metrics over shifted copies of one column, plus revenue as the primary."""
    return [REVENUE] + [
        MetricSpec(name=f"m{index}", type="mean", value_column=f"m{index}")
        for index in range(count)
    ]


def graded(effects: Sequence[float], n: int = 600, seed: int = 1) -> list[dict[str, Any]]:
    """Units with one column per effect: ``m<i>`` is noise plus ``effects[i]`` under treatment."""
    rows = people(n, seed=seed)
    for index, row in enumerate(rows):
        for k, effect in enumerate(effects):
            noise = jitter(seed, index, 20 + k)
            row[f"m{k}"] = round(
                3.0 + 2.0 * noise + (effect if row["arm"] == "treatment" else 0.0), 4
            )
    return rows


@call(
    "family.selection_patterns",
    "BH over the secondaries: none, one, some and all selected; the selected rows' FCR level",
)
def _family_patterns() -> Any:
    patterns = {
        "none": (0.0, 0.0, 0.0, 0.0, 0.0),
        "one_of_five": (0.5, 0.0, 0.0, 0.0, 0.0),
        "two_of_five": (0.5, 0.3, 0.0, 0.0, 0.0),
        "four_of_five": (0.5, 0.4, 0.3, 0.25, 0.0),
        "all": (0.5, 0.5, 0.5, 0.5, 0.5),
        "one_of_one": (0.5,),
        "one_of_ten": (0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    }
    return each(
        {
            name: lambda effects=effects: analyze(
                graded(effects), named(len(effects)), AnalysisPlan(primary="revenue")
            )
            for name, effects in patterns.items()
        }
    )


@call(
    "family.cap_at_nominal_alpha",
    "the FCR level min(q*R/m, alpha): q above alpha caps selected intervals at the nominal level",
)
def _family_cap() -> Any:
    effects = (0.5, 0.4, 0.3, 0.0)
    return each(
        {
            f"alpha={tag(alpha)}:q={tag(q)}": lambda alpha=alpha, q=q: analyze(
                graded(effects),
                named(len(effects)),
                AnalysisPlan(primary="revenue", alpha=alpha, q=q),
            )
            for alpha, q in (
                (0.05, 0.05),
                (0.05, 0.1),
                (0.05, 0.5),
                (0.01, 0.1),
                (0.2, 0.1),
                (0.05, 0.02),
            )
        }
    )


@call(
    "family.selected_not_significant",
    "selection is not significance: a row selected at q whose nominal interval covers its null",
)
def _family_selected_not_significant() -> Any:
    return analyze(graded((0.5, 0.5, 0.5, 0.115)), named(4), AnalysisPlan(primary="revenue", q=0.5))


@call(
    "family.ties",
    "equal p-values at the step-up boundary are selected together; identical metrics share one",
)
def _family_ties() -> Any:
    rows = graded((0.21, 0.0, 0.0))
    twins = [REVENUE] + [
        MetricSpec(name=name, type="mean", value_column=column)
        for name, column in (("a", "m0"), ("b", "m0"), ("c", "m1"), ("d", "m2"))
    ]
    return each(
        {
            f"q={tag(q)}": lambda q=q: analyze(rows, twins, AnalysisPlan(primary="revenue", q=q))
            for q in (0.02, 0.05, 0.1, 0.2)
        }
    )


@call(
    "family.one_sided",
    "a one-sided plan: secondaries tested on the plan's tail, selected rows keep an open side",
)
def _family_one_sided() -> Any:
    effects = (0.5, -0.5, 0.2, 0.0)
    return each(
        {
            alternative: lambda alternative=alternative: analyze(
                graded(effects),
                [MetricSpec(name="revenue", type="mean"), *named(4)[1:]],
                AnalysisPlan(primary="revenue", alternative=alternative),
            )
            for alternative in ("two-sided", "greater", "less")
        }
    )


@call(
    "family.members_without_evidence",
    "members that cannot be tested: counted non-rejections, and the failures that refuse a family",
)
def _family_unavailable() -> Any:
    base = graded((0.5, 0.3, 0.0))

    def edit(change: Callable[[dict[str, Any]], dict[str, Any]]) -> list[dict[str, Any]]:
        return [{**row, **change(row)} for row in base]

    treated = lambda row: row["arm"] == "treatment"  # noqa: E731
    skip = [
        REVENUE,
        MetricSpec(name="m0", type="mean"),
        MetricSpec(name="m1", type="mean", missing="skip"),
        MetricSpec(name="m2", type="mean"),
    ]
    return each(
        {
            "zero_variance_both_arms": lambda: analyze(
                edit(lambda row: {"m1": 3.0}), named(3), AnalysisPlan(primary="revenue")
            ),
            "zero_variance_one_arm": lambda: analyze(
                edit(lambda row: {"m1": 3.0 if treated(row) else row["m1"]}),
                named(3),
                AnalysisPlan(primary="revenue"),
            ),
            "constant_but_different": lambda: analyze(
                edit(lambda row: {"m1": 4.0 if treated(row) else 3.0}),
                named(3),
                AnalysisPlan(primary="revenue"),
            ),
            "negative_mean": lambda: analyze(
                edit(lambda row: {"m1": row["m1"] - 4.5}), named(3), AnalysisPlan(primary="revenue")
            ),
            "negative_control_mean": lambda: analyze(
                edit(lambda row: {"m1": row["m1"] - (0.0 if treated(row) else 8.0)}),
                named(3),
                AnalysisPlan(primary="revenue"),
            ),
            "zero_control_mean": lambda: analyze(
                edit(lambda row: {"m1": row["m1"] if treated(row) else 0.0}),
                named(3),
                AnalysisPlan(primary="revenue"),
            ),
            "values_missing_in_treatment": lambda: analyze(
                edit(lambda row: {"m1": None if treated(row) else row["m1"]}),
                skip,
                AnalysisPlan(primary="revenue"),
            ),
            "values_missing_in_control": lambda: analyze(
                edit(lambda row: {"m1": row["m1"] if treated(row) else None}),
                skip,
                AnalysisPlan(primary="revenue"),
            ),
            "one_value_in_treatment": lambda: analyze(
                [
                    {
                        **row,
                        "m1": row["m1"] if (not treated(row) or row["unit"] == "u00001") else None,
                    }
                    for row in base
                ],
                skip,
                AnalysisPlan(primary="revenue"),
            ),
            "at_q_near_one": lambda: analyze(
                edit(lambda row: {"m1": 3.0}),
                named(3),
                AnalysisPlan(primary="revenue", q=float(np.nextafter(1.0, 0.0))),
            ),
            "only_member": lambda: analyze(
                edit(lambda row: {"m1": 3.0}),
                [REVENUE, MetricSpec(name="m1", type="mean")],
                AnalysisPlan(primary="revenue"),
            ),
        }
    )


@call(
    "family.sensitivity_rows",
    "sensitivity methods add rows that are no family members and carry no family verdict",
)
def _family_sensitivity() -> Any:
    cuped = Method.cuped(covariates="revenue_pre")
    metrics = [
        MetricSpec(
            name="revenue",
            type="mean",
            preferred_direction="increase",
            sensitivity_methods=(cuped,),
        ),
        MetricSpec(name="sessions", type="mean", sensitivity_methods=(cuped,)),
        MetricSpec(
            name="latency",
            type="mean",
            decision_method=cuped,
            sensitivity_methods=(Method.unadjusted(),),
        ),
    ]
    return analyze(people(), metrics, AnalysisPlan(primary="revenue"))


# --------------------------------------------------------------------------------------
# Segmented views: AnalysisPlan.view_multiplicity and MultiplicitySpec.
# --------------------------------------------------------------------------------------

BY_COUNTRY = View.breakout((BreakoutIdentity("country", source=None),))
SPECS: dict[str, Callable[[], Any]] = {
    "default": lambda: None,
    "bh": lambda: MultiplicitySpec(correction="bh"),
    "bh_q0p01": lambda: MultiplicitySpec(correction="bh", q=0.01),
    "bh_q0p5": lambda: MultiplicitySpec(correction="bh", q=0.5),
    "bonferroni": lambda: MultiplicitySpec(correction="bonferroni"),
    "none": lambda: MultiplicitySpec(correction="none"),
}


def segmented(
    rows: list[dict[str, Any]],
    metrics: Any,
    plan: Callable[[], Any],
    *,
    views: Sequence[Any] = (BY_COUNTRY,),
    backend: str = "polars",
    options: Mapping[str, Any] | None = None,
    then: Callable[[Any, Any, Any], Any] | None = None,
    **binding: Any,
) -> Any:
    """A unit-summary frame read overall and by country."""
    bound: dict[str, Any] = {"shape": "summary", "unit": "unit", "group": "arm", **binding}
    bound.setdefault("design", HALF)
    experiment, reader = from_frame(
        as_frame(rows, backend), metrics=metrics, plan=plan(), breakouts=["country"], **bound
    )
    return read(experiment, reader, views=views, backend=backend, options=options, then=then)


def view_plan(spec: Callable[[], Any], **fields: Any) -> Any:
    plan: dict[str, Any] = {"primary": "revenue", "guardrails": [LATENCY_REL], **fields}
    chosen = spec()
    if chosen is not None:
        plan["view_multiplicity"] = chosen
    return AnalysisPlan(**plan)


@call(
    "view.breakout_corrections",
    "a breakout under each view correction: default BH, BH at q, Bonferroni and none",
)
def _view_breakout_corrections() -> Any:
    return each(
        {
            name: lambda spec=spec: segmented(people(), THREE, lambda: view_plan(spec))
            for name, spec in SPECS.items()
        }
    )


@call(
    "view.breakout_no_plan",
    "a breakout with no plan, and with a plan that declares no roles",
)
def _view_breakout_no_plan() -> Any:
    return each(
        {
            "no_plan": lambda: segmented(people(), THREE, lambda: None),
            "empty_plan": lambda: segmented(people(), THREE, lambda: AnalysisPlan()),
            "empty_plan_q": lambda: segmented(people(), THREE, lambda: AnalysisPlan(q=0.02)),
        }
    )


@call(
    "view.breakout_alpha_and_arms",
    "a Bonferroni breakout spends plan alpha over each metric's eligible arm and segment cells",
)
def _view_breakout_alpha() -> Any:
    three = people(900, arms=("control", "t1", "t2"), shifts=SHIFT3)
    cases: dict[str, Callable[[], Any]] = {}
    for name, spec in (("bonferroni", SPECS["bonferroni"]), ("bh", SPECS["bh"])):
        for alpha in (0.05, 0.2):
            cases[f"{name}:alpha={tag(alpha)}:two_arms"] = lambda spec=spec, alpha=alpha: segmented(
                three, THREE, lambda: view_plan(spec, alpha=alpha), design=THIRDS
            )
            cases[f"{name}:alpha={tag(alpha)}:two_primaries"] = lambda spec=spec, alpha=alpha: (
                segmented(
                    people(),
                    THREE,
                    lambda: view_plan(spec, alpha=alpha, primary=("revenue", "sessions")),
                )
            )
    return each(cases)


@call(
    "view.breakout_hypotheses",
    "segments use each metric's own hypothesis: a one-sided plan, relative and absolute margins",
)
def _view_breakout_hypotheses() -> Any:
    cases: dict[str, Callable[[], Any]] = {}
    for name, spec in SPECS.items():
        if name in ("bh_q0p01", "bh_q0p5"):
            continue
        cases[f"{name}:greater"] = lambda spec=spec: segmented(
            people(), THREE, lambda: view_plan(spec, alternative="greater")
        )
        cases[f"{name}:margin_abs"] = lambda spec=spec: segmented(
            people(), THREE, lambda: view_plan(spec, guardrails=[LATENCY_ABS])
        )
        cases[f"{name}:kinds"] = lambda spec=spec: segmented(
            people(),
            KINDS,
            lambda: view_plan(
                spec,
                guardrails=[
                    LATENCY_REL,
                    ExperimentMetric(metric="converted", margin_abs=0.05),
                ],
            ),
        )
    return each(cases)


def thin_segments() -> list[dict[str, Any]]:
    """Countries with a missing arm (FR, JP), one treated unit (IT) and under fifty an arm (ES)."""
    rows = people(600)
    extra = people(160, seed=5)
    for index, row in enumerate(extra):
        row["unit"] = f"x{index:04d}"
        treated = row["arm"] == "treatment"
        if index < 20:
            row["country"], row["arm"] = "FR", "control"
        elif index < 40:
            row["country"], row["arm"] = "JP", "treatment"
        elif index < 60:
            row["country"] = "IT"
            row["arm"] = "treatment" if index == 41 else "control"
        else:
            row["country"] = "ES"
        if treated != (row["arm"] == "treatment"):
            row["revenue"] = round(row["revenue"] + (0.8 if row["arm"] == "treatment" else -0.8), 4)
    return rows + extra


@call(
    "view.breakout_excluded_segments",
    "segments missing an arm or with one unit stay as rows outside the family; small ones are flagged",
)
def _view_breakout_excluded() -> Any:
    return each(
        {
            name: lambda spec=spec: segmented(
                thin_segments(),
                [REVENUE, LATENCY, CONVERTED],
                lambda: view_plan(spec),
                control="control",
                design=None,
            )
            for name, spec in SPECS.items()
            if name in ("default", "bonferroni", "none")
        }
    )


@call(
    "view.breakout_outcome_exclusions",
    "segments with zero variance or a non-positive mean stay counted as non-rejections",
)
def _view_breakout_outcome_exclusions() -> Any:
    def flat(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                **row,
                "sessions": 3.0 if row["country"] == "GB" else row["sessions"],
                "latency": row["latency"] - (120.0 if row["country"] == "DE" else 0.0),
            }
            for row in rows
        ]

    return each(
        {
            name: lambda spec=spec: segmented(
                flat(people()), THREE, lambda: view_plan(spec, guardrails=[])
            )
            for name, spec in SPECS.items()
            if name in ("default", "bonferroni", "none")
        }
    )


@call(
    "view.breakout_selected_metrics",
    "a breakout of selected metrics beside the complete overall decision",
)
def _view_breakout_selected() -> Any:
    experiment, reader = from_frame(
        as_frame(people()),
        shape="summary",
        unit="unit",
        group="arm",
        design=HALF,
        metrics=THREE,
        plan=PLAN,
        breakouts=["country"],
    )
    from increment.workflows import metrics as declared

    revenue = next(metric for metric in declared(experiment, reader) if metric.name == "revenue")
    view = View.breakout((BreakoutIdentity("country", source=None),), metrics=(revenue,))
    return read(experiment, reader, views=(view,))


def panel(n: int = 240, days: int = 4) -> list[dict[str, Any]]:
    """One row per unit per day after a staggered exposure; daily values add up per unit."""
    rows = []
    for i in range(n):
        arm = ("control", "treatment")[i % 2]
        start = dt.date(2025, 1, 1) + dt.timedelta(days=i % 3)
        for d in range(days):
            day = start + dt.timedelta(days=d)
            if day > dt.date(2025, 1, 6):
                continue
            rows.append(
                {
                    "unit": f"u{i:04d}",
                    "arm": arm,
                    "day": day,
                    "exposed": start,
                    "country": ("US", "GB")[(i // 2) % 2],
                    "revenue": round(
                        2.0 + jitter(3, i, d) + (0.4 if arm == "treatment" else 0.0), 3
                    ),
                    "sessions": round(1.0 + jitter(5, i, d), 3),
                    "latency": round(20.0 + 3.0 * jitter(4, i, d), 3),
                }
            )
    return rows


def paneled(
    plan: Callable[[], Any],
    views: Sequence[Any],
    *,
    metrics: Any = None,
    backend: str = "polars",
    options: Mapping[str, Any] | None = None,
) -> Any:
    experiment, reader = from_frame(
        as_frame(panel(), backend),
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        exposure_date="exposed",
        design=HALF,
        metrics=THREE if metrics is None else metrics,
        plan=plan(),
        breakouts=["country"],
    )
    return read(experiment, reader, views=views, backend=backend, options=options)


ASOF_BY_COUNTRY = View.asof(segment=(BreakoutIdentity("country", source=None),))


@call(
    "view.asof_corrections",
    "as-of views: uncorrected unless segmented, and each view correction on the segmented one",
)
def _view_asof() -> Any:
    cases: dict[str, Callable[[], Any]] = {
        "unsegmented:default": lambda: paneled(lambda: view_plan(SPECS["default"]), (View.asof(),)),
        "unsegmented:bh": lambda: paneled(lambda: view_plan(SPECS["bh"]), (View.asof(),)),
        "unsegmented:bonferroni": lambda: paneled(
            lambda: view_plan(SPECS["bonferroni"]), (View.asof(),)
        ),
    }
    for name in ("default", "bh", "bonferroni", "none"):
        cases[f"segmented:{name}"] = lambda name=name: paneled(
            lambda: view_plan(SPECS[name]), (ASOF_BY_COUNTRY,)
        )
    return each(cases)


@call(
    "view.daily_and_breakout_together",
    "daily, as-of and breakout views in one run: only the overall view decides the program",
)
def _view_daily() -> Any:
    return paneled(
        lambda: view_plan(SPECS["default"]),
        (View.daily(), View.asof(), View.breakout((BreakoutIdentity("country", source=None),))),
    )


@call(
    "view.multiplicity_spec_values",
    "MultiplicitySpec: each correction, q default, typical, ends, outside, and q without BH",
)
def _view_spec_values() -> Any:
    def spec(**fields: Any) -> Any:
        built = MultiplicitySpec(**fields)
        return {"spec": built, "plan": AnalysisPlan(primary="revenue", view_multiplicity=built)}

    cases: dict[str, Callable[[], Any]] = {
        "bh_default_q": lambda: spec(correction="bh"),
        "bh_q_none": lambda: spec(correction="bh", q=None),
        "bonferroni": lambda: spec(correction="bonferroni"),
        "none": lambda: spec(correction="none"),
        "bonferroni_q": lambda: spec(correction="bonferroni", q=0.1),
        "none_q": lambda: spec(correction="none", q=0.1),
        "e_bh": lambda: spec(correction="e_bh"),
        "unknown": lambda: spec(correction="holm"),
        "missing": lambda: spec(),
        "mapping": lambda: AnalysisPlan(primary="revenue", view_multiplicity={"correction": "bh"}),
        "mapping_q": lambda: AnalysisPlan(
            primary="revenue", view_multiplicity={"correction": "bonferroni", "q": 0.1}
        ),
        "text": lambda: AnalysisPlan(primary="revenue", view_multiplicity="bh"),
    }
    for name, q in (
        ("0p05", 0.05),
        ("1e-12", 1e-12),
        ("below_one", float(np.nextafter(1.0, 0.0))),
        ("zero", 0.0),
        ("one", 1.0),
        ("negative", -0.1),
        ("above_one", 1.5),
        ("nan", float("nan")),
    ):
        cases[f"bh_q_{name}"] = lambda q=q: spec(correction="bh", q=q)
    return each(cases)


@call(
    "view.breakout_q_values",
    "the breakout family's q: plan q by default, the spec's q when given, both ends of (0, 1)",
)
def _view_breakout_q() -> Any:
    cases: dict[str, Callable[[], Any]] = {
        "plan_q_0p02": lambda: segmented(
            people(), THREE, lambda: view_plan(SPECS["default"], q=0.02)
        ),
        "plan_q_0p02_spec_bh": lambda: segmented(
            people(), THREE, lambda: view_plan(SPECS["bh"], q=0.02)
        ),
    }
    for name, q in (
        ("1e-12", 1e-12),
        ("0p02", 0.02),
        ("below_one", float(np.nextafter(1.0, 0.0))),
        ("smallest", 5e-324),
    ):
        cases[f"spec_q_{name}"] = lambda q=q: segmented(
            people(), THREE, lambda: view_plan(lambda: MultiplicitySpec(correction="bh", q=q))
        )
    return each(cases)


# --------------------------------------------------------------------------------------
# Exploratory families over finished rows: estimators.select_exploratory_family and
# exploratory_family_exclusion.
# --------------------------------------------------------------------------------------


def row_record(row: Any) -> Any:
    """A returned row: its set fields and its own verdict."""
    recorded = norm(row)
    if not isinstance(recorded, dict):
        return recorded
    kept = {key: value for key, value in recorded.items() if value is not None}
    if hasattr(row, "stat_sig"):
        kept["$stat_sig"] = attempt(row.stat_sig)
    return kept


def finished(
    rows: list[dict[str, Any]],
    metrics: Any,
    plan: Any = None,
    *,
    views: Sequence[Any] = (),
    options: Mapping[str, Any] | None = None,
    **binding: Any,
) -> list[Any]:
    """The rows a run returns, whole-window first, then each extra view's."""
    bound: dict[str, Any] = {"shape": "summary", "unit": "unit", "group": "arm", **binding}
    if "design" not in bound and "control" not in bound:
        bound["design"] = HALF
    if views:
        bound.setdefault("breakouts", ["country"])
    experiment, reader = from_frame(as_frame(rows), metrics=metrics, plan=plan, **bound)
    with reader:
        if views:
            experiment = experiment.with_views(*views)
        result = run(experiment, reader, **dict(options or {}))
        out = list(result.readout(View.overall()) if views else result.readout())
        for view in views:
            out.extend(result.readout(view))
    return out


def explore(rows: Callable[[], Sequence[Any]], *, q: Any = 0.1) -> dict[str, Any]:
    """The family over ``rows()`` and, row by row, why a row would be left out."""
    out: dict[str, Any] = {}
    try:
        given = rows()
    except Exception as error:
        return {"rows": {"$raised": raised(error)}}
    out["exclusions"] = [
        attempt(lambda row=row: exploratory_family_exclusion(row)) for row in given
    ]
    out["family"] = attempt(
        lambda: [row_record(row) for row in select_exploratory_family(given, q=q)]
    )
    return out


UNCORRECTED = AnalysisPlan(view_multiplicity=MultiplicitySpec(correction="none"))


def loose(rows: list[dict[str, Any]], metrics: Any, **binding: Any) -> tuple[list[Any], list[Any]]:
    """Uncorrected rows of one dataset: whole-window (no plan), and by country (no correction).

    A frame plan turns every leftover metric into a corrected secondary, so the whole-window
    rows come from a run without a plan and the segment rows from one whose view is uncorrected.
    """
    whole = finished(rows, metrics, **binding)
    both = finished(rows, metrics, UNCORRECTED, views=(BY_COUNTRY,), **binding)
    return whole, both[len(whole) :]


@call(
    "explore.whole_window",
    "one BH family over uncorrected whole-window rows of every metric kind, at several q",
)
def _explore_whole_window() -> Any:
    rows = lambda: finished(people(), KINDS)  # noqa: E731
    return each(
        {
            f"q={tag(q)}": lambda q=q: explore(rows, q=q)
            for q in (0.1, 0.02, 0.5, 1.0, 1e-12, float(np.nextafter(1.0, 0.0)))
        }
    )


@call(
    "explore.q_outside",
    "q outside (0, 1]: zero, negative, above one, non-finite and wrong types",
)
def _explore_q_outside() -> Any:
    rows = lambda: finished(people(), THREE)  # noqa: E731
    values: dict[str, Any] = {
        "zero": 0.0,
        "negative": -0.1,
        "above_one": 1.0000001,
        "nan": float("nan"),
        "inf": float("inf"),
        "none": None,
        "text": "0.1",
        "smallest": 5e-324,
    }
    return each(
        {name: lambda value=value: explore(rows, q=value) for name, value in values.items()}
    )


@call(
    "explore.with_segments",
    "whole-window and segment rows as one family across metric, arm and segment",
)
def _explore_segments() -> Any:
    def both(rows: list[dict[str, Any]], metrics: Any, **binding: Any) -> list[Any]:
        whole, segments = loose(rows, metrics, **binding)
        return [*whole, *segments]

    three = people(900, arms=("control", "t1", "t2"), shifts=SHIFT3)
    return each(
        {
            "whole_and_segments": lambda: explore(lambda: both(people(), THREE)),
            "segments_only": lambda: explore(lambda: loose(people(), THREE)[1]),
            "segments_q0p01": lambda: explore(lambda: loose(people(), THREE)[1], q=0.01),
            "kinds": lambda: explore(lambda: both(people(), KINDS)),
            "two_arms": lambda: explore(lambda: both(three, THREE, design=THIRDS)),
            "reversed_order": lambda: explore(lambda: both(people(), THREE)[::-1]),
            "secondaries_with_uncorrected_segments": lambda: explore(
                lambda: finished(people(), THREE, UNCORRECTED, views=(BY_COUNTRY,))
            ),
            "empty": lambda: explore(lambda: []),
            "tuple_input": lambda: explore(lambda: tuple(finished(people(), THREE))),
        }
    )


@call(
    "explore.constructions",
    "rows by interval construction: Wald, exact binomial, delta conversion, clustered ratio, CUPED",
)
def _explore_constructions() -> Any:
    cuped = MetricSpec(
        name="revenue", type="mean", decision_method=Method.cuped(covariates="revenue_pre")
    )
    exact = MetricSpec(
        name="converted",
        type="conversion",
        decision_method=Method(name="unadjusted", conversion_inference="finite_sample"),
    )
    small = people(60, shifts={"treatment": {"converted": 0.3}})
    return each(
        {
            "cuped": lambda: explore(lambda: finished(people(), [cuped, SESSIONS])),
            "conversion_delta": lambda: explore(
                lambda: finished(people(), [CONVERTED, COMPLAINTS])
            ),
            "conversion_small": lambda: explore(lambda: finished(small, [CONVERTED, COMPLAINTS])),
            "conversion_finite_sample": lambda: explore(lambda: finished(small, [exact, SESSIONS])),
            "ratio": lambda: explore(lambda: finished(people(), [PER_VISIT, SESSIONS])),
            "clustered": lambda: explore(
                lambda: finished(
                    people(), [REVENUE, PER_VISIT, CONVERTED], cluster="cluster", control="control"
                )
            ),
            "quantile": lambda: explore(lambda: finished(people(), [MEDIAN, SESSIONS])),
            "quantile_alone": lambda: explore(lambda: finished(people(), [MEDIAN])),
        }
    )


@call(
    "explore.one_sided_and_margins",
    "one-sided rows keep their geometry; margin rows are selected against their own null",
)
def _explore_one_sided() -> Any:
    plain = [
        MetricSpec(name="revenue", type="mean"),
        SESSIONS,
        MetricSpec(name="latency", type="mean"),
        MetricSpec(name="converted", type="conversion"),
        MetricSpec(name="orders_per_visit", type="ratio", numerator="orders", denominator="visits"),
    ]
    every = tuple(spec.name for spec in plain)
    primaries = lambda alternative: finished(  # noqa: E731
        people(), plain, AnalysisPlan(primary=every, alternative=alternative)
    )
    guard = AnalysisPlan(
        primary=("revenue", "sessions"),
        guardrails=[LATENCY_REL, ExperimentMetric(metric="converted", margin_abs=0.05)],
    )
    guard_abs = AnalysisPlan(primary=("revenue", "sessions"), guardrails=[LATENCY_ABS])
    return each(
        {
            "greater": lambda: explore(lambda: primaries("greater")),
            "less": lambda: explore(lambda: primaries("less")),
            "two_sided_primaries": lambda: explore(lambda: primaries("two-sided")),
            "guardrail_margins": lambda: explore(
                lambda: finished(people(), [REVENUE, SESSIONS, LATENCY, CONVERTED], guard)
            ),
            "guardrail_margin_abs": lambda: explore(lambda: finished(people(), THREE, guard_abs)),
            "guardrail_not_certified": lambda: explore(
                lambda: finished(
                    people(shifts={"treatment": {"latency": 9.0}}),
                    THREE,
                    AnalysisPlan(primary=("revenue", "sessions"), guardrails=[LATENCY_REL]),
                )
            ),
        }
    )


@call(
    "explore.unavailable_rows",
    "rows without evidence: outcome exclusions stay in m, design exclusions come back unchanged",
)
def _explore_unavailable() -> Any:
    def edit(change: Callable[[dict[str, Any]], dict[str, Any]]) -> list[dict[str, Any]]:
        return [{**row, **change(row)} for row in people()]

    treated = lambda row: row["arm"] == "treatment"  # noqa: E731
    skip = MetricSpec(name="sessions", type="mean", missing="skip")
    return each(
        {
            "zero_variance": lambda: explore(
                lambda: finished(edit(lambda row: {"sessions": 3.0}), THREE)
            ),
            "negative_mean": lambda: explore(
                lambda: finished(edit(lambda row: {"sessions": row["sessions"] - 4.5}), THREE)
            ),
            "negative_mean_strong": lambda: explore(
                lambda: finished(
                    edit(
                        lambda row: {"sessions": row["sessions"] - (5.0 if treated(row) else 4.5)}
                    ),
                    THREE,
                )
            ),
            "values_missing": lambda: explore(
                lambda: finished(
                    edit(lambda row: {"sessions": None if treated(row) else row["sessions"]}),
                    [REVENUE, skip, LATENCY],
                )
            ),
            "thin_segments": lambda: explore(
                lambda: [
                    row
                    for part in loose(thin_segments(), [REVENUE, CONVERTED], control="control")
                    for row in part
                ]
            ),
            "only_design_excluded": lambda: explore(
                lambda: [
                    row
                    for row in loose(thin_segments(), [REVENUE], control="control")[1]
                    if getattr(row, "excluded", None) is not None
                ]
            ),
        }
    )


@call(
    "explore.refused_rows",
    "rows the family refuses: corrected, sensitivity, sequential, day-axis, and other objects",
)
def _explore_refused() -> Any:
    cuped = Method.cuped(covariates="revenue_pre")
    sensitive = MetricSpec(name="revenue", type="mean", sensitivity_methods=(cuped,))

    def daily() -> list[Any]:
        experiment, reader = from_frame(
            as_frame(panel()),
            shape="panel",
            unit="unit",
            group="arm",
            date="day",
            exposure_date="exposed",
            design=HALF,
            metrics=THREE,
        )
        with reader:
            experiment = experiment.with_views(View.daily())
            result = run(experiment, reader)
            return [*result.readout(View.overall()), *list(result.readout(View.daily()))[:2]]

    def sequential() -> list[Any]:
        experiment, reader = from_frame(
            guide_frame(),
            shape="summary",
            unit="user_id",
            group="variant",
            design=HALF,
            metrics=GUIDE_METRICS,
            plan=AnalysisPlan(
                primary=("sessions", "signups"), inference=InferenceSpec(kind="asymptotic_mean")
            ),
            exposure_date="enrolled_on",
        )
        with reader:
            return list(run(experiment, reader).readout())

    return each(
        {
            "already_corrected": lambda: explore(
                lambda: finished(people(), THREE, AnalysisPlan(primary="revenue"))
            ),
            "corrected_twice": lambda: explore(
                lambda: select_exploratory_family(finished(people(), THREE), q=0.1)
            ),
            "breakout_bh_rows": lambda: explore(
                lambda: finished(people(), THREE, None, views=(BY_COUNTRY,))
            ),
            "sensitivity": lambda: explore(lambda: finished(people(), [sensitive, SESSIONS])),
            "sequential": lambda: explore(sequential),
            "day_axis": lambda: explore(daily),
            "not_rows": lambda: explore(lambda: [{"metric": "revenue"}, None, 3]),
            "mixed_hazards": lambda: explore(
                lambda: [
                    *finished(people(), THREE, AnalysisPlan(primary="revenue")),
                    *finished(people(), [sensitive]),
                    None,
                ]
            ),
            "not_a_sequence": lambda: attempt(lambda: select_exploratory_family(None, q=0.1)),
            "exclusion_of_none": lambda: attempt(lambda: exploratory_family_exclusion(None)),
        }
    )


@call(
    "explore.matches_breakout_view",
    "the family over uncorrected rows beside the breakout view's own BH family at the same q",
)
def _explore_matches_view() -> Any:
    def view_rows(q: float) -> list[Any]:
        plan = AnalysisPlan(view_multiplicity=MultiplicitySpec(correction="bh", q=q))
        return [row_record(row) for row in finished(people(), THREE, plan, views=(BY_COUNTRY,))[3:]]

    def family_rows(q: float) -> list[Any]:
        return [
            row_record(row) for row in select_exploratory_family(loose(people(), THREE)[1], q=q)
        ]

    def keyed(rows: list[Any]) -> dict[str, Any]:
        return {
            f"{row['metric']}/{row['group_id']}/{row['dimension_value']}": row
            for row in sorted(rows, key=lambda row: (row["metric"], row["dimension_value"]))
        }

    def same(q: float) -> dict[str, Any]:
        view, family = keyed(view_rows(q)), keyed(family_rows(q))
        fields = ("discovery", "family_size", "family_threshold", "family_q")
        return {
            "view": view,
            "family": family,
            # The intervals agree to rounding only; both sides are recorded above.
            "same_decisions": {
                name: all(view[name].get(field) == family[name].get(field) for field in fields)
                for name in view
            },
        }

    return each({f"q={tag(q)}": lambda q=q: same(q) for q in (0.1, 0.01)})


# --------------------------------------------------------------------------------------
# Selection primitives named as public by docs/reference/validation-evidence.md.
# --------------------------------------------------------------------------------------


@call(
    "select.bh",
    "bh_select: the documented boundary case, ties, empty input, and inputs it refuses",
)
def _select_bh() -> Any:
    documented = [0.01, 0.5, 0.01, 0.01, 0.2]
    cases: dict[str, Callable[[], Any]] = {
        "documented_boundary": lambda: bh_select(documented, 0.25),
        "documented_above": lambda: bh_select(documented, 0.2500001),
        "none_selected": lambda: bh_select([0.5, 0.6, 0.7], 0.1),
        "all_selected": lambda: bh_select([0.001, 0.002, 0.003], 0.1),
        "ties": lambda: bh_select([0.02, 0.02, 0.02, 0.9], 0.04),
        "ties_below": lambda: bh_select([0.02, 0.02, 0.02, 0.9], 0.0266),
        "ties_above": lambda: bh_select([0.02, 0.02, 0.02, 0.9], 0.0267),
        "step_up": lambda: bh_select([0.04, 0.03, 0.02, 0.01], 0.04),
        "zeros_and_ones": lambda: bh_select([0.0, 1.0, 0.0, 1.0], 0.05),
        "all_ones_q_one": lambda: bh_select([1.0, 1.0], 1.0),
        "single": lambda: bh_select([0.05], 0.05),
        "single_above": lambda: bh_select([0.0500001], 0.05),
        "empty": lambda: bh_select([], 0.1),
        "tuple": lambda: bh_select((0.01, 0.2), 0.1),
        "array": lambda: bh_select(np.array([0.01, 0.2]), 0.1),
        "q_one": lambda: bh_select([0.3, 0.9], 1.0),
        "q_tiny": lambda: bh_select([0.0, 1e-300], 1e-300),
        "q_underflow": lambda: bh_select([0.0, 0.5, 0.5], 5e-324),
        "q_zero": lambda: bh_select([0.01], 0.0),
        "q_above_one": lambda: bh_select([0.01], 1.5),
        "q_negative": lambda: bh_select([0.01], -0.1),
        "q_nan": lambda: bh_select([0.01], float("nan")),
        "q_inf": lambda: bh_select([0.01], float("inf")),
        "q_text": lambda: bh_select([0.01], "0.1"),
        "p_negative": lambda: bh_select([0.01, -0.1], 0.1),
        "p_above_one": lambda: bh_select([0.01, 1.1], 0.1),
        "p_nan": lambda: bh_select([float("nan")], 0.1),
        "p_none": lambda: bh_select([0.01, None], 0.1),
        "many": lambda: bh_select([jitter(11, index) ** 3 for index in range(200)], 0.1),
        "permuted": lambda: bh_select([0.2, 0.01, 0.5, 0.01, 0.01], 0.25),
    }
    return each(cases)


@call(
    "select.bh_with_nonrejections",
    "bh_select_with_nonrejections: None counts in m and is never selected, even at q = 1",
)
def _select_bh_nonrejections() -> Any:
    return each(
        {
            "mixed": lambda: bh_select_with_nonrejections([0.01, None, 0.02, None], 0.1),
            "all_none": lambda: bh_select_with_nonrejections([None, None], 1.0),
            "q_one": lambda: bh_select_with_nonrejections([1.0, None, 0.5], 1.0),
            "against_p_one": lambda: bh_select([1.0, 1.0, 0.5], 1.0),
            "counts_in_m": lambda: bh_select_with_nonrejections([0.03, None, None, None], 0.1),
            "without_them": lambda: bh_select_with_nonrejections([0.03], 0.1),
            "empty": lambda: bh_select_with_nonrejections([], 0.1),
            "p_invalid": lambda: bh_select_with_nonrejections([None, 1.5], 0.1),
            "q_zero": lambda: bh_select_with_nonrejections([None], 0.0),
        }
    )


@call(
    "select.e_bh",
    "e_bh_select on log e-values: exact rationals, floats, minus infinity, and refused inputs",
)
def _select_e_bh() -> Any:
    minus = float("-inf")
    return each(
        {
            "floats": lambda: e_bh_select([5.0, 1.0, 4.0, 0.0], 0.1),
            "fractions": lambda: e_bh_select(
                [Fraction(5), Fraction(1), Fraction(4), Fraction(0)], Fraction(1, 10)
            ),
            "float_q_against_fraction_q": lambda: [
                e_bh_select([3.0, 2.9957, 0.0], 0.1),
                e_bh_select([3.0, 2.9957, 0.0], Fraction(1, 10)),
            ],
            "abstentions": lambda: e_bh_select([5.0, minus, minus, 4.5], 0.1),
            "all_abstain": lambda: e_bh_select([minus, minus], 0.5),
            "none_selected": lambda: e_bh_select([1.0, 0.5, 0.2], 0.1),
            "all_selected": lambda: e_bh_select([9.0, 9.0, 9.0], 0.1),
            "plus_infinity": lambda: e_bh_select([float("inf"), 0.0], 0.05),
            "ints": lambda: e_bh_select([5, 1], 0.1),
            "single_at_threshold": lambda: [
                e_bh_select([value], 0.05) for value in (2.99, 2.9957, 2.9958, 3.0)
            ],
            "empty": lambda: e_bh_select([], 0.1),
            "q_one": lambda: e_bh_select([0.0, -1.0, 0.1], 1),
            "q_fraction_text": lambda: e_bh_select([5.0, 1.0], "1/10"),
            "q_zero": lambda: e_bh_select([5.0], 0),
            "q_above_one": lambda: e_bh_select([5.0], 1.5),
            "q_negative": lambda: e_bh_select([5.0], -0.1),
            "q_nan": lambda: e_bh_select([5.0], float("nan")),
            "q_text": lambda: e_bh_select([5.0], "a tenth"),
            "q_none": lambda: e_bh_select([5.0], None),
            "q_tiny": lambda: e_bh_select([800.0, 0.0], 1e-300),
            "q_underflow": lambda: e_bh_select([800.0, 0.0, 0.0], 5e-324),
            "value_nan": lambda: e_bh_select([float("nan")], 0.1),
            "value_bool": lambda: e_bh_select([True], 0.1),
            "value_text": lambda: e_bh_select(["5"], 0.1),
            "value_none": lambda: e_bh_select([None], 0.1),
            "thresholds": lambda: [
                log_e_threshold(level)
                for level in (0.05, Fraction(1, 20), 0.5, Fraction(1, 2), 1e-12, 0.999)
            ],
            "threshold_one": lambda: log_e_threshold(1),
            "threshold_zero": lambda: log_e_threshold(0),
        }
    )


# --------------------------------------------------------------------------------------
# State between calls: a results store, a decision log, replay and reopening.
# --------------------------------------------------------------------------------------

LOGGED_PLAN = AnalysisPlan(
    primary="revenue", guardrails=[ExperimentMetric(metric="latency", margin=0.05)]
)
SLOW = {"treatment": {"revenue": 0.35, "sessions": 0.3}}


def event_record(event: Any) -> dict[str, Any]:
    """A decision event without its clock and its per-run digest."""
    return {
        "experiment_id": event.experiment_id,
        "family_id": event.family_id,
        "registration_hash": event.registration_hash,
        "rule": event.rule,
        "threshold": event.threshold,
        "alpha_spent": event.alpha_spent,
        "references": [label(reference.identity.key) for reference in event.references],
        "pinned_runs": sorted({reference.run_id for reference in event.references}),
        "evidence_digest_prefix": event.evidence_digest[:7],
        "integrity_status": event.integrity_status,
        "outcome": event.outcome,
        "reason_codes": list(event.reason_codes),
        "plan_version": None if event.decision_plan is None else event.decision_plan.version,
        "timezone_aware": event.decided_at.tzinfo is not None,
    }


def line_record(line: str) -> dict[str, Any]:
    """One line of a decision log file without its clock and its per-run digest."""
    payload = json.loads(line)
    hidden = ("decided_at", "evidence_digest", "references")
    return {
        "keys": sorted(payload),
        "pinned": len(payload["references"]),
        "reference_keys": sorted(payload["references"][0]) if payload["references"] else [],
        **{key: value for key, value in payload.items() if key not in hidden},
    }


def decided(result: Any) -> dict[str, Any]:
    return {
        "program": result.decisions.program,
        "verdicts": verdicts(result),
        "families": families(result),
        "binding": binding_of(result),
    }


def bound(rows: list[dict[str, Any]], plan: Any = LOGGED_PLAN, **binding: Any) -> tuple[Any, Any]:
    options: dict[str, Any] = {
        "shape": "summary",
        "unit": "unit",
        "group": "arm",
        "design": HALF,
        "metrics": THREE,
        "experiment_id": "exp",
        **binding,
    }
    return from_frame(as_frame(rows), plan=plan, **options)


@call(
    "state.log_three_looks",
    "three logged runs on growing data in one store and log: block, pass, and one run past it",
)
def _state_three_looks() -> Any:
    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as directory:
        store = ParquetResultsStore(Path(directory) / "runs")
        path = Path(directory) / "decisions.jsonl"
        saved: dict[str, Any] = {}

        def open_run(experiment_id: str, run_id: str) -> Any:
            return store.open_run(experiment_id, saved[run_id].run.analysis_spec_hash, run_id)

        registration = None
        for step, size in enumerate((120, 400, 600), start=1):
            run_id = f"run-{step}"
            log = DecisionLog(path=path)  # reads what the earlier steps wrote
            carried = len(log.events)
            experiment, reader = bound(people(size, shifts=SLOW))
            registration = experiment.registration
            with reader:
                result = run(
                    experiment, reader, run_id=run_id, results_store=store, decision_log=log
                )
            saved[run_id] = result
            reread = DecisionLog(path=path)
            out[f"step{step}"] = {
                "carried_events": carried,
                "decided": attempt(lambda result=result: decided(result)),
                "events_after": [event_record(event) for event in reread.events],
                "lines_after": len(path.read_text().splitlines()),
                "replayed": attempt(
                    lambda reread=reread, registration=registration: [
                        decisions.program for decisions in reread.replay(open_run, registration)
                    ]
                ),
                "replay_equals_live": attempt(
                    lambda reread=reread, registration=registration, result=result: (
                        reread.replay(open_run, registration)[-1] == result.decisions
                    )
                ),
                "reopened_equal": attempt(
                    lambda run_id=run_id, registration=registration, result=result: (
                        lambda reopened: {
                            "cells": reopened.cells == result.cells,
                            "effects": reopened.effects == result.effects,
                            "decisions": reopened.decisions == result.decisions,
                            "live_rows": list(reopened.live_rows),
                            "readout": attempt(reopened.readout),
                        }
                    )(RunResult.from_handle(open_run("exp", run_id), registration=registration))
                ),
            }
        out["file"] = [line_record(line) for line in path.read_text().splitlines()]
        out["replay_all_with_plan"] = attempt(
            lambda: [
                decisions.program
                for decisions in DecisionLog(path=path).replay(
                    open_run, registration, compiled_decision_plan(*bound(people(120, shifts=SLOW)))
                )
            ]
        )
    return out


@call(
    "state.log_breakout_families",
    "logged family events of a run with a breakout: BH, Bonferroni at the plan alpha, and none",
)
def _state_breakout_events() -> Any:
    def one(spec: Callable[[], Any], alpha: float) -> Any:
        with tempfile.TemporaryDirectory() as directory:
            store = ParquetResultsStore(Path(directory) / "runs")
            log = DecisionLog(path=Path(directory) / "decisions.jsonl")
            experiment, reader = bound(people(), lambda_plan(spec, alpha), breakouts=["country"])
            experiment = experiment.with_views(BY_COUNTRY)
            with reader:
                result = run(
                    experiment, reader, run_id="run-1", results_store=store, decision_log=log
                )

            def open_run(experiment_id: str, run_id: str) -> Any:
                return store.open_run(experiment_id, result.run.analysis_spec_hash, run_id)

            return {
                "events": [event_record(event) for event in log.events],
                "program": result.decisions.program,
                "replayed": attempt(
                    lambda: [
                        decisions == result.decisions
                        for decisions in log.replay(open_run, experiment.registration)
                    ]
                ),
                "reopened": attempt(
                    lambda: (
                        RunResult.from_handle(
                            open_run("exp", "run-1"), registration=experiment.registration
                        ).decisions
                        == result.decisions
                    )
                ),
            }

    def lambda_plan(spec: Callable[[], Any], alpha: float) -> Any:
        return view_plan(spec, alpha=alpha)

    return each(
        {
            f"{name}:alpha={tag(alpha)}": lambda name=name, alpha=alpha: one(SPECS[name], alpha)
            for name in ("default", "bh_q0p01", "bonferroni", "none")
            for alpha in (0.05, 0.2)
        }
    )


@call(
    "state.memory_and_file_logs",
    "a log in memory, a log on disk and no store: what each keeps and what a replay needs",
)
def _state_memory_and_file() -> Any:
    out: dict[str, Any] = {}
    memory = DecisionLog()
    experiment, reader = bound(people())
    with reader:
        result = run(experiment, reader, run_id="run-1", decision_log=memory)
    out["log_only"] = {
        "events": [event_record(event) for event in memory.events],
        "decided": decided(result),
        "replay_without_store": attempt(
            lambda: memory.replay(lambda experiment_id, run_id: None, experiment.registration)
        ),
    }
    with tempfile.TemporaryDirectory() as directory:
        store = ParquetResultsStore(Path(directory) / "runs")
        experiment, reader = bound(people())
        with reader:
            stored = run(experiment, reader, run_id="run-1", results_store=store)
        handle = store.open_run("exp", stored.run.analysis_spec_hash, "run-1")
        out["store_only"] = {
            "decided": decided(stored),
            "reopened_equal": RunResult.from_handle(
                handle, registration=experiment.registration
            ).decisions
            == stored.decisions,
            "empty_log_replay": attempt(
                lambda: list(DecisionLog().replay(lambda *_: handle, experiment.registration))
            ),
        }
        plain = run(*bound(people()), run_id="run-1")
        out["neither"] = {
            "same_decisions_as_stored": plain.decisions.program == stored.decisions.program,
            "binding": binding_of(plain),
        }
        out["generated_run_id"] = attempt(
            lambda: run(*bound(people())).run.run_id.startswith("run-")
        )
        out["empty_run_id"] = attempt(lambda: run(*bound(people()), run_id=""))
    return out


class Logged:
    """One logged and stored run, a second stored run on other data, and ways to disturb them."""

    def __init__(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.store = ParquetResultsStore(self.root / "runs")
        self.path = self.root / "decisions.jsonl"
        experiment, reader = bound(people())
        self.registration = experiment.registration
        with reader:
            self.first = run(
                experiment,
                reader,
                run_id="run-1",
                results_store=self.store,
                decision_log=DecisionLog(path=self.path),
            )
        other_experiment, other_reader = bound(people(400, seed=3))
        with other_reader:
            second = run(other_experiment, other_reader, run_id="run-2", results_store=self.store)
        self.hashes = {
            "run-1": self.first.run.analysis_spec_hash,
            "run-2": second.run.analysis_spec_hash,
        }
        self.log = DecisionLog(path=self.path)
        (self.event,) = self.log.events
        self.line = self.path.read_text()

    def __enter__(self) -> Logged:
        return self

    def __exit__(self, *exc: object) -> None:
        self.directory.cleanup()

    def open_run(self, experiment_id: str, run_id: str) -> Any:
        return self.store.open_run(experiment_id, self.hashes[run_id], run_id)

    def replay(self, log: Any, **changes: Any) -> Any:
        resolve = changes.get("resolve", self.open_run)
        registration = changes.get("registration", self.registration)
        replayed = log.replay(resolve, registration, changes.get("plan"))
        return [decisions.program for decisions in replayed]

    def edited(self, name: str, change: Callable[[dict[str, Any]], Any]) -> Any:
        """The log file with one field of its only line changed."""
        payload = json.loads(self.line)
        change(payload)
        return self.written(name, json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")

    def written(self, name: str, text: str) -> Any:
        target = self.root / f"{name}.jsonl"
        target.write_text(text)
        return DecisionLog(path=target)

    def altered(self, **fields: Any) -> Any:
        """An in-memory log holding the event with some fields replaced."""
        changed = DecisionLog()
        changed.append(replace(self.event, **fields))
        return changed


@call(
    "state.refused_replays",
    "replays that must be refused: changed data, an unknown run, another registration or plan",
)
def _state_refused_replays() -> Any:
    other_plan = AnalysisPlan(primary="revenue", guardrails=[LATENCY_REL], q=0.05)
    with Logged() as kept:
        other_registration = bound(people(), other_plan)[0].registration
        other_compiled = compiled_decision_plan(*bound(people(), other_plan))
        event, first = kept.event, kept.first
        return each(
            {
                "accepted": lambda: kept.replay(kept.log),
                "accepted_with_its_plan": lambda: kept.replay(
                    kept.log, plan=compiled_decision_plan(*bound(people()))
                ),
                "changed_data": lambda: kept.replay(
                    kept.log,
                    resolve=lambda experiment_id, run_id: kept.open_run(experiment_id, "run-2"),
                ),
                "unknown_run": lambda: kept.replay(
                    kept.log,
                    resolve=lambda experiment_id, run_id: kept.store.open_run(
                        experiment_id, kept.hashes["run-1"], "run-9"
                    ),
                ),
                "other_registration": lambda: kept.replay(
                    kept.log, registration=other_registration
                ),
                "other_plan_same_registration": lambda: kept.replay(kept.log, plan=other_compiled),
                "reopen_other_registration": lambda: RunResult.from_handle(
                    kept.open_run("exp", "run-1"), registration=other_registration
                ),
                "digest_of_other_run": lambda: kept.replay(
                    kept.altered(evidence_digest="sha256:" + "0" * 64)
                ),
                "roster_changed": lambda: kept.replay(
                    kept.altered(
                        references=(
                            replace(event.references[0], identity=first.run.cells[0].identity),
                        )
                    )
                ),
                "two_runs_pinned": lambda: kept.replay(
                    kept.altered(
                        references=(
                            event.references[0],
                            replace(event.references[0], run_id="run-2"),
                        )
                    )
                ),
                "no_plan_on_event": lambda: kept.replay(kept.altered(decision_plan=None)),
                "append_not_an_event": lambda: DecisionLog().append({"rule": "bh"}),
            }
        )


@call(
    "state.refused_log_files",
    "a log file edited after it was written, stale, truncated or not a log at all",
)
def _state_refused_files() -> Any:
    with Logged() as kept:
        line = kept.line
        edits: dict[str, Callable[[dict[str, Any]], Any]] = {
            "threshold": lambda p: p.update(threshold=0.05, alpha_spent=0.05),
            "alpha_spent": lambda p: p.update(alpha_spent=0.05),
            "outcome": lambda p: p.update(outcome="retain"),
            "reason_codes": lambda p: p.update(reason_codes=["made.up"]),
            "rule": lambda p: p.update(rule="bonferroni"),
            "integrity": lambda p: p.update(integrity_status="failed"),
            "family": lambda p: p.update(family_id="sha256:" + "0" * 64),
            "experiment": lambda p: p.update(experiment_id="other"),
            "registration": lambda p: p.update(registration_hash="0" * 64),
            "plan_q": lambda p: p["decision_plan"]["plan_payload"].update(q=0.05),
            "plan_dropped": lambda p: (p.pop("decision_plan"), p.update(schema_version=1)),
            "references_dropped": lambda p: p.update(references=[]),
            "schema_three": lambda p: p.update(schema_version=3),
            "naive_time": lambda p: p.update(decided_at="2026-01-01T00:00:00"),
            "unknown_rule": lambda p: p.update(rule="holm"),
            "digest_not_sha256": lambda p: p.update(evidence_digest="sha256:xyz"),
        }
        cases: dict[str, Callable[[], Any]] = {
            f"edited_{name}": lambda name=name, change=change: kept.replay(
                kept.edited(name, change)
            )
            for name, change in edits.items()
        }
        cases.update(
            {
                "truncated_line": lambda: kept.replay(kept.written("cut", line[: len(line) // 2])),
                "not_json": lambda: kept.replay(kept.written("text", "not a decision\n")),
                "missing_fields": lambda: kept.replay(
                    kept.written("missing", '{"schema_version": 2}\n')
                ),
                "empty_file": lambda: kept.replay(kept.written("empty", "")),
                "same_event_twice": lambda: kept.replay(kept.written("twice", line + line)),
                "blank_line_between": lambda: kept.replay(
                    kept.written("blank", line + "\n" + line)
                ),
            }
        )
        return each(cases)


@call(
    "state.refused_runs",
    "runs that may not be saved or logged: a repeated run id, changed metrics or methods",
)
def _state_refused_runs() -> Any:
    with Logged() as kept:
        again_path = kept.root / "again.jsonl"

        def again(**options: Any) -> Any:
            return decided(
                run(
                    *bound(people()),
                    results_store=kept.store,
                    decision_log=DecisionLog(path=again_path),
                    **options,
                )
            )

        out = each(
            {
                "same_run_id_again": lambda: again(run_id="run-1"),
                "fewer_metrics": lambda: again(run_id="run-3", metrics=["revenue"]),
                "all_metrics_named": lambda: again(
                    run_id="run-4", metrics=["revenue", "sessions", "latency"]
                ),
                "method_override": lambda: again(
                    run_id="run-5", decision_method=Method.unadjusted()
                ),
                "sensitivity_override": lambda: again(
                    run_id="run-6", sensitivity_methods=[Method.cuped(covariates="revenue_pre")]
                ),
                "population_override": lambda: again(run_id="run-7", population="assigned"),
                "other_plan_than_registered": lambda: decided(
                    run(
                        bound(people())[0],
                        bound(people(), AnalysisPlan(primary="revenue", guardrails=[LATENCY_ABS]))[
                            1
                        ],
                        run_id="run-8",
                        results_store=kept.store,
                    )
                ),
            }
        )
        out["lines_written_by_these_runs"] = (
            len(again_path.read_text().splitlines()) if again_path.exists() else 0
        )
        return out


@call(
    "state.round_trips",
    "a result with a decision plan survives pickle and deepcopy; its readout does not travel",
)
def _state_round_trips() -> Any:
    experiment, reader = bound(people())
    with reader:
        result = run(experiment, reader, run_id="run-1")

    def travelled(copy_: Any) -> Any:
        return {
            "decisions": copy_.decisions == result.decisions,
            "cells": copy_.cells == result.cells,
            "readout": attempt(copy_.readout),
        }

    refused = attempt(lambda: AnalysisPlan(primary="revenue", guardrails=["latency"]) and None)
    try:
        bound(people(), AnalysisPlan(primary="revenue", guardrails=["latency"]))
    except Exception as error:
        kept = error
    else:
        kept = None
    return {
        "pickle": attempt(lambda: travelled(pickle.loads(pickle.dumps(result)))),
        "deepcopy": attempt(lambda: travelled(copy.deepcopy(result))),
        "plan_pickle": attempt(lambda: pickle.loads(pickle.dumps(LOGGED_PLAN)) == LOGGED_PLAN),
        "plan_json": attempt(
            lambda: AnalysisPlan.model_validate_json(LOGGED_PLAN.model_dump_json()) == LOGGED_PLAN
        ),
        "plan_dump": attempt(lambda: LOGGED_PLAN.model_dump(mode="json")),
        "declared_plan": refused,
        "refusal_pickle": attempt(lambda: raised(pickle.loads(pickle.dumps(kept)))),
        "refusal_deepcopy": attempt(lambda: raised(copy.deepcopy(kept))),
        "decisions_pickle": attempt(
            lambda: pickle.loads(pickle.dumps(result.decisions)) == result.decisions
        ),
    }


# --------------------------------------------------------------------------------------
# Every public way data comes in: the same per-unit data through each entry point, for the
# two rows of docs/reference/capabilities-by-entry-point.md that are this feature's own.
# --------------------------------------------------------------------------------------

DAY = dt.date(2025, 1, 1)
INGRESS_METRICS = [
    REVENUE,
    SESSIONS,
    LATENCY,
    MetricSpec(name="converted", type="conversion", preferred_direction="increase"),
]


def ingress_plan(**fields: Any) -> Any:
    """Explicit roles and an explicit multiplicity policy, the same on every path."""
    return AnalysisPlan(
        **{
            "primary": "revenue",
            "secondaries": ["sessions", "converted"],
            "guardrails": [LATENCY_REL],
            "q": 0.05,
            "view_multiplicity": MultiplicitySpec(correction="bonferroni"),
            **fields,
        }
    )


def eighths(value: float) -> float:
    """A value on a grid of 1/8, so that sums and sums of squares are exact in any order."""
    return round(value * 8) / 8


def ingress_units(n: int = 240) -> list[dict[str, Any]]:
    """Units whose values are exact in a warehouse double column and in a frame alike."""
    rows = []
    for i in range(n):
        treated = i % 2 == 1
        rows.append(
            {
                "unit": f"u{i:04d}",
                "arm": "treatment" if treated else "control",
                "revenue": eighths(10.0 + 4.0 * jitter(7, i, 1) + (0.9 if treated else 0.0)),
                "sessions": float(1 + int(4 * jitter(7, i, 2))),
                "latency": eighths(100.0 + 10.0 * jitter(7, i, 3) + (0.3 if treated else 0.0)),
                "converted": bool(jitter(7, i, 4) < (0.42 if treated else 0.30)),
                "extra": eighths(5.0 + jitter(7, i, 5) + (0.2 if treated else 0.0)),
                "day": DAY,
            }
        )
    return rows


def events_of(units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Warehouse events: one enrolment per unit at noon, its facts one minute later."""
    out: list[dict[str, Any]] = []
    for row in units:
        base = {"user_id": row["unit"], "group_id": row["arm"], "experiment_id": "exp"}
        noon = dt.datetime(2025, 1, 1, 12, 0)
        after = dt.datetime(2025, 1, 1, 12, 1)
        out.append({**base, "ts": noon, "event": "page_view", "value": None})
        for name in ("revenue", "sessions", "latency", "extra"):
            out.append({**base, "ts": after, "event": name, "value": row[name]})
        if row["converted"]:
            out.append({**base, "ts": after, "event": "purchase", "value": 1.0})
    return out


def definitions_yaml(plan: str, *, metrics: str = "", experiment: str = "") -> str:
    return f"""\
dialect: duckdb
fact_sources:
  - name: events
    sql: SELECT * FROM events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - {{name: page_view, column: null}}
      - {{name: revenue, column: value}}
      - {{name: sessions, column: value}}
      - {{name: latency, column: value}}
      - {{name: extra, column: value}}
      - {{name: purchase, column: null}}
exposures:
  - {{name: enrolled, fact: page_view}}
metrics:
  - {{name: revenue, type: mean, entity: user_id, fact: revenue, aggregation: sum, window_days: 1, preferred_direction: increase}}
  - {{name: sessions, type: mean, entity: user_id, fact: sessions, aggregation: sum, window_days: 1}}
  - {{name: latency, type: mean, entity: user_id, fact: latency, aggregation: sum, window_days: 1, preferred_direction: decrease{metrics}}}
  - {{name: converted, type: conversion, entity: user_id, fact: purchase, window_days: 1, preferred_direction: increase}}
  - {{name: extra, type: mean, entity: user_id, fact: extra, aggregation: sum, window_days: 1}}
experiments:
  - name: exp
    exposure: enrolled
    unit: user_id
    start: 2025-01-01
    end: 2025-01-01
    observation_end: 2025-01-02
    control_group: control
    allocation: {{control: 0.5, treatment: 0.5}}
    allocation_scheme: independent
{experiment}    plan:
{plan}
"""


INGRESS_PLAN_YAML = """\
      primary: revenue
      secondaries: [sessions, converted]
      guardrails:
        - {metric: latency, margin: 0.05}
      q: 0.05
      view_multiplicity: {correction: bonferroni}
"""


class Warehouse:
    """An in-memory DuckDB database holding the events, and a directory of definitions."""

    def __init__(self, units: list[dict[str, Any]], text: str) -> None:
        import ibis

        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        # One thread: a parallel aggregate adds in an order that differs from run to run.
        self.connection = ibis.duckdb.connect(threads=1)
        table = pl.DataFrame(events_of(units), schema_overrides={"value": pl.Float64})
        self.connection.create_table("events", table.to_arrow())
        (self.root / "definitions").mkdir()
        (self.root / "definitions" / "exp.yaml").write_text(text)

    def bind(self, **options: Any) -> tuple[Any, Any]:
        return from_definitions(
            str(self.root / "definitions"),
            self.connection,
            experiment_name="exp",
            catalog_path=self.root / "catalog.json",
            **options,
        )

    def close(self) -> None:
        self.connection.disconnect()
        self.directory.cleanup()

    def settled(self, thunk: Callable[[], Any]) -> Any:
        """``thunk()`` as recorded, without this run's temporary directory in any text."""
        try:
            value = thunk()
        except Exception as error:
            value = {"$raised": raised(error)}
        roots = (os.path.realpath(self.root), str(self.root))
        return _replaced(value, lambda text: _without(text, roots))

    def __enter__(self) -> Warehouse:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _replaced(value: Any, change: Callable[[str], str]) -> Any:
    """A recorded value with ``change`` applied to every text leaf."""
    if isinstance(value, dict):
        return {change(key): _replaced(item, change) for key, item in value.items()}
    if isinstance(value, list):
        return [_replaced(item, change) for item in value]
    return change(value) if isinstance(value, str) else value


def _without(text: str, roots: Sequence[str]) -> str:
    for root in roots:
        text = text.replace(root, "<tmp>")
    return text


_IDENTIFIER = re.compile(
    r"(sha256:)?\b[0-9a-f]{64}\b|\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"
)


def _undigested(text: str) -> str:
    """Digests and drawn identifiers as a placeholder: a publication draws them anew each run."""
    return _IDENTIFIER.sub("<id>", text)


def through_definitions(units: list[dict[str, Any]], text: str, **reading_options: Any) -> Any:
    with Warehouse(units, text) as warehouse:
        return warehouse.settled(lambda: read(*warehouse.bind(), **reading_options))


def through_artifact(units: list[dict[str, Any]], text: str, **reading_options: Any) -> Any:
    from increment.artifacts import (
        WarehouseArtifactStore,
        artifact_context,
        publish_unit_day_artifact,
    )

    def adopted(warehouse: Warehouse) -> Any:
        experiment, reader = warehouse.bind()
        store = WarehouseArtifactStore(warehouse.connection, schema_name="artifacts")
        context = artifact_context(experiment, reader)
        reference = publish_unit_day_artifact(experiment, reader, store)
        reader.close()
        result = read(
            *from_unit_day_artifact(store, reference, expected_context=context), **reading_options
        )
        # The publication draws new identifiers, and the raw decisions are ordered by them.
        result.pop("decisions", None)
        return _replaced(result, _undigested)

    with Warehouse(units, text) as warehouse:
        return warehouse.settled(lambda: adopted(warehouse))


def exported_moments(units: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    with Warehouse(units, text) as warehouse:
        experiment, reader = warehouse.bind()
        with reader:
            path = warehouse.root / "moments.parquet"
            export_moments(experiment, reader, path)
            return pq.read_table(path).to_pylist()


def through_moments(
    units: list[dict[str, Any]], text: str, plan: Callable[[], Any], **reading_options: Any
) -> Any:
    experiment, reader = from_moments(
        exported_moments(units, text),
        metrics=INGRESS_METRICS,
        design=HALF,
        plan=plan(),
        experiment_id="exp",
    )
    return read(experiment, reader, **reading_options)


def through_summary(units: list[dict[str, Any]], plan: Callable[[], Any], **options: Any) -> Any:
    experiment, reader = from_frame(
        as_frame(units),
        shape="summary",
        unit="unit",
        group="arm",
        design=HALF,
        metrics=INGRESS_METRICS,
        plan=plan(),
        experiment_id="exp",
    )
    return read(experiment, reader, **options)


def through_panel(units: list[dict[str, Any]], plan: Callable[[], Any], **options: Any) -> Any:
    experiment, reader = from_frame(
        as_frame(units),
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        exposure_date="day",
        design=HALF,
        metrics=INGRESS_METRICS,
        plan=plan(),
        experiment_id="exp",
    )
    return read(experiment, reader, **options)


def switchback_rows(units: int = 6, cycles: int = 6) -> list[dict[str, Any]]:
    """Two periods a cycle, one observed step each; the order of arms varies by unit-cycle."""
    rows = []
    for unit in range(units):
        for cycle in range(cycles):
            first = "control" if (unit * 5 + cycle * 2 + unit * cycle) % 3 else "treatment"
            for period, arm in enumerate((first, "treatment" if first == "control" else "control")):
                noise = jitter(13, unit, cycle, period)
                treated = arm == "treatment"
                rows.append(
                    {
                        "unit": f"s{unit:02d}",
                        "cycle": cycle,
                        "period": period,
                        "step": 0,
                        "group": arm,
                        "revenue": round(10.0 + unit + 3.0 * noise + (2.0 if treated else 0.0), 3),
                        "latency": round(100.0 + 5.0 * jitter(14, unit, cycle, period), 3),
                    }
                )
    return rows


def through_switchback(plan: Callable[[], Any], **options: Any) -> Any:
    from increment.estimators import (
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
    experiment, reader = from_switchback_frame(
        pl.DataFrame(switchback_rows()),
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics=[REVENUE, LATENCY],
        identification=Randomized(
            control_group="control", allocation={"control": 0.5, "treatment": 0.5}
        ),
        assignment=assignment,
        plan=plan(),
    )
    return read(experiment, reader, **options)


def path_table(recorded: Mapping[str, Any]) -> dict[str, Any]:
    """Per path and metric: the numbers a decision reads, to set the paths side by side."""
    out: dict[str, Any] = {}
    for path, result in recorded.items():
        readout = result.get("readout") if isinstance(result, dict) else None
        frame = readout.get("frame") if isinstance(readout, dict) else None
        if not isinstance(frame, dict) or "$rows" not in frame:
            continue
        out[path] = {
            row["metric"]: [
                row.get(name)
                for name in ("role", "lb", "ub", "abs_lb", "abs_ub", "stat_sig", "discovery")
            ]
            + [row.get("family_size"), row.get("family_threshold")]
            for row in frame["$rows"]
        }
    return out


@call(
    "ingress.decision_policy_each_path",
    "one plan with explicit roles, q and view correction through all six entry points",
)
def _ingress_each_path() -> Any:
    units = ingress_units()
    text = definitions_yaml(INGRESS_PLAN_YAML)
    recorded = each(
        {
            "summary": lambda: through_summary(units, ingress_plan),
            "panel": lambda: through_panel(units, ingress_plan),
            "definitions": lambda: through_definitions(units, text),
            "artifact": lambda: through_artifact(units, text),
            "moments": lambda: through_moments(units, text, ingress_plan),
            "switchback": lambda: through_switchback(
                lambda: AnalysisPlan(
                    primary="revenue",
                    guardrails=[ExperimentMetric(metric="latency", margin_abs=5.0)],
                    q=0.05,
                    view_multiplicity=MultiplicitySpec(correction="bonferroni"),
                )
            ),
        }
    )
    table = path_table(recorded)
    recorded["side_by_side"] = table
    recorded["equal_to_summary"] = {
        path: {metric: values == table["summary"].get(metric) for metric, values in rows.items()}
        for path, rows in table.items()
        if path != "summary"
    }
    return recorded


@call(
    "ingress.switchback_plans",
    "a switchback plan: roles without a family are decided; explicit q and view correction refuse",
)
def _ingress_switchback() -> Any:
    guard = [ExperimentMetric(metric="latency", margin_abs=5.0)]
    plans: dict[str, Callable[[], Any]] = {
        "no_plan": lambda: None,
        "primary_and_guardrail": lambda: AnalysisPlan(primary="revenue", guardrails=guard),
        "two_primaries": lambda: AnalysisPlan(primary=("revenue", "latency")),
        "one_sided": lambda: AnalysisPlan(
            primary="revenue", guardrails=guard, alternative="greater"
        ),
        "guardrail_not_certified": lambda: AnalysisPlan(
            primary="revenue", guardrails=[ExperimentMetric(metric="latency", margin_abs=0.01)]
        ),
        "explicit_q": lambda: AnalysisPlan(primary="revenue", guardrails=guard, q=0.05),
        "explicit_default_q": lambda: AnalysisPlan(primary="revenue", guardrails=guard, q=0.1),
        "view_bonferroni": lambda: AnalysisPlan(
            primary="revenue",
            guardrails=guard,
            view_multiplicity=MultiplicitySpec(correction="bonferroni"),
        ),
        "view_none": lambda: AnalysisPlan(
            primary="revenue",
            guardrails=guard,
            view_multiplicity=MultiplicitySpec(correction="none"),
        ),
        "secondary_family": lambda: AnalysisPlan(primary="revenue"),
        "relative_margin": lambda: AnalysisPlan(primary="revenue", guardrails=[LATENCY_REL]),
        "guardrail_no_margin": lambda: AnalysisPlan(primary="revenue", guardrails=["latency"]),
        "binding_method": lambda: AnalysisPlan(
            primary=ExperimentMetric(
                metric="revenue", decision_method=MethodSpec(name="unadjusted")
            ),
            guardrails=guard,
        ),
        "sequential": lambda: AnalysisPlan(
            primary="revenue", guardrails=guard, inference=InferenceSpec(kind="asymptotic_mean")
        ),
        "binding_sensitivity": lambda: AnalysisPlan(
            primary=ExperimentMetric(
                metric="revenue", sensitivity_methods=(MethodSpec(name="unadjusted"),)
            ),
            guardrails=guard,
        ),
        "binding_prior": lambda: AnalysisPlan(
            primary=ExperimentMetric(metric="revenue", prior={"mu": 0.0, "sigma": 0.1}),
            guardrails=guard,
        ),
        "guardrail_relative_and_absolute": lambda: AnalysisPlan(
            primary="revenue",
            guardrails=[ExperimentMetric(metric="latency", margin=0.05, margin_abs=5.0)],
        ),
    }
    return each({name: lambda plan=plan: through_switchback(plan) for name, plan in plans.items()})


@call(
    "ingress.exploratory_metrics_each_path",
    "run(exploratory_metrics=...): added beside the plan from definitions, refused elsewhere",
)
def _ingress_exploratory() -> Any:
    units = ingress_units()
    text = definitions_yaml(INGRESS_PLAN_YAML)
    extra = {"options": {"exploratory_metrics": ["extra"]}, "compiled": False}

    def listed() -> Any:
        with Warehouse(units, text) as warehouse:
            experiment, reader = warehouse.bind()
            with reader:
                return [metric.name for metric in available_metrics(experiment, reader)]

    return each(
        {
            "available_metrics": listed,
            "definitions": lambda: through_definitions(units, text, **extra),
            "definitions_unknown": lambda: through_definitions(
                units, text, options={"exploratory_metrics": ["nope"]}, compiled=False
            ),
            "definitions_declared": lambda: through_definitions(
                units, text, options={"exploratory_metrics": ["revenue"]}, compiled=False
            ),
            "definitions_empty": lambda: through_definitions(
                units, text, options={"exploratory_metrics": []}, compiled=False
            ),
            "summary": lambda: through_summary(units, ingress_plan, **extra),
            "panel": lambda: through_panel(units, ingress_plan, **extra),
            "artifact": lambda: through_artifact(units, text, **extra),
            "moments": lambda: through_moments(units, text, ingress_plan, **extra),
            "switchback": lambda: through_switchback(
                lambda: AnalysisPlan(primary=("revenue", "latency")), **extra
            ),
        }
    )


# --------------------------------------------------------------------------------------
# Warehouse definitions: catalog margins, plan bindings, populations.
# --------------------------------------------------------------------------------------


def with_total(text: str) -> str:
    """Definitions that also declare a report-only total metric named ``volume``."""
    return text.replace(
        "  - {name: extra, type: mean,",
        "  - {name: volume, type: total, fact: sessions, aggregation: sum}\n"
        "  - {name: extra, type: mean,",
    )


def plan_yaml(*lines: str) -> str:
    return "".join(f"      {line}\n" for line in lines)


@call(
    "warehouse.catalog_margins",
    "metric-types guide: a margin declared on the metric, used and overridden by the plan",
)
def _warehouse_catalog_margins() -> Any:
    units = ingress_units()
    guard = plan_yaml("primary: revenue", "guardrails: [latency]")
    cases = {
        "margin_abs_on_metric": definitions_yaml(guard, metrics=", margin_abs: 2.0"),
        "margin_on_metric": definitions_yaml(guard, metrics=", margin: 0.05"),
        "no_margin_anywhere": definitions_yaml(guard),
        "binding_overrides_same_scale": definitions_yaml(
            plan_yaml("primary: revenue", "guardrails:", "  - {metric: latency, margin: 0.001}"),
            metrics=", margin: 0.05",
        ),
        "binding_other_scale": definitions_yaml(
            plan_yaml("primary: revenue", "guardrails:", "  - {metric: latency, margin_abs: 0.5}"),
            metrics=", margin: 0.05",
        ),
        "both_on_metric": definitions_yaml(guard, metrics=", margin: 0.05, margin_abs: 2.0"),
        "margin_metric_as_primary": definitions_yaml(
            plan_yaml("primary: latency"), metrics=", margin: 0.05"
        ),
        "margin_metric_as_secondary": definitions_yaml(
            plan_yaml("primary: revenue", "secondaries: [latency, sessions]"),
            metrics=", margin: 0.05",
        ),
        "margin_abs_metric_as_secondary": definitions_yaml(
            plan_yaml("primary: revenue", "secondaries: [latency, sessions]"),
            metrics=", margin_abs: 2.0",
        ),
        "zero_margin_on_metric": definitions_yaml(guard, metrics=", margin: 0"),
        "negative_margin_abs_on_metric": definitions_yaml(guard, metrics=", margin_abs: -1"),
    }
    out = each(
        {name: lambda text=text: through_definitions(units, text) for name, text in cases.items()}
    )
    undirected = definitions_yaml(plan_yaml("primary: revenue", "guardrails: [sessions]")).replace(
        "fact: sessions, aggregation: sum, window_days: 1",
        "fact: sessions, aggregation: sum, window_days: 1, margin: 0.05",
    )
    neutral = undirected.replace("margin: 0.05", "margin_abs: 0.5, preferred_direction: neutral")
    out["margin_without_direction"] = attempt(lambda: through_definitions(units, undirected))
    out["margin_abs_neutral_direction"] = attempt(lambda: through_definitions(units, neutral))
    return out


@call(
    "warehouse.roles_and_bindings",
    "definitions: metrics outside every role, bindings with methods and priors, a metric subset",
)
def _warehouse_roles() -> Any:
    units = ingress_units()
    full = definitions_yaml(INGRESS_PLAN_YAML)
    cases: dict[str, Callable[[], Any]] = {
        "primary_only": lambda: through_definitions(
            units, definitions_yaml(plan_yaml("primary: revenue"))
        ),
        "secondaries_only": lambda: through_definitions(
            units, definitions_yaml(plan_yaml("secondaries: [sessions, converted]"))
        ),
        "guardrail_only": lambda: through_definitions(
            units,
            definitions_yaml(plan_yaml("guardrails:", "  - {metric: latency, margin: 0.05}")),
        ),
        "empty_plan": lambda: through_definitions(units, definitions_yaml("      {}\n")),
        "prior_on_secondary": lambda: through_definitions(
            units,
            definitions_yaml(
                plan_yaml(
                    "primary: revenue",
                    "secondaries:",
                    "  - {metric: sessions, prior: {mu: 0.0, sigma: 0.1}}",
                    "  - converted",
                )
            ),
        ),
        "finite_sample_secondary": lambda: through_definitions(
            units,
            definitions_yaml(
                plan_yaml(
                    "primary: revenue",
                    "secondaries:",
                    "  - {metric: converted, decision_method: {name: unadjusted, conversion_inference: finite_sample}}",
                    "  - sessions",
                )
            ),
        ),
        "one_sided": lambda: through_definitions(
            units,
            definitions_yaml(
                plan_yaml(
                    "primary: revenue",
                    "secondaries: [sessions, converted]",
                    "alternative: greater",
                    "alpha: 0.1",
                )
            ),
        ),
        "metrics_subset": lambda: through_definitions(
            units, full, options={"metrics": ["revenue", "sessions"]}, compiled=False
        ),
        "metrics_subset_without_primary": lambda: through_definitions(
            units, full, options={"metrics": ["sessions", "converted", "latency"]}, compiled=False
        ),
        "metrics_all": lambda: through_definitions(
            units,
            full,
            options={"metrics": ["revenue", "sessions", "converted", "latency"]},
            compiled=False,
        ),
        "unknown_metric_in_plan": lambda: through_definitions(
            units, definitions_yaml(plan_yaml("primary: nope"))
        ),
        "same_metric_two_roles": lambda: through_definitions(
            units, definitions_yaml(plan_yaml("primary: revenue", "secondaries: [revenue]"))
        ),
        "same_metric_twice": lambda: through_definitions(
            units,
            definitions_yaml(plan_yaml("primary: revenue", "secondaries: [sessions, sessions]")),
        ),
        "report_only_metric_in_role": lambda: through_definitions(
            units,
            with_total(definitions_yaml(plan_yaml("primary: revenue", "secondaries: [volume]"))),
        ),
        "report_only_metric_exploratory": lambda: through_definitions(
            units,
            with_total(definitions_yaml(plan_yaml("primary: revenue"))),
            options={"exploratory_metrics": ["volume"]},
            compiled=False,
        ),
    }
    return each(cases)


def triggered_warehouse(units: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    """Two of every three units reach a trigger thirty seconds after enrolment."""
    text = (
        definitions_yaml(INGRESS_PLAN_YAML, experiment="    trigger: reached\n")
        .replace("exposures:\n", "exposures:\n  - {name: reached, fact: checkout}\n")
        .replace(
            "      - {name: purchase, column: null}\n",
            "      - {name: purchase, column: null}\n      - {name: checkout, column: null}\n",
        )
    )
    return units, text


@call(
    "warehouse.populations",
    "assigned and triggered results keep separate family identities and allocations",
)
def _warehouse_populations() -> Any:
    units = ingress_units()
    _, text = triggered_warehouse(units)

    class Triggered(Warehouse):
        def __init__(self) -> None:
            super().__init__(units, text)
            events = events_of(units) + [
                {
                    "user_id": row["unit"],
                    "group_id": row["arm"],
                    "experiment_id": "exp",
                    "ts": dt.datetime(2025, 1, 1, 12, 0, 30),
                    "event": "checkout",
                    "value": None,
                }
                for index, row in enumerate(units)
                if index % 3
            ]
            self.connection.drop_table("events")
            table = pl.DataFrame(events, schema_overrides={"value": pl.Float64})
            self.connection.create_table("events", table.to_arrow())

    def one(views: Sequence[Any], *, certified: bool = True) -> Any:
        from increment.artifacts import SourceSnapshotEvidence

        cutoff = dt.datetime(2025, 1, 3, tzinfo=dt.UTC)
        evidence = (
            {"source_snapshot_evidence": SourceSnapshotEvidence(cutoff, {"events": cutoff})}
            if certified
            else {}
        )
        with Triggered() as warehouse:
            return warehouse.settled(lambda: read(*warehouse.bind(**evidence), views=views))

    return each(
        {
            "assigned_only": lambda: one(()),
            "both": lambda: one((View.overall(population="triggered"),)),
            "both_without_snapshot_evidence": lambda: one(
                (View.overall(population="triggered"),), certified=False
            ),
        }
    )


# --------------------------------------------------------------------------------------
# Refusals, grouped: declarations, columns and domains, values, unsupported options, types.
# --------------------------------------------------------------------------------------


@call(
    "refuse.declarations",
    "plans that contradict themselves or the metrics: unknown names, repeated roles, leftovers",
)
def _refuse_declarations() -> Any:
    plans: dict[str, Callable[[], Any]] = {
        "unknown_primary": lambda: AnalysisPlan(primary="nope"),
        "unknown_secondary": lambda: AnalysisPlan(primary="revenue", secondaries=["nope"]),
        "unknown_guardrail": lambda: AnalysisPlan(
            primary="revenue", guardrails=[ExperimentMetric(metric="nope", margin=0.05)]
        ),
        "primary_and_secondary": lambda: AnalysisPlan(primary="revenue", secondaries=["revenue"]),
        "primary_and_guardrail": lambda: AnalysisPlan(primary="latency", guardrails=[LATENCY_REL]),
        "secondary_and_guardrail": lambda: AnalysisPlan(
            primary="revenue", secondaries=["latency", "sessions"], guardrails=[LATENCY_REL]
        ),
        "primary_twice": lambda: AnalysisPlan(primary=("revenue", "revenue")),
        "secondary_twice": lambda: AnalysisPlan(
            primary="revenue", secondaries=["sessions", "sessions"]
        ),
        "guardrail_twice": lambda: AnalysisPlan(
            primary="revenue", guardrails=[LATENCY_REL, LATENCY_ABS]
        ),
        "secondaries_leave_one_out": lambda: AnalysisPlan(
            primary="revenue", secondaries=["sessions"]
        ),
        "secondaries_empty_with_leftovers": lambda: AnalysisPlan(primary="revenue", secondaries=[]),
        "secondaries_name_a_primary_too": lambda: AnalysisPlan(
            primary="revenue", secondaries=["sessions", "latency", "revenue"]
        ),
        "guardrail_no_margin": lambda: AnalysisPlan(primary="revenue", guardrails=["latency"]),
        "guardrail_undirected": lambda: AnalysisPlan(
            primary="revenue", guardrails=[ExperimentMetric(metric="sessions", margin=0.05)]
        ),
        "one_sided_against_direction": lambda: AnalysisPlan(
            primary="latency", alternative="greater"
        ),
        "one_sided_two_primaries_disagree": lambda: AnalysisPlan(
            primary=("revenue", "latency"), alternative="greater"
        ),
        "binding_prior_on_frame": lambda: AnalysisPlan(
            primary=ExperimentMetric(metric="revenue", prior={"mu": 0.0, "sigma": 0.1})
        ),
        "binding_method_on_frame": lambda: AnalysisPlan(
            primary=ExperimentMetric(
                metric="revenue", decision_method=MethodSpec(name="unadjusted")
            )
        ),
        "binding_sensitivity_on_frame": lambda: AnalysisPlan(
            primary=ExperimentMetric(
                metric="revenue",
                sensitivity_methods=(MethodSpec(name="cuped", variance_reduction="cuped"),),
            )
        ),
        "compliance_without_inference": lambda: AnalysisPlan(
            primary="revenue", compliance={"alpha": 0.01, "family": True}
        ),
        "extra_field": lambda: AnalysisPlan(primary="revenue", holm=True),
    }
    out = each(
        {name: lambda plan=plan: analyze(people(), THREE, plan()) for name, plan in plans.items()}
    )
    out["duplicate_metric_names"] = attempt(
        lambda: analyze(people(), [REVENUE, REVENUE, LATENCY], PLAN)
    )
    out["no_metrics"] = attempt(lambda: analyze(people(), [], AnalysisPlan()))
    return out


@call(
    "refuse.columns_and_domains",
    "a plan over columns the frame lacks or values outside a metric's domain",
)
def _refuse_columns() -> Any:
    rows = people()
    return each(
        {
            "guardrail_column_missing": lambda: analyze(
                [{k: v for k, v in row.items() if k != "latency"} for row in rows], THREE, PLAN
            ),
            "primary_column_missing": lambda: analyze(
                [{k: v for k, v in row.items() if k != "revenue"} for row in rows], THREE, PLAN
            ),
            "guardrail_text_values": lambda: analyze(
                [{**row, "latency": "slow"} for row in rows], THREE, PLAN
            ),
            "conversion_guardrail_not_binary": lambda: analyze(
                [{**row, "complaints": row["orders"]} for row in rows],
                [REVENUE, COMPLAINTS],
                AnalysisPlan(
                    primary="revenue",
                    guardrails=[ExperimentMetric(metric="complaints", margin_abs=0.02)],
                ),
            ),
            "primary_nulls_refused": lambda: analyze(
                [
                    {**row, "revenue": None if row["unit"] == "u00003" else row["revenue"]}
                    for row in rows
                ],
                THREE,
                PLAN,
            ),
            "primary_infinite": lambda: analyze(
                [
                    {**row, "revenue": float("inf") if row["unit"] == "u00003" else row["revenue"]}
                    for row in rows
                ],
                THREE,
                PLAN,
            ),
            "arm_column_missing": lambda: analyze(
                [{k: v for k, v in row.items() if k != "arm"} for row in rows], THREE, PLAN
            ),
            "breakout_column_missing": lambda: segmented(
                [{k: v for k, v in row.items() if k != "country"} for row in rows],
                THREE,
                lambda: PLAN,
            ),
            "view_not_declared": lambda: read(
                *from_frame(
                    as_frame(rows),
                    shape="summary",
                    unit="unit",
                    group="arm",
                    design=HALF,
                    metrics=THREE,
                    plan=PLAN,
                ),
                views=(BY_COUNTRY,),
            ),
        }
    )


@call(
    "refuse.run_options",
    "run options the decision plan does not accept or that change what is decided",
)
def _refuse_run_options() -> Any:
    def with_options(**options: Any) -> Any:
        return analyze(
            people(), THREE, PLAN, reading_options={"options": options, "compiled": False}
        )

    from increment.estimators import Normal

    return each(
        {
            "unknown_metric": lambda: with_options(metrics=["nope"]),
            "empty_metrics": lambda: with_options(metrics=[]),
            "subset_drops_guardrail": lambda: with_options(metrics=["revenue", "sessions"]),
            "subset_drops_primary": lambda: with_options(metrics=["sessions", "latency"]),
            "exploratory_on_frame": lambda: with_options(exploratory_metrics=["sessions"]),
            "population_triggered": lambda: with_options(population="triggered"),
            "decision_method": lambda: with_options(
                decision_method=Method.cuped(covariates="revenue_pre")
            ),
            "sensitivity_methods": lambda: with_options(
                sensitivity_methods=[Method.cuped(covariates="revenue_pre")]
            ),
            "prior": lambda: with_options(prior=Normal(mu=0.0, sigma=0.1)),
            "views_unknown": lambda: with_options(views=(BY_COUNTRY,)),
            "views_empty": lambda: with_options(views=()),
            "unknown_option": lambda: with_options(correction="bh"),
            "alpha_option": lambda: with_options(alpha=0.1),
        }
    )


@call(
    "refuse.argument_types",
    "wrong argument types for the plan, its entries, the spec and the selection functions",
)
def _refuse_types() -> Any:
    return each(
        {
            "plan_is_a_dict": lambda: analyze(people(), THREE, {"primary": "revenue"}),
            "plan_is_text": lambda: analyze(people(), THREE, "revenue"),
            "primary_number": lambda: AnalysisPlan(primary=3),
            "primary_metric_spec": lambda: AnalysisPlan(primary=REVENUE),
            "secondaries_text": lambda: AnalysisPlan(primary="revenue", secondaries="sessions"),
            "guardrails_text": lambda: AnalysisPlan(primary="revenue", guardrails="latency"),
            "guardrails_none": lambda: AnalysisPlan(primary="revenue", guardrails=None),
            "guardrail_mapping": lambda: AnalysisPlan(
                primary="revenue", guardrails=[{"metric": "latency", "margin": 0.05}]
            ),
            "guardrail_mapping_extra": lambda: AnalysisPlan(
                primary="revenue", guardrails=[{"metric": "latency", "tolerance": 0.05}]
            ),
            "binding_without_metric": lambda: ExperimentMetric(margin=0.05),
            "binding_metric_number": lambda: ExperimentMetric(metric=5, margin=0.05),
            "binding_margin_bool": lambda: ExperimentMetric(metric="latency", margin=True),
            "binding_margin_none": lambda: ExperimentMetric(metric="latency", margin=None),
            "binding_positional": lambda: ExperimentMetric("latency"),
            "plan_positional": lambda: AnalysisPlan("revenue"),
            "plan_frozen": lambda: setattr(AnalysisPlan(primary="revenue"), "alpha", 0.1),
            "spec_frozen": lambda: setattr(MultiplicitySpec(correction="bh"), "q", 0.2),
            "spec_correction_none": lambda: MultiplicitySpec(correction=None),
            "spec_q_text": lambda: MultiplicitySpec(correction="bh", q="a tenth"),
            "inference_text": lambda: AnalysisPlan(primary="revenue", inference="fixed"),
            "inference_unknown_kind": lambda: AnalysisPlan(
                primary="revenue", inference=InferenceSpec(kind="group_sequential")
            ),
            "compiled_plan_without_reader": lambda: compiled_decision_plan(None, None),
            "compiled_plan_wrong_reader": lambda: compiled_decision_plan(
                from_frame(
                    as_frame(people()),
                    shape="summary",
                    unit="unit",
                    group="arm",
                    design=HALF,
                    metrics=THREE,
                    plan=PLAN,
                )[0],
                "reader",
            ),
            "log_path_text": lambda: DecisionLog(path="decisions.jsonl").events,
        }
    )


# --------------------------------------------------------------------------------------
# Dataframe libraries, missing data and numeric edges.
# --------------------------------------------------------------------------------------


@call(
    "backend.each_library",
    "polars, pandas and pyarrow in and out: one plan with a breakout, the frames in each library",
)
def _backend_each() -> Any:
    return each(
        {
            backend: lambda backend=backend: segmented(
                people(), KINDS, lambda: view_plan(SPECS["default"]), backend=backend
            )
            for backend in ("polars", "pandas", "pyarrow")
        }
    )


@call(
    "backend.cross_library_output",
    "a polars frame read out as pandas and pyarrow, and the run's own frame in each",
)
def _backend_cross() -> Any:
    experiment, reader = from_frame(
        as_frame(people()),
        shape="summary",
        unit="unit",
        group="arm",
        design=HALF,
        metrics=THREE,
        plan=PLAN,
    )
    with reader:
        result = run(experiment, reader)
        return {
            backend: {
                "readout": attempt(
                    lambda backend=backend: compact(
                        without(result.readout().to_frame(backend=backend), "retained_family")
                    )
                ),
                "result": attempt(
                    lambda backend=backend: compact(
                        without(result.to_frame(backend=backend), "retained_family")
                    )
                ),
                "summary": attempt(
                    lambda backend=backend: result.to_frame(backend=backend, columns="summary")
                ),
            }
            for backend in ("polars", "pandas", "pyarrow")
        }


def shifted(rows: list[dict[str, Any]], **changes: Callable[[Any], Any]) -> list[dict[str, Any]]:
    return [
        {**row, **{column: change(row[column]) for column, change in changes.items()}}
        for row in rows
    ]


@call(
    "edge.numeric",
    "numeric edges under a plan: large offsets, integers above 2**53, decimals, near overflow",
)
def _edge_numeric() -> Any:
    from decimal import Decimal

    rows = people()
    big = 2**53
    return each(
        {
            "offset_1e9": lambda: analyze(
                shifted(rows, revenue=lambda v: v + 1e9, latency=lambda v: v + 1e9), THREE, PLAN
            ),
            "offset_1e15": lambda: analyze(
                shifted(rows, revenue=lambda v: v + 1e15, latency=lambda v: v + 1e15), THREE, PLAN
            ),
            "integers_above_2_53": lambda: analyze(
                [
                    {
                        **row,
                        "revenue": big + 2 * int(row["revenue"] * 10),
                        "latency": big + 2 * int(row["latency"]),
                    }
                    for row in rows
                ],
                THREE,
                PLAN,
            ),
            "neighbouring_integers_above_2_53": lambda: analyze(
                [
                    {**row, "revenue": big + (index % 3) + (2 if row["arm"] == "treatment" else 0)}
                    for index, row in enumerate(rows)
                ],
                THREE,
                PLAN,
            ),
            "decimals_polars": lambda: read(
                *from_frame(
                    pl.DataFrame(
                        [
                            {
                                **row,
                                "revenue": Decimal(str(row["revenue"])),
                                "latency": Decimal(str(row["latency"])),
                            }
                            for row in rows
                        ],
                        schema_overrides={
                            "revenue": pl.Decimal(20, 4),
                            "latency": pl.Decimal(20, 4),
                        },
                    ),
                    shape="summary",
                    unit="unit",
                    group="arm",
                    design=HALF,
                    metrics=THREE,
                    plan=PLAN,
                )
            ),
            **{
                f"decimals_{backend}": lambda backend=backend: analyze(
                    shifted(
                        rows,
                        revenue=lambda v: Decimal(str(v)),
                        latency=lambda v: Decimal(str(v)),
                    ),
                    THREE,
                    PLAN,
                    backend=backend,
                )
                for backend in ("pandas", "pyarrow")
            },
            "scaled_1e150": lambda: analyze(
                shifted(rows, revenue=lambda v: v * 1e150, latency=lambda v: v * 1e150), THREE, PLAN
            ),
            "scaled_1e300": lambda: analyze(
                shifted(rows, revenue=lambda v: v * 1e300, latency=lambda v: v * 1e300), THREE, PLAN
            ),
            "scaled_1e-150": lambda: analyze(
                shifted(rows, revenue=lambda v: v * 1e-150, latency=lambda v: v * 1e-150),
                THREE,
                AnalysisPlan(
                    primary="revenue",
                    guardrails=[ExperimentMetric(metric="latency", margin_abs=1e-149)],
                ),
            ),
            "scaled_1e-300_absolute_margin": lambda: analyze(
                shifted(rows, revenue=lambda v: v * 1e-300, latency=lambda v: v * 1e-300),
                THREE,
                AnalysisPlan(
                    primary="revenue",
                    guardrails=[ExperimentMetric(metric="latency", margin_abs=1e-299)],
                ),
            ),
            "no_variance_everywhere": lambda: analyze(
                [{**row, "revenue": 10.0, "sessions": 3.0, "latency": 100.0} for row in rows],
                THREE,
                PLAN,
            ),
            "no_variance_but_shifted": lambda: analyze(
                [
                    {
                        **row,
                        "revenue": 11.0 if row["arm"] == "treatment" else 10.0,
                        "sessions": 3.0,
                        "latency": 100.0,
                    }
                    for row in rows
                ],
                THREE,
                PLAN,
            ),
            "two_units_per_arm": lambda: analyze(rows[:4], THREE, PLAN),
            "one_unit_per_arm": lambda: analyze(rows[:2], THREE, PLAN),
        }
    )


@call(
    "edge.row_order",
    "the same units in another row order, and merged from two halves: verdicts do not move",
)
def _edge_row_order() -> Any:
    rows = people()
    scrambled = sorted(rows, key=lambda row: jitter(99, int(row["unit"][1:])))
    return {
        "as_built": analyze(rows, KINDS, PLAN),
        "scrambled": analyze(scrambled, KINDS, PLAN),
        "reversed": analyze(rows[::-1], KINDS, PLAN),
        "halves_swapped": analyze(rows[300:] + rows[:300], KINDS, PLAN),
    }


@call(
    "edge.missing_data",
    "missing values under each missing policy for a primary, a secondary and a guardrail",
)
def _edge_missing() -> Any:
    rows = people()
    holes = [
        {
            **row,
            "revenue": None if index % 7 == 0 else row["revenue"],
            "sessions": None if index % 5 == 0 else row["sessions"],
            "latency": None if index % 11 == 0 else row["latency"],
        }
        for index, row in enumerate(rows)
    ]

    def specs(policy: str) -> list[Any]:
        return [
            MetricSpec(name="revenue", type="mean", preferred_direction="increase", missing=policy),
            MetricSpec(name="sessions", type="mean", missing=policy),
            MetricSpec(name="latency", type="mean", preferred_direction="decrease", missing=policy),
        ]

    return each(
        {
            policy: lambda policy=policy: analyze(holes, specs(policy), PLAN)
            for policy in ("error", "zero", "skip")
        }
    )


# --------------------------------------------------------------------------------------
# Combinations the guides document with other units: one call each. The other unit's own
# options belong to its own reference.
# --------------------------------------------------------------------------------------


def sequenced(
    plan: Callable[[], Any],
    metrics: Any,
    rows: list[dict[str, Any]] | None = None,
    *,
    views: Sequence[Any] = (),
    **binding: Any,
) -> Any:
    """A unit-summary frame whose rows arrive in ``enrolled_on`` order."""
    options: dict[str, Any] = {
        "shape": "summary",
        "unit": "unit",
        "group": "arm",
        "design": HALF,
        "exposure_date": "enrolled_on",
        **binding,
    }
    experiment, reader = from_frame(
        as_frame(people(1200) if rows is None else rows), metrics=metrics, plan=plan(), **options
    )
    return read(experiment, reader, views=views)


@call(
    "combine.sequential_families",
    "sequential inference: e-BH secondaries under always_valid and asymptotic_mean, guardrails",
)
def _combine_sequential() -> Any:
    from increment.estimators import Normal

    rates = [
        MetricSpec(name="converted", type="conversion", preferred_direction="increase"),
        MetricSpec(name="complaints", type="conversion", preferred_direction="decrease"),
    ]
    exact = lambda **fields: AnalysisPlan(  # noqa: E731
        inference=InferenceSpec(kind="always_valid"), **fields
    )
    asymptotic = lambda **fields: AnalysisPlan(  # noqa: E731
        inference=InferenceSpec(kind="asymptotic_mean"), **fields
    )
    return each(
        {
            "always_valid_secondary": lambda: sequenced(lambda: exact(primary="converted"), rates),
            "always_valid_q0p5": lambda: sequenced(
                lambda: exact(primary="converted", q=0.5), rates
            ),
            "always_valid_two_secondaries": lambda: sequenced(lambda: exact(q=0.2), rates),
            "always_valid_guardrail_relative": lambda: sequenced(
                lambda: exact(
                    primary="converted",
                    guardrails=[ExperimentMetric(metric="complaints", margin=0.5)],
                ),
                rates,
            ),
            "always_valid_guardrail_absolute": lambda: sequenced(
                lambda: exact(
                    primary="converted",
                    guardrails=[ExperimentMetric(metric="complaints", margin_abs=0.02)],
                ),
                rates,
            ),
            "always_valid_guardrail_no_margin": lambda: sequenced(
                lambda: exact(primary="converted", guardrails=["complaints"]), rates
            ),
            "always_valid_mean_metric": lambda: sequenced(lambda: exact(primary="revenue"), THREE),
            "asymptotic_three": lambda: sequenced(lambda: asymptotic(primary="revenue"), THREE),
            "asymptotic_guardrail_relative": lambda: sequenced(
                lambda: asymptotic(primary="revenue", guardrails=[LATENCY_REL]), THREE
            ),
            "asymptotic_guardrail_absolute": lambda: sequenced(
                lambda: asymptotic(primary="revenue", guardrails=[LATENCY_ABS]), THREE
            ),
            "asymptotic_one_sided": lambda: sequenced(
                lambda: asymptotic(primary="revenue", alternative="greater"), THREE
            ),
            "asymptotic_two_arms": lambda: sequenced(
                lambda: asymptotic(primary="revenue"),
                THREE,
                people(1200, arms=("control", "t1", "t2"), shifts=SHIFT3),
                design=THIRDS,
            ),
            "asymptotic_view_bh_refused": lambda: sequenced(
                lambda: asymptotic(
                    primary="revenue", view_multiplicity=MultiplicitySpec(correction="bh")
                ),
                THREE,
            ),
            "asymptotic_view_bonferroni": lambda: sequenced(
                lambda: asymptotic(
                    primary="revenue", view_multiplicity=MultiplicitySpec(correction="bonferroni")
                ),
                THREE,
            ),
            "asymptotic_view_none": lambda: sequenced(
                lambda: asymptotic(
                    primary="revenue", view_multiplicity=MultiplicitySpec(correction="none")
                ),
                THREE,
            ),
            "asymptotic_with_prior": lambda: sequenced(
                lambda: asymptotic(primary="revenue"),
                [
                    MetricSpec(
                        name="revenue",
                        type="mean",
                        prior=Normal(mu=0.0, sigma=0.1),
                    ),
                    SESSIONS,
                ],
            ),
        }
    )


def segment_panel(n: int = 600) -> list[dict[str, Any]]:
    """One row per unit on its exposure day, in three countries, over five days."""
    rows = []
    for i in range(n):
        treated = i % 2 == 1
        rows.append(
            {
                "unit": f"u{i:04d}",
                "arm": "treatment" if treated else "control",
                "day": DAY + dt.timedelta(days=i % 5),
                "country": COUNTRIES[(i // 2) % 3],
                "converted": bool(jitter(8, i) < (0.45 if treated else 0.3)),
                "revenue": round(10.0 + 4.0 * jitter(9, i) + (0.8 if treated else 0.0), 3),
            }
        )
    return rows


@call(
    "combine.sequential_segments",
    "predeclared segments under sequential inference: an e-BH breakout family, and a "
    "fixed-roster Bonferroni one, read from a captured checkpoint",
)
def _combine_sequential_segments() -> Any:
    from increment.workflows import capture_sequential

    levels = {"country": COUNTRIES}
    rate = MetricSpec(
        name="converted", type="conversion", preferred_direction="increase", window_days=1
    )
    mean = MetricSpec(name="revenue", type="mean", preferred_direction="increase", window_days=1)

    def one(
        kind: str, metric: Any, *, shape: str = "panel", capture: bool = True, **fields: Any
    ) -> Any:
        dated = (
            {"date": "day", "observation_end": DAY + dt.timedelta(days=5)}
            if shape == "panel"
            else {}
        )
        experiment, reader = from_frame(
            as_frame(segment_panel()),
            shape=shape,
            unit="unit",
            group="arm",
            exposure_date="day",
            design=HALF,
            breakouts=["country"],
            metrics=[metric],
            plan=AnalysisPlan(
                primary=metric.name, inference=InferenceSpec(kind=kind, segments=levels), **fields
            ),
            **dated,
        )
        experiment = experiment.with_views(BY_COUNTRY)
        with reader:
            out: dict[str, Any] = {
                "compiled": attempt(lambda: compiled_decision_plan(experiment, reader))
            }
            if capture:
                capture_sequential(
                    experiment, reader, finalized=True, as_of=DAY + dt.timedelta(days=5)
                )
            result = run(experiment, reader, views=(BY_COUNTRY,))
            out.update(reading(result, experiment, views=(BY_COUNTRY,)))
            return out

    return each(
        {
            "always_valid": lambda: one("always_valid", rate),
            "always_valid_spec_q": lambda: one(
                "always_valid", rate, view_multiplicity=MultiplicitySpec(correction="bh", q=0.3)
            ),
            "always_valid_none": lambda: one(
                "always_valid", rate, view_multiplicity=MultiplicitySpec(correction="none")
            ),
            "asymptotic": lambda: one("asymptotic_mean", mean),
            "asymptotic_q0p3": lambda: one("asymptotic_mean", mean, q=0.3),
            "asymptotic_none": lambda: one(
                "asymptotic_mean", mean, view_multiplicity=MultiplicitySpec(correction="none")
            ),
            "asymptotic_bh_refused": lambda: one(
                "asymptotic_mean", mean, view_multiplicity=MultiplicitySpec(correction="bh")
            ),
            "without_capture": lambda: one("always_valid", rate, capture=False),
            "unit_summary_refused": lambda: one(
                "always_valid", rate, shape="summary", capture=False
            ),
        }
    )


@call(
    "combine.methods_under_roles",
    "CUPED, a fixed winsor cap, a prior and a finite-sample conversion under plan roles",
)
def _combine_methods() -> Any:
    from increment import Winsorization
    from increment.estimators import Normal, RelativeLiftPrior

    cuped = Method.cuped(covariates="revenue_pre")
    return each(
        {
            "cuped_primary_and_guardrail": lambda: analyze(
                people(),
                [
                    MetricSpec(
                        name="revenue",
                        type="mean",
                        preferred_direction="increase",
                        decision_method=cuped,
                    ),
                    SESSIONS,
                    MetricSpec(
                        name="latency",
                        type="mean",
                        preferred_direction="decrease",
                        decision_method=cuped,
                    ),
                ],
                PLAN,
            ),
            "cuped_secondaries": lambda: analyze(
                people(),
                [
                    REVENUE,
                    MetricSpec(name="sessions", type="mean", decision_method=cuped),
                    MetricSpec(name="latency", type="mean", decision_method=cuped),
                ],
                AnalysisPlan(primary="revenue"),
            ),
            "winsor_cap": lambda: analyze(
                people(),
                [
                    MetricSpec(
                        name="revenue",
                        type="mean",
                        preferred_direction="increase",
                        winsorization=Winsorization(upper_value=13.0),
                    ),
                    MetricSpec(
                        name="sessions", type="mean", winsorization=Winsorization(upper_value=4.5)
                    ),
                    LATENCY,
                ],
                PLAN,
            ),
            "prior_secondary_stays_member": lambda: analyze(
                people(),
                [
                    REVENUE,
                    MetricSpec(name="sessions", type="mean", prior=Normal(mu=0.0, sigma=0.05)),
                    MetricSpec(name="latency", type="mean"),
                ],
                AnalysisPlan(primary="revenue"),
            ),
            "relative_prior_primary": lambda: analyze(
                people(),
                [
                    MetricSpec(
                        name="revenue",
                        type="mean",
                        preferred_direction="increase",
                        prior=RelativeLiftPrior(distribution=Normal(mu=0.0, sigma=0.05)),
                    ),
                    SESSIONS,
                    LATENCY,
                ],
                PLAN,
            ),
            "prior_with_absolute_guardrail": lambda: analyze(
                people(),
                [
                    REVENUE,
                    SESSIONS,
                    MetricSpec(
                        name="latency",
                        type="mean",
                        preferred_direction="decrease",
                        prior=RelativeLiftPrior(distribution=Normal(mu=0.0, sigma=0.05)),
                    ),
                ],
                AnalysisPlan(primary="revenue", guardrails=[LATENCY_ABS]),
            ),
            "finite_sample_conversion_roles": lambda: analyze(
                people(120),
                [
                    MetricSpec(
                        name="converted",
                        type="conversion",
                        preferred_direction="increase",
                        decision_method=Method(
                            name="unadjusted", conversion_inference="finite_sample"
                        ),
                    ),
                    MetricSpec(
                        name="complaints",
                        type="conversion",
                        preferred_direction="decrease",
                        decision_method=Method(
                            name="unadjusted", conversion_inference="finite_sample"
                        ),
                    ),
                    SESSIONS,
                ],
                AnalysisPlan(
                    primary="converted",
                    guardrails=[ExperimentMetric(metric="complaints", margin_abs=0.1)],
                ),
            ),
            "quantile_secondaries_two_arms": lambda: analyze(
                people(900, arms=("control", "t1", "t2"), shifts=SHIFT3),
                [
                    REVENUE,
                    MEDIAN,
                    MetricSpec(
                        name="sessions_p50", type="quantile", value_column="sessions", quantile=0.5
                    ),
                ],
                AnalysisPlan(primary="revenue"),
                design=THIRDS,
            ),
            "clustered_roles": lambda: analyze(
                people(), [REVENUE, PER_VISIT, LATENCY], PLAN, cluster="cluster", control="control"
            ),
        }
    )


def nudged(n: int = 800) -> list[dict[str, Any]]:
    """An encouragement frame: the nudge raises uptake, and uptake raises revenue."""
    rows = people(n, shifts=QUIET)
    for index, row in enumerate(rows):
        taken = row["arm"] == "treatment" and jitter(31, index) < 0.7
        row["clicked"] = bool(taken)
        row["revenue"] = round(row["revenue"] + (1.5 if taken else 0.0), 4)
    return rows


@call(
    "combine.encouragement",
    "an encouragement design under plan roles: guardrail margins, BH secondaries, view correction",
)
def _combine_encouragement() -> Any:
    from increment import Encouragement, ExclusionRestriction, UptakeSpec

    design = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="clicked"),
        one_sided=True,
        allocation={"control": 0.5, "treatment": 0.5},
        allocation_scheme="independent",
        exclusion_restriction=ExclusionRestriction(
            justification="the prompt affects revenue only through clicks"
        ),
    )

    def one(plan: Callable[[], Any], **binding: Any) -> Any:
        experiment, reader = from_frame(
            as_frame(nudged()),
            shape="summary",
            unit="unit",
            group="arm",
            design=design,
            metrics=THREE,
            plan=plan(),
            **binding,
        )
        return read(experiment, reader)

    return each(
        {
            "roles": lambda: one(lambda: PLAN),
            "guardrail_absolute": lambda: one(
                lambda: AnalysisPlan(primary="revenue", guardrails=[LATENCY_ABS])
            ),
            "secondaries_only": lambda: one(lambda: AnalysisPlan(q=0.2)),
            "view_bh_refused": lambda: one(
                lambda: AnalysisPlan(
                    primary="revenue", view_multiplicity=MultiplicitySpec(correction="bh")
                )
            ),
            "view_none": lambda: one(
                lambda: AnalysisPlan(
                    primary="revenue", view_multiplicity=MultiplicitySpec(correction="none")
                )
            ),
            "sequential_margin_refused": lambda: one(
                lambda: AnalysisPlan(
                    primary="revenue",
                    guardrails=[LATENCY_REL],
                    inference=InferenceSpec(kind="asymptotic_mean"),
                ),
                exposure_date="enrolled_on",
            ),
            "sequential_guardrail_no_margin": lambda: one(
                lambda: AnalysisPlan(
                    primary="revenue",
                    guardrails=["latency"],
                    inference=InferenceSpec(kind="asymptotic_mean"),
                ),
                exposure_date="enrolled_on",
            ),
        }
    )


def chosen(n: int = 900) -> list[dict[str, Any]]:
    """Units that opted in more often the longer their tenure; tenure also raises revenue."""
    rows = people(n, shifts=QUIET)
    for index, row in enumerate(rows):
        tenure = round(10.0 * jitter(41, index), 3)
        opted = jitter(42, index) < 0.25 + 0.05 * tenure
        row["tenure"] = tenure
        row["arm"] = "opted_in" if opted else "control"
        row["revenue"] = round(row["revenue"] + 0.2 * tenure + (0.6 if opted else 0.0), 4)
    return rows


@call(
    "combine.observational",
    "an observational design under plan roles: absolute margins run, relative margins refuse",
)
def _combine_observational() -> Any:
    from increment import AdjustmentSet, Observational

    design = Observational(
        control_group="control", adjustment=AdjustmentSet(covariates=("tenure",))
    )

    def one(plan: Callable[[], Any], views: Sequence[Any] = (), **binding: Any) -> Any:
        experiment, reader = from_frame(
            as_frame(chosen()),
            shape="summary",
            unit="unit",
            group="arm",
            design=design,
            metrics=THREE,
            plan=plan(),
            **binding,
        )
        return read(experiment, reader, views=views)

    return each(
        {
            "roles_absolute_margin": lambda: one(
                lambda: AnalysisPlan(primary="revenue", guardrails=[LATENCY_ABS])
            ),
            "relative_margin_refused": lambda: one(lambda: PLAN),
            "secondaries_only": lambda: one(lambda: AnalysisPlan()),
            "breakout_refused": lambda: one(
                lambda: AnalysisPlan(primary="revenue"), views=(BY_COUNTRY,), breakouts=["country"]
            ),
            "sequential_refused": lambda: one(
                lambda: AnalysisPlan(
                    primary="revenue", inference=InferenceSpec(kind="asymptotic_mean")
                ),
                exposure_date="enrolled_on",
            ),
        }
    )


# --------------------------------------------------------------------------------------
# A saved plan read back: a moments export carries its compiled plan.
# --------------------------------------------------------------------------------------


@call(
    "state.moments_stored_plan",
    "a moments export keeps its compiled plan: reopened without a plan it decides under the "
    "stored one; another plan replaces it; an edited or stale stored plan is refused",
)
def _state_moments_plan() -> Any:
    rows = exported_moments(ingress_units(), definitions_yaml(INGRESS_PLAN_YAML))
    stored = rows[0]["decision_plan"]

    def reopened(given: list[dict[str, Any]], plan: Any = None) -> Any:
        experiment, reader = from_moments(
            given, metrics=INGRESS_METRICS, design=HALF, plan=plan, experiment_id="exp"
        )
        return read(experiment, reader)

    def replaced(text: Any) -> list[dict[str, Any]]:
        return [{**row, "decision_plan": text} for row in rows]

    def edited(change: Callable[[dict[str, Any]], Any]) -> list[dict[str, Any]]:
        payload = json.loads(stored)
        change(payload)
        return replaced(json.dumps(payload, sort_keys=True, separators=(",", ":")))

    def procedure(name: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
        return lambda payload: payload["procedures"][name]

    edits: dict[str, Callable[[dict[str, Any]], Any]] = {
        "q": lambda p: p.update(q=0.5),
        "alpha": lambda p: p.update(alpha=0.2),
        "alpha_out_of_range": lambda p: p.update(alpha=1.5),
        "guardrail_null_zero": lambda p: procedure("latency")(p).update(null_lift=0.0),
        "guardrail_absolute": lambda p: (
            procedure("latency")(p).pop("null_lift"),
            procedure("latency")(p).update(
                axis="absolute", scale="absolute", kind="absolute", null_abs=2.0
            ),
        ),
        "guardrail_null_below_minus_one": lambda p: procedure("latency")(p).update(null_lift=-2.0),
        "role_swapped": lambda p: procedure("sessions")(p).update(role="primary"),
        "procedure_removed": lambda p: p["procedures"].pop("sessions"),
        "procedure_key_mismatch": lambda p: p["procedures"].update(
            {"renamed": p["procedures"].pop("sessions")}
        ),
        "unknown_field": lambda p: p.update(holm=True),
        "unknown_alternative": lambda p: procedure("revenue")(p).update(alternative="both"),
        "one_sided_alpha": lambda p: procedure("latency")(p).update(alpha=0.7),
        "family_q_removed": lambda p: procedure("sessions")(p)["family"]["family"].pop("q"),
        "family_q_differs": lambda p: procedure("sessions")(p)["family"]["family"].update(q=0.3),
        "family_correction_unknown": lambda p: procedure("sessions")(p)["family"]["family"].update(
            correction="holm"
        ),
        "family_guarantee_mismatch": lambda p: procedure("sessions")(p)["family"]["family"].update(
            guarantee="fwer"
        ),
        "family_none_with_member": lambda p: procedure("revenue")(p)["family"].update(member=True),
        "family_q_on_bonferroni": lambda p: p["view_policies"]["randomized_breakout"].update(q=0.1),
        "view_policy_removed": lambda p: p["view_policies"].pop("asof"),
        "method_unknown": lambda p: procedure("revenue")(p)["decision_method"].update(name="magic"),
        "method_cuped_covariates": lambda p: procedure("revenue")(p)["decision_method"].update(
            name="cuped", variance_reduction="cuped", covariates=[{"column": "pre"}]
        ),
        "method_without_conversion_inference": lambda p: [
            item["decision_method"].pop("conversion_inference") for item in p["procedures"].values()
        ],
        "favorable_side_removed": lambda p: [
            item.pop("favorable_side", None) for item in p["procedures"].values()
        ],
        "favorable_side_flipped": lambda p: procedure("revenue")(p).update(favorable_side="less"),
        "inference_always_valid": lambda p: p.update(inference={"kind": "always_valid"}),
        "inference_unknown": lambda p: p.update(inference={"kind": "group_sequential"}),
        "path_frame": lambda p: p.update(path="frame"),
        "path_unknown": lambda p: p.update(path="lakehouse"),
        "wire_version_one": lambda p: p.update(wire_version=1),
        "wire_version_three": lambda p: p.update(wire_version=3),
        "wire_version_nine": lambda p: p.update(wire_version=9),
        "wire_version_removed": lambda p: p.pop("wire_version", None),
        "prior_on_secondary": lambda p: procedure("sessions")(p).update(
            prior={"mu": 0.0, "sigma": 0.1}, prior_is_global=False
        ),
        "compliance_without_registration": lambda p: p.update(
            compliance={"alpha": "1/100", "family": True}
        ),
        "declared_false": lambda p: p.update(declared=False),
    }
    cases: dict[str, Callable[[], Any]] = {
        "stored_plan": lambda: json.loads(stored),
        "without_plan": lambda: reopened(rows),
        "with_same_plan": lambda: reopened(rows, ingress_plan()),
        "with_other_plan": lambda: reopened(
            rows,
            AnalysisPlan(primary="revenue", guardrails=[LATENCY_ABS], q=0.5, alternative="greater"),
        ),
        "stored_plan_absent": lambda: reopened(replaced(None)),
        "stored_plan_absent_with_plan": lambda: reopened(replaced(None), ingress_plan()),
        "rows_disagree": lambda: reopened([rows[0], *edited(lambda p: p.update(q=0.5))[1:]]),
        "not_json": lambda: reopened(replaced("{not json")),
        "json_array": lambda: reopened(replaced("[]")),
        "json_number": lambda: reopened(replaced("7")),
        "empty_text": lambda: reopened(replaced("")),
        "duplicate_key": lambda: reopened(replaced('{"alpha":0.05,' + stored[1:])),
        "not_text": lambda: reopened(replaced(7)),
    }
    cases.update(
        {
            f"edited_{name}": lambda change=change: reopened(edited(change))
            for name, change in edits.items()
        }
    )
    return each(cases)


# --------------------------------------------------------------------------------------
# Directed cases: one behaviour each, added where the calls above were thin.
# --------------------------------------------------------------------------------------


@call(
    "directed.direction_not_established",
    "a clustered primary whose relative set is disconnected rejects on both sides of its null",
)
def _directed_split() -> Any:
    def moved(offset: float) -> list[dict[str, Any]]:
        return [
            {
                **row,
                "revenue": round(
                    row["revenue"] - (offset if row["arm"] == "control" else offset - 3.0), 4
                ),
            }
            for row in people()
        ]

    return each(
        {
            f"control_mean_offset_{tag(offset)}": lambda offset=offset: analyze(
                moved(offset),
                [REVENUE],
                AnalysisPlan(primary="revenue"),
                cluster="cluster",
                control="control",
            )
            for offset in (12.0, 12.1, 12.2, 12.5)
        }
    )


@call(
    "directed.nonpositive_means_under_roles",
    "a non-positive arm mean: a primary decides on its additive interval, a relative guardrail "
    "has no construction, an absolute guardrail decides",
)
def _directed_nonpositive() -> Any:
    low = [{**row, "revenue": row["revenue"] - 14.0} for row in people()]
    reversed_sign = [
        {**row, "revenue": row["revenue"] - (12.5 if row["arm"] == "control" else 9.0)}
        for row in people()
    ]
    late = [{**row, "latency": row["latency"] - 106.0} for row in people()]
    return each(
        {
            "primary_both_arms_negative": lambda: analyze(low, THREE, PLAN),
            "primary_control_negative": lambda: analyze(reversed_sign, THREE, PLAN),
            "primary_negative_one_sided": lambda: analyze(
                low, THREE, AnalysisPlan(primary="revenue", alternative="greater")
            ),
            "guardrail_relative_margin": lambda: analyze(late, THREE, PLAN),
            "guardrail_absolute_margin": lambda: analyze(
                late, THREE, AnalysisPlan(primary="revenue", guardrails=[LATENCY_ABS])
            ),
        }
    )


@call(
    "directed.conversion_delta_route",
    "dense conversion rows (delta route): exploratory selection reads their composite p-value",
)
def _directed_conversion_delta() -> Any:
    rows = people(60000, shifts={"treatment": {"converted": 0.01, "complaints": 0.0}})
    return {
        "exploratory": explore(lambda: finished(rows, [CONVERTED, COMPLAINTS])),
        "secondaries": analyze(
            rows, [REVENUE, CONVERTED, COMPLAINTS], AnalysisPlan(primary="revenue")
        ),
    }


@call(
    "directed.exploratory_constructions_refused",
    "rows whose interval cannot be reissued: percentile-winsorized, LATE, additive without alpha",
)
def _directed_constructions() -> Any:
    from increment import (
        AdjustmentSet,
        Encouragement,
        ExclusionRestriction,
        Observational,
        UptakeSpec,
        Winsorization,
    )
    from increment.estimators import Normal

    capped = MetricSpec(
        name="revenue", type="mean", winsorization=Winsorization(upper_percentile=0.95)
    )
    design = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="clicked"),
        one_sided=True,
        exclusion_restriction=ExclusionRestriction(justification="only through clicks"),
    )
    negative = [{**row, "sessions": row["sessions"] - 4.5} for row in people()]
    observed = Observational(
        control_group="control", adjustment=AdjustmentSet(covariates=("tenure",))
    )

    def stale(**fields: Any) -> list[Any]:
        return [row.model_copy(update=fields) for row in finished(negative, [SESSIONS])]

    def without_lift_field(**fields: Any) -> list[Any]:
        rows = finished(people(), [REVENUE])
        return [row.model_copy(update={"lift": row.lift.model_copy(update=fields)}) for row in rows]

    return each(
        {
            "percentile_winsorized": lambda: explore(
                lambda: finished(people(), [capped, SESSIONS])
            ),
            "encouragement_rows": lambda: explore(
                lambda: finished(nudged(), [REVENUE], design=design)
            ),
            "additive_without_alpha": lambda: explore(lambda: stale(abs_alpha=None)),
            "additive_with_alpha": lambda: explore(lambda: stale()),
            "interval_without_alpha": lambda: explore(lambda: without_lift_field(alpha=None)),
            "interval_without_statistics": lambda: explore(lambda: without_lift_field(log_se=None)),
            "open_sided_interval": lambda: explore(lambda: without_lift_field(open_side="upper")),
            "observational_rows": lambda: explore(
                lambda: finished(chosen(), [REVENUE, SESSIONS], design=observed)
            ),
            "observational_additive_rows": lambda: explore(
                lambda: finished(
                    chosen(),
                    [REVENUE, SESSIONS],
                    design=observed,
                    options={"value_scale": {"revenue": "absolute", "sessions": "absolute"}},
                )
            ),
            "prior_rows": lambda: explore(
                lambda: finished(
                    people(),
                    [
                        MetricSpec(
                            name="revenue",
                            type="mean",
                            prior=Normal(mu=0.0, sigma=0.05),
                        ),
                        SESSIONS,
                    ],
                )
            ),
        }
    )


@call(
    "directed.switchback_saved_and_logged",
    "a switchback run keeps no decision plan: it saves, refuses a log, and cannot be re-decided",
)
def _directed_switchback_store() -> Any:
    from increment.estimators import (
        IndependentBernoulliOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )

    def experiment_and_reader() -> tuple[Any, Any]:
        return from_switchback_frame(
            pl.DataFrame(switchback_rows()),
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics=[REVENUE, LATENCY],
            identification=Randomized(
                control_group="control", allocation={"control": 0.5, "treatment": 0.5}
            ),
            assignment=SwitchbackAssignment(
                sequence=IndependentBernoulliOrder(probability_ct=0.5),
                window=SwitchbackWindow(
                    washout_steps=0, observation_steps=1, carryover_order=0, burnout_steps=0
                ),
            ),
            plan=AnalysisPlan(
                primary="revenue", guardrails=[ExperimentMetric(metric="latency", margin_abs=5.0)]
            ),
            experiment_id="exp",
        )

    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as directory:
        store = ParquetResultsStore(Path(directory) / "runs")
        experiment, reader = experiment_and_reader()
        with reader:
            memory = run(experiment, reader, run_id="run-0")
            out["in_memory"] = attempt(lambda: decided(memory))
            out["logged"] = attempt(
                lambda: run(experiment, reader, run_id="run-1", decision_log=DecisionLog())
            )
            saved = attempt_run = None
            try:
                saved = run(experiment, reader, run_id="run-2", results_store=store)
            except Exception as error:
                attempt_run = {"$raised": raised(error)}
            out["saved"] = attempt_run if saved is None else attempt(lambda: decided(saved))
            if saved is not None:
                out["reopened"] = attempt(
                    lambda: RunResult.from_handle(
                        store.open_run("exp", saved.run.analysis_spec_hash, "run-2"),
                        registration=experiment.registration,
                    )
                )
        out["pickle"] = attempt(
            lambda: pickle.loads(pickle.dumps(memory)).decisions == memory.decisions
        )
    return out


@call(
    "directed.logged_asof_and_registered_families",
    "the alpha a logged family spends: an as-of Bonferroni family, a registered sequential "
    "e-BH family, and a registered Bonferroni breakout",
)
def _directed_logged_budgets() -> Any:
    from increment.workflows import capture_sequential

    def logged(
        experiment: Any, reader: Any, *, views: Sequence[Any] = (), capture: bool = False
    ) -> Any:
        with tempfile.TemporaryDirectory() as directory, reader:
            store = ParquetResultsStore(Path(directory) / "runs")
            log = DecisionLog(path=Path(directory) / "decisions.jsonl")
            if views:
                experiment = experiment.with_views(*views)
            options: dict[str, Any] = {}
            if capture:
                capture_sequential(
                    experiment, reader, finalized=True, as_of=DAY + dt.timedelta(days=5)
                )
                options["views"] = tuple(views)
            result = run(
                experiment, reader, run_id="run-1", results_store=store, decision_log=log, **options
            )

            def open_run(experiment_id: str, run_id: str) -> Any:
                return store.open_run(experiment_id, result.run.analysis_spec_hash, run_id)

            return {
                "events": [event_record(event) for event in log.events],
                "program": result.decisions.program,
                "replayed": attempt(
                    lambda: [
                        decisions == result.decisions
                        for decisions in log.replay(open_run, experiment.registration)
                    ]
                ),
            }

    def asof(spec: str, **fields: Any) -> Any:
        return logged(
            *from_frame(
                as_frame(panel()),
                shape="panel",
                unit="unit",
                group="arm",
                date="day",
                exposure_date="exposed",
                design=HALF,
                metrics=THREE,
                plan=view_plan(SPECS[spec], **fields),
                breakouts=["country"],
                experiment_id="exp",
            ),
            views=(ASOF_BY_COUNTRY,),
        )

    def sequential(kind: str, metrics: Any, primary: str) -> Any:
        return logged(
            *from_frame(
                as_frame(people(1200)),
                shape="summary",
                unit="unit",
                group="arm",
                design=HALF,
                exposure_date="enrolled_on",
                metrics=metrics,
                plan=AnalysisPlan(primary=primary, q=0.2, inference=InferenceSpec(kind=kind)),
                experiment_id="exp",
            )
        )

    def segments(kind: str, metric: Any) -> Any:
        return logged(
            *from_frame(
                as_frame(segment_panel()),
                shape="panel",
                unit="unit",
                group="arm",
                date="day",
                exposure_date="day",
                observation_end=DAY + dt.timedelta(days=5),
                design=HALF,
                breakouts=["country"],
                metrics=[metric],
                plan=AnalysisPlan(
                    primary=metric.name,
                    inference=InferenceSpec(kind=kind, segments={"country": COUNTRIES}),
                ),
                experiment_id="exp",
            ),
            views=(BY_COUNTRY,),
            capture=True,
        )

    rates = [
        MetricSpec(name="converted", type="conversion", preferred_direction="increase"),
        MetricSpec(name="complaints", type="conversion", preferred_direction="decrease"),
    ]
    return each(
        {
            "asof_bonferroni": lambda: asof("bonferroni"),
            "asof_bonferroni_alpha_0p2": lambda: asof("bonferroni", alpha=0.2),
            "asof_bonferroni_two_primaries": lambda: asof(
                "bonferroni", primary=("revenue", "sessions")
            ),
            "asof_none": lambda: asof("none"),
            "always_valid_secondary": lambda: sequential("always_valid", rates, "converted"),
            "asymptotic_secondary": lambda: sequential("asymptotic_mean", THREE[:2], "revenue"),
            "always_valid_segments": lambda: segments(
                "always_valid",
                MetricSpec(
                    name="converted",
                    type="conversion",
                    preferred_direction="increase",
                    window_days=1,
                ),
            ),
            "asymptotic_segments": lambda: segments(
                "asymptotic_mean",
                MetricSpec(
                    name="revenue", type="mean", preferred_direction="increase", window_days=1
                ),
            ),
        }
    )


@call(
    "directed.plan_edges_other_designs",
    "plan rules met through other routes: a quantile under always_valid, CUPED under "
    "sequential inference, an encouragement breakout, an observational as-of view",
)
def _directed_plan_edges() -> Any:
    from increment import (
        AdjustmentSet,
        Encouragement,
        ExclusionRestriction,
        Observational,
        UptakeSpec,
    )

    cuped = Method.cuped(covariates="revenue_pre")
    encouraged = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="clicked"),
        one_sided=True,
        allocation={"control": 0.5, "treatment": 0.5},
        allocation_scheme="independent",
        exclusion_restriction=ExclusionRestriction(justification="only through clicks"),
    )
    observed = Observational(
        control_group="control", adjustment=AdjustmentSet(covariates=("tenure",))
    )

    def encouragement(plan: Callable[[], Any], views: Sequence[Any] = (), **binding: Any) -> Any:
        experiment, reader = from_frame(
            as_frame(nudged()),
            shape="summary",
            unit="unit",
            group="arm",
            design=encouraged,
            metrics=[
                MetricSpec(
                    name="revenue",
                    type="mean",
                    preferred_direction="increase",
                    **binding.pop("spec", {}),
                ),
                SESSIONS,
            ],
            plan=plan(),
            breakouts=["country"],
            **binding,
        )
        return read(experiment, reader, views=views)

    def observational_asof() -> Any:
        rows = [{**row, "day": DAY} for row in chosen()]
        experiment, reader = from_frame(
            as_frame(rows),
            shape="panel",
            unit="unit",
            group="arm",
            date="day",
            exposure_date="day",
            design=observed,
            metrics=THREE,
            plan=AnalysisPlan(primary="revenue"),
        )
        return read(experiment, reader, views=(View.asof(),))

    return each(
        {
            "quantile_secondary_always_valid": lambda: sequenced(
                lambda: AnalysisPlan(
                    primary="converted", inference=InferenceSpec(kind="always_valid")
                ),
                [MetricSpec(name="converted", type="conversion"), MEDIAN],
            ),
            "cuped_under_asymptotic": lambda: sequenced(
                lambda: AnalysisPlan(
                    primary="revenue", inference=InferenceSpec(kind="asymptotic_mean")
                ),
                [MetricSpec(name="revenue", type="mean", decision_method=cuped), SESSIONS],
            ),
            "cuped_sensitivity_under_asymptotic": lambda: sequenced(
                lambda: AnalysisPlan(
                    primary="revenue", inference=InferenceSpec(kind="asymptotic_mean")
                ),
                [MetricSpec(name="revenue", type="mean", sensitivity_methods=(cuped,)), SESSIONS],
            ),
            "encouragement_breakout": lambda: encouragement(
                lambda: AnalysisPlan(primary="revenue"), views=(BY_COUNTRY,)
            ),
            "encouragement_breakout_none": lambda: encouragement(
                lambda: AnalysisPlan(
                    primary="revenue", view_multiplicity=MultiplicitySpec(correction="none")
                ),
                views=(BY_COUNTRY,),
            ),
            "encouragement_cuped_sequential": lambda: encouragement(
                lambda: AnalysisPlan(
                    primary="revenue", inference=InferenceSpec(kind="asymptotic_mean")
                ),
                exposure_date="enrolled_on",
                spec={"decision_method": cuped},
            ),
            "observational_asof": observational_asof,
        }
    )


@call(
    "directed.exploratory_metrics_in_views",
    "definitions: exploratory metrics added to breakout and as-of views, and on a frame",
)
def _directed_exploratory_views() -> Any:
    units = ingress_units()
    text = definitions_yaml(INGRESS_PLAN_YAML)
    extra = {"exploratory_metrics": ["extra"]}

    def frame_listing() -> Any:
        experiment, reader = from_frame(
            as_frame(units),
            shape="summary",
            unit="unit",
            group="arm",
            design=HALF,
            metrics=INGRESS_METRICS,
        )
        return available_metrics(experiment, reader)

    return each(
        {
            "asof": lambda: through_definitions(
                units, text, views=(View.asof(),), options=extra, compiled=False
            ),
            "daily": lambda: through_definitions(
                units, text, views=(View.daily(),), options=extra, compiled=False
            ),
            "available_metrics_on_a_frame": frame_listing,
        }
    )


@call(
    "directed.p_value_on_the_threshold",
    "a secondary whose p-value equals the BH threshold is selected; one step below it is not",
)
def _directed_on_threshold() -> Any:
    metrics = [REVENUE, SESSIONS]
    first = finished(people(), metrics, AnalysisPlan(primary="revenue"))
    p = next(row.p_value() for row in first if row.metric == "sessions")
    below = float(np.nextafter(p, 0.0))
    # With one secondary the threshold is q itself, so q is set to that row's own p-value.
    return {
        "p_value": p,
        **each(
            {
                "q_equal_to_p": lambda: analyze(
                    people(), metrics, AnalysisPlan(primary="revenue", q=p)
                ),
                "q_one_step_below_p": lambda: analyze(
                    people(), metrics, AnalysisPlan(primary="revenue", q=below)
                ),
                "exploratory_q_equal_to_p": lambda: explore(
                    lambda: finished(people(), [SESSIONS]), q=p
                ),
                "exploratory_q_one_step_below_p": lambda: explore(
                    lambda: finished(people(), [SESSIONS]), q=below
                ),
            }
        ),
    }


@call(
    "directed.clustered_margins",
    "clustered rows tested against a shifted null: guardrail margins on each side of "
    "certification, and a margin on a member of the secondary family",
)
def _directed_clustered_margins() -> Any:
    def clustered(plan: Any, metrics: Any = THREE) -> Any:
        return analyze(people(), metrics, plan, cluster="cluster", control="control")

    cases: dict[str, Callable[[], Any]] = {
        f"guardrail_margin_{tag(margin)}": lambda margin=margin: clustered(
            AnalysisPlan(
                primary="revenue", guardrails=[ExperimentMetric(metric="latency", margin=margin)]
            )
        )
        for margin in (0.004, 0.008, 0.01, 0.05)
    }
    cases["secondary_margin"] = lambda: clustered(
        AnalysisPlan(
            primary="revenue",
            secondaries=[ExperimentMetric(metric="latency", margin=0.01), "sessions"],
        )
    )
    cases["ratio_guardrail"] = lambda: clustered(
        AnalysisPlan(
            primary="revenue",
            guardrails=[ExperimentMetric(metric="orders_per_visit", margin=0.2)],
        ),
        [REVENUE, PER_VISIT],
    )
    return each(cases)


@call(
    "directed.exploratory_rows_without_evidence",
    "finished rows without usable evidence: a legacy prior row refuses; a clustered row with "
    "zero relative variance and outcome-excluded segments count as non-rejections",
)
def _directed_exploratory_without_evidence() -> Any:
    from increment.estimators import Normal

    def legacy_prior_rows() -> list[Any]:
        spec = MetricSpec(name="revenue", type="mean", prior=Normal(mu=0.0, sigma=0.05))
        rows = finished(people(), [spec, SESSIONS])
        return [
            rows[0].model_copy(update={"sampling_available": None, "prior_shrunk": True}),
            rows[1],
        ]

    def clustered_zero_rows() -> list[Any]:
        experiment, reader = from_frame(
            clustered_zero_frame(),
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            cluster="cluster",
            metrics=[MetricSpec(name=name, type="mean") for name in ("zero", "strong")],
        )
        with reader:
            return list(run(experiment, reader).readout())

    def excluded_segments() -> list[Any]:
        rows = [
            {
                **row,
                "sessions": 3.0 if row["country"] == "GB" else row["sessions"],
                "latency": row["latency"] - (120.0 if row["country"] == "DE" else 0.0),
            }
            for row in people()
        ]
        return loose(rows, THREE)[1]

    return each(
        {
            "legacy_prior_rows": lambda: explore(legacy_prior_rows),
            "clustered_zero_variance": lambda: explore(clustered_zero_rows),
            "outcome_excluded_segments": lambda: explore(excluded_segments),
        }
    )


@call(
    "directed.stored_plan_versions",
    "a moments export whose stored plan carries an older wire version, or a switchback's path "
    "or procedure kind",
)
def _directed_older_wire() -> Any:
    rows = exported_moments(ingress_units(), definitions_yaml(INGRESS_PLAN_YAML))

    def reopened(change: Callable[[dict[str, Any]], Any]) -> Any:
        payload = json.loads(rows[0]["decision_plan"])
        payload["wire_version"] = 2
        change(payload)
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        experiment, reader = from_moments(
            [{**row, "decision_plan": text} for row in rows],
            metrics=INGRESS_METRICS,
            design=HALF,
            experiment_id="exp",
        )
        return read(experiment, reader)

    def without_conversion_inference(payload: dict[str, Any]) -> None:
        for procedure in payload["procedures"].values():
            procedure["decision_method"].pop("conversion_inference")

    def contrast_procedure(payload: dict[str, Any]) -> None:
        payload["wire_version"] = 4
        payload["procedures"]["revenue"] = {
            "kind": "contrast",
            "metric": "revenue",
            "role": "primary",
            "alternative": "two-sided",
            "null_abs": 0.0,
            "alpha": 0.05,
        }

    return each(
        {
            "version_two": lambda: reopened(lambda payload: None),
            "version_two_without_conversion_inference": lambda: reopened(
                without_conversion_inference
            ),
            "version_two_with_covariates": lambda: reopened(
                lambda payload: payload["procedures"]["revenue"]["decision_method"].update(
                    name="cuped", variance_reduction="cuped", covariates=["pre"]
                )
            ),
            "contrast_path": lambda: reopened(
                lambda payload: payload.update(wire_version=4, path="frame/contrast")
            ),
            "contrast_procedure_in_an_arm_plan": lambda: reopened(contrast_procedure),
        }
    )


@call(
    "directed.two_faults_in_a_plan",
    "which refusal wins when a plan holds two faults, in one declaration and against the metrics",
)
def _directed_two_faults() -> Any:
    faults: dict[str, dict[str, Any]] = {
        "alpha_and_q": {"alpha": 2.0, "q": 2.0},
        "q_and_alternative": {"q": 0.0, "alternative": "both"},
        "alpha_and_unknown_field": {"alpha": 2.0, "holm": True},
        "alternative_and_repeated_metric": {
            "alternative": "both",
            "primary": ("revenue", "revenue"),
        },
        "two_roles_and_repeated": {
            "primary": "revenue",
            "secondaries": ["sessions", "sessions", "revenue"],
        },
        "unknown_metric_and_direction": {
            "primary": "nope",
            "guardrails": [ExperimentMetric(metric="sessions", margin=0.05)],
        },
        "direction_and_side": {
            "primary": "latency",
            "alternative": "greater",
            "guardrails": [ExperimentMetric(metric="sessions", margin=0.05)],
        },
        "side_and_leftovers": {
            "primary": "latency",
            "alternative": "greater",
            "secondaries": ["revenue"],
        },
        "prior_and_leftovers": {
            "primary": ExperimentMetric(metric="revenue", prior={"mu": 0.0, "sigma": 0.1}),
            "secondaries": ["sessions"],
        },
        "leftovers_and_no_margin": {
            "primary": "revenue",
            "secondaries": [],
            "guardrails": ["latency"],
        },
        "large_margin_and_no_margin": {
            "primary": ExperimentMetric(metric="revenue", margin=1.5),
            "guardrails": ["latency"],
        },
        "undirected_margin_and_no_margin": {
            "primary": "revenue",
            "secondaries": [ExperimentMetric(metric="sessions", margin=0.05)],
            "guardrails": ["latency"],
        },
        "level_and_no_margin": {
            "alpha": 0.6,
            "alternative": "greater",
            "primary": "revenue",
            "guardrails": ["latency"],
        },
    }
    return each(
        {
            name: lambda fields=fields: analyze(people(), THREE, plan_of(**fields))
            for name, fields in faults.items()
        }
        | {
            "both_margins_one_negative": lambda: ExperimentMetric(
                metric="latency", margin=-0.05, margin_abs=2.0
            ),
            "unknown_field_and_no_metric": lambda: ExperimentMetric(margin=0.05, tolerance=1.0),
            "margin_on_a_neutral_metric": lambda: analyze(
                people(),
                [
                    REVENUE,
                    MetricSpec(name="sessions", type="mean", preferred_direction="neutral"),
                    LATENCY,
                ],
                plan_of(
                    primary="revenue",
                    secondaries=["latency", ExperimentMetric(metric="sessions", margin=0.05)],
                ),
            ),
            "margin_abs_without_direction": lambda: analyze(
                people(),
                THREE,
                plan_of(
                    primary="revenue",
                    secondaries=["latency", ExperimentMetric(metric="sessions", margin_abs=0.5)],
                ),
            ),
            "bonferroni_with_q_outside": lambda: MultiplicitySpec(correction="bonferroni", q=1.5),
        }
    )


def late_arrivals() -> list[dict[str, Any]]:
    """Three arms by day: ``t2`` enrols from the third day on, and country GB from the fourth."""
    start = dt.date(2025, 1, 1)
    rows = []
    for i in range(360):
        first = i % 5
        arm = ("control", "t1", "t2")[i % 3]
        country = ("US", "GB")[(i // 3) % 2]
        if (arm == "t2" and first < 2) or (country == "GB" and first < 3):
            continue
        for d in range(first, 5):
            rows.append(
                {
                    "unit": f"u{i:04d}",
                    "arm": arm,
                    "day": start + dt.timedelta(days=d),
                    "exposed": start + dt.timedelta(days=first),
                    "country": country,
                    "revenue": round(2.0 + jitter(21, i, d) + (0.4 if arm == "t1" else 0.0), 3),
                    "latency": round(20.0 + 3.0 * jitter(22, i, d), 3),
                }
            )
    return rows


@call(
    "directed.level_by_arms_and_segments",
    "what divides a primary's level: arms without a value, the arms of each as-of date and "
    "segment, the segments of the whole as-of view, and a level too small to divide",
)
def _directed_level_split() -> Any:
    rows = people(900, arms=("control", "t1", "t2"), shifts=SHIFT3)
    lost = [{**row, "revenue": None if row["arm"] == "t2" else row["revenue"]} for row in rows]
    skipped = MetricSpec(
        name="revenue", type="mean", missing="skip", preferred_direction="increase"
    )

    def dated(spec: str, view: Any) -> Any:
        experiment, reader = from_frame(
            as_frame(late_arrivals()),
            shape="panel",
            unit="unit",
            group="arm",
            date="day",
            exposure_date="exposed",
            design=THIRDS,
            metrics=[REVENUE, LATENCY],
            plan=view_plan(SPECS[spec]),
            breakouts=["country"],
        )
        return read(experiment, reader, views=(view,))

    return each(
        {
            "arm_without_values": lambda: analyze(
                lost, [skipped, SESSIONS, LATENCY], PLAN, design=THIRDS
            ),
            "asof_arms_arrive": lambda: dated("default", View.asof()),
            "asof_segments_bonferroni": lambda: dated("bonferroni", ASOF_BY_COUNTRY),
            "asof_segments_uncorrected": lambda: dated("none", ASOF_BY_COUNTRY),
            "smallest_alpha_two_primaries": lambda: analyze(
                people(), THREE, AnalysisPlan(alpha=5e-324, primary=("revenue", "sessions"))
            ),
        }
    )


@call(
    "directed.margins_under_a_one_sided_plan",
    "under a one-sided plan a margin moves the null of a primary or secondary but not its side, "
    "even where that side is the metric's bad one",
)
def _directed_one_sided_margins() -> Any:
    slower = people(shifts={"treatment": {"revenue": 0.8, "latency": 9.0}})
    return each(
        {
            f"{alternative}:{scale}": lambda alternative=alternative, scale=scale, value=value: (
                analyze(
                    slower,
                    THREE,
                    AnalysisPlan(
                        primary="revenue" if alternative == "greater" else "latency",
                        secondaries=[
                            "sessions",
                            ExperimentMetric(
                                metric="latency" if alternative == "greater" else "revenue",
                                **{scale: value},
                            ),
                        ],
                        alternative=alternative,
                    ),
                )
            )
            for alternative in ("greater", "less")
            for scale, value in (("margin", 0.02), ("margin_abs", 0.5))
        }
    )


@call(
    "directed.entry_method_on_moments",
    "a plan entry's own method: used on a dataframe, ignored on exported moments of the same units",
)
def _directed_entry_method() -> Any:
    entry = ExperimentMetric(
        metric="converted",
        decision_method=MethodSpec(name="unadjusted", conversion_inference="finite_sample"),
    )
    counts = {"control": (6000, 2400), "treatment": (6000, 2520)}
    summaries = [
        {"metric": "converted", "group_id": arm, "n": n, "successes": x}
        for arm, (n, x) in counts.items()
    ]
    units = [
        {"unit": f"{arm}{i}", "arm": arm, "converted": i < x}
        for arm, (n, x) in counts.items()
        for i in range(n)
    ]
    plan = AnalysisPlan(primary=entry)
    moments = moments_from_summaries(
        summaries, metrics={"converted": "conversion"}, control="control"
    )
    return each(
        {
            "summary": lambda: analyze(units, [CONVERTED], plan),
            "moments": lambda: read(
                *from_moments(moments, metrics=[CONVERTED], design=HALF, plan=plan)
            ),
        }
    )


@call(
    "directed.finished_one_sided_rows",
    "one-sided rows selected as a family of finished rows and as secondaries: clustered rows, "
    "and rows that keep only their additive interval",
)
def _directed_finished_one_sided() -> Any:
    names = ("revenue", "sessions", "latency")
    plain = [MetricSpec(name=name, type="mean") for name in names]
    low = [{**row, "revenue": row["revenue"] - 14.0} for row in people()]

    def primaries(rows: Any, alternative: str, **binding: Any) -> Any:
        return finished(
            rows, plain, AnalysisPlan(primary=names, alternative=alternative), **binding
        )

    cases: dict[str, Callable[[], Any]] = {}
    for side in ("greater", "less"):
        cases[f"clustered:{side}"] = lambda side=side: explore(
            lambda: primaries(people(), side, cluster="cluster", control="control")
        )
        cases[f"clustered_secondaries:{side}"] = lambda side=side: analyze(
            people(), plain, AnalysisPlan(alternative=side), cluster="cluster", control="control"
        )
        cases[f"additive:{side}"] = lambda side=side: explore(lambda: primaries(low, side))
        cases[f"additive_secondaries:{side}"] = lambda side=side: analyze(
            low, plain, AnalysisPlan(alternative=side)
        )
    return each(cases)


@call(
    "directed.exact_segments_bonferroni",
    "predeclared segments of an exact sequential conversion under Bonferroni: one family per "
    "metric, whose logged level is the sum of its cells' registered levels",
)
def _directed_exact_bonferroni() -> Any:
    from increment.workflows import capture_sequential

    def one(alpha: float) -> Any:
        with tempfile.TemporaryDirectory() as directory:
            store = ParquetResultsStore(Path(directory) / "runs")
            log = DecisionLog(path=Path(directory) / "decisions.jsonl")
            experiment, reader = from_frame(
                as_frame(segment_panel()),
                shape="panel",
                unit="unit",
                group="arm",
                date="day",
                exposure_date="day",
                observation_end=DAY + dt.timedelta(days=5),
                design=HALF,
                breakouts=["country"],
                metrics=[
                    MetricSpec(
                        name="converted",
                        type="conversion",
                        preferred_direction="increase",
                        window_days=1,
                    )
                ],
                plan=AnalysisPlan(
                    primary="converted",
                    alpha=alpha,
                    view_multiplicity=MultiplicitySpec(correction="bonferroni"),
                    inference=InferenceSpec(kind="always_valid", segments={"country": COUNTRIES}),
                ),
                experiment_id="exp",
            )
            experiment = experiment.with_views(BY_COUNTRY)
            with reader:
                capture_sequential(
                    experiment, reader, finalized=True, as_of=DAY + dt.timedelta(days=5)
                )
                result = run(
                    experiment,
                    reader,
                    run_id="run-1",
                    results_store=store,
                    decision_log=log,
                    views=(BY_COUNTRY,),
                )
                return {
                    **decided(result),
                    "events": [event_record(event) for event in log.events],
                }

    return each({f"alpha={tag(alpha)}": lambda alpha=alpha: one(alpha) for alpha in (0.05, 0.2)})


@call(
    "directed.verdict_with_two_reasons",
    "which reason decides the program when two apply: a primary without a direction, one that "
    "does not reject, one without values, and guardrails in the same states",
)
def _directed_two_reasons() -> Any:
    skips = [
        MetricSpec(name="revenue", type="mean", missing="skip", preferred_direction="increase"),
        MetricSpec(name="sessions", type="mean", missing="skip"),
        MetricSpec(name="latency", type="mean", missing="skip", preferred_direction="decrease"),
    ]
    directed = [skips[0], skips[1].model_copy(update={"preferred_direction": "increase"}), skips[2]]
    good = {"treatment": {"revenue": 0.9, "sessions": 0.9}}
    slow = {"treatment": {"revenue": 0.9, "sessions": 0.9, "latency": 9.0}}

    def without(metric: str, rows: Any) -> Any:
        return [{**row, metric: None if row["arm"] == "treatment" else row[metric]} for row in rows]

    def of(rows: Any, metrics: Any, primary: Any, guards: Any = (LATENCY_ABS,), **more: Any) -> Any:
        plan = AnalysisPlan(primary=primary, guardrails=list(guards))
        return analyze(rows, metrics, plan, **more)

    sessions_guard = ExperimentMetric(metric="sessions", margin_abs=0.5)
    uneven = Randomized(
        control_group="control",
        allocation={"control": 0.2, "treatment": 0.8},
        allocation_scheme="independent",
    )
    return each(
        {
            "no_direction_and_guardrail_uncertain": lambda: of(
                people(shifts=slow), skips, "sessions"
            ),
            "no_direction_and_guardrail_missing": lambda: of(
                without("latency", people(shifts=good)), skips, "sessions"
            ),
            "no_direction_beside_not_rejected": lambda: of(
                people(shifts={"treatment": {"sessions": 0.9}}), skips, ("revenue", "sessions")
            ),
            "one_primary_missing_beside_not_rejected": lambda: of(
                without("sessions", people(shifts={})), directed, ("revenue", "sessions")
            ),
            "one_guardrail_missing_beside_uncertain": lambda: of(
                without("sessions", people(shifts=slow)),
                directed,
                "revenue",
                (LATENCY_ABS, sessions_guard),
            ),
            "guardrail_uncertain_and_integrity": lambda: of(
                people(shifts=slow), directed, "revenue", design=uneven
            ),
            "no_direction_and_integrity": lambda: of(
                people(shifts=good), skips, "sessions", design=uneven
            ),
            "two_guardrails_pass": lambda: of(
                people(shifts=good), directed, "revenue", (LATENCY_ABS, sessions_guard)
            ),
        }
    )


@call(
    "directed.clustered_signs_and_families",
    "clustered rows whose control mean is negative, in each role; a clustered secondary with a "
    "margin in the metric's units; a family of finished rows with an arm nobody was enrolled in",
)
def _directed_clustered_signs() -> Any:
    below = [
        {**row, "revenue": round(row["revenue"] - 14.0, 6), "latency": -row["latency"]}
        for row in people(shifts={"treatment": {"revenue": 1.5, "latency": 6.0}})
    ]
    clustered = {"cluster": "cluster", "control": "control"}
    unseen = Randomized(
        control_group="control",
        allocation={"control": 0.4, "treatment": 0.4, "later": 0.2},
        allocation_scheme="independent",
    )

    def of(plan: AnalysisPlan) -> Any:
        return analyze(below, [REVENUE, LATENCY], plan, **clustered)

    revenue = {
        side: ExperimentMetric(metric="revenue", **{side: value})
        for side, value in (("margin", 0.05), ("margin_abs", 0.5))
    }
    return each(
        {
            "primary": lambda: of(AnalysisPlan(primary=("revenue", "latency"))),
            "guardrail_relative": lambda: of(
                AnalysisPlan(primary="latency", guardrails=[revenue["margin"]])
            ),
            "guardrail_in_units": lambda: of(
                AnalysisPlan(primary="latency", guardrails=[revenue["margin_abs"]])
            ),
            "secondary_in_units": lambda: of(
                AnalysisPlan(primary="latency", secondaries=[revenue["margin_abs"]])
            ),
            "finished_with_an_unseen_arm": lambda: explore(
                lambda: finished(
                    people(),
                    THREE,
                    AnalysisPlan(primary=("revenue", "sessions", "latency")),
                    design=unseen,
                )
            ),
        }
    )


@call(
    "directed.exploratory_metric_with_a_catalog_margin",
    "a metric added by run(exploratory_metrics=) that declares a margin of its own, beside a "
    "two-sided and a one-sided plan",
)
def _directed_exploratory_margin() -> Any:
    units = ingress_units()

    def one(margin: str, *plan: str) -> Any:
        return through_definitions(
            units,
            definitions_yaml(plan_yaml("primary: revenue", *plan), metrics=margin),
            options={"exploratory_metrics": ["latency"]},
            compiled=False,
        )

    return each(
        {
            "relative": lambda: one(", margin: 0.05"),
            "in_units": lambda: one(", margin_abs: 2.0"),
            "relative_one_sided_plan": lambda: one(", margin: 0.05", "alternative: greater"),
            "no_margin_one_sided_plan": lambda: one("", "alternative: greater"),
        }
    )


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
