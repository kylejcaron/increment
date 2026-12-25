"""Snapshot of the public behaviour of sample-ratio and source-health checks in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as
``pilot/cases/srm_health_old.json.xz``; a path ending in ``.xz`` is written and read
compressed. Each immediately-called lambda in a loop is marked for the linter. Recording,
comparing and the command line are shared with the other reference scripts: ``_record.py``
beside this file.

    python srm_health_old.py write <path.json>   record every call's public output
    python srm_health_old.py compare <path>      recompute and print every difference; exit 1 if any
    python srm_health_old.py list                print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

Scope: ``estimators.sample_ratio_mismatch`` and ``allocation_posterior_bands`` on counts a
caller already has; ``workflows.srm``, ``health_check``, ``unit_counts``, ``trigger_rates``
and ``allocation_history`` on an experiment bound by every public builder; the assignment
integrity that ``run`` records beside its result; the receive-only models
``results.HealthCheck``, ``ExperimentHealth`` and ``SRMResult``; and the two balance checks
that live in the same module, reached through ``run``: a CUPED covariate's arm means and the
share of missing outcome values by arm. Only public entry points are imported: ``increment``,
``increment.estimators``, ``increment.workflows``, ``increment.results`` and
``increment.artifacts``. Inputs are literal or built by fixed arithmetic; warehouse paths run
on an in-memory DuckDB database, and every definitions file lives in a temporary directory.
Nothing touches the network.

Five things are reshaped before recording. Inside a ``context`` mapping, the entries a health
check or a refusal renders for readers (``reason``, ``route``, ``description``, ``risk``, the
trigger assumption statements, ``what`` and ``value``) are recorded as present when they hold
a sentence; a bare token such as ``post_assignment_selection`` is kept. A ``NotApplicable``
result's ``reason`` is recorded as present, with the stable code it begins with, when it
begins with one, kept beside it as ``reason_code``. An ``offered`` list inside a context is
sorted, because one refusal builds it from a set. The health snapshot id of an experiment read
from a published artifact, or from moments exported from one, is recorded as
``<digest varies>``: it covers the artifact's random publication ids, which no public argument
fixes. A display (``repr``) is recorded as the field names it shows, never its text.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import copy
import math
import pickle
import re
import sys
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import ibis
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from increment import (
    AnalysisPlan,
    CupedCovariate,
    Encouragement,
    ExclusionRestriction,
    InferenceSpec,
    Method,
    MetricSpec,
    Observational,
    Randomized,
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
    SourceSnapshotEvidence,
    WarehouseArtifactStore,
    artifact_context,
    publish_unit_day_artifact,
    unit_day_artifact_extension_catalog,
)
from increment.estimators import (
    BernoulliWindowOrder,
    FixedCountOrder,
    IndependentBernoulliOrder,
    SwitchbackAssignment,
    SwitchbackWindow,
    UnitCycleTApproximation,
    allocation_posterior_bands,
    sample_ratio_mismatch,
)
from increment.results import ExperimentHealth, HealthCheck, NotApplicable, SRMResult
from increment.workflows import (
    allocation_history,
    assignment_diagnostic,
    export_moments,
    health_check,
    planning_baseline,
    srm,
    trigger_rates,
    unit_counts,
)

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, _register = registry()


# --------------------------------------------------------------------------------------
# Recording: wording inside contexts is present or absent, never pinned
# --------------------------------------------------------------------------------------

PROSE = "<prose present>"
# Context entries a health check or a refusal renders for readers.
_CONTEXT_PROSE = frozenset(
    {
        "reason",
        "route",
        "description",
        "risk",
        "counterfactual_trigger_invariance",
        "trigger_order_stationarity",
        "no_effect_before_trigger",
        "triggered_look_predictability",
        "family_guarantee_status",
        "what",
        "value",
    }
)
_CODE_PREFIX = re.compile(r"^([a-z_]+(?:\.[a-z_]+)+): ")


def _prose(value: Any) -> Any:
    """A sentence, or a list of sentences, as present; a bare token or a number unchanged."""
    if isinstance(value, str):
        return PROSE if " " in value else value
    if isinstance(value, list) and value and all(isinstance(item, str) for item in value):
        return PROSE if any(" " in item for item in value) else value
    return value


def clean(value: Any, *, in_context: bool = False) -> Any:
    """A normalised result with the wording inside contexts reduced to present or absent."""
    if isinstance(value, list):
        return [clean(item, in_context=in_context) for item in value]
    if not isinstance(value, dict):
        return value
    if value.get("$type") == "NotApplicable":
        reason = value.get("reason")
        code = _CODE_PREFIX.match(reason) if isinstance(reason, str) else None
        return {
            **value,
            "reason": None if reason is None else PROSE,
            "reason_code": code.group(1) if code else None,
        }
    out = {}
    for key, item in value.items():
        inside = in_context or key == "context"
        if inside and key in _CONTEXT_PROSE:
            out[key] = _prose(item)
        elif inside and key == "offered" and isinstance(item, list):
            # Built from a set in one refusal, so its order follows the hash seed.
            out[key] = sorted(item, key=str)
        else:
            out[key] = clean(item, in_context=inside)
    return out


def call(call_id: str, about: str) -> Callable[[Callable[[], Any]], Callable[[], Any]]:
    """Register a call whose recorded result has its context wording reduced by ``clean``."""

    def register(function: Callable[[], Any]) -> Callable[[], Any]:
        _register(call_id, about)(lambda: clean(attempt(function)))
        return function

    return register


def each(cases: Mapping[str, Callable[[], Any]]) -> dict[str, Any]:
    """Named sub-results of one call, each recorded on its own."""
    return {name: attempt(thunk) for name, thunk in cases.items()}


# --------------------------------------------------------------------------------------
# Inputs: one set of units, shaped for every builder
# --------------------------------------------------------------------------------------

HALF = {"control": 0.5, "treatment": 0.5}
INDEPENDENT = Randomized(control_group="control", allocation=HALF, allocation_scheme="independent")
START = datetime(2024, 1, 1)
CUTOFF = datetime(2024, 1, 16, tzinfo=UTC)


def people(
    control: int = 23,
    treatment: int = 17,
    *,
    trigger_every: Mapping[str, int] | int = 2,
    arms: Mapping[str, int] | None = None,
    stores_per_arm: int = 5,
) -> list[dict[str, Any]]:
    """Units with an arm, an enrollment day, an optional trigger day, a store and an outcome.

    Every value is fixed arithmetic on the unit's index. ``trigger_every`` is the stride of
    triggered units, for all arms or by arm; 0 triggers none. The first arm's units fall in
    ``stores_per_arm`` stores, the next arm's in one more.
    """
    sizes = dict(arms) if arms is not None else {"control": control, "treatment": treatment}
    out = []
    for arm_index, (arm, size) in enumerate(sizes.items()):
        every = trigger_every if isinstance(trigger_every, int) else trigger_every.get(arm, 0)
        for i in range(size):
            day = 2 + (i + arm_index) % 3
            out.append(
                {
                    "unit": f"{arm[0]}{i:03d}",
                    "arm": arm,
                    "day": day,
                    "trigger_day": day + 1 + i % 2 if every and i % every == 0 else None,
                    "store": f"{arm[0]}s{i % (stores_per_arm + arm_index)}",
                    "value": 1.0 + ((i * 7 + arm_index * 3) % 11) * 0.25,
                }
            )
    return out


def summary_rows(units: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One row per unit: what ``from_frame(shape="summary")`` reads."""
    return [
        {
            "unit": u["unit"],
            "arm": u["arm"],
            "store": u["store"],
            "exposed": date(2024, 1, u["day"]),
            "value": u["value"],
        }
        for u in units
    ]


def panel_rows(units: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Two daily rows per unit, whose values sum to the unit's outcome."""
    return [
        {
            "unit": u["unit"],
            "arm": u["arm"],
            "day": date(2024, 1, 8 + offset),
            "value": share * u["value"],
        }
        for u in units
        for offset, share in ((0, 0.75), (1, 0.25))
    ]


def event_rows(units: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """An event log: enrollment, the trigger where it fired, and the outcome on two days."""
    rows = []

    def add(u: Mapping[str, Any], event: str, ts: datetime, value: float) -> None:
        rows.append(
            {
                "user_id": u["unit"],
                "group_id": u["arm"],
                "store_id": u["store"],
                "ts": ts,
                "event": event,
                "value": value,
                "experiment_id": "exp",
            }
        )

    for u in units:
        add(u, "enrolled", datetime(2024, 1, u["day"], 9), 0.0)
        if u["trigger_day"] is not None:
            add(u, "saw_surface", datetime(2024, 1, u["trigger_day"], 10), 0.0)
        add(u, "revenue", datetime(2024, 1, 8), 0.75 * u["value"])
        add(u, "revenue", datetime(2024, 1, 9), 0.25 * u["value"])
    return rows


EVENT_SCHEMA = pa.schema(
    [
        ("user_id", pa.string()),
        ("group_id", pa.string()),
        ("store_id", pa.string()),
        ("ts", pa.timestamp("us")),
        ("event", pa.string()),
        ("value", pa.float64()),
        ("experiment_id", pa.string()),
    ]
)


def event_table(rows: Sequence[Mapping[str, Any]]) -> pa.Table:
    return pa.Table.from_pylist(list(rows), schema=EVENT_SCHEMA)


def definitions(
    *,
    trigger: str | None = "saw_surface",
    allocation: Mapping[str, float] | None = None,
    scheme: str | None = None,
    cluster: str | None = None,
    design: Mapping[str, Any] | None = None,
    plan: Mapping[str, Any] | None = None,
    experiment: Mapping[str, Any] | None = None,
    exposures: Sequence[Mapping[str, Any]] | None = None,
    fact_sources: Sequence[Mapping[str, Any]] = (),
    facts: Sequence[Mapping[str, Any]] = (),
    metrics: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Definitions of one experiment ``exp`` over the ``events`` table."""
    declared: dict[str, Any] = {"name": "exp", "exposure": "assignment", "unit": "user_id"}
    if trigger is not None:
        declared["trigger"] = trigger
    if cluster is not None:
        declared["cluster"] = cluster
    if allocation is not None:
        declared["allocation"] = dict(allocation)
    if scheme is not None:
        declared["allocation_scheme"] = scheme
    if design is not None:
        declared["design"] = dict(design)
    declared.update(
        {
            "start": "2024-01-01T00:00:00",
            "control_group": "control",
            "plan": dict(plan) if plan is not None else {"secondaries": ["revenue"]},
            **dict(experiment or {}),
        }
    )
    return {
        "dialect": "duckdb",
        "fact_sources": [
            *fact_sources,
            {
                "name": "events",
                "sql": "SELECT * FROM events",
                "timestamp_column": "ts",
                "entities": ["user_id"],
                "facts": [
                    {"name": "revenue", "column": "value"},
                    {"name": "enrolled", "column": None},
                    {"name": "saw_surface", "column": None},
                    *facts,
                ],
            },
        ],
        "exposures": list(exposures)
        if exposures is not None
        else [
            {"name": "assignment", "fact": "enrolled"},
            {"name": "saw_surface", "fact": "saw_surface"},
        ],
        "metrics": [
            {
                "name": "revenue",
                "type": "mean",
                "entity": "user_id",
                "fact": "revenue",
                "aggregation": "sum",
                "window_days": 7,
            },
            *metrics,
        ],
        "experiments": [declared],
    }


def certified(cutoff: datetime = CUTOFF, **feeds: datetime) -> Any:
    """Snapshot evidence: an observation cutoff and a completeness watermark per feed."""
    return SourceSnapshotEvidence(
        observation_cutoff_ts=cutoff, complete_through_by_feed={"events": cutoff, **feeds}
    )


@contextmanager
def native(
    rows: Sequence[Mapping[str, Any]] | pa.Table,
    declared: Mapping[str, Any] | None = None,
    *,
    evidence: Any = "certified",
    tables: Mapping[str, Any] | None = None,
    **options: Any,
) -> Iterator[tuple[Any, Any, Any]]:
    """Definitions bound to a fresh in-memory warehouse: ``(experiment, reader, connection)``."""
    with TemporaryDirectory() as directory:
        path = Path(directory) / "definitions.yml"
        path.write_text(yaml.safe_dump(dict(declared or definitions()), sort_keys=False))
        con = ibis.duckdb.connect(threads=1)
        try:
            con.create_table("events", rows if isinstance(rows, pa.Table) else event_table(rows))
            for name, table in (tables or {}).items():
                con.create_table(name, table)
            if evidence == "certified":
                evidence = certified()
            experiment, reader = from_definitions(
                path,
                con,
                experiment_name="exp",
                **({} if evidence is None else {"source_snapshot_evidence": evidence}),
                **options,
            )
            with reader:
                yield experiment, reader, con
        finally:
            con.disconnect()


TRIGGER_KINDS = ("trigger_population", "assignment_counts", "trigger_measure_stats")


@contextmanager
def adopted(
    experiment: Any, reader: Any, con: Any, kinds: Sequence[str] = TRIGGER_KINDS
) -> Iterator[tuple[Any, Any]]:
    """The experiment published as a unit-day artifact with the named extensions, reopened."""
    context = artifact_context(experiment, reader)
    store = WarehouseArtifactStore(con, schema_name="artifacts")
    requests = [
        entry.request
        for entry in unit_day_artifact_extension_catalog(context)
        if entry.request.kind in kinds
    ]
    reference = publish_unit_day_artifact(experiment, reader, store, extensions=requests)
    artifact_experiment, artifact_reader = from_unit_day_artifact(
        store, reference, expected_context=context
    )
    with artifact_reader:
        yield unpinned((artifact_experiment, artifact_reader))


def replayed(experiment: Any, reader: Any, **options: Any) -> tuple[Any, Any]:
    """The experiment's exported moments, read back through ``from_moments``."""
    with TemporaryDirectory() as directory:
        path = Path(directory) / "moments.parquet"
        export_moments(experiment, reader, path)
        rows = pq.read_table(path).to_pylist()
    binding = from_moments(rows, **options)
    # Moments exported from an artifact carry its publication ids in their source identity.
    return unpinned(binding) if any(reader is item for item in _UNPINNED) else binding


def summary(
    units: Sequence[Mapping[str, Any]] | None = None,
    *,
    frame: Callable[[list[dict[str, Any]]], Any] = pa.Table.from_pylist,
    **options: Any,
) -> tuple[Any, Any]:
    """A unit summary bound with ``from_frame``; the design defaults to a bare control arm."""
    if "design" not in options:
        options.setdefault("control", "control")
    return from_frame(
        frame(summary_rows(people() if units is None else units)),
        shape="summary",
        unit="unit",
        group="arm",
        metrics={"value": "mean"},
        **options,
    )


def panel(
    units: Sequence[Mapping[str, Any]] | None = None,
    *,
    frame: Callable[[list[dict[str, Any]]], Any] = pa.Table.from_pylist,
    **options: Any,
) -> tuple[Any, Any]:
    """A unit-day panel bound with ``from_frame``."""
    if "design" not in options:
        options.setdefault("control", "control")
    return from_frame(
        frame(panel_rows(people() if units is None else units)),
        shape="panel",
        unit="unit",
        group="arm",
        date="day",
        metrics={"value": "mean"},
        **options,
    )


# --------------------------------------------------------------------------------------
# Reading: what a user reads from a bound experiment
# --------------------------------------------------------------------------------------

READS = ("srm", "health", "unit_counts", "trigger_rates", "history", "integrity")


def integrity_of(result: Any) -> Any:
    """The assignment-integrity results ``run`` records, in source then population order."""
    scope = result.metadata.scope
    return [list(source.integrity) for source in scope.by_source.values()]


# Readers whose source identity holds an artifact's random publication ids.
_UNPINNED: list[Any] = []
VARIES = "<digest varies>"


def unpinned(binding: tuple[Any, Any]) -> tuple[Any, Any]:
    """Mark a binding whose health snapshot id differs between two runs of the same code."""
    _UNPINNED.append(binding[1])
    return binding


def health_of(report: Any, reader: Any = None) -> dict[str, Any]:
    snapshot = report.source_snapshot_id
    if snapshot is not None and any(reader is item for item in _UNPINNED):
        snapshot = VARIES
    return {
        "checks": list(report.checks),
        "source_cutoff": report.source_cutoff,
        "source_snapshot_id": snapshot,
    }


def diagnose(
    experiment: Any,
    reader: Any,
    *,
    reads: Sequence[str] = READS,
    expected: Mapping[str, float] | None = None,
    populations: Sequence[str] = ("assigned", "triggered"),
    run_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Every source-bound read of this feature on one experiment, each recorded on its own.

    ``expected`` is passed to ``srm`` and ``health_check`` alike when given.
    """
    out: dict[str, Any] = {}
    srm_options = {} if expected is None else {"expected": dict(expected)}
    if "srm" in reads:
        for population in populations:
            for inference in ("always_valid", "fixed"):
                out[f"srm:{population}:{inference}"] = attempt(
                    lambda p=population, i=inference: srm(
                        experiment, reader, population=p, inference=i, **srm_options
                    )
                )
    if "health" in reads:
        out["health"] = attempt(
            lambda: health_of(
                health_check(experiment, reader, expected_allocation=expected), reader
            )
        )
    if "unit_counts" in reads:
        out["unit_counts"] = attempt(lambda: unit_counts(experiment, reader))
    if "trigger_rates" in reads:
        out["trigger_rates"] = attempt(lambda: trigger_rates(experiment, reader))
    if "history" in reads:
        for population in populations:
            out[f"history:{population}"] = attempt(
                lambda p=population: allocation_history(experiment, reader, population=p)
            )
    if "integrity" in reads:
        out["integrity"] = attempt(
            lambda: integrity_of(run(experiment, reader, **dict(run_options or {})))
        )
    return out


# --------------------------------------------------------------------------------------
# Documented examples (docs/guides/srm-diagnostics.md)
# --------------------------------------------------------------------------------------

DOC_OBSERVED = {"control": 5120, "treatment": 4880}
UNASSIGNED = "(unassigned)"
MIXED = "(mixed assignment)"


def _doc_units() -> pa.Table:
    return pa.table(
        {
            "unit": [f"u{i}" for i in range(40)],
            "arm": ["control", "treatment"] * 20,
            "value": [float(i % 7) for i in range(40)],
        }
    )


def _doc_binding(**options: Any) -> tuple[Any, Any]:
    return from_frame(
        _doc_units(),
        shape="summary",
        unit="unit",
        group="arm",
        metrics={"value": "mean"},
        **{"design": INDEPENDENT, **options},
    )


@call("doc.bound_experiment", "Guide: fixed srm and health_check on a bound unit summary")
def _() -> Any:
    experiment, reader = _doc_binding()
    return {
        "fixed": attempt(lambda: srm(experiment, reader, inference="fixed")),
        "health": attempt(lambda: health_of(health_check(experiment, reader))),
    }


@call(
    "doc.fixed_vs_always_valid", "Guide: counts already at hand, fixed at alpha 0.001 and default"
)
def _() -> Any:
    return each(
        {
            "fixed": lambda: sample_ratio_mismatch(
                DOC_OBSERVED, expected=HALF, inference="fixed", alpha=0.001
            ),
            "always_valid": lambda: sample_ratio_mismatch(DOC_OBSERVED, expected=HALF),
        }
    )


DOC_COUNTS = [
    {"ds": "2025-01-01", "group_id": "control", "n_cumulative": 500},
    {"ds": "2025-01-01", "group_id": "treatment", "n_cumulative": 480},
    {"ds": "2025-01-02", "group_id": "control", "n_cumulative": 1010},
    {"ds": "2025-01-02", "group_id": "treatment", "n_cumulative": 970},
]


@call("doc.allocation_bands", "Guide: per-day Beta credible bands from cumulative counts")
def _() -> Any:
    return allocation_posterior_bands(DOC_COUNTS)


@call("doc.allocation_weights", "Guide: allocation weights 4 to 1 mean 80/20, not 50/50")
def _() -> Any:
    weights = {"control": 4, "treatment": 1}
    design = Randomized(control_group="control", allocation=weights)
    experiment, reader = _doc_binding(design=design)
    return {
        **each(
            {
                f"counts:{inference}": lambda i=inference: sample_ratio_mismatch(
                    {"control": 8000, "treatment": 2000}, expected=weights, inference=i
                )
                for inference in ("always_valid", "fixed")
            }
        ),
        "bound:fixed": attempt(lambda: srm(experiment, reader, inference="fixed")),
    }


@call("doc.without_target", "Guide: without expected or a design allocation both modes refuse")
def _() -> Any:
    experiment, reader = _doc_binding(design=Randomized(control_group="control"))
    shares_only = _doc_binding(design=Randomized(control_group="control", allocation=HALF))
    return {
        **each(
            {
                f"undeclared:{inference}": lambda i=inference: srm(experiment, reader, inference=i)
                for inference in ("always_valid", "fixed")
            }
        ),
        # Declaring shares alone does not assert independent assignment.
        **each(
            {
                f"shares_only:{inference}": lambda i=inference: srm(*shares_only, inference=i)
                for inference in ("always_valid", "fixed")
            }
        ),
        "undeclared:fixed:expected": attempt(
            lambda: srm(experiment, reader, inference="fixed", expected=HALF)
        ),
    }


@call("doc.low_expected_count", "Guide: smallest expected count below 5 flags, never decides")
def _() -> Any:
    return each(
        {
            f"{inference}:{name}": lambda c=counts, i=inference: sample_ratio_mismatch(
                c, expected=HALF, inference=i
            )
            for inference in ("always_valid", "fixed")
            for name, counts in (
                ("total_8", {"control": 4, "treatment": 4}),
                ("total_8_all_one_arm", {"control": 8, "treatment": 0}),
            )
        }
    )


@call("doc.run_status_without_declaration", "Guide: run keeps not_checked_missing_declaration")
def _() -> Any:
    experiment, reader = _doc_binding(design=Randomized(control_group="control"))
    return diagnose(experiment, reader, reads=("health", "integrity"))


# --------------------------------------------------------------------------------------
# sample_ratio_mismatch: options
# --------------------------------------------------------------------------------------

INFERENCES = ("always_valid", "fixed")
# Lopsided enough that both the e-value and the p-value are well away from zero and one.
LOPSIDED = {"control": 5300, "treatment": 4700}


@call("srm.alpha", "alpha: default, typical, both ends of (0, 1) and just outside, each mode")
def _() -> Any:
    alphas = {
        "0.05": 0.05,
        "0.01": 0.01,
        "smallest": 5e-324,
        "1e-300": 1e-300,
        "below_one": math.nextafter(1.0, 0.0),
        "zero": 0.0,
        "one": 1.0,
        "negative": -0.1,
        "above_one": 1.5,
        "nan": math.nan,
        "inf": math.inf,
    }
    return {
        **each(
            {
                f"{inference}:default": lambda i=inference: sample_ratio_mismatch(
                    LOPSIDED, expected=HALF, inference=i
                )
                for inference in INFERENCES
            }
        ),
        **each(
            {
                f"{inference}:{name}": lambda a=alpha, i=inference: sample_ratio_mismatch(
                    LOPSIDED, expected=HALF, alpha=a, inference=i
                )
                for inference in INFERENCES
                for name, alpha in alphas.items()
            }
        ),
        "positional": attempt(lambda: sample_ratio_mismatch(LOPSIDED, HALF, 0.05)),
    }


@call("srm.threshold_fixed", "fixed alarms only when the p-value is strictly below alpha")
def _() -> Any:
    p_value = sample_ratio_mismatch(LOPSIDED, expected=HALF, inference="fixed").fixed_p_value
    return each(
        {
            name: lambda a=alpha: sample_ratio_mismatch(
                LOPSIDED, expected=HALF, alpha=a, inference="fixed"
            )
            for name, alpha in (
                ("alpha_below_p", math.nextafter(p_value, 0.0)),
                ("alpha_equals_p", p_value),
                ("alpha_above_p", math.nextafter(p_value, 1.0)),
            )
        }
    )


@call("srm.threshold_always_valid", "always-valid alarms when log e-value reaches -log(alpha)")
def _() -> Any:
    log_e = sample_ratio_mismatch(LOPSIDED, expected=HALF).log_e_value
    at = math.exp(-log_e)
    # The floats around ``at`` whose ``-log`` is exactly the e-value: the boundary itself.
    exact = [
        alpha
        for alpha in (at * (1 + step * 2.0**-52) for step in range(-16, 17))
        if -math.log(alpha) == log_e
    ]
    return {
        "log_e_value": log_e,
        "alpha_exact_found": bool(exact),
        "alpha_exact": attempt(
            lambda: sample_ratio_mismatch(LOPSIDED, expected=HALF, alpha=exact[0])
        ),
        **each(
            {
                name: lambda a=alpha: sample_ratio_mismatch(LOPSIDED, expected=HALF, alpha=a)
                for name, alpha in (
                    ("alpha_smaller", at * (1 - 1e-9)),
                    ("alpha_at", at),
                    ("alpha_larger", at * (1 + 1e-9)),
                )
            }
        ),
        # The fixed p-value of the same counts is far below these alphas: the modes differ.
        "fixed_at": attempt(
            lambda: sample_ratio_mismatch(LOPSIDED, expected=HALF, alpha=at, inference="fixed")
        ),
    }


@call("srm.threshold_low_expected_count", "low_expected_count on each side of 5")
def _() -> Any:
    cases = {
        "min_5_exact": ({"control": 5, "treatment": 5}, HALF),
        "min_4.5": ({"control": 5, "treatment": 4}, HALF),
        "min_5.5": ({"control": 5, "treatment": 6}, HALF),
        "min_just_below_5": ({"a": 30, "b": 19}, {"a": 0.9, "b": 0.1}),
        "min_tenth_of_50": ({"a": 45, "b": 5}, {"a": 0.9, "b": 0.1}),
        "three_arms_one_small": ({"a": 60, "b": 36, "c": 3}, {"a": 0.6, "b": 0.36, "c": 0.04}),
    }
    return each(
        {
            f"{inference}:{name}": lambda c=counts, e=expected, i=inference: sample_ratio_mismatch(
                c, expected=e, inference=i
            )
            for inference in INFERENCES
            for name, (counts, expected) in cases.items()
        }
    )


@call("srm.arms_and_shares", "two to five arms, unnormalised weights, key order, zero-filled arms")
def _() -> Any:
    cases = {
        "three_equal": ({"a": 340, "b": 330, "c": 330}, {"a": 1, "b": 1, "c": 1}),
        "three_unequal": ({"a": 520, "b": 310, "c": 170}, {"a": 0.5, "b": 0.3, "c": 0.2}),
        "four_weights": (
            {"a": 410, "b": 190, "c": 205, "d": 195},
            {"a": 2, "b": 1, "c": 1, "d": 1},
        ),
        "five_arms": (
            {"a": 200, "b": 210, "c": 190, "d": 205, "e": 195},
            {"a": 0.2, "b": 0.2, "c": 0.2, "d": 0.2, "e": 0.2},
        ),
        "weights_sum_above_one": (
            {"control": 5300, "treatment": 4700},
            {"control": 50, "treatment": 50},
        ),
        "weights_sum_below_one": (
            {"control": 5300, "treatment": 4700},
            {"control": 0.01, "treatment": 0.01},
        ),
        "counts_other_order": ({"treatment": 4700, "control": 5300}, HALF),
        "expected_other_order": (LOPSIDED, {"treatment": 0.5, "control": 0.5}),
        "declared_arm_unobserved": ({"a": 60, "b": 40}, {"a": 0.5, "b": 0.3, "c": 0.2}),
        "only_one_declared_arm_observed": ({"a": 100}, {"a": 0.5, "b": 0.5}),
        "zero_count_arm": ({"a": 100, "b": 0}, {"a": 0.5, "b": 0.5}),
        "real_mismatch": ({"control": 5600, "treatment": 4400}, HALF),
    }
    return each(
        {
            f"{inference}:{name}": lambda c=counts, e=expected, i=inference: sample_ratio_mismatch(
                c, expected=e, inference=i
            )
            for inference in INFERENCES
            for name, (counts, expected) in cases.items()
        }
    )


@call("srm.accounting_labels", "unassigned and mixed-assignment entries are fields, never arms")
def _() -> Any:
    base = {"control": 510, "treatment": 490}
    cases = {
        "unassigned": {**base, UNASSIGNED: 7},
        "mixed": {**base, MIXED: 3},
        "both": {**base, UNASSIGNED: 7, MIXED: 3},
        "both_zero": {**base, UNASSIGNED: 0, MIXED: 0},
        "fractional_accounting": {**base, UNASSIGNED: 2.7, MIXED: 1.2},
        "negative_accounting": {**base, UNASSIGNED: -4},
        "one_arm_and_accounting": {"control": 510, UNASSIGNED: 7, MIXED: 3},
        "accounting_only": {UNASSIGNED: 7, MIXED: 3},
    }
    return {
        **each(
            {
                f"{inference}:{name}": lambda c=counts, i=inference: sample_ratio_mismatch(
                    c, expected=HALF, inference=i
                )
                for inference in INFERENCES
                for name, counts in cases.items()
            }
        ),
        **each(
            {
                f"expected_names:{label}": lambda label=label: sample_ratio_mismatch(
                    base, expected={**HALF, label: 0.1}
                )
                for label in (UNASSIGNED, MIXED)
            }
        ),
    }


@call("srm.grain_and_unit_counts", "grain and descriptive unit_counts never change the test")
def _() -> Any:
    clusters = {"control": 26, "treatment": 24}
    members = {"control": 1310, "treatment": 990}
    return each(
        {
            "unit_default": lambda: sample_ratio_mismatch(clusters, expected=HALF),
            "unit_explicit": lambda: sample_ratio_mismatch(clusters, expected=HALF, grain="unit"),
            "cluster": lambda: sample_ratio_mismatch(clusters, expected=HALF, grain="cluster"),
            "cluster_with_unit_counts": lambda: sample_ratio_mismatch(
                clusters, expected=HALF, grain="cluster", unit_counts=members
            ),
            "cluster_fixed_with_unit_counts": lambda: sample_ratio_mismatch(
                clusters, expected=HALF, grain="cluster", unit_counts=members, inference="fixed"
            ),
            "unit_with_unit_counts": lambda: sample_ratio_mismatch(
                clusters, expected=HALF, unit_counts=members
            ),
            "unit_counts_other_arms": lambda: sample_ratio_mismatch(
                clusters, expected=HALF, grain="cluster", unit_counts={"other": 5, UNASSIGNED: 2}
            ),
            "unit_counts_empty": lambda: sample_ratio_mismatch(
                clusters, expected=HALF, grain="cluster", unit_counts={}
            ),
            "unit_counts_whole_floats": lambda: sample_ratio_mismatch(
                clusters, expected=HALF, grain="cluster", unit_counts={"control": 3.0}
            ),
            "unit_counts_fractional": lambda: sample_ratio_mismatch(
                clusters, expected=HALF, grain="cluster", unit_counts={"control": 3.5}
            ),
            "grain_unknown": lambda: sample_ratio_mismatch(clusters, expected=HALF, grain="store"),
            "grain_none": lambda: sample_ratio_mismatch(clusters, expected=HALF, grain=None),
        }
    )


# --------------------------------------------------------------------------------------
# sample_ratio_mismatch: refusals, argument types and numeric edges
# --------------------------------------------------------------------------------------


@call("srm.refusals", "every coded refusal of sample_ratio_mismatch, in both modes")
def _() -> Any:
    base = {"control": 510, "treatment": 490}
    cases: dict[str, tuple[Any, dict[str, Any]]] = {
        "inference_unknown": (base, {"expected": HALF, "inference": "sequential"}),
        "inference_none": (base, {"expected": HALF, "inference": None}),
        "counts_fractional": ({"control": 510.5, "treatment": 490}, {"expected": HALF}),
        "observed_arm_undeclared": ({**base, "holdout": 10}, {"expected": HALF}),
        "expected_empty": (base, {"expected": {}}),
        "expected_and_counts_empty": ({}, {"expected": {}}),
        "one_group": ({"control": 510}, {"expected": {"control": 1.0}}),
        "total_zero": ({"control": 0, "treatment": 0}, {"expected": HALF}),
        "total_negative": ({"control": -5, "treatment": 2}, {"expected": HALF}),
        "count_negative": ({"control": 510, "treatment": -3}, {"expected": HALF}),
        "expected_missing": (base, {}),
        "expected_none": (base, {"expected": None}),
        "share_inf": (base, {"expected": {"control": math.inf, "treatment": 1.0}}),
        "share_nan": (base, {"expected": {"control": math.nan, "treatment": 1.0}}),
        "share_zero": (base, {"expected": {"control": 0.0, "treatment": 1.0}}),
        "share_negative": (base, {"expected": {"control": -0.5, "treatment": 1.5}}),
        "share_underflows": (base, {"expected": {"control": 5e-324, "treatment": 1e308}}),
        # Which refusal wins when two apply.
        "alpha_before_inference": (base, {"expected": HALF, "alpha": 2.0, "inference": "x"}),
        "inference_before_fractional": (
            {"control": 510.5, "treatment": 490},
            {"expected": HALF, "inference": "x"},
        ),
        "fractional_before_accounting_in_expected": (
            {"control": 510.5, "treatment": 490},
            {"expected": {**HALF, UNASSIGNED: 0.1}},
        ),
        "one_group_before_expected_missing": ({"control": 510}, {}),
        "total_zero_before_expected_missing": ({"control": 0, "treatment": 0}, {}),
        "negative_before_expected_missing": ({"control": 510, "treatment": -3}, {}),
        "keys_before_nonfinite_share": (
            {**base, "holdout": 10},
            {"expected": {"control": math.nan, "treatment": 1.0}},
        ),
        "nonfinite_before_nonpositive_share": (
            base,
            {"expected": {"control": math.inf, "treatment": 0.0}},
        ),
    }
    return each(
        {
            f"{inference}:{name}": lambda c=counts, o=options, i=inference: sample_ratio_mismatch(
                c, **{"inference": i, **o}
            )
            for inference in INFERENCES
            for name, (counts, options) in cases.items()
        }
    )


@call("srm.argument_types", "counts, expected and alpha of other types: accepted or the error")
def _() -> Any:
    base = {"control": 510, "treatment": 490}
    cases: dict[str, tuple[Any, dict[str, Any]]] = {
        "counts_whole_floats": ({"control": 510.0, "treatment": 490.0}, {"expected": HALF}),
        "counts_numpy_int64": (
            {"control": np.int64(510), "treatment": np.int64(490)},
            {"expected": HALF},
        ),
        "counts_numpy_float64": (
            {"control": np.float64(510.0), "treatment": np.float64(490.0)},
            {"expected": HALF},
        ),
        "counts_bool": ({"control": True, "treatment": True}, {"expected": HALF}),
        "counts_decimal": (
            {"control": Decimal("510"), "treatment": Decimal("490")},
            {"expected": HALF},
        ),
        "counts_decimal_fractional": (
            {"control": Decimal("510.5"), "treatment": Decimal("490")},
            {"expected": HALF},
        ),
        "counts_fraction": (
            {"control": Fraction(1020, 2), "treatment": Fraction(490)},
            {"expected": HALF},
        ),
        "counts_digit_strings": ({"control": "510", "treatment": "490"}, {"expected": HALF}),
        "counts_decimal_strings": ({"control": "510.5", "treatment": "490"}, {"expected": HALF}),
        "counts_none_value": ({"control": None, "treatment": 490}, {"expected": HALF}),
        "counts_nan": ({"control": math.nan, "treatment": 490}, {"expected": HALF}),
        "counts_inf": ({"control": math.inf, "treatment": 490}, {"expected": HALF}),
        "counts_list_of_pairs": ([("control", 510), ("treatment", 490)], {"expected": HALF}),
        "counts_none": (None, {"expected": HALF}),
        "counts_pandas_series": (pd.Series(base), {"expected": HALF}),
        "counts_integer_keys": ({0: 510, 1: 490}, {"expected": {0: 0.5, 1: 0.5}}),
        "counts_boolean_keys": ({False: 510, True: 490}, {"expected": {False: 0.5, True: 0.5}}),
        "expected_integer_weights": (base, {"expected": {"control": 1, "treatment": 1}}),
        "expected_decimal": (
            base,
            {"expected": {"control": Decimal("0.5"), "treatment": Decimal("0.5")}},
        ),
        "expected_fraction": (
            base,
            {"expected": {"control": Fraction(1, 2), "treatment": Fraction(1, 2)}},
        ),
        "expected_strings": (base, {"expected": {"control": "0.5", "treatment": "0.5"}}),
        "expected_none_value": (base, {"expected": {"control": None, "treatment": 0.5}}),
        "expected_list": (base, {"expected": [0.5, 0.5]}),
        "expected_bool": (base, {"expected": {"control": True, "treatment": True}}),
        "alpha_string": (base, {"expected": HALF, "alpha": "0.05"}),
        "alpha_none": (base, {"expected": HALF, "alpha": None}),
        "alpha_decimal": (base, {"expected": HALF, "alpha": Decimal("0.05")}),
        "alpha_fraction": (base, {"expected": HALF, "alpha": Fraction(1, 20)}),
        "alpha_bool": (base, {"expected": HALF, "alpha": True}),
        "alpha_numpy": (base, {"expected": HALF, "alpha": np.float64(0.05)}),
        "unit_counts_list": (base, {"expected": HALF, "unit_counts": [1, 2]}),
    }
    return each(
        {
            f"{inference}:{name}": lambda c=counts, o=options, i=inference: sample_ratio_mismatch(
                c, **{"inference": i, **o}
            )
            for inference in INFERENCES
            for name, (counts, options) in cases.items()
        }
    )


@call("srm.numeric_edges", "neighbours above 2**53, huge counts, large offsets, extreme shares")
def _() -> Any:
    big = 2**53
    cases: dict[str, tuple[Any, Any]] = {
        "two_53": ({"control": big, "treatment": big}, HALF),
        "two_53_plus_1": ({"control": big + 1, "treatment": big}, HALF),
        "two_53_plus_2": ({"control": big + 2, "treatment": big}, HALF),
        "two_53_float_neighbours": ({"control": float(big + 2), "treatment": float(big)}, HALF),
        "offset_1e15_balanced": ({"control": 10**15 + 3, "treatment": 10**15 - 3}, HALF),
        "offset_1e15_mismatch": ({"control": 10**15 + 10**9, "treatment": 10**15 - 10**9}, HALF),
        "counts_1e30": ({"control": 10**30, "treatment": 10**30 + 10**16}, HALF),
        "counts_1e150": ({"control": 10**150, "treatment": 10**150}, HALF),
        "counts_1e160_mismatch": ({"control": 2 * 10**160, "treatment": 10**160}, HALF),
        "counts_1e308_balanced": ({"control": 10**307, "treatment": 10**307}, HALF),
        "counts_1e308_mismatch": ({"control": 10**308, "treatment": 10**307}, HALF),
        "counts_past_float": ({"control": 10**400, "treatment": 10**400}, HALF),
        "total_past_float": ({"control": 10**308, "treatment": 10**308}, HALF),
        # Powers of two are whole as floats, so these reach the statistics.
        "two_600_balanced": ({"control": 2**600, "treatment": 2**600}, HALF),
        "two_600_mismatch": ({"control": 2**601, "treatment": 2**600}, HALF),
        "two_1000_mismatch": ({"control": 2**1001, "treatment": 2**1000}, HALF),
        "two_1023_balanced": ({"control": 2**1023, "treatment": 2**1023}, HALF),
        "two_1023_one_arm": ({"control": 2**1023, "treatment": 0}, HALF),
        "share_smallest_subnormal": (
            {"control": 2, "treatment": 2},
            {"control": 5e-324, "treatment": 1.0},
        ),
        "share_1e-300": ({"control": 0, "treatment": 1000}, {"control": 1e-300, "treatment": 1.0}),
        "shares_near_float_max": (
            {"control": 510, "treatment": 490},
            {"control": 1.7e308, "treatment": 1.7e308},
        ),
        "shares_tiny_equal": (
            {"control": 510, "treatment": 490},
            {"control": 1e-320, "treatment": 1e-320},
        ),
        "shares_thirds": ({"a": 1, "b": 1, "c": 1}, {"a": 1 / 3, "b": 1 / 3, "c": 1 / 3}),
        "shares_tenths": (
            {str(i): 100 + i for i in range(10)},
            {str(i): 0.1 for i in range(10)},
        ),
        "one_unit": ({"control": 1, "treatment": 0}, HALF),
        "exact_fit": ({"control": 750, "treatment": 250}, {"control": 0.75, "treatment": 0.25}),
        "extreme_mismatch": ({"control": 100000, "treatment": 0}, HALF),
    }
    return each(
        {
            f"{inference}:{name}": lambda c=counts, e=expected, i=inference: sample_ratio_mismatch(
                c, expected=e, inference=i
            )
            for inference in INFERENCES
            for name, (counts, expected) in cases.items()
        }
    )


@call("srm.result_model", "SRMResult through JSON, pickle and deepcopy; frozen, owned mappings")
def _() -> Any:
    counts = {"control": 26, "treatment": 24, UNASSIGNED: 2}
    members = {"control": 1310, "treatment": 990}
    result = sample_ratio_mismatch(counts, expected=HALF, grain="cluster", unit_counts=members)
    counts["control"] = 0
    members["control"] = 0

    def assign() -> Any:
        result.is_srm = True

    def mutate() -> Any:
        result.observed["control"] = 1

    return {
        "result": result,
        "dump_python": attempt(lambda: result.model_dump()),
        "dump_json": attempt(lambda: result.model_dump_json()),
        "json_round_trip_equal": attempt(
            lambda: SRMResult.model_validate_json(result.model_dump_json()) == result
        ),
        "pickle_equal": attempt(lambda: pickle.loads(pickle.dumps(result)) == result),
        "deepcopy_equal": attempt(lambda: copy.deepcopy(result) == result),
        "assign_field": attempt(assign),
        "mutate_observed": attempt(mutate),
        "not_applicable": attempt(
            lambda: NotApplicable(check="srm", reason="integrity.example: not randomized")
        ),
        "not_applicable_json": attempt(
            lambda: NotApplicable(check="srm", reason="plain").model_dump_json()
        ),
    }


# --------------------------------------------------------------------------------------
# allocation_posterior_bands
# --------------------------------------------------------------------------------------


def band_rows(
    days: int = 3, *, arms: Sequence[str] = ("control", "treatment")
) -> list[dict[str, Any]]:
    """Cumulative counts per day and arm, by fixed arithmetic."""
    return [
        {
            "ds": f"2025-01-{day + 1:02d}",
            "group_id": arm,
            "n_cumulative": (day + 1) * (100 + 7 * index) + 3 * day * index,
        }
        for day in range(days)
        for index, arm in enumerate(arms)
    ]


@call("bands.credible_level", "credible_level: default, typical, both ends of (0, 1), outside")
def _() -> Any:
    levels = {
        "0.95": 0.95,
        "0.8": 0.8,
        "0.5": 0.5,
        "0.999": 0.999,
        "1e-12": 1e-12,
        "smallest": 5e-324,
        "below_one": math.nextafter(1.0, 0.0),
        "1-1e-12": 1.0 - 1e-12,
        "zero": 0.0,
        "one": 1.0,
        "negative": -0.5,
        "above_one": 1.5,
        "nan": math.nan,
        "inf": math.inf,
        "none": None,
        "string": "0.95",
    }
    return {
        "default": attempt(lambda: allocation_posterior_bands(band_rows())),
        **each(
            {
                name: lambda level=level: allocation_posterior_bands(
                    band_rows(), credible_level=level
                )
                for name, level in levels.items()
            }
        ),
    }


@call("bands.prior", "prior: uniform default, Jeffreys, informative, tiny and huge; refusals")
def _() -> Any:
    priors: dict[str, Any] = {
        "uniform": (1.0, 1.0),
        "jeffreys": (0.5, 0.5),
        "informative": (50.0, 50.0),
        "asymmetric": (2.0, 8.0),
        "integers": (1, 1),
        "list": [1.0, 1.0],
        "tiny": (1e-300, 1e-300),
        "huge": (1e300, 1e300),
        "alpha_zero": (0.0, 1.0),
        "alpha_negative": (-1.0, 1.0),
        "alpha_inf": (math.inf, 1.0),
        "alpha_nan": (math.nan, 1.0),
        "beta_zero": (1.0, 0.0),
        "beta_negative": (1.0, -1.0),
        "beta_inf": (1.0, math.inf),
        "beta_nan": (1.0, math.nan),
        "both_invalid": (0.0, 0.0),
        "one_value": (1.0,),
        "three_values": (1.0, 1.0, 1.0),
        "none": None,
        "strings": ("1", "1"),
    }
    return each(
        {
            name: lambda prior=prior: allocation_posterior_bands(band_rows(2), prior=prior)
            for name, prior in priors.items()
        }
    )


@call("bands.inputs", "rows as mappings, a generator and each dataframe library; extra columns")
def _() -> Any:
    rows = band_rows()
    tagged = [{**row, "experiment_id": "exp", "n_daily": 1} for row in rows]
    return each(
        {
            "list": lambda: allocation_posterior_bands(rows),
            "tuple": lambda: allocation_posterior_bands(tuple(rows)),
            "generator": lambda: allocation_posterior_bands(row for row in rows),
            "polars": lambda: allocation_posterior_bands(pl.DataFrame(rows)),
            "pandas": lambda: allocation_posterior_bands(pd.DataFrame(rows)),
            "pyarrow": lambda: allocation_posterior_bands(pa.Table.from_pylist(rows)),
            "polars_lazy": lambda: allocation_posterior_bands(pl.DataFrame(rows).lazy()),
            "one_experiment_id": lambda: allocation_posterior_bands(tagged),
            "one_experiment_id_polars": lambda: allocation_posterior_bands(pl.DataFrame(tagged)),
            "rows_reversed": lambda: allocation_posterior_bands(rows[::-1]),
            "three_arms": lambda: allocation_posterior_bands(band_rows(2, arms=("a", "b", "c"))),
            "one_arm": lambda: allocation_posterior_bands(band_rows(2, arms=("only",))),
            "arm_absent_on_a_day": lambda: allocation_posterior_bands(rows[:-1]),
            "date_objects": lambda: allocation_posterior_bands(
                [{**row, "ds": date.fromisoformat(row["ds"])} for row in rows]
            ),
            "integer_labels": lambda: allocation_posterior_bands(
                [
                    {"ds": 20250101, "group_id": 0, "n_cumulative": 5},
                    {"ds": 20250101, "group_id": 1, "n_cumulative": 7},
                ]
            ),
            "empty_list": lambda: allocation_posterior_bands([]),
            "empty_polars": lambda: allocation_posterior_bands(
                pl.DataFrame(
                    schema={"ds": pl.String, "group_id": pl.String, "n_cumulative": pl.Int64}
                )
            ),
            "allocation_history_shape": lambda: allocation_posterior_bands(
                pa.Table.from_pylist(
                    [
                        {
                            **row,
                            "experiment_id": "exp",
                            "n_daily": 1,
                            "analysis_population": "assigned",
                        }
                        for row in rows
                    ]
                )
            ),
        }
    )


@call("bands.refusals", "missing columns, fractional or negative counts, experiments, duplicates")
def _() -> Any:
    rows = band_rows(2)

    def with_first(**changes: Any) -> list[dict[str, Any]]:
        return [{**rows[0], **changes}, *rows[1:]]

    return each(
        {
            "frame_missing_n": lambda: allocation_posterior_bands(
                pl.DataFrame(rows).drop("n_cumulative")
            ),
            "frame_missing_all": lambda: allocation_posterior_bands(pl.DataFrame({"x": [1]})),
            "frame_missing_two_pandas": lambda: allocation_posterior_bands(
                pd.DataFrame(rows)[["ds"]]
            ),
            "mapping_missing_n": lambda: allocation_posterior_bands(
                [{"ds": "2025-01-01", "group_id": "control"}]
            ),
            "mapping_missing_ds": lambda: allocation_posterior_bands(
                [{"group_id": "control", "n_cumulative": 5}]
            ),
            "fractional": lambda: allocation_posterior_bands(with_first(n_cumulative=100.5)),
            "fractional_polars": lambda: allocation_posterior_bands(
                pl.DataFrame(with_first(n_cumulative=100.5))
            ),
            "whole_float": lambda: allocation_posterior_bands(with_first(n_cumulative=100.0)),
            "negative": lambda: allocation_posterior_bands(with_first(n_cumulative=-1)),
            "fractional_negative": lambda: allocation_posterior_bands(
                with_first(n_cumulative=-1.5)
            ),
            "null_count": lambda: allocation_posterior_bands(with_first(n_cumulative=None)),
            "nan_count": lambda: allocation_posterior_bands(with_first(n_cumulative=math.nan)),
            "string_count": lambda: allocation_posterior_bands(with_first(n_cumulative="100")),
            "decimal_count": lambda: allocation_posterior_bands(
                with_first(n_cumulative=Decimal("100"))
            ),
            "two_experiments": lambda: allocation_posterior_bands(
                [{**row, "experiment_id": f"exp{index % 2}"} for index, row in enumerate(rows)]
            ),
            "experiment_id_on_some_rows": lambda: allocation_posterior_bands(
                with_first(experiment_id="exp")
            ),
            "experiment_id_null_and_named": lambda: allocation_posterior_bands(
                [
                    {**row, "experiment_id": "exp" if index else None}
                    for index, row in enumerate(rows)
                ]
            ),
            "duplicate_day_and_arm": lambda: allocation_posterior_bands([*rows, rows[0]]),
            "duplicate_after_str": lambda: allocation_posterior_bands(
                [
                    {"ds": 1, "group_id": "a", "n_cumulative": 5},
                    {"ds": "1", "group_id": "a", "n_cumulative": 5},
                ]
            ),
            # Which refusal wins when several apply.
            "level_before_prior": lambda: allocation_posterior_bands(
                rows, credible_level=2.0, prior=(0.0, 0.0)
            ),
            "prior_before_columns": lambda: allocation_posterior_bands(
                pl.DataFrame({"x": [1]}), prior=(0.0, 1.0)
            ),
            "fractional_before_two_experiments": lambda: allocation_posterior_bands(
                [
                    {**rows[0], "experiment_id": "a"},
                    {**rows[1], "experiment_id": "b", "n_cumulative": 0.5},
                ]
            ),
            "two_experiments_before_duplicate": lambda: allocation_posterior_bands(
                [{**rows[0], "experiment_id": "a"}, {**rows[0], "experiment_id": "b"}]
            ),
            "not_rows": lambda: allocation_posterior_bands(5),
            "none": lambda: allocation_posterior_bands(None),
            "mapping_not_rows": lambda: allocation_posterior_bands({"ds": ["2025-01-01"]}),
        }
    )


@call("bands.numeric_edges", "zero and one-sided days, counts above 2**53, bands that touch 0 or 1")
def _() -> Any:
    big = 2**53

    def day(control: Any, treatment: Any) -> list[dict[str, Any]]:
        return [
            {"ds": "2025-01-01", "group_id": "control", "n_cumulative": control},
            {"ds": "2025-01-01", "group_id": "treatment", "n_cumulative": treatment},
        ]

    cases: dict[str, tuple[Any, dict[str, Any]]] = {
        "both_zero": (day(0, 0), {}),
        "one_arm_zero": (day(10, 0), {}),
        "one_arm_zero_large": (day(100000, 0), {}),
        "one_unit_each": (day(1, 1), {}),
        "two_53": (day(big, big), {}),
        "two_53_plus_1": (day(big + 1, big), {}),
        "two_53_plus_2": (day(big + 2, big), {}),
        "1e15_offsets": (day(10**15 + 3, 10**15 - 3), {}),
        "1e18_lopsided": (day(10**18, 1), {}),
        "1e30": (day(10**30, 10**30), {}),
        "1e300": (day(10**300, 10**300), {}),
        "past_float": (day(10**400, 10**400), {}),
        "one_sided_wide_level": (day(2000, 0), {"credible_level": 1.0 - 1e-12}),
        "one_sided_level_below_one": (day(40, 0), {"credible_level": math.nextafter(1.0, 0.0)}),
        "balanced_level_below_one": (day(40, 40), {"credible_level": math.nextafter(1.0, 0.0)}),
        "tiny_prior_no_data": (day(0, 0), {"prior": (1e-300, 1e-300)}),
        "tiny_prior_one_sided": (day(5, 0), {"prior": (1e-3, 1e-3)}),
        "huge_prior_small_data": (day(5, 0), {"prior": (1e300, 1e300)}),
        "huge_prior_lopsided": (day(5, 0), {"prior": (1e300, 1.0)}),
    }
    return each(
        {
            name: lambda rows=rows, options=options: allocation_posterior_bands(rows, **options)
            for name, (rows, options) in cases.items()
        }
    )


@call("bands.result_model", "AllocationBand through JSON, pickle and deepcopy; frozen")
def _() -> Any:
    band = allocation_posterior_bands(band_rows(1))[0]

    def assign() -> Any:
        band.mean = 0.0

    return {
        "band": band,
        "dump_json": attempt(lambda: band.model_dump_json()),
        "json_round_trip_equal": attempt(
            lambda: type(band).model_validate_json(band.model_dump_json()) == band
        ),
        "pickle_equal": attempt(lambda: pickle.loads(pickle.dumps(band)) == band),
        "deepcopy_equal": attempt(lambda: copy.deepcopy(band) == band),
        "assign_field": attempt(assign),
    }


# --------------------------------------------------------------------------------------
# The same units through every public way data comes in
# --------------------------------------------------------------------------------------

DECLARED = {"allocation": HALF, "scheme": "independent"}


@call("path.summary", "from_frame summary: every read of the feature on the shared units")
def _() -> Any:
    return diagnose(*summary(design=INDEPENDENT))


@call("path.panel", "from_frame panel: two daily rows per unit still count each unit once")
def _() -> Any:
    return diagnose(*panel(design=INDEPENDENT))


@call("path.moments_of_summary", "from_moments on the summary's exported moments")
def _() -> Any:
    experiment, reader = summary(design=INDEPENDENT)
    return diagnose(*replayed(experiment, reader, metrics={"value": "mean"}, design=INDEPENDENT))


@call("path.definitions", "from_definitions with a trigger and certified snapshot evidence")
def _() -> Any:
    with native(event_rows(people()), definitions(**DECLARED)) as (experiment, reader, _):
        return diagnose(experiment, reader)


@call("path.definitions_untriggered", "from_definitions without a trigger: the summary's counts")
def _() -> Any:
    declared = definitions(trigger=None, **DECLARED)
    with native(event_rows(people()), declared) as (experiment, reader, _):
        return diagnose(experiment, reader)


@call("path.artifact", "from_unit_day_artifact with trigger, count and measure extensions")
def _() -> Any:
    with native(event_rows(people()), definitions(**DECLARED)) as (experiment, reader, con):
        with adopted(experiment, reader, con) as artifact:
            return diagnose(*artifact)


@call("path.moments_of_definitions", "from_moments on a triggered definitions experiment's export")
def _() -> Any:
    with native(event_rows(people()), definitions(**DECLARED)) as (experiment, reader, _):
        return diagnose(
            *replayed(experiment, reader, metrics={"revenue": "mean"}, design=INDEPENDENT)
        )


@call("path.moments_of_artifact", "from_moments on an adopted artifact's export")
def _() -> Any:
    with native(event_rows(people()), definitions(**DECLARED)) as (experiment, reader, con):
        with adopted(experiment, reader, con) as artifact:
            return diagnose(*replayed(*artifact, metrics={"revenue": "mean"}, design=INDEPENDENT))


# --------------------------------------------------------------------------------------
# Dataframe libraries
# --------------------------------------------------------------------------------------

FRAMES: dict[str, Callable[[list[dict[str, Any]]], Any]] = {
    "pyarrow": pa.Table.from_pylist,
    "polars": pl.DataFrame,
    "pandas": pd.DataFrame,
}


@call("backend.summary", "unit summary as pyarrow, polars and pandas")
def _() -> Any:
    return {
        name: diagnose(
            *summary(frame=frame, design=INDEPENDENT), reads=("srm", "health", "unit_counts")
        )
        for name, frame in FRAMES.items()
    }


@call("backend.panel", "unit panel as pyarrow, polars and pandas")
def _() -> Any:
    return {
        name: diagnose(
            *panel(frame=frame, design=INDEPENDENT), reads=("srm", "health", "unit_counts")
        )
        for name, frame in FRAMES.items()
    }


@call("backend.history_to_bands", "allocation_history's table passed to allocation_posterior_bands")
def _() -> Any:
    with native(event_rows(people()), definitions(**DECLARED)) as (experiment, reader, _):
        history = allocation_history(experiment, reader)
        return each(
            {
                "pyarrow": lambda: allocation_posterior_bands(history),
                "polars": lambda: allocation_posterior_bands(pl.from_arrow(history)),
                "pandas": lambda: allocation_posterior_bands(history.to_pandas()),
                "rows": lambda: allocation_posterior_bands(history.to_pylist()),
            }
        )


# --------------------------------------------------------------------------------------
# The declared assignment law: allocation, scheme and design
# --------------------------------------------------------------------------------------

SCHEMES = ("independent", "blocked", "adaptive", "quota", "fixed_counts")
UPTAKE = UptakeSpec(fact="took_up")
SKEWED = {"control": 0.75, "treatment": 0.25}


def _law_designs() -> dict[str, dict[str, Any]]:
    designs: dict[str, dict[str, Any]] = {
        "control_only": {"control": "control"},
        "randomized_bare": {"design": Randomized(control_group="control")},
        "shares_only": {"design": Randomized(control_group="control", allocation=HALF)},
        "weights_only": {
            "design": Randomized(control_group="control", allocation={"control": 3, "treatment": 2})
        },
    }
    for scheme in SCHEMES:
        designs[f"{scheme}_only"] = {
            "design": Randomized(control_group="control", allocation_scheme=scheme)
        }
        designs[f"{scheme}_with_shares"] = {
            "design": Randomized(control_group="control", allocation=HALF, allocation_scheme=scheme)
        }
    return designs


@call("law.summary_grid", "every allocation and scheme declaration on a unit summary")
def _() -> Any:
    return {
        name: diagnose(
            *summary(**options), reads=("srm", "health", "integrity"), populations=("assigned",)
        )
        for name, options in _law_designs().items()
    }


@call("law.summary_grid_expected", "the same declarations with expected shares passed at the call")
def _() -> Any:
    return {
        name: diagnose(
            *summary(**options), reads=("srm", "health"), populations=("assigned",), expected=SKEWED
        )
        for name, options in _law_designs().items()
    }


@call("law.definitions_grid", "allocation and scheme declared in definitions, with a trigger")
def _() -> Any:
    declarations: dict[str, dict[str, Any]] = {
        "undeclared": {},
        "shares_only": {"allocation": HALF},
        "independent_only": {"scheme": "independent"},
        "independent_with_shares": {"allocation": HALF, "scheme": "independent"},
        "blocked_only": {"scheme": "blocked"},
        "blocked_with_shares": {"allocation": HALF, "scheme": "blocked"},
        "weights": {"allocation": {"control": 3, "treatment": 2}, "scheme": "independent"},
    }
    out = {}
    for name, declared in declarations.items():
        with native(event_rows(people()), definitions(**declared)) as (experiment, reader, _):
            out[name] = diagnose(experiment, reader, reads=("srm", "health", "integrity"))
            out[f"{name}:expected"] = diagnose(
                experiment, reader, reads=("srm", "health"), expected=SKEWED
            )
    return out


def _encouraged(units: Sequence[Mapping[str, Any]]) -> pa.Table:
    return pa.Table.from_pylist(
        [
            {**row, "took_up": int(row["arm"] == "treatment" and index % 3 != 0)}
            for index, row in enumerate(summary_rows(units))
        ]
    )


@call("law.encouragement", "Encouragement counts randomized assignment, not uptake")
def _() -> Any:
    out = {}
    for name, options in {
        "bare": {},
        "shares_only": {"allocation": HALF},
        "independent": {"allocation": HALF, "allocation_scheme": "independent"},
        "blocked": {"allocation": HALF, "allocation_scheme": "blocked"},
    }.items():
        design = Encouragement(
            control_group="control",
            uptake=UPTAKE,
            one_sided=True,
            exclusion_restriction=ExclusionRestriction(
                justification="the offer acts through uptake"
            ),
            **options,
        )
        binding = from_frame(
            _encouraged(people()),
            shape="summary",
            unit="unit",
            group="arm",
            metrics={"value": "mean"},
            design=design,
        )
        out[name] = diagnose(
            *binding, reads=("srm", "health", "integrity"), populations=("assigned",)
        )
        out[f"{name}:expected"] = diagnose(
            *binding, reads=("srm", "health"), populations=("assigned",), expected=SKEWED
        )
    return out


@call("law.observational", "Observational: no randomized allocation, so the check does not apply")
def _() -> Any:
    rows = [
        {**row, "tenure": float(index % 9), "region": ("north", "south")[index % 2]}
        for index, row in enumerate(summary_rows(people(60, 60)))
    ]
    design = Observational(control_group="control", adjustment={"covariates": ("tenure",)})
    binding = from_frame(
        pa.Table.from_pylist(rows),
        shape="summary",
        unit="unit",
        group="arm",
        metrics={"value": "mean"},
        design=design,
    )
    return {
        "undeclared": diagnose(
            *binding, reads=("srm", "health", "unit_counts"), populations=("assigned",)
        ),
        "expected": diagnose(
            *binding, reads=("srm", "health"), populations=("assigned",), expected=HALF
        ),
    }


@call("law.several_arms", "three arms: declared shares, one arm undeclared, one arm unobserved")
def _() -> Any:
    units = people(arms={"control": 30, "treatment": 22, "variant": 28})
    thirds = {"control": 1, "treatment": 1, "variant": 1}

    def design(allocation: Mapping[str, float]) -> Any:
        return Randomized(
            control_group="control", allocation=allocation, allocation_scheme="independent"
        )

    return {
        "declared": diagnose(
            *summary(units, design=design(thirds)), reads=("srm", "health", "integrity")
        ),
        "arm_undeclared": diagnose(
            *summary(units, design=design(HALF)), reads=("srm", "health", "integrity")
        ),
        "arm_unobserved": diagnose(
            *summary(units, design=design({**thirds, "holdout": 1})),
            reads=("srm", "health", "unit_counts", "integrity"),
        ),
        "expected_overrides_design": diagnose(
            *summary(units, design=design(thirds)),
            reads=("srm", "health"),
            expected={"control": 2, "treatment": 1, "variant": 1},
        ),
        "expected_names_fewer_arms": diagnose(
            *summary(units, design=design(thirds)), reads=("srm", "health"), expected=HALF
        ),
    }


# --------------------------------------------------------------------------------------
# Cluster randomization: the test counts assigned clusters, units are context
# --------------------------------------------------------------------------------------


def clustered_units() -> list[dict[str, Any]]:
    """120 control units in 20 stores and 110 treatment units in 21 stores."""
    return people(120, 110, stores_per_arm=20)


@call("cluster.summary", "unit summary with a cluster column, at both intervention grains")
def _() -> Any:
    units = clustered_units()
    return {
        "unit_intervention": diagnose(
            *summary(units, design=INDEPENDENT, cluster="store"),
            reads=("srm", "health", "unit_counts", "integrity"),
            populations=("assigned",),
        ),
        "cluster_intervention": diagnose(
            *summary(units, design=INDEPENDENT, cluster="store", intervention_grain="cluster"),
            reads=("srm", "health", "unit_counts", "integrity"),
            populations=("assigned",),
        ),
        "few_clusters": diagnose(
            *summary(design=INDEPENDENT, cluster="store"),
            reads=("srm", "health", "unit_counts", "integrity"),
            populations=("assigned",),
        ),
        "expected": diagnose(
            *summary(units, design=INDEPENDENT, cluster="store"),
            reads=("srm", "health"),
            populations=("assigned",),
            expected=SKEWED,
        ),
    }


@call("cluster.panel", "unit panel with a cluster column")
def _() -> Any:
    units = clustered_units()
    stores = {u["unit"]: u["store"] for u in units}

    def frame(rows: list[dict[str, Any]]) -> pa.Table:
        return pa.Table.from_pylist([{**row, "store": stores[row["unit"]]} for row in rows])

    return attempt(
        lambda: diagnose(
            *panel(units, frame=frame, design=INDEPENDENT, cluster="store"),
            reads=("srm", "health", "unit_counts", "integrity"),
            populations=("assigned",),
        )
    )


@call("cluster.moments", "moments of a clustered summary: what the replay keeps of the grain")
def _() -> Any:
    experiment, reader = summary(clustered_units(), design=INDEPENDENT, cluster="store")
    return attempt(
        lambda: diagnose(
            *replayed(experiment, reader, metrics={"value": "mean"}, design=INDEPENDENT),
            reads=("srm", "health", "unit_counts", "integrity"),
            populations=("assigned",),
        )
    )


@call("cluster.definitions", "definitions with a cluster: cluster-grain test, history refused")
def _() -> Any:
    declared = definitions(cluster="store_id", **DECLARED)
    with native(event_rows(clustered_units()), declared) as (experiment, reader, _):
        return diagnose(experiment, reader)


@call("cluster.artifact", "clustered artifact: assigned clusters, not member units")
def _() -> Any:
    declared = definitions(cluster="store_id", **DECLARED)
    out: dict[str, Any] = {}
    with native(event_rows(clustered_units()), declared) as (experiment, reader, con):
        catalog = unit_day_artifact_extension_catalog(artifact_context(experiment, reader))
        kinds = sorted({entry.request.kind for entry in catalog})
        out["catalog_kinds"] = kinds
        for name, chosen in (("all_extensions", kinds), ("trigger_extensions", TRIGGER_KINDS)):
            try:
                with adopted(experiment, reader, con, chosen) as artifact:
                    out[name] = diagnose(*artifact)
            except Exception as error:
                out[name] = {"$raised": raised(error)}
    return out


# --------------------------------------------------------------------------------------
# Unassigned and mixed-assignment units
# --------------------------------------------------------------------------------------


def _with_unassigned(units: Sequence[Mapping[str, Any]], count: int = 3) -> list[dict[str, Any]]:
    extra = [
        {**units[0], "unit": f"x{index:03d}", "arm": None, "trigger_day": None}
        for index in range(count)
    ]
    return [*units, *extra]


@call(
    "accounting.frame_unassigned",
    "units without an arm in a frame: refused, or excluded and counted",
)
def _() -> Any:
    units = _with_unassigned(people())
    out: dict[str, Any] = {}
    for shape, build in (("summary", summary), ("panel", panel)):
        out[f"{shape}:error"] = attempt(lambda b=build: b(units, design=INDEPENDENT) and None)
        out[f"{shape}:exclude"] = attempt(
            lambda b=build: diagnose(
                *b(units, design=INDEPENDENT, on_unassigned="exclude"),
                reads=("srm", "health", "unit_counts", "integrity"),
                populations=("assigned",),
            )
        )
    experiment, reader = summary(units, design=INDEPENDENT, on_unassigned="exclude")
    out["moments_of_summary:exclude"] = attempt(
        lambda: diagnose(
            *replayed(experiment, reader, metrics={"value": "mean"}, design=INDEPENDENT),
            reads=("srm", "health", "unit_counts", "integrity"),
            populations=("assigned",),
        )
    )
    return out


@call("accounting.frame_mixed", "a unit under two arms in a frame")
def _() -> Any:
    units = people()
    twice = [*units, {**units[0], "arm": "treatment"}]
    return {
        "summary": attempt(
            lambda: diagnose(
                *summary(twice, design=INDEPENDENT),
                reads=("srm", "unit_counts"),
                populations=("assigned",),
            )
        ),
        "panel": attempt(
            lambda: diagnose(
                *panel(twice, design=INDEPENDENT),
                reads=("srm", "unit_counts"),
                populations=("assigned",),
            )
        ),
    }


def _accounting_events() -> list[dict[str, Any]]:
    """The shared units, three unassigned units and two units enrolled under both arms."""
    units = people()
    rows = event_rows(_with_unassigned(units))
    for u in units[:2]:
        rows.append(
            {
                "user_id": u["unit"],
                "group_id": "treatment",
                "store_id": u["store"],
                "ts": datetime(2024, 1, u["day"], 11),
                "event": "enrolled",
                "value": 0.0,
                "experiment_id": "exp",
            }
        )
    return rows


@call(
    "accounting.definitions", "unassigned and mixed units in a warehouse, per on_mixed_assignment"
)
def _() -> Any:
    out: dict[str, Any] = {}
    for policy in ("error", "warn", "exclude"):
        with native(_accounting_events(), definitions(**DECLARED), on_mixed_assignment=policy) as (
            experiment,
            reader,
            _,
        ):
            out[policy] = diagnose(experiment, reader)
    return out


@call(
    "accounting.artifact", "an artifact keeps unassigned and mixed totals only with count evidence"
)
def _() -> Any:
    out: dict[str, Any] = {}
    with native(_accounting_events(), definitions(**DECLARED), on_mixed_assignment="exclude") as (
        experiment,
        reader,
        con,
    ):
        for name, kinds in (("with_counts", TRIGGER_KINDS), ("without_counts", ())):
            try:
                with adopted(experiment, reader, con, kinds) as artifact:
                    out[name] = diagnose(
                        *artifact, reads=("srm", "health", "unit_counts", "integrity")
                    )
                    out[f"{name}:moments"] = attempt(
                        lambda a=artifact: diagnose(
                            *replayed(*a, metrics={"revenue": "mean"}, design=INDEPENDENT),
                            reads=("srm", "unit_counts"),
                            populations=("assigned",),
                        )
                    )
            except Exception as error:
                out[name] = {"$raised": raised(error)}
    return out


# --------------------------------------------------------------------------------------
# Trigger evidence: balance, rates, maturity, feeds and assumptions
# --------------------------------------------------------------------------------------

TRIGGERED_VIEW = ("run", "total", "triggered")


def triggered_integrity(experiment: Any, reader: Any) -> Any:
    """The integrity ``run`` records when the triggered population is the one read."""
    view, grain, population = TRIGGERED_VIEW
    scope = View(view=view, grain=grain, population=population)
    return integrity_of(run(experiment.with_views(scope), reader, views=(scope,)))


@call("trigger.no_snapshot_evidence", "a trigger without pinned snapshot evidence: unavailable")
def _() -> Any:
    with native(event_rows(people()), definitions(**DECLARED), evidence=None) as (
        experiment,
        reader,
        _,
    ):
        return diagnose(experiment, reader)


@call("trigger.triggered_run", "run on the triggered population: its integrity is not checked")
def _() -> Any:
    with native(event_rows(people()), definitions(**DECLARED)) as (experiment, reader, _):
        return {"integrity": attempt(lambda: triggered_integrity(experiment, reader))}


@call("trigger.never_fires", "a declared trigger that fires for no unit")
def _() -> Any:
    rows = event_rows(people(trigger_every=0))
    with native(rows, definitions(**DECLARED)) as (experiment, reader, _):
        return {
            **diagnose(experiment, reader),
            "planning_baseline": attempt(lambda: planning_baseline(experiment, reader, "revenue")),
            "triggered_integrity": attempt(lambda: triggered_integrity(experiment, reader)),
        }


@call(
    "trigger.fires_in_one_arm", "a trigger that never fires in control is refused as the treatment"
)
def _() -> Any:
    rows = event_rows(people(trigger_every={"treatment": 2}))
    with native(rows, definitions(**DECLARED)) as (experiment, reader, _):
        return {
            **diagnose(experiment, reader),
            "planning_baseline": attempt(lambda: planning_baseline(experiment, reader, "revenue")),
            "triggered_integrity": attempt(lambda: triggered_integrity(experiment, reader)),
        }


@call(
    "trigger.balance_against_assignment", "assigned alarm beside balanced triggers, and the reverse"
)
def _() -> Any:
    out = {}
    for name, units in (
        # 300 against 150 assigned, 75 against 75 triggered.
        ("assigned_fails", people(300, 150, trigger_every={"control": 4, "treatment": 2})),
        # 200 against 200 assigned, 200 against 50 triggered.
        ("triggered_fails", people(200, 200, trigger_every={"control": 1, "treatment": 4})),
    ):
        with native(event_rows(units), definitions(**DECLARED)) as (experiment, reader, _):
            out[name] = diagnose(
                experiment, reader, reads=("srm", "health", "trigger_rates", "integrity")
            )
    return out


@call("trigger.maturity", "trigger maturity edges as the observation cutoff moves")
def _() -> Any:
    out = {}
    for name, cutoff in (
        ("before_start", datetime(2023, 12, 30, tzinfo=UTC)),
        ("before_any_trigger", datetime(2024, 1, 3, tzinfo=UTC)),
        ("mid_enrollment", datetime(2024, 1, 5, tzinfo=UTC)),
        ("window_open", datetime(2024, 1, 10, tzinfo=UTC)),
        ("window_closed", datetime(2024, 1, 16, tzinfo=UTC)),
        ("long_after", datetime(2024, 3, 1, tzinfo=UTC)),
    ):
        with native(event_rows(people()), definitions(**DECLARED), evidence=certified(cutoff)) as (
            experiment,
            reader,
            _,
        ):
            out[name] = diagnose(
                experiment, reader, reads=("srm", "health", "unit_counts", "trigger_rates")
            )
    return out


@call("trigger.feed_watermarks", "feed completeness: certified, behind the cutoff, missing")
def _() -> Any:
    out = {}
    for name, evidence in (
        ("at_cutoff", certified()),
        ("ahead_of_cutoff", certified(events=CUTOFF + timedelta(days=1))),
        ("behind_cutoff", certified(events=CUTOFF - timedelta(days=5))),
        ("no_feed_certificate", SourceSnapshotEvidence(CUTOFF, {})),
        ("other_feed_only", SourceSnapshotEvidence(CUTOFF, {"elsewhere": CUTOFF})),
    ):
        try:
            with native(event_rows(people()), definitions(**DECLARED), evidence=evidence) as (
                experiment,
                reader,
                _,
            ):
                out[name] = diagnose(experiment, reader, reads=("srm", "health", "trigger_rates"))
        except Exception as error:
            out[name] = {"$raised": raised(error)}
    return out


@call("trigger.feed_kinds", "SQL-backed trigger and assignment, an uptake feed, an unused feed")
def _() -> Any:
    surface_sql = "SELECT user_id, ts, group_id FROM events WHERE event = 'saw_surface'"
    enrolled_sql = "SELECT user_id AS unit_id, ts, group_id FROM events WHERE event = 'enrolled'"
    other_feed = {
        "sql": "SELECT * FROM events",
        "timestamp_column": "ts",
        "entities": ["user_id"],
    }
    cases = {
        "sql_trigger": definitions(
            trigger="events",
            exposures=[
                {"name": "assignment", "fact": "enrolled"},
                {"name": "events", "sql": surface_sql},
            ],
            **DECLARED,
        ),
        "sql_trigger_with_unit_id": definitions(
            trigger="surface",
            exposures=[
                {"name": "assignment", "fact": "enrolled"},
                {"name": "surface", "sql": surface_sql.replace("user_id,", "user_id AS unit_id,")},
            ],
            **DECLARED,
        ),
        "sql_assignment": definitions(
            exposures=[
                {"name": "events", "sql": enrolled_sql},
                {"name": "saw_surface", "fact": "saw_surface"},
            ],
            experiment={"exposure": "events"},
            **DECLARED,
        ),
        "unused_feed": definitions(
            fact_sources=[
                {
                    **other_feed,
                    "name": "unused",
                    "facts": [{"name": "unused_fact", "column": "value"}],
                }
            ],
            **DECLARED,
        ),
        "uptake_feed": definitions(
            fact_sources=[
                {
                    **other_feed,
                    "name": "uptake_events",
                    "facts": [{"name": "saw_surface_too", "column": None}],
                }
            ],
            design={
                "mechanism": "encouragement",
                "uptake": {"fact": "saw_surface_too", "window_days": 1},
                "one_sided": False,
                "exclusion_restriction": {"justification": "the offer acts through uptake"},
            },
            **DECLARED,
        ),
    }
    out = {}
    for name, declared in cases.items():
        try:
            with native(event_rows(people()), declared) as (experiment, reader, _):
                out[name] = diagnose(experiment, reader, reads=("srm", "health", "trigger_rates"))
        except Exception as error:
            out[name] = {"$raised": raised(error)}
    return out


@call("trigger.registered_family", "a registered sequential plan: the triggered family guarantee")
def _() -> Any:
    orders = {
        "name": "orders",
        "type": "mean",
        "entity": "user_id",
        "fact": "revenue",
        "aggregation": "count",
        "window_days": 7,
    }
    plans = {
        "primary_only": {
            "primary": "revenue",
            "alternative": "two-sided",
            "inference": {"kind": "asymptotic_mean"},
        },
        "with_secondary": {
            "primary": "revenue",
            "secondaries": ["orders"],
            "alternative": "two-sided",
            "inference": {"kind": "asymptotic_mean"},
        },
    }
    out = {}
    for name, plan in plans.items():
        try:
            with native(
                event_rows(people()), definitions(plan=plan, metrics=[orders], **DECLARED)
            ) as (experiment, reader, _):
                out[name] = diagnose(experiment, reader, reads=("health",))
        except Exception as error:
            out[name] = {"$raised": raised(error)}
    return out


@call("trigger.empty_warehouse", "no events at all: a complete report with unavailable checks")
def _() -> Any:
    with native(event_table([]), definitions(**DECLARED)) as (experiment, reader, _):
        return diagnose(experiment, reader)


@call("trigger.expected_allocation", "health_check's expected_allocation on a triggered experiment")
def _() -> Any:
    cases: dict[str, Any] = {
        "valid": HALF,
        "weights": {"control": 3, "treatment": 1},
        "zero_share": {"control": 0.0, "treatment": 1.0},
        "nan_share": {"control": math.nan, "treatment": 1.0},
        "names_accounting": {**HALF, UNASSIGNED: 0.1},
        "extra_arm": {**HALF, "holdout": 0.2},
        "missing_arm": {"control": 1.0},
        "empty": {},
    }
    out: dict[str, Any] = {}
    for declared_name, declared in (
        ("undeclared", {}),
        ("blocked", {"scheme": "blocked"}),
        ("declared", DECLARED),
    ):
        with native(event_rows(people()), definitions(**declared)) as (experiment, reader, _):
            for name, expected in cases.items():
                out[f"{declared_name}:{name}"] = attempt(
                    lambda e=expected: health_of(
                        health_check(experiment, reader, expected_allocation=e)
                    )
                )
    with native(event_rows(people(trigger_every=0)), definitions(scheme="blocked")) as (
        experiment,
        reader,
        _,
    ):
        # Shares are validated before the empty trigger population is counted.
        out["never_fires:zero_share"] = attempt(
            lambda: health_of(
                health_check(
                    experiment, reader, expected_allocation={"control": 0.0, "treatment": 1.0}
                )
            )
        )
    return out


# --------------------------------------------------------------------------------------
# Artifacts: which extensions each check needs
# --------------------------------------------------------------------------------------


@call("artifact.extensions", "an artifact published with each subset of the trigger extensions")
def _() -> Any:
    subsets: dict[str, tuple[str, ...]] = {
        "none": (),
        "assignment_counts": ("assignment_counts",),
        "trigger_population": ("trigger_population",),
        "trigger_measure_stats": ("trigger_measure_stats",),
        "population_and_counts": ("trigger_population", "assignment_counts"),
        "population_and_stats": ("trigger_population", "trigger_measure_stats"),
    }
    out: dict[str, Any] = {}
    with native(event_rows(people()), definitions(**DECLARED)) as (experiment, reader, con):
        for name, kinds in subsets.items():
            try:
                with adopted(experiment, reader, con, kinds) as artifact:
                    out[name] = diagnose(
                        *artifact, reads=("srm", "health", "unit_counts", "trigger_rates")
                    )
            except Exception as error:
                out[name] = {"$raised": raised(error)}
    return out


@call(
    "artifact.declarations", "artifacts of experiments without a trigger or without an allocation"
)
def _() -> Any:
    out: dict[str, Any] = {}
    for name, declared in (
        ("untriggered", definitions(trigger=None, **DECLARED)),
        ("undeclared", definitions()),
        ("shares_only", definitions(allocation=HALF)),
    ):
        with native(event_rows(people()), declared) as (experiment, reader, con):
            try:
                with adopted(experiment, reader, con) as artifact:
                    out[name] = diagnose(*artifact, reads=("srm", "health", "integrity"))
                    out[f"{name}:expected"] = diagnose(
                        *artifact, reads=("srm", "health"), expected=SKEWED
                    )
            except Exception as error:
                out[name] = {"$raised": raised(error)}
    return out


@call("artifact.uncertified", "an artifact published from a source without feed certificates")
def _() -> Any:
    out: dict[str, Any] = {}
    for name, evidence in (
        ("no_evidence", None),
        ("no_feed_certificate", SourceSnapshotEvidence(CUTOFF, {})),
        ("behind_cutoff", certified(events=CUTOFF - timedelta(days=5))),
    ):
        try:
            with native(event_rows(people()), definitions(**DECLARED), evidence=evidence) as (
                experiment,
                reader,
                con,
            ):
                with adopted(experiment, reader, con) as artifact:
                    out[name] = diagnose(*artifact, reads=("srm", "health", "trigger_rates"))
        except Exception as error:
            out[name] = {"$raised": raised(error)}
    return out


# --------------------------------------------------------------------------------------
# Switchbacks have their own assignment law
# --------------------------------------------------------------------------------------

SWITCHBACK_READS = ("srm", "health", "unit_counts", "trigger_rates", "history", "integrity")


def _order_rows(units: int = 6, cycles: int = 4) -> list[dict[str, Any]]:
    ct, tc = ("control", "treatment"), ("treatment", "control")
    return [
        {
            "unit": f"u{unit}",
            "cycle": cycle,
            "period": period,
            "step": step,
            "group": group,
            "value": 10.0
            + unit
            + 0.5 * cycle
            + 0.25 * period
            + (2.0 if group == "treatment" else 0.0)
            + 0.125 * ((unit * 3 + cycle * 5 + period) % 7),
        }
        for unit in range(units)
        for cycle in range(cycles)
        for period, group in enumerate(ct if (unit + cycle + unit * cycle) % 3 else tc)
        for step in range(2)
    ]


def _window_rows(
    stores: int, windows: int, treated: Callable[[int, int], bool]
) -> list[dict[str, Any]]:
    return [
        {
            "store": f"s{store:02d}",
            "window": window,
            "arm": "treatment" if treated(store, window) else "control",
            "orders": 10.0 + store + 0.25 * (window % 4) + 0.125 * ((store * 5 + window * 3) % 7),
        }
        for store in range(stores)
        for window in range(windows)
    ]


def _window_binding(rows: list[dict[str, Any]], probability: float = 0.5) -> tuple[Any, Any]:
    return from_switchback_frame(
        pl.DataFrame(rows),
        unit="store",
        cycle="window",
        group="arm",
        metrics=[MetricSpec(name="orders", preferred_direction="increase")],
        identification=Randomized(control_group="control"),
        assignment=SwitchbackAssignment(
            sequence=BernoulliWindowOrder(
                probability_treated=probability, independence_unit="unit_cycle"
            ),
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        ),
        plan=AnalysisPlan(primary="orders"),
    )


@call("switchback.order_law", "order randomization is not a unit-arm allocation: unavailable")
def _() -> Any:
    out = {}
    for name, design in (
        ("with_allocation", Randomized(control_group="control", allocation=HALF)),
        ("independent", INDEPENDENT),
    ):
        out[name] = attempt(
            lambda d=design: diagnose(
                *from_switchback_frame(
                    pa.Table.from_pylist(_order_rows()),
                    unit="unit",
                    cycle="cycle",
                    period="period",
                    step="step",
                    group="group",
                    metrics={"value": "mean"},
                    identification=d,
                    assignment=SwitchbackAssignment(
                        sequence=IndependentBernoulliOrder(probability_ct=0.5),
                        window=SwitchbackWindow(washout_steps=1, observation_steps=1),
                    ),
                    contrast_references={"value": UnitCycleTApproximation()},
                ),
                reads=SWITCHBACK_READS,
                populations=("assigned",),
            )
        )
    return out


@call(
    "switchback.window_law", "per-window coin flip: window counts tested against the declared law"
)
def _() -> Any:
    cases: dict[str, tuple[list[dict[str, Any]], float]] = {
        "balanced": (_window_rows(10, 10, lambda s, w: (s * 3 + w + (s * w) % 3) % 2 == 0), 0.5),
        "lopsided": (_window_rows(10, 12, lambda s, w: (s + w) % 6 != 0), 0.5),
        "lopsided_as_declared": (_window_rows(10, 12, lambda s, w: (s + w) % 6 != 0), 0.8),
        "one_window_per_arm": (_window_rows(6, 2, lambda s, w: (s + w) % 2 == 0), 0.5),
        "one_treated_window": (_window_rows(6, 3, lambda s, w: w == s % 3), 0.5),
    }
    return {
        name: attempt(
            lambda r=rows, p=probability: diagnose(
                *_window_binding(r, p), reads=SWITCHBACK_READS, populations=("assigned",)
            )
        )
        for name, (rows, probability) in cases.items()
    }


@call("switchback.fixed_count", "fixed-count order: arm counts are fixed, so nothing to test")
def _() -> Any:
    pattern = ("control", "treatment", "treatment", "control")
    rows = [
        {
            "unit": f"u{unit}",
            "cycle": cycle,
            "period": period,
            "step": 0,
            "group": pattern[(period + unit + cycle) % 4],
            "value": 10.0 + unit + 0.5 * cycle + 0.125 * ((unit * 3 + cycle * 5 + period) % 7),
        }
        for unit in range(6)
        for cycle in range(6)
        for period in range(4)
    ]
    return attempt(
        lambda: diagnose(
            *from_switchback_frame(
                pl.DataFrame(rows),
                unit="unit",
                cycle="cycle",
                period="period",
                step="step",
                group="group",
                metrics=[MetricSpec(name="value", preferred_direction="increase")],
                identification=Randomized(control_group="control", allocation=HALF),
                assignment=SwitchbackAssignment(
                    periods_per_cycle=4,
                    sequence=FixedCountOrder(treated_periods=2, independence_unit="unit_cycle"),
                    window=SwitchbackWindow(washout_steps=0, observation_steps=1),
                ),
                plan=AnalysisPlan(primary="value"),
            ),
            reads=SWITCHBACK_READS,
            populations=("assigned",),
        )
    )


# --------------------------------------------------------------------------------------
# Refusals of the source-bound calls
# --------------------------------------------------------------------------------------


@call("refusal.srm_arguments", "workflows.srm: population, alpha, inference and expected refusals")
def _() -> Any:
    experiment, reader = summary(design=INDEPENDENT)
    cases: dict[str, dict[str, Any]] = {
        "population_unknown": {"population": "exposed"},
        "population_none": {"population": None},
        "alpha_zero": {"alpha": 0.0},
        "alpha_one": {"alpha": 1.0},
        "alpha_nan": {"alpha": math.nan},
        "alpha_string": {"alpha": "0.05"},
        "alpha_typical": {"alpha": 0.05},
        "inference_unknown": {"inference": "sequential"},
        "inference_none": {"inference": None},
        "expected_names_accounting": {"expected": {**HALF, UNASSIGNED: 0.1}},
        "expected_zero_share": {"expected": {"control": 0.0, "treatment": 1.0}},
        "expected_nan_share": {"expected": {"control": math.nan, "treatment": 1.0}},
        "expected_inf_share": {"expected": {"control": math.inf, "treatment": 1.0}},
        "expected_underflows": {"expected": {"control": 5e-324, "treatment": 1e308}},
        "expected_empty": {"expected": {}},
        "expected_missing_arm": {"expected": {"control": 1.0}},
        "expected_extra_arm": {"expected": {**HALF, "holdout": 0.25}},
        "expected_list": {"expected": [0.5, 0.5]},
        "expected_strings": {"expected": {"control": "0.5", "treatment": "0.5"}},
        # Which refusal wins when two apply.
        "population_before_alpha": {"population": "exposed", "alpha": 2.0},
        "expected_before_alpha": {"expected": {"control": 0.0, "treatment": 1.0}, "alpha": 2.0},
        "expected_before_inference": {
            "expected": {"control": 0.0, "treatment": 1.0},
            "inference": "x",
        },
        "triggered_before_expected": {
            "population": "triggered",
            "expected": {"control": 0.0, "treatment": 1.0},
        },
    }
    out = each(
        {
            f"{inference}:{name}": lambda o=options, i=inference: srm(
                experiment, reader, **{"inference": i, **o}
            )
            for inference in INFERENCES
            for name, options in cases.items()
        }
    )
    undeclared = summary()
    out.update(
        each(
            {
                # The missing declaration is refused before the request is read.
                "undeclared:alpha_zero": lambda: srm(*undeclared, alpha=0.0),
                "undeclared:inference_unknown": lambda: srm(*undeclared, inference="x"),
                "undeclared:population_unknown": lambda: srm(*undeclared, population="x"),
                "undeclared:expected_zero_share": lambda: srm(
                    *undeclared, expected={"control": 0.0, "treatment": 1.0}
                ),
                "undeclared:fixed:expected_zero_share": lambda: srm(
                    *undeclared, inference="fixed", expected={"control": 0.0, "treatment": 1.0}
                ),
                "undeclared:fixed:alpha_zero": lambda: srm(
                    *undeclared, inference="fixed", expected=HALF, alpha=0.0
                ),
            }
        )
    )
    return out


@call("refusal.health_arguments", "health_check: which expected_allocation errors raise")
def _() -> Any:
    cases: dict[str, Any] = {
        "names_accounting": {**HALF, MIXED: 0.1},
        "zero_share": {"control": 0.0, "treatment": 1.0},
        "negative_share": {"control": -1.0, "treatment": 1.0},
        "nan_share": {"control": math.nan, "treatment": 1.0},
        "underflows": {"control": 5e-324, "treatment": 1e308},
        "smallest_share": {"control": 5e-324, "treatment": 1.0},
        "empty": {},
        "missing_arm": {"control": 1.0},
        "extra_arm": {**HALF, "holdout": 0.25},
        "list": [0.5, 0.5],
        "strings": {"control": "0.5", "treatment": "0.5"},
    }
    out: dict[str, Any] = {}
    for design_name, binding in (
        ("independent", summary(design=INDEPENDENT)),
        (
            "scheme_only",
            summary(design=Randomized(control_group="control", allocation_scheme="independent")),
        ),
        ("undeclared", summary()),
    ):
        for name, expected in cases.items():
            out[f"{design_name}:{name}"] = attempt(
                lambda b=binding, e=expected: health_of(health_check(*b, expected_allocation=e))
            )
    return out


@call(
    "refusal.reader_and_experiment", "closed reader, a reader of another experiment, wrong objects"
)
def _() -> Any:
    experiment, reader = summary(design=INDEPENDENT)
    other_experiment, other_reader = panel(design=INDEPENDENT)
    closed_experiment, closed_reader = summary(design=INDEPENDENT)
    closed_reader.close()
    calls: dict[str, Callable[[Any, Any], Any]] = {
        "srm": lambda e, r: srm(e, r),
        "health_check": lambda e, r: health_of(health_check(e, r)),
        "unit_counts": lambda e, r: unit_counts(e, r),
        "trigger_rates": lambda e, r: trigger_rates(e, r),
        "allocation_history": lambda e, r: allocation_history(e, r),
    }
    pairs = {
        "closed": (closed_experiment, closed_reader),
        "other_reader": (experiment, other_reader),
        "swapped": (reader, experiment),
        "none": (None, None),
        "experiment_only": (experiment, None),
    }
    return each(
        {
            f"{pair}:{name}": lambda f=function, a=arguments: f(*a)
            for pair, arguments in pairs.items()
            for name, function in calls.items()
        }
    )


# --------------------------------------------------------------------------------------
# The receive-only health models
# --------------------------------------------------------------------------------------


def _check(**fields: Any) -> Any:
    return HealthCheck(
        **{
            "check": "trigger_rates",
            "analysis_population": "triggered",
            "availability": "available",
            "conclusion": "descriptive",
            "context": {"description": "observed shares"},
            **fields,
        }
    )


@call("models.health_check", "HealthCheck: what a valid check holds and which combinations refuse")
def _() -> Any:
    nested = {"details": {"feeds": ["events"]}, "reason": "no counts"}
    owned = _check(availability="unavailable", conclusion=None, context=nested, code="x.y")
    nested["details"]["feeds"].append("changed after construction")

    def mutate_context() -> Any:
        owned.context["details"]["feeds"] = ()

    def mutate_rates() -> Any:
        _check(rates={"control": 0.25}).rates["control"] = 0.5

    return {
        "owned": owned,
        **each(
            {
                "available": lambda: _check(rates={"control": 0.25, "treatment": 0.5}),
                "available_empty_context": lambda: _check(context={}),
                "available_without_conclusion": lambda: _check(conclusion=None),
                "unavailable": lambda: _check(
                    availability="unavailable", conclusion=None, context={"reason": "unknown"}
                ),
                "unavailable_with_conclusion": lambda: _check(availability="unavailable"),
                "unavailable_without_context": lambda: _check(
                    availability="unavailable", conclusion=None, context={}
                ),
                "not_applicable": lambda: _check(
                    availability="not_applicable", conclusion=None, context={"reason": "no trigger"}
                ),
                "not_applicable_with_conclusion": lambda: _check(availability="not_applicable"),
                "not_applicable_without_context": lambda: _check(
                    availability="not_applicable", conclusion=None, context={}
                ),
                "conclusion_before_context": lambda: _check(availability="unavailable", context={}),
                "check_unknown": lambda: _check(check="sample_ratio"),
                "population_unknown": lambda: _check(analysis_population="exposed"),
                "availability_unknown": lambda: _check(availability="partial"),
                "conclusion_unknown": lambda: _check(conclusion="passed"),
                "context_missing": lambda: HealthCheck(
                    check="trigger_rates",
                    analysis_population="triggered",
                    availability="available",
                    conclusion="descriptive",
                ),
                "context_none": lambda: _check(context=None),
                "srm_mapping": lambda: _check(
                    check="assigned_allocation",
                    analysis_population="assigned",
                    conclusion="not_rejected",
                    srm=sample_ratio_mismatch(LOPSIDED, expected=HALF).model_dump(),
                ),
                "srm_nonfinite_marker": lambda: _check(
                    srm={
                        **sample_ratio_mismatch(LOPSIDED, expected=HALF).model_dump(),
                        "chi2_stat": {"$nonfinite_float": "inf"},
                    }
                ),
                "srm_unknown_marker": lambda: _check(
                    srm={
                        **sample_ratio_mismatch(LOPSIDED, expected=HALF).model_dump(),
                        "chi2_stat": {"$nonfinite_float": "huge"},
                    }
                ),
                "mutate_context": mutate_context,
                "mutate_rates": mutate_rates,
                "dump_json": lambda: owned.model_dump_json(),
                "json_round_trip_equal": lambda: (
                    HealthCheck.model_validate_json(owned.model_dump_json()) == owned
                ),
                "pickle_equal": lambda: pickle.loads(pickle.dumps(owned)) == owned,
                "deepcopy_equal": lambda: copy.deepcopy(owned) == owned,
            }
        ),
    }


@call(
    "models.experiment_health", "ExperimentHealth: stable order, round trips, non-finite statistics"
)
def _() -> Any:
    rates = _check()
    assigned = _check(
        check="assigned_allocation",
        analysis_population="assigned",
        conclusion="not_rejected",
        context={},
    )
    report = health_check(*summary(design=INDEPENDENT))
    extreme = health_check(
        *summary(design=Randomized(control_group="control", allocation_scheme="independent")),
        expected_allocation={"control": 5e-324, "treatment": 1.0},
    )

    def assign() -> Any:
        report.checks = ()

    def round_trips(value: Any) -> dict[str, Any]:
        return each(
            {
                "json_equal": lambda: (
                    ExperimentHealth.model_validate_json(value.model_dump_json()) == value
                ),
                "json_same_snapshot": lambda: (
                    ExperimentHealth.model_validate_json(value.model_dump_json()).source_snapshot_id
                    == value.source_snapshot_id
                ),
                "pickle_equal": lambda: pickle.loads(pickle.dumps(value)) == value,
                "deepcopy_equal": lambda: copy.deepcopy(value) == value,
                "python_dump_equal": lambda: (
                    ExperimentHealth.model_validate(value.model_dump(mode="python")) == value
                ),
            }
        )

    return {
        **each(
            {
                "empty": lambda: ExperimentHealth(checks=()),
                "ordered": lambda: ExperimentHealth(
                    checks=[assigned, rates],
                    source_snapshot_id="snapshot-1",
                    source_cutoff="2024-01-16",
                ),
                "out_of_order": lambda: ExperimentHealth(checks=(rates, assigned)),
                "metric_order": lambda: ExperimentHealth(
                    checks=(
                        _check(check="trigger_maturity", metric="b"),
                        _check(check="trigger_maturity", metric="a"),
                    )
                ),
                "feed_order": lambda: ExperimentHealth(
                    checks=(
                        _check(check="feed_completeness", feed="b"),
                        _check(check="feed_completeness", feed="a"),
                    )
                ),
                "duplicates": lambda: ExperimentHealth(checks=(rates, rates)),
                "checks_string": lambda: ExperimentHealth(checks="assigned_allocation"),
                "checks_mapping": lambda: ExperimentHealth(checks={"a": rates}),
                "checks_none": lambda: ExperimentHealth(checks=None),
                "checks_generator": lambda: ExperimentHealth(checks=(c for c in (assigned,))),
                "checks_of_mappings": lambda: ExperimentHealth(checks=[assigned.model_dump()]),
                "checks_missing": lambda: ExperimentHealth(),
                "assign_field": assign,
                "extreme_json": lambda: extreme.model_dump_json(),
            }
        ),
        "report": round_trips(report),
        "extreme": round_trips(extreme),
        "extreme_chi2": attempt(lambda: extreme.checks[0].srm.chi2_stat),
    }


# --------------------------------------------------------------------------------------
# State between calls: snapshots, cumulative looks and saved files
# --------------------------------------------------------------------------------------


@call("state.health_snapshots", "health_check twice, after new rows arrive, and after rows vanish")
def _() -> Any:
    late = event_rows(people(31, 0)[23:])
    out: dict[str, Any] = {}
    with native(event_rows(people()), definitions(**DECLARED)) as (experiment, reader, con):

        def look(step: str) -> Any:
            out[f"{step}:health"] = attempt(lambda: health_of(health_check(experiment, reader)))
            out[f"{step}:srm"] = attempt(lambda: srm(experiment, reader))
            out[f"{step}:unit_counts"] = attempt(lambda: unit_counts(experiment, reader))
            return health_check(experiment, reader).source_snapshot_id

        first = look("1_first")
        second = look("2_repeat")
        con.insert("events", event_table(late))
        third = look("3_after_insert")
        con.raw_sql("DELETE FROM events WHERE group_id = 'treatment' AND user_id > 't009'")
        fourth = look("4_after_delete")
        con.raw_sql("DELETE FROM events")
        fifth = look("5_after_truncate")
        out["same_snapshot"] = {
            "1_2": first == second,
            "2_3": second == third,
            "3_4": third == fourth,
            "4_5": fourth == fifth,
        }
    return out


@call("state.frame_snapshots", "a frame's snapshot id across repeated calls and equal rebinding")
def _() -> Any:
    experiment, reader = summary(design=INDEPENDENT)
    again = summary(design=INDEPENDENT)
    reordered = summary(people()[::-1], design=INDEPENDENT)
    as_polars = summary(frame=pl.DataFrame, design=INDEPENDENT)
    other_value = summary([{**u, "value": u["value"] + 1.0} for u in people()], design=INDEPENDENT)
    ids = each(
        {
            "first": lambda: health_check(experiment, reader).source_snapshot_id,
            "repeat": lambda: health_check(experiment, reader).source_snapshot_id,
            "rebound": lambda: health_check(*again).source_snapshot_id,
            "rows_reversed": lambda: health_check(*reordered).source_snapshot_id,
            "as_polars": lambda: health_check(*as_polars).source_snapshot_id,
            "other_outcomes": lambda: health_check(*other_value).source_snapshot_id,
            "expected_passed": lambda: (
                health_check(experiment, reader, expected_allocation=SKEWED).source_snapshot_id
            ),
            "panel": lambda: health_check(*panel(design=INDEPENDENT)).source_snapshot_id,
        }
    )
    return {
        "ids": ids,
        "equal_to_first": {name: value == ids["first"] for name, value in ids.items()},
    }


def _staggered() -> list[dict[str, Any]]:
    """Enrollment that starts lopsided and evens out: 70/20, then 80/80, then 100/100."""
    waves = ((2, 70, 20), (3, 10, 60), (4, 20, 20))
    units = []
    for day, control, treatment in waves:
        for arm, count in (("control", control), ("treatment", treatment)):
            for i in range(count):
                units.append(
                    {
                        "unit": f"{arm[0]}{day}{i:03d}",
                        "arm": arm,
                        "day": day,
                        "trigger_day": None,
                        "store": f"{arm[0]}s{i % 5}",
                        "value": 1.0 + (i % 7) * 0.25,
                    }
                )
    return units


@call("state.cumulative_looks", "always-valid looks on cumulative prefixes: an alarm, then none")
def _() -> Any:
    declared = definitions(trigger=None, **DECLARED)
    out: dict[str, Any] = {}
    with native(event_rows(_staggered()), declared) as (experiment, reader, _):
        history = allocation_history(experiment, reader)
        out["history"] = history
        out["bands"] = attempt(lambda: allocation_posterior_bands(history))
        days: dict[Any, dict[str, int]] = {}
        for row in history.to_pylist():
            days.setdefault(row["ds"], {})[row["group_id"]] = row["n_cumulative"]
        for index, (ds, counts) in enumerate(days.items(), start=1):
            for inference in INFERENCES:
                out[f"look_{index}:{ds}:{inference}"] = attempt(
                    lambda c=counts, i=inference: sample_ratio_mismatch(
                        c, expected=HALF, inference=i
                    )
                )
        # The bound read is the last prefix: no earlier alarm is carried.
        out["final"] = diagnose(
            experiment, reader, reads=("srm", "health", "integrity"), populations=("assigned",)
        )
    return out


def _exported(experiment: Any, reader: Any) -> list[dict[str, Any]]:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "moments.parquet"
        export_moments(experiment, reader, path)
        return pq.read_table(path).to_pylist()


@call("state.moments_file", "exported moments read back: as written, reordered, edited, stripped")
def _() -> Any:
    experiment, reader = summary(
        _with_unassigned(people()), design=INDEPENDENT, on_unassigned="exclude"
    )
    rows = _exported(experiment, reader)

    def read(changed: list[dict[str, Any]], **options: Any) -> Any:
        return diagnose(
            *from_moments(
                changed, **{"metrics": {"value": "mean"}, "design": INDEPENDENT, **options}
            ),
            reads=("srm", "health", "unit_counts", "integrity"),
            populations=("assigned",),
        )

    def edited(**changes: Any) -> list[dict[str, Any]]:
        return [{**row, **changes} for row in rows]

    return {
        "assignment_counts_text": rows[0]["assignment_counts"],
        "source_identity_text": rows[0]["source_identity"],
        **each(
            {
                "as_written": lambda: read(rows),
                "rows_reversed": lambda: read(rows[::-1]),
                "control_shortcut": lambda: read(rows, design=None, control="control"),
                "expected_passed": lambda: diagnose(
                    *from_moments(rows, metrics={"value": "mean"}, design=INDEPENDENT),
                    reads=("srm", "health"),
                    populations=("assigned",),
                    expected=SKEWED,
                ),
                "counts_edited": lambda: read(
                    edited(assignment_counts='{"(unassigned)":3,"control":40,"treatment":17}')
                ),
                "counts_edited_on_one_row": lambda: read(
                    [
                        {**rows[0], "assignment_counts": '{"control":40,"treatment":17}'},
                        *rows[1:],
                    ]
                ),
                "counts_removed": lambda: read(
                    [{k: v for k, v in row.items() if k != "assignment_counts"} for row in rows]
                ),
                "counts_null": lambda: read(edited(assignment_counts=None)),
                "counts_not_json": lambda: read(edited(assignment_counts="control=23")),
                "counts_fractional": lambda: read(
                    edited(assignment_counts='{"control":23.5,"treatment":17}')
                ),
                "counts_negative": lambda: read(
                    edited(assignment_counts='{"control":-1,"treatment":17}')
                ),
                "counts_other_arms": lambda: read(edited(assignment_counts='{"a":23,"b":17}')),
                "counts_mixed_label": lambda: read(
                    edited(assignment_counts='{"(mixed assignment)":4,"control":23,"treatment":17}')
                ),
                "sample_size_edited": lambda: read([{**row, "n": row["n"] + 5} for row in rows]),
                "trigger_name_added": lambda: diagnose(
                    *from_moments(
                        edited(trigger_name="saw_surface"),
                        metrics={"value": "mean"},
                        design=INDEPENDENT,
                    ),
                    reads=("srm", "health", "trigger_rates"),
                ),
            }
        ),
    }


@call(
    "state.artifact_tables", "an adopted artifact read, its count table edited, read and reopened"
)
def _() -> Any:
    out: dict[str, Any] = {}
    with native(event_rows(people()), definitions(**DECLARED)) as (experiment, reader, con):
        context = artifact_context(experiment, reader)
        store = WarehouseArtifactStore(con, schema_name="artifacts")
        requests = [
            entry.request
            for entry in unit_day_artifact_extension_catalog(context)
            if entry.request.kind in TRIGGER_KINDS
        ]
        reference = publish_unit_day_artifact(experiment, reader, store, extensions=requests)

        def reopened() -> tuple[Any, Any]:
            return unpinned(from_unit_day_artifact(store, reference, expected_context=context))

        def look(step: str, binding: tuple[Any, Any]) -> None:
            out[step] = diagnose(*binding, reads=("srm", "health", "unit_counts", "trigger_rates"))

        def table(suffix: str) -> str:
            name = next(t for t in con.list_tables(database="artifacts") if t.endswith(suffix))
            return f'artifacts."{name}"'

        first = reopened()
        look("1_as_published", first)
        con.raw_sql(
            f"UPDATE {table('_assignment_counts')} SET n_units = n_units + 20, "
            "n_randomization_units = n_randomization_units + 20 "
            "WHERE group_id = 'control' AND population = 'assigned'"
        )
        look("2_counts_edited_same_reader", first)
        look("3_counts_edited_reopened", reopened())
        con.raw_sql(
            f"UPDATE {table('_assignment_counts')} SET n_units = n_units - 20, "
            "n_randomization_units = n_randomization_units - 20 "
            "WHERE group_id = 'control' AND population = 'assigned'"
        )
        look("4_counts_restored_reopened", reopened())
        con.raw_sql(f"DELETE FROM {table('_trigger_population')} WHERE unit_id LIKE 't%'")
        look("5_trigger_rows_deleted_reopened", reopened())
        con.raw_sql(f"DROP TABLE {table('_assignment_counts')}")
        try:
            look("6_count_table_dropped_reopened", reopened())
        except Exception as error:
            out["6_count_table_dropped_reopened"] = {"$raised": raised(error)}
    return out


@call("state.registered_looks", "a registered sequential plan read at three horizons and once more")
def _() -> Any:
    units = [
        {
            "user_id": f"u{i:04d}",
            "variant": "treatment" if (i * 7 + i // 5) % 2 else "control",
            "enrolled_on": i,
            "purchase": int((i * 13 + i // 7) % 23 == 0),
        }
        for i in range(600)
    ]
    plan = AnalysisPlan(primary="purchase", inference=InferenceSpec(kind="always_valid"))

    def bound(count: int) -> tuple[Any, Any]:
        return from_frame(
            pl.DataFrame(units[:count]),
            shape="summary",
            unit="user_id",
            group="variant",
            design=INDEPENDENT,
            metrics=[MetricSpec(name="purchase", type="conversion")],
            experiment_id="registered",
            plan=plan,
            exposure_date="enrolled_on",
        )

    out: dict[str, Any] = {}
    for count in (150, 300, 600, 600):
        step = f"{sum(key.endswith(':integrity') for key in out) + 1}_units_{count}"
        try:
            experiment, reader = bound(count)
        except Exception as error:
            out[f"{step}:bind"] = {"$raised": raised(error)}
            continue
        looked = diagnose(
            experiment,
            reader,
            reads=("srm", "health", "unit_counts", "integrity"),
            populations=("assigned",),
        )
        out.update({f"{step}:{name}": value for name, value in looked.items()})
    return out


# --------------------------------------------------------------------------------------
# The balance diagnostics that share the SRM module: CUPED covariates and missing values
# --------------------------------------------------------------------------------------


def warned(thunk: Callable[[], Any]) -> dict[str, Any]:
    """A sub-result with the coded warnings it emitted, each with its structured context."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = attempt(thunk)
    coded = [
        {
            "class": type(item.message).__name__,
            "code": item.message.code,
            "context": norm(dict(getattr(item.message, "context", None) or {})),
        }
        for item in caught
        if isinstance(getattr(item.message, "code", None), str)
    ]
    coded.sort(key=lambda entry: (entry["code"], str(entry["context"])))
    return {"value": value, "warnings": coded}


def _covariate_rows(
    n: int = 200,
    *,
    shift: float = 0.0,
    pre: Callable[[int, int], float] | None = None,
    value: Callable[[int, int], float] | None = None,
) -> list[dict[str, Any]]:
    """Units with pre-period covariates; ``shift`` moves the treatment arm's ``pre``."""
    rows = []
    for a, arm in enumerate(("control", "treatment")):
        for i in range(n):
            base = 5.0 + ((i * 37 + a * 11) % 101) / 10 if pre is None else pre(a, i)
            covariate = base + (shift if arm == "treatment" else 0.0)
            rows.append(
                {
                    "unit": f"{arm[0]}{i:04d}",
                    "arm": arm,
                    "enrolled_on": i * 2 + a,
                    "pre": covariate,
                    "pre_orders": float((i * 13 + a) % 17),
                    "country": ("us", "de", "fr")[(i + a * (1 if shift else 0) * (i % 2)) % 3],
                    "value": 2.0 + 0.5 * base + ((i * 17 + a * 5) % 13) * 0.1 + 0.3 * a
                    if value is None
                    else value(a, i),
                }
            )
    return rows


def _advisories(rows: list[dict[str, Any]], method: Any, **options: Any) -> Any:
    experiment, reader = from_frame(
        pa.Table.from_pylist(rows),
        shape="summary",
        unit="unit",
        group="arm",
        metrics=[MetricSpec(name="value", decision_method=method)],
        **{"control": "control", **options},
    )
    frame = run(experiment, reader).readout().to_frame(backend="polars")
    return frame.select("metric", "treatment_group", "method", "advisories")


@call(
    "balance.cuped_covariate",
    "one CUPED covariate: its arm means compared on each side of the flag",
)
def _() -> Any:
    method = Method.cuped(covariates="pre")
    cases: dict[str, list[dict[str, Any]]] = {
        "balanced": _covariate_rows(),
        "shift_0.9": _covariate_rows(shift=0.9),
        "shift_1.05": _covariate_rows(shift=1.05),
        "shift_2": _covariate_rows(shift=2.0),
        "shift_negative": _covariate_rows(shift=-2.0),
        "two_units_per_arm": _covariate_rows(2, shift=2.0),
        "three_units_per_arm": _covariate_rows(3, shift=50.0),
        "constant_covariate": _covariate_rows(pre=lambda a, i: 5.0),
        "constant_within_arm": _covariate_rows(pre=lambda a, i: 5.0 + a),
        "constant_in_control": _covariate_rows(pre=lambda a, i: 5.0 + a * (i % 7)),
        # The outcome is uncorrelated with the covariate, so the fit is exactly zero and only
        # the balance statistic leaves the float range.
        "difference_past_float": _covariate_rows(
            pre=lambda a, i: 1e150 if a else (i % 2) * 1e-160,
            value=lambda a, i: float((i // 2) % 2) + a,
        ),
        "difference_overflows_moments": _covariate_rows(
            pre=lambda a, i: 1e300 if a else (i % 2) * 1e-8,
            value=lambda a, i: float((i // 2) % 2) + a,
        ),
        "large_offset": _covariate_rows(pre=lambda a, i: 1e12 + (i * 37 % 101) / 10 + 3.0 * a),
    }
    out = {name: warned(lambda r=rows: _advisories(r, method)) for name, rows in cases.items()}
    out["declared_covariate"] = warned(
        lambda: _advisories(
            _covariate_rows(shift=2.0),
            Method.cuped(covariates=CupedCovariate(name="pre", kind="continuous")),
        )
    )
    out["independent_design"] = warned(
        lambda: _advisories(_covariate_rows(shift=2.0), method, control=None, design=INDEPENDENT)
    )
    return out


@call("balance.cuped_several_covariates", "several CUPED covariates: one joint test of their means")
def _() -> Any:
    continuous = [
        CupedCovariate(name="pre", kind="continuous"),
        CupedCovariate(name="pre_orders", kind="continuous"),
    ]
    mixed = [
        CupedCovariate(name="pre", kind="continuous"),
        CupedCovariate(name="country", kind="categorical"),
    ]
    cases: dict[str, tuple[list[dict[str, Any]], Any]] = {
        "continuous_balanced": (_covariate_rows(), continuous),
        "continuous_shifted": (_covariate_rows(shift=2.0), continuous),
        "mixed_balanced": (_covariate_rows(), mixed),
        "mixed_shifted": (_covariate_rows(shift=2.0), mixed),
        "mixed_few_units": (_covariate_rows(4, shift=2.0), mixed),
        "mixed_two_units": (_covariate_rows(2, shift=2.0), mixed),
        "names_only": (_covariate_rows(shift=2.0), ["pre", "pre_orders"]),
        "collinear": (
            [{**row, "pre_orders": 2.0 * row["pre"]} for row in _covariate_rows(shift=2.0)],
            continuous,
        ),
    }
    return {
        name: warned(
            lambda r=rows, c=covariates: _advisories(r, Method.cuped_multicovariate(covariates=c))
        )
        for name, (rows, covariates) in cases.items()
    }


@call(
    "balance.cuped_sequential", "a registered sequential look: the covariate's count-clock boundary"
)
def _() -> Any:
    plan = AnalysisPlan(primary="value", inference=InferenceSpec(kind="asymptotic_mean"))
    method = Method.cuped(covariates="pre")
    cases = {
        "balanced": _covariate_rows(),
        "shift_2": _covariate_rows(shift=2.0),
        "shift_20": _covariate_rows(shift=20.0),
        "two_units_per_arm": _covariate_rows(2, shift=20.0),
        "constant_covariate": _covariate_rows(pre=lambda a, i: 5.0),
    }
    return {
        name: warned(
            lambda r=rows: _advisories(
                r, method, control=None, design=INDEPENDENT, plan=plan, exposure_date="enrolled_on"
            )
        )
        for name, rows in cases.items()
    }


@call(
    "balance.missing_values_by_arm",
    "missing outcome values compared across arms: warned below 0.001",
)
def _() -> Any:
    def rows(missing: Mapping[str, int], n: int = 200, *, store: bool = False) -> pa.Table:
        out = []
        for a, arm in enumerate(("control", "treatment")):
            for i in range(n):
                out.append(
                    {
                        "unit": f"{arm[0]}{i:04d}",
                        "arm": arm,
                        "store": f"{arm[0]}s{i % 20}",
                        "value": None
                        if i < missing.get(arm, 0)
                        else 1.0 + ((i * 7 + a) % 11) * 0.25,
                    }
                )
        return pa.Table.from_pylist(out)

    def read(table: pa.Table, **options: Any) -> Any:
        experiment, reader = from_frame(
            table,
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics=[MetricSpec(name="value", missing="skip")],
            **options,
        )
        frame = run(experiment, reader).readout().to_frame(backend="polars")
        return frame.select("metric", "treatment_group", "n_control", "n_treat")

    cases: dict[str, Callable[[], Any]] = {
        "none_missing": lambda: read(rows({})),
        "equal_shares": lambda: read(rows({"control": 30, "treatment": 30})),
        "one_arm_40_of_200": lambda: read(rows({"treatment": 40})),
        "one_arm_12_of_200": lambda: read(rows({"treatment": 12})),
        "one_arm_11_of_200": lambda: read(rows({"treatment": 11})),
        "expected_below_5": lambda: read(rows({"treatment": 9})),
        "expected_exactly_5": lambda: read(rows({"treatment": 10})),
        "lopsided_small": lambda: read(rows({"control": 1, "treatment": 14}, 20)),
        "all_missing_in_one_arm": lambda: read(rows({"treatment": 200})),
        "all_missing": lambda: read(rows({"control": 200, "treatment": 200})),
        "clustered": lambda: read(rows({"treatment": 40}), cluster="store"),
    }
    return {name: warned(thunk) for name, thunk in cases.items()}


# --------------------------------------------------------------------------------------
# Directed cases: behaviours one call saw, or that showed only as wording
# --------------------------------------------------------------------------------------

_SRM_FIELDS = tuple(SRMResult.model_fields)


def _shown(text: str, names: Sequence[str]) -> dict[str, Any]:
    """Which fields a display names, and whether it spans lines; never its wording."""
    return {"fields": [name for name in names if f"{name}=" in text], "multiline": "\n" in text}


@call(
    "directed.srm_display",
    "which SRMResult fields its display shows: e-value, sparse flag, accounting",
)
def _() -> Any:
    counts = {"control": 510, "treatment": 490}
    cases = {
        "always_valid": lambda: sample_ratio_mismatch(counts, expected=HALF),
        "fixed": lambda: sample_ratio_mismatch(counts, expected=HALF, inference="fixed"),
        "low_expected_count": lambda: sample_ratio_mismatch(
            {"control": 4, "treatment": 3}, expected=HALF
        ),
        "unassigned": lambda: sample_ratio_mismatch({**counts, UNASSIGNED: 7}, expected=HALF),
        "mixed": lambda: sample_ratio_mismatch(
            {**counts, MIXED: 3}, expected=HALF, inference="fixed"
        ),
        "cluster": lambda: sample_ratio_mismatch(
            counts, expected=HALF, grain="cluster", unit_counts={"control": 9000}
        ),
        "always_valid_without_e_value": lambda: sample_ratio_mismatch(
            counts, expected=HALF
        ).model_copy(update={"log_e_value": None}),
    }
    out: dict[str, Any] = {}
    for name, build in cases.items():
        out[name] = attempt(
            lambda b=build: {
                "repr": _shown(repr(b()), _SRM_FIELDS),
                "str_equals_repr": str(b()) == repr(b()),
            }
        )
    report = health_check(*summary(design=INDEPENDENT))
    out["experiment_health"] = attempt(
        lambda: {
            "repr": _shown(repr(report), ("checks", "source_snapshot_id", "source_cutoff")),
            "str_equals_repr": str(report) == repr(report),
            "shows_check_count": f"checks={len(report.checks)}" in repr(report),
        }
    )
    return out


@call(
    "directed.health_nonfinite_statistic",
    "a NaN or infinite chi-square inside a health check's JSON",
)
def _() -> Any:
    base = sample_ratio_mismatch(LOPSIDED, expected=HALF)
    out: dict[str, Any] = {}
    for name, statistic in (("nan", math.nan), ("inf", math.inf), ("negative_inf", -math.inf)):
        check = _check(
            check="assigned_allocation",
            analysis_population="assigned",
            conclusion="warning",
            srm=base.model_copy(update={"chi2_stat": statistic}),
        )
        out[name] = each(
            {
                "json": lambda c=check: c.model_dump_json(),
                "python_statistic": lambda c=check: c.model_dump(mode="python")["srm"]["chi2_stat"],
                "restored_statistic": lambda c=check: (
                    HealthCheck.model_validate_json(c.model_dump_json()).srm.chi2_stat
                ),
                "report_round_trips": lambda c=check: (
                    ExperimentHealth.model_validate_json(
                        ExperimentHealth(checks=(c,)).model_dump_json()
                    )
                    .checks[0]
                    .srm.fixed_p_value
                    == c.srm.fixed_p_value
                ),
            }
        )
    return out


@call("directed.source_without_design", "a frame or moments bound with neither design nor control")
def _() -> Any:
    builders: dict[str, Callable[[], tuple[Any, Any]]] = {
        "frame": lambda: from_frame(
            pa.Table.from_pylist(summary_rows(people())),
            shape="summary",
            unit="unit",
            group="arm",
            metrics={"value": "mean"},
        ),
        "moments": lambda: from_moments(
            _exported(*summary(design=INDEPENDENT)), metrics={"value": "mean"}
        ),
    }
    out: dict[str, Any] = {}
    for name, build in builders.items():
        try:
            experiment, reader = build()
        except Exception as error:
            out[name] = {"bind": {"$raised": raised(error)}}
            continue
        out[name] = {
            **diagnose(
                experiment,
                reader,
                reads=("srm", "health", "unit_counts", "integrity"),
                populations=("assigned",),
            ),
            "expected": diagnose(
                experiment,
                reader,
                reads=("srm", "health"),
                populations=("assigned",),
                expected=HALF,
            ),
        }
    return out


@call(
    "directed.moments_counts_without_arms",
    "moments whose source-owned counts enroll no unit in an arm",
)
def _() -> Any:
    experiment, reader = summary(design=INDEPENDENT)
    rows = _exported(experiment, reader)

    def read(text: str) -> Any:
        return diagnose(
            *from_moments(
                [{**row, "assignment_counts": text} for row in rows],
                metrics={"value": "mean"},
                design=INDEPENDENT,
            ),
            reads=("srm", "health", "unit_counts", "integrity"),
            populations=("assigned",),
        )

    return each(
        {
            "only_unassigned": lambda: read('{"(unassigned)":3}'),
            "only_accounting": lambda: read('{"(mixed assignment)":2,"(unassigned)":3}'),
            "zero_in_every_arm": lambda: read('{"control":0,"treatment":0}'),
            "zero_in_one_arm": lambda: read('{"control":0,"treatment":17}'),
            "empty": lambda: read("{}"),
        }
    )


@call(
    "directed.fixed_count_several_arms",
    "fixed-count order with two treatments: per-arm treated periods",
)
def _() -> Any:
    pattern = ("A", "B", "A", "C", "B", "C")
    rows = [
        {
            "unit": f"u{unit}",
            "cycle": cycle,
            "period": period,
            "step": 0,
            "group": pattern[(period + unit + 2 * cycle) % 6],
            "value": 10.0 + unit + 0.5 * cycle + 0.125 * ((unit * 3 + cycle * 5 + period) % 7),
        }
        for unit in range(6)
        for cycle in range(6)
        for period in range(6)
    ]
    return attempt(
        lambda: diagnose(
            *from_switchback_frame(
                pl.DataFrame(rows),
                unit="unit",
                cycle="cycle",
                period="period",
                step="step",
                group="group",
                metrics=[MetricSpec(name="value", preferred_direction="increase")],
                identification=Randomized(control_group="A"),
                assignment=SwitchbackAssignment(
                    periods_per_cycle=6,
                    sequence=FixedCountOrder(
                        treated_periods={"B": 2, "C": 2}, independence_unit="unit_cycle"
                    ),
                    window=SwitchbackWindow(washout_steps=0, observation_steps=1),
                ),
                plan=AnalysisPlan(primary="value"),
            ),
            reads=("health", "integrity"),
            populations=("assigned",),
        )
    )


@call(
    "directed.assignment_diagnostic",
    "assignment_diagnostic: the window counts health tests; arms refuse",
)
def _() -> Any:
    balanced = _window_rows(10, 10, lambda s, w: (s * 3 + w + (s * w) % 3) % 2 == 0)
    return each(
        {
            "window_law": lambda: assignment_diagnostic(*_window_binding(balanced)),
            "summary": lambda: assignment_diagnostic(*summary(design=INDEPENDENT)),
            "moments": lambda: assignment_diagnostic(
                *replayed(
                    *summary(design=INDEPENDENT), metrics={"value": "mean"}, design=INDEPENDENT
                )
            ),
        }
    )


@call(
    "directed.health_low_expected_count",
    "a sparse allocation alone turns the health conclusion to warning",
)
def _() -> Any:
    return {
        "expected_3.5": diagnose(
            *summary(people(4, 3), design=INDEPENDENT),
            reads=("srm", "health", "integrity"),
            populations=("assigned",),
        ),
        "expected_5": diagnose(
            *summary(people(5, 5), design=INDEPENDENT),
            reads=("srm", "health", "integrity"),
            populations=("assigned",),
        ),
    }


@call(
    "directed.threshold_boundaries",
    "the fixed and always-valid boundaries on other counts and arms",
)
def _() -> Any:
    cases: dict[str, tuple[dict[str, int], dict[str, float]]] = {
        "two_arms": ({"control": 1080, "treatment": 920}, HALF),
        "weights": ({"control": 3150, "treatment": 850}, {"control": 3, "treatment": 1}),
        "three_arms": ({"a": 450, "b": 280, "c": 270}, {"a": 1, "b": 1, "c": 1}),
    }
    out: dict[str, Any] = {}
    for name, (counts, expected) in cases.items():
        base = sample_ratio_mismatch(counts, expected=expected)
        at = math.exp(-base.log_e_value)
        exact = [
            alpha
            for alpha in (at * (1 + step * 2.0**-52) for step in range(-16, 17))
            if -math.log(alpha) == base.log_e_value
        ]
        p_value = base.fixed_p_value
        out[name] = {
            "log_e_value": base.log_e_value,
            "fixed_p_value": p_value,
            "alpha_exact_found": bool(exact),
            **each(
                {
                    "always_valid:alpha_exact": lambda c=counts, e=expected, x=exact: (
                        sample_ratio_mismatch(c, expected=e, alpha=x[0]).is_srm
                    ),
                    "always_valid:alpha_smaller": lambda c=counts, e=expected, a=at: (
                        sample_ratio_mismatch(c, expected=e, alpha=a * (1 - 1e-9)).is_srm
                    ),
                    "fixed:alpha_equals_p": lambda c=counts, e=expected, p=p_value: (
                        sample_ratio_mismatch(c, expected=e, alpha=p, inference="fixed").is_srm
                    ),
                    "fixed:alpha_above_p": lambda c=counts, e=expected, p=p_value: (
                        sample_ratio_mismatch(
                            c, expected=e, alpha=math.nextafter(p, 1.0), inference="fixed"
                        ).is_srm
                    ),
                }
            ),
        }
    return out


@call(
    "directed.missing_values_three_arms",
    "missing values compared across three arms, and arms without units",
)
def _() -> Any:
    def rows(missing: Mapping[str, int], sizes: Mapping[str, int]) -> pa.Table:
        return pa.Table.from_pylist(
            [
                {
                    "unit": f"{arm}{i:04d}",
                    "arm": arm,
                    "value": None if i < missing.get(arm, 0) else 1.0 + ((i * 7 + a) % 11) * 0.25,
                }
                for a, (arm, size) in enumerate(sizes.items())
                for i in range(size)
            ]
        )

    def read(missing: Mapping[str, int], sizes: Mapping[str, int]) -> Any:
        experiment, reader = from_frame(
            rows(missing, sizes),
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics=[MetricSpec(name="value", missing="skip")],
        )
        frame = run(experiment, reader).readout().to_frame(backend="polars")
        return frame.select("metric", "treatment_group", "n_control", "n_treat")

    even = {"control": 200, "treatment": 200, "variant": 200}
    cases: dict[str, tuple[dict[str, int], dict[str, int]]] = {
        "one_arm_30": ({"variant": 30}, even),
        "one_arm_18": ({"variant": 18}, even),
        "one_arm_16": ({"variant": 16}, even),
        "two_arms": ({"treatment": 25, "variant": 30}, even),
        "all_arms_equal": ({"control": 20, "treatment": 20, "variant": 20}, even),
        "mild": ({"control": 5, "treatment": 5, "variant": 14}, even),
        "near_the_threshold": ({"control": 5, "treatment": 5, "variant": 20}, even),
        "unequal_arms": ({"treatment": 30}, {"control": 300, "treatment": 120, "variant": 60}),
    }
    return {name: warned(lambda m=m, s=s: read(m, s)) for name, (m, s) in cases.items()}


@call(
    "directed.cuped_balance_unequal_arms",
    "covariate balance with unequal arms: Welch, joint and sequential",
)
def _() -> Any:
    def unequal(shift: float) -> list[dict[str, Any]]:
        rows = _covariate_rows(300, shift=shift)
        return [row for row in rows if row["arm"] == "control" or int(row["unit"][1:]) < 120]

    plan = AnalysisPlan(primary="value", inference=InferenceSpec(kind="asymptotic_mean"))
    three = [
        CupedCovariate(name="pre", kind="continuous"),
        CupedCovariate(name="pre_orders", kind="continuous"),
        CupedCovariate(name="country", kind="categorical"),
    ]
    out: dict[str, Any] = {}
    for name, shift in (("balanced", 0.0), ("shift_1", 1.0), ("shift_1.5", 1.5), ("shift_3", 3.0)):
        rows = unequal(shift)
        out[f"welch:{name}"] = warned(lambda r=rows: _advisories(r, Method.cuped(covariates="pre")))
        out[f"joint:{name}"] = warned(
            lambda r=rows: _advisories(r, Method.cuped_multicovariate(covariates=three))
        )
        out[f"sequential:{name}"] = warned(
            lambda r=rows: _advisories(
                r,
                Method.cuped(covariates="pre"),
                control=None,
                design=INDEPENDENT,
                plan=plan,
                exposure_date="enrolled_on",
            )
        )
    return out


# --------------------------------------------------------------------------------------
# Directed cases from the method note: rules no call above reaches
# --------------------------------------------------------------------------------------


def _event(unit: str | None, arm: str | None, ts: datetime | None, event: str, **more: Any) -> dict:
    return {
        "user_id": unit,
        "group_id": arm,
        "store_id": "s0",
        "ts": ts,
        "event": event,
        "value": 1.0,
        "experiment_id": "exp",
        **more,
    }


@call(
    "directed.bands_tail_unresolvable",
    "bands whose upper quantile is not finite, whose bounds cross, or whose prior vanishes",
)
def _() -> Any:
    def day(a: int, b: int) -> list[dict[str, Any]]:
        return [
            {"ds": "d", "group_id": "a", "n_cumulative": a},
            {"ds": "d", "group_id": "b", "n_cumulative": b},
        ]

    return each(
        {
            "huge_equal_prior": lambda: allocation_posterior_bands(
                band_rows(1), prior=(1e308, 1e308)
            ),
            "huge_one_sided_prior": lambda: allocation_posterior_bands(
                band_rows(1), prior=(1.7e308, 1.0)
            ),
            "lower_above_upper": lambda: allocation_posterior_bands(day(2**1023, 2**1022)),
            "subnormal_prior": lambda: allocation_posterior_bands(
                band_rows(1), prior=(5e-324, 5e-324)
            ),
        }
    )


@call(
    "directed.snapshot_number_formats",
    "the snapshot id over shares and statistics of every printed size, and labels of any text",
)
def _() -> Any:
    scheme_only = Randomized(control_group="control", allocation_scheme="independent")
    shares = {
        "1e-6": 1e-6,
        "1e-7": 1e-7,
        "1.5e-9": 1.5e-9,
        "1e-19": 1e-19,
        "1e-21": 1e-21,
        "1e-30": 1e-30,
        "one_tenth": 0.1,
    }
    out = {
        name: attempt(
            lambda s=share: health_of(
                health_check(
                    *summary(design=scheme_only), expected_allocation={"control": s, "treatment": 1}
                )
            )
        )
        for name, share in shares.items()
    }
    # Keys are ordered by UTF-16 code units: the emoji sorts before the full-width letter.
    labels = ("control", 'say "hi"\\', "contr\u00f4le", "\U0001f600", "\uff21", "tab\there")
    rows = [
        {"unit": f"u{index}", "arm": labels[index % len(labels)], "value": float(index)}
        for index in range(48)
    ]
    out["labels"] = attempt(
        lambda: health_of(
            health_check(
                *from_frame(
                    pa.Table.from_pylist(rows),
                    shape="summary",
                    unit="unit",
                    group="arm",
                    metrics={"value": "mean"},
                    design=Randomized(
                        control_group="control",
                        allocation=dict.fromkeys(labels, 1),
                        allocation_scheme="independent",
                    ),
                )
            )
        )
    )
    return out


@call(
    "directed.moments_counts_edges",
    "source-owned counts past 2**53, repeated keys and booleans in a moments file",
)
def _() -> Any:
    rows = _exported(*summary(design=INDEPENDENT))

    def read(text: str) -> Any:
        return diagnose(
            *from_moments(
                [{**row, "assignment_counts": text} for row in rows],
                metrics={"value": "mean"},
                design=INDEPENDENT,
            ),
            reads=("srm", "health", "unit_counts", "integrity"),
            populations=("assigned",),
        )

    return each(
        {
            "past_2_53_even": lambda: read(f'{{"control":{2**53 + 2},"treatment":{2**53}}}'),
            "past_2_53_odd": lambda: read(f'{{"control":{2**53 + 1},"treatment":{2**53}}}'),
            "repeated_key": lambda: read('{"control":23,"control":24,"treatment":17}'),
            "boolean_count": lambda: read('{"control":true,"treatment":17}'),
            # Which refusal wins when the counts are missing and the request is wrong as well.
            **{
                f"counts_missing:{name}": lambda o=options: srm(
                    *from_moments(
                        [{**row, "assignment_counts": None} for row in rows],
                        metrics={"value": "mean"},
                        design=INDEPENDENT,
                    ),
                    **o,
                )
                for name, options in {
                    "zero_share": {"expected": {"control": 0.0, "treatment": 1.0}},
                    "missing_arm": {"expected": {"control": 1.0}},
                    "alpha_zero": {"alpha": 0.0},
                    "inference_unknown": {"inference": "sequential"},
                }.items()
            },
            "zero_accounting": lambda: read('{"(unassigned)":0,"control":23,"treatment":17}'),
        }
    )


@call(
    "directed.frame_enrollment",
    "which frame rows are enrolled: no exposure date, arm labels that are numbers, clusters",
)
def _() -> Any:
    rows = summary_rows(people())
    numbered = [{**row, "arm": int(row["arm"] == "treatment")} for row in rows]
    flagged = [{**row, "arm": row["arm"] == "treatment"} for row in rows]
    undated = [
        {**row, "exposed": None if index < 4 else row["exposed"]} for index, row in enumerate(rows)
    ]
    reads = ("srm", "health", "unit_counts", "integrity")

    def read(table: list[dict[str, Any]], **options: Any) -> Any:
        return diagnose(
            *from_frame(
                pa.Table.from_pylist(table),
                shape="summary",
                unit="unit",
                group="arm",
                metrics={"value": "mean"},
                **{"design": INDEPENDENT, **options},
            ),
            reads=reads,
            populations=("assigned",),
        )

    def one_day_without_an_arm() -> Any:
        """A unit whose arm is missing on its second day only is left out whole."""
        days = panel_rows(people())
        days[1] = {**days[1], "arm": None}
        return diagnose(
            *from_frame(
                pa.Table.from_pylist(days),
                shape="panel",
                unit="unit",
                group="arm",
                date="day",
                metrics={"value": "mean"},
                design=INDEPENDENT,
                on_unassigned="exclude",
            ),
            reads=reads,
            populations=("assigned",),
        )

    return each(
        {
            "panel_one_day_without_an_arm": one_day_without_an_arm,
            "undated_excluded": lambda: read(
                undated, exposure_date="exposed", on_unassigned="exclude"
            ),
            "undated_column_unused": lambda: read(undated, on_unassigned="exclude"),
            "integer_labels": lambda: read(
                numbered,
                design=Randomized(
                    control_group="0",
                    allocation={"0": 0.5, "1": 0.5},
                    allocation_scheme="independent",
                ),
            ),
            "boolean_labels": lambda: read(
                flagged,
                design=Randomized(
                    control_group="false",
                    allocation={"false": 0.5, "true": 0.5},
                    allocation_scheme="independent",
                ),
            ),
            "clusters_and_unassigned": lambda: read(
                summary_rows(_with_unassigned(people())), cluster="store", on_unassigned="exclude"
            ),
        }
    )


@call(
    "directed.warehouse_enrollment",
    "which events enroll a unit and which trigger it: dates, order, ties, nulls, a quiet day",
)
def _() -> Any:
    at = datetime(2024, 1, 3, 9)
    enrolled = [
        *(_event(f"c{i}", "control", at + timedelta(days=i % 2), "enrolled") for i in range(6)),
        *(_event(f"t{i}", "treatment", at, "enrolled") for i in range(5)),
        # Enrolled again later under the same arm: the first event is the enrollment.
        _event("c0", "control", at + timedelta(days=2), "enrolled"),
        # Before the first day, after the last day, without a unit, without a time.
        _event("early", "treatment", datetime(2023, 12, 31, 23), "enrolled"),
        _event("late", "treatment", datetime(2024, 1, 9), "enrolled"),
        _event(None, "treatment", at, "enrolled"),
        _event("untimed", "treatment", None, "enrolled"),
        # The first day of the experiment, before the hour it is declared to start.
        _event("first_day", "treatment", datetime(2024, 1, 1, 0), "enrolled"),
        # Once any row names an experiment, a row that names none or another is not this one's.
        _event("keyless", "treatment", at, "enrolled", experiment_id=None),
        _event("elsewhere", "treatment", at, "enrolled", experiment_id="other"),
    ]
    triggered = [
        _event("c0", "control", at, "saw_surface"),  # at the instant of enrollment
        _event("c1", "control", at, "saw_surface"),  # a day before enrollment
        _event("c2", "control", datetime(2024, 1, 6), "saw_surface"),  # at the cutoff
        _event("c3", "control", datetime(2024, 1, 6, 0, 0, 1), "saw_surface"),  # just after it
        _event("t0", "control", at + timedelta(days=1), "saw_surface"),  # the arm is enrollment's
        _event("t1", "treatment", at + timedelta(days=2), "saw_surface"),
        _event("t1", "treatment", at + timedelta(days=1), "saw_surface"),  # earlier, listed later
        _event("stranger", "control", at + timedelta(days=1), "saw_surface"),  # never enrolled
        _event("t2", "treatment", at + timedelta(days=1), "saw_surface", experiment_id="other"),
    ]
    outcome = [_event("c0", "control", datetime(2024, 1, 5), "revenue")]
    declared = {
        "plain": {},
        "with_end": {"end": "2024-01-08T00:00:00"},
        "day_boundary": {"day_boundary": "UTC-10:00"},
    }
    out = {}
    for name, extra in declared.items():
        with native(
            [*enrolled, *triggered, *outcome],
            definitions(experiment=extra, **DECLARED),
            evidence=certified(datetime(2024, 1, 6, tzinfo=UTC)),
        ) as (experiment, reader, _):
            out[name] = diagnose(
                experiment,
                reader,
                reads=("srm", "health", "unit_counts", "trigger_rates", "history"),
            )
    unkeyed = [{**row, "experiment_id": None} for row in enrolled[:11]]
    with native([*unkeyed, *outcome], definitions(**DECLARED)) as (experiment, reader, _):
        out["no_row_names_an_experiment"] = diagnose(experiment, reader, reads=("unit_counts",))
    other = [{**row, "experiment_id": "other"} for row in enrolled[:11]]
    with native([*other, *outcome], definitions(**DECLARED)) as (experiment, reader, _):
        out["no_row_names_this_one"] = diagnose(
            experiment, reader, reads=("srm", "health", "unit_counts", "trigger_rates", "history")
        )
    return out


@call(
    "directed.warehouse_invalid_assignment",
    "units without an arm only, and a unit under two arms and none, per policy",
)
def _() -> Any:
    unassigned_only = event_rows(_with_unassigned(people()))
    one = event_rows(_with_unassigned(people(), 1))
    first = people()[0]
    both = [
        *event_rows(people()),
        _event(first["unit"], "treatment", datetime(2024, 1, 5), "enrolled"),
        _event(first["unit"], None, datetime(2024, 1, 5), "enrolled"),
    ]
    reads = ("srm", "health", "unit_counts")
    clustered = {"cluster": "store_id"}
    out = {}
    for name, rows, policy, more in (
        ("three_unassigned:error", unassigned_only, "error", {}),
        ("one_unassigned:error", one, "error", {}),
        ("three_unassigned:exclude", unassigned_only, "exclude", {}),
        ("mixed_and_null:error", both, "error", {}),
        ("mixed_and_null:exclude", both, "exclude", {}),
        ("clustered:exclude", unassigned_only, "exclude", clustered),
    ):
        declared = definitions(**more, **DECLARED)
        with native(rows, declared, on_mixed_assignment=policy) as (experiment, reader, _):
            out[name] = diagnose(experiment, reader, reads=(*reads, "integrity") if more else reads)
    return out


@call(
    "directed.trigger_edges_and_feeds",
    "maturity of a ratio over two feeds, one uncertified or behind; metrics outside the plan",
)
def _() -> Any:
    second = {
        "name": "clicks",
        "sql": "SELECT * FROM events",
        "timestamp_column": "ts",
        "entities": ["user_id"],
        "facts": [{"name": "click", "column": "value"}],
    }
    ratio = {
        "name": "revenue_per_click",
        "type": "ratio",
        "entity": "user_id",
        "numerator": {"fact": "revenue", "aggregation": "sum", "window_days": 7},
        "denominator": {"fact": "click", "aggregation": "sum", "window_days": 7},
    }
    planned = {"secondaries": ["revenue", "revenue_per_click"]}
    horizon = {"end": "2024-01-06T00:00:00", "observation_end": "2024-01-12T00:00:00"}
    cases = {
        "both_certified": (certified(clicks=CUTOFF), planned, None),
        "one_behind": (certified(clicks=CUTOFF - timedelta(days=3)), planned, None),
        "one_uncertified": (certified(), planned, None),
        "outside_the_plan": (certified(), None, None),
        "capped_by_the_horizon": (certified(), planned, horizon),
        "behind_the_day_boundary": (
            certified(clicks=CUTOFF),
            planned,
            {"day_boundary": "UTC-05:00"},
        ),
    }
    out = {}
    for name, (evidence, plan, more) in cases.items():
        declared = definitions(
            fact_sources=[second], metrics=[ratio], plan=plan, experiment=more, **DECLARED
        )
        with native(event_rows(people()), declared, evidence=evidence) as (experiment, reader, _):
            out[name] = diagnose(experiment, reader, reads=("health",))
    return out


@call(
    "directed.trigger_family_guarantee",
    "the guarantee of a registered triggered family: conversions only, or a mean among them",
)
def _() -> Any:
    def conversion(name: str, fact: str) -> dict[str, Any]:
        return {
            "name": name,
            "type": "conversion",
            "entity": "user_id",
            "fact": fact,
            "window_days": 7,
        }

    bought, returned = conversion("bought", "revenue"), conversion("returned", "enrolled")
    cases = {
        "always_valid_conversions": ("always_valid", ["bought", "returned"]),
        "asymptotic_conversions": ("asymptotic_mean", ["bought", "returned"]),
        "always_valid_primary_only": ("always_valid", ["bought"]),
    }
    out = {}
    for name, (kind, names) in cases.items():
        plan = {
            "primary": names[0],
            "secondaries": names[1:],
            "alternative": "two-sided",
            "inference": {"kind": kind},
        }
        try:
            with native(
                event_rows(people()),
                definitions(plan=plan, metrics=[bought, returned], **DECLARED),
            ) as (experiment, reader, _):
                out[name] = diagnose(experiment, reader, reads=("health",))
        except Exception as error:
            out[name] = {"$raised": raised(error)}
    return out


@call(
    "directed.history_population_unknown",
    "allocation_history and an unknown population name",
)
def _() -> Any:
    with native(event_rows(people(3, 2)), definitions(**DECLARED)) as (experiment, reader, _):
        return each(
            {
                "exposed": lambda: allocation_history(experiment, reader, population="exposed"),
                "none": lambda: allocation_history(experiment, reader, population=None),
            }
        )


@call(
    "directed.artifact_history",
    "an artifact that keeps who was assigned when: assigned history, triggered refused",
)
def _() -> Any:
    ledger = {
        "sql": (
            "SELECT user_id, group_id, experiment_id, 1 AS version, 'global' AS period, "
            "min(ts) AS allocated, min(ts) AS exposed FROM events WHERE event = 'enrolled' "
            "GROUP BY 1, 2, 3"
        ),
        "roles": {
            "unit": "user_id",
            "experiment": "experiment_id",
            "arm": "group_id",
            "version": "version",
            "period": "period",
            "allocated_at": "allocated",
            "exposed_at": "exposed",
        },
    }
    declared = definitions(experiment={"assignment_ledger": ledger}, **DECLARED)
    with native(event_rows(people()), declared) as (experiment, reader, con):
        catalog = unit_day_artifact_extension_catalog(artifact_context(experiment, reader))
        kinds = sorted({entry.request.kind for entry in catalog})
        out: dict[str, Any] = {"catalog_kinds": kinds}
        try:
            with adopted(experiment, reader, con, kinds) as artifact:
                out["read"] = diagnose(*artifact)
        except Exception as error:
            out["read"] = {"$raised": raised(error)}
        return out


@call(
    "directed.window_law_several_arms",
    "a coin per window among three arms: one integrity result per treated arm",
)
def _() -> Any:
    arms = ("control", "a", "b")

    def rows(pick: Callable[[int, int], int]) -> list[dict[str, Any]]:
        return [
            {
                "store": f"s{store:02d}",
                "window": window,
                "arm": arms[pick(store, window)],
                "orders": 10.0 + store + 0.25 * (window % 4) + 0.125 * ((store * 5 + window) % 7),
            }
            for store in range(10)
            for window in range(18)
        ]

    def read(table: list[dict[str, Any]], shares: Mapping[str, float]) -> Any:
        return diagnose(
            *from_switchback_frame(
                pl.DataFrame(table),
                unit="store",
                cycle="window",
                group="arm",
                metrics=[MetricSpec(name="orders", preferred_direction="increase")],
                identification=Randomized(control_group="control"),
                assignment=SwitchbackAssignment(
                    sequence=BernoulliWindowOrder(
                        probability_treated=dict(shares), independence_unit="unit_cycle"
                    ),
                    window=SwitchbackWindow(washout_steps=0, observation_steps=1),
                ),
                plan=AnalysisPlan(primary="orders"),
            ),
            reads=("srm", "health", "integrity"),
            populations=("assigned",),
        )

    return each(
        {
            "balanced": lambda: read(
                rows(lambda s, w: (s * 2 + w + s * w) % 3), {"a": 1 / 3, "b": 1 / 3}
            ),
            "lopsided": lambda: read(
                rows(lambda s, w: 1 if (s + w) % 6 > 1 else (s + w) % 6 * 2), {"a": 0.25, "b": 0.25}
            ),
        }
    )


@call(
    "directed.window_law_shared_block",
    "one coin per window for every unit: each window of the schedule counts once",
)
def _() -> Any:
    rows = [
        {
            "store": f"s{store}",
            "window": window,
            "arm": "treatment" if (window * window + window // 3) % 4 < 2 else "control",
            "orders": 5.0 + store + (store * 3 + window * 5) % 7,
        }
        for store in range(8)
        for window in range(30)
    ]
    return diagnose(
        *from_switchback_frame(
            pl.DataFrame(rows),
            unit="store",
            cycle="window",
            group="arm",
            metrics=[MetricSpec(name="orders", preferred_direction="increase")],
            identification=Randomized(control_group="control"),
            assignment=SwitchbackAssignment(
                sequence=BernoulliWindowOrder(
                    probability_treated=0.5, independence_unit="shared_block"
                ),
                window=SwitchbackWindow(washout_steps=0, observation_steps=1),
            ),
            plan=AnalysisPlan(primary="orders"),
        ),
        reads=("health", "integrity"),
        populations=("assigned",),
    )


@call(
    "directed.observational_run",
    "the integrity run records for an observational comparison: nothing to check, no counts",
)
def _() -> Any:
    rows = [
        {**row, "tenure": float(index % 9)}
        for index, row in enumerate(summary_rows(people(120, 110)))
    ]
    design = Observational(control_group="control", adjustment={"covariates": ("tenure",)})
    return diagnose(
        *from_frame(
            pa.Table.from_pylist(rows),
            shape="summary",
            unit="unit",
            group="arm",
            metrics={"value": "mean"},
            design=design,
        ),
        reads=("integrity",),
        populations=("assigned",),
    )


@call(
    "directed.health_check_copies",
    "a health check that holds a sample-ratio result: pickled, copied, and with nested context",
)
def _() -> Any:
    held = _check(
        check="assigned_allocation",
        analysis_population="assigned",
        conclusion="not_rejected",
        srm=sample_ratio_mismatch(LOPSIDED, expected=HALF),
        context={"nested": [1, {"deep": (2, 3)}], "none": None},
    )
    return {
        "held": held,
        **each(
            {
                "pickle_equal": lambda: pickle.loads(pickle.dumps(held)) == held,
                "deepcopy_equal": lambda: copy.deepcopy(held) == held,
                "json_round_trip_equal": lambda: (
                    HealthCheck.model_validate_json(held.model_dump_json()) == held
                ),
            }
        ),
    }


def _run_warnings(rows: Any, metrics: Any, **options: Any) -> Any:
    """The warnings of one ``run`` over a unit summary; its table belongs to other units."""
    experiment, reader = from_frame(
        rows if isinstance(rows, pa.Table) else pa.Table.from_pylist(rows),
        shape="summary",
        unit="unit",
        group="arm",
        metrics=metrics,
        **{"control": "control", **options},
    )
    run(experiment, reader)
    return None


@call(
    "directed.balance_where_checked",
    "which CUPED cells compare their covariate: ratios, conversions, clusters, arms, LATE, fills",
)
def _() -> Any:
    shifted = [
        {
            **row,
            "visits": 1.0 + index % 4,
            "bought": int(index % 3 == 0),
            "store": f"{row['arm'][0]}s{index % 40}",
            "took_up": int(row["arm"] == "treatment" and index % 4 != 0),
        }
        for index, row in enumerate(_covariate_rows(shift=2.0))
    ]
    holes = [
        {**row, "pre": None if index % 5 == 0 else row["pre"]} for index, row in enumerate(shifted)
    ]
    third = [
        {**row, "unit": f"v{index}", "arm": "variant", "pre": row["pre"] - 2.0}
        for index, row in enumerate(shifted)
        if row["arm"] == "treatment"
    ]
    cuped = Method.cuped(covariates="pre")

    def continuous(missing: str) -> Any:
        return CupedCovariate(name="pre", kind="continuous", missing=missing)

    def mean(method: Any, **more: Any) -> Any:
        return [MetricSpec(name="value", decision_method=method, **more)]

    offer = Encouragement(
        control_group="control",
        uptake=UPTAKE,
        one_sided=True,
        exclusion_restriction=ExclusionRestriction(justification="the offer acts through uptake"),
    )
    several = [continuous("refuse"), CupedCovariate(name="country", kind="categorical")]
    halves = [
        {
            **row,
            "region": ("north", "south")[index % 2],
            "pre": row["pre"] + 3.0 * (index % 2) * (row["arm"] == "treatment"),
        }
        for index, row in enumerate(_covariate_rows())
    ]

    # The outcome is the same in both arms, so no segment is selected.
    flat = [{**row, "value": 5.0 + index * 7 % 11} for index, row in enumerate(halves)]

    def by_segment(rows: list[dict[str, Any]]) -> Any:
        view = View(view="breakout")
        experiment, reader = from_frame(
            pa.Table.from_pylist(rows),
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            breakouts=["region"],
            metrics=mean(cuped),
        )
        run(experiment.with_views(view), reader, views=(view,))
        return None

    cases: dict[str, Callable[[], Any]] = {
        "ratio": lambda: _run_warnings(
            shifted,
            [
                MetricSpec(
                    name="per_visit",
                    type="ratio",
                    numerator="value",
                    denominator="visits",
                    decision_method=cuped,
                )
            ],
        ),
        "conversion": lambda: _run_warnings(
            shifted, [MetricSpec(name="bought", type="conversion", decision_method=cuped)]
        ),
        "sensitivity_method": lambda: _run_warnings(
            shifted, [MetricSpec(name="value", sensitivity_methods=[cuped])]
        ),
        "clustered": lambda: _run_warnings(shifted, mean(cuped), cluster="store"),
        "one_arm_of_three": lambda: _run_warnings([*shifted, *third], mean(cuped)),
        "several_covariates_one_arm_of_three": lambda: _run_warnings(
            [*shifted, *third], mean(Method.cuped_multicovariate(covariates=several))
        ),
        "encouragement": lambda: _run_warnings(shifted, mean(cuped), control=None, design=offer),
        "filled_with_mean": lambda: _run_warnings(
            holes, mean(Method.cuped(covariates=continuous("impute")))
        ),
        "filled_with_zero": lambda: _run_warnings(
            holes, mean(Method.cuped(covariates=continuous("zero")))
        ),
        "several_with_indicator": lambda: _run_warnings(
            holes,
            mean(
                Method.cuped_multicovariate(covariates=[continuous("impute-indicator"), several[1]])
            ),
        ),
        "one_segment_of_two": lambda: by_segment(halves),
        "one_segment_not_selected": lambda: by_segment(flat),
        "two_metrics": lambda: _run_warnings(
            shifted, [*mean(cuped), MetricSpec(name="visits", decision_method=cuped)]
        ),
    }
    return {name: warned(thunk) for name, thunk in cases.items()}


@call(
    "directed.balance_sequential_edges",
    "a look's covariate boundary: a negative difference, a constant arm, two units per arm",
)
def _() -> Any:
    plan = AnalysisPlan(primary="value", inference=InferenceSpec(kind="asymptotic_mean"))
    cases = {
        "negative": _covariate_rows(shift=-3.0),
        "constant_in_control": _covariate_rows(pre=lambda a, i: 5.0 + a * (1 + i % 7)),
        "constant_in_both": _covariate_rows(pre=lambda a, i: 5.0 + a),
        "three_units_per_arm": _covariate_rows(3, pre=lambda a, i: 5.0 + 9.0 * a + i * 1e-3),
        "past_float": _covariate_rows(pre=lambda a, i: 1e200 if a else (i % 2) * 1e-120),
    }
    return {
        name: warned(
            lambda r=rows: _advisories(
                r,
                Method.cuped(covariates="pre"),
                control=None,
                design=INDEPENDENT,
                plan=plan,
                exposure_date="enrolled_on",
            )
        )
        for name, rows in cases.items()
    }


@call(
    "directed.missing_values_kinds",
    "which values count as missing: NaN, a ratio's denominator, a conversion, a panel, two metrics",
)
def _() -> Any:
    def rows(missing: Mapping[str, int], *, gone: Any = None) -> list[dict[str, Any]]:
        out = []
        for a, arm in enumerate(("control", "treatment")):
            for i in range(200):
                lost = i < missing.get(arm, 0)
                out.append(
                    {
                        "unit": f"{arm[0]}{i:04d}",
                        "arm": arm,
                        "value": gone if lost else 1.0 + ((i * 7 + a) % 11) * 0.25,
                        "visits": None if i >= 200 - missing.get(arm, 0) else 1.0 + i % 3,
                        "bought": None if lost else i % 2,
                        "other": None if i % 10 == 0 else 1.0 + i % 3,
                    }
                )
        return out

    skip = MetricSpec(name="value", missing="skip")
    ratio = MetricSpec(
        name="per_visit", type="ratio", numerator="value", denominator="visits", missing="skip"
    )

    def panel_run() -> Any:
        table = [
            {**row, "day": date(2024, 1, 8 + offset)}
            for row in rows({"treatment": 40})
            for offset in (0, 1)
        ]
        experiment, reader = from_frame(
            pa.Table.from_pylist(table),
            shape="panel",
            unit="unit",
            group="arm",
            date="day",
            control="control",
            metrics=[skip],
        )
        run(experiment, reader)
        return None

    cases: dict[str, Callable[[], Any]] = {
        "nan": lambda: _run_warnings(
            pl.DataFrame(rows({"treatment": 40}, gone=math.nan)).to_arrow(), [skip]
        ),
        "ratio_numerator_and_denominator": lambda: _run_warnings(rows({"treatment": 20}), [ratio]),
        "conversion": lambda: _run_warnings(
            rows({"treatment": 40}), [MetricSpec(name="bought", type="conversion", missing="skip")]
        ),
        "two_metrics": lambda: _run_warnings(
            rows({"treatment": 40}), [skip, MetricSpec(name="other", missing="skip")]
        ),
        "read_as_zero": lambda: _run_warnings(
            rows({"treatment": 40}), [MetricSpec(name="value", missing="zero")]
        ),
        "panel": panel_run,
    }
    return {name: warned(thunk) for name, thunk in cases.items()}


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
