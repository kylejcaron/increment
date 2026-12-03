"""``PARITY_CASES``: the parity harness's public, appendable contract.

Downstream lanes append a ``ParityCase`` here in the same change that lands
a new capability (AGENTS.md "Ingress paths and method scope": "Every
capability adds a row to the enumerated parity harness"). Do not rename
``ParityCase``/``ParityDataset`` fields; other lanes' plans reference them
by name.
"""

from __future__ import annotations

import copy
import datetime as dt
import math
import numbers
import os
import random
import tempfile
import warnings
import weakref
from collections.abc import Callable, Iterable, Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast

import pandas as pd
import pyarrow.parquet as pq
import pytest

from increment import Experiment, builders, workflows
from increment._analysis_config import UNSET, _Unset
from increment.artifacts import (
    SourceSnapshotEvidence,
    artifact_context,
    publish_unit_day_artifact,
)
from increment.errors import CodedError, IncrementWarning
from increment.estimation.conversion_delta import delta_interval
from increment.estimation.conversion_route import dense_min_count
from increment.estimation.engine import Method
from increment.estimation.inference import Normal, Prior
from increment.estimation.priors import MixturePrior, RelativeLiftPrior, StudentTPrior
from increment.estimators import SequentialCell, sitewide
from increment.frame import CupedCovariate, MetricSpec
from increment.plan import bind_automatic_sequential_plan
from increment.query.artifact_contract import ArtifactStore, unit_day_artifact_extension_catalog
from increment.query.session import WarehouseArtifactStore
from increment.semantics.design import (
    AdjustmentSet,
    Encouragement,
    ExclusionRestriction,
    Observational,
    Randomized,
    UptakeSpec,
)
from increment.semantics.models import (
    AnalysisPlan,
    CupedCovariateBinding,
    Definitions,
    ExperimentMetric,
    InferenceSpec,
    MethodSpec,
    NormalPriorSpec,
)
from increment.semantics.sequential import SequentialCompliancePolicy
from increment.sequential_source import native_observation_mapping
from tests.analysis_factory import (
    bind_pair,
    bound_source,
    make_binding,
    make_binding_like,
    native_connection,
)
from tests.estimation._binomial_endpoint_reference import assert_set_contains_finer_reference
from tests.parity_harness.scalar_capability_cases import capability_cases

from . import dataset as ds
from .views import ViewName, read

if TYPE_CHECKING:
    from ibis.backends.sql import SQLBackend

    from increment.query.artifact_contract import ArtifactContext
    from increment.semantics.artifact import UnitDayArtifactRef

_ARTIFACT_EXTENSION_KINDS = (
    "cuped_preperiod",
    "breakout_dimension",
    "cluster_identity",
    "site_volume",
    "trigger_population",
    "trigger_measure_stats",
)

# One ingress's public builder product: the declared experiment and the resolver that owns
# its source. Every `ParityCase.build` entry returns one.
Bound = tuple[Experiment, Any]


@dataclass(frozen=True, slots=True)
class MomentInputReceipt:
    row_index: int
    metric: object
    group_id: object
    payload: str


class BoundWithMomentInputs(tuple[Experiment, Any]):
    """A normal experiment/resolver pair with its original immutable wire inputs."""

    _moment_inputs: tuple[MomentInputReceipt, ...]

    def __new__(cls, bound: Bound, inputs: tuple[MomentInputReceipt, ...]):
        pair = super().__new__(cls, bound)
        object.__setattr__(pair, "_moment_inputs", inputs)
        return pair

    @property
    def moment_inputs(self) -> tuple[MomentInputReceipt, ...]:
        return self._moment_inputs

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("moment input receipts are immutable")


def _moment_input_receipts(rows: list[dict[str, Any]]) -> tuple[MomentInputReceipt, ...]:
    receipts = []
    for index, row in enumerate(rows):
        payload = row.get("cuped_evidence")
        if payload is not None:
            assert isinstance(payload, str)
            receipts.append(
                MomentInputReceipt(index, row.get("metric"), row.get("group_id"), payload)
            )
    return tuple(receipts)


@dataclass(frozen=True)
class ParityDataset:
    """One case's own copy of the shared per-unit(-day) truth."""

    event_rows: list[dict[str, Any]]
    definitions: dict[str, Any]


@dataclass(frozen=True)
class Absence:
    """The exception a constructor raises because its signature or schema cannot express the
    request, and the unsupported field or keyword that exception must name."""

    error: type[Exception]
    field: str


@dataclass(frozen=True)
class ParityCase:
    """One capability, driven through every applicable constructor.

    ``build`` maps a constructor name (see ``CONSTRUCTORS``) to a zero-arg builder
    returning that ingress's public builder pair (``Bound``). Every one of the six constructor
    names MUST appear in ``build`` or in ``waive`` -- ``runner.assert_parity``
    enforces ``set(build) | set(waive) == set(CONSTRUCTORS)`` and fails a
    case that leaves any constructor unaccounted for. A name in ``waive``
    but ABSENT from ``build`` is not attempted at all (a SOURCE reason
    only, no code -- e.g. a switchback-only constructor for a non-
    switchback dataset). A name present in BOTH ``build`` and ``waive`` is
    attempted and MUST either raise a ``CodedError`` whose ``.code`` equals
    ``waived_refusal_codes[name]`` or, when listed in ``expected_absence``, fail to
    construct as described below; the runner asserts this. A name in
    ``waived_refusal_codes`` without a matching ``build`` entry, or a name
    in ``build`` with a reason-only ``waive`` entry and no code or absence, is a
    contract error the runner also rejects.

    ``view`` reads one day-axis view (``daily``, ``daily_lift``, ``asof`` or ``asof_lift``)
    instead of the whole-window or breakout rows; ``breakout_dimension`` then names the
    day-axis segment. ``refusal_only`` lets a
    case in which EVERY attempted ingress raises its recorded code, or is declared absent,
    pass (no ingress is compared). A name in ``expected_absence`` is attempted and MUST
    raise exactly that ``Absence.error`` type naming ``Absence.field``: the constructor
    signature or schema cannot express the request (an unsupported keyword is a
    ``TypeError``, an unsupported schema field a validation error), so no refusal code
    exists to record.
    ``unscoped_outputs`` is limited to explicitly explained synthetic or legacy rows with no
    source descriptor; all other emitted rows are validated against retained scope metadata.
    """

    id: str
    build: Mapping[str, Callable[[], Bound]]
    estimands: tuple[str, ...] | None = None
    metrics: tuple[str, ...] | None = None
    breakout_dimension: str | None = None
    sequential: bool = False
    # Optional end-to-end controls for a sequential case.  The runner invokes
    # this after ordinary constructor parity; it is deliberately separate from
    # the native/calendar builders so structured-label probes cannot change the
    # public row comparison.
    sequential_probe: Callable[[], None] | None = None
    waive: Mapping[str, str] = field(default_factory=dict)
    waived_refusal_codes: Mapping[str, str] = field(default_factory=dict)
    slow: bool = False
    prior: Prior | None | _Unset = UNSET
    # A family case whose paths could all select nothing and still agree must
    # show at least one selected and one unselected row.
    require_selection: bool = False
    decision_method: Any | None = None
    moment_input_rows: Callable[[], list[dict[str, Any]]] | None = None
    readout_probe: Callable[[Any], None] | None = None
    source_probe: Callable[[str, Bound], None] | None = None
    expected_warning_codes: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    view: Literal["daily", "daily_lift", "asof", "asof_lift"] | None = None
    population: Literal["assigned", "triggered"] = "assigned"
    refusal_only: bool = False
    expected_absence: Mapping[str, Absence] = field(default_factory=dict)
    # Per ingress, row fields it cannot supply as the counted source does (a source-limited
    # field); they are checked against that ingress's own form instead of equality.
    limited_fields: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    # Explicitly classified synthetic or legacy outputs that intentionally have no source scope.
    unscoped_outputs: Mapping[str, str] = field(default_factory=dict)
    marks: tuple[pytest.MarkDecorator, ...] = ()

    def __post_init__(self) -> None:
        # Registered rows get their legacy expectations exclusively from the
        # metadata catalog. Unknown IDs remain useful for synthetic runner
        # contracts and retain their deliberately inline expectations.
        from pydantic import ValidationError

        from .declarations import PARITY_DECLARATIONS

        declaration = PARITY_DECLARATIONS.get(self.id)
        if declaration is None:
            return

        object.__setattr__(self, "waive", MappingProxyType(dict(declaration.waive)))
        object.__setattr__(
            self, "waived_refusal_codes", MappingProxyType(dict(declaration.refusals))
        )
        error_types = {"TypeError": TypeError, "ValidationError": ValidationError}
        absences: dict[str, Absence] = {}
        for ingress, error, field_name in declaration.absences:
            try:
                exception_type = error_types[error]
            except KeyError as exc:
                raise ValueError(f"{self.id}: unknown declared absence type {error!r}") from exc
            absences[ingress] = Absence(exception_type, field_name)
        object.__setattr__(self, "expected_absence", MappingProxyType(absences))
        object.__setattr__(
            self, "expected_warning_codes", MappingProxyType(dict(declaration.warnings))
        )


class _Warehouse(NamedTuple):
    """The warehouse a case's native and artifact paths run on."""

    connect: Callable[[list[dict[str, Any]]], Any]
    dialect: str


_DUCKDB = _Warehouse(ds.duckdb_connection, "duckdb")


@dataclass
class _Owned:
    """What a builder opened for one ingress and the harness releases with it."""

    connections: tuple[Any, ...] = ()
    artifacts: tuple[tuple[Any, ArtifactStore, Any], ...] = ()
    publication: tuple[ArtifactContext, UnitDayArtifactRef] | None = None
    cleanups: tuple[Callable[[], object], ...] = ()
    as_of: dt.date | None = None


# Keyed by resolver: the builder pair itself is a plain tuple, and its resolver lives exactly as
# long as the ingress it serves.
_OWNED: weakref.WeakKeyDictionary[Any, _Owned] = weakref.WeakKeyDictionary()


def _owned(bound: Bound) -> _Owned:
    return _OWNED.setdefault(bound[1], _Owned())


def _track_connection(bound: Bound, con: Any) -> Bound:
    """Record `con` so `_close_parity_binding` disconnects it once this ingress's run is
    done. Closing a resolver deliberately leaves caller-owned connections open, and every
    builder in this module owns the connection it opens -- the builder is the one place that
    knows the connection is no longer needed once the ingress's lifetime ends, so it records
    that here rather than leaving it to leak until the process exits. Multiple connections
    can stack."""
    owned = _owned(bound)
    owned.connections = (*owned.connections, con)
    return bound


def _track_cleanup(bound: Bound, cleanup: Callable[[], object]) -> Bound:
    """Release a builder-owned resource (a definitions directory) after the resolver closes."""
    owned = _owned(bound)
    owned.cleanups = (*owned.cleanups, cleanup)
    return bound


def _mark_as_of(bound: Bound, as_of: dt.date) -> Bound:
    """Record the horizon a sequential case captures this ingress at."""
    _owned(bound).as_of = as_of
    return bound


def sequential_as_of(bound: Bound) -> dt.date | None:
    """The horizon a sequential case captures this ingress at, when it declares one."""
    owned = _OWNED.get(bound[1])
    return None if owned is None else owned.as_of


def _adopted_publication(bound: Bound) -> tuple[ArtifactContext, UnitDayArtifactRef]:
    """The expected context and reference an adopted artifact pair was built from."""
    owned = _OWNED.get(bound[1])
    assert owned is not None and owned.publication is not None
    return owned.publication


def _capture_kwargs(bound: Bound) -> dict[str, Any]:
    as_of = sequential_as_of(bound)
    return {} if as_of is None else {"as_of": as_of}


def _close_parity_binding(bound: Bound) -> None:
    """Close the resolver, erase owned generations and receipts, then disconnect."""
    from integration.warehouse_execution._suite import _drop_probe_generation

    owned = _OWNED.pop(bound[1], _Owned())
    with ExitStack() as cleanup:
        for connection in owned.connections:
            cleanup.callback(connection.disconnect)
        for connection, store, ref in owned.artifacts:
            cleanup.callback(
                _drop_probe_generation,
                connection,
                store,
                ref,
                connection.name,
                schema_name="artifacts",
            )
        for release in owned.cleanups:
            cleanup.callback(release)
        cleanup.callback(bound[1].close)


def _publish(
    con: Any, native: Bound, kinds: tuple[str, ...]
) -> tuple[ArtifactContext, ArtifactStore, UnitDayArtifactRef]:
    """Publish `native`'s unit-day artifact into the `artifacts` schema of `con`, with the
    catalog extensions of `kinds`; return its expected context, store and reference."""
    context = artifact_context(*native)
    store = WarehouseArtifactStore(con, schema_name="artifacts")
    requests = [
        entry.request
        for entry in unit_day_artifact_extension_catalog(context)
        if entry.request.kind in kinds
    ]
    return context, store, publish_unit_day_artifact(*native, store, extensions=requests)


def _publish_and_adopt(
    con: Any, native: Bound, kinds: tuple[str, ...] = _ARTIFACT_EXTENSION_KINDS
) -> Bound:
    """Publish `native`'s unit-day artifact and adopt it through `from_unit_day_artifact`.
    `native` is a throwaway intermediate that exists only to publish -- closed here, right
    after the adopted pair exists, so it is never left dangling for the runner to notice.
    `con` is NOT closeable yet: the adopted resolver reads from `con`-backed tables for the
    rest of its life (through every later run and sequential capture), so it is tracked via
    `_track_connection` for `_close_parity_binding` to disconnect once that lifetime ends.
    """
    _track_connection(native, con)
    try:
        context, store, ref = _publish(con, native, kinds)
        _owned(native).artifacts = ((con, store, ref),)
        adopted = builders.from_unit_day_artifact(store, ref, expected_context=context)
    except BaseException:
        _close_parity_binding(native)
        raise
    _owned(adopted).artifacts = ((con, store, ref),)
    _owned(adopted).publication = (context, ref)
    # The adopted pair now owns `con` and the generation; the native pair's own resources are
    # released with it.
    released = _OWNED.pop(native[1])
    with ExitStack() as release:
        for cleanup in released.cleanups:
            release.callback(cleanup)
        release.callback(native[1].close)
    return _track_connection(adopted, con)


def _export_and_replay(
    bound: Bound, metrics: list[MetricSpec], *, plan: AnalysisPlan | None = None
) -> Bound:
    """Export `bound`'s moments and replay them through `from_moments`. `bound` (the
    caller's already-built source, e.g. a unit summary) is a throwaway intermediate once its
    export completes -- closed here, right after the replayed pair is built, rather than left
    for the caller to remember."""
    try:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "moments.parquet"
            workflows.export_moments(*bound, path)
            rows = pq.read_table(path).to_pylist()
        return builders.from_moments(rows, control="control", metrics=metrics, plan=plan)
    finally:
        _close_parity_binding(bound)


def _definitions_file_binding(con: Any, filename: str, text: str, experiment_name: str) -> Bound:
    """Build through the public definitions builder from `text` written to `filename`.

    The builder records its catalog beside the definitions after each run, so the directory
    lives as long as the resolver and is removed when the pair is closed."""
    directory = tempfile.TemporaryDirectory(prefix="increment-parity-")
    try:
        path = Path(directory.name) / filename
        path.write_text(text, encoding="utf-8")
        bound = builders.from_definitions(path, con, experiment_name=experiment_name)
    except BaseException:
        directory.cleanup()
        raise
    return _track_cleanup(bound, directory.cleanup)


def _triggered_day_axis_cases() -> tuple[ParityCase, ...]:
    """Definition/artifact parity for all four triggered day-axis readouts."""
    base_rows = ds.event_rows(n_per_arm=12)
    rows = [dict(row) for row in base_rows]
    for arm, prefix in (("control", "c"), ("treatment", "t")):
        for index in range(12):
            unit = f"{prefix}{index}"
            assignment = next(
                row for row in base_rows if row["user_id"] == unit and row["event"] == "exposure"
            )
            trigger_day = 10 if index % 2 == 0 else 11
            rows.append(
                {
                    **assignment,
                    "event_at": dt.datetime(2025, 1, trigger_day, 10),
                    "event": "saw_surface",
                    "revenue": None,
                    "sess": None,
                    "latency": None,
                }
            )
            if index % 2 == 1:
                rows.append(
                    {
                        **assignment,
                        "event_at": dt.datetime(2025, 1, 11, 15),
                        "event": "purchase",
                        "revenue": float(8 + (arm == "treatment") + index % 4),
                        "sess": 1,
                        "latency": None,
                    }
                )
    payload = ds.definitions_dict(plan=AnalysisPlan(primary="revenue"))
    payload["fact_sources"][0]["facts"].append({"name": "saw_surface", "column": None})
    payload["exposures"].append({"name": "saw_surface", "fact": "saw_surface"})
    payload["experiments"][0]["trigger"] = "saw_surface"
    definitions = Definitions.model_validate(payload)
    cutoff = dt.datetime(2025, 1, 19, 23, 59, tzinfo=dt.UTC)
    evidence = SourceSnapshotEvidence(
        observation_cutoff_ts=cutoff,
        complete_through_by_feed={"events": cutoff},
    )

    def build_artifact() -> Bound:
        con = ds.duckdb_connection(rows)
        native = make_binding(
            con,
            definitions,
            experiment="exp",
            source_snapshot_evidence=evidence,
        )
        return _publish_and_adopt(
            con,
            native,
            kinds=(*_ARTIFACT_EXTENSION_KINDS, "assignment_counts"),
        )

    def build_definitions() -> Bound:
        con = ds.duckdb_connection(rows)
        native = make_binding(
            con,
            definitions,
            experiment="exp",
            source_snapshot_evidence=evidence,
        )
        return _track_connection(native, con)

    return tuple(
        ParityCase(
            id=f"triggered_{view}",
            build={
                "from_definitions": build_definitions,
                "from_unit_day_artifact": build_artifact,
            },
            view=view,
            population="triggered",
            metrics=("revenue",),
        )
        for view in ("daily", "daily_lift", "asof", "asof_lift")
    )


def _triggered_sequential_case() -> ParityCase:
    """Registered asymptotic-mean monitoring with a declared trigger: both the
    assigned and the triggered chain are captured at the same horizon through
    definitions, a reopened unit-day artifact and a moments replay, and the
    ``run()`` rows of both populations must agree. The fingerprint the runner
    compares covers the nested triggered chain (`runner.sequential_fingerprint`).
    """
    base_rows = ds.event_rows(n_per_arm=12)
    rows = [dict(row) for row in base_rows]
    for prefix in ("c", "t"):
        for index in range(12):
            unit = f"{prefix}{index}"
            assignment = next(
                row for row in base_rows if row["user_id"] == unit and row["event"] == "exposure"
            )
            if index % 3 == 2:
                continue
            rows.append(
                {
                    **assignment,
                    "event_at": dt.datetime(2025, 1, 10, 10 + index % 2),
                    "event": "saw_surface",
                    "revenue": None,
                    "sess": None,
                    "latency": None,
                }
            )
    payload = ds.definitions_dict(
        plan=AnalysisPlan(
            primary="revenue",
            inference={"kind": "asymptotic_mean", "expected_decision_sample_size": 100},
        ),
        allocation={"control": 0.5, "treatment": 0.5},
    )
    payload["fact_sources"][0]["facts"].append({"name": "saw_surface", "column": None})
    payload["exposures"].append({"name": "saw_surface", "fact": "saw_surface"})
    payload["experiments"][0]["trigger"] = "saw_surface"
    definitions = Definitions.model_validate(payload)
    cutoff = dt.datetime(2025, 1, 20, tzinfo=dt.UTC)
    evidence = SourceSnapshotEvidence(
        observation_cutoff_ts=cutoff,
        complete_through_by_feed={"events": cutoff},
    )
    as_of = ds._EXPERIMENT_END - dt.timedelta(days=1)

    def build_definitions() -> Bound:
        con = ds.duckdb_connection(rows)
        native = make_binding(con, definitions, experiment="exp", source_snapshot_evidence=evidence)
        _mark_as_of(native, as_of)
        return _track_connection(native, con)

    def build_artifact() -> Bound:
        con = ds.duckdb_connection(rows)
        native = make_binding(con, definitions, experiment="exp", source_snapshot_evidence=evidence)
        adopted = _publish_and_adopt(
            con, native, kinds=(*_ARTIFACT_EXTENSION_KINDS, "assignment_counts")
        )
        _mark_as_of(adopted, as_of)
        return adopted

    def build_moments() -> Bound:
        native = build_definitions()
        try:
            workflows.capture_sequential(*native, finalized=True, as_of=as_of)
            return _export_and_replay(native, [MetricSpec(name="revenue", type="mean")])
        finally:
            _close_parity_binding(native)

    def probe_both_chains(name: str, bound: Bound) -> None:
        snapshot = workflows.sequential_snapshot(*bound)
        assert snapshot.triggered is not None, f"{name}: the triggered chain was not captured"
        assert snapshot.triggered.registration.population == "triggered"
        assert snapshot.triggered.registration_id != snapshot.registration_id
        assert 0 < len(snapshot.triggered.records) < len(snapshot.records)

    return ParityCase(
        id="triggered_sequential_asymptotic_mean",
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_moments": build_moments,
        },
        metrics=("revenue",),
        sequential=True,
        source_probe=probe_both_chains,
        slow=True,
    )


def _triggered_encouragement_compliance_case() -> ParityCase:
    """Trigger-selected compliance parity; uptake still uses its assignment anchor."""
    rows = _encouragement_rows_for_parity()
    assignments = [row for row in rows if row["event"] == "exposure"]
    rows.extend(
        ds._row(row["user_id"], dt.datetime(2025, 1, 11, 9), "saw_surface") for row in assignments
    )
    payload = _encouragement_defs_dict(AnalysisPlan(primary="revenue"))
    payload["fact_sources"][0]["facts"].append({"name": "saw_surface", "column": None})
    payload["exposures"].append({"name": "saw_surface", "fact": "saw_surface"})
    payload["experiments"][0]["trigger"] = "saw_surface"
    definitions = Definitions.model_validate(payload)
    cutoff = dt.datetime(2025, 1, 19, 23, 59, tzinfo=dt.UTC)
    evidence = SourceSnapshotEvidence(
        observation_cutoff_ts=cutoff,
        complete_through_by_feed={"events": cutoff},
    )

    def build_native(*, artifact: bool = False) -> Bound:
        con = ds.duckdb_connection(rows)
        native = make_binding(con, definitions, experiment="exp", source_snapshot_evidence=evidence)
        return _publish_and_adopt(con, native) if artifact else _track_connection(native, con)

    design = definitions.experiments[0].resolved_design()
    metric = MetricSpec(name="revenue", type="mean", preferred_direction="increase")
    frame = _encouragement_oracle_frame_for_parity()

    def build_summary() -> Bound:
        return builders.from_frame(
            frame,
            shape="summary",
            unit="user_id",
            group="group",
            metrics=[metric],
            design=design,
            uptake="clicked",
        )

    def build_panel() -> Bound:
        panel = frame.copy()
        panel["ds"] = dt.date(2025, 1, 10)
        panel["exposed"] = dt.date(2025, 1, 10)
        return builders.from_frame(
            panel,
            shape="panel",
            unit="user_id",
            group="group",
            date="ds",
            exposure_date="exposed",
            metrics=[metric],
            design=design,
            uptake="clicked",
        )

    def build_moments() -> Bound:
        source = build_summary()
        try:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "encouragement.parquet"
                workflows.export_moments(*source, path)
                rows = pq.read_table(path).to_pylist()
        finally:
            source[1].close()
        return builders.from_moments(rows, metrics=[metric], design=design)

    def build_switchback() -> Bound:
        return _neighboring_integer_switchback_binding()

    from .declarations import PARITY_DECLARATIONS

    code = dict(PARITY_DECLARATIONS["triggered_encouragement_compliance_asof"].refusals)[
        "from_unit_summary"
    ]

    def probe_source(name: str, _analysis: Bound) -> None:
        if name != "from_definitions":
            return
        for builder, supports_assigned in (
            (build_summary, True),
            (build_panel, True),
            (build_moments, True),
            (build_switchback, False),
        ):
            candidate = builder()
            try:
                views: tuple[tuple[ViewName, dict[str, Any]], ...] = (
                    ("run", {}),
                    ("breakout", {}),
                    ("daily_lift", {"estimands": ("compliance",)}),
                    ("asof_lift", {"estimands": ("compliance",)}),
                )
                for view, options in views:
                    with pytest.raises(CodedError) as raised:
                        read(candidate, view, population="triggered", **options)
                    assert raised.value.code == code, (builder, view, raised.value.code)
                if supports_assigned:
                    read(candidate, population="assigned")
            finally:
                candidate[1].close()

    return ParityCase(
        id="triggered_encouragement_compliance_asof",
        build={
            "from_definitions": build_native,
            "from_unit_day_artifact": lambda: build_native(artifact=True),
            "from_unit_summary": build_summary,
            "from_unit_panel": build_panel,
            "from_moments": build_moments,
            "from_switchback_panel": build_switchback,
        },
        estimands=("compliance",),
        view="asof_lift",
        population="triggered",
        source_probe=probe_source,
    )


# Definitions/artifact put the CUPED override on the plan's ExperimentMetric;
# the frame path refuses plan-level sensitivity_methods overrides and takes it on
# the MetricSpec. Both plans share role/q/alpha; dataset.py's docstring explains
# why they are separate objects with matching rows.
_DEFINITIONS_PLAN = AnalysisPlan(
    q=0.10,
    secondaries=(
        "revenue",
        "purchase_rate",
        "rps",
        ExperimentMetric(
            metric="revenue_cuped",
            sensitivity_methods=({"name": "cuped", "variance_reduction": "cuped"},),
        ),
    ),
)
_FRAME_PLAN = AnalysisPlan(q=0.10, secondaries=("revenue", "purchase_rate", "rps", "revenue_cuped"))
# CUPED-free plans for `_breakout_case` (`include_cuped=False`): breakout is
# orthogonal to CUPED, so dropping the covariate metric lets from_unit_panel's
# BH-breakout row be compared with the other four paths rather than waived.
_DEFINITIONS_PLAN_NO_CUPED = AnalysisPlan(q=0.10, secondaries=("revenue", "purchase_rate", "rps"))
_FRAME_PLAN_NO_CUPED = AnalysisPlan(q=0.10, secondaries=("revenue", "purchase_rate", "rps"))


def _fixed_horizon_plans(
    include_cuped: bool, ratio_cuped: bool
) -> tuple[AnalysisPlan, AnalysisPlan]:
    if not include_cuped:
        return _DEFINITIONS_PLAN_NO_CUPED, _FRAME_PLAN_NO_CUPED
    if not ratio_cuped:
        return _DEFINITIONS_PLAN, _FRAME_PLAN
    ratio = ExperimentMetric(
        metric="rps_cuped", sensitivity_methods=({"name": "cuped", "variance_reduction": "cuped"},)
    )
    return (
        _DEFINITIONS_PLAN.model_copy(
            update={"secondaries": (*(_DEFINITIONS_PLAN.secondaries or ()), ratio)}
        ),
        _FRAME_PLAN.model_copy(
            update={"secondaries": (*(_FRAME_PLAN.secondaries or ()), "rps_cuped")}
        ),
    )


def _ratio_cuped_parity_spec(*, replay: bool = False) -> MetricSpec:
    return MetricSpec(
        name="rps_cuped",
        type="ratio",
        numerator="revenue",
        denominator="sessions",
        missing="zero",
        preferred_direction="increase",
        sensitivity_methods=(
            ()
            if replay
            else (
                Method.cuped(
                    covariates=CupedCovariate(
                        name="pre_revenue", kind="continuous", missing="impute"
                    )
                ),
            )
        ),
    )


def _rounded_event_rows_for_parity() -> list[dict[str, Any]]:
    return [
        {**row, "revenue": 0.1} if rounded else row
        for row in ds.event_rows()
        for rounded in (
            [True] * (10 if int(row["user_id"][1:]) % 2 else 100)
            if row["event"] == "purchase" and row["revenue"] and row["event_at"].day == 10
            else [False]
        )
    ]


def _covariate_rescaled_event_rows() -> list[dict[str, Any]]:
    rows = [
        dict(row)
        for row in ds.event_rows()
        for _ in range(1 + int(row["user_id"][1:]) % 4 if row["sess"] == 1 else 1)
    ]
    for row in rows:
        if row["revenue"] is not None:
            row["revenue"] *= 1e150 if row["event_at"] < ds._EXPOSURE_AT else 1e-50
    return rows


def _drop_revenue_window(defs_dict: dict[str, Any], *, active: bool) -> None:
    """Declare ``revenue`` unwindowed so the case can also read it site-wide."""
    if active:
        revenue = next(metric for metric in defs_dict["metrics"] if metric["name"] == "revenue")
        revenue.pop("window_days", None)


@contextmanager
def _ignoring_unwindowed_revenue(active: bool):
    """Silence the unwindowed-metric notice for the case that declares one."""
    with warnings.catch_warnings():
        if active:
            warnings.filterwarnings("ignore", message=r"metric 'revenue' has window_days=None")
        yield


def _publish_rounded_artifact(con: Any, native: Bound) -> Bound:
    from increment.estimation.sitewide import SitewideImpact

    expected = sitewide(*native, "revenue")
    adopted = _publish_and_adopt(con, native)
    actual = sitewide(*adopted, "revenue")
    assert isinstance(expected, SitewideImpact) and isinstance(actual, SitewideImpact)
    assert expected.site_total_volume > 0
    assert actual.site_total_volume == pytest.approx(expected.site_total_volume)
    assert actual.delta == pytest.approx(expected.delta)
    return adopted


def _neighboring_ratio_event_rows() -> list[dict[str, Any]]:
    rows = [
        row
        for row in ds.event_rows()
        if not (row["event"] == "purchase" and row["event_at"] == ds._PURCHASE_AT)
    ]
    for index in range(len(rows)):
        row = rows[index]
        if row["event"] == "exposure":
            noise = (-2.0, -1.0, 1.0, 2.0)[int(row["user_id"][1:]) % 4]
            rows.append(
                ds._row(
                    row["user_id"],
                    ds._PURCHASE_AT,
                    "purchase",
                    store_id=row["store_id"],
                    revenue=1e15 + noise + (row["group_id"] == "treatment"),
                )
            )
    return rows


def _assert_neighboring_ratio_rows(results: Any) -> None:
    rows = {(row.metric, row.method): row for row in results}
    for (metric, method), row in rows.items():
        if metric not in ("rps", "rps_cuped"):
            continue
        lift = row.require_lift()
        assert lift.value == pytest.approx(1e-15, rel=1e-12, abs=0)
        mean = rows["revenue" if metric == "rps" else "revenue_cuped", method]
        for field_name in ("value", "lb", "ub", "log_se"):
            assert getattr(lift, field_name) == pytest.approx(
                getattr(mean.require_lift(), field_name), rel=1e-10, abs=0
            )
        assert row.stat_sig() == mean.stat_sig()


def _fixed_horizon_frame_metrics(
    *,
    include_cuped: bool,
    unselected_winsorized_sibling: bool,
    clear_bound_prior: bool,
    ratio_numerics: Literal["rescaled", "neighboring"] | None,
) -> list[MetricSpec]:
    """The frame constructors' metric set for `_fixed_horizon_case`."""
    metrics = [
        MetricSpec(
            name="revenue",
            type="mean",
            missing="zero",
            preferred_direction="increase",
            prior=Normal(mu=0.0, sigma=0.1) if clear_bound_prior else None,
        ),
        MetricSpec(
            name="purchase_rate",
            type="conversion",
            value_column="converted",
            preferred_direction="increase",
        ),
        MetricSpec(
            name="rps",
            type="ratio",
            numerator="revenue",
            denominator="sessions",
            missing="zero",
            preferred_direction="increase",
        ),
        *([_ratio_cuped_parity_spec()] if ratio_numerics is not None else []),
    ]
    if unselected_winsorized_sibling:
        metrics.append(
            MetricSpec(
                name="capped_revenue",
                value_column="revenue",
                missing="zero",
                winsorization={"upper_value": 12.0},
                preferred_direction="increase",
            )
        )
    if include_cuped:
        metrics.append(
            MetricSpec(
                name="revenue_cuped",
                type="mean",
                value_column="revenue",
                missing="zero",
                preferred_direction="increase",
                sensitivity_methods=(
                    Method.cuped(
                        covariates=CupedCovariate(
                            name="pre_revenue", kind="continuous", missing="impute"
                        )
                    ),
                ),
            )
        )

    return metrics


@dataclass(frozen=True)
class _Fixture:
    """Optional fixture variations for `_fixed_horizon_case`.

    ``boolean_store`` makes ``store`` a genuine BOOLEAN warehouse column
    (True/False/NULL) declared ``dtype: bool``, so the native path, the published
    artifact and the nullable Boolean panel column all read out
    ``true``/``false``/``__null__``; a string-typed column could not observe the
    artifact's Boolean label spelling. ``window_by_route`` re-spells the declared
    experiment start/end per warehouse route at ``day_boundary`` UTC-05:00 and adds
    units exposed at each window edge.
    """

    boolean_store: bool = False
    window_by_route: Mapping[str, tuple[str, str]] | None = None
    unit_id_prefix: str | None = None

    def declare_store_dtype(self, defs_dict: dict[str, Any]) -> None:
        if self.boolean_store:
            store_property = next(
                prop
                for prop in defs_dict["fact_sources"][0]["properties"]
                if prop["name"] == "store"
            )
            store_property["dtype"] = "bool"

    def definitions(self, defs_dict: dict[str, Any], route: str) -> Definitions:
        payload = copy.deepcopy(defs_dict)
        if self.window_by_route is not None:
            start, end = self.window_by_route[route]
            payload["experiments"][0].update(start=start, end=end, day_boundary="UTC-05:00")
        return Definitions.model_validate(payload)


_NO_FIXTURE = _Fixture()


def _fixture_rows(rows: list[dict[str, Any]], fixture: _Fixture) -> list[dict[str, Any]]:
    if fixture.unit_id_prefix is not None:
        rows = [{**row, "user_id": fixture.unit_id_prefix + str(row["user_id"])} for row in rows]
    if fixture.boolean_store:
        rows = [{**row, "store_id": _BOOLEAN_STORE_VALUE[row["store_id"]]} for row in rows]
    if fixture.window_by_route is not None:
        rows = [*rows, *_window_edge_rows()]
    return rows


def _fixed_horizon_case(
    *,
    id: str,
    breakout: bool,
    include_cuped: bool = True,
    unselected_winsorized_sibling: bool = False,
    clear_bound_prior: bool = False,
    rounded_events: bool = False,
    ratio_numerics: Literal["rescaled", "neighboring"] | None = None,
    prior: Prior | None | _Unset = UNSET,
    warehouse: _Warehouse = _DUCKDB,
    fixture: _Fixture = _NO_FIXTURE,
) -> ParityCase:
    """Mean/ratio/conversion(/CUPED-mean, when *include_cuped*), fixed
    horizon, under a real two-secondary(-plus-CUPED-sensitivity) plan
    (q=0.10). Breakout cases exercise the declared dimension on definitions,
    artifacts, unit summaries and unit panels; portable moments deliberately
    retain their refusal because they contain no per-unit segment labels.
    CUPED uses a genuine pre-period value replicated across panel rows; the
    summary and panel reductions resolve the same per-unit covariate.
    """
    rows = (
        _neighboring_ratio_event_rows()
        if ratio_numerics == "neighboring"
        else _rounded_event_rows_for_parity()
        if rounded_events
        else _covariate_rescaled_event_rows()
        if ratio_numerics == "rescaled"
        else ds.event_rows()
    )
    rows = _fixture_rows(rows, fixture)
    definitions_plan, frame_plan = _fixed_horizon_plans(include_cuped, ratio_numerics is not None)
    if clear_bound_prior:
        treated_units = {row["user_id"] for row in rows if row["group_id"] == "treatment"}
        for row in rows:
            if row["user_id"] in treated_units and row["revenue"] is not None:
                row["revenue"] *= 2
        bindings = definitions_plan.secondaries
        assert bindings is not None
        definitions_plan = definitions_plan.model_copy(
            update={
                "secondaries": tuple(
                    ExperimentMetric(metric="revenue", prior=NormalPriorSpec(mu=0.0, sigma=0.1))
                    if binding == "revenue"
                    else binding
                    for binding in bindings
                )
            }
        )
    if unselected_winsorized_sibling:
        definitions_plan = frame_plan = AnalysisPlan(primary="revenue")
    defs_dict = ds.definitions_dict(plan=definitions_plan, breakout=breakout)
    _drop_revenue_window(defs_dict, active=rounded_events)
    fixture.declare_store_dtype(defs_dict)
    defs_dict["dialect"] = warehouse.dialect
    defs_dict["metrics"].extend(
        [
            {
                **next(metric for metric in defs_dict["metrics"] if metric["name"] == "rps"),
                "name": "rps_cuped",
            }
        ]
        if ratio_numerics is not None
        else []
    )
    if unselected_winsorized_sibling:
        revenue = next(metric for metric in defs_dict["metrics"] if metric["name"] == "revenue")
        defs_dict["metrics"].append(
            {**revenue, "name": "capped_revenue", "winsorization": {"upper_value": 12.0}}
        )

    def route_defs(route: str) -> Definitions:
        return fixture.definitions(defs_dict, route)

    def build_definitions() -> Bound:
        con = warehouse.connect(rows)
        with _ignoring_unwindowed_revenue(rounded_events):
            analysis = make_binding(con, route_defs("from_definitions"), experiment="exp")
        return _track_connection(analysis, con)

    def build_artifact() -> Bound:
        con = warehouse.connect(rows)
        with _ignoring_unwindowed_revenue(rounded_events):
            native = make_binding(con, route_defs("from_unit_day_artifact"), experiment="exp")
        return (_publish_rounded_artifact if rounded_events else _publish_and_adopt)(con, native)

    summary_metrics = _fixed_horizon_frame_metrics(
        include_cuped=include_cuped,
        unselected_winsorized_sibling=unselected_winsorized_sibling,
        clear_bound_prior=clear_bound_prior,
        ratio_numerics=ratio_numerics,
    )

    def build_unit_summary() -> Bound:
        con = ds.duckdb_connection(rows)
        frame = ds.unit_summary_frame(con)
        con.disconnect()  # `frame` is already materialized; nothing below needs `con` alive
        return builders.from_frame(
            frame,
            shape="summary",
            unit="user_id",
            group="variant",
            control="control",
            metrics=summary_metrics,
            plan=frame_plan,
            breakouts=("store",) if breakout else (),
        )

    panel_metrics = _fixed_horizon_frame_metrics(
        include_cuped=include_cuped,
        unselected_winsorized_sibling=unselected_winsorized_sibling,
        clear_bound_prior=clear_bound_prior,
        ratio_numerics=ratio_numerics,
    )

    def build_unit_panel() -> Bound:
        con = ds.duckdb_connection(rows)
        summary = ds.unit_summary_frame(con)
        con.disconnect()  # `summary`/`panel` are already materialized below
        panel = ds.unit_panel_frame(summary)
        if fixture.boolean_store:
            panel["store"] = pd.array(panel["store"].tolist(), dtype="boolean")
        return builders.from_frame(
            panel,
            shape="panel",
            unit="user_id",
            group="variant",
            date="date",
            control="control",
            metrics=panel_metrics,
            plan=frame_plan,
            breakouts=("store",) if breakout else (),
        )

    def build_moments() -> Bound:
        replay_metrics = [
            MetricSpec(
                name="revenue",
                type="mean",
                preferred_direction="increase",
                prior=Normal(mu=0.0, sigma=0.1) if clear_bound_prior else None,
            ),
            MetricSpec(name="purchase_rate", type="conversion", preferred_direction="increase"),
            MetricSpec(
                name="rps",
                type="ratio",
                numerator="revenue",
                denominator="sessions",
                preferred_direction="increase",
            ),
            *([_ratio_cuped_parity_spec(replay=True)] if ratio_numerics is not None else []),
        ]
        if include_cuped:
            replay_metrics.append(
                MetricSpec(name="revenue_cuped", type="mean", preferred_direction="increase")
            )
        if unselected_winsorized_sibling:
            replay_metrics = [metric for metric in replay_metrics if metric.name == "revenue"]
        if clear_bound_prior:
            return _export_and_replay(build_definitions(), replay_metrics)
        con = ds.duckdb_connection(rows)
        frame = ds.unit_summary_frame(con)
        con.disconnect()
        summary = builders.from_frame(
            frame,
            shape="summary",
            unit="user_id",
            group="variant",
            control="control",
            metrics=summary_metrics,
            plan=frame_plan,
        )
        return _export_and_replay(summary, replay_metrics)

    return ParityCase(
        id=id,
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_unit_panel": build_unit_panel,
            "from_moments": build_moments,
        },
        metrics=("revenue",) if unselected_winsorized_sibling else None,
        breakout_dimension="store" if breakout else None,
        prior=None if clear_bound_prior else prior,
        require_selection=clear_bound_prior,
        readout_probe=_assert_neighboring_ratio_rows if ratio_numerics == "neighboring" else None,
        moment_input_rows=partial(_export_factory_rows_and_close, build_unit_summary),
        slow=True,
    )


def _cuped_external_prediction_case() -> ParityCase:
    """Compare one frozen score bound to the scalar CUPED sensitivity."""
    import json

    from increment.semantics.assignment import (
        IndependentBernoulliOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )

    scores = [2.0 + i % 9 + i / 64 for i in range(80)]
    summary = pd.DataFrame(
        [
            {
                "user_id": f"u{i:02}",
                "variant": "treatment" if i % 2 else "control",
                "prediction": prediction,
                "revenue": 20.0 + 0.75 * prediction + (i % 7) / 8 + i % 2,
            }
            for i, prediction in enumerate(scores)
        ]
    )
    times = (ds._PURCHASE_AT, dt.datetime(2025, 1, 11, 4))
    panel = pd.concat(
        [
            summary.assign(date=at.date(), revenue=summary["revenue"] * fraction)
            for at, fraction in zip(times, (0.25, 0.75), strict=True)
        ],
        ignore_index=True,
    )
    allocation = {"control": 0.5, "treatment": 0.5}
    design = Randomized(control_group="control", allocation=allocation)
    plan = AnalysisPlan(primary="revenue")
    decision = Method.unadjusted(name="unadjusted")
    metric = MetricSpec(
        name="revenue",
        preferred_direction="increase",
        decision_method=decision,
        sensitivity_methods=(Method.cuped(covariates="prediction"),),
    )

    def definitions(*, artifact: bool) -> Bound:
        outcomes = summary[["user_id", "variant", "revenue"]]
        rows = [
            row
            for user_id, variant, revenue in outcomes.itertuples(index=False, name=None)
            for row in (
                ds._row(
                    user_id,
                    ds._EXPOSURE_AT,
                    "exposure",
                    group_id=variant,
                    experiment_id="exp",
                ),
                ds._row(user_id, times[0], "purchase", revenue=revenue * 0.25),
                ds._row(user_id, times[1], "purchase", revenue=revenue * 0.75),
                ds._row(user_id, ds._FRESHNESS_PAD_AT, "purchase", revenue=0.0),
            )
        ]
        binding = CupedCovariateBinding(
            name="prediction", kind="continuous", property="prediction", source="scores"
        )
        warehouse_plan = AnalysisPlan(
            primary=ExperimentMetric(
                metric="revenue",
                decision_method=MethodSpec(name="unadjusted", procedure="unadjusted"),
                sensitivity_methods=(
                    MethodSpec(name="cuped", variance_reduction="cuped", covariates=(binding,)),
                ),
            )
        )
        payload = ds.definitions_dict(plan=warehouse_plan, allocation=allocation)
        payload["experiments"][0]["n_pre_periods"] = 0
        payload["metrics"] = payload["metrics"][:1]
        payload["metrics"][0]["window_days"] = 2
        events = payload["fact_sources"][0]
        events["facts"] = events["facts"][:2]
        events["properties"] = []
        payload["fact_sources"].append(
            {
                "name": "scores",
                "sql": "SELECT user_id, event_at, prediction FROM scores",
                "timestamp_column": "event_at",
                "entities": ["user_id"],
                "facts": [],
                "properties": [
                    {
                        "name": "prediction",
                        "column": "prediction",
                        "dtype": "float",
                        "as_of": "pre_exposure",
                    }
                ],
            }
        )
        con = ds.duckdb_connection(rows)
        try:
            con.create_table(
                "scores",
                obj=summary[["user_id", "prediction"]].assign(event_at=ds._PRE_PURCHASE_AT),
            )
            native = _definitions_file_binding(con, "cupac.yaml", json.dumps(payload), "exp")
        except BaseException:
            con.disconnect()
            raise
        # The named property is in the artifact's saved data, not its pre-period extension.
        return (
            _publish_and_adopt(con, native, kinds=())
            if artifact
            else _track_connection(native, con)
        )

    def frame(*, is_panel: bool = False) -> Bound:
        shape: dict[str, Any] = (
            {"shape": "panel", "date": "date"} if is_panel else {"shape": "summary"}
        )
        return builders.from_frame(
            panel if is_panel else summary,
            unit="user_id",
            group="variant",
            design=design,
            metrics=[metric],
            plan=plan,
            **shape,
        )

    def switchback() -> Bound:
        return builders.from_switchback_frame(
            pd.DataFrame(
                [
                    {
                        "unit": unit,
                        "cycle": 0,
                        "period": period,
                        "step": 0,
                        "arm": ("control", "treatment")[period],
                        "revenue": 10.0 + period,
                        "prediction": prediction,
                    }
                    for unit, prediction in zip(("a", "b"), scores[:2], strict=True)
                    for period in (0, 1)
                ]
            ),
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="arm",
            metrics=[MetricSpec(name=metric.name, sensitivity_methods=metric.sensitivity_methods)],
            identification=design,
            assignment=SwitchbackAssignment(
                sequence=IndependentBernoulliOrder(probability_ct=0.5),
                window=SwitchbackWindow(washout_steps=0, observation_steps=1),
            ),
        )

    def probe(results: Any) -> None:
        assert {(row.method, row.method_role) for row in results} == {
            ("unadjusted", "decision"),
            ("cuped", "sensitivity"),
        }
        for result in results:
            result.require_lift()

    return ParityCase(
        id="cuped_external_prediction_fixed_horizon",
        build={
            "from_definitions": partial(definitions, artifact=False),
            "from_unit_day_artifact": partial(definitions, artifact=True),
            "from_unit_summary": frame,
            "from_unit_panel": partial(frame, is_panel=True),
            "from_moments": lambda: _export_and_replay(
                frame(), [MetricSpec(name="revenue", preferred_direction="increase")]
            ),
            "from_switchback_panel": switchback,
        },
        metrics=("revenue",),
        readout_probe=probe,
        moment_input_rows=partial(_export_factory_rows_and_close, frame),
        slow=True,
    )


def _mean_ratio_conversion_cuped_case() -> ParityCase:
    return _fixed_horizon_case(
        id="mean_ratio_conversion_cuped_fixed_horizon",
        breakout=False,
    )


def _artifact_context_format_two_case() -> ParityCase:
    case = _fixed_horizon_case(
        id="artifact_context_format_two",
        breakout=False,
        include_cuped=False,
    )

    def probe(ingress: str, bound: Bound) -> None:
        if ingress == "from_definitions":
            context = artifact_context(*bound)
        elif ingress == "from_unit_day_artifact":
            context, _ref = _adopted_publication(bound)
        else:
            return
        assert context.context_format == 2

    return replace(
        case,
        build={
            ingress: case.build[ingress]
            for ingress in ("from_definitions", "from_unit_day_artifact")
        },
        source_probe=probe,
    )


def _artifact_context_format_one_refusal_case() -> ParityCase:
    case = _fixed_horizon_case(
        id="artifact_context_format_one_refusal",
        breakout=False,
        include_cuped=False,
    )

    def probe(ingress: str, bound: Bound) -> None:
        if ingress != "from_unit_day_artifact":
            return
        context, ref = _adopted_publication(bound)
        old_context = context.model_copy(update={"context_format": 1})

        class NoStoreAccess:
            def validate_locator(self, *_args: Any, **_kwargs: Any) -> None:
                raise AssertionError("format validation accessed the artifact store")

            def open_snapshot(self, *_args: Any, **_kwargs: Any) -> Any:
                raise AssertionError("format validation accessed the artifact store")

        try:
            builders.from_unit_day_artifact(
                cast(ArtifactStore, NoStoreAccess()),
                ref,
                expected_context=old_context,
            )
        except CodedError as exc:
            assert exc.code == "artifact.format.unsupported"
            raise
        raise AssertionError("a format-1 context was accepted")

    return replace(
        case,
        build={"from_unit_day_artifact": case.build["from_unit_day_artifact"]},
        refusal_only=True,
        source_probe=probe,
    )


def _dashboard_config() -> Any:
    from increment.dashboard import DashboardConfig

    return DashboardConfig(expected_allocation={"control": 0.5, "treatment": 0.5})


def _dashboard_binding(bound: Bound) -> Bound:
    """A definitions sibling of `bound` declaring revenue as its one primary metric, which the
    dashboard requires; the cases' shared plans declare secondaries only."""
    definition = workflows.experiment_definition(*bound)
    plan = definition.plan
    primary_plan = plan.model_copy(
        update={
            "primary": "revenue",
            "secondaries": tuple(entry for entry in plan.secondaries or () if entry != "revenue"),
        }
    )
    return make_binding_like(
        bound[1], experiment=definition.model_copy(update={"plan": primary_plan})
    )


def _dashboard_group_data_case() -> ParityCase:
    def probe(path: str, bound: Bound) -> None:
        # Imported per probe: building the case list must not need the dashboard extra.
        from increment.dashboard import prepare_dashboard

        if path != "from_definitions":
            # Frame and moments sources carry no experiment definition and an adopted artifact
            # records no primary metric, so the dashboard refuses them before any read.
            with pytest.raises(CodedError) as caught:
                prepare_dashboard(*bound, config=_dashboard_config())
            assert caught.value.code == "dashboard.unsupported_experiment"
            if path == "from_unit_day_artifact":
                from tests.capability_consumers_auxiliary import assert_expected

                assert_expected(
                    "triggered_auxiliary_reads",
                    "dashboard_artifact_refused",
                    kind="refused",
                    code=caught.value.code,
                )
            return
        connection = ds.duckdb_connection(ds.event_rows())
        try:
            units = ds.unit_summary_frame(connection).to_pylist()
        finally:
            connection.disconnect()
        expected = {}
        for arm in ("control", "treatment"):
            selected = [row for row in units if row["variant"] == arm]
            revenue = sum(row["revenue"] or 0.0 for row in selected)
            values = {
                "revenue": revenue / len(selected),
                "revenue_cuped": revenue / len(selected),
                "purchase_rate": sum(row["converted"] for row in selected) / len(selected),
                "rps": revenue / sum(row["sessions"] for row in selected),
            }
            expected.update(
                ((metric, arm), (value, len(selected))) for metric, value in values.items()
            )
        dashboard = _dashboard_binding(bound)
        try:
            snapshot = prepare_dashboard(*dashboard, config=_dashboard_config())
        finally:
            dashboard[1].close()
        observed = [row for row in snapshot.group_data if row.analysis_population == "assigned"]
        assert {(row.metric, row.group_id) for row in observed} == set(expected)
        for row in observed:
            value, count = expected[row.metric, row.group_id]
            assert row.observed_value == pytest.approx(value, rel=1e-9, abs=1e-9)
            assert row.assigned_units == row.eligible_units == count

    return replace(
        _mean_ratio_conversion_cuped_case(),
        id="dashboard-group-data",
        source_probe=probe,
    )


def _prior_reset_case(
    *,
    warehouse_connection: Callable[[list[dict[str, Any]]], Any] = ds.duckdb_connection,
    dialect: str = "duckdb",
) -> ParityCase:
    return _fixed_horizon_case(
        id="audit-prior-reset-family",
        breakout=False,
        include_cuped=False,
        clear_bound_prior=True,
        warehouse=_Warehouse(warehouse_connection, dialect),
    )


def _lift_prior_case(
    kind: Literal["normal", "student_t", "mixture"],
    *,
    relative: bool = False,
    warehouse_connection: Callable[[list[dict[str, Any]]], Any] = ds.duckdb_connection,
    dialect: str = "duckdb",
) -> ParityCase:
    priors: dict[str, Prior] = {
        "normal": Normal(mu=0.1, sigma=0.05),
        "student_t": StudentTPrior(nu=4, scale=0.05),
        "mixture": MixturePrior(weights=(0.7, 0.3), means=(0.0, 0.2), sigmas=(0.03, 0.1)),
    }
    return _fixed_horizon_case(
        id=f"lift_prior_{'relative_' if relative else ''}{kind}_mean_ratio_conversion_cuped",
        breakout=False,
        prior=RelativeLiftPrior(distribution=priors[kind]) if relative else priors[kind],
        warehouse=_Warehouse(warehouse_connection, dialect),
    )


def _breakout_case(*, boolean: bool = False) -> ParityCase:
    """Breakout parity for mean, ratio, conversion and CUPED metrics."""
    return _fixed_horizon_case(
        id="breakout_boolean_store_dimension" if boolean else "breakout_store_dimension",
        breakout=True,
        include_cuped=True,
        fixture=_Fixture(boolean_store=boolean),
    )


def _dashboard_breakout_reads_case() -> ParityCase:
    def outcome(load: Callable[[], Any], *, decisions_only: bool = False) -> Any:
        """A read's refusal code, or its rows keyed as parity compares them. Explore serves
        segment rows of the decision method only."""
        from .runner import _normalize

        try:
            rows = load()
        except CodedError as exc:
            return exc.code
        return _normalize(
            [row for row in rows if not decisions_only or row.method_role == "decision"]
        )

    def probe(path: str, bound: Bound) -> None:
        # Imported per probe: building the case list must not need the dashboard extra.
        from increment.dashboard import prepare_dashboard

        # Frame and moments sources carry no experiment definition and an adopted artifact
        # records no primary metric, so the dashboard refuses them before any read.
        if path != "from_definitions":
            with pytest.raises(CodedError) as caught:
                prepare_dashboard(*bound, config=_dashboard_config())
            assert caught.value.code == "dashboard.unsupported_experiment"
            return
        dashboard = _dashboard_binding(bound)
        try:
            _assert_breakout_reads_match(dashboard)
        finally:
            dashboard[1].close()

    def _assert_breakout_reads_match(dashboard: Bound) -> None:
        from increment.dashboard import load_explore, prepare_dashboard

        experiment = dashboard[0]
        snapshot = prepare_dashboard(*dashboard, config=_dashboard_config())
        (declared,) = workflows.experiment_definition(*dashboard).breakouts
        with pytest.raises(CodedError) as caught:
            load_explore(
                experiment,
                snapshot=snapshot,
                metric=None,
                view="segments",
                breakout=(declared.source, "nope"),
            )
        # Explore validates against the prepared snapshot and reads nothing.
        assert caught.value.code == "dashboard.invalid_view"
        names = [metric.name for metric in workflows.metrics(*dashboard)]
        dimension = declared.property
        choice = (declared.source, dimension)

        def explore(view: Any, **options: Any) -> Callable[[], Any]:
            return lambda: load_explore(
                experiment, snapshot=snapshot, metric=None, view=view, breakout=choice, **options
            )

        # The snapshot pins its capture, so values agree with a fresh read within tolerance.
        from .comparison import nested_close

        for view, scoped, whole in (
            (
                "cumulative_lift",
                explore("cumulative_lift"),
                lambda: read(dashboard, "asof_lift", metrics=names, dimension=dimension),
            ),
            (
                "cumulative_values",
                explore("cumulative_values", completed_windows_only=True),
                lambda: read(dashboard, "asof", metrics=names, completed=True, dimension=dimension),
            ),
            (
                "daily_values",
                explore("daily_values"),
                lambda: read(dashboard, "daily", metrics=names, dimension=dimension),
            ),
            ("segments", explore("segments"), lambda: read(dashboard, "breakout", metrics=names)),
        ):
            observed = outcome(scoped)
            assert isinstance(observed, dict) and observed, (view, observed)
            assert nested_close(observed, outcome(whole, decisions_only=view == "segments")), view

    return replace(_breakout_case(), id="dashboard-breakout-reads", source_probe=probe)


def _window_edge_rows() -> list[dict[str, Any]]:
    """Units exposed just inside each edge of the declared window, in the
    UTC-05:00 day the window names: 2025-01-10T03:00Z is 2025-01-09 22:00 local
    (the first window day) and 2025-01-20T02:00Z is 2025-01-19 21:00 local (the
    last). A window day read from the spelling's leading date instead of the
    instant at the boundary would drop or admit exactly these units."""
    rows: list[dict[str, Any]] = []
    for edge, exposed_at in (
        ("first", dt.datetime(2025, 1, 10, 3)),
        ("last", dt.datetime(2025, 1, 20, 2)),
    ):
        for arm, offset in (("control", 0.0), ("treatment", 1.0)):
            for i in range(8):
                unit = f"edge-{edge}-{arm}-{i}"
                rows.append(
                    ds._row(unit, exposed_at, "exposure", group_id=arm, experiment_id="exp")
                )
                rows.append(
                    ds._row(
                        unit,
                        exposed_at + dt.timedelta(hours=1),
                        "purchase",
                        revenue=2.0 + i + offset,
                    )
                )
                rows.append(
                    ds._row(unit, exposed_at + dt.timedelta(hours=2), "session_end", sess=1)
                )
    return rows


def _window_spelling_case(*, native_spelling: str) -> ParityCase:
    """One declared instant spelled two ways is one experiment window.

    The window is declared at ``day_boundary`` UTC-05:00 as either
    ``2025-01-10T00:00:00Z`` (``zulu``) or ``2025-01-09T19:00:00-05:00``
    (``offset``). The artifact route always reads the ``offset`` spelling;
    ``from_definitions`` reads *native_spelling*. The two rows (native ``zulu``
    and native ``offset``) together pin native(zulu) == artifact(offset) ==
    native(offset): emitted rows, arm spine and estimates agree across both
    routes and both spellings, and any spelling-dependent window day would
    break one of them.

    The frame constructors and ``from_moments`` carry no window lever
    (``tests/test_frame_window_parity.py``: a non-UTC boundary is the
    caller's pre-bucketing of ``ds``/``exposure_date``, and a moments cube has
    no experiment window), and ``from_switchback_panel`` needs a switchback
    frame, so none is attempted.
    """
    spellings = {
        "zulu": ("2025-01-10T00:00:00Z", "2025-01-20T00:00:00Z"),
        "offset": ("2025-01-09T19:00:00-05:00", "2025-01-19T19:00:00-05:00"),
    }
    case = _fixed_horizon_case(
        id=f"window_spelling_{native_spelling}_vs_offset",
        breakout=False,
        include_cuped=False,
        fixture=_Fixture(
            window_by_route={
                "from_definitions": spellings[native_spelling],
                "from_unit_day_artifact": spellings["offset"],
            }
        ),
    )
    edge_units = {
        (edge, arm): {
            row["user_id"]
            for row in _window_edge_rows()
            if row["user_id"].startswith(f"edge-{edge}-{arm}-")
        }
        for edge in ("first", "last")
        for arm in ("control", "treatment")
    }
    edge_days = {"first": dt.date(2025, 1, 9), "last": dt.date(2025, 1, 19)}

    def edges_admitted(name: str, analysis: Bound) -> None:
        """Two routes that both dropped an edge cohort would still match, so each
        attempted route must show the first- and last-local-day cohorts itself."""
        daily = {
            (row.ds, row.group_id): row.n
            for row in read(analysis, "daily", metrics=["revenue"])
            if row.dimension is None
        }
        for (edge, arm), units in edge_units.items():
            assert units, (edge, arm)
            assert daily.get((edge_days[edge], arm)) == len(units), (
                name,
                edge,
                arm,
                daily.get((edge_days[edge], arm)),
            )

    return replace(
        case,
        source_probe=edges_admitted,
        build={
            name: builder
            for name, builder in case.build.items()
            if name in ("from_definitions", "from_unit_day_artifact")
        },
    )


def _sequential_structured_order_probe() -> None:
    """Exercise empty-freeze replay and d1/d2/d10 append ordering.

    This is intentionally a probe, not another parity constructor: the public
    parity row continues to use the ordinary/native calendar mapping above.
    """
    from increment.estimators import snapshot_from_json
    from increment.sequential_state import declare_sequential_freeze_cells

    rows = ds.event_rows()
    plan = AnalysisPlan(
        primary="revenue",
        inference={"kind": "asymptotic_mean", "expected_decision_sample_size": 100},
    )
    design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
    con = ds.duckdb_connection(rows)
    panel = ds.sequential_unit_panel_frame(con).copy()
    con.disconnect()
    labels = {
        dt.date(2025, 1, 5): "d1",
        dt.date(2025, 1, 10): "d2",
        dt.date(2025, 1, 19): "d10",
    }
    panel["date"] = panel["date"].map(labels)
    # Make d10 a genuine append of newly exposed units.  Existing d2 units
    # therefore retain exactly the same observed rows across the extension;
    # the later label tests ordering rather than a same-unit correction.
    late_units = set(sorted(panel["user_id"].unique())[len(panel["user_id"].unique()) // 2 :])
    panel = panel[(panel["date"] != "d10") | panel["user_id"].isin(late_units)].copy()
    panel["exposure_date"] = panel["user_id"].map(lambda uid: "d10" if uid in late_units else "d2")

    def build(frame: pd.DataFrame) -> Bound:
        return builders.from_frame(
            frame,
            shape="panel",
            unit="user_id",
            group="variant",
            date="date",
            design=design,
            metrics=[MetricSpec(name="revenue", type="mean", missing="zero", window_days=1)],
            plan=plan,
            experiment_id="exp",
            exposure_date="exposure_date",
        )

    analysis = build(panel)
    try:
        first = workflows.capture_sequential(*analysis, finalized=True, as_of="d2")
        empty = declare_sequential_freeze_cells(first, ())
        assert empty == first, "an empty requested-cell freeze must preserve the snapshot"
        replayed = snapshot_from_json(empty.model_dump_json())
        assert replayed == first, "empty-freeze JSON replay changed retained rows/state"
        extended = workflows.capture_sequential(
            *analysis, finalized=True, previous=replayed, as_of="d10"
        )
        independent = build(panel)
        try:
            fresh = workflows.capture_sequential(*independent, finalized=True, as_of="d10")
            assert extended.records == fresh.records
            assert extended.states == fresh.states
        finally:
            independent[1].close()

        mutated = panel.copy()
        target = (
            (mutated["date"] == "d2")
            & ~mutated["user_id"].isin(late_units)
            & mutated["revenue"].notna()
        )
        index = mutated.index[target][0]
        mutated.loc[index, "revenue"] = float(mutated.loc[index, "revenue"]) + 1.0
        rewritten = build(mutated)
        try:
            workflows.capture_sequential(*rewritten, finalized=True, previous=replayed, as_of="d10")
        except CodedError as exc:
            assert exc.code == "sequential.continuation.rewrite"
        else:
            raise AssertionError("mutating a finalized d2 observation was accepted")
        finally:
            rewritten[1].close()
    finally:
        analysis[1].close()


def _sequential_asymptotic_mean_case() -> ParityCase:
    """A plain (non-CUPED) mean under registered asymptotic_mean
    monitoring. Supported and matching, byte-for-byte on the point/interval,
    on all five reachable constructors today, including from_unit_panel:
    `capture_sequential` on a panel source needs an explicit
    `exposure_date=` column AND `MetricSpec.window_days` resolved against
    each row's OWN calendar day, which `dataset.sequential_unit_panel_frame`
    supplies (see its own docstring for why the OTHER cases' `unit_panel_frame`
    -- a synthetic day-0-zero/day-1-real split -- does not work here: it
    produces `note='zero_arm_variance'` because the declared window
    excludes the day actually carrying the value). from_switchback_panel
    has no sequential construction at all (a genuine, permanent SOURCE
    limitation already documented in docs/reference/capabilities-by-entry-point.md), waived, not
    attempted.
    """
    rows = ds.event_rows()
    sequential_plan = AnalysisPlan(
        primary="revenue",
        inference={"kind": "asymptotic_mean", "expected_decision_sample_size": 100},
    )
    defs_dict = ds.definitions_dict(
        plan=sequential_plan, allocation={"control": 0.5, "treatment": 0.5}
    )
    defs = Definitions.model_validate(defs_dict)
    exp = defs.experiment("exp")
    assert exp is not None
    design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
    as_of = ds._EXPERIMENT_END - dt.timedelta(days=1)

    def _native_bound_plan() -> AnalysisPlan:
        # Analysis.__init__ binds an automatic sequential plan's registration
        # before building the source; make_analysis compiles its plan as given and
        # refuses an unbound one (`sequential.registration.invalid`), so bind here.
        assert exp is not None
        bound = bind_automatic_sequential_plan(
            exp.plan,
            [m for m in defs.metrics if m.name in exp.metric_names],
            design=design,
            source_id=exp.name,
            source_mapping=native_observation_mapping(defs, exp, on_mixed_assignment="error"),
            pre_period_covariate=exp.n_pre_periods > 0,
        )
        assert bound is not None
        return bound

    def build_definitions() -> Bound:
        con = ds.duckdb_connection(rows)
        analysis = make_binding(con, defs, experiment="exp", plan=_native_bound_plan())
        _mark_as_of(analysis, as_of)  # consumed by the runner's capture_sequential call
        return _track_connection(analysis, con)

    def build_artifact() -> Bound:
        con = ds.duckdb_connection(rows)
        native = make_binding(con, defs, experiment="exp", plan=_native_bound_plan())
        adopted = _publish_and_adopt(con, native)
        _mark_as_of(adopted, as_of)
        return adopted

    def build_unit_summary() -> Bound:
        con = ds.duckdb_connection(rows)
        frame = ds.unit_summary_frame(con)
        con.disconnect()  # `frame` is already materialized; nothing below needs `con` alive
        return builders.from_frame(
            frame,
            shape="summary",
            unit="user_id",
            group="variant",
            design=design,
            metrics=[MetricSpec(name="revenue", type="mean", missing="zero")],
            plan=sequential_plan,
            experiment_id="exp",
            exposure_date="exposure_date",
        )

    def build_unit_panel() -> Bound:
        con = ds.duckdb_connection(rows)
        panel = ds.sequential_unit_panel_frame(con)
        con.disconnect()  # `panel` is already materialized; nothing below needs `con` alive
        analysis = builders.from_frame(
            panel,
            shape="panel",
            unit="user_id",
            group="variant",
            date="date",
            design=design,
            metrics=[MetricSpec(name="revenue", type="mean", missing="zero", window_days=1)],
            plan=sequential_plan,
            experiment_id="exp",
            exposure_date="exposure_date",
        )
        _mark_as_of(analysis, dt.date(2025, 1, 11))  # matches _EXPOSURE_AT's day + window_days=1
        return analysis

    def build_moments() -> Bound:
        summary = build_unit_summary()
        return _export_and_replay(summary, [MetricSpec(name="revenue", type="mean")])

    return ParityCase(
        id="sequential_asymptotic_mean_revenue",
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_unit_panel": build_unit_panel,
            "from_moments": build_moments,
        },
        sequential=True,
        sequential_probe=_sequential_structured_order_probe,  # Publishes/adopts a unit-day artifact, exports/replays moments,
        # and captures a finalized sequential checkpoint on every
        # constructor -- see _fixed_horizon_case's slow=True for why.
        slow=True,
    )


def _source_horizon_case(*, pinned_dimension: bool = False) -> ParityCase:
    """Match natural panel bounds and pinned dimension freshness to unit totals."""
    start = dt.datetime(2025, 1, 1)
    days = (1,) if pinned_dimension else (0, 9, 10)
    window = 7 if pinned_dimension else 11
    plan = AnalysisPlan(primary="revenue")
    records, events = [], []
    units = []
    for arm, multiplier in (("control", 1), ("treatment", 2)):
        for i in range(3):
            unit = f"{arm}-{i}"
            units.append(unit)
            events.append(ds._row(unit, start, "exposure", group_id=arm, experiment_id="exp"))
            for day in days:
                value = float(multiplier * (i + 1))
                events.append(
                    ds._row(
                        unit, start + dt.timedelta(days=day, hours=12), "purchase", revenue=value
                    )
                )
                records.append(
                    {
                        "user_id": unit,
                        "group_id": arm,
                        "day": f"d{day}",
                        "exposure": "d0",
                        "revenue": value,
                    }
                )
    definition = ds.definitions_dict(plan=plan)
    metric_definition: dict[str, Any] = {
        "name": "revenue",
        "type": "mean",
        "entity": "user_id",
        "fact": "purchase",
        "aggregation": "sum",
        "window_days": window,
        "preferred_direction": "increase",
    }
    definition["metrics"] = [metric_definition]
    definition["experiments"][0].update(
        start=start.isoformat(),
        end=None,
        n_pre_periods=0,
    )
    if pinned_dimension:
        events.append(
            ds._row("outside", start + dt.timedelta(days=9, hours=12), "purchase", revenue=1.0)
        )
        definition["dim_sources"] = [
            {
                "name": "users",
                "sql": "SELECT * FROM users",
                "entity": "user_id",
                "properties": [{"name": "country", "column": "country", "as_of": "static"}],
            }
        ]
        definition["fact_sources"][0]["dims"] = ["users"]
        metric_definition["filters"] = [{"property": "country", "op": "equals", "values": ["UK"]}]
    definitions = Definitions.model_validate(definition)
    spec = MetricSpec(name="revenue", preferred_direction="increase")

    def native(*, artifact: bool = False) -> Bound:
        con = ds.duckdb_connection(events)
        if pinned_dimension:
            con.create_table(
                "users", pd.DataFrame({"user_id": [*units, "outside"], "country": ["UK"] * 7})
            )
        bound = make_binding(con, definitions, experiment="exp")
        if artifact:
            return _publish_and_adopt(con, bound)
        if pinned_dimension:
            pinned = bound_source(bound[1])._pinned_source()
            bound[1].close()
            bound = bind_pair(
                pinned,
                defs=definitions,
                experiment=definitions.experiments[0],
                con=native_connection(pinned),
            )
        return _track_connection(bound, con)

    def summary() -> Bound:
        totals = (
            pd.DataFrame(records).groupby(["user_id", "group_id"], as_index=False)["revenue"].sum()
        )
        return builders.from_frame(
            totals,
            shape="summary",
            unit="user_id",
            group="group_id",
            control="control",
            metrics=[spec],
            plan=plan,
        )

    def panel() -> Bound:
        return builders.from_frame(
            pd.DataFrame(records[::-1]),
            shape="panel",
            unit="user_id",
            group="group_id",
            control="control",
            date="day",
            exposure_date="exposure",
            observation_end="d9" if pinned_dimension else None,
            metrics=[spec.model_copy(update={"window_days": window})],
            plan=plan,
        )

    def probe(results: Any) -> None:
        (row,) = results
        assert row.lift is not None and row.lift.value == pytest.approx(1.0)
        assert row.lift.lb is not None and row.lift.ub is not None

    return ParityCase(
        id="audit-pinned-dimension-freshness"
        if pinned_dimension
        else "audit-panel-component-horizon",
        build={
            "from_definitions": native,
            "from_unit_day_artifact": lambda: native(artifact=True),
            "from_unit_summary": summary,
            "from_unit_panel": panel,
            "from_moments": lambda: _export_and_replay(summary(), [spec]),
        },
        readout_probe=probe,
        slow=True,
    )


def _assert_horizon_export_warns_censoring(analysis: Bound, path: Path) -> None:
    from tests.warning_codes import warning_codes

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"fetch_arrow_table\(\) is deprecated, use to_arrow_table\(\) instead\.",
            category=DeprecationWarning,
        )
        with pytest.warns(IncrementWarning) as captured:
            workflows.export_moments(*analysis, path)
    assert warning_codes(captured) == ["frame.censoring.dropped_units"]


def _ratio_component_horizon_case(
    *,
    complete: bool = False,
    warehouse_connection: Callable[[list[dict[str, Any]]], Any] = ds.duckdb_connection,
    dialect: str = "duckdb",
) -> ParityCase:
    """Keep only cohorts whose numerator and denominator streams are mature."""
    start = dt.datetime(2025, 1, 1)
    plan = AnalysisPlan(primary="ratio")
    records, events, totals = [], [], []
    for arm, multiplier in (("control", 1), ("treatment", 2)):
        for cohort, exposure_day in (("old", 0), ("new", 2)):
            for i in range(3):
                unit = f"{arm}-{cohort}-{i}"
                value = float(multiplier * ((2, 2.5, 3)[i] if cohort == "old" else 3 * (i + 1)))
                events.append(
                    ds._row(
                        unit,
                        start + dt.timedelta(days=exposure_day),
                        "exposure",
                        group_id=arm,
                        experiment_id="exp",
                    )
                )
                for offset in (0, 2):
                    day = exposure_day + offset
                    denominator = 1.0 if cohort == "old" or offset == 0 or complete else None
                    events.append(
                        ds._row(
                            unit,
                            start + dt.timedelta(days=day, hours=12),
                            "purchase",
                            revenue=value,
                        )
                    )
                    if denominator is not None:
                        events.append(
                            ds._row(
                                unit,
                                start + dt.timedelta(days=day, hours=13),
                                "session_end",
                                sess=1,
                            )
                        )
                    records.append(
                        {
                            "unit": unit,
                            "group": arm,
                            "day": f"d{day}",
                            "exposure": f"d{exposure_day}",
                            "num": value,
                            "den": denominator,
                        }
                    )
                if cohort == "old" or complete:
                    totals.append({"unit": unit, "group": arm, "num": 2 * value, "den": 2.0})
    events.append(
        ds._row("control-old-0", start + dt.timedelta(days=5, hours=12), "purchase", revenue=1000.0)
    )
    records.append(
        {
            "unit": "control-old-0",
            "group": "control",
            "day": "d5",
            "exposure": "d0",
            "num": 1000.0,
            "den": None,
        }
    )
    definition = ds.definitions_dict(plan=plan)
    definition["dialect"] = dialect
    definition["experiments"][0].update(start=start.isoformat(), end=None, n_pre_periods=0)
    definition["metrics"] = [
        {
            "name": "ratio",
            "type": "ratio",
            "entity": "user_id",
            "preferred_direction": "increase",
            "numerator": {"fact": "purchase", "aggregation": "sum", "window_days": 3},
            "denominator": {"fact": "session_end", "aggregation": "count", "window_days": 3},
        }
    ]
    definitions = Definitions.model_validate(definition)
    spec = MetricSpec(
        name="ratio",
        type="ratio",
        numerator="num",
        denominator="den",
        preferred_direction="increase",
    )

    def native(*, artifact: bool = False) -> Bound:
        con = warehouse_connection(events)
        analysis = make_binding(con, definitions, experiment="exp")
        return _publish_and_adopt(con, analysis) if artifact else _track_connection(analysis, con)

    def summary() -> Bound:
        return builders.from_frame(
            pd.DataFrame(totals),
            shape="summary",
            unit="unit",
            group="group",
            control="control",
            metrics=[spec],
            plan=plan,
        )

    def panel() -> Bound:
        return builders.from_frame(
            pd.DataFrame(records[::-1]),
            shape="panel",
            unit="unit",
            group="group",
            control="control",
            date="day",
            exposure_date="exposure",
            metrics=[spec.model_copy(update={"window_days": 3, "missing": "zero"})],
            plan=plan,
        )

    def assert_moments(rows: Iterable[Mapping[str, Any]]) -> None:
        moments = {row["group_id"]: row for row in rows}
        assert set(moments) == {"control", "treatment"}
        for arm, multiplier in (("control", 1), ("treatment", 2)):
            row = moments[arm]
            n = 6 if complete else 3
            assert row["n"] == n
            assert n * row["ref_y"] + row["cy1"] == pytest.approx(
                multiplier * (51.0 if complete else 15.0)
            )
            assert n * row["ref_den"] + row["cden1"] == pytest.approx(2.0 * n)
            assert n * row["ref_y"] ** 2 + 2 * row["ref_y"] * row["cy1"] + row[
                "cy2"
            ] == pytest.approx(multiplier**2 * (581.0 if complete else 77.0))

    def moment_probe(constructor: str, analysis: Bound) -> None:
        source = bound_source(analysis[1])
        if constructor == "from_moments":
            assert_moments(source.moments(source.context.metrics[0]))
        else:
            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / "moments.parquet"
                if not complete and constructor == "from_definitions":
                    _assert_horizon_export_warns_censoring(analysis, path)
                else:
                    workflows.export_moments(*analysis, path)
                assert_moments(pq.read_table(path).to_pylist())
        if constructor in {"from_definitions", "from_unit_day_artifact", "from_unit_panel"}:
            rows = source.moments(
                source.context.metrics[0], grain="asof", completed_windows_only=True
            )
            last = max(row["ds"] for row in rows)
            assert_moments(row for row in rows if row["ds"] == last)

    def probe(results: Any) -> None:
        (row,) = results
        assert row.lift is not None and row.lift.value == pytest.approx(1.0)
        assert row.lift.lb is not None and row.lift.ub is not None

    return ParityCase(
        id="audit-panel-component-horizon-ratio-complete"
        if complete
        else "audit-panel-component-horizon-ratio",
        build={
            "from_definitions": native,
            "from_unit_day_artifact": lambda: native(artifact=True),
            "from_unit_summary": summary,
            "from_unit_panel": panel,
            "from_moments": lambda: _export_and_replay(summary(), [spec]),
        },
        readout_probe=probe,
        source_probe=moment_probe,
        slow=True,
    )


def _adjusted_ratio_anchor_case(*, separated: bool = False) -> ParityCase:
    """Retain the same pooled-anchor denominator state on every reachable source."""
    method = Method.cuped(
        covariates=CupedCovariate(name="pre_y", kind="continuous", missing="impute")
    )
    native_method = MethodSpec(
        name=method.name,
        variance_reduction="cuped",
        conversion_inference=method.conversion_inference,
        covariates=None,
    )
    inference = InferenceSpec(kind="asymptotic_mean", expected_decision_sample_size=100)
    frame_plan = AnalysisPlan(primary="ratio", inference=inference)
    native_plan = AnalysisPlan(
        primary=ExperimentMetric(metric="ratio", decision_method=native_method),
        inference=inference,
    )
    allocation = {"control": 0.5, "treatment": 0.5}
    design = Randomized(control_group="control", allocation=allocation)
    spec = MetricSpec(
        name="ratio",
        type="ratio",
        numerator="y",
        denominator="den",
        decision_method=method,
    )
    events: list[dict[str, Any]] = []
    units: list[dict[str, Any]] = []
    for arm, base, count in (
        ("control", 1, 17 if separated else 20),
        ("treatment", 4 if separated else 3, 23 if separated else 20),
    ):
        for i in range(count):
            unit = f"{arm}-{i:03d}"
            numerator = base + (i % 3 if separated else i % 4) / 10
            denominator = 10 + i % 4 / 10 if separated else int(i < 2) + i % 2 / 100
            covariate = i % 2 if separated else int(i < 2)
            events.extend(
                [
                    ds._row(unit, ds._EXPOSURE_AT, "exposure", group_id=arm, experiment_id="exp"),
                    ds._row(unit, ds._PRE_PURCHASE_AT, "purchase", revenue=float(covariate)),
                    ds._row(unit, ds._PURCHASE_AT, "purchase", revenue=numerator),
                    ds._row(unit, ds._SESSION_AT, "denominator", latency=denominator),
                ]
            )
            units.append(
                {
                    "unit": unit,
                    "arm": arm,
                    "exposure": ds._EXPOSURE_AT,
                    "day": ds._EXPOSURE_AT.date(),
                    "y": numerator,
                    "den": denominator,
                    "pre_y": covariate,
                }
            )
    events.extend(
        [
            ds._row("freshness", ds._FRESHNESS_PAD_AT, "purchase", revenue=0.0),
            ds._row("freshness", ds._FRESHNESS_PAD_AT, "denominator", latency=0.0),
        ]
    )
    definition = ds.definitions_dict(plan=native_plan, allocation=allocation)
    definition["fact_sources"][0]["facts"].append({"name": "denominator", "column": "latency"})
    definition["metrics"] = [
        {
            "name": "ratio",
            "type": "ratio",
            "entity": "user_id",
            "numerator": {"fact": "purchase", "aggregation": "sum", "window_days": 1},
            "denominator": {"fact": "denominator", "aggregation": "sum", "window_days": 1},
        }
    ]
    definitions = Definitions.model_validate(definition)
    experiment = definitions.experiment("exp")
    assert experiment is not None
    bound = bind_automatic_sequential_plan(
        native_plan,
        definitions.metrics,
        design=design,
        source_id="exp",
        source_mapping=native_observation_mapping(definitions, experiment),
        pre_period_covariate=True,
    )
    as_of = ds._EXPERIMENT_END - dt.timedelta(days=1)

    def native(*, artifact: bool = False) -> Bound:
        con = ds.duckdb_connection(events)
        analysis = make_binding(con, definitions, experiment="exp", plan=bound)
        analysis = (
            _publish_and_adopt(con, analysis) if artifact else _track_connection(analysis, con)
        )
        _mark_as_of(analysis, as_of)
        return analysis

    def summary() -> Bound:
        return builders.from_frame(
            pd.DataFrame(units),
            shape="summary",
            unit="unit",
            group="arm",
            exposure_date="exposure",
            design=design,
            metrics=[spec],
            plan=frame_plan,
            experiment_id="exp",
        )

    def panel() -> Bound:
        analysis = builders.from_frame(
            pd.DataFrame(units),
            shape="panel",
            unit="unit",
            group="arm",
            date="day",
            exposure_date="exposure",
            design=design,
            metrics=[spec.model_copy(update={"window_days": 1})],
            plan=frame_plan,
            experiment_id="exp",
        )
        _mark_as_of(analysis, as_of)
        return analysis

    def check_availability(readout: Any) -> None:
        (row,) = readout
        result = row.require_asymptotic_sequential_result()
        assert result.bounds.available is separated
        if not separated:
            assert result.bounds.reason == "denominator_near_zero"
            assert not row.stat_sig()

    return ParityCase(
        id="audit-adjusted-ratio-anchor-resolved" if separated else "audit-adjusted-ratio-anchor",
        build={
            "from_definitions": native,
            "from_unit_day_artifact": lambda: native(artifact=True),
            "from_unit_summary": summary,
            "from_unit_panel": panel,
            "from_moments": lambda: _export_and_replay(summary(), [spec]),
        },
        sequential=True,
        readout_probe=check_availability,
        slow=True,
    )


def _m3_export_and_consume_checkpoint(
    analysis: Bound, path: Path, metrics: list[MetricSpec], design: Randomized, expected: Any
) -> int:
    workflows.export_moments(*analysis, path)
    size = path.stat().st_size
    assert size > 0
    replay = builders.from_moments(pq.read_table(path).to_pylist(), metrics=metrics, design=design)
    assert workflows.sequential_snapshot(*replay) == expected
    assert read(replay)
    return size


def _m3_assert_switchback_refusal(summary: pd.DataFrame, design: Randomized) -> None:
    from increment.semantics.assignment import (
        IndependentBernoulliOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )

    with pytest.raises(CodedError) as refused:
        builders.from_switchback_frame(
            summary,
            unit="user_id",
            cycle="cycle",
            period="period",
            step="step",
            group="variant",
            metrics=[MetricSpec(name="revenue", type="mean", window_days=1)],
            identification=design,
            assignment=SwitchbackAssignment(
                sequence=IndependentBernoulliOrder(probability_ct=0.5),
                window=SwitchbackWindow(washout_steps=0, observation_steps=1),
            ),
        )
    assert refused.value.code == "source.frame.switchback.identification"
    assert refused.value.context


def _m3_print_measurements(sql: list[str], first: Any, second: Any, sizes: list[int]) -> None:
    from sqlglot.dialects import Dialect

    tokenizer = Dialect.get_or_raise("duckdb")
    query_shapes = []
    for query in sql:
        tokens = tokenizer.tokenize(query)
        query_shapes.append(
            f"selects={sum(token.token_type.name == 'SELECT' for token in tokens)}:"
            f"joins={sum(token.token_type.name == 'JOIN' for token in tokens)}:"
            f"group_by={sum(token.token_type.name == 'GROUP_BY' for token in tokens)}"
        )
    assert sql and first.records and second.records
    print(
        "M3 messy replay measurements",
        {
            "query_count_two_looks": len(sql),
            "query_shape_counts_two_looks": {
                shape: query_shapes.count(shape) for shape in sorted(set(query_shapes))
            },
            "checkpoint_bytes": sizes,
            "per_cell_alpha": [
                [str(cell.alpha) for cell in first.registration.roster],
                [str(cell.alpha) for cell in second.registration.roster],
            ],
        },
    )


def _m3_messy_event_rows() -> list[dict[str, Any]]:
    rows = ds.event_rows(n_per_arm=36)
    # c2/t2 keep assignment but lose the pre-period purchase, yielding null
    # pre_revenue values for the declared CUPED missing-value policy.
    rows = [
        row
        for row in rows
        if not (
            row["user_id"].startswith("t")
            and int(row["user_id"][1:]) >= 24
            or row["user_id"] in {"c0", "c1", "t0", "t1"}
            and row["event"] in {"purchase", "session_end"}
            and row["event_at"] == ds._PURCHASE_AT
            or row["user_id"] in {"c2", "t2"}
            and row["event"] == "purchase"
            and row["event_at"] == ds._PRE_PURCHASE_AT
        )
    ]
    late_at = dt.datetime(2025, 1, 11, 10)
    for uid in ("c0", "c1", "t0", "t1"):
        template = next(row for row in rows if row["user_id"] == uid and row["event"] == "purchase")
        rows.extend(
            [
                {**template, "event_at": late_at, "revenue": 8.0},
                {
                    **template,
                    "event_at": late_at,
                    "event": "session_end",
                    "revenue": None,
                    "sess": 1,
                },
            ]
        )
    return rows


def _m3_unit_summary(rows: list[dict[str, Any]], secondary: str, messy: bool) -> pd.DataFrame:
    con = ds.duckdb_connection(rows)
    summary = ds.unit_summary_frame(con)
    con.disconnect()
    frame = pd.DataFrame(summary.to_pylist())
    if messy:
        frame[secondary] = frame["converted"]
        assert frame["pre_revenue"].isna().sum() == 2
    missing = frame.index[frame["revenue"].isna()].tolist()
    assert len(missing) >= 2
    frame["revenue"] = frame["revenue"].astype(object)
    frame.loc[missing[0], "revenue"] = float("nan")
    frame.loc[missing[1], "revenue"] = None
    return frame


def _m3_require_covariate_imputation(build: Callable[[], Bound]) -> Bound:
    from tests.warning_codes import warning_codes

    with pytest.warns(IncrementWarning) as caught:
        analysis = build()
    assert warning_codes(caught) == ["frame.validation.metric_covariate_missing_imputed"]
    return analysis


def _m3_unit_panel(
    summary: pd.DataFrame,
    design: Randomized,
    plan: AnalysisPlan,
    primary: MetricSpec,
    secondary: MetricSpec,
) -> Bound:
    columns = ["user_id", "variant", "exposure_date", "revenue", "sessions"]

    primary_method = primary.decision_method
    if primary_method is not None:
        columns.extend(covariate.name for covariate in (primary_method.covariates or ()))
    if secondary.type == "conversion":
        columns.append(secondary.name)
    panel = summary[columns].copy()
    panel["date"] = ds._EXPOSURE_AT.date()
    analysis = builders.from_frame(
        panel,
        shape="panel",
        unit="user_id",
        group="variant",
        date="date",
        design=design,
        metrics=[
            primary.model_copy(update={"window_days": 1 if primary_method is None else None}),
            secondary.model_copy(update={"window_days": 1}),
        ],
        plan=plan,
        experiment_id="exp",
        exposure_date="exposure_date",
    )
    _mark_as_of(analysis, ds._EXPOSURE_AT.date() + dt.timedelta(days=1))
    return analysis


def _m3_plan_pair(secondary: str, messy: bool) -> tuple[AnalysisPlan, AnalysisPlan, Method]:
    sequential = AnalysisPlan(
        primary="revenue",
        secondaries=(secondary,),
        inference={"kind": "asymptotic_mean", "expected_decision_sample_size": 100},
    )
    cuped = Method.cuped(
        covariates=CupedCovariate(name="pre_revenue", kind="continuous", missing="zero")
    )
    native = AnalysisPlan(
        primary=(
            ExperimentMetric(
                metric="revenue",
                decision_method=MethodSpec(
                    name=cuped.name,
                    variance_reduction="cuped",
                    conversion_inference=cuped.conversion_inference,
                    covariates=None,
                ),
            )
            if messy
            else "revenue"
        ),
        secondaries=(secondary,),
        inference=sequential.inference,
    )
    return sequential, native, cuped


def _m3_native_bound_plan(defs: Definitions, design: Randomized) -> AnalysisPlan:
    exp = defs.experiment("exp")
    assert exp is not None
    bound = bind_automatic_sequential_plan(
        exp.plan,
        [metric for metric in defs.metrics if metric.name in exp.metric_names],
        design=design,
        source_id=exp.name,
        source_mapping=native_observation_mapping(defs, exp, on_mixed_assignment="error"),
        pre_period_covariate=exp.n_pre_periods > 0,
    )
    assert bound is not None
    return bound


def _sequential_missing_zero_mean_ratio_case(
    *,
    warehouse_connection: Callable[[list[dict[str, Any]]], Any] = ds.duckdb_connection,
    dialect: str = "duckdb",
    messy: bool = False,
) -> ParityCase:
    """Sequential mean/ratio parity, or the related messy mean/conversion journey."""
    rows = _m3_messy_event_rows() if messy else ds.event_rows(n_per_arm=60)
    allocation = {"control": 0.6, "treatment": 0.4} if messy else {"control": 0.5, "treatment": 0.5}
    secondary = "purchase_rate" if messy else "rps"
    sequential_plan, native_plan, cuped = _m3_plan_pair(secondary, messy)
    defs_dict = ds.definitions_dict(plan=native_plan, allocation=allocation)
    defs_dict["dialect"] = dialect
    defs = Definitions.model_validate(defs_dict)
    design = Randomized(control_group="control", allocation=allocation)
    as_of = ds._EXPERIMENT_END - dt.timedelta(days=1)

    def build_definitions() -> Bound:
        con = warehouse_connection(rows)
        analysis = make_binding(
            con, defs, experiment="exp", plan=_m3_native_bound_plan(defs, design)
        )
        _mark_as_of(analysis, as_of)
        return _track_connection(analysis, con)

    def build_artifact() -> Bound:
        con = warehouse_connection(rows)
        native = make_binding(con, defs, experiment="exp", plan=_m3_native_bound_plan(defs, design))
        adopted = _publish_and_adopt(con, native)
        _mark_as_of(adopted, as_of)
        return adopted

    secondary_spec = (
        MetricSpec(
            name=secondary,
            type="conversion",
            missing="zero",
            preferred_direction="increase",
        )
        if messy
        else MetricSpec(
            name=secondary,
            type="ratio",
            numerator="revenue",
            denominator="sessions",
            missing="zero",
            preferred_direction="increase",
        )
    )
    revenue_spec = MetricSpec(
        name="revenue",
        type="mean",
        missing="zero",
        preferred_direction="increase",
        decision_method=cuped if messy else None,
    )
    summary_metrics = [revenue_spec, secondary_spec]

    def _summary_frame() -> pd.DataFrame:
        return _m3_unit_summary(rows, secondary, messy)

    def build_unit_summary() -> Bound:
        build = partial(
            builders.from_frame,
            _summary_frame(),
            shape="summary",
            unit="user_id",
            group="variant",
            design=design,
            metrics=summary_metrics,
            plan=sequential_plan,
            experiment_id="exp",
            exposure_date="exposure_date",
        )
        return _m3_require_covariate_imputation(build) if messy else build()

    def build_unit_panel() -> Bound:
        build = partial(
            _m3_unit_panel, _summary_frame(), design, sequential_plan, revenue_spec, secondary_spec
        )
        return _m3_require_covariate_imputation(build) if messy else build()

    def build_moments() -> Bound:
        return _export_and_replay(
            build_unit_summary(),
            [
                revenue_spec.model_copy(update={"window_days": None}),
                secondary_spec.model_copy(update={"window_days": None}),
            ],
        )

    def measure_two_looks() -> None:
        assert messy
        con = warehouse_connection(rows)

        from .query_log import enable_query_log, query_log

        query_log_enabled = enable_query_log(con)
        native = _track_connection(
            make_binding(con, defs, experiment="exp", plan=_m3_native_bound_plan(defs, design)),
            con,
        )
        from increment.errors import CodedError

        with pytest.raises(CodedError) as immature:
            workflows.capture_sequential(*native, finalized=False, as_of=dt.date(2025, 1, 10))
        assert immature.value.code == "sequential.source.invalid"
        first = workflows.capture_sequential(*native, finalized=True, as_of=dt.date(2025, 1, 10))
        with tempfile.TemporaryDirectory() as td:
            first_path = Path(td) / "first.parquet"
            first_bytes = _m3_export_and_consume_checkpoint(
                native,
                first_path,
                [
                    revenue_spec.model_copy(
                        update={
                            "window_days": None,
                            "decision_method": Method.cuped() if messy else None,
                        }
                    ),
                    secondary_spec.model_copy(update={"window_days": None}),
                ],
                design,
                first,
            )
            _m3_assert_switchback_refusal(_summary_frame(), design)
            second = workflows.capture_sequential(
                *native, finalized=True, previous=first, as_of=dt.date(2025, 1, 11)
            )
            second_path = Path(td) / "second.parquet"
            second_bytes = _m3_export_and_consume_checkpoint(
                native,
                second_path,
                [
                    revenue_spec.model_copy(
                        update={
                            "window_days": None,
                            "decision_method": Method.cuped() if messy else None,
                        }
                    ),
                    secondary_spec.model_copy(update={"window_days": None}),
                ],
                design,
                second,
            )
            assert first != second
        assert all(cell.alpha > 0 for cell in second.registration.roster)
        if query_log_enabled:
            _m3_print_measurements(query_log(con), first, second, [first_bytes, second_bytes])
        _close_parity_binding(native)

    return ParityCase(
        id="audit-sequential-messy-mean-conversion" if messy else "audit-sequential-missing-zero",
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_unit_panel": build_unit_panel,
            "from_moments": build_moments,
        },
        sequential=True,
        slow=True,
        sequential_probe=measure_two_looks if messy else None,
    )


def _sequential_composed_itt_and_uptake_case(
    *,
    metric_free: bool = False,
    exclusion_declared: bool = True,
    warehouse_connection: Callable[[list[dict[str, Any]]], Any] = ds.duckdb_connection,
    dialect: str = "duckdb",
) -> ParityCase:
    """Compare automatic uptake monitoring, with or without outcome metrics."""
    rows = ds.event_rows()
    sequential_plan = AnalysisPlan(
        primary=None if metric_free else "revenue",
        inference={"kind": "always_valid", "baseline_rate": 0.25}
        if metric_free
        else {"kind": "asymptotic_mean", "expected_decision_sample_size": 100},
        compliance=SequentialCompliancePolicy(alpha=0.05),
    )
    defs_dict = ds.definitions_dict(
        plan=sequential_plan, allocation={"control": 0.5, "treatment": 0.5}
    )
    defs_dict["dialect"] = dialect
    if metric_free:
        defs_dict["metrics"] = []
    summary_specs = [] if metric_free else [MetricSpec(name="revenue", missing="zero")]
    panel_specs = [] if metric_free else [MetricSpec(name="revenue", missing="zero", window_days=1)]
    frame_design = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="converted", window_days=1),
        exclusion_restriction=ExclusionRestriction(
            justification="the in-window purchase mediates the revenue effect"
        )
        if exclusion_declared
        else None,
        allocation={"control": 0.5, "treatment": 0.5},
    )
    # The warehouse has no "converted" fact (a frame column: in-window purchase
    # revenue > 0). In-window "purchase" occurrence is the same boolean here:
    # every in-window purchase has positive revenue, and dataset.py's
    # freshness-padding purchase falls outside window_days=1.
    native_design = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="purchase", window_days=1),
        exclusion_restriction=ExclusionRestriction(
            justification="the in-window purchase mediates the revenue effect"
        )
        if exclusion_declared
        else None,
        allocation={"control": 0.5, "treatment": 0.5},
    )
    defs_dict["experiments"][0]["design"] = {
        "mechanism": "encouragement",
        "uptake": {"fact": "purchase", "window_days": 1},
        "exclusion_restriction": {
            "justification": "the in-window purchase mediates the revenue effect"
        },
    }
    if not exclusion_declared:
        del defs_dict["experiments"][0]["design"]["exclusion_restriction"]
    defs = Definitions.model_validate(defs_dict)
    exp = defs.experiment("exp")
    assert exp is not None
    as_of = ds._EXPOSURE_AT.date() + dt.timedelta(days=1)

    def _native_bound_plan() -> AnalysisPlan:
        assert exp is not None
        bound = bind_automatic_sequential_plan(
            exp.plan,
            [m for m in defs.metrics if m.name in exp.metric_names],
            design=native_design,
            source_id=exp.name,
            source_mapping=native_observation_mapping(defs, exp, on_mixed_assignment="error"),
            pre_period_covariate=exp.n_pre_periods > 0,
        )
        assert bound is not None
        return bound

    def build_definitions() -> Bound:
        con = warehouse_connection(rows)
        analysis = make_binding(con, defs, experiment="exp", plan=_native_bound_plan())
        _mark_as_of(analysis, as_of)  # consumed by the runner's capture_sequential call
        return _track_connection(analysis, con)

    def build_artifact() -> Bound:
        con = warehouse_connection(rows)
        native = make_binding(con, defs, experiment="exp", plan=_native_bound_plan())
        adopted = _publish_and_adopt(con, native)
        _mark_as_of(adopted, as_of)
        return adopted

    def build_unit_summary() -> Bound:
        con = ds.duckdb_connection(rows)
        summary = ds.unit_summary_frame(con)
        con.disconnect()  # `summary` is already materialized; nothing below needs `con` alive
        return builders.from_frame(
            summary,
            shape="summary",
            unit="user_id",
            group="variant",
            design=frame_design,
            metrics=summary_specs,
            uptake="converted",
            plan=sequential_plan,
            experiment_id="exp",
            exposure_date="exposure_date",
        )

    def build_unit_panel() -> Bound:
        con = ds.duckdb_connection(rows)
        panel = ds.sequential_unit_panel_frame(con)
        con.disconnect()  # `panel` is already materialized; nothing below needs `con` alive
        panel["uptake"] = (panel["revenue"] > 0).astype(int)
        analysis = builders.from_frame(
            panel,
            shape="panel",
            unit="user_id",
            group="variant",
            date="date",
            design=frame_design,
            metrics=panel_specs,
            plan=sequential_plan,
            experiment_id="exp",
            exposure_date="exposure_date",
            uptake="uptake",
        )
        _mark_as_of(analysis, as_of)  # matches _EXPOSURE_AT's day + window_days=1
        return analysis

    def build_moments() -> Bound:
        summary = build_unit_summary()
        workflows.capture_sequential(*summary, finalized=True)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "moments.parquet"
            workflows.export_moments(*summary, path)
            replay_rows = pq.read_table(path).to_pylist()
        replayed = builders.from_moments(replay_rows, metrics=summary_specs, design=frame_design)
        summary[1].close()
        return replayed

    return ParityCase(
        id="sequential_encouragement_optional_exclusion"
        if not exclusion_declared
        else "audit-compliance-only-sequential-empty-catalog"
        if metric_free
        else "sequential_composed_itt_and_uptake",
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_unit_panel": build_unit_panel,
            "from_moments": build_moments,
        },
        estimands=("compliance",) if metric_free else ("itt", "compliance"),
        sequential=True,
        source_probe=_assert_missing_exclusion_precedes_data
        if not exclusion_declared
        else None,  # Exports/replays moments and captures a finalized sequential
        # checkpoint on every constructor -- see _fixed_horizon_case's
        # slow=True for why.
        slow=True,
    )


def _retained_catalog_probes() -> tuple[Callable[[str, Bound], None], Callable[[], None]]:
    """The per-constructor probe and the cross-constructor agreement check for
    `_sequential_unbounded_retention_catalog_case`."""
    checkpoints: dict[str, list[tuple[Any, ...]]] = {}

    def probe_retained_catalog(constructor: str, bound: Bound) -> None:
        from tests.capability_consumers_auxiliary import assert_refusal, assert_support

        # An empty catalog would make the exemption vacuous, so the retained
        # catalog is asserted, then the compliance-only checkpoint recorded.
        assert [m.name for m in workflows.metrics(*bound)] == ["returned"], constructor
        checkpoint_rows = read(bound, "asof_lift", estimands=("compliance",), completed=True)
        assert_support(
            "retained_retention_checkpoint_reads",
            f"{constructor}_compliance_asof_supported",
            checkpoint_rows,
        )
        # `prefix_id` depends on reveal order, so compare the evidence itself.
        checkpoints[constructor] = []
        for row in checkpoint_rows:
            assert row.sequential_result is not None
            checkpoints[constructor].append(
                (
                    row.metric,
                    row.group_id,
                    row.estimand,
                    row.ds,
                    row.lift.model_dump() if row.lift is not None else None,
                    row.sequential_result.log_e,
                    row.sequential_result.decision_alpha,
                )
            )
        assert len(checkpoints[constructor]) == 1, constructor
        for completed in (False, True):
            with pytest.raises(CodedError) as refused:
                read(bound, "asof_lift", estimands=("itt",), completed=completed)
            assert_refusal(
                "retained_retention_checkpoint_reads",
                f"{constructor}_itt_asof_refused",
                refused.value,
                stage="read",
            )
        with pytest.raises(CodedError) as itt_run_refused:
            read(bound, estimands=("itt",))
        assert_refusal(
            "retained_retention_checkpoint_reads",
            f"{constructor}_itt_run_refused",
            itt_run_refused.value,
            stage="read",
        )

    def assert_checkpoints_agree() -> None:
        from .comparison import nested_close

        assert set(checkpoints) == {"from_definitions", "from_unit_day_artifact", "from_moments"}
        for constructor, observed in checkpoints.items():
            assert nested_close(checkpoints["from_definitions"], observed), constructor

    return probe_retained_catalog, assert_checkpoints_agree


def _sequential_unbounded_retention_catalog_case() -> ParityCase:
    """A registered compliance-only checkpoint that keeps an unbounded retention
    metric in its outcome catalog.

    The checkpoint reads uptake and never that outcome, so the catalog must
    survive each ingress unchanged; the empty-catalog case above says nothing
    about a nonempty one. An automatic registration monitors every catalog
    metric and cannot reveal an unbounded band, so the uptake-only registration
    is declared explicitly over the full catalog, in the definitions an
    artifact adopts. `from_unit_summary` cannot declare a retention metric and
    `from_unit_panel` refuses one under an Encouragement design at construction,
    so neither carries the catalog; `from_moments` replays the definitions
    export with the metric kept in `metrics=`. Outcome-consuming requests keep
    refusing the retention metric on every path that carries it.
    """
    from increment.semantics.sequential import SequentialRegistration
    from increment.sequential_source import sequential_definition_id

    # Extra treatment-arm uptake gives the compliance checkpoint a nonzero effect.
    rows = ds.event_rows() + _extra_treatment_purchases(11)
    returned = MetricSpec(name="returned", type="retention", threshold_days=1)
    plan = AnalysisPlan(
        primary=None,
        secondaries=["returned"],
        inference={"kind": "always_valid", "baseline_rate": 0.25},
        compliance=SequentialCompliancePolicy(alpha=0.05),
    )
    justification = "the in-window purchase mediates the revenue effect"
    defs_dict = ds.definitions_dict(plan=plan, allocation={"control": 0.5, "treatment": 0.5})
    defs_dict["metrics"] = [
        {
            "type": "retention",
            "name": "returned",
            "entity": "user_id",
            "fact": "purchase",
            "threshold_days": 1,
            "preferred_direction": "increase",
        }
    ]
    defs_dict["experiments"][0]["design"] = {
        "mechanism": "encouragement",
        "uptake": {"fact": "purchase", "window_days": 1},
        "exclusion_restriction": {"justification": justification},
    }
    declared = Definitions.model_validate(defs_dict)
    exp = declared.experiment("exp")
    assert exp is not None
    exclusion = ExclusionRestriction(justification=justification)
    native_design = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="purchase", window_days=1),
        exclusion_restriction=exclusion,
        allocation={"control": 0.5, "treatment": 0.5},
    )
    frame_design = native_design.model_copy(
        update={"uptake": UptakeSpec(fact="converted", window_days=1)}
    )
    mapping = native_observation_mapping(declared, exp, on_mixed_assignment="error")
    automatic = bind_automatic_sequential_plan(
        exp.plan.model_copy(update={"secondaries": ()}),
        [],
        design=native_design,
        source_id=exp.name,
        source_mapping=mapping,
        pre_period_covariate=exp.n_pre_periods > 0,
    )
    assert automatic is not None and automatic.inference.registration is not None  # ty: ignore[unresolved-attribute]
    registration = SequentialRegistration.model_validate(
        {
            **automatic.inference.registration.model_dump(),  # ty: ignore[unresolved-attribute]
            "definitions_id": sequential_definition_id(
                list(declared.metrics), native_design, source_mapping=mapping
            ),
        }
    )
    registered = exp.plan.model_copy(
        update={"inference": InferenceSpec(kind="always_valid", registration=registration)}
    )
    defs = declared.model_copy(
        update={"experiments": (exp.model_copy(update={"plan": registered}),)}
    )
    as_of = ds._EXPOSURE_AT.date() + dt.timedelta(days=1)

    def build_definitions() -> Bound:
        con = ds.duckdb_connection(rows)
        analysis = make_binding(con, defs, experiment="exp", plan=registered)
        _mark_as_of(analysis, as_of)
        return _track_connection(analysis, con)

    def build_artifact() -> Bound:
        con = ds.duckdb_connection(rows)
        adopted = _publish_and_adopt(
            con, make_binding(con, defs, experiment="exp", plan=registered)
        )
        _mark_as_of(adopted, as_of)
        return adopted

    def build_unit_summary() -> Bound:
        con = ds.duckdb_connection(rows)
        summary = ds.unit_summary_frame(con)
        con.disconnect()
        return builders.from_frame(
            summary,
            shape="summary",
            unit="user_id",
            group="variant",
            design=frame_design,
            metrics=[returned],
            uptake="converted",
            plan=plan,
            experiment_id="exp",
            exposure_date="exposure_date",
        )

    def build_unit_panel() -> Bound:
        con = ds.duckdb_connection(rows)
        panel = ds.sequential_unit_panel_frame(con)
        con.disconnect()
        panel["uptake"] = (panel["revenue"] > 0).astype(int)
        return builders.from_frame(
            panel,
            shape="panel",
            unit="user_id",
            group="variant",
            date="date",
            design=frame_design,
            metrics=[returned],
            plan=plan,
            experiment_id="exp",
            exposure_date="exposure_date",
            uptake="uptake",
        )

    def build_moments() -> Bound:
        source = build_definitions()
        try:
            workflows.capture_sequential(*source, finalized=True, as_of=as_of)
            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / "moments.parquet"
                workflows.export_moments(*source, path)
                replay_rows = pq.read_table(path).to_pylist()
            return builders.from_moments(replay_rows, metrics=[returned], design=native_design)
        finally:
            _close_parity_binding(source)

    probe_retained_catalog, assert_checkpoints_agree = _retained_catalog_probes()

    return ParityCase(
        id="audit-compliance-only-sequential-unbounded-retention-catalog",
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_unit_panel": build_unit_panel,
            "from_moments": build_moments,
        },
        estimands=("compliance",),
        sequential=True,
        source_probe=probe_retained_catalog,
        sequential_probe=assert_checkpoints_agree,
        slow=True,
    )


def _extra_treatment_purchases(n: int) -> list[dict[str, Any]]:
    """`n` additional in-window purchase events for treatment units
    `event_rows` otherwise leaves as genuine non-purchasers (`i % 3 == 0`)
    -- the only way to give a real, non-trivial treatment effect to
    `_sequential_composed_family_ebh_case`'s e-BH family without touching
    the shared `event_rows` every other parity case also reads."""
    candidates = [i for i in range(ds._N_PER_ARM) if i % 3 == 0]
    assert n <= len(candidates)
    return [
        ds._row(
            f"t{i}",
            ds._PURCHASE_AT,
            "purchase",
            store_id=ds.store_for(i),
            revenue=5.0 + 1 + (i % 5),
        )
        for i in candidates[:n]
    ]


def _sequential_composed_family_ebh_case() -> ParityCase:
    """The same composed ITT + Bernoulli-uptake compliance registration as
    `_sequential_composed_itt_and_uptake_case`, but with two genuinely
    in-family secondaries (`purchase_rate`, `rps`) declared on the plan
    (`secondaries=`/`q=`) and `SequentialCompliancePolicy(family=True)`, so
    the compliance cell joins the SAME e-BH family as the secondaries
    (`sequential_family_size`) and `select_sequential_family` actually
    runs -- `_sequential_composed_itt_and_uptake_case`'s
    `SequentialCompliancePolicy` defaults `family=False`, so that case
    never exercises e-BH selection at all, the gap `docs/reference/capabilities-by-entry-point.md`
    and `docs/guides/encouragement.md` both claim is covered ("e-BH
    selected" across five constructors). `_extra_treatment_purchases(11)`
    converts 11 of the treatment arm's genuine non-purchasers into
    purchasers, a real (not tolerance-tuned) effect that gives this family
    exactly one selected member at every constructor: confirmed live,
    `rps` discovers (`log_e` ~4.26, reinverted `decision_alpha` 0.0267 --
    below the 0.05 nominal cap, since `family_threshold = q*1/3 < 0.05`),
    while `purchase_rate` (`log_e` ~1.39) and the uptake compliance cell
    (`log_e` ~-1.25) both stay unselected. A path that selected a
    different member, selected none, or reinverted at a different alpha
    would fail this case where it used to pass trivially at R=0. Reuses
    `dataset.sequential_unit_panel_frame`'s `sessions` column (added
    alongside `revenue` for exactly this ratio secondary) for `rps`'s
    per-day denominator on `from_unit_panel`. Every constructor agrees,
    including every family-selection field the runner compares
    (`discovery`, `family_q`, `family_threshold`, `family_guarantee`,
    `family_nominal_alpha`) on every row -- primary, both secondaries, and
    the uptake cell. from_switchback_panel has no sequential construction
    at all (the same permanent SOURCE limitation the other two sequential
    cases already waive).
    """
    rows = ds.event_rows() + _extra_treatment_purchases(11)
    sequential_plan = AnalysisPlan(
        primary="revenue",
        secondaries=["purchase_rate", "rps"],
        q=0.08,
        inference={"kind": "asymptotic_mean", "expected_decision_sample_size": 100},
        compliance=SequentialCompliancePolicy(alpha=0.05, family=True),
    )
    defs_dict = ds.definitions_dict(
        plan=sequential_plan, allocation={"control": 0.5, "treatment": 0.5}
    )
    frame_design = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="converted", window_days=1),
        exclusion_restriction=ExclusionRestriction(
            justification="the in-window purchase mediates the revenue effect"
        ),
        allocation={"control": 0.5, "treatment": 0.5},
    )
    # Same warehouse/dataframe uptake-fact substitution as
    # `_sequential_composed_itt_and_uptake_case`: "converted" is a
    # dataframe-only derived column, "purchase" is the identical
    # warehouse-native signal (see that case's own comment).
    native_design = Encouragement(
        control_group="control",
        uptake=UptakeSpec(fact="purchase", window_days=1),
        exclusion_restriction=ExclusionRestriction(
            justification="the in-window purchase mediates the revenue effect"
        ),
        allocation={"control": 0.5, "treatment": 0.5},
    )
    defs_dict["experiments"][0]["design"] = {
        "mechanism": "encouragement",
        "uptake": {"fact": "purchase", "window_days": 1},
        "exclusion_restriction": {
            "justification": "the in-window purchase mediates the revenue effect"
        },
    }
    defs = Definitions.model_validate(defs_dict)
    exp = defs.experiment("exp")
    assert exp is not None
    as_of = ds._EXPOSURE_AT.date() + dt.timedelta(days=1)

    def _native_bound_plan() -> AnalysisPlan:
        assert exp is not None
        bound = bind_automatic_sequential_plan(
            exp.plan,
            [m for m in defs.metrics if m.name in exp.metric_names],
            design=native_design,
            source_id=exp.name,
            source_mapping=native_observation_mapping(defs, exp, on_mixed_assignment="error"),
            pre_period_covariate=exp.n_pre_periods > 0,
        )
        assert bound is not None
        return bound

    def build_definitions() -> Bound:
        con = ds.duckdb_connection(rows)
        analysis = make_binding(con, defs, experiment="exp", plan=_native_bound_plan())
        _mark_as_of(analysis, as_of)  # consumed by the runner's capture_sequential call
        return _track_connection(analysis, con)

    def build_artifact() -> Bound:
        con = ds.duckdb_connection(rows)
        native = make_binding(con, defs, experiment="exp", plan=_native_bound_plan())
        adopted = _publish_and_adopt(con, native)
        _mark_as_of(adopted, as_of)
        return adopted

    summary_metrics = [
        MetricSpec(name="revenue", type="mean", missing="zero"),
        MetricSpec(
            name="purchase_rate", type="conversion", value_column="converted", missing="zero"
        ),
        MetricSpec(
            name="rps", type="ratio", numerator="revenue", denominator="sessions", missing="zero"
        ),
    ]

    def build_unit_summary() -> Bound:
        con = ds.duckdb_connection(rows)
        summary = ds.unit_summary_frame(con)
        con.disconnect()  # `summary` is already materialized; nothing below needs `con` alive
        return builders.from_frame(
            summary,
            shape="summary",
            unit="user_id",
            group="variant",
            design=frame_design,
            metrics=summary_metrics,
            uptake="converted",
            plan=sequential_plan,
            experiment_id="exp",
            exposure_date="exposure_date",
        )

    def build_unit_panel() -> Bound:
        con = ds.duckdb_connection(rows)
        panel = ds.sequential_unit_panel_frame(con)
        con.disconnect()  # `panel` is already materialized; nothing below needs `con` alive
        panel["uptake"] = (panel["revenue"] > 0).astype(int)
        panel["purchase_rate"] = (panel["revenue"] > 0).astype(int)
        analysis = builders.from_frame(
            panel,
            shape="panel",
            unit="user_id",
            group="variant",
            date="date",
            design=frame_design,
            metrics=[
                MetricSpec(name="revenue", type="mean", missing="zero", window_days=1),
                MetricSpec(name="purchase_rate", type="conversion", missing="zero", window_days=1),
                MetricSpec(
                    name="rps",
                    type="ratio",
                    numerator="revenue",
                    denominator="sessions",
                    missing="zero",
                    window_days=1,
                ),
            ],
            plan=sequential_plan,
            experiment_id="exp",
            exposure_date="exposure_date",
            uptake="uptake",
        )
        _mark_as_of(analysis, as_of)  # matches _EXPOSURE_AT's day + window_days=1
        return analysis

    def build_moments() -> Bound:
        summary = build_unit_summary()
        workflows.capture_sequential(*summary, finalized=True)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "moments.parquet"
            workflows.export_moments(*summary, path)
            replay_rows = pq.read_table(path).to_pylist()
        replayed = builders.from_moments(
            replay_rows,
            metrics=[
                MetricSpec(name="revenue", type="mean"),
                MetricSpec(name="purchase_rate", type="conversion"),
                MetricSpec(name="rps", type="ratio", numerator="revenue", denominator="sessions"),
            ],
            design=frame_design,
        )
        summary[1].close()
        return replayed

    return ParityCase(
        id="sequential_composed_family_ebh",
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_unit_panel": build_unit_panel,
            "from_moments": build_moments,
        },
        estimands=("itt", "compliance"),
        sequential=True,
        require_selection=True,  # Exports/replays moments and captures a finalized sequential
        # checkpoint on every constructor -- see _fixed_horizon_case's
        # slow=True for why.
        slow=True,
    )


_SEGMENTED_BREAKOUT_STORES = ("s0", "s1", "s2")


def _segmented_roster(
    metric: str, base_alpha: Fraction, stores: tuple[str, ...] = _SEGMENTED_BREAKOUT_STORES
) -> tuple[SequentialCell, ...]:
    """A registered per-segment roster at a fair share of the automatic
    registration's own per-cell allocation -- `validate_breakout_registration`
    refuses a cell whose alpha exceeds `alpha_by_metric / divisor`
    (`sequential_source.py`), `divisor` being the segment count for a
    Bonferroni family."""
    alpha = base_alpha / len(stores)
    return tuple(
        SequentialCell(
            metric=metric, group_id="treatment", family=True, alpha=alpha, segment=(("store", s),)
        )
        for s in stores
    )


def _segmented_plan_from(
    metric: str,
    kind: Literal["always_valid", "asymptotic_mean"],
    base_reg: Any,
    stores: tuple[str, ...] = _SEGMENTED_BREAKOUT_STORES,
) -> AnalysisPlan:
    """A per-segment roster derived from an existing automatic registration's
    own per-cell allocation -- shared by every builder in
    `_registered_segmented_breakout_case` that needs to turn an automatic
    registration into a segmented one."""
    assert base_reg is not None
    roster = _segmented_roster(metric, base_reg.roster[0].alpha, stores)
    return AnalysisPlan(
        primary=metric,
        inference=InferenceSpec(
            kind=kind, registration=base_reg.model_copy(update={"roster": roster})
        ),
    )


_SEGMENTED_BREAKOUT_BOOST_N_PER_ARM = 150
_SEGMENTED_BREAKOUT_BOOST_STORE = "s0"


def _segmented_breakout_boost_rows(
    kind: Literal["always_valid", "asymptotic_mean"], n_per_arm: int, store: str
) -> list[dict[str, Any]]:
    """Extra treatment-arm purchase events confined to one breakout segment
    -- gives `_registered_segmented_breakout_case`'s registered family a
    real, non-trivial selected member in `store` while every other segment
    stays at `event_rows`'s built-in zero true effect (`purchase_rate`'s
    in-window-purchase cohort and `revenue`'s treatment bump are otherwise
    identical across segments). Discrete (`purchase_rate`) converts every
    genuine non-purchaser (`i % 3 == 0`) in the segment into a purchaser --
    confirmed live, this alone crosses the registered e-BH family's
    selection threshold (`log_e` ~10.7 at `store`'s full 20-candidate
    segment, comfortably above the `m/(q*R)` cutoff) while the other two
    segments stay unselected at their fixed per-cell alpha. Continuous
    (`revenue`) adds one flat bonus purchase to every unit in the segment
    -- confirmed live, this alone crosses Bonferroni's fixed per-cell
    threshold there (`log_e` ~21) while the other two segments stay
    unselected.
    """
    candidates = [i for i in range(n_per_arm) if ds.store_for(i) == store]
    if kind == "always_valid":
        return [
            ds._row(f"t{i}", ds._PURCHASE_AT, "purchase", store_id=store, revenue=5.0 + 1 + (i % 5))
            for i in candidates
            if i % 3 == 0
        ]
    return [
        ds._row(f"t{i}", ds._PURCHASE_AT, "purchase", store_id=store, revenue=5.0)
        for i in candidates
    ]


def _unit_summary_from_rows(rows: list[dict[str, Any]]):
    con = ds.duckdb_connection(rows)
    try:
        return ds.unit_summary_frame(con)
    finally:
        con.disconnect()


# The three store segments relabelled as a nullable Boolean dimension: the
# canonical strings are the oracle labels a typed Boolean/null column must reach.
_BOOLEAN_SEGMENT_LABEL = {"s0": "true", "s1": "false", "s2": "__null__"}
_BOOLEAN_SEGMENT_VALUE = {"true": True, "false": False, "__null__": None}
_BOOLEAN_SEGMENT_STORES = tuple(_BOOLEAN_SEGMENT_LABEL.values())
# Warehouse values of the same segments: a genuine BOOLEAN column, a missing value is NULL.
_BOOLEAN_STORE_VALUE = {"s0": True, "s1": False, "s2": None}


def _typed_boolean_store(frame: Any, kind: Literal["pandas", "polars", "arrow"]) -> Any:
    """*frame* (pandas or Arrow, ``store`` holding canonical labels) with ``store``
    rebuilt as the nullable Boolean column those labels name, in *kind*'s dtype."""
    import pyarrow as pa

    if isinstance(frame, pd.DataFrame):
        labels = frame["store"].tolist()
        base = frame.drop(columns="store")
    else:
        labels = frame["store"].to_pylist()
        base = frame.to_pandas().drop(columns="store")
    values = [_BOOLEAN_SEGMENT_VALUE[label] for label in labels]
    if kind == "pandas":
        return base.assign(store=pd.array(values, dtype="boolean"))
    if kind == "polars":
        import polars as pl

        return pl.from_pandas(base).with_columns(pl.Series("store", values, dtype=pl.Boolean))
    return pa.Table.from_pandas(base, preserve_index=False).append_column(
        "store", pa.array(values, pa.bool_())
    )


def _relabel_summary_store(table: Any, typed: Literal["pandas", "polars", "arrow"] | None) -> Any:
    """The summary table with ``store`` relabelled ``true``/``false``/``__null__``
    (canonical strings), or as the nullable Boolean column those labels name."""
    import pyarrow as pa

    labels = [_BOOLEAN_SEGMENT_LABEL[s] for s in table["store"].to_pylist()]
    relabelled = table.set_column(table.schema.get_field_index("store"), "store", pa.array(labels))
    return relabelled if typed is None else _typed_boolean_store(relabelled, typed)


def _segmented_panel(
    rows: list[dict[str, Any]], store_by_unit: dict[str, str], metric: str, boolean: bool
) -> pd.DataFrame:
    panel = ds.sequential_unit_panel_frame(ds.duckdb_connection(rows))
    panel["store"] = panel["user_id"].map(store_by_unit)
    if metric == "purchase_rate":
        panel["purchase_rate"] = (panel["revenue"] > 0).astype(int)
    if boolean:
        panel["store"] = panel["store"].map(_BOOLEAN_SEGMENT_LABEL)
        panel = _typed_boolean_store(panel, "pandas")
    return panel


def _assert_typed_summaries_match_oracle(
    plan: AnalysisPlan,
    summary_frame: Callable[..., Any],
    summary_analysis: Callable[[Any, AnalysisPlan], Bound],
) -> None:
    """Typed Boolean/null summaries in every dataframe dtype retain the
    canonical-string oracle's state and read out its rows exactly."""
    oracle = summary_analysis(summary_frame(), plan)
    try:
        expected = workflows.capture_sequential(*oracle, finalized=True)
        expected_rows = [row.model_dump() for row in read(oracle, "breakout")]
        for typed in ("pandas", "polars", "arrow"):
            candidate = summary_analysis(summary_frame(typed), plan)
            try:
                assert workflows.capture_sequential(*candidate, finalized=True) == expected
                assert [row.model_dump() for row in read(candidate, "breakout")] == expected_rows
            finally:
                candidate[1].close()
    finally:
        oracle[1].close()


def _registered_segmented_breakout_case(
    *,
    id: str,
    metric: str,
    spec_summary: MetricSpec,
    spec_panel: MetricSpec,
    kind: Literal["always_valid", "asymptotic_mean"],
    automatic: bool = False,
    warehouse_connection: Callable[[list[dict[str, Any]]], Any] = ds.duckdb_connection,
    dialect: str = "duckdb",
    boolean_segments: bool = False,
) -> ParityCase:
    """A registered (explicit, not automatic) segmented sequential family:
    `SequentialRegistration.roster` names one segment cell per `store`
    value, so `select_sequential_family`/`validate_breakout_registration`
    treat this as the "registered segmented sequential" route
    `docs/reference/capabilities-by-entry-point.md` describes -- discrete (`kind="always_valid"`,
    Bernoulli law) registers `correction="bh"`; continuous
    (`kind="asymptotic_mean"`, scalar-mean law) registers
    `correction="bonferroni"` -- both derived automatically by
    `plan._compile_view_policy` from `kind`, not declared on the plan.

    Supported and matching on `from_unit_summary` and `from_unit_panel`,
    the two constructors whose sources can attach a caller-built
    `SequentialRegistration` at all. `from_definitions` IS given the same
    segmented registration (derived from its own automatic native-bound
    plan, the same way `from_unit_summary`'s is derived): confirmed live,
    `validate_relational_capture` (`increment/query/sequential_capture.py`,
    shared by `native_source.py` and `artifact_reader.py`) refuses that
    segmented roster at `capture_sequential` (`sequential.route.unsupported`,
    "relational segment capture needs a registered immutable property
    relation; use finalized joint records or frame segments"). Separately,
    `from_unit_day_artifact`'s adoption always re-derives its own
    automatic (unsegmented) registration from the experiment's declared
    plan (`artifact_context`), so a caller-built segmented registration
    can never reach it in the first place -- confirmed live with the
    automatic plan alone, `run_breakout` refuses
    `sequential.route.unsupported` ("a breakout readout requires one
    registered segment dimension") for that reason: an automatic
    registration carries no segment cells. `from_moments` IS given a
    replay of the same segmented `from_unit_summary` checkpoint (export
    survives the segmented roster; confirmed live, the replayed roster
    still names all three `store` cells), but `MomentsSource` declares no
    breakout catalog at all, so `run_breakout` refuses
    `evidence.breakout_unavailable`, confirmed live.
    `from_switchback_panel` has no sequential construction at all, the
    same permanent SOURCE limitation every other sequential case here
    waives.

    `_segmented_breakout_boost_rows` gives segment `s0` a real treatment
    effect the other two segments do not have, so this family selects
    exactly one of its three members (see that function's docstring for
    the confirmed live evidence) -- `s0` discovers, `s1`/`s2` stay
    unselected at their fixed per-cell alpha. A path that selected a
    different segment, selected none, or selected all three would fail
    this case where it used to pass trivially at R=0.

    ``automatic=True`` declares the same family through the plan's predeclared
    ``InferenceSpec.segments`` (``store`` and its three levels) instead of a
    caller-built roster: every constructor binds the segmented registration
    itself, and the same source refusals apply for the same reasons.
    """
    stores = _BOOLEAN_SEGMENT_STORES if boolean_segments else _SEGMENTED_BREAKOUT_STORES
    rows = ds.event_rows(
        n_per_arm=_SEGMENTED_BREAKOUT_BOOST_N_PER_ARM
    ) + _segmented_breakout_boost_rows(
        kind, _SEGMENTED_BREAKOUT_BOOST_N_PER_ARM, _SEGMENTED_BREAKOUT_BOOST_STORE
    )
    design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
    inference: dict[str, Any] = (
        {"kind": kind}
        if kind == "always_valid"
        else {"kind": kind, "expected_decision_sample_size": 100}
    )
    if automatic:
        inference["segments"] = {"store": stores}
    automatic_plan = AnalysisPlan(primary=metric, inference=inference)
    defs_dict = ds.definitions_dict(
        plan=automatic_plan, breakout=True, allocation={"control": 0.5, "treatment": 0.5}
    )
    defs_dict["dialect"] = dialect
    defs = Definitions.model_validate(defs_dict)
    exp = defs.experiment("exp")
    assert exp is not None
    as_of = ds._EXPERIMENT_END - dt.timedelta(days=1)
    panel_as_of = ds._EXPOSURE_AT.date() + dt.timedelta(days=1)

    def _native_bound_plan() -> AnalysisPlan:
        return _automatic_bound_plan(defs, exp, design)

    def _summary_frame(typed: Literal["pandas", "polars", "arrow"] | None = None) -> Any:
        table = _unit_summary_from_rows(rows)
        return _relabel_summary_store(table, typed) if boolean_segments else table

    def _summary_analysis(frame: Any, plan: AnalysisPlan) -> Bound:
        return builders.from_frame(
            frame,
            shape="summary",
            unit="user_id",
            group="variant",
            design=design,
            metrics=[spec_summary],
            plan=plan,
            experiment_id="exp",
            exposure_date="exposure_date",
        )

    def build_definitions() -> Bound:
        # Segmented registration, derived from this source's own automatic
        # native-bound plan (or bound from the predeclared family) -- see
        # docstring: a relational source refuses this roster outright at
        # capture_sequential.
        con = warehouse_connection(rows)
        bound = _native_bound_plan()
        if not automatic:
            base_reg = bound.inference.registration  # ty: ignore[unresolved-attribute]
            bound = _segmented_plan_from(metric, kind, base_reg, stores)
        analysis = make_binding(con, defs, experiment="exp", plan=bound)
        _mark_as_of(analysis, as_of)
        return _track_connection(analysis, con)

    def build_artifact() -> Bound:
        con = warehouse_connection(rows)
        native = make_binding(con, defs, experiment="exp", plan=_native_bound_plan())
        adopted = _publish_and_adopt(con, native)
        _mark_as_of(adopted, as_of)
        return adopted

    def _segmented_summary_plan() -> AnalysisPlan:
        if automatic:
            return automatic_plan
        summary = _unit_summary_from_rows(rows)
        base = builders.from_frame(
            summary,
            shape="summary",
            unit="user_id",
            group="variant",
            design=design,
            metrics=[spec_summary],
            plan=automatic_plan,
            experiment_id="exp",
            exposure_date="exposure_date",
        )
        base_reg = workflows.capture_sequential(*base, finalized=True).registration
        base[1].close()
        return _segmented_plan_from(metric, kind, base_reg, stores)

    def build_unit_summary() -> Bound:
        return _summary_analysis(_summary_frame(), _segmented_summary_plan())

    def build_unit_panel() -> Bound:
        summary = _unit_summary_from_rows(rows)
        store_by_unit = {r["user_id"]: r["store"] for r in summary.to_pylist()}
        panel = _segmented_panel(rows, store_by_unit, metric, boolean_segments)
        segmented_plan = automatic_plan
        if not automatic:
            base = builders.from_frame(
                panel,
                shape="panel",
                unit="user_id",
                group="variant",
                date="date",
                design=design,
                metrics=[spec_panel],
                plan=automatic_plan,
                experiment_id="exp",
                exposure_date="exposure_date",
            )
            base_reg = workflows.capture_sequential(
                *base, finalized=True, as_of=panel_as_of
            ).registration
            base[1].close()
            segmented_plan = _segmented_plan_from(metric, kind, base_reg, stores)
        analysis = builders.from_frame(
            panel,
            shape="panel",
            unit="user_id",
            group="variant",
            date="date",
            design=design,
            metrics=[spec_panel],
            plan=segmented_plan,
            experiment_id="exp",
            exposure_date="exposure_date",
        )
        _mark_as_of(analysis, panel_as_of)
        return analysis

    def build_moments() -> Bound:
        # The exported segmented registration keeps the roster, so replayed
        # moments reach run_breakout and refuse there: MomentsSource declares no
        # breakout catalog.
        base = build_unit_summary()
        workflows.capture_sequential(*base, finalized=True)
        return _export_and_replay(base, [MetricSpec(name=metric, type=spec_summary.type)])

    def typed_summary_probe() -> None:
        _assert_typed_summaries_match_oracle(
            _segmented_summary_plan(), _summary_frame, _summary_analysis
        )

    return ParityCase(
        id=id,
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_unit_panel": build_unit_panel,
            "from_moments": build_moments,
        },
        breakout_dimension="store",
        sequential=True,
        sequential_probe=typed_summary_probe
        if boolean_segments
        else None,  # Captures a finalized sequential checkpoint twice (once to derive
        # the automatic registration, once segmented) on the dataframe
        # paths, and publishes/adopts a unit-day artifact plus exports/
        # replays moments -- see _fixed_horizon_case's slow=True for why.
        slow=True,
        require_selection=True,
    )


def _sequential_registered_breakout_discrete_case() -> ParityCase:
    return _registered_segmented_breakout_case(
        id="sequential_registered_breakout_discrete_bh",
        metric="purchase_rate",
        spec_summary=MetricSpec(name="purchase_rate", type="conversion", value_column="converted"),
        spec_panel=MetricSpec(name="purchase_rate", type="conversion", window_days=1),
        kind="always_valid",
    )


def _sequential_registered_breakout_continuous_case() -> ParityCase:
    return _registered_segmented_breakout_case(
        id="sequential_registered_breakout_continuous_bonferroni",
        metric="revenue",
        spec_summary=MetricSpec(name="revenue", type="mean", missing="zero"),
        spec_panel=MetricSpec(name="revenue", type="mean", missing="zero", window_days=1),
        kind="asymptotic_mean",
    )


def _sequential_automatic_breakout_discrete_case(
    *,
    warehouse_connection: Callable[[list[dict[str, Any]]], Any] = ds.duckdb_connection,
    dialect: str = "duckdb",
) -> ParityCase:
    """`_sequential_registered_breakout_discrete_case` with the family predeclared
    on the plan (`InferenceSpec.segments`) instead of a caller-built roster; the
    warehouse constructors keep their relational segment-capture refusal."""
    return _registered_segmented_breakout_case(
        id="sequential_automatic_breakout_discrete_bh",
        metric="purchase_rate",
        spec_summary=MetricSpec(name="purchase_rate", type="conversion", value_column="converted"),
        spec_panel=MetricSpec(name="purchase_rate", type="conversion", window_days=1),
        kind="always_valid",
        automatic=True,
        warehouse_connection=warehouse_connection,
        dialect=dialect,
    )


def _sequential_automatic_breakout_continuous_case(
    *,
    warehouse_connection: Callable[[list[dict[str, Any]]], Any] = ds.duckdb_connection,
    dialect: str = "duckdb",
) -> ParityCase:
    """`_sequential_registered_breakout_continuous_case` with the family predeclared
    on the plan; the asymptotic family keeps its fixed-roster Bonferroni
    construction and the warehouse constructors their segment-capture refusal."""
    return _registered_segmented_breakout_case(
        id="sequential_automatic_breakout_continuous_bonferroni",
        metric="revenue",
        spec_summary=MetricSpec(name="revenue", type="mean", missing="zero"),
        spec_panel=MetricSpec(name="revenue", type="mean", missing="zero", window_days=1),
        kind="asymptotic_mean",
        automatic=True,
        warehouse_connection=warehouse_connection,
        dialect=dialect,
    )


def _sequential_boolean_segment_case(
    kind: Literal["always_valid", "asymptotic_mean"], *, automatic: bool
) -> ParityCase:
    """The segmented breakout family over a typed Boolean/null dimension: the
    summary source carries canonical ``true``/``false``/``__null__`` strings (the
    oracle) while the panel source carries a nullable Boolean column, and a probe
    replays the summary in pandas, polars and Arrow dtypes. Raw snapshot identity
    is not compared across the differing source mappings; rows, counts, point
    estimates, interval geometry, selection and retained arm state are."""
    discrete = kind == "always_valid"
    metric = "purchase_rate" if discrete else "revenue"
    return _registered_segmented_breakout_case(
        id=(
            f"sequential_boolean_segments_{'automatic' if automatic else 'registered'}_"
            f"{'exact_bernoulli' if discrete else 'asymptotic_mean'}"
        ),
        metric=metric,
        spec_summary=(
            MetricSpec(name=metric, type="conversion", value_column="converted")
            if discrete
            else MetricSpec(name=metric, type="mean", missing="zero")
        ),
        spec_panel=(
            MetricSpec(name=metric, type="conversion", window_days=1)
            if discrete
            else MetricSpec(name=metric, type="mean", missing="zero", window_days=1)
        ),
        kind=kind,
        automatic=automatic,
        boolean_segments=True,
    )


def _automatic_bound_plan(defs: Definitions, exp: Any, design: Randomized) -> AnalysisPlan:
    """The experiment's plan with its automatic sequential registration bound to
    the native source mapping, as `Analysis.__init__` binds it."""
    bound = bind_automatic_sequential_plan(
        exp.plan,
        [m for m in defs.metrics if m.name in exp.metric_names],
        design=design,
        source_id=exp.name,
        source_mapping=native_observation_mapping(defs, exp, on_mixed_assignment="error"),
        pre_period_covariate=exp.n_pre_periods > 0,
    )
    assert bound is not None
    return bound


def _declared_registration_plans(
    defs: Definitions, exp: Any, plan: AnalysisPlan, design: Randomized, *, explicit: bool
) -> tuple[AnalysisPlan, Definitions]:
    """`plan` carrying a pre-data registration bound to the native source mapping
    (rewritten with a caller-computed definition id when *explicit*), and the
    definitions declaring it."""
    from increment.semantics.sequential import SequentialRegistration
    from increment.sequential_source import sequential_definition_id

    metrics = [m for m in defs.metrics if m.name in exp.metric_names]
    mapping = native_observation_mapping(defs, exp, on_mixed_assignment="error")
    registration = _automatic_bound_plan(defs, exp, design).inference.registration  # ty: ignore[unresolved-attribute]
    assert registration is not None
    if explicit:
        registration = SequentialRegistration.model_validate(
            {
                **registration.model_dump(),
                "definitions_id": sequential_definition_id(metrics, design, source_mapping=mapping),
            }
        )
    declared = plan.model_copy(
        update={"inference": InferenceSpec(kind="always_valid", registration=registration)}
    )
    declared_defs = defs.model_copy(
        update={"experiments": (exp.model_copy(update={"plan": declared}),)}
    )
    return declared, declared_defs


def _assert_shared_native_artifact_identity(
    con: Any, defs: Definitions, plan: AnalysisPlan, as_of: dt.date
) -> None:
    """A fresh native capture and an adopted artifact's capture share registration,
    arm state and record count (prefix id and record order depend on accumulation
    order, not identity)."""
    native = make_binding(con, defs, experiment="exp", plan=plan)
    adopted = _publish_and_adopt(con, native)
    try:
        fresh = make_binding(con, defs, experiment="exp", plan=plan)
        try:
            left = workflows.capture_sequential(*fresh, finalized=True, as_of=as_of)
        finally:
            fresh[1].close()
        right = workflows.capture_sequential(*adopted, finalized=True, as_of=as_of)
        assert left.registration == right.registration
        assert left.states == right.states
        assert len(left.records) == len(right.records)
    finally:
        _close_parity_binding(adopted)


def _sequential_automatic_multi_arm_exact_case(
    *,
    warehouse_connection: Callable[[list[dict[str, Any]]], Any] = ds.duckdb_connection,
    dialect: str = "duckdb",
    declared_registration: Literal["registered", "explicit"] | None = None,
) -> ParityCase:
    """Exact Bernoulli monitoring of a three-arm primary bound automatically from
    the declared allocation: one retained cell per treatment arm at the primary's
    level split across the arms (`alpha / 2`), the same registration on every
    constructor that reaches a sequential checkpoint. `from_switchback_panel`
    has no sequential construction (waived as everywhere).

    ``declared_registration`` instead puts a pre-data registration into the
    experiment's declared plan: ``"registered"`` is the automatically bound
    registration itself, ``"explicit"`` the same cells rewritten by the caller
    with a definition id it computed. Such a registration names the native
    source mapping, so the warehouse and artifact paths must capture identical
    registration and arm state, and the replay path independently replays the
    checkpoint exported from the native source, while the dataframe constructors
    refuse it with ``sequential.source.invalid`` rather than adopt a registration
    bound to another source.
    """
    rows = ds.multiplicity_event_rows()
    plan = AnalysisPlan(primary="purchase_rate", inference={"kind": "always_valid"})
    defs_dict = ds.multiplicity_definitions_dict(plan=plan)
    defs_dict["metrics"] = [m for m in defs_dict["metrics"] if m["name"] == "purchase_rate"]
    defs_dict["dialect"] = dialect
    defs = Definitions.model_validate(defs_dict)
    exp = defs.experiment("exp")
    assert exp is not None
    design = Randomized(control_group="control", allocation=ds.multiplicity_allocation())
    as_of = ds._EXPERIMENT_END - dt.timedelta(days=1)
    exposure_day = ds._EXPOSURE_AT.date()
    spec_summary = MetricSpec(name="purchase_rate", type="conversion", value_column="converted")
    spec_panel = MetricSpec(name="purchase_rate", type="conversion", window_days=1)
    native_defs = defs
    frame_plan = plan

    if declared_registration is not None:
        frame_plan, native_defs = _declared_registration_plans(
            defs, exp, plan, design, explicit=declared_registration == "explicit"
        )

    def _native_bound_plan() -> AnalysisPlan:
        if declared_registration is not None:
            return frame_plan
        return _automatic_bound_plan(defs, exp, design)

    def _assert_native_and_artifact_share_identity() -> None:
        con = warehouse_connection(rows)
        _assert_shared_native_artifact_identity(con, native_defs, _native_bound_plan(), as_of)

    def build_definitions() -> Bound:
        con = warehouse_connection(rows)
        analysis = make_binding(con, native_defs, experiment="exp", plan=_native_bound_plan())
        _mark_as_of(analysis, as_of)
        return _track_connection(analysis, con)

    def build_artifact() -> Bound:
        con = warehouse_connection(rows)
        native = make_binding(con, native_defs, experiment="exp", plan=_native_bound_plan())
        adopted = _publish_and_adopt(con, native)
        _mark_as_of(adopted, as_of)
        return adopted

    def _summary() -> pd.DataFrame:
        con = ds.duckdb_connection(rows)
        frame = ds.multiplicity_summary_frame(con).to_pandas()
        con.disconnect()
        frame["exposure_date"] = exposure_day
        return frame

    def build_unit_summary() -> Bound:
        return builders.from_frame(
            _summary(),
            shape="summary",
            unit="user_id",
            group="variant",
            design=design,
            metrics=[spec_summary],
            plan=frame_plan,
            experiment_id="exp",
            exposure_date="exposure_date",
        )

    def build_unit_panel() -> Bound:
        # The conversion lands on the exposure day, inside window_days=1.
        summary = _summary()
        panel = pd.DataFrame(
            [
                {
                    "user_id": r["user_id"],
                    "variant": r["variant"],
                    "exposure_date": exposure_day,
                    "date": exposure_day + dt.timedelta(days=offset),
                    "purchase_rate": int(r["converted"]) if offset == 0 else 0,
                }
                for r in summary.to_dict("records")
                for offset in (0, 1)
            ]
        )
        analysis = builders.from_frame(
            panel,
            shape="panel",
            unit="user_id",
            group="variant",
            date="date",
            design=design,
            metrics=[spec_panel],
            plan=frame_plan,
            experiment_id="exp",
            exposure_date="exposure_date",
        )
        _mark_as_of(analysis, exposure_day + dt.timedelta(days=1))
        return analysis

    def build_moments() -> Bound:
        if declared_registration is None:
            return _export_and_replay(
                build_unit_summary(), [MetricSpec(name="purchase_rate", type="conversion")]
            )
        # The registration is bound to the native source, so the portable cube
        # is exported from that source and replayed independently of the frames.
        native = build_definitions()
        try:
            workflows.capture_sequential(*native, finalized=True, as_of=as_of)
            return _export_and_replay(native, [MetricSpec(name="purchase_rate", type="conversion")])
        finally:
            _close_parity_binding(native)

    return ParityCase(
        id=(
            "sequential_automatic_multi_arm_exact"
            if declared_registration is None
            else f"sequential_{declared_registration}_registration_native_artifact_identity"
        ),
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_unit_panel": build_unit_panel,
            "from_moments": build_moments,
        },
        sequential=True,
        sequential_probe=(
            None if declared_registration is None else _assert_native_and_artifact_share_identity
        ),  # Publishes/adopts a unit-day artifact, exports/replays moments and
        # captures a finalized sequential checkpoint on every constructor.
        slow=True,
    )


_ENCOURAGEMENT_EXPOSURE_AT = dt.datetime(2025, 1, 10, 9)
_ENCOURAGEMENT_CLICK_AT = dt.datetime(2025, 1, 10, 12)
_ENCOURAGEMENT_PURCHASE_AT = dt.datetime(2025, 1, 10, 15)
# Same freshness-padding technique as dataset.py's own `_FRESHNESS_PAD_AT`:
# `_censor_to_observable_window` bases a metric's freshness bound on the
# fact's OWN latest observed timestamp, not the declared `end`.
_ENCOURAGEMENT_FRESHNESS_PAD_AT = dt.datetime(2025, 1, 19, 9)
_ENCOURAGEMENT_EXPERIMENT_END = dt.date(2025, 1, 20)
_ENCOURAGEMENT_N_PER_ARM = 20


def _encouragement_revenue(i: int, *, clicked: bool) -> float:
    # Genuine within-arm variance: a constant control arm makes
    # family.evidence.incomplete refuse instead of exercising the row.
    return 8.0 + (i % 4) + (5.0 if clicked else 0.0)


def _encouragement_rows_for_parity(
    n_per_arm: int = _ENCOURAGEMENT_N_PER_ARM,
) -> list[dict[str, Any]]:
    """A randomized-encouragement dataset on `dataset.py`'s shared `_row`/
    `duckdb_connection` shape: exposure, an uptake ("clicked") event for
    half of treatment, and an in-window purchase for every unit."""
    control = [f"c{i}" for i in range(1, n_per_arm + 1)]
    treat = [f"t{i}" for i in range(1, n_per_arm + 1)]
    clickers = {f"t{i}" for i in range(1, n_per_arm // 2 + 1)}
    rows: list[dict[str, Any]] = [
        ds._row(u, _ENCOURAGEMENT_EXPOSURE_AT, "exposure", group_id="control", experiment_id="exp")
        for u in control
    ]
    rows += [
        ds._row(
            u, _ENCOURAGEMENT_EXPOSURE_AT, "exposure", group_id="treatment", experiment_id="exp"
        )
        for u in treat
    ]
    rows += [ds._row(u, _ENCOURAGEMENT_CLICK_AT, "clicked") for u in clickers]
    for i, u in enumerate(control + treat, start=1):
        clicked = u in clickers
        rows.append(
            ds._row(
                u,
                _ENCOURAGEMENT_PURCHASE_AT,
                "purchase",
                revenue=_encouragement_revenue(i, clicked=clicked),
            )
        )
        rows.append(ds._row(u, _ENCOURAGEMENT_FRESHNESS_PAD_AT, "purchase", revenue=0.0))
    return rows


def _encouragement_defs_dict(plan: AnalysisPlan) -> dict[str, Any]:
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
                    {"name": "clicked", "column": None},
                    {"name": "purchase", "column": "revenue"},
                ],
            }
        ],
        "exposures": [{"name": "assignment", "fact": "exposure"}],
        "metrics": [
            {
                "type": "mean",
                "name": "revenue",
                "entity": "user_id",
                "fact": "purchase",
                "aggregation": "sum",
                "window_days": 1,
                "preferred_direction": "increase",
            }
        ],
        "experiments": [
            {
                "name": "exp",
                "exposure": "assignment",
                "unit": "user_id",
                "start": "2025-01-10",
                "end": _ENCOURAGEMENT_EXPERIMENT_END.isoformat(),
                "control_group": "control",
                "allocation": {"control": 0.5, "treatment": 0.5},
                "plan": plan.model_dump(mode="json"),
                "design": {
                    "mechanism": "encouragement",
                    "uptake": {"fact": "clicked"},
                    "one_sided": True,
                    "exclusion_restriction": {
                        "justification": "assignment moves revenue only via uptake"
                    },
                },
            }
        ],
    }


def _encouragement_oracle_frame_for_parity(*, missing_treatment_outcomes: bool = False) -> Any:
    import pandas as pd

    control = [f"c{i}" for i in range(1, _ENCOURAGEMENT_N_PER_ARM + 1)]
    treat = [f"t{i}" for i in range(1, _ENCOURAGEMENT_N_PER_ARM + 1)]
    clickers = {f"t{i}" for i in range(1, _ENCOURAGEMENT_N_PER_ARM // 2 + 1)}
    records = []
    for i, u in enumerate(control + treat, start=1):
        clicked = u in clickers
        records.append(
            {
                "user_id": u,
                "group": "control" if u.startswith("c") else "treatment",
                "clicked": int(clicked),
                "revenue": None
                if missing_treatment_outcomes and u in treat
                else _encouragement_revenue(i, clicked=clicked),
            }
        )
    return pd.DataFrame(records)


def _encouragement_oracle_panel_frame_for_parity(
    *, missing_treatment_outcomes: bool = False
) -> Any:
    frame = _encouragement_oracle_frame_for_parity(
        missing_treatment_outcomes=missing_treatment_outcomes
    )
    frame["day"] = _ENCOURAGEMENT_PURCHASE_AT.date()
    return frame


def _uptake_timestamp_boundaries_case(
    *,
    warehouse_connection: Callable[[list[dict[str, Any]]], Any] = ds.duckdb_connection,
    dialect: str = "duckdb",
) -> ParityCase:
    """Match raw timestamp uptake to its elapsed-day and unit-level reductions."""
    plan = AnalysisPlan(secondaries=["revenue"])
    start = _ENCOURAGEMENT_EXPOSURE_AT.replace(hour=12)
    events = _encouragement_rows_for_parity()
    for row in events:
        row["event_at"] += dt.timedelta(hours=3)
        if row["event"] == "clicked":
            index = int(row["user_id"][1:])
            row["event_at"] = start + dt.timedelta(hours=0 if index <= 5 else 21)
    events.extend(ds._row(f"t{i}", start + dt.timedelta(days=1), "clicked") for i in range(11, 16))
    events.append(ds._row("t16", start - dt.timedelta(minutes=1), "clicked"))
    definition = _encouragement_defs_dict(plan)
    definition["dialect"] = dialect
    definition["experiments"][0]["design"]["uptake"]["window_days"] = 1
    definitions = Definitions.model_validate(definition)
    design = definitions.experiments[0].resolved_design()
    spec = MetricSpec(name="revenue", preferred_direction="increase")
    frame = _encouragement_oracle_frame_for_parity()

    def native(*, artifact: bool = False) -> Bound:
        con = warehouse_connection(events)
        analysis = make_binding(con, definitions, experiment="exp")
        return _publish_and_adopt(con, analysis) if artifact else _track_connection(analysis, con)

    def summary() -> Bound:
        return builders.from_frame(
            frame,
            shape="summary",
            unit="user_id",
            group="group",
            metrics=[spec],
            design=design,
            uptake="clicked",
            plan=plan,
        )

    def panel() -> Bound:
        records = []
        closing_units = {f"t{i}" for i in range(11, 16)}
        for row in frame.to_dict("records"):
            for day in range(3):
                # The frame input is reduced by elapsed exposure day, not calendar date.
                records.append(
                    {
                        **row,
                        "day": day,
                        "exposure": 0,
                        "revenue": row["revenue"] if day == 0 else 0.0,
                        "clicked": (
                            row["clicked"]
                            if day == 0
                            else float(day == 1 and row["user_id"] in closing_units)
                        ),
                    }
                )
        return builders.from_frame(
            pd.DataFrame(records),
            shape="panel",
            unit="user_id",
            group="group",
            date="day",
            exposure_date="exposure",
            observation_end=2,
            metrics=[spec],
            design=design,
            uptake="clicked",
            plan=plan,
        )

    def portable() -> Bound:
        experiment, resolver = summary()
        with resolver, tempfile.TemporaryDirectory() as td:
            path = Path(td) / "moments.parquet"
            workflows.export_moments(experiment, resolver, path)
            return builders.from_moments(
                pq.read_table(path).to_pylist(), metrics=[spec], design=design, plan=plan
            )

    def probe(results: Any) -> None:
        rows = {row.estimand: row for row in results}
        assert set(rows) == {"itt", "compliance", "late"}
        for estimand, value in (("itt", 2.5 / 9.5), ("compliance", 0.5), ("late", 5.0 / 9.5)):
            assert rows[estimand].lift is not None
            assert rows[estimand].lift.value == pytest.approx(value)
            assert rows[estimand].lift.lb is not None
            assert rows[estimand].lift.ub is not None

    def asof_probe(constructor: str, analysis: Bound) -> None:
        if constructor not in {"from_definitions", "from_unit_day_artifact", "from_unit_panel"}:
            return
        results = read(analysis, "asof_lift", estimands=("itt", "compliance", "late"))
        last = max(row.ds for row in results)
        probe([row for row in results if row.ds == last])

    return ParityCase(
        id="audit-uptake-timestamp-boundaries",
        build={
            "from_definitions": native,
            "from_unit_day_artifact": lambda: native(artifact=True),
            "from_unit_summary": summary,
            "from_unit_panel": panel,
            "from_moments": portable,
        },
        estimands=("itt", "compliance", "late"),
        readout_probe=probe,
        source_probe=asof_probe,
        slow=True,
    )


def _assert_missing_exclusion_precedes_data(_constructor: str, analysis: Bound) -> None:
    from unittest.mock import patch

    from increment.estimators import IdentificationError

    def unread(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("A missing LATE assumption must refuse before reading data")

    source_type = type(bound_source(analysis[1]))
    with (
        patch.object(source_type, "moments", unread),
        patch.object(source_type, "compliance_summary", unread),
    ):
        for estimands in (None, ("late",), ("itt", "late")):
            with pytest.raises(IdentificationError) as raised:
                if estimands is None:
                    read(analysis)
                else:
                    read(analysis, estimands=estimands)
            assert raised.value.code == "identification.encouragement.exclusion_required"
            assert raised.value.context["estimands"] == (estimands or ("itt", "compliance", "late"))


def _encouragement_declared_definitions_case(
    *,
    missing_treatment_outcomes: bool = False,
    metric_free: bool = False,
    exclusion_declared: bool = True,
    warehouse_connection: Callable[[list[dict[str, Any]]], Any] = ds.duckdb_connection,
    dialect: str = "duckdb",
    supplied_design: bool = False,
) -> ParityCase:
    """Compare declared encouragement, including outcome-independent compliance.

    ``supplied_design`` leaves the experiment without a declared design and hands
    the same encouragement design to the native source separately (the accepted
    ``_design`` form); the published artifact must carry it whole, so every
    ITT/compliance/LATE row and interval matches the declared form.
    """
    rows = _encouragement_rows_for_parity()
    plan = AnalysisPlan(secondaries=[] if metric_free else ["revenue"])
    defs_dict = _encouragement_defs_dict(plan)
    defs_dict["dialect"] = dialect
    if not exclusion_declared:
        del defs_dict["experiments"][0]["design"]["exclusion_restriction"]
    if supplied_design:
        del defs_dict["experiments"][0]["design"]
    if missing_treatment_outcomes:
        treated = {row["user_id"] for row in rows if row["group_id"] == "treatment"}
        rows = [
            row for row in rows if not (row["user_id"] in treated and row["event"] == "purchase")
        ]
        defs_dict["metrics"][0]["aggregation"] = "avg_event"
    if metric_free:
        defs_dict["metrics"] = []

    def specs() -> list[MetricSpec]:
        # Built per run: the evidence-identity capture imports these cases under a pinned
        # earlier production package, which spells this policy differently.
        if metric_free:
            return []
        return [
            MetricSpec(name="revenue", type="mean", missing="skip", preferred_direction="increase")
            if missing_treatment_outcomes
            else MetricSpec(name="revenue", type="mean", preferred_direction="increase")
        ]

    defs = Definitions.model_validate(defs_dict)

    def supplied() -> dict[str, Any]:
        return {"design": _design()} if supplied_design else {}

    def build_definitions() -> Bound:
        con = warehouse_connection(rows)
        analysis = make_binding(con, defs, experiment="exp", **supplied())
        return _track_connection(analysis, con)

    def build_artifact() -> Bound:
        con = warehouse_connection(rows)
        native = make_binding(con, defs, experiment="exp", **supplied())
        return _publish_and_adopt(con, native)

    def _design() -> Encouragement:
        return Encouragement(
            control_group="control",
            uptake=UptakeSpec(fact="clicked"),
            exclusion_restriction=ExclusionRestriction(
                justification="assignment moves revenue only via uptake"
            )
            if exclusion_declared
            else None,
            one_sided=True,
            allocation={"control": 0.5, "treatment": 0.5},
        )

    def build_unit_summary() -> Bound:
        # Missing 0/20 control vs 20/20 treatment revenue: chi-square 40 on 1 df, p < 0.001.
        needs_skip = missing_treatment_outcomes and not metric_free
        with pytest.warns(IncrementWarning) if needs_skip else nullcontext():
            return builders.from_frame(
                _encouragement_oracle_frame_for_parity(
                    missing_treatment_outcomes=missing_treatment_outcomes
                ),
                shape="summary",
                unit="user_id",
                group="group",
                metrics=specs(),
                design=_design(),
                uptake="clicked",
                plan=plan,
            )

    def build_unit_panel() -> Bound:
        return builders.from_frame(
            _encouragement_oracle_panel_frame_for_parity(
                missing_treatment_outcomes=missing_treatment_outcomes
            ),
            shape="panel",
            unit="user_id",
            group="group",
            date="day",
            metrics=specs(),
            design=_design(),
            uptake="clicked",
            plan=plan,
        )

    def build_moments() -> Bound:
        # `_export_and_replay` reimports with `control="control"` (a plain
        # Randomized design) -- wrong here, where the point is preserving
        # the declared Encouragement design through export/reimport.
        con = warehouse_connection(rows)
        native = make_binding(con, defs, experiment="exp", **supplied())
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "moments.parquet"
            workflows.export_moments(*native, path)
            replay_rows = pq.read_table(path).to_pylist()
        replayed = builders.from_moments(replay_rows, metrics=specs(), design=_design(), plan=plan)
        native[1].close()
        con.disconnect()
        return replayed

    return ParityCase(
        id="encouragement_supplied_design_definitions"
        if supplied_design
        else "encouragement_optional_exclusion"
        if not exclusion_declared
        else "audit-compliance-only-empty-catalog"
        if metric_free
        else "audit-compliance-only-outcome-missingness"
        if missing_treatment_outcomes
        else "encouragement_declared_definitions",
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_unit_panel": build_unit_panel,
            "from_moments": build_moments,
        },
        estimands=("compliance",)
        if missing_treatment_outcomes or metric_free
        else ("itt", "compliance")
        if not exclusion_declared
        else ("itt", "compliance", "late"),
        source_probe=_assert_missing_exclusion_precedes_data if not exclusion_declared else None,
        slow=True,
    )


def _guardrail_latency(i: int) -> float:
    # Within-arm variance on both arms, so the guardrail cell is estimable.
    return 100.0 + (i % 3)


def _encouragement_guardrail_case(
    *, id: str, estimands: tuple[str, ...], margin_abs: float | None = None
) -> ParityCase:
    """A secondary plus a `latency` guardrail under a declared Encouragement
    design: the guardrail reports exactly the requested estimands, and the
    same rows, on every constructor. `margin_abs`, when given, declares a
    non-inferiority margin on the guardrail -- its verdict rides the ITT
    row (`_encouragement_margin_guardrail_case`); without it (the plain
    `latency` string form) every constructor refuses the guardrail before
    reading, since a guardrail needs a margin."""
    rows = _encouragement_rows_for_parity()
    control = [f"c{i}" for i in range(1, _ENCOURAGEMENT_N_PER_ARM + 1)]
    treat = [f"t{i}" for i in range(1, _ENCOURAGEMENT_N_PER_ARM + 1)]
    for i, u in enumerate(control + treat, start=1):
        rows.append(
            ds._row(u, _ENCOURAGEMENT_PURCHASE_AT, "latency_sample", latency=_guardrail_latency(i))
        )
        rows.append(ds._row(u, _ENCOURAGEMENT_FRESHNESS_PAD_AT, "latency_sample", latency=0.0))
    guardrail = (
        ExperimentMetric(metric="latency", margin_abs=margin_abs)
        if margin_abs is not None
        else "latency"
    )
    plan = AnalysisPlan(secondaries=["revenue"], guardrails=[guardrail])
    defs_dict = _encouragement_defs_dict(plan)
    defs_dict["fact_sources"][0]["facts"].append({"name": "latency_sample", "column": "latency"})
    defs_dict["metrics"].append(
        {
            "type": "mean",
            "name": "latency",
            "entity": "user_id",
            "fact": "latency_sample",
            "aggregation": "sum",
            "window_days": 1,
            "preferred_direction": "decrease",
        }
    )
    defs = Definitions.model_validate(defs_dict)

    def frame() -> Any:
        summary = _encouragement_oracle_frame_for_parity()
        summary["latency"] = [
            _guardrail_latency(i) for i in range(1, 2 * _ENCOURAGEMENT_N_PER_ARM + 1)
        ]
        return summary

    def panel_frame() -> Any:
        panel = frame()
        panel["day"] = _ENCOURAGEMENT_PURCHASE_AT.date()
        return panel

    def build_definitions() -> Bound:
        con = ds.duckdb_connection(rows)
        analysis = make_binding(con, defs, experiment="exp")
        return _track_connection(analysis, con)

    def build_artifact() -> Bound:
        con = ds.duckdb_connection(rows)
        native = make_binding(con, defs, experiment="exp")
        return _publish_and_adopt(con, native)

    def _design() -> Encouragement:
        return Encouragement(
            control_group="control",
            uptake=UptakeSpec(fact="clicked"),
            exclusion_restriction=ExclusionRestriction(
                justification="assignment moves revenue only via uptake"
            ),
            one_sided=True,
            allocation={"control": 0.5, "treatment": 0.5},
        )

    specs = [
        MetricSpec(name="revenue", type="mean", preferred_direction="increase"),
        MetricSpec(name="latency", type="mean", preferred_direction="decrease"),
    ]

    def build_unit_summary() -> Bound:
        return builders.from_frame(
            frame(),
            shape="summary",
            unit="user_id",
            group="group",
            metrics=specs,
            design=_design(),
            uptake="clicked",
            plan=plan,
        )

    def build_unit_panel() -> Bound:
        return builders.from_frame(
            panel_frame(),
            shape="panel",
            unit="user_id",
            group="group",
            date="day",
            metrics=specs,
            design=_design(),
            uptake="clicked",
            plan=plan,
        )

    def build_moments() -> Bound:
        con = ds.duckdb_connection(rows)
        native = make_binding(con, defs, experiment="exp")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "moments.parquet"
            workflows.export_moments(*native, path)
            replay_rows = pq.read_table(path).to_pylist()
        replayed = builders.from_moments(replay_rows, metrics=specs, design=_design(), plan=plan)
        native[1].close()
        con.disconnect()
        return replayed

    return ParityCase(
        id=id,
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_unit_panel": build_unit_panel,
            "from_moments": build_moments,
        },
        estimands=estimands,
        refusal_only=margin_abs is None,
        slow=True,
    )


def _encouragement_guardrail_late_rows_case() -> ParityCase:
    return _encouragement_guardrail_case(
        id="encouragement_guardrail_late_rows", estimands=("itt", "compliance", "late")
    )


def _encouragement_guardrail_late_only_case() -> ParityCase:
    return _encouragement_guardrail_case(
        id="encouragement_guardrail_late_only_request", estimands=("late",)
    )


def _encouragement_margin_guardrail_case() -> ParityCase:
    """The margined guardrail with the ITT request included."""
    return _encouragement_guardrail_case(
        id="encouragement_margin_guardrail",
        estimands=("itt", "compliance", "late"),
        margin_abs=5.0,
    )


def _encouragement_margin_guardrail_late_only_case() -> ParityCase:
    """A margin request excluding ITT refuses on each reachable constructor."""
    case = _encouragement_guardrail_case(
        id="encouragement_margin_guardrail_late_only",
        estimands=("late",),
        margin_abs=5.0,
    )
    return replace(
        case,
        refusal_only=True,
    )


def _retention_cohort_data(
    stores: tuple[str, ...], late_units: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Event rows, day panel rows and unit summary rows of the mature-retention cohorts.

    Per (arm, store): 20 mature units exposed 2025-01-10 plus *late_units* exposed 2025-01-15,
    whose day 7-8 band is unobservable at the 2025-01-20 horizon. A control unit returns when
    ``index % 4 < 1``, a treatment unit when ``index % 4 < 2``; a returner purchases twice on
    day 7, every unit on days 6 and 9, which lie outside the 7-8 band.
    """
    rows: list[dict[str, Any]] = []
    panel_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for arm in ("control", "treatment"):
        for store_index, store in enumerate(stores):
            for index in range(20 + late_units):
                unit = f"{arm}-{store_index}-{index}"
                exposed = dt.datetime(2025, 1, 10 if index < 20 else 15, 9)
                returns = index % 4 < (1 if arm == "control" else 2)
                rows.append(
                    ds._row(
                        unit,
                        exposed,
                        "exposure",
                        group_id=arm,
                        experiment_id="exp",
                        store_id=store,
                    )
                )
                for day in range(10):
                    occurrences = 2 if day == 7 and returns else int(day in (6, 9))
                    for occurrence in range(occurrences):
                        rows.append(
                            ds._row(
                                unit,
                                exposed + dt.timedelta(days=day, hours=occurrence),
                                "purchase",
                                store_id=store,
                                revenue=1.0,
                            )
                        )
                    panel_rows.append(
                        {
                            "user_id": unit,
                            "group": arm,
                            "store": store,
                            "day": exposed.date() + dt.timedelta(days=day),
                            "exposed_on": exposed.date(),
                            "returned": float(occurrences),
                        }
                    )
                summary_rows.append(
                    {
                        "user_id": unit,
                        "group": arm,
                        "returned": float(returns),
                    }
                )
    return rows, panel_rows, summary_rows


def _retention_definitions(plan: AnalysisPlan, *, breakout: bool, dialect: str) -> Definitions:
    """The ``d7_retention`` (days 7-8) catalog the retention parity cases share."""
    defs_dict = ds.definitions_dict(plan=plan, breakout=breakout)
    defs_dict["dialect"] = dialect
    defs_dict["experiments"][0]["end"] = "2025-01-16"
    defs_dict["experiments"][0]["observation_end"] = "2025-01-20"
    defs_dict["metrics"] = [
        {
            "type": "retention",
            "name": "d7_retention",
            "entity": "user_id",
            "fact": "purchase",
            "threshold_days": [7, 8],
            "preferred_direction": "increase",
        }
    ]
    return Definitions.model_validate(defs_dict)


def _retention_breakout_cohorts_case(
    *,
    single_segment: bool = False,
    late_units: int = 2,
    warehouse_connection: Callable[[list[dict[str, Any]]], Any] = ds.duckdb_connection,
    dialect: str = "duckdb",
) -> ParityCase:
    """Mature binary retention, repeated returns, and excluded late cohorts."""
    stores = ("s0",) if single_segment else ("s0", "s1")
    rows, panel_rows, summary_rows = _retention_cohort_data(stores, late_units)

    plan = AnalysisPlan(secondaries=["d7_retention"])
    definitions = _retention_definitions(plan, breakout=True, dialect=dialect)
    metric = MetricSpec(
        name="d7_retention",
        type="retention",
        value_column="returned",
        threshold_days=(7, 8),
        preferred_direction="increase",
    )

    def native(*, artifact: bool = False) -> Bound:
        con = warehouse_connection(rows)
        analysis = make_binding(con, definitions, experiment="exp")
        return _publish_and_adopt(con, analysis) if artifact else _track_connection(analysis, con)

    def panel() -> Bound:
        return builders.from_frame(
            pd.DataFrame(panel_rows),
            shape="panel",
            unit="user_id",
            group="group",
            date="day",
            exposure_date="exposed_on",
            observation_end=dt.date(2025, 1, 20),
            metrics=[metric],
            breakouts=["store"],
            plan=plan,
            control="control",
        )

    def summary() -> Bound:
        return builders.from_frame(
            pd.DataFrame(summary_rows),
            shape="summary",
            unit="user_id",
            group="group",
            metrics=[metric],
            plan=plan,
            control="control",
        )

    def replay() -> Bound:
        return _export_and_replay(native(), [metric])

    def moment_input_rows() -> list[dict[str, Any]]:
        source = native()
        try:
            return _export_rows(source)
        finally:
            _close_parity_binding(source)

    def probe(results: Any) -> None:
        assert {(row.metric, row.dimension_value) for row in results} == {
            ("d7_retention", store) for store in stores
        }
        for row in results:
            assert row.lift is not None
            assert row.lift.value == pytest.approx(1.0)
            assert row.lift.lb is not None and row.lift.ub is not None

    def source_probe(name: str, analysis: Bound) -> None:
        if name not in {"from_definitions", "from_unit_day_artifact"}:
            return
        tables = workflows.breakout_summaries(*analysis, metrics=["d7_retention"])
        key = "d7_retention:store:events"
        assert set(tables) == {key}
        expected = {
            (arm, store): (20, 5 if arm == "control" else 10)
            for arm in ("control", "treatment")
            for store in stores
        }
        for table in ("group_summary", "daily_group_summary"):
            records = tables[key][table].to_pylist()
            assert {(row["group_id"], row["store"]) for row in records} == set(expected)
            for row in records:
                n, successes = expected[(row["group_id"], row["store"])]
                assert _is_exact_count(row["n"]) and row["n"] == n
                assert _is_exact_count(row["successes"]) and row["successes"] == successes
                assert n * row["ref_y"] + row["cy1"] == pytest.approx(successes)
                second = row["cy2"] + 2 * row["ref_y"] * row["cy1"] + n * row["ref_y"] ** 2
                assert second == pytest.approx(successes)
            if table == "daily_group_summary":
                assert {row["ds"] for row in records} == {dt.date(2025, 1, 10)}
        if single_segment:
            from increment.estimation.results import LiftEstimate

            pooled = read(analysis, metrics=["d7_retention"])
            segmented = read(analysis, "breakout")
            for segment, total in zip(segmented, pooled, strict=True):
                assert isinstance(total, LiftEstimate)
                assert segment.group_id == total.group_id
                assert segment.lift is not None and total.lift is not None
                assert segment.lift.value == pytest.approx(total.lift.value)
                assert segment.lift.lb == pytest.approx(total.lift.lb)
                assert segment.lift.ub == pytest.approx(total.lift.ub)

    return ParityCase(
        id="audit-retention-breakout-cohorts" + ("-single-segment" if single_segment else ""),
        build={
            "from_definitions": native,
            "from_unit_day_artifact": lambda: native(artifact=True),
            "from_unit_panel": panel,
            "from_unit_summary": summary,
            "from_moments": replay,
        },
        breakout_dimension="store",
        readout_probe=probe,
        source_probe=source_probe,
        moment_input_rows=moment_input_rows,
        slow=True,
    )


def _encouragement_retention_case() -> ParityCase:
    """A retention metric declared as a secondary under an Encouragement
    design: not a matching ParityCase (retention under encouragement is
    never estimable on any reachable path -- see docstring below), but a
    builder every reachable constructor can attempt, reused by
    `test_encouragement_retention_refuses_on_every_reachable_constructor`
    in tests/test_readouts_encouragement.py the same way
    `_encouragement_guardrail_case` is reused by that file's late-only
    margin probe.

    Confirmed live, every reachable constructor refuses, and
    `from_definitions`, `from_unit_day_artifact`, `from_moments` and
    `from_unit_panel` all share `readout.encouragement.retention`
    (retention's maturity gate): the first three check it in
    `validate_readout_encouragement`, the seam every view of `.run()`
    shares regardless of source; `from_unit_panel` reaches the same
    shared refusal spec earlier, at CONSTRUCTION, in
    `FramePanelSource.from_frame`'s own gate on the raw declared metrics,
    before an Encouragement-designed source is ever built -- same
    hazard, same code, different entry point, matching AGENTS.md's
    "Refusals" contract. `from_unit_summary` refuses for a genuinely
    unrelated reason regardless of design (`source.frame.constructor` --
    retention needs `threshold_days` resolved against real per-unit
    dates, which a one-row-per-unit summary never has, encouragement or
    not); that divergence is inherent, not a gap."""
    rows = _encouragement_rows_for_parity()
    plan = AnalysisPlan(secondaries=["revenue", "returned"])
    defs_dict = _encouragement_defs_dict(plan)
    defs_dict["metrics"].append(
        {
            "type": "retention",
            "name": "returned",
            "entity": "user_id",
            "fact": "purchase",
            "threshold_days": 1,
        }
    )
    defs = Definitions.model_validate(defs_dict)

    def build_definitions() -> Bound:
        con = ds.duckdb_connection(rows)
        analysis = make_binding(con, defs, experiment="exp")
        return _track_connection(analysis, con)

    def build_artifact() -> Bound:
        con = ds.duckdb_connection(rows)
        native = make_binding(con, defs, experiment="exp")
        return _publish_and_adopt(con, native)

    def _design() -> Encouragement:
        return Encouragement(
            control_group="control",
            uptake=UptakeSpec(fact="clicked"),
            exclusion_restriction=ExclusionRestriction(
                justification="assignment moves revenue only via uptake"
            ),
            one_sided=True,
            allocation={"control": 0.5, "treatment": 0.5},
        )

    def build_unit_summary() -> Bound:
        summary = _encouragement_oracle_frame_for_parity()
        return builders.from_frame(
            summary,
            shape="summary",
            unit="user_id",
            group="group",
            metrics=[
                MetricSpec(name="revenue", type="mean"),
                MetricSpec(name="returned", type="retention", threshold_days=1),
            ],
            design=_design(),
            uptake="clicked",
            plan=plan,
        )

    def build_unit_panel() -> Bound:
        panel = _encouragement_oracle_panel_frame_for_parity()
        panel["returned"] = (panel["revenue"] > 0).astype(int)
        return builders.from_frame(
            panel,
            shape="panel",
            unit="user_id",
            group="group",
            date="day",
            metrics=[
                MetricSpec(name="revenue", type="mean"),
                MetricSpec(name="returned", type="retention", threshold_days=1),
            ],
            design=_design(),
            uptake="clicked",
            plan=plan,
        )

    def build_moments() -> Bound:
        con = ds.duckdb_connection(rows)
        native = make_binding(con, defs, experiment="exp")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "moments.parquet"
            workflows.export_moments(*native, path)
            replay_rows = pq.read_table(path).to_pylist()
        replayed = builders.from_moments(
            replay_rows,
            metrics=[
                MetricSpec(name="revenue", type="mean"),
                MetricSpec(name="returned", type="retention", threshold_days=1),
            ],
            design=_design(),
            plan=plan,
        )
        native[1].close()
        con.disconnect()
        return replayed

    return ParityCase(
        id="encouragement_retention_probe",
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_unit_panel": build_unit_panel,
            "from_moments": build_moments,
        },
        slow=True,
    )


_FCR_N_PER_ARM = 30


def _fcr_revenue(i: int, *, arm: str) -> float:
    # Within-arm variance (i % 3) plus a genuine arm-level shift for both
    # treatment arms. errors (below) gets no shift, so only revenue is
    # selected -- this is the smallest shape where BH's corrected level
    # differs from nominal.
    return 8.0 + (i % 3) + (5.0 if arm in ("a", "b") else 0.0)


def _fcr_errors(i: int) -> float:
    # No arm effect: errors must stay unselected, at nominal level, while
    # revenue moves to the FCR-corrected one.
    return 1.0 if i % 3 == 0 else 0.0


def _fcr_row(
    user_id: str,
    event_at: dt.datetime,
    event: str,
    *,
    group_id: str | None = None,
    revenue: float | None = None,
    errors: float | None = None,
) -> dict[str, Any]:
    return {
        "user_id": user_id,
        "event_at": event_at,
        "event": event,
        "group_id": group_id,
        "experiment_id": "exp",
        "revenue": revenue,
        "errors": errors,
    }


def _fcr_clickers() -> set[str]:
    return {f"{arm}{i}" for arm in ("a", "b") for i in range(1, (2 * _FCR_N_PER_ARM // 3) + 1)}


def _fcr_reestimation_rows() -> list[dict[str, Any]]:
    """Three arms (control/a/b), two secondaries -- revenue moves (and is
    selected) in both treatment arms, errors moves in neither -- the
    smallest shape where BH's corrected level (0.985) differs from
    nominal (0.95), which the single-arm, single-secondary D1/D2 rows
    never exercise (BH's m=1 never differs from nominal)."""
    clickers = _fcr_clickers()
    rows: list[dict[str, Any]] = []
    for arm in ("control", "a", "b"):
        for i in range(1, _FCR_N_PER_ARM + 1):
            uid = f"{arm}{i}"
            rows.append(_fcr_row(uid, _ENCOURAGEMENT_EXPOSURE_AT, "exposure", group_id=arm))
            if uid in clickers:
                rows.append(_fcr_row(uid, _ENCOURAGEMENT_CLICK_AT, "clicked"))
            rows.append(
                _fcr_row(
                    uid,
                    _ENCOURAGEMENT_PURCHASE_AT,
                    "purchase",
                    revenue=_fcr_revenue(i, arm=arm),
                )
            )
            rows.append(
                _fcr_row(uid, _ENCOURAGEMENT_PURCHASE_AT, "error_event", errors=_fcr_errors(i))
            )
            rows.append(_fcr_row(uid, _ENCOURAGEMENT_FRESHNESS_PAD_AT, "purchase", revenue=0.0))
            rows.append(_fcr_row(uid, _ENCOURAGEMENT_FRESHNESS_PAD_AT, "error_event", errors=0.0))
    return rows


def _fcr_reestimation_defs_dict(plan: AnalysisPlan) -> dict[str, Any]:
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
                    {"name": "clicked", "column": None},
                    {"name": "purchase", "column": "revenue"},
                    {"name": "error_event", "column": "errors"},
                ],
            }
        ],
        "exposures": [{"name": "assignment", "fact": "exposure"}],
        "metrics": [
            {
                "type": "mean",
                "name": "revenue",
                "entity": "user_id",
                "fact": "purchase",
                "aggregation": "sum",
                "window_days": 1,
                "preferred_direction": "increase",
            },
            {
                "type": "mean",
                "name": "errors",
                "entity": "user_id",
                "fact": "error_event",
                "aggregation": "sum",
                "window_days": 1,
                "preferred_direction": "decrease",
            },
        ],
        "experiments": [
            {
                "name": "exp",
                "exposure": "assignment",
                "unit": "user_id",
                "start": "2025-01-10",
                "end": _ENCOURAGEMENT_EXPERIMENT_END.isoformat(),
                "control_group": "control",
                "allocation": {"control": 1 / 3, "a": 1 / 3, "b": 1 / 3},
                "plan": plan.model_dump(mode="json"),
                "design": {
                    "mechanism": "encouragement",
                    "uptake": {"fact": "clicked"},
                    "one_sided": True,
                    "exclusion_restriction": {
                        "justification": "assignment moves revenue only via uptake"
                    },
                },
            }
        ],
    }


def _fcr_oracle_frame_for_parity() -> Any:
    import pandas as pd

    clickers = _fcr_clickers()
    records = []
    for arm in ("control", "a", "b"):
        for i in range(1, _FCR_N_PER_ARM + 1):
            uid = f"{arm}{i}"
            records.append(
                {
                    "user_id": uid,
                    "group": arm,
                    "clicked": int(uid in clickers),
                    "revenue": _fcr_revenue(i, arm=arm),
                    "errors": _fcr_errors(i),
                }
            )
    return pd.DataFrame(records)


def _encouragement_fcr_reestimation_case() -> ParityCase:
    """A selected secondary's LATE row must carry the same FCR-corrected
    level as its ITT row, and both must agree across every constructor --
    the D1/D2 rows' single-arm, single-secondary shape never exercises BH
    selection (m=1 never differs from nominal)."""
    rows = _fcr_reestimation_rows()
    plan = AnalysisPlan(secondaries=["revenue", "errors"], q=0.03)
    defs_dict = _fcr_reestimation_defs_dict(plan)
    defs = Definitions.model_validate(defs_dict)

    def build_definitions() -> Bound:
        con = ds.duckdb_connection(rows)
        analysis = make_binding(con, defs, experiment="exp")
        return _track_connection(analysis, con)

    def build_artifact() -> Bound:
        con = ds.duckdb_connection(rows)
        native = make_binding(con, defs, experiment="exp")
        return _publish_and_adopt(con, native)

    def _design() -> Encouragement:
        return Encouragement(
            control_group="control",
            uptake=UptakeSpec(fact="clicked"),
            exclusion_restriction=ExclusionRestriction(
                justification="assignment moves revenue only via uptake"
            ),
            one_sided=True,
            allocation={"control": 1 / 3, "a": 1 / 3, "b": 1 / 3},
        )

    specs = [
        MetricSpec(name="revenue", type="mean", preferred_direction="increase"),
        MetricSpec(name="errors", type="mean", preferred_direction="decrease"),
    ]

    def build_unit_summary() -> Bound:
        return builders.from_frame(
            _fcr_oracle_frame_for_parity(),
            shape="summary",
            unit="user_id",
            group="group",
            metrics=specs,
            design=_design(),
            uptake="clicked",
            plan=plan,
        )

    def build_unit_panel() -> Bound:
        panel = _fcr_oracle_frame_for_parity()
        panel["day"] = _ENCOURAGEMENT_PURCHASE_AT.date()
        return builders.from_frame(
            panel,
            shape="panel",
            unit="user_id",
            group="group",
            date="day",
            metrics=specs,
            design=_design(),
            uptake="clicked",
            plan=plan,
        )

    def build_moments() -> Bound:
        con = ds.duckdb_connection(rows)
        native = make_binding(con, defs, experiment="exp")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "moments.parquet"
            workflows.export_moments(*native, path)
            replay_rows = pq.read_table(path).to_pylist()
        replayed = builders.from_moments(replay_rows, metrics=specs, design=_design(), plan=plan)
        native[1].close()
        con.disconnect()
        return replayed

    return ParityCase(
        id="encouragement_fcr_reestimation",
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_unit_panel": build_unit_panel,
            "from_moments": build_moments,
        },
        estimands=("itt", "compliance", "late"),
        slow=True,
    )


_MULTIPLICITY_PLAN = AnalysisPlan(
    alpha=0.05,
    q=0.30,
    primary="revenue",
    secondaries=("purchase_rate", "rps"),
    guardrails=(ExperimentMetric(metric="latency", margin=0.5),),
)


def _multiplicity_roles_case() -> ParityCase:
    """Capability rows must include multiplicity-bearing cases: >=2
    secondaries with at least one selected, a guardrail, multi-arm
    primary. One case exercises all three axes
    together against three arms (`control`, `treatment_a`, `treatment_b`):
    `revenue` is the multi-arm primary (Bonferroni-split across both
    non-control arms), `purchase_rate`/`rps` are secondaries under a loose
    q=0.30 BH family (`purchase_rate`'s and `rps`'s `treatment_a` cells
    clear the threshold, `purchase_rate`'s `treatment_b` cell does not --
    both a discovered and an undiscovered secondary row are present), and
    `latency` is a guardrail (`preferred_direction="decrease"`, so its
    `alternative` reads "less"). Verified with a bounded probe before
    writing this file: role/discovery/value agree exactly across
    from_definitions, from_unit_day_artifact, from_unit_summary,
    from_unit_panel and from_moments; `from_switchback_panel` needs an
    unrelated schedule shape, so it is recorded in `waive` rather than
    attempted. No metric here declares a covariate, so from_unit_panel needs
    no CUPED waiver -- every one of the six constructors is either built or
    waived, with no silent gap."""
    rows = ds.multiplicity_event_rows()
    defs_dict = ds.multiplicity_definitions_dict(plan=_MULTIPLICITY_PLAN)
    design = Randomized(control_group="control", allocation=ds.multiplicity_allocation())

    def build_definitions() -> Bound:
        con = ds.duckdb_connection(rows)
        analysis = make_binding(con, Definitions.model_validate(defs_dict), experiment="exp")
        return _track_connection(analysis, con)

    def build_artifact() -> Bound:
        con = ds.duckdb_connection(rows)
        native = make_binding(con, Definitions.model_validate(defs_dict), experiment="exp")
        return _publish_and_adopt(con, native)

    metrics = [
        MetricSpec(name="revenue", type="mean", missing="zero", preferred_direction="increase"),
        MetricSpec(
            name="purchase_rate",
            type="conversion",
            value_column="converted",
            preferred_direction="increase",
        ),
        MetricSpec(
            name="rps",
            type="ratio",
            numerator="revenue",
            denominator="sessions",
            missing="zero",
            preferred_direction="increase",
        ),
        MetricSpec(name="latency", type="mean", missing="zero", preferred_direction="decrease"),
    ]

    def build_unit_summary() -> Bound:
        con = ds.duckdb_connection(rows)
        frame = ds.multiplicity_summary_frame(con)
        con.disconnect()  # `frame` is already materialized; nothing below needs `con` alive
        return builders.from_frame(
            frame,
            shape="summary",
            unit="user_id",
            group="variant",
            design=design,
            metrics=metrics,
            plan=_MULTIPLICITY_PLAN,
        )

    def build_unit_panel() -> Bound:
        con = ds.duckdb_connection(rows)
        summary = ds.multiplicity_summary_frame(con)
        con.disconnect()  # `summary`/`panel` are already materialized below
        panel = ds.multiplicity_panel_frame(summary)
        return builders.from_frame(
            panel,
            shape="panel",
            unit="user_id",
            group="variant",
            date="date",
            design=design,
            metrics=metrics,
            plan=_MULTIPLICITY_PLAN,
        )

    def build_moments() -> Bound:
        summary = build_unit_summary()
        return _export_and_replay(
            summary,
            [
                MetricSpec(name="revenue", type="mean", preferred_direction="increase"),
                MetricSpec(name="purchase_rate", type="conversion", preferred_direction="increase"),
                MetricSpec(
                    name="rps",
                    type="ratio",
                    numerator="revenue",
                    denominator="sessions",
                    preferred_direction="increase",
                ),
                MetricSpec(name="latency", type="mean", preferred_direction="decrease"),
            ],
        )

    return ParityCase(
        id="multiplicity_primary_secondaries_guardrail",
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_unit_panel": build_unit_panel,
            "from_moments": build_moments,
        },  # Publishes/adopts a unit-day artifact and exports/replays moments
        # on every run -- see _fixed_horizon_case's slow=True for why.
        slow=True,
    )


_OBSERVATIONAL_PLAN = AnalysisPlan(primary="revenue", secondaries=("errors", "signups"))


def _observational_covariate_rows() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Three arms, each unit with a pre-exposure numeric ``tenure`` that
    drives both its arm and its outcomes; returns event rows plus per-unit truth."""
    import numpy as np

    rng = np.random.default_rng(11)
    exposure_at = dt.datetime(2025, 1, 10, 9)
    rows: list[dict[str, Any]] = []
    units: dict[str, dict[str, Any]] = {}
    for i in range(90):
        uid = f"u{i}"
        tenure = float(rng.normal(100, 15))
        arm = ("control", "treat_a", "treat_b")[(i + (tenure > 105) + (tenure > 115)) % 3]
        treated = 0.0 if arm == "control" else 1.0
        unit = {
            "variant": arm,
            "tenure": tenure,
            "revenue": 20.0 + 0.05 * tenure + 2.0 * treated + float(rng.normal(0, 1)),
            "errors": 1.0 + 0.01 * tenure + 0.1 * treated + float(rng.normal(0, 0.5)),
            "signups": 0.5 + 0.002 * tenure + 0.3 * treated + float(rng.normal(0, 0.4)),
            "converted": int((i + int(treated)) % 3 == 0),
        }
        units[uid] = unit
        blank = {
            "revenue": None,
            "errors": None,
            "signups": None,
            "tenure": None,
            "converted": None,
        }
        rows.append(
            {
                "user_id": uid,
                "event_at": exposure_at,
                "event": "exposure",
                "experiment_id": "obs_exp",
                "group_id": arm,
                **blank,
            }
        )
        rows.append(
            {
                "user_id": uid,
                "event_at": exposure_at - dt.timedelta(days=14),
                "event": "profile",
                "experiment_id": None,
                "group_id": None,
                **{**blank, "tenure": tenure},
            }
        )
        rows.extend(
            {
                "user_id": uid,
                "event_at": exposure_at + dt.timedelta(days=days),
                "event": "profile",
                "experiment_id": None,
                "group_id": None,
                **{**blank, "tenure": other_tenure},
            }
            for days, other_tenure in ((-21, float(50 + i * 17 % 37)), (1, float(500 + i * 7 % 53)))
        )
        rows.extend(
            {
                "user_id": uid,
                "event_at": exposure_at + dt.timedelta(hours=6),
                "event": f"purchase_{name}",
                "experiment_id": None,
                "group_id": None,
                **{**blank, name: unit[name]},
            }
            for name in ("revenue", "errors", "signups")
        )
        if unit["converted"]:
            rows.append(
                {
                    "user_id": uid,
                    "event_at": exposure_at + dt.timedelta(days=1),
                    "event": "purchase_converted",
                    "experiment_id": None,
                    "group_id": None,
                    **{**blank, "converted": 1},
                }
            )
        # After the declared end, so every unit's window is observed.
        rows.append(
            {
                "user_id": uid,
                "event_at": dt.datetime(2025, 1, 25),
                "event": "profile",
                "experiment_id": None,
                "group_id": None,
                **blank,
            }
        )
    return rows, units


def _observational_covariate_case(
    *,
    metric_type: Literal["mean", "conversion"] = "mean",
    method_name: Literal["iptw", "aipw"] = "iptw",
) -> ParityCase:
    """IPTW adjustment on a declared numeric pre-exposure covariate with a
    two-treatment-arm primary and two secondaries: from_definitions,
    from_unit_day_artifact and from_unit_panel must all reproduce the
    dataframe oracle (from_unit_summary) row for row. from_unit_panel
    collapses to a per-unit total for this unwindowed metric and reads the
    covariate (constant within each unit); from_moments is attempted and
    refuses by its own code -- a moments cube has no per-unit rows to
    attach a covariate to."""
    rows, units = _observational_covariate_rows()
    is_conversion = metric_type == "conversion"
    metric_names = ("converted",) if is_conversion else ("revenue", "errors", "signups")
    metric_def = (
        {"type": "conversion", "entity": "user_id", "fact": "purchase_converted"}
        if is_conversion
        else {"type": "mean", "entity": "user_id", "aggregation": "sum"}
    )
    decision_method = {"name": method_name}
    specs = (
        [
            MetricSpec.model_validate(
                {
                    "name": "converted",
                    "type": "conversion",
                    "value_column": "converted",
                    "decision_method": decision_method,
                }
            )
        ]
        if is_conversion
        else [MetricSpec(name=name, type="mean") for name in metric_names]
    )
    plan = AnalysisPlan(primary="converted") if is_conversion else _OBSERVATIONAL_PLAN
    experiment_plan = (
        {
            "primary": {
                "metric": "converted",
                "decision_method": decision_method,
            }
        }
        if is_conversion
        else {"primary": "revenue", "secondaries": ["errors", "signups"]}
    )
    defs_dict: dict[str, Any] = {
        "dialect": "duckdb",
        "fact_sources": [
            {
                "name": "events",
                "sql": "SELECT * FROM events",
                "timestamp_column": "event_at",
                "entities": ["user_id"],
                "facts": [
                    {"name": "exposure", "column": None},
                    {"name": "purchase_revenue", "column": "revenue"},
                    {"name": "purchase_errors", "column": "errors"},
                    {"name": "purchase_signups", "column": "signups"},
                    {"name": "purchase_converted", "column": None},
                ],
                "properties": [
                    {
                        "name": "tenure",
                        "column": "tenure",
                        "dtype": "float",
                        "as_of": "pre_exposure",
                    }
                ],
            }
        ],
        "exposures": [{"name": "enrolled", "fact": "exposure"}],
        "metrics": (
            [{"name": name, "fact": f"purchase_{name}", **metric_def} for name in metric_names]
            if not is_conversion
            else [{"name": "converted", **metric_def}]
        ),
        "experiments": [
            {
                "name": "obs_exp",
                "exposure": "enrolled",
                "unit": "user_id",
                "control_group": "control",
                "start": "2025-01-01",
                "end": "2025-01-12",
                "plan": experiment_plan,
                "design": {
                    "mechanism": "observational",
                    "covariates": [{"property": "tenure", "source": "events"}],
                },
            }
        ],
    }

    def design() -> Observational:
        return Observational(
            control_group="control", adjustment=AdjustmentSet(covariates=("tenure",))
        )

    def frame() -> Any:
        import pandas as pd

        return pd.DataFrame([{"user_id": uid, **unit} for uid, unit in units.items()])

    def build_definitions() -> Bound:
        con = ds.duckdb_connection(rows)
        analysis = make_binding(con, Definitions.model_validate(defs_dict), experiment="obs_exp")
        return _track_connection(analysis, con)

    def build_artifact() -> Bound:
        con = ds.duckdb_connection(rows)
        native = make_binding(con, Definitions.model_validate(defs_dict), experiment="obs_exp")
        return _publish_and_adopt(con, native, kinds=("unit_covariate",))

    def build_unit_summary() -> Bound:
        return builders.from_frame(
            frame(),
            shape="summary",
            unit="user_id",
            group="variant",
            metrics=specs,
            design=design(),
            plan=plan,
        )

    def build_unit_panel() -> Bound:
        panel = frame()
        panel["date"] = dt.date(2025, 1, 10)
        return builders.from_frame(
            panel,
            shape="panel",
            unit="user_id",
            group="variant",
            date="date",
            metrics=specs,
            design=design(),
            plan=plan,
        )

    def build_moments() -> Bound:
        # `_export_and_replay` reimports as Randomized; the observational
        # design must survive the replay to reach the covariate read.
        summary = build_unit_summary()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "moments.parquet"
            workflows.export_moments(*summary, path)
            replay_rows = pq.read_table(path).to_pylist()
        summary[1].close()
        return builders.from_moments(replay_rows, metrics=specs, design=design(), plan=plan)

    return ParityCase(
        id=(
            f"observational_{method_name}_conversion_diagnostics"
            if is_conversion
            else "observational_iptw_covariate_adjusted_ate"
        ),
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_unit_panel": build_unit_panel,
            "from_moments": build_moments,
        },  # Publishes/adopts a unit-day artifact on every run.
        slow=True,
    )


def _observational_conversion_case() -> ParityCase:
    return _observational_covariate_case(metric_type="conversion")


def _observational_aipw_conversion_case() -> ParityCase:
    return _observational_covariate_case(metric_type="conversion", method_name="aipw")


_OBSERVATIONAL_QUANTILE_PLAN = AnalysisPlan(primary="revenue")


def _observational_quantile_case() -> ParityCase:
    """The observational quantile estimator refuses before reading outcomes on every
    ingress that can declare it. The portable case declares a quantile over a real scalar
    moments cube: those moments cannot estimate a quantile, and must not be used as one."""
    rows, units = _observational_covariate_rows()
    defs_dict: dict[str, Any] = {
        "dialect": "duckdb",
        "fact_sources": [
            {
                "name": "events",
                "sql": "SELECT * FROM events",
                "timestamp_column": "event_at",
                "entities": ["user_id"],
                "facts": [
                    {"name": "exposure", "column": None},
                    {"name": "purchase_revenue", "column": "revenue"},
                ],
                "properties": [
                    {
                        "name": "tenure",
                        "column": "tenure",
                        "dtype": "float",
                        "as_of": "pre_exposure",
                    }
                ],
            }
        ],
        "exposures": [{"name": "enrolled", "fact": "exposure"}],
        "metrics": [
            {
                "name": "revenue",
                "type": "quantile",
                "entity": "user_id",
                "fact": "purchase_revenue",
                "aggregation": "sum",
                "quantile": 0.5,
            }
        ],
        "experiments": [
            {
                "name": "obs_exp",
                "exposure": "enrolled",
                "unit": "user_id",
                "control_group": "control",
                "start": "2025-01-01",
                "end": "2025-01-12",
                "plan": {"primary": "revenue"},
                "design": {
                    "mechanism": "observational",
                    "covariates": [{"property": "tenure", "source": "events"}],
                },
            }
        ],
    }
    specs = [MetricSpec(name="revenue", type="quantile", quantile=0.5)]

    def design() -> Observational:
        return Observational(
            control_group="control", adjustment=AdjustmentSet(covariates=("tenure",))
        )

    def frame() -> Any:
        return pd.DataFrame([{"user_id": uid, **unit} for uid, unit in units.items()])

    def build_definitions() -> Bound:
        con = ds.duckdb_connection(rows)
        analysis = make_binding(con, Definitions.model_validate(defs_dict), experiment="obs_exp")
        return _track_connection(analysis, con)

    def build_artifact() -> Bound:
        con = ds.duckdb_connection(rows)
        native = make_binding(con, Definitions.model_validate(defs_dict), experiment="obs_exp")
        return _publish_and_adopt(con, native, kinds=("unit_covariate",))

    def build_unit_summary() -> Bound:
        return builders.from_frame(
            frame(),
            shape="summary",
            unit="user_id",
            group="variant",
            metrics=specs,
            design=design(),
            plan=_OBSERVATIONAL_QUANTILE_PLAN,
        )

    def build_unit_panel() -> Bound:
        panel = frame()
        panel["date"] = dt.date(2025, 1, 10)
        return builders.from_frame(
            panel,
            shape="panel",
            unit="user_id",
            group="variant",
            date="date",
            metrics=specs,
            design=design(),
            plan=_OBSERVATIONAL_QUANTILE_PLAN,
        )

    def build_moments() -> Bound:
        # Export scalar moments, then ask for the unsupported observational quantile.
        summary = builders.from_frame(
            frame(),
            shape="summary",
            unit="user_id",
            group="variant",
            metrics=[MetricSpec(name="revenue", type="mean")],
            design=Randomized(control_group="control"),
        )
        try:
            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / "moments.parquet"
                workflows.export_moments(*summary, path)
                replay_rows = pq.read_table(path).to_pylist()
        finally:
            summary[1].close()
        return builders.from_moments(
            replay_rows, metrics=specs, design=design(), plan=_OBSERVATIONAL_QUANTILE_PLAN
        )

    return ParityCase(
        id="observational_quantile_refused_at_the_readout_seam",
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_unit_panel": build_unit_panel,
            "from_moments": build_moments,
        },
        refusal_only=True,
        # Publishes/adopts a unit-day artifact on every run.
        slow=True,
    )


_OBSERVATIONAL_MULTIPLICITY_PLAN = AnalysisPlan(
    primary="revenue",
    secondaries=["signups"],
    guardrails=[ExperimentMetric(metric="errors", margin_abs=1.0)],
)


def _observational_multiplicity_case() -> ParityCase:
    """Observational role multiplicity: `revenue` primary, `signups`
    secondary, `errors` guardrail (`preferred_direction="decrease"`, full
    plan alpha, no family correction) under a declared IPTW-adjusted
    Observational design -- reuses `_observational_covariate_case`'s own
    dataset (`_observational_covariate_rows`) with `errors` promoted from
    secondary to guardrail. Moved here from `scripts/probe_capability_table.py`
    (`_row_observational_multiplicity`) so a regression on any attempted
    path fails a real test tier, not just a manually-run probe."""
    rows, units = _observational_covariate_rows()
    metric_def = {"type": "mean", "entity": "user_id", "aggregation": "sum"}
    defs_dict: dict[str, Any] = {
        "dialect": "duckdb",
        "fact_sources": [
            {
                "name": "events",
                "sql": "SELECT * FROM events",
                "timestamp_column": "event_at",
                "entities": ["user_id"],
                "facts": [
                    {"name": "exposure", "column": None},
                    {"name": "purchase_revenue", "column": "revenue"},
                    {"name": "purchase_errors", "column": "errors"},
                    {"name": "purchase_signups", "column": "signups"},
                ],
                "properties": [
                    {
                        "name": "tenure",
                        "column": "tenure",
                        "dtype": "float",
                        "as_of": "pre_exposure",
                    }
                ],
            }
        ],
        "exposures": [{"name": "enrolled", "fact": "exposure"}],
        "metrics": [
            {
                "name": "revenue",
                "fact": "purchase_revenue",
                "preferred_direction": "increase",
                **metric_def,
            },
            {
                "name": "signups",
                "fact": "purchase_signups",
                "preferred_direction": "increase",
                **metric_def,
            },
            {
                "name": "errors",
                "fact": "purchase_errors",
                "preferred_direction": "decrease",
                **metric_def,
            },
        ],
        "experiments": [
            {
                "name": "obs_exp",
                "exposure": "enrolled",
                "unit": "user_id",
                "control_group": "control",
                "start": "2025-01-01",
                "end": "2025-01-12",
                "plan": {
                    "primary": "revenue",
                    "secondaries": ["signups"],
                    "guardrails": [{"metric": "errors", "margin_abs": 1.0}],
                },
                "design": {
                    "mechanism": "observational",
                    "covariates": [{"property": "tenure", "source": "events"}],
                },
            }
        ],
    }
    specs = [
        MetricSpec(name="revenue", type="mean", preferred_direction="increase"),
        MetricSpec(name="signups", type="mean", preferred_direction="increase"),
        MetricSpec(name="errors", type="mean", preferred_direction="decrease"),
    ]

    def design() -> Observational:
        return Observational(
            control_group="control", adjustment=AdjustmentSet(covariates=("tenure",))
        )

    def frame() -> Any:
        return pd.DataFrame([{"user_id": uid, **unit} for uid, unit in units.items()])

    def build_definitions() -> Bound:
        con = ds.duckdb_connection(rows)
        analysis = make_binding(con, Definitions.model_validate(defs_dict), experiment="obs_exp")
        return _track_connection(analysis, con)

    def build_artifact() -> Bound:
        con = ds.duckdb_connection(rows)
        native = make_binding(con, Definitions.model_validate(defs_dict), experiment="obs_exp")
        return _publish_and_adopt(con, native, kinds=("unit_covariate",))

    def build_unit_summary() -> Bound:
        return builders.from_frame(
            frame(),
            shape="summary",
            unit="user_id",
            group="variant",
            metrics=specs,
            design=design(),
            plan=_OBSERVATIONAL_MULTIPLICITY_PLAN,
        )

    def build_unit_panel() -> Bound:
        panel = frame()
        panel["date"] = dt.date(2025, 1, 10)
        return builders.from_frame(
            panel,
            shape="panel",
            unit="user_id",
            group="variant",
            date="date",
            metrics=specs,
            design=design(),
            plan=_OBSERVATIONAL_MULTIPLICITY_PLAN,
        )

    def build_moments() -> Bound:
        summary = build_unit_summary()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "moments.parquet"
            workflows.export_moments(*summary, path)
            replay_rows = pq.read_table(path).to_pylist()
        summary[1].close()
        return builders.from_moments(
            replay_rows, metrics=specs, design=design(), plan=_OBSERVATIONAL_MULTIPLICITY_PLAN
        )

    return ParityCase(
        id="observational_multiplicity_primary_secondary_guardrail",
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_unit_panel": build_unit_panel,
            "from_moments": build_moments,
        },  # Publishes/adopts a unit-day artifact on every run.
        slow=True,
    )


def _observational_aipw_dml_case(
    *,
    warehouse_connection: Callable[[list[dict[str, Any]]], Any] = ds.duckdb_connection,
    dialect: str = "duckdb",
    default_sensitivity: bool = False,
) -> ParityCase:
    """AIPW and DML both depend on cross-fit fold assignment and unit-frame
    row order, unlike the default IPTW path `_observational_covariate_case`
    already covers -- exactly the methods whose cross-path agreement needs
    proving (AGENTS.md: 'Prove path parity, not path presence'). Reuses
    `_observational_covariate_case`'s dataset with `revenue` (primary)
    declared `decision_method=aipw` and `errors` (secondary) declared
    `decision_method=dml`; `signups` (secondary) stays default IPTW so a
    mixed-method row set is exercised too. from_moments is attempted and
    refuses by its own code, same as the sibling IPTW case."""
    rows, units = _observational_covariate_rows()
    revenue_methods = (
        {"sensitivity_methods": [{"name": "unadjusted"}]}
        if default_sensitivity
        else {"decision_method": {"name": "aipw"}}
    )
    metric_def = {"type": "mean", "entity": "user_id", "aggregation": "sum"}
    defs_dict: dict[str, Any] = {
        "dialect": dialect,
        "fact_sources": [
            {
                "name": "events",
                "sql": "SELECT * FROM events",
                "timestamp_column": "event_at",
                "entities": ["user_id"],
                "facts": [
                    {"name": "exposure", "column": None},
                    {"name": "purchase_revenue", "column": "revenue"},
                    {"name": "purchase_errors", "column": "errors"},
                    {"name": "purchase_signups", "column": "signups"},
                ],
                "properties": [
                    {
                        "name": "tenure",
                        "column": "tenure",
                        "dtype": "float",
                        "as_of": "pre_exposure",
                    }
                ],
            }
        ],
        "exposures": [{"name": "enrolled", "fact": "exposure"}],
        "metrics": [
            {"name": name, "fact": f"purchase_{name}", **metric_def}
            for name in ("revenue", "errors", "signups")
        ],
        "experiments": [
            {
                "name": "obs_exp",
                "exposure": "enrolled",
                "unit": "user_id",
                "control_group": "control",
                "start": "2025-01-01",
                "end": "2025-01-12",
                "plan": {
                    "primary": {"metric": "revenue", **revenue_methods},
                    "secondaries": [
                        {"metric": "errors", "decision_method": {"name": "dml"}},
                        "signups",
                    ],
                },
                "design": {
                    "mechanism": "observational",
                    "covariates": [{"property": "tenure", "source": "events"}],
                },
            }
        ],
    }
    specs = [
        MetricSpec.model_validate({"name": "revenue", "type": "mean", **revenue_methods}),
        MetricSpec(name="errors", type="mean", decision_method={"name": "dml"}),
        MetricSpec(name="signups", type="mean"),
    ]
    plan = AnalysisPlan(primary="revenue", secondaries=("errors", "signups"))

    def design() -> Observational:
        return Observational(
            control_group="control", adjustment=AdjustmentSet(covariates=("tenure",))
        )

    def frame() -> Any:
        return pd.DataFrame([{"user_id": uid, **unit} for uid, unit in units.items()])

    def build_definitions() -> Bound:
        con = warehouse_connection(rows)
        analysis = make_binding(con, Definitions.model_validate(defs_dict), experiment="obs_exp")
        return _track_connection(analysis, con)

    def build_artifact() -> Bound:
        con = warehouse_connection(rows)
        native = make_binding(con, Definitions.model_validate(defs_dict), experiment="obs_exp")
        return _publish_and_adopt(con, native, kinds=("unit_covariate",))

    def build_unit_summary() -> Bound:
        return builders.from_frame(
            frame(),
            shape="summary",
            unit="user_id",
            group="variant",
            metrics=specs,
            design=design(),
            plan=plan,
        )

    def build_unit_panel() -> Bound:
        panel = frame()
        panel["date"] = dt.date(2025, 1, 10)
        return builders.from_frame(
            panel,
            shape="panel",
            unit="user_id",
            group="variant",
            date="date",
            metrics=specs,
            design=design(),
            plan=plan,
        )

    def build_moments() -> Bound:
        summary = build_unit_summary()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "moments.parquet"
            workflows.export_moments(*summary, path)
            replay_rows = pq.read_table(path).to_pylist()
        summary[1].close()
        return builders.from_moments(replay_rows, metrics=specs, design=design(), plan=plan)

    return ParityCase(
        id=(
            "observational_default_with_unadjusted_sensitivity"
            if default_sensitivity
            else "observational_aipw_dml_covariate_adjusted"
        ),
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_unit_panel": build_unit_panel,
            "from_moments": build_moments,
        },  # Publishes/adopts a unit-day artifact on every run.
        slow=True,
    )


_CATEGORICAL_LEVELS = ("east", "west", "north")


def _observational_categorical_rows(
    *, missing_levels: bool = False
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Two arms; every unit carries a pre-exposure numeric ``tenure`` and a
    categorical ``region`` (modal ``east``) that both nudge its arm and its
    outcomes. Decoy ``region`` records before and after the pre-exposure one
    carry a level (``south``) absent from the truth, so a path resolving the
    wrong record would emit different rows. With *missing_levels*, the first
    five units of each arm have no pre-exposure ``region`` (NULL, never a
    level of its own); the unit is still enrolled and keeps its outcomes.
    Returns event rows plus per-unit truth."""
    import numpy as np

    rng = np.random.default_rng(23)
    exposure_at = dt.datetime(2025, 1, 10, 9)
    rows: list[dict[str, Any]] = []
    units: dict[str, dict[str, Any]] = {}
    seen: dict[str, int] = {"control": 0, "treatment": 0}
    for i in range(200):
        uid = f"u{i}"
        tenure = float(rng.normal(100, 15))
        region = _CATEGORICAL_LEVELS[int(rng.choice(3, p=(0.55, 0.30, 0.15)))]
        west, north = float(region == "west"), float(region == "north")
        score = 0.02 * (tenure - 100) + 0.5 * west - 0.4 * north + float(rng.normal(0, 1.0))
        arm = "treatment" if score > 0 else "control"
        treated = 1.0 if arm == "treatment" else 0.0
        missing = missing_levels and seen[arm] < 5
        seen[arm] += 1
        unit = {
            "variant": arm,
            "tenure": tenure,
            "region": None if missing else region,
            "revenue": 20.0
            + 0.05 * tenure
            + 1.5 * west
            - 0.8 * north
            + 2.0 * treated
            + float(rng.normal(0, 1)),
            "errors": 1.0
            + 0.01 * tenure
            + 0.2 * west
            - 0.1 * north
            + 0.1 * treated
            + float(rng.normal(0, 0.5)),
            "signups": 0.5
            + 0.002 * tenure
            + 0.1 * west
            + 0.3 * treated
            + float(rng.normal(0, 0.4)),
        }
        units[uid] = unit
        blank = {"revenue": None, "errors": None, "signups": None, "tenure": None, "region": None}
        rows.append(
            {
                "user_id": uid,
                "event_at": exposure_at,
                "event": "exposure",
                "experiment_id": "obs_cat",
                "group_id": arm,
                **blank,
            }
        )
        rows.append(
            {
                "user_id": uid,
                "event_at": exposure_at - dt.timedelta(days=14),
                "event": "profile",
                "experiment_id": None,
                "group_id": None,
                **{**blank, "tenure": tenure, "region": unit["region"]},
            }
        )
        rows.extend(
            {
                "user_id": uid,
                "event_at": exposure_at + dt.timedelta(days=days),
                "event": "profile",
                "experiment_id": None,
                "group_id": None,
                **{**blank, "tenure": other_tenure, "region": "south"},
            }
            for days, other_tenure in ((-21, float(50 + i * 17 % 37)), (1, float(500 + i * 7 % 53)))
        )
        rows.extend(
            {
                "user_id": uid,
                "event_at": exposure_at + dt.timedelta(hours=6),
                "event": f"purchase_{name}",
                "experiment_id": None,
                "group_id": None,
                **{**blank, name: unit[name]},
            }
            for name in ("revenue", "errors", "signups")
        )
        # After the declared end, so every unit's window is observed.
        rows.append(
            {
                "user_id": uid,
                "event_at": dt.datetime(2025, 1, 25),
                "event": "profile",
                "experiment_id": None,
                "group_id": None,
                **blank,
            }
        )
    return rows, units


def _observational_categorical_case(
    *,
    missing_levels: bool = False,
    warehouse_connection: Callable[[list[dict[str, Any]]], Any] = ds.duckdb_connection,
    dialect: str = "duckdb",
) -> ParityCase:
    """A categorical (string) adjustment covariate declared beside a numeric
    one on the ordinary `AdjustmentSet`, encoded inside every nuisance fit:
    `revenue` (primary) on the default IPTW path, `errors` (secondary) on
    AIPW and `signups` (secondary) on DML. from_definitions joins the string
    property as a string column, from_unit_day_artifact publishes it on the
    `unit_covariate_level` relation, and both must reproduce the dataframe
    oracle (from_unit_summary) and from_unit_panel row for row; from_moments
    is attempted and refuses by its own code, as in the numeric siblings.

    With *missing_levels*, ten units carry a NULL region. The frame
    constructors declare ``missing="impute-indicator"`` and keep every
    unit; the definitions grammar declares no missing policy, so
    from_definitions and from_unit_day_artifact resolve the default
    ``missing="refuse"`` and must refuse by the identification code that
    names the null -- proving the NULL reached them as a missing value, not
    as a level (a path serving ``"None"`` or dropping the unit would emit
    rows instead and fail the waiver)."""
    rows, units = _observational_categorical_rows(missing_levels=missing_levels)
    metric_def = {"type": "mean", "entity": "user_id", "aggregation": "sum"}
    defs_dict: dict[str, Any] = {
        "dialect": dialect,
        "fact_sources": [
            {
                "name": "events",
                "sql": "SELECT * FROM events",
                "timestamp_column": "event_at",
                "entities": ["user_id"],
                "facts": [
                    {"name": "exposure", "column": None},
                    {"name": "purchase_revenue", "column": "revenue"},
                    {"name": "purchase_errors", "column": "errors"},
                    {"name": "purchase_signups", "column": "signups"},
                ],
                "properties": [
                    {
                        "name": "tenure",
                        "column": "tenure",
                        "dtype": "float",
                        "as_of": "pre_exposure",
                    },
                    {
                        "name": "region",
                        "column": "region",
                        "dtype": "string",
                        "as_of": "pre_exposure",
                    },
                ],
            }
        ],
        "exposures": [{"name": "enrolled", "fact": "exposure"}],
        "metrics": [
            {"name": name, "fact": f"purchase_{name}", **metric_def}
            for name in ("revenue", "errors", "signups")
        ],
        "experiments": [
            {
                "name": "obs_cat",
                "exposure": "enrolled",
                "unit": "user_id",
                "control_group": "control",
                "start": "2025-01-01",
                "end": "2025-01-12",
                "plan": {
                    "primary": "revenue",
                    "secondaries": [
                        {"metric": "errors", "decision_method": {"name": "aipw"}},
                        {"metric": "signups", "decision_method": {"name": "dml"}},
                    ],
                },
                "design": {
                    "mechanism": "observational",
                    "covariates": [
                        {"property": "tenure", "source": "events"},
                        {"property": "region", "source": "events"},
                    ],
                },
            }
        ],
    }
    specs = [
        MetricSpec(name="revenue", type="mean"),
        MetricSpec(name="errors", type="mean", decision_method={"name": "aipw"}),
        MetricSpec(name="signups", type="mean", decision_method={"name": "dml"}),
    ]
    plan = AnalysisPlan(primary="revenue", secondaries=("errors", "signups"))

    def design() -> Observational:
        return Observational(
            control_group="control",
            adjustment=AdjustmentSet(
                covariates=("tenure", "region"),
                missing="impute-indicator" if missing_levels else "refuse",
            ),
        )

    def frame() -> Any:
        return pd.DataFrame([{"user_id": uid, **unit} for uid, unit in units.items()])

    def build_definitions() -> Bound:
        con = warehouse_connection(rows)
        analysis = make_binding(con, Definitions.model_validate(defs_dict), experiment="obs_cat")
        return _track_connection(analysis, con)

    def build_artifact() -> Bound:
        con = warehouse_connection(rows)
        native = make_binding(con, Definitions.model_validate(defs_dict), experiment="obs_cat")
        return _publish_and_adopt(con, native, kinds=("unit_covariate", "unit_covariate_level"))

    def build_unit_summary() -> Bound:
        return builders.from_frame(
            frame(),
            shape="summary",
            unit="user_id",
            group="variant",
            metrics=specs,
            design=design(),
            plan=plan,
        )

    def build_unit_panel() -> Bound:
        panel = frame()
        panel["date"] = dt.date(2025, 1, 10)
        return builders.from_frame(
            panel,
            shape="panel",
            unit="user_id",
            group="variant",
            date="date",
            metrics=specs,
            design=design(),
            plan=plan,
        )

    def build_moments() -> Bound:
        summary = build_unit_summary()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "moments.parquet"
            workflows.export_moments(*summary, path)
            replay_rows = pq.read_table(path).to_pylist()
        summary[1].close()
        return builders.from_moments(replay_rows, metrics=specs, design=design(), plan=plan)

    return ParityCase(
        id=(
            "observational_categorical_covariate_missing_levels"
            if missing_levels
            else "observational_categorical_covariate_adjusted"
        ),
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_unit_panel": build_unit_panel,
            "from_moments": build_moments,
        },  # Publishes/adopts a unit-day artifact on every run.
        slow=True,
    )


_NONPOSITIVE_MEAN_PLAN = AnalysisPlan(primary=["revenue"], secondaries=["refunds", "converted"])


def _nonpositive_mean_case() -> ParityCase:
    """`refunds` (secondary) has no `refund` events at all in treatment --
    the additive-only-row hazard `engine.py`'s `_nonpositive_mean_additive_row`
    covers: `lift=None`, `relative_unavailable_reason='nonpositive_arm_mean'`,
    a real `abs_diff`/`abs_lb`/`abs_ub`. `revenue` (primary) and `converted`
    (the other secondary) stay ordinary and positive in both arms. No CUPED
    covariate is declared, so -- unlike `_mean_ratio_conversion_cuped_case` --
    every non-switchback constructor is reachable and must match the
    additive row's full payload identically, not merely its presence."""
    rows = ds.nonpositive_mean_event_rows()
    defs_dict = ds.nonpositive_mean_definitions_dict(plan=_NONPOSITIVE_MEAN_PLAN)

    def build_definitions() -> Bound:
        con = ds.duckdb_connection(rows)
        analysis = make_binding(con, Definitions.model_validate(defs_dict), experiment="exp")
        return _track_connection(analysis, con)

    def build_artifact() -> Bound:
        con = ds.duckdb_connection(rows)
        native = make_binding(con, Definitions.model_validate(defs_dict), experiment="exp")
        return _publish_and_adopt(con, native)

    summary_metrics = [
        MetricSpec(name="revenue", type="mean", missing="zero", preferred_direction="increase"),
        MetricSpec(name="refunds", type="mean", missing="zero", preferred_direction="decrease"),
        MetricSpec(
            name="converted",
            type="conversion",
            preferred_direction="increase",
        ),
    ]

    def build_unit_summary() -> Bound:
        con = ds.duckdb_connection(rows)
        frame = ds.nonpositive_mean_summary_frame(con)
        con.disconnect()  # `frame` is already materialized; nothing below needs `con` alive
        return builders.from_frame(
            frame,
            shape="summary",
            unit="user_id",
            group="variant",
            control="control",
            metrics=summary_metrics,
            plan=_NONPOSITIVE_MEAN_PLAN,
        )

    def build_unit_panel() -> Bound:
        con = ds.duckdb_connection(rows)
        summary = ds.nonpositive_mean_summary_frame(con)
        con.disconnect()  # `summary`/`panel` are already materialized below
        panel = ds.nonpositive_mean_panel_frame(summary)
        return builders.from_frame(
            panel,
            shape="panel",
            unit="user_id",
            group="variant",
            date="date",
            control="control",
            metrics=summary_metrics,
            plan=_NONPOSITIVE_MEAN_PLAN,
        )

    def build_moments() -> Bound:
        con = ds.duckdb_connection(rows)
        frame = ds.nonpositive_mean_summary_frame(con)
        con.disconnect()  # `frame` is already materialized; nothing below needs `con` alive
        summary = builders.from_frame(
            frame,
            shape="summary",
            unit="user_id",
            group="variant",
            control="control",
            metrics=summary_metrics,
            plan=_NONPOSITIVE_MEAN_PLAN,
        )
        return _export_and_replay(
            summary,
            [
                MetricSpec(name="revenue", type="mean", preferred_direction="increase"),
                MetricSpec(name="refunds", type="mean", preferred_direction="decrease"),
                MetricSpec(name="converted", type="conversion", preferred_direction="increase"),
            ],
        )

    return ParityCase(
        id="nonpositive_mean_additive_row_matches_across_sources",
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_unit_panel": build_unit_panel,
            "from_moments": build_moments,
        },  # Publishes/adopts a unit-day artifact and exports/replays moments
        # on every run -- see _fixed_horizon_case's slow=True for why.
        slow=True,
    )


_CLUSTERED_NEGATIVE_MEAN_PLAN = AnalysisPlan(primary=["net_revenue"])


def _clustered_negative_mean_case(*, zero_treatment: bool = False) -> ParityCase:
    """A clustered, signed-mean ratio contrast -- the capability restored
    by moving the ratio positivity guard off the shared `ratio_moments`
    reducer and onto the log-scale `RatioVarianceModel.log_mean_se`
    (`increment/estimation/variance.py`): the clustered Fieller route
    never took a log in the first place, so it never needed that guard.
    Every control-arm store's `net_revenue` numerator total is negative;
    treatment-arm totals are positive unless testing zero relative variance.
    The point remains defined when its relative uncertainty is unavailable.

    `from_moments` is attempted and MUST raise, coded: exporting a
    clustered, non-Encouragement source's moments is a real, pre-existing
    SOURCE gap (`increment/sources.py`'s `export_source_moments`: "cluster
    transport requires a complete encouragement compliance payload") --
    verified live on this checkout, independent of ratio metrics or this
    fix. `from_unit_panel` is waived outright (not attempted): a
    per-day panel is collapsed to one row per unit before clustering could
    apply, and `Analysis.from_unit_panel(cluster=...)` refuses
    unconditionally with `evidence.cluster_unavailable`
    non-positive-arm-mean row above already waives for the same reason."""
    rows = ds.clustered_negative_mean_event_rows(zero_treatment=zero_treatment)
    plan = (
        AnalysisPlan(secondaries=["net_revenue"])
        if zero_treatment
        else _CLUSTERED_NEGATIVE_MEAN_PLAN
    )
    defs_dict = ds.clustered_negative_mean_definitions_dict(plan=plan)

    def build_definitions() -> Bound:
        con = ds.duckdb_connection(rows)
        analysis = make_binding(con, Definitions.model_validate(defs_dict), experiment="exp")
        return _track_connection(analysis, con)

    def build_artifact() -> Bound:
        con = ds.duckdb_connection(rows)
        native = make_binding(con, Definitions.model_validate(defs_dict), experiment="exp")
        return _publish_and_adopt(con, native)

    summary_metrics = [
        MetricSpec(
            name="net_revenue",
            type="ratio",
            numerator="revenue",
            denominator="sessions",
            preferred_direction="increase",
        ),
    ]

    def build_unit_summary() -> Bound:
        con = ds.duckdb_connection(rows)
        frame = ds.clustered_negative_mean_summary_frame(con)
        con.disconnect()  # `frame` is already materialized; nothing below needs `con` alive
        return builders.from_frame(
            frame,
            shape="summary",
            unit="user_id",
            group="variant",
            control="control",
            metrics=summary_metrics,
            cluster="cluster_id",
            plan=plan,
        )

    def build_moments() -> Bound:
        con = ds.duckdb_connection(rows)
        frame = ds.clustered_negative_mean_summary_frame(con)
        con.disconnect()  # `frame` is already materialized; nothing below needs `con` alive
        summary = builders.from_frame(
            frame,
            shape="summary",
            unit="user_id",
            group="variant",
            control="control",
            metrics=summary_metrics,
            cluster="cluster_id",
            plan=plan,
        )
        return _export_and_replay(
            summary,
            [
                MetricSpec(
                    name="net_revenue", type="ratio", numerator="revenue", denominator="sessions"
                )
            ],
        )

    return ParityCase(
        id=(
            "clustered_zero_relative_variance_preserves_point_and_additive_interval"
            if zero_treatment
            else "clustered_negative_control_mean_produces_a_fieller_set"
        ),
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_moments": build_moments,
        },  # Publishes/adopts a unit-day artifact and exports/replays moments
        # on every run -- see _fixed_horizon_case's slow=True for why.
        slow=True,
    )


def _clustered_assignment_integrity_case() -> ParityCase:
    rows = ds.clustered_negative_mean_event_rows()
    plan = AnalysisPlan(primary="net_revenue")
    definitions = ds.clustered_negative_mean_definitions_dict(plan=plan)
    summary_metrics = [
        MetricSpec(
            name="net_revenue",
            type="ratio",
            numerator="revenue",
            denominator="sessions",
            preferred_direction="increase",
        ),
    ]

    def build_definitions() -> Bound:
        con = ds.duckdb_connection(rows)
        return _track_connection(
            make_binding(con, Definitions.model_validate(definitions), experiment="exp"), con
        )

    def build_artifact() -> Bound:
        con = ds.duckdb_connection(rows)
        native = make_binding(con, Definitions.model_validate(definitions), experiment="exp")
        return _publish_and_adopt(con, native)

    def build_summary() -> Bound:
        con = ds.duckdb_connection(rows)
        frame = ds.clustered_negative_mean_summary_frame(con)
        con.disconnect()
        return builders.from_frame(
            frame,
            shape="summary",
            unit="user_id",
            group="variant",
            control="control",
            metrics=summary_metrics,
            cluster="cluster_id",
            plan=plan,
        )

    expected: list[tuple[Any, ...]] = []

    def probe(results: Any) -> None:
        metadata = getattr(results, "metadata", None)
        scope = getattr(metadata, "scope", None)
        by_source = getattr(scope, "by_source", None)
        assert by_source, "clustered readout must retain source-scope metadata"
        source_scope = next(iter(by_source.values()))
        assert source_scope.integrity
        assert source_scope.integrity[0].randomization_grain == "cluster"
        signature = (
            tuple(
                (
                    item.status,
                    item.analysis_population,
                    item.construction,
                    item.alpha,
                    None if item.observed is None else tuple(sorted(item.observed.items())),
                    None if item.expected is None else tuple(sorted(item.expected.items())),
                    item.randomization_grain,
                    item.code,
                    tuple(sorted(item.context.items())),
                )
                for item in source_scope.integrity
            ),
            tuple(
                (item.analysis_population, item.arms, item.source, item.complete)
                for item in source_scope.rosters
            ),
            tuple(sorted(source_scope.decision_complete_by_population.items())),
        )
        if expected:
            assert signature == expected[0]
        else:
            expected.append(signature)

    return ParityCase(
        id="clustered_assignment_integrity_scope",
        # Three ingress paths include artifact publication and clustered integrity reads.
        slow=True,
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_summary,
        },
        readout_probe=probe,
    )


def _cluster_export_refusal_case() -> ParityCase:
    """Keep direct clustered inference after every lossy export refuses."""
    base = _clustered_negative_mean_case()
    routes = {
        "from_definitions": "native",
        "from_unit_day_artifact": "artifact",
        "from_unit_summary": "frame",
    }

    def checked(build: Callable[[], Bound], source: str) -> Callable[[], Bound]:
        def construct() -> Bound:
            analysis = build()
            try:
                with tempfile.TemporaryDirectory() as directory:
                    destination = Path(directory) / "existing.parquet"
                    original = b"preserve the existing destination"
                    destination.write_bytes(original)
                    with pytest.raises(CodedError) as refused:
                        workflows.export_moments(*analysis, destination)
                    assert refused.value.code == "evidence.cluster_unavailable"
                    assert set(refused.value.context) == {
                        "constructor",
                        "requested",
                        "offered",
                        "route",
                    }
                    assert destination.read_bytes() == original
            except BaseException:
                _close_parity_binding(analysis)
                raise
            return analysis

        return construct

    return replace(
        base,
        id="audit-cluster-export-refusal",
        build={
            name: checked(build, routes[name]) if name in routes else build
            for name, build in base.build.items()
        },
    )


_ENCOURAGEMENT_ITT_DESIGN = Encouragement(
    control_group="control",
    uptake=UptakeSpec(fact="uptake"),
    exclusion_restriction=ExclusionRestriction(
        justification="uptake does not gate the conversion outcome"
    ),
)
_ENCOURAGEMENT_ITT_N_PER_ARM = 90


def _encouragement_itt_metrics() -> list[MetricSpec]:
    return [MetricSpec(name="converted", type="conversion", preferred_direction="increase")]


def _encouragement_itt_rows(n_per_arm: int = _ENCOURAGEMENT_ITT_N_PER_ARM) -> list[dict[str, Any]]:
    """Deterministic per-unit conversion/uptake rows. Control never takes
    up the encouragement (`uptake=0` for every control unit, matching a
    real encouragement design where only treatment is offered); treatment
    has a mixed uptake cohort. `converted` differs by arm so the ITT is
    non-degenerate. Neither column depends on the other's value per unit,
    keeping `uptake` a genuinely different random variable over the same
    units from `converted`."""
    rows: list[dict[str, Any]] = []
    for i in range(n_per_arm):
        rows.append(
            {
                "unit_id": f"c{i}",
                "group_id": "control",
                "converted": 0 if i % 3 == 0 else 1,
                "uptake": 0,
            }
        )
        rows.append(
            {
                "unit_id": f"t{i}",
                "group_id": "treatment",
                "converted": 0 if i % 2 == 0 else 1,
                "uptake": 1 if i % 3 == 0 else 0,
            }
        )
    return rows


def _encouragement_itt_frame(n_per_arm: int = _ENCOURAGEMENT_ITT_N_PER_ARM) -> pd.DataFrame:
    return pd.DataFrame(_encouragement_itt_rows(n_per_arm))


def _encouragement_itt_panel_frame(
    n_per_arm: int = _ENCOURAGEMENT_ITT_N_PER_ARM,
) -> pd.DataFrame:
    """A two-day panel (pre-exposure day zeroed; exposure day carrying the
    same per-unit totals `_encouragement_itt_frame` computed) built FROM
    the unit-summary rows, so panel and summary agree by construction --
    mirrors `dataset.unit_panel_frame`'s shape."""
    rows: list[dict[str, Any]] = []
    for r in _encouragement_itt_rows(n_per_arm):
        rows.append(
            {
                "unit_id": r["unit_id"],
                "group_id": r["group_id"],
                "date": dt.date(2025, 1, 10),
                "converted": 0,
                "uptake": 0,
            }
        )
        rows.append(
            {
                "unit_id": r["unit_id"],
                "group_id": r["group_id"],
                "date": dt.date(2025, 1, 11),
                "converted": r["converted"],
                "uptake": r["uptake"],
            }
        )
    return pd.DataFrame(rows)


def _encouragement_itt_event_rows(
    n_per_arm: int = _ENCOURAGEMENT_ITT_N_PER_ARM,
) -> list[dict[str, Any]]:
    """Event-log shape of `_encouragement_itt_rows`, on `dataset.py`'s
    shared `_row`/`duckdb_connection` convention: an exposure per unit, a
    `clicked` event for every unit with `uptake == 1`, and a `purchase`
    event for every unit with `converted == 1` (the `converted` metric is
    the presence of `purchase` in-window, same convention as
    `dataset.nonpositive_mean_definitions_dict`'s `converted` metric).
    Freshness padding on `purchase` mirrors `_encouragement_rows_for_parity`
    so the freshness bound reaches the declared experiment `end`."""
    rows: list[dict[str, Any]] = []
    for r in _encouragement_itt_rows(n_per_arm):
        rows.append(
            ds._row(
                r["unit_id"],
                _ENCOURAGEMENT_EXPOSURE_AT,
                "exposure",
                group_id=r["group_id"],
                experiment_id="exp",
            )
        )
        if r["uptake"]:
            rows.append(ds._row(r["unit_id"], _ENCOURAGEMENT_CLICK_AT, "clicked"))
        if r["converted"]:
            rows.append(ds._row(r["unit_id"], _ENCOURAGEMENT_PURCHASE_AT, "purchase"))
        rows.append(ds._row(r["unit_id"], _ENCOURAGEMENT_FRESHNESS_PAD_AT, "purchase", revenue=0.0))
    return rows


def _encouragement_itt_defs_dict(plan: AnalysisPlan | None = None) -> dict[str, Any]:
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
                    {"name": "clicked", "column": None},
                    {"name": "purchase", "column": None},
                ],
            }
        ],
        "exposures": [{"name": "assignment", "fact": "exposure"}],
        "metrics": [
            {
                "type": "conversion",
                "name": "converted",
                "entity": "user_id",
                "fact": "purchase",
                "window_days": 1,
                "preferred_direction": "increase",
            }
        ],
        "experiments": [
            {
                "name": "exp",
                "exposure": "assignment",
                "unit": "user_id",
                "start": "2025-01-10",
                "end": _ENCOURAGEMENT_EXPERIMENT_END.isoformat(),
                "control_group": "control",
                "allocation": {"control": 0.5, "treatment": 0.5},
                "plan": (plan or AnalysisPlan(primary="converted")).model_dump(mode="json"),
                "design": {
                    "mechanism": "encouragement",
                    "uptake": {"fact": "clicked"},
                    "exclusion_restriction": {
                        "justification": "uptake does not gate the conversion outcome"
                    },
                },
            }
        ],
    }


def _encouragement_itt_case(*, dense: bool = False) -> ParityCase:
    """The capability restored by dropping `_binomial_eligible`'s
    `arm.sum_d is None` clause and stripping uptake moments before
    `_infer_binomial_lift_result` reads the arm
    (`_without_unused_binomial_uptake`, `increment/estimation/engine.py`):
    an Encouragement design's ITT on a conversion metric must keep the
    exact independent-binomial route, identically across every applicable
    constructor. `from_switchback_panel` has no `design=` parameter at
    all.

    ``dense`` enlarges the arms past the dense-count threshold of a 0.2 alpha, where the
    default route is the delta-method one (`reference_kind="t"`, no `binomial_set`) on every
    applicable constructor; the small arms stay on the finite-sample route."""
    n_per_arm = 4 * _route_threshold() if dense else _ENCOURAGEMENT_ITT_N_PER_ARM
    itt_plan = (
        AnalysisPlan(primary="converted", alpha=_ROUTE_ALPHA)
        if dense
        else AnalysisPlan(primary="converted")
    )
    itt_defs = Definitions.model_validate(_encouragement_itt_defs_dict(itt_plan))
    expected_kind = "t" if dense else "binomial"

    def itt_probe(results: Any) -> None:
        (row,) = [row for row in results if row.estimand == "itt"]
        assert row.reference_kind == expected_kind
        assert (row.binomial_set is None) == dense

    def build_definitions() -> Bound:
        con = ds.duckdb_connection(_encouragement_itt_event_rows(n_per_arm))
        analysis = make_binding(con, itt_defs, experiment="exp")
        return _track_connection(analysis, con)

    def build_artifact() -> Bound:
        con = ds.duckdb_connection(_encouragement_itt_event_rows(n_per_arm))
        native = make_binding(con, itt_defs, experiment="exp")
        return _publish_and_adopt(con, native)

    def build_unit_summary() -> Bound:
        return builders.from_frame(
            _encouragement_itt_frame(n_per_arm),
            shape="summary",
            unit="unit_id",
            group="group_id",
            metrics=_encouragement_itt_metrics(),
            design=_ENCOURAGEMENT_ITT_DESIGN,
            uptake="uptake",
            plan=itt_plan,
        )

    def build_unit_panel() -> Bound:
        return builders.from_frame(
            _encouragement_itt_panel_frame(n_per_arm),
            shape="panel",
            unit="unit_id",
            group="group_id",
            date="date",
            metrics=_encouragement_itt_metrics(),
            design=_ENCOURAGEMENT_ITT_DESIGN,
            uptake="uptake",
            plan=itt_plan,
        )

    def build_moments() -> Bound:
        summary = build_unit_summary()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "moments.parquet"
            workflows.export_moments(*summary, path)
            rows = pq.read_table(path).to_pylist()
        replayed = builders.from_moments(
            rows,
            metrics=_encouragement_itt_metrics(),
            design=_ENCOURAGEMENT_ITT_DESIGN,
            plan=itt_plan,
        )
        summary[1].close()
        return replayed

    return ParityCase(
        id=(
            "encouragement_itt_dense_takes_the_delta_method_route"
            if dense
            else "encouragement_itt_keeps_binomial_reference_kind"
        ),
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_unit_panel": build_unit_panel,
            "from_moments": build_moments,
        },
        estimands=("itt",),
        readout_probe=itt_probe,
        # Exports/replays moments on every run -- see _fixed_horizon_case's
        # slow=True for why.
        slow=True,
    )


def _binary_breakout_ancillary_uptake_case(*, include_fact_only_unit: bool = False) -> ParityCase:
    """Preserve set-only and finite binary breakout rows beside uptake moments."""
    records, events = [], []
    for segment in ("zero_control", "positive_control"):
        for arm in ("control", "treatment"):
            for i in range(50):
                unit = f"{segment}-{arm}-{i}"
                converted = i < (
                    25 if arm == "treatment" else 10 if segment == "positive_control" else 0
                )
                uptake = arm == "treatment" and i < 25
                records.append(
                    {
                        "unit_id": unit,
                        "group_id": arm,
                        "store": segment,
                        "converted": int(converted),
                        "uptake": int(uptake),
                        "date": _ENCOURAGEMENT_PURCHASE_AT.date(),
                    }
                )
                events.append(
                    ds._row(
                        unit,
                        _ENCOURAGEMENT_EXPOSURE_AT,
                        "exposure",
                        group_id=arm,
                        experiment_id="exp",
                        store_id=segment,
                    )
                )
                if uptake:
                    events.append(
                        ds._row(unit, _ENCOURAGEMENT_CLICK_AT, "clicked", store_id=segment)
                    )
                if converted:
                    events.append(
                        ds._row(unit, _ENCOURAGEMENT_PURCHASE_AT, "purchase", store_id=segment)
                    )
    events.append(
        ds._row(
            "positive_control-treatment-49",
            _ENCOURAGEMENT_FRESHNESS_PAD_AT,
            "purchase",
            store_id="positive_control",
        )
    )
    if include_fact_only_unit:
        events.append(ds._row("freshness-only", _ENCOURAGEMENT_FRESHNESS_PAD_AT, "purchase"))
    definition = _encouragement_itt_defs_dict()
    definition["fact_sources"][0]["properties"] = [
        {"name": "store", "column": "store_id", "dtype": "string", "as_of": "static"}
    ]
    definition["experiments"][0]["breakouts"] = [{"property": "store"}]
    definitions = Definitions.model_validate(definition)
    plan = AnalysisPlan(primary="converted")
    specs = _encouragement_itt_metrics()

    def native(*, artifact: bool = False) -> Bound:
        con = ds.duckdb_connection(events)
        analysis = make_binding(con, definitions, experiment="exp")
        return _publish_and_adopt(con, analysis) if artifact else _track_connection(analysis, con)

    def summary() -> Bound:
        return builders.from_frame(
            pd.DataFrame(records),
            shape="summary",
            unit="unit_id",
            group="group_id",
            metrics=specs,
            design=_ENCOURAGEMENT_ITT_DESIGN,
            uptake="uptake",
            plan=plan,
            breakouts=["store"],
        )

    def panel() -> Bound:
        return builders.from_frame(
            pd.DataFrame(records),
            shape="panel",
            unit="unit_id",
            group="group_id",
            date="date",
            metrics=specs,
            design=_ENCOURAGEMENT_ITT_DESIGN,
            uptake="uptake",
            plan=plan,
            breakouts=["store"],
        )

    def replay() -> Bound:
        analysis = native()
        try:
            with tempfile.TemporaryDirectory() as directory:
                destination = Path(directory) / "moments.parquet"
                workflows.export_moments(*analysis, destination)
                rows = pq.read_table(destination).to_pylist()
            return builders.from_moments(
                rows,
                metrics=specs,
                design=definitions.experiments[0].resolved_design(),
                plan=plan,
            )
        finally:
            _close_parity_binding(analysis)

    def probe(results: Any) -> None:
        by_segment = {row.dimension_value: row for row in results if row.estimand == "itt"}
        assert set(by_segment) == {"zero_control", "positive_control"}
        for row in by_segment.values():
            assert row.excluded is None and row.reference_kind == "binomial"
            assert row.binomial_set is not None
        zero = by_segment["zero_control"]
        assert zero.lift is None
        assert_set_contains_finer_reference(zero.binomial_set)
        assert zero.binomial_set.upper is None
        positive = by_segment["positive_control"]
        assert positive.lift is not None and positive.lift.value == pytest.approx(1.5)

    return ParityCase(
        id=(
            "artifact-breakout-exposure-coverage"
            if include_fact_only_unit
            else "audit-binary-breakout-ancillary-uptake"
        ),
        build={
            "from_definitions": native,
            "from_unit_day_artifact": lambda: native(artifact=True),
            "from_unit_summary": summary,
            "from_unit_panel": panel,
            "from_moments": replay,
        },
        breakout_dimension="store",
        readout_probe=probe,
        slow=True,
    )


_QUANTILE_TIES_METRIC = MetricSpec(
    name="p90_latency", value_column="latency", type="quantile", quantile=0.9
)

_QUANTILE_TIES_DEFS_YAML = """
fact_sources:
  - name: events
    sql: SELECT * FROM events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - name: latency
        column: value
      - name: enrolled
        column: null
exposures:
  - name: assignment
    fact: enrolled
metrics:
  - name: p90_latency
    type: quantile
    quantile: 0.9
    entity: user_id
    fact: latency
    aggregation: sum
experiments:
  - name: exp
    exposure: assignment
    unit: user_id
    start: 2024-01-01T00:00:00
    end: 2024-01-08T00:00:00
    control_group: C
    plan: {secondaries: [p90_latency]}
"""


def _quantile_ties_event_table(n_per_arm: int = 200, seed: int = 3, *, family: bool = False) -> Any:
    import numpy as np
    import pyarrow as pa

    if family:
        baseline = np.arange(1.0, n_per_arm + 1.0)
        values = np.concatenate([baseline, baseline + 10.0, baseline])
        groups = ["C"] * n_per_arm + ["T"] * n_per_arm + ["T2"] * n_per_arm
        users = [f"{group}-{i}" for group in ("C", "T", "T2") for i in range(n_per_arm)]
    else:
        rng = np.random.default_rng(seed)
        # Repeated rounded values exercise tied order-statistic brackets.
        control = np.round(rng.lognormal(0.0, 0.5, n_per_arm) * 100) / 100
        treatment = np.round(rng.lognormal(0.0, 0.5, n_per_arm) * 100 * 1.2) / 100
        users = [f"c{i}" for i in range(n_per_arm)] + [f"t{i}" for i in range(n_per_arm)]
        groups = ["C"] * n_per_arm + ["T"] * n_per_arm
        values = np.concatenate([control, treatment])
    enroll_ts = np.datetime64("2024-01-02T00:00:00")
    metric_ts = np.datetime64("2024-01-08T01:00:00")
    rows: list[dict] = []
    for user, group, value in zip(users, groups, values, strict=True):
        common = {"user_id": user, "experiment_id": "exp", "group_id": group}
        rows.append(
            {
                **common,
                "ts": enroll_ts - np.timedelta64(1, "D"),
                "event": "latency",
                "value": 1000.0 if group == "T" else 100.0,
            }
        )
        rows.append({**common, "ts": enroll_ts, "event": "enrolled", "value": None})
        rows.append({**common, "ts": metric_ts, "event": "latency", "value": float(value)})
    return pa.Table.from_pylist(rows)


def _mixed_quantile_checkpoint_probes(
    summary_specs: list[MetricSpec],
    design: Randomized,
    checked_declaration: Callable[[Callable[[], Bound]], Bound],
) -> tuple[Callable[[Any], None], Callable[[str, Bound], None]]:
    def check_rows(readout: Any) -> None:
        (row,) = readout
        assert (row.metric, row.group_id, row.estimand) == ("purchase_rate", "treatment", "itt")
        lift = row.require_lift()
        assert lift.value is not None
        assert lift.value == pytest.approx(0.275)
        assert lift.lb is not None and lift.ub is not None
        assert lift.lb <= lift.value <= lift.ub
        assert row.sequential_result is not None

    def probe_checkpoint(constructor: str, analysis: Bound) -> None:
        from .comparison import nested_close

        def check_catalog(source: Bound) -> None:
            metrics = workflows.metrics(*source)
            assert [(m.name, m.type) for m in metrics] == [
                ("purchase_rate", "conversion"),
                ("p90_revenue", "quantile"),
            ], constructor
            assert getattr(metrics[1], "quantile", None) == 0.9
            with pytest.raises(CodedError) as refused:
                read(source, metrics=["p90_revenue"])
            assert refused.value.code == "sequential.route.unsupported", constructor

        check_catalog(analysis)
        snapshot = workflows.sequential_snapshot(*analysis)
        assert [(m.metric, m.law) for m in snapshot.registration.models] == [
            ("purchase_rate", "bernoulli")
        ]
        assert sorted((s.metric, s.group_id, s.n, s.successes) for s in snapshot.states) == [
            ("purchase_rate", "control", 60, 40),
            ("purchase_rate", "treatment", 60, 51),
        ], constructor
        expected = read(analysis, metrics=["purchase_rate"])
        check_rows(expected)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "checkpoint.parquet"
            if constructor == "from_moments":
                with pytest.raises(CodedError) as refused:
                    workflows.export_moments(*analysis, path)
                assert refused.value.code == "evidence.operation_unavailable"
                assert refused.value.context["requested"] == "export_moments"
                assert not path.exists()
                return
            workflows.export_moments(*analysis, path)
            (envelope,) = pq.read_table(path).to_pylist()
        assert envelope["record_kind"] == "sequential_checkpoint"
        assert envelope["moments_format"] == 10
        assert not {"metric", "group_id", "n", "sum", "sum_sq", "ref", "ref_den"} & envelope.keys()
        replay = checked_declaration(
            lambda: builders.from_moments([envelope], metrics=summary_specs, design=design)
        )
        try:
            check_catalog(replay)
            restored = workflows.sequential_snapshot(*replay)
            assert restored == snapshot, constructor
            actual = read(replay, metrics=["purchase_rate"])
            check_rows(actual)
            identity_fields = {"source_snapshot_id", "family_id"}
            assert nested_close(
                [row.model_dump(exclude=identity_fields) for row in expected],
                [row.model_dump(exclude=identity_fields) for row in actual],
            ), constructor
            assert [row.source_snapshot_id for row in expected] == [
                row.source_snapshot_id for row in actual
            ], constructor
            assert [getattr(row, "family_id", None) for row in expected] == [
                getattr(row, "family_id", None) for row in actual
            ], constructor
        finally:
            _close_parity_binding(replay)

    return check_rows, probe_checkpoint


def _mixed_quantile_declaration(build: Callable[[], Bound]) -> Bound:
    import warnings

    from tests.warning_codes import warning_codes

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", IncrementWarning)
        analysis = build()
    unexpected = set(warning_codes(caught)) - {"decision.family.quantile_always_valid_excluded"}
    if unexpected:
        _close_parity_binding(analysis)
        pytest.fail(f"unexpected declaration warning codes: {unexpected}")
    return analysis


def _sequential_mixed_quantile_catalog_case() -> ParityCase:
    """A conversion checkpoint retains an unmodeled quantile, never quantile moments."""
    from increment.frame import synthesise_metric
    from increment.semantics.sequential import SequentialRegistration
    from increment.sequential_source import frame_observation_mapping, sequential_definition_id

    rows = ds.event_rows() + _extra_treatment_purchases(11)
    plan = AnalysisPlan(
        primary="purchase_rate",
        secondaries=["p90_revenue"],
        inference={"kind": "always_valid"},
    )
    allocation = {"control": 0.5, "treatment": 0.5}
    design = Randomized(control_group="control", allocation=allocation)
    defs_dict = ds.definitions_dict(plan=plan, allocation=allocation)
    conversion = next(m for m in defs_dict["metrics"] if m["name"] == "purchase_rate")
    revenue = next(m for m in defs_dict["metrics"] if m["name"] == "revenue")
    defs_dict["metrics"] = [
        conversion,
        {
            **revenue,
            "name": "p90_revenue",
            "type": "quantile",
            "quantile": 0.9,
            "window_days": None,
        },
    ]
    defs_dict["experiments"][0]["n_pre_periods"] = 0
    declared = Definitions.model_validate(defs_dict)
    exp = declared.experiment("exp")
    assert exp is not None
    as_of = ds._EXPOSURE_AT.date() + dt.timedelta(days=1)
    summary_specs = [
        MetricSpec(
            name="purchase_rate",
            type="conversion",
            value_column="converted",
            preferred_direction="increase",
        ),
        MetricSpec(
            name="p90_revenue",
            type="quantile",
            quantile=0.9,
            value_column="revenue",
            missing="zero",
            preferred_direction="increase",
        ),
    ]
    panel_specs = [
        summary_specs[0].model_copy(update={"value_column": "purchase_rate", "window_days": 1}),
        summary_specs[1],
    ]

    def registered_plan(
        metrics: list[Any], mapping: Mapping[str, object], *, specs=()
    ) -> AnalysisPlan:
        # Automatic registration refuses a quantile catalog. Declare the conversion
        # law alone, then bind that immutable registration to the full source catalog.
        automatic = bind_automatic_sequential_plan(
            plan.model_copy(update={"secondaries": ()}),
            [metrics[0]],
            design=design,
            source_id="exp",
            source_mapping=mapping,
            transformations=specs[:1],
            path="frame" if specs else "warehouse",
        )
        assert automatic is not None and automatic.inference is not None
        assert automatic.inference.registration is not None
        registration = SequentialRegistration.model_validate(
            {
                **automatic.inference.registration.model_dump(),
                "definitions_id": sequential_definition_id(
                    metrics, design, source_mapping=mapping, transformations=specs
                ),
            }
        )
        return plan.model_copy(
            update={"inference": InferenceSpec(kind="always_valid", registration=registration)}
        )

    native_plan = registered_plan(
        list(declared.metrics),
        native_observation_mapping(declared, exp, on_mixed_assignment="error"),
    )
    defs = declared.model_copy(
        update={"experiments": (exp.model_copy(update={"plan": native_plan}),)}
    )

    def build_definitions() -> Bound:
        con = ds.duckdb_connection(rows)
        try:
            analysis = make_binding(con, defs, experiment="exp", plan=native_plan)
        except BaseException:
            con.disconnect()
            raise
        _mark_as_of(analysis, as_of)
        return _track_connection(analysis, con)

    def build_artifact() -> Bound:
        native = build_definitions()
        adopted = _publish_and_adopt(native_connection(bound_source(native[1])), native)
        _mark_as_of(adopted, as_of)
        return adopted

    def build_frame(*, panel: bool) -> Bound:
        con = ds.duckdb_connection(rows)
        try:
            frame: Any = (
                ds.sequential_unit_panel_frame(con) if panel else ds.unit_summary_frame(con)
            )
        finally:
            con.disconnect()
        specs = panel_specs if panel else summary_specs
        if panel:
            frame["purchase_rate"] = (frame["revenue"] > 0).astype(int)
        frame_plan = registered_plan(
            [synthesise_metric(spec) for spec in specs],
            frame_observation_mapping(
                unit="user_id",
                group="variant",
                date="date" if panel else None,
                exposure_date="exposure_date",
            ),
            specs=specs,
        )
        shape: dict[str, Any] = (
            {"shape": "panel", "date": "date"} if panel else {"shape": "summary"}
        )
        analysis = builders.from_frame(
            frame,
            unit="user_id",
            group="variant",
            design=design,
            metrics=specs,
            plan=frame_plan,
            experiment_id="exp",
            exposure_date="exposure_date",
            **shape,
        )
        if panel:
            _mark_as_of(analysis, as_of)
        return analysis

    def build_moments() -> Bound:
        summary = build_frame(panel=False)
        return _export_and_replay(summary, summary_specs)

    check_rows, probe_checkpoint = _mixed_quantile_checkpoint_probes(
        summary_specs, design, _mixed_quantile_declaration
    )

    return ParityCase(
        id="sequential-mixed-quantile-catalog-checkpoint",
        build={
            name: lambda build=build: _mixed_quantile_declaration(build)
            for name, build in {
                "from_definitions": build_definitions,
                "from_unit_day_artifact": build_artifact,
                "from_unit_summary": lambda: build_frame(panel=False),
                "from_unit_panel": lambda: build_frame(panel=True),
                "from_moments": build_moments,
            }.items()
        },
        metrics=("purchase_rate",),
        sequential=True,
        readout_probe=check_rows,
        source_probe=probe_checkpoint,
        slow=True,
    )


def _quantile_ties_case(
    *, family: bool = False, unselected_conversion_sibling: bool = False
) -> ParityCase:
    """Compare tied quantiles and threshold-sensitive families across raw-data paths."""
    import ibis
    import pyarrow as pa
    import yaml

    table = _quantile_ties_event_table(n_per_arm=100 if family else 200, family=family)
    metric = (
        MetricSpec(name="median", value_column="latency", type="quantile", quantile=0.5)
        if family
        else _QUANTILE_TIES_METRIC
    )
    plan = AnalysisPlan(secondaries=[metric.name], q=math.nextafter(1.0, 0.0) if family else 0.10)
    definition = yaml.safe_load(_QUANTILE_TIES_DEFS_YAML)
    definition["metrics"][0].update(name=metric.name, quantile=metric.quantile)
    metrics = [metric]
    if unselected_conversion_sibling:
        plan = AnalysisPlan(primary="mean_latency", secondaries=[metric.name, "converted"])
        definition["metrics"].extend(
            [
                {
                    "name": "mean_latency",
                    "type": "mean",
                    "entity": "user_id",
                    "fact": "latency",
                    "aggregation": "sum",
                },
                {
                    "name": "converted",
                    "type": "conversion",
                    "entity": "user_id",
                    "fact": "latency",
                },
            ]
        )
        metrics.extend(
            [
                MetricSpec(name="mean_latency", value_column="latency"),
                MetricSpec(name="converted", type="conversion"),
            ]
        )
    definition["experiments"][0]["plan"] = plan.model_dump(mode="json")
    definitions = Definitions.model_validate(definition)

    def build_definitions() -> Bound:
        con = ibis.duckdb.connect()
        con.create_table("events", table)
        analysis = make_binding(con, definitions, experiment="exp")
        return _track_connection(analysis, con)

    def build_artifact() -> Bound:
        con = ibis.duckdb.connect()
        con.create_table("events", table)
        native = make_binding(con, definitions, experiment="exp")
        return _publish_and_adopt(con, native)

    def _per_unit_frame() -> Any:
        import pyarrow.compute as pc

        latency_rows = table.filter(
            (pc.field("event") == "latency") & (pc.field("ts") >= dt.datetime(2024, 1, 2))
        )
        frame = latency_rows.select(["user_id", "group_id", "value"]).rename_columns(
            ["user_id", "group_id", "latency"]
        )
        if unselected_conversion_sibling:
            frame = frame.append_column("converted", pa.array([1] * len(frame)))
        return frame

    def build_unit_summary() -> Bound:
        return builders.from_frame(
            _per_unit_frame(),
            shape="summary",
            unit="user_id",
            group="group_id",
            control="C",
            metrics=metrics,
            plan=plan,
        )

    def build_unit_panel() -> Bound:
        per_unit = _per_unit_frame().to_pylist()
        panel_rows: list[dict] = []
        for r in per_unit:
            panel_rows.append(
                {
                    "user_id": r["user_id"],
                    "variant": r["group_id"],
                    "date": dt.date(2024, 1, 1),
                    "latency": 1000.0 if r["group_id"] == "T" else 100.0,
                }
            )
            panel_rows.append(
                {
                    "user_id": r["user_id"],
                    "variant": r["group_id"],
                    "date": dt.date(2024, 1, 2),
                    "latency": 0.0,
                }
            )
            panel_rows.append(
                {
                    "user_id": r["user_id"],
                    "variant": r["group_id"],
                    "date": dt.date(2024, 1, 8),
                    "latency": r["latency"],
                }
            )
        panel = pd.DataFrame(panel_rows)
        panel["enrolled_on"] = dt.date(2024, 1, 2)
        if unselected_conversion_sibling:
            panel["converted"] = 1
        return builders.from_frame(
            panel,
            shape="panel",
            unit="user_id",
            group="variant",
            date="date",
            exposure_date="enrolled_on",
            control="C",
            metrics=metrics,
            plan=plan,
        )

    def build_moments() -> Bound:
        # A quantile has no moments representation: `export()` itself
        # refuses before a from_moments cube could ever exist.
        experiment, resolver = build_unit_summary()
        with resolver, tempfile.TemporaryDirectory() as td:
            path = Path(td) / "m.parquet"
            workflows.export_moments(experiment, resolver, path)
        raise AssertionError("export should have refused before reaching this line")

    def check_selected_rows(readout: Any) -> None:
        assert {row.metric for row in readout} == {metric.name, "mean_latency"}
        for row in readout:
            assert row.require_lift().value is not None

    return ParityCase(
        id="audit-panel-pre-exposure-and-selection"
        if unselected_conversion_sibling
        else "audit-quantile-family"
        if family
        else "quantile_tied_rounded_outcomes",
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_unit_panel": build_unit_panel,
            "from_moments": build_moments,
        },
        metrics=(metric.name, "mean_latency") if unselected_conversion_sibling else None,
        readout_probe=check_selected_rows if unselected_conversion_sibling else None,
        require_selection=family,
        slow=family or unselected_conversion_sibling,
    )


def _inferred_null_metric_case() -> ParityCase:
    import pyarrow as pa

    rows = [
        row
        for row in ds.event_rows()
        if not (row["event"] == "purchase" and row["event_at"] == ds._PURCHASE_AT)
    ]
    plan = AnalysisPlan(primary="purchase_rate")
    definition = ds.definitions_dict(plan=plan)
    definition["metrics"] = [
        metric for metric in definition["metrics"] if metric["name"] == "purchase_rate"
    ]
    definitions = Definitions.model_validate(definition)
    specs = [
        MetricSpec(
            name="purchase_rate",
            type="conversion",
            value_column="converted",
            missing="zero",
            preferred_direction="increase",
        )
    ]

    def native(*, artifact: bool = False) -> Bound:
        con = ds.duckdb_connection(rows)
        analysis = make_binding(con, definitions, experiment="exp")
        return _publish_and_adopt(con, analysis) if artifact else _track_connection(analysis, con)

    def frame(*, panel: bool = False) -> Bound:
        con = ds.duckdb_connection(rows)
        summary = ds.unit_summary_frame(con)
        con.disconnect()
        if panel:
            data = pa.Table.from_pandas(
                ds.unit_panel_frame(summary)[["user_id", "variant", "date"]], preserve_index=False
            )
        else:
            data = summary.select(["user_id", "variant"])
        data = data.append_column("converted", pa.nulls(len(data)))
        shape: dict[str, Any] = (
            {"shape": "panel", "date": "date"} if panel else {"shape": "summary"}
        )
        return builders.from_frame(
            data,
            unit="user_id",
            group="variant",
            control="control",
            metrics=specs,
            plan=plan,
            **shape,
        )

    def replay() -> Bound:
        return _export_and_replay(
            native(),
            [MetricSpec(name="purchase_rate", type="conversion", preferred_direction="increase")],
        )

    def probe(results: Any) -> None:
        (row,) = results
        assert row.metric == "purchase_rate" and row.abs_diff == 0.0

    return ParityCase(
        id="audit-panel-missing-zero-inferred",
        build={
            "from_definitions": native,
            "from_unit_day_artifact": lambda: native(artifact=True),
            "from_unit_summary": frame,
            "from_unit_panel": lambda: frame(panel=True),
            "from_moments": replay,
        },
        readout_probe=probe,
        slow=True,
    )


def _neighboring_integer_switchback_binding() -> Bound:
    import polars as pl

    from increment.semantics.assignment import (
        IndependentBernoulliOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )
    from increment.semantics.unit_cycle import UnitCycleTApproximation

    rows = [
        {
            "unit": unit,
            "cycle": 0,
            "period": period,
            "step": 0,
            "arm": "control" if period == 0 else "treatment",
            "y": 2**53 + period * delta,
        }
        for unit, delta in (("a", 1), ("b", 2))
        for period in (0, 1)
    ]
    return builders.from_switchback_frame(
        pl.DataFrame(rows),
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="arm",
        metrics={"y": "mean"},
        identification=Randomized(
            control_group="control", allocation={"control": 0.5, "treatment": 0.5}
        ),
        assignment=SwitchbackAssignment(
            sequence=IndependentBernoulliOrder(probability_ct=0.5),
            window=SwitchbackWindow(washout_steps=0, observation_steps=1),
        ),
        contrast_references={"y": UnitCycleTApproximation()},
    )


def _switchback_neighboring_integer_case() -> ParityCase:
    from scipy.stats import t

    def probe(results: Any) -> None:
        (row,) = results
        assert row.estimate.value == pytest.approx(1.5)
        assert row.standard_error == pytest.approx(0.5)
        radius = 0.5 * t.isf(row.alpha / 2, 1)
        assert row.estimate.lb == pytest.approx(1.5 - radius)
        assert row.estimate.ub == pytest.approx(1.5 + radius)

    return ParityCase(
        id="audit-switchback-neighboring-integers",
        build={"from_switchback_panel": _neighboring_integer_switchback_binding},
        readout_probe=probe,
    )


_EXPLORATORY_SOURCE_LIMITED = "facade.analysis.exploratory_metrics_source_limited"
_EXPLORATORY_READS: dict[str, Callable[..., Any]] = {
    "run": lambda analysis, names: read(analysis, exploratory_metrics=names),
    "run_breakout": lambda analysis, names: read(analysis, "breakout", exploratory_metrics=names),
    "run_asof_lift": lambda analysis, names: read(analysis, "asof_lift", exploratory_metrics=names),
    "run_asof": lambda analysis, names: read(analysis, "asof", exploratory_metrics=names),
    "run_daily": lambda analysis, names: read(analysis, "daily", exploratory_metrics=names),
}


def _exploratory_metrics_case() -> ParityCase:
    """Added metrics are supported on ``from_definitions`` alone (the only ingress holding
    saved definitions to add from); every other ingress refuses with one shared code. The
    switchback ingress builds no case-wide fixture, so its refusal is probed beside the
    native one."""

    def refused(bound: Bound, *, switchback: bool = False) -> None:
        for name, reader in _EXPLORATORY_READS.items():
            with pytest.raises(CodedError) as caught:
                reader(bound, ["purchase_rate"])
            # A contrast source refuses every non-whole-window view before its options, and
            # a breakout view on this experiment, which declares no breakout, refuses before
            # its options too.
            expected_code = (
                "facade.analysis.contrast_unavailable"
                if switchback and name != "run"
                else "evidence.breakout_unavailable"
                if name == "run_breakout"
                else _EXPLORATORY_SOURCE_LIMITED
            )
            assert caught.value.code == expected_code
        with pytest.raises(CodedError) as caught:
            workflows.available_metrics(*bound)
        assert caught.value.code == _EXPLORATORY_SOURCE_LIMITED

    def probe(path: str, bound: Bound) -> None:
        if path != "from_definitions":
            refused(bound)
            return
        refused(_neighboring_integer_switchback_binding(), switchback=True)
        revenue = [metric for metric in workflows.metrics(*bound) if metric.name == "revenue"]
        narrowed = make_binding_like(
            bound[1],
            metrics=revenue,
            experiment=workflows.experiment_definition(*bound).model_copy(
                update={"plan": AnalysisPlan(secondaries=["revenue"])}
            ),
        )
        try:
            assert [metric.name for metric in workflows.available_metrics(*narrowed)] == [
                "purchase_rate",
                "rps",
                "revenue_cuped",
            ]
            rows = read(narrowed, metrics=[], exploratory_metrics=["purchase_rate", "rps"])
            assert [row.metric for row in rows] == ["purchase_rate", "rps"]
            assert {row.role for row in rows} == {"exploratory"}
            assert [row.metric for row in read(narrowed, exploratory_metrics=["rps"])] == [
                "revenue",
                "rps",
            ]
            with pytest.raises(CodedError) as caught:
                read(narrowed, exploratory_metrics=["revenue"])
            assert caught.value.code == "facade.analysis_config.exploratory_metric_unavailable"
        finally:
            narrowed[1].close()

    return replace(
        _mean_ratio_conversion_cuped_case(), id="exploratory-metrics", source_probe=probe
    )


def _encouragement_multi_metric_breakout_case() -> ParityCase:
    from increment.breakout.estimates import BreakoutEstimates
    from increment.breakout.heterogeneity import segment_heterogeneity
    from increment.breakout.rollout import segment_rollout_recommendation

    records, events = [], []
    for arm in ("control", "treatment"):
        for i in range(1, 41):
            unit = f"{arm}-{i}"
            store = "A" if i % 2 else "B"
            clicked = arm == "treatment" and i <= (16 if i % 2 else 24)
            revenue = _encouragement_revenue(i, clicked=clicked)
            records.append(
                {
                    "user_id": unit,
                    "group": arm,
                    "store": store,
                    "clicked": int(clicked),
                    "revenue": revenue,
                    "sales": 2 * revenue,
                    "day": _ENCOURAGEMENT_PURCHASE_AT.date(),
                }
            )
            events.extend(
                [
                    ds._row(
                        unit,
                        _ENCOURAGEMENT_EXPOSURE_AT,
                        "exposure",
                        group_id=arm,
                        experiment_id="exp",
                        store_id=store,
                    ),
                    ds._row(
                        unit,
                        _ENCOURAGEMENT_PURCHASE_AT,
                        "purchase",
                        revenue=revenue,
                        store_id=store,
                    ),
                    ds._row(
                        unit,
                        _ENCOURAGEMENT_PURCHASE_AT,
                        "sales",
                        latency=2 * revenue,
                        store_id=store,
                    ),
                    ds._row(
                        unit,
                        _ENCOURAGEMENT_FRESHNESS_PAD_AT,
                        "purchase",
                        revenue=0.0,
                        store_id=store,
                    ),
                    ds._row(
                        unit, _ENCOURAGEMENT_FRESHNESS_PAD_AT, "sales", latency=0.0, store_id=store
                    ),
                ]
            )
            if clicked:
                events.append(ds._row(unit, _ENCOURAGEMENT_CLICK_AT, "clicked", store_id=store))
    plan = AnalysisPlan(secondaries=["revenue", "sales"])
    definition = _encouragement_defs_dict(plan)
    definition["fact_sources"][0]["facts"].append({"name": "sales", "column": "latency"})
    definition["fact_sources"][0]["properties"] = [
        {"name": "store", "column": "store_id", "dtype": "string", "as_of": "static"}
    ]
    definition["metrics"].append({**definition["metrics"][0], "name": "sales", "fact": "sales"})
    definition["experiments"][0]["breakouts"] = [{"property": "store"}]
    definitions = Definitions.model_validate(definition)
    experiment = definitions.experiment("exp")
    assert experiment is not None
    design = experiment.resolved_design()
    specs = [MetricSpec(name=name, preferred_direction="increase") for name in ("revenue", "sales")]

    def native(*, artifact: bool = False) -> Bound:
        con = ds.duckdb_connection(events)
        analysis = make_binding(con, definitions, experiment="exp")
        return _publish_and_adopt(con, analysis) if artifact else _track_connection(analysis, con)

    def summary() -> Bound:
        return builders.from_frame(
            pd.DataFrame(records),
            shape="summary",
            unit="user_id",
            group="group",
            metrics=specs,
            design=design,
            uptake="clicked",
            plan=plan,
            breakouts=["store"],
        )

    def panel() -> Bound:
        return builders.from_frame(
            pd.DataFrame(records),
            shape="panel",
            unit="user_id",
            group="group",
            date="day",
            metrics=specs,
            design=design,
            uptake="clicked",
            plan=plan,
            breakouts=["store"],
        )

    def replay() -> Bound:
        analysis = native()
        try:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "moments.parquet"
                workflows.export_moments(*analysis, path)
                rows = pq.read_table(path).to_pylist()
            return builders.from_moments(rows, metrics=specs, design=design, plan=plan)
        finally:
            _close_parity_binding(analysis)

    def probe(results: Any) -> None:
        assert {row.metric for row in results} == {"revenue", "sales"}
        pooled, _ = segment_heterogeneity(results)
        compliance = [
            row for row in pooled if row.estimand == "compliance" and row.scale == "absolute"
        ]
        assert {row.metric for row in compliance} == {"revenue", "sales"}
        for row in compliance:
            assert row.k == 2 and row.pooled.value == pytest.approx(0.5)
        assert any(row.estimand == "itt" and row.scale == "relative" for row in pooled)
        absolute = BreakoutEstimates([row for row in results if row.value_scale == "absolute"])
        recommendations, segments = segment_rollout_recommendation(absolute)
        assert not recommendations and not segments

    return ParityCase(
        id="audit-encouragement-multi-metric-breakout",
        build={
            "from_definitions": native,
            "from_unit_day_artifact": lambda: native(artifact=True),
            "from_unit_summary": summary,
            "from_unit_panel": panel,
            "from_moments": replay,
        },
        breakout_dimension="store",
        readout_probe=probe,
        slow=True,
    )


# A control arm above the 4,000,000 units the exact binomial route once refused, against a
# small treatment arm: from there `armstats.binary_counts` checks the Bernoulli second moment
# against the rounding bound of the arm's units, and each ingress builds that moment its own
# way. One large arm keeps the build within bounded memory and time.
_CEILING_CONTROL_UNITS = 4_000_001
_CEILING_TREATMENT_UNITS = 4_000
_CEILING_CONTROL_CONVERSIONS = 4_000
_CEILING_TREATMENT_CONVERSIONS = 80

_CEILING_DEFS_YAML = """
fact_sources:
  - name: events
    sql: SELECT * FROM events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - name: converted
        column: value
      - name: enrolled
        column: null
exposures:
  - name: assignment
    fact: enrolled
metrics:
  - name: conversion
    type: conversion
    entity: user_id
    fact: converted
    window_days: 7
experiments:
  - name: exp
    exposure: assignment
    unit: user_id
    start: 2024-01-01T00:00:00
    end: 2024-01-20T00:00:00
    control_group: control
    plan: {secondaries: [conversion]}
"""


def _ceiling_scale_connection() -> Any:
    """DuckDB holding one enrollment per unit and one conversion event per converter, generated
    inside the database so no row exists in Python; a conversion event past the window pads the
    data's freshness. With two threads the analysis queries run out of memory at 768MB; a 1GB
    limit, spilling to a private directory, keeps the database below the memory the frame
    ingresses need without slowing the queries."""
    import atexit

    import ibis

    spill = tempfile.TemporaryDirectory(prefix="increment-parity-spill-")
    atexit.register(spill.cleanup)
    con = ibis.duckdb.connect(memory_limit="1GB", threads=2, temp_directory=spill.name)
    n_c, n_t = _CEILING_CONTROL_UNITS, _CEILING_TREATMENT_UNITS
    c_conv, t_conv = _CEILING_CONTROL_CONVERSIONS, _CEILING_TREATMENT_CONVERSIONS
    con.raw_sql(
        f"""
        CREATE TABLE events AS
        SELECT i AS user_id, 'exp' AS experiment_id, 'control' AS group_id,
               TIMESTAMP '2024-01-02 00:00:00' AS ts, 'enrolled' AS event,
               CAST(NULL AS DOUBLE) AS value
        FROM range({n_c}) t(i)
        UNION ALL
        SELECT i + {n_c}, 'exp', 'treatment', TIMESTAMP '2024-01-02 00:00:00', 'enrolled',
               CAST(NULL AS DOUBLE)
        FROM range({n_t}) t(i)
        UNION ALL
        SELECT i, 'exp', 'control', TIMESTAMP '2024-01-03 00:00:00', 'converted', 1.0
        FROM range({c_conv}) t(i)
        UNION ALL
        SELECT i + {n_c}, 'exp', 'treatment', TIMESTAMP '2024-01-03 00:00:00', 'converted', 1.0
        FROM range({t_conv}) t(i)
        UNION ALL
        SELECT 0, 'exp', 'control', TIMESTAMP '2024-01-19 00:00:00', 'converted', 0.0
        """
    )
    return con


def _ceiling_scale_frame() -> Any:
    import numpy as np
    import pyarrow as pa

    n_c, n_t = _CEILING_CONTROL_UNITS, _CEILING_TREATMENT_UNITS
    units = np.arange(n_c + n_t, dtype=np.int64)
    converted = np.zeros(units.size, np.int8)
    converted[:_CEILING_CONTROL_CONVERSIONS] = 1
    converted[n_c : n_c + _CEILING_TREATMENT_CONVERSIONS] = 1
    group = pa.array(np.where(units < n_c, "control", "treatment"))
    return pa.table({"user_id": units, "group_id": group, "conversion": converted})


def _exact_binomial_beyond_the_former_arm_ceiling_case() -> ParityCase:
    """The exact binomial route on a control arm of 4,000,001 units reaches the same counts, and
    so the same interval, through every ingress that builds its moments differently: a
    warehouse aggregation (definitions, unit-day artifact), a per-unit frame (summary, panel)
    and an exported moments cube."""
    import numpy as np
    import pyarrow as pa
    import yaml

    metric = MetricSpec(name="conversion", type="conversion")
    plan = AnalysisPlan(secondaries=["conversion"])
    definition = yaml.safe_load(_CEILING_DEFS_YAML)
    definition["experiments"][0]["plan"] = plan.model_dump(mode="json")
    definitions = Definitions.model_validate(definition)

    def build_definitions() -> Bound:
        con = _ceiling_scale_connection()
        return _track_connection(make_binding(con, definitions, experiment="exp"), con)

    def build_artifact() -> Bound:
        con = _ceiling_scale_connection()
        return _publish_and_adopt(con, make_binding(con, definitions, experiment="exp"))

    def build_unit_summary() -> Bound:
        return builders.from_frame(
            _ceiling_scale_frame(),
            shape="summary",
            unit="user_id",
            group="group_id",
            control="control",
            metrics=[metric],
            plan=plan,
        )

    def build_unit_panel() -> Bound:
        frame = _ceiling_scale_frame()
        days = np.full(frame.num_rows, (dt.date(2024, 1, 3) - dt.date(1970, 1, 1)).days, np.int32)
        panel = frame.append_column("date", pa.array(days, pa.date32()))
        panel = panel.append_column("enrolled_on", pa.array(days - 1, pa.date32()))
        return builders.from_frame(
            panel,
            shape="panel",
            unit="user_id",
            group="group_id",
            date="date",
            exposure_date="enrolled_on",
            control="control",
            metrics=[metric],
            plan=plan,
        )

    def build_moments() -> Bound:
        return _export_and_replay(build_unit_summary(), [metric])

    def probe(results: Any) -> None:
        (row,) = [r for r in results if r.metric == "conversion"]
        assert row.reference_kind == "binomial"
        assert row.binomial_set is not None
        counts = (row.binomial_set.x_c, row.binomial_set.n_c)
        assert counts == (_CEILING_CONTROL_CONVERSIONS, _CEILING_CONTROL_UNITS)
        counts = (row.binomial_set.x_t, row.binomial_set.n_t)
        assert counts == (_CEILING_TREATMENT_CONVERSIONS, _CEILING_TREATMENT_UNITS)

    return ParityCase(
        id="exact_binomial_beyond_the_former_arm_ceiling",
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_unit_panel": build_unit_panel,
            "from_moments": build_moments,
        },
        readout_probe=probe,
        slow=True,
        marks=(
            pytest.mark.numerical_certification,
            pytest.mark.stress,
            pytest.mark.timeout(0 if os.environ.get("GITHUB_ACTIONS") == "true" else 180),
        ),
    )


# A conversion plan's two-sided alpha of 0.2 puts a 0.1 tail on each side, where
# `dense_min_count` is its smallest (the floor): the cases below straddle that threshold with
# arms of a few hundred units instead of thousands.
_ROUTE_ALPHA = 0.2


def _route_threshold() -> int:
    return dense_min_count(_ROUTE_ALPHA / 2)


_ROUTE_FAMILY_SIZE = 8


def _route_family_threshold() -> int:
    """The threshold of a metric in the BH family of `_conversion_route_case`: every row is
    routed at its own level, the plan's 0.1 tail, whatever level the family reads it at."""
    return _route_threshold()


def _route_n_per_arm() -> int:
    return 3 * _route_family_threshold()


def _route_conversions() -> dict[str, tuple[int, int, Literal["t", "binomial"]]]:
    """Per metric: control successes, treatment successes, and the route label
    (`reference_kind`) the count rule assigns at the row's own level, as literal offsets from
    that threshold ``m``: the sparsest of the four success and failure counts is ``m - 1``,
    ``m`` or ``m + 1``, on the control success side and on its failure side, beside dense and
    sparse neighbors. The arms differ by one unit, so no row is a BH discovery and every row
    keeps its nominal pass; a delta row carries its counts and composite p-value."""
    m, n = _route_family_threshold(), _route_n_per_arm()
    return {
        "dense": (n // 2, n // 2 + 1, "t"),
        "successes_one_below": (m - 1, m, "binomial"),
        "successes_at": (m, m + 1, "t"),
        "successes_one_above": (m + 1, m + 2, "t"),
        "failures_one_below": (n - (m - 1), n - m, "binomial"),
        "failures_at": (n - m, n - (m + 1), "t"),
        "sparse": (12, 13, "binomial"),
        "zero_control": (0, 1, "binomial"),
    }


def _route_unit_rows() -> list[dict[str, Any]]:
    n = _route_n_per_arm()
    counts = _route_conversions()
    rows: list[dict[str, Any]] = []
    for i in range(n):
        for group, column in (("control", 0), ("treatment", 1)):
            rows.append(
                {
                    "unit_id": f"{group[0]}{i}",
                    "group_id": group,
                    **{name: int(i < spec[column]) for name, spec in counts.items()},
                }
            )
    return rows


def _route_metric_specs() -> list[MetricSpec]:
    return [
        MetricSpec(name=name, type="conversion", preferred_direction="increase")
        for name in _route_conversions()
    ]


def _route_event_rows() -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for row in _route_unit_rows():
        events.append(
            ds._row(
                row["unit_id"],
                _ENCOURAGEMENT_EXPOSURE_AT,
                "exposure",
                group_id=row["group_id"],
                experiment_id="exp",
            )
        )
        for name in _route_conversions():
            if row[name]:
                events.append(ds._row(row["unit_id"], _ENCOURAGEMENT_PURCHASE_AT, name))
        events.append(ds._row(row["unit_id"], _ENCOURAGEMENT_FRESHNESS_PAD_AT, "pad"))
    return events


def _route_defs_dict() -> dict[str, Any]:
    names = list(_route_conversions())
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
                    {"name": "pad", "column": None},
                    *({"name": name, "column": None} for name in names),
                ],
            }
        ],
        "exposures": [{"name": "assignment", "fact": "exposure"}],
        "metrics": [
            {
                "type": "conversion",
                "name": name,
                "entity": "user_id",
                "fact": name,
                "window_days": 1,
                "preferred_direction": "increase",
            }
            for name in names
        ],
        "experiments": [
            {
                "name": "exp",
                "exposure": "assignment",
                "unit": "user_id",
                "start": "2025-01-10",
                "end": _ENCOURAGEMENT_EXPERIMENT_END.isoformat(),
                "control_group": "control",
                "allocation": {"control": 0.5, "treatment": 0.5},
                "plan": AnalysisPlan(
                    alpha=_ROUTE_ALPHA, q=_ROUTE_ALPHA, secondaries=tuple(names)
                ).model_dump(mode="json"),
            }
        ],
    }


def _conversion_route_case() -> ParityCase:
    """Conversion counts one below, at and one above the dense threshold, on the success and
    the failure side, plus dense and sparse neighbors: every ingress must route each metric the
    same way and report the same interval and p-value, with the route label the count rule
    assigns (`reference_kind="t"` dense, `"binomial"` otherwise). A delta-method row is a
    function of its counts alone, so every ingress, whichever way its producer rounds the
    arms' stored moments, reports the very interval the planner's pair decision uses."""
    assert len(_route_conversions()) == _ROUTE_FAMILY_SIZE
    definitions = Definitions.model_validate(_route_defs_dict())
    plan = AnalysisPlan(alpha=_ROUTE_ALPHA, q=_ROUTE_ALPHA, secondaries=tuple(_route_conversions()))
    frame = pd.DataFrame(_route_unit_rows())
    metrics = _route_metric_specs()

    def build_definitions() -> Bound:
        con = ds.duckdb_connection(_route_event_rows())
        return _track_connection(make_binding(con, definitions, experiment="exp"), con)

    def build_artifact() -> Bound:
        con = ds.duckdb_connection(_route_event_rows())
        return _publish_and_adopt(con, make_binding(con, definitions, experiment="exp"))

    def build_unit_summary() -> Bound:
        return builders.from_frame(
            frame,
            shape="summary",
            unit="unit_id",
            group="group_id",
            control="control",
            metrics=metrics,
            plan=plan,
        )

    def build_unit_panel() -> Bound:
        panel_rows: list[dict[str, Any]] = []
        for record in frame.to_dict("records"):
            panel_rows.append(
                {
                    **{key: record[key] for key in ("unit_id", "group_id")},
                    "date": dt.date(2025, 1, 10),
                    **dict.fromkeys(_route_conversions(), 0),
                }
            )
            panel_rows.append(
                {
                    **{key: record[key] for key in ("unit_id", "group_id")},
                    "date": dt.date(2025, 1, 11),
                    **{name: record[name] for name in _route_conversions()},
                }
            )
        return builders.from_frame(
            pd.DataFrame(panel_rows),
            shape="panel",
            unit="unit_id",
            group="group_id",
            date="date",
            control="control",
            metrics=metrics,
            plan=plan,
        )

    def build_moments() -> Bound:
        return _export_and_replay(
            build_unit_summary(),
            [
                MetricSpec(name=name, type="conversion", preferred_direction="increase")
                for name in _route_conversions()
            ],
        )

    def probe(results: Any) -> None:
        expected = {name: spec[2] for name, spec in _route_conversions().items()}
        rows = {row.metric: row for row in results if row.group_id == "treatment"}
        assert set(rows) == set(expected)
        for name, kind in expected.items():
            row = rows[name]
            assert row.reference_kind == kind, name
            assert (row.binomial_set is None) == (kind == "t"), name
            assert row.scale == ("log" if kind == "t" else "linear"), name
            if kind == "t":
                x_c, x_t, _ = _route_conversions()[name]
                n = _route_n_per_arm()
                assert row.lift is not None
                assert (row.lift.lb, row.lift.ub) == delta_interval(
                    x_c, n, x_t, n, tail=_ROUTE_ALPHA / 2, alternative="two-sided"
                ), name
                assert row.delta_evidence is not None, name
                assert row.delta_evidence.counts == (x_c, n, x_t, n), name

    return ParityCase(
        id="conversion_route_straddles_the_dense_threshold",
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_unit_panel": build_unit_panel,
            "from_moments": build_moments,
        },
        readout_probe=probe,
        slow=True,
    )


def _route_segment_counts() -> dict[str, tuple[int, int, int, Literal["t", "binomial"]]]:
    """Per store segment: units per arm, control and treatment successes, and the route label.
    One conversion metric spans dense, sparse and threshold-straddling segments. The breakout
    is a BH family of its four segments; every row is still routed at its own level, the 0.1
    tail, and the straddling counts are offsets from that threshold."""
    m = dense_min_count(_ROUTE_ALPHA / 2)
    n = 3 * m
    # The arms differ by one unit, so no row is a BH discovery and every row keeps its nominal
    # pass (a discovery is re-estimated at its own FCR level).
    return {
        "dense_store": (n, n // 2, n // 2 + 1, "t"),
        "edge_below_store": (n, m - 1, m, "binomial"),
        "edge_at_store": (n, m, m + 1, "t"),
        "sparse_store": (80, 10, 11, "binomial"),
    }


def _conversion_route_breakout_case() -> ParityCase:
    """A conversion metric with dense, sparse and threshold-straddling store segments: the
    route is chosen per segment row from that segment's own counts, identically on every
    breakout-capable ingress, and the dense segments of the same metric are contrastable."""
    records: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    for store, (n, x_c, x_t, _) in _route_segment_counts().items():
        for group, successes in (("control", x_c), ("treatment", x_t)):
            for i in range(n):
                unit = f"{store}-{group}-{i}"
                converted = i < successes
                records.append(
                    {
                        "unit_id": unit,
                        "group_id": group,
                        "store": store,
                        "converted": int(converted),
                        "date": _ENCOURAGEMENT_PURCHASE_AT.date(),
                    }
                )
                events.append(
                    ds._row(
                        unit,
                        _ENCOURAGEMENT_EXPOSURE_AT,
                        "exposure",
                        group_id=group,
                        experiment_id="exp",
                        store_id=store,
                    )
                )
                if converted:
                    events.append(
                        ds._row(unit, _ENCOURAGEMENT_PURCHASE_AT, "purchase", store_id=store)
                    )
    events.append(
        ds._row(
            "dense_store-treatment-0",
            _ENCOURAGEMENT_FRESHNESS_PAD_AT,
            "purchase",
            store_id="dense_store",
        )
    )
    definition = _encouragement_itt_defs_dict()
    definition["fact_sources"][0]["properties"] = [
        {"name": "store", "column": "store_id", "dtype": "string", "as_of": "static"}
    ]
    experiment = definition["experiments"][0]
    experiment["breakouts"] = [{"property": "store"}]
    experiment["plan"] = AnalysisPlan(
        primary="converted", alpha=_ROUTE_ALPHA, q=_ROUTE_ALPHA
    ).model_dump(mode="json")
    del experiment["design"]
    definitions = Definitions.model_validate(definition)
    plan = AnalysisPlan(primary="converted", alpha=_ROUTE_ALPHA, q=_ROUTE_ALPHA)
    specs = _encouragement_itt_metrics()

    def native(*, artifact: bool = False) -> Bound:
        con = ds.duckdb_connection(events)
        analysis = make_binding(con, definitions, experiment="exp")
        return _publish_and_adopt(con, analysis) if artifact else _track_connection(analysis, con)

    def summary() -> Bound:
        return builders.from_frame(
            pd.DataFrame(records),
            shape="summary",
            unit="unit_id",
            group="group_id",
            control="control",
            metrics=specs,
            plan=plan,
            breakouts=["store"],
        )

    def panel() -> Bound:
        return builders.from_frame(
            pd.DataFrame(records),
            shape="panel",
            unit="unit_id",
            group="group_id",
            date="date",
            control="control",
            metrics=specs,
            plan=plan,
            breakouts=["store"],
        )

    def probe(results: Any) -> None:
        by_segment = {row.dimension_value: row for row in results}
        expected = _route_segment_counts()
        assert set(by_segment) == set(expected)
        for store, (_, _, _, kind) in expected.items():
            row = by_segment[store]
            assert row.excluded is None, store
            assert row.reference_kind == kind, store
            assert (row.binomial_set is None) == (kind == "t"), store

    return ParityCase(
        id="conversion_route_breakout_segments",
        build={
            "from_definitions": native,
            "from_unit_day_artifact": lambda: native(artifact=True),
            "from_unit_summary": summary,
            "from_unit_panel": panel,
        },
        breakout_dimension="store",
        readout_probe=probe,
        slow=True,
    )


# A two-hypothesis BH family at q = 0.2 reads p-values at a 0.05 tail while its rows' own alpha
# of 0.2 puts a 0.1 tail on each side: counts dense only at the nominal tail keep the delta
# route and their counts under every design, exactly as under a randomized one.
def _family_route_between() -> int:
    return (dense_min_count(_ROUTE_ALPHA / 2) + dense_min_count(_ROUTE_ALPHA / 4)) // 2


def _family_route_counts() -> dict[str, tuple[int, Literal["t", "binomial"]]]:
    """Per metric: control successes (the treatment arm has one more, so no row is a BH
    discovery and every row keeps its nominal pass) and the route label the row's own level
    assigns."""
    return {
        "a": (_family_route_between(), "t"),
        "b": (2 * dense_min_count(_ROUTE_ALPHA / 4), "t"),
    }


def _family_route_rows() -> list[dict[str, Any]]:
    counts = _family_route_counts()
    n = 4 * max(count for count, _ in counts.values())
    return [
        {
            "user_id": f"{group[0]}{i}",
            "group_id": group,
            "tenure": float(i % 7),
            "uptake": int(group == "treatment" and i % 3 == 0),
            **{name: int(i < count + shift) for name, (count, _) in counts.items()},
        }
        for i in range(n)
        for group, shift in (("control", 0), ("treatment", 1))
    ]


def _family_event(unit: str, at: dt.datetime, event: str, **extra: Any) -> dict[str, Any]:
    return {
        "user_id": unit,
        "event_at": at,
        "event": event,
        "experiment_id": None,
        "group_id": None,
        "tenure": None,
        **extra,
    }


def _family_route_events() -> list[dict[str, Any]]:
    """Event-log shape of `_family_route_rows`: an exposure, a pre-exposure profile carrying the
    covariate, a click for an uptake unit, one event per conversion, and freshness padding."""
    events: list[dict[str, Any]] = []
    for row in _family_route_rows():
        unit = row["user_id"]
        events.append(
            _family_event(
                unit,
                _ENCOURAGEMENT_EXPOSURE_AT,
                "exposure",
                experiment_id="exp",
                group_id=row["group_id"],
            )
        )
        events.append(
            _family_event(
                unit,
                _ENCOURAGEMENT_EXPOSURE_AT - dt.timedelta(days=14),
                "profile",
                tenure=row["tenure"],
            )
        )
        if row["uptake"]:
            events.append(_family_event(unit, _ENCOURAGEMENT_CLICK_AT, "clicked"))
        events.extend(
            _family_event(unit, _ENCOURAGEMENT_PURCHASE_AT, name)
            for name in _family_route_counts()
            if row[name]
        )
        events.append(_family_event(unit, _ENCOURAGEMENT_FRESHNESS_PAD_AT, "pad"))
    return events


def _family_route_defs_dict(
    design: dict[str, Any], plan: dict[str, Any], *, covariate: bool
) -> dict[str, Any]:
    names = list(_family_route_counts())
    source: dict[str, Any] = {
        "name": "events",
        "sql": "SELECT * FROM events",
        "timestamp_column": "event_at",
        "entities": ["user_id"],
        "facts": [
            {"name": "exposure", "column": None},
            {"name": "clicked", "column": None},
            {"name": "pad", "column": None},
            *({"name": name, "column": None} for name in names),
        ],
    }
    if covariate:
        source["properties"] = [
            {"name": "tenure", "column": "tenure", "dtype": "float", "as_of": "pre_exposure"}
        ]
    return {
        "dialect": "duckdb",
        "fact_sources": [source],
        "exposures": [{"name": "assignment", "fact": "exposure"}],
        "metrics": [
            {
                "type": "conversion",
                "name": name,
                "entity": "user_id",
                "fact": name,
                "window_days": 1,
                "preferred_direction": "increase",
            }
            for name in names
        ],
        "experiments": [
            {
                "name": "exp",
                "exposure": "assignment",
                "unit": "user_id",
                "start": "2025-01-10",
                "end": _ENCOURAGEMENT_EXPERIMENT_END.isoformat(),
                "control_group": "control",
                "allocation": {"control": 0.5, "treatment": 0.5},
                "plan": plan,
                "design": design,
            }
        ],
    }


def _family_route_panel() -> pd.DataFrame:
    """A two-day panel (the pre-exposure day zeroed, the exposure day carrying the unit totals)
    built from `_family_route_rows`."""
    names = list(_family_route_counts())
    rows: list[dict[str, Any]] = []
    for row in _family_route_rows():
        rows.append(
            {
                **{key: row[key] for key in ("user_id", "group_id", "tenure")},
                "date": dt.date(2025, 1, 10),
                "uptake": 0,
                **dict.fromkeys(names, 0),
            }
        )
        rows.append({**row, "date": dt.date(2025, 1, 11)})
    return pd.DataFrame(rows)


def _family_route_probe(results: Any) -> None:
    rows = {
        row.metric: row
        for row in results
        if row.group_id == "treatment" and row.estimand in (None, "itt")
        if row.method_role == "decision"
    }
    assert set(rows) == set(_family_route_counts())
    for name, (_, kind) in _family_route_counts().items():
        assert rows[name].reference_kind == kind, name
        assert (rows[name].binomial_set is None) == (kind == "t"), name
        assert (rows[name].delta_evidence is not None) == (kind == "t"), name


def _conversion_route_encouragement_case() -> ParityCase:
    """Two conversion secondaries of an Encouragement design, one dense at the nominal tail and
    one at the family's: every ingress routes each ITT row at its own level with its counts."""
    plan = AnalysisPlan(alpha=_ROUTE_ALPHA, q=_ROUTE_ALPHA, secondaries=("a", "b"))
    definitions = Definitions.model_validate(
        _family_route_defs_dict(
            {
                "mechanism": "encouragement",
                "uptake": {"fact": "clicked"},
                "exclusion_restriction": {
                    "justification": "uptake does not gate the conversion outcome"
                },
            },
            plan.model_dump(mode="json"),
            covariate=False,
        )
    )
    metrics = [
        MetricSpec(name=name, type="conversion", preferred_direction="increase")
        for name in _family_route_counts()
    ]

    def build_definitions() -> Bound:
        con = ds.duckdb_connection(_family_route_events())
        return _track_connection(make_binding(con, definitions, experiment="exp"), con)

    def build_artifact() -> Bound:
        con = ds.duckdb_connection(_family_route_events())
        return _publish_and_adopt(con, make_binding(con, definitions, experiment="exp"))

    def build_unit_summary() -> Bound:
        return builders.from_frame(
            pd.DataFrame(_family_route_rows()),
            shape="summary",
            unit="user_id",
            group="group_id",
            metrics=metrics,
            design=_ENCOURAGEMENT_ITT_DESIGN,
            uptake="uptake",
            plan=plan,
        )

    def build_unit_panel() -> Bound:
        return builders.from_frame(
            _family_route_panel(),
            shape="panel",
            unit="user_id",
            group="group_id",
            date="date",
            metrics=metrics,
            design=_ENCOURAGEMENT_ITT_DESIGN,
            uptake="uptake",
            plan=plan,
        )

    def build_moments() -> Bound:
        summary = build_unit_summary()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "moments.parquet"
            workflows.export_moments(*summary, path)
            rows = pq.read_table(path).to_pylist()
        summary[1].close()
        return builders.from_moments(
            rows, metrics=metrics, design=_ENCOURAGEMENT_ITT_DESIGN, plan=plan
        )

    return ParityCase(
        id="conversion_route_encouragement_family",
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_unit_panel": build_unit_panel,
            "from_moments": build_moments,
        },
        estimands=("itt",),
        readout_probe=_family_route_probe,
        slow=True,
    )


def _conversion_route_observational_case() -> ParityCase:
    """The same two conversion secondaries under an Observational design with an explicit
    unadjusted decision method: every ingress, a replayed moments cube included (it keeps the
    exported plan's method bindings), routes each row at its own level with its counts."""
    unadjusted = {"name": "unadjusted"}
    plan = AnalysisPlan(alpha=_ROUTE_ALPHA, q=_ROUTE_ALPHA, secondaries=("a", "b"))
    definitions = Definitions.model_validate(
        _family_route_defs_dict(
            {
                "mechanism": "observational",
                "covariates": [{"property": "tenure", "source": "events"}],
            },
            {
                "alpha": _ROUTE_ALPHA,
                "q": _ROUTE_ALPHA,
                "secondaries": [
                    {"metric": name, "decision_method": unadjusted}
                    for name in _family_route_counts()
                ],
            },
            covariate=True,
        )
    )
    metrics = [
        MetricSpec(
            name=name,
            type="conversion",
            preferred_direction="increase",
            decision_method=unadjusted,
        )
        for name in _family_route_counts()
    ]

    def design() -> Observational:
        return Observational(
            control_group="control", adjustment=AdjustmentSet(covariates=("tenure",))
        )

    def frame() -> pd.DataFrame:
        return pd.DataFrame(_family_route_rows())

    def build_definitions() -> Bound:
        con = ds.duckdb_connection(_family_route_events())
        return _track_connection(make_binding(con, definitions, experiment="exp"), con)

    def build_artifact() -> Bound:
        con = ds.duckdb_connection(_family_route_events())
        native = make_binding(con, definitions, experiment="exp")
        return _publish_and_adopt(con, native, kinds=("unit_covariate",))

    def build_unit_summary() -> Bound:
        return builders.from_frame(
            frame(),
            shape="summary",
            unit="user_id",
            group="group_id",
            metrics=metrics,
            design=design(),
            plan=plan,
        )

    def build_unit_panel() -> Bound:
        panel = frame()
        panel["date"] = dt.date(2025, 1, 10)
        return builders.from_frame(
            panel,
            shape="panel",
            unit="user_id",
            group="group_id",
            date="date",
            metrics=metrics,
            design=design(),
            plan=plan,
        )

    def build_moments() -> Bound:
        summary = build_unit_summary()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "moments.parquet"
            workflows.export_moments(*summary, path)
            rows = pq.read_table(path).to_pylist()
        summary[1].close()
        return builders.from_moments(rows, metrics=metrics, design=design())

    return ParityCase(
        id="conversion_route_observational_family",
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_unit_summary,
            "from_unit_panel": build_unit_panel,
            "from_moments": build_moments,
        },
        readout_probe=_family_route_probe,
        slow=True,
    )


# metric -> group -> (successes, n)
_ExpectedCounts = Mapping[str, Mapping[str, tuple[int, int]]]


def _is_exact_count(value: object) -> bool:
    """An integer count: never a float, whose rounding would have decided it, nor a bool."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _assert_arm_counts(
    where: str, rows: Iterable[Mapping[str, Any]], expected: Mapping[str, tuple[int, int]]
) -> None:
    by_group = {str(row["group_id"]): row for row in rows}
    assert set(by_group) == set(expected), f"{where}: arms {sorted(by_group)} != {sorted(expected)}"
    for group, (successes, n) in expected.items():
        row = by_group[group]
        assert _is_exact_count(row["n"]) and row["n"] == n, (
            f"{where}/{group}: n={row['n']!r}, expected the integer {n}"
        )
        assert _is_exact_count(row["successes"]) and row["successes"] == successes, (
            f"{where}/{group}: successes={row['successes']!r}, expected the integer {successes}"
        )


def _source_count_probe(expected: _ExpectedCounts) -> Callable[[str, Bound], None]:
    """Each constructor's own total-grain source rows carry the exact integer pair."""

    def probe(path: str, analysis: Bound) -> None:
        src = bound_source(analysis[1])
        metrics = {metric.name: metric for metric in src.context.metrics}
        for name, arms in expected.items():
            _assert_arm_counts(f"{path}/{name}", src.moments(metrics[name], grain="total"), arms)

    return probe


def _binomial_counts_probe(expected: _ExpectedCounts) -> Callable[[Any], None]:
    """The emitted exact-binomial rows were formed from the integer counts of the truth."""

    def probe(results: Any) -> None:
        rows = {row.metric: row for row in results if row.group_id == "treatment"}
        assert set(rows) == set(expected)
        for name, arms in expected.items():
            row = rows[name]
            assert row.reference_kind == "binomial", name
            assert row.binomial_set is not None, name
            (x_c, n_c), (x_t, n_t) = arms["control"], arms["treatment"]
            counts = row.binomial_set
            assert (counts.x_c, counts.n_c, counts.x_t, counts.n_t) == (x_c, n_c, x_t, n_t), name

    return probe


def _export_rows(analysis: Bound) -> list[dict[str, Any]]:
    """The rows of a real ``Analysis.export`` parquet file, read back as stored."""
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "moments.parquet"
        workflows.export_moments(*analysis, path)
        return pq.read_table(path).to_pylist()


def _export_rows_and_close(analysis: Bound) -> list[dict[str, Any]]:
    try:
        return _export_rows(analysis)
    finally:
        _close_parity_binding(analysis)


def _export_factory_rows_and_close(
    factory: Callable[[], Bound],
) -> list[dict[str, Any]]:
    return _export_rows_and_close(factory())


def _export_counts_and_replay(
    analysis: Bound, metrics: list[MetricSpec], expected: _ExpectedCounts
) -> Bound:
    """Export *analysis* for real, check the exported cube's own counts, replay it.

    The cube is checked at the file seam: the format stamp the exporter wrote (never one
    stamped here) and each binary metric's integer ``n``/``successes`` per arm. The
    returned ``from_moments`` Analysis is then compared at its source seam and by its rows.
    """
    try:
        rows = _export_rows(analysis)
        assert {row["moments_format"] for row in rows} == {12}
        for name, arms in expected.items():
            _assert_arm_counts(
                f"export/{name}", [row for row in rows if row["metric"] == name], arms
            )
        return builders.from_moments(rows, control="control", metrics=metrics)
    finally:
        _close_parity_binding(analysis)


def _chunked_table(rows: list[dict[str, Any]], chunk_rows: int = 37) -> Any:
    """*rows* as an Arrow table split into many small chunks, so any per-chunk or
    per-partition reduction has to merge exactly to give the same counts."""
    import pyarrow as pa

    table = pa.Table.from_pylist(rows)
    return pa.Table.from_batches(table.to_batches(max_chunksize=chunk_rows))


# Both arms hold 240 units. Late decoys occur after the two-day conversion window;
# repeated converter events, within or outside the window, still count as one success.
_EXACT_UNITS_PER_ARM = 240
_EXACT_WINDOW_DAYS = 2
_EXACT_CONVERTERS = {
    "signup": {"control": 70, "treatment": 95},
    "rare": {"control": 2, "treatment": 7},
}
_EXACT_LATE_DECOYS = 6
_EXACT_DAY_PATTERNS = ((0,), (1,), (0, 1), (0, 2))


def _exact_unit_days(metric: str, group: str, index: int) -> tuple[int, ...]:
    converters = _EXACT_CONVERTERS[metric][group]
    if index < converters:
        return _EXACT_DAY_PATTERNS[index % 4]
    if index < converters + _EXACT_LATE_DECOYS:
        return (2,)
    return ()


def _exact_converted(days: tuple[int, ...]) -> bool:
    return any(day < _EXACT_WINDOW_DAYS for day in days)


def _exact_conversion_counts() -> dict[str, dict[str, tuple[int, int]]]:
    counts = {
        metric: {
            group: (
                sum(
                    _exact_converted(_exact_unit_days(metric, group, index))
                    for index in range(_EXACT_UNITS_PER_ARM)
                ),
                _EXACT_UNITS_PER_ARM,
            )
            for group in ("control", "treatment")
        }
        for metric in _EXACT_CONVERTERS
    }
    # The truth above counts what the generator declares: decoys and repeated days are inert.
    assert counts == {
        metric: {group: (k, _EXACT_UNITS_PER_ARM) for group, k in arms.items()}
        for metric, arms in _EXACT_CONVERTERS.items()
    }
    return counts


def _exact_conversion_events() -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for group in ("control", "treatment"):
        for index in range(_EXACT_UNITS_PER_ARM):
            unit = f"{group}-{index}"
            events.append(
                ds._row(
                    unit,
                    _ENCOURAGEMENT_EXPOSURE_AT,
                    "exposure",
                    group_id=group,
                    experiment_id="exp",
                )
            )
            for metric in _EXACT_CONVERTERS:
                for day in _exact_unit_days(metric, group, index):
                    at = _ENCOURAGEMENT_EXPOSURE_AT + dt.timedelta(days=day, hours=6)
                    events.append(ds._row(unit, at, metric))
                    if day == 0 and index % 4 == 2:
                        events.append(ds._row(unit, at + dt.timedelta(hours=1), metric))
            events.append(ds._row(unit, _ENCOURAGEMENT_FRESHNESS_PAD_AT, "pad"))
    random.Random(1729).shuffle(events)
    return events


def _exact_conversion_defs_dict(plan: AnalysisPlan) -> dict[str, Any]:
    names = list(_EXACT_CONVERTERS)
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
                    {"name": "pad", "column": None},
                    *({"name": name, "column": None} for name in names),
                ],
            }
        ],
        "exposures": [{"name": "assignment", "fact": "exposure"}],
        "metrics": [
            {
                "type": "conversion",
                "name": name,
                "entity": "user_id",
                "fact": name,
                "window_days": _EXACT_WINDOW_DAYS,
                "preferred_direction": "increase",
            }
            for name in names
        ],
        "experiments": [
            {
                "name": "exp",
                "exposure": "assignment",
                "unit": "user_id",
                "start": "2025-01-10",
                "end": _ENCOURAGEMENT_EXPERIMENT_END.isoformat(),
                "control_group": "control",
                "allocation": {"control": 0.5, "treatment": 0.5},
                "plan": plan.model_dump(mode="json"),
            }
        ],
    }


def _exact_conversion_case(
    *, export_from: Literal["from_definitions", "from_unit_panel"]
) -> ParityCase:
    """Exact conversion counts at every ingress, with out-of-window and multi-day converters.

    Definitions and artifact aggregate in DuckDB over shuffled event rows; the panel carries
    three day rows per unit (shuffled, in a many-chunk Arrow table) with the unit's flag on
    each day it converted; the summary carries the one-row-per-unit flag in a many-chunk
    table. The moments cube is exported for real from *export_from* and replayed.
    """
    expected = _exact_conversion_counts()
    names = tuple(_EXACT_CONVERTERS)
    plan = AnalysisPlan(secondaries=names)
    definitions = Definitions.model_validate(_exact_conversion_defs_dict(plan))
    events = _exact_conversion_events()
    exposed_on = dt.date(2025, 1, 10)

    summary_rows = [
        {
            "user_id": f"{group}-{index}",
            "group_id": group,
            **{name: int(_exact_converted(_exact_unit_days(name, group, index))) for name in names},
        }
        for group in ("control", "treatment")
        for index in range(_EXACT_UNITS_PER_ARM)
    ]
    random.Random(42).shuffle(summary_rows)
    panel_rows = [
        {
            "user_id": f"{group}-{index}",
            "group_id": group,
            "date": exposed_on + dt.timedelta(days=day),
            "exposed_on": exposed_on,
            **{name: int(day in _exact_unit_days(name, group, index)) for name in names},
        }
        for group in ("control", "treatment")
        for index in range(_EXACT_UNITS_PER_ARM)
        for day in range(3)
    ]
    random.Random(43).shuffle(panel_rows)
    summary_specs = [
        MetricSpec(name=name, type="conversion", preferred_direction="increase") for name in names
    ]
    panel_specs = [
        MetricSpec(
            name=name,
            type="conversion",
            window_days=_EXACT_WINDOW_DAYS,
            preferred_direction="increase",
        )
        for name in names
    ]

    def native() -> Bound:
        con = ds.duckdb_connection(events)
        return _track_connection(make_binding(con, definitions, experiment="exp"), con)

    def artifact() -> Bound:
        con = ds.duckdb_connection(events)
        return _publish_and_adopt(con, make_binding(con, definitions, experiment="exp"))

    def summary() -> Bound:
        return builders.from_frame(
            _chunked_table(summary_rows),
            shape="summary",
            unit="user_id",
            group="group_id",
            control="control",
            metrics=summary_specs,
            plan=plan,
        )

    def panel() -> Bound:
        return builders.from_frame(
            _chunked_table(panel_rows),
            shape="panel",
            unit="user_id",
            group="group_id",
            date="date",
            exposure_date="exposed_on",
            control="control",
            metrics=panel_specs,
            plan=plan,
        )

    def moments() -> Bound:
        replay = [
            MetricSpec(name=name, type="conversion", preferred_direction="increase")
            for name in names
        ]
        origin = native() if export_from == "from_definitions" else panel()
        return _export_counts_and_replay(origin, replay, expected)

    return ParityCase(
        id=f"exact_counts_conversion_window_boundary_export_{export_from}",
        build={
            "from_definitions": native,
            "from_unit_day_artifact": artifact,
            "from_unit_summary": summary,
            "from_unit_panel": panel,
            "from_moments": moments,
        },
        readout_probe=_binomial_counts_probe(expected),
        source_probe=_source_count_probe(expected),
        slow=True,
    )


def _exact_retention_case(
    *, export_from: Literal["from_definitions", "from_unit_panel"]
) -> ParityCase:
    """Exact retention counts: the 7-8 day band, repeat returns and immature cohorts.

    Per arm 40 mature units return in the band 10 (control) and 20 (treatment) times; the
    late-exposed cohorts would add 2 and 4 successes and 4 units each had the observation
    horizon not excluded them, and a unit returning twice on day 7 is one success, as is a
    unit active on days 6 and 9 outside the band not one at all. Row order is shuffled.
    """
    rows, panel_rows, summary_rows = _retention_cohort_data(("s0", "s1"), 2)
    mature = [row for row in summary_rows if int(row["user_id"].rsplit("-", 1)[1]) < 20]
    expected: _ExpectedCounts = {
        "d7_retention": {
            arm: (
                int(sum(row["returned"] for row in mature if row["group"] == arm)),
                sum(1 for row in mature if row["group"] == arm),
            )
            for arm in ("control", "treatment")
        }
    }
    assert expected == {"d7_retention": {"control": (10, 40), "treatment": (20, 40)}}
    rng = random.Random(7)
    rng.shuffle(rows)
    rng.shuffle(panel_rows)
    plan = AnalysisPlan(secondaries=["d7_retention"])
    definitions = _retention_definitions(plan, breakout=False, dialect="duckdb")
    metric = MetricSpec(
        name="d7_retention",
        type="retention",
        value_column="returned",
        threshold_days=(7, 8),
        preferred_direction="increase",
    )

    def native() -> Bound:
        con = ds.duckdb_connection(rows)
        return _track_connection(make_binding(con, definitions, experiment="exp"), con)

    def artifact() -> Bound:
        con = ds.duckdb_connection(rows)
        return _publish_and_adopt(con, make_binding(con, definitions, experiment="exp"))

    def summary() -> Bound:
        return builders.from_frame(
            pd.DataFrame(summary_rows),
            shape="summary",
            unit="user_id",
            group="group",
            metrics=[metric],
            plan=plan,
            control="control",
        )

    def panel() -> Bound:
        return builders.from_frame(
            pd.DataFrame(panel_rows),
            shape="panel",
            unit="user_id",
            group="group",
            date="day",
            exposure_date="exposed_on",
            observation_end=dt.date(2025, 1, 20),
            metrics=[metric],
            plan=plan,
            control="control",
        )

    def moments() -> Bound:
        origin = native() if export_from == "from_definitions" else panel()
        return _export_counts_and_replay(origin, [metric], expected)

    return ParityCase(
        id=f"exact_counts_retention_cohort_boundary_export_{export_from}",
        build={
            "from_definitions": native,
            "from_unit_day_artifact": artifact,
            "from_unit_summary": summary,
            "from_unit_panel": panel,
            "from_moments": moments,
        },
        readout_probe=_binomial_counts_probe(expected),
        source_probe=_source_count_probe(expected),
        slow=True,
    )


def _winsor_ingress_rows(
    *, treatment_arms: int, include_zero: bool, copies: int = 1
) -> list[dict[str, Any]]:
    """Copy the shared event fixture into a 2/3-arm winsor pool.

    ``copies`` repeats every enrolled unit, with perturbed purchase revenue, so a
    cell can exceed the pooled size at which the default route turns analytic.
    """
    from . import matrix_data as md

    rows = [row for row in md.event_rows(positive=True) if row["user_id"] != "fresh"]
    arm_by_unit = {
        row["user_id"]: row["group_id"]
        for row in rows
        if row.get("group_id") in ("control", "treatment")
    }
    if treatment_arms == 2:
        treatment_units = {unit for unit, arm in arm_by_unit.items() if arm == "treatment"}
        clones = []
        for row in rows:
            if row["user_id"] in treatment_units:
                cloned = {**row, "user_id": f"treatment_2_{row['user_id']}"}
                if row.get("group_id") == "treatment":
                    cloned["group_id"] = "treatment_2"
                clones.append(cloned)
        rows.extend(clones)
        arm_by_unit.update({f"treatment_2_{unit}": "treatment_2" for unit in treatment_units})
    if include_zero:
        zeroed = {
            next(
                unit
                for unit, arm in arm_by_unit.items()
                if arm == group
                and any(row["user_id"] == unit and row.get("revenue") is not None for row in rows)
            )
            for group in ("control", "treatment", "treatment_2")
            if group in arm_by_unit.values()
        }
        for row in rows:
            if row["user_id"] in zeroed and row.get("revenue") is not None:
                row["revenue"] = 0.0
        for unit in zeroed:
            assert sum(row["revenue"] or 0.0 for row in rows if row["user_id"] == unit) == 0.0
    if copies > 1:
        enrolled = set(arm_by_unit)
        extra = []
        for copy_index in range(1, copies):
            scale = 1 + copy_index / (4 * copies)
            for row in rows:
                if row["user_id"] not in enrolled:
                    continue
                cloned = {**row, "user_id": f"clone_{copy_index}_{row['user_id']}"}
                revenue = cloned.get("revenue")
                if isinstance(revenue, float) and revenue > 0:
                    cloned["revenue"] = round(revenue * scale, 6)
                extra.append(cloned)
        rows.extend(extra)
    return rows


def _winsor_ingress_case(  # noqa: PLR0915
    *, id: str, treatment_arms: int, include_zero: bool = False, copies: int = 1
) -> ParityCase:
    from increment.semantics.models import Winsorization
    from increment.winsor import WinsorConfidenceSet

    rows = _winsor_ingress_rows(
        treatment_arms=treatment_arms, include_zero=include_zero, copies=copies
    )
    analytic = copies > 1
    plan = AnalysisPlan(primary="revenue")
    definitions = ds.definitions_dict(plan=plan)
    definitions["metrics"] = [
        {
            "type": "mean",
            "name": "revenue",
            "entity": "user_id",
            "fact": "purchase",
            "aggregation": "sum",
            "window_days": 1,
            "preferred_direction": "increase",
            "winsorization": {"upper_percentile": 0.9},
        }
    ]

    def native() -> Bound:
        con = ds.duckdb_connection(rows)
        try:
            analysis = make_binding(
                con, Definitions.model_validate(copy.deepcopy(definitions)), experiment="exp"
            )
        except BaseException:
            con.disconnect()
            raise
        return _track_connection(analysis, con)

    def build_artifact() -> Bound:
        con = ds.duckdb_connection(rows)
        try:
            source = make_binding(
                con, Definitions.model_validate(copy.deepcopy(definitions)), experiment="exp"
            )
        except BaseException:
            con.disconnect()
            raise
        return _publish_and_adopt(con, source)

    def metric() -> MetricSpec:
        return MetricSpec(
            name="revenue",
            type="mean",
            winsorization=Winsorization(upper_percentile=0.9),
            preferred_direction="increase",
        )

    def build_summary() -> Bound:
        con = ds.duckdb_connection(rows)
        try:
            frame = ds.unit_summary_frame(con)
        finally:
            con.disconnect()
        return builders.from_frame(
            frame,
            shape="summary",
            unit="user_id",
            group="variant",
            control="control",
            metrics=[metric()],
            plan=plan,
        )

    def build_panel() -> Bound:
        con = ds.duckdb_connection(rows)
        try:
            summary = ds.unit_summary_frame(con)
        finally:
            con.disconnect()
        return builders.from_frame(
            ds.unit_panel_frame(summary),
            shape="panel",
            unit="user_id",
            group="variant",
            date="date",
            control="control",
            metrics=[metric()],
            plan=plan,
        )

    def build_moments() -> Bound:
        source = build_summary()
        try:
            return _export_and_replay(source, [metric()])
        finally:
            _close_parity_binding(source)

    def inspect_retained(results: Any) -> None:
        found = {row.group_id: row for row in results}
        treatments = {"treatment"} if treatment_arms == 1 else {"treatment", "treatment_2"}
        assert set(found) == treatments
        expected_arms = (
            ("control", "treatment")
            if treatment_arms == 1
            else ("control", "treatment", "treatment_2")
        )
        references = []
        for treatment, row in found.items():
            assert type(row).model_validate_json(row.model_dump_json()) == row
            confidence = row.confidence_set
            assert isinstance(confidence, WinsorConfidenceSet)
            assert (
                WinsorConfidenceSet.model_validate_json(confidence.model_dump_json()) == confidence
            )
            assert confidence.method == (
                "influence-normal-v1" if analytic else "positive-log-kernel-bootstrap-t-v1"
            )
            assert confidence.raw.inference.method == "pooled-size-route-v1"
            reference = confidence.reference
            references.append(reference)
            assert tuple(arm.group_id for arm in reference.raw.arms) == expected_arms
            assert (reference.control, reference.treatment) == ("control", treatment)
            assert reference.observed_cutoff is not None
            if analytic:
                assert reference.scaled_density > 0
                assert reference.log_relative.se > 0 and reference.additive.se > 0
            else:
                assert reference.pilot_cutoff is not None
                assert len(reference.log_relative.roots) == len(reference.additive.roots) == 1999
                assert reference.failure_indices == ()
                expected_zero_count = 1 if include_zero else 0
                assert all(pilot.zero_count == expected_zero_count for pilot in reference.pilots)
            assert confidence.relative.lower.value is not None
            assert confidence.relative.upper.value is not None
            assert confidence.additive.lower.value is not None
            assert confidence.additive.upper.value is not None
        if treatment_arms == 2:
            assert references[0].observed_cutoff == references[1].observed_cutoff
            if not analytic:
                assert references[0].pilot_cutoff == references[1].pilot_cutoff

    return ParityCase(
        id=id,
        build={
            "from_definitions": native,
            "from_unit_day_artifact": build_artifact,
            "from_unit_summary": build_summary,
            "from_unit_panel": build_panel,
            "from_moments": build_moments,
        },
        readout_probe=inspect_retained,
        metrics=("revenue",),
        slow=True,
    )


def _winsor_three_arm_case() -> ParityCase:
    return _winsor_ingress_case(id="winsor-percentile-three-arm", treatment_arms=2)


def _winsor_zero_inclusive_case(treatment_arms: int) -> ParityCase:
    return _winsor_ingress_case(
        id=f"winsor-percentile-zero-inclusive-{treatment_arms + 1}-arm",
        treatment_arms=treatment_arms,
        include_zero=True,
    )


def _winsor_size_routed_case() -> ParityCase:
    """A pooled size past the route threshold, so the analytic interval runs."""
    return _winsor_ingress_case(
        id="winsor-percentile-size-routed-analytic",
        treatment_arms=1,
        include_zero=True,
        copies=170,
    )


def _triggered_sitewide_population_results_case() -> ParityCase:
    """Complete assigned and triggered sitewide sum/ratio parity across sources."""
    rows = ds.event_rows()
    for row in tuple(rows):
        if row["event"] == "exposure" and int(str(row["user_id"])[1:]) % 2 == 0:
            rows.append(
                ds._row(
                    row["user_id"],
                    dt.datetime(2025, 1, 10, 10),
                    "saw_surface",
                    group_id=row["group_id"],
                    experiment_id="exp",
                )
            )
    payload = ds.definitions_dict(plan=AnalysisPlan(primary="revenue", secondaries=["rps"]))
    experiment = payload["experiments"][0]
    experiment["trigger"] = "saw_surface"
    payload["fact_sources"][0]["facts"].append({"name": "saw_surface", "column": None})
    payload["exposures"].append({"name": "saw_surface", "fact": "saw_surface"})
    payload["metrics"][0]["window_days"] = None
    payload["metrics"][2]["numerator"]["window_days"] = None
    payload["metrics"][2]["denominator"]["window_days"] = None
    payload["metrics"][2]["denominator"]["aggregation"] = "sum"
    definitions = Definitions.model_validate(payload)
    untriggered_payload = copy.deepcopy(payload)
    untriggered_payload["experiments"][0].pop("trigger")
    untriggered = Definitions.model_validate(untriggered_payload)
    # Certified through the whole experiment end day, as triggered sitewide requires.
    snapshot = SourceSnapshotEvidence(
        observation_cutoff_ts=dt.datetime(2025, 1, 21, tzinfo=dt.UTC),
        complete_through_by_feed={"events": dt.datetime(2025, 1, 21, tzinfo=dt.UTC)},
    )

    def build_definitions() -> Bound:
        con = ds.duckdb_connection(rows)
        return _track_connection(
            make_binding(con, definitions, experiment="exp", source_snapshot_evidence=snapshot),
            con,
        )

    def build_artifact() -> Bound:
        con = ds.duckdb_connection(rows)
        native = make_binding(con, definitions, experiment="exp", source_snapshot_evidence=snapshot)
        _track_connection(native, con)
        return _publish_and_adopt(
            con,
            native,
            kinds=(*_ARTIFACT_EXTENSION_KINDS, "assignment_counts"),
        )

    def source_probe(name: str, analysis: Bound) -> None:
        if name not in {"from_definitions", "from_unit_day_artifact"}:
            return
        result = sitewide(*analysis, "revenue")
        result_triggered = sitewide(*analysis, "revenue", population="triggered")
        ratio_triggered = sitewide(*analysis, "rps", population="triggered")
        assert result_triggered.analysis_population == "triggered"
        assert result_triggered.window == result.window
        assert result_triggered.snapshot_id == result.snapshot_id
        assert result_triggered.membership_cutoff is not None
        assert result.analysis_population == "assigned"
        assert ratio_triggered.analysis_population == "triggered"
        assert ratio_triggered.window == result.window
        assert ratio_triggered.snapshot_id == result.snapshot_id
        assert ratio_triggered.membership_cutoff is not None
        con = ds.duckdb_connection(rows)
        reference = make_binding(
            con, untriggered, experiment="exp", source_snapshot_evidence=snapshot
        )
        trigger_reference = make_binding(
            con, definitions, experiment="exp", source_snapshot_evidence=snapshot
        )
        try:
            expected = sitewide(*reference, "revenue")
            expected_triggered = sitewide(*trigger_reference, "revenue", population="triggered")
            expected_triggered_ratio = sitewide(*trigger_reference, "rps", population="triggered")
            for actual, reference_result in (
                (result, expected),
                (result_triggered, expected_triggered),
                (ratio_triggered, expected_triggered_ratio),
            ):
                assert type(actual) is type(reference_result)
                for field in type(actual).model_fields:
                    if field == "snapshot_id":
                        continue
                    actual_value = getattr(actual, field)
                    expected_value = getattr(reference_result, field)
                    if isinstance(actual_value, float):
                        assert actual_value == pytest.approx(expected_value)
                    else:
                        assert actual_value == expected_value
        finally:
            reference[1].close()
            trigger_reference[1].close()
            con.disconnect()

    return ParityCase(
        id="triggered-sitewide-population-results",
        build={
            "from_definitions": build_definitions,
            "from_unit_day_artifact": build_artifact,
        },
        waive={
            "from_unit_summary": "SOURCE: unit summaries cannot supply whole-site volume evidence.",
            "from_unit_panel": "SOURCE: unit panels cannot supply whole-site volume evidence.",
            "from_switchback_panel": "SOURCE: switchback panels cannot supply whole-site volume evidence.",
            "from_moments": "SOURCE: portable moments cannot supply whole-site volume evidence.",
        },
        source_probe=source_probe,
        slow=True,
    )


def _mixed_cuped_multicovariate_case() -> ParityCase:  # noqa: PLR0915
    """Continuous QR mean/ratio parity and fitted-evidence replay across the six ingresses."""
    import json

    from increment.estimation.engine import Method
    from increment.frame import CupedCovariate
    from increment.semantics.assignment import IndependentBernoulliOrder
    from increment.semantics.design import Randomized
    from increment.semantics.models import Winsorization
    from tests.parity_harness import matrix_cases, matrix_data
    from tests.warehouse_cuped_cases import mixed_cuped_definitions_yaml, mixed_cuped_event_rows

    units = matrix_data.linear_cuped_rows()
    events = mixed_cuped_event_rows(units)

    def method():
        return Method.cuped_multicovariate(
            name="linear",
            covariates=(
                CupedCovariate(name="pre_revenue", kind="continuous", missing="impute-indicator"),
                CupedCovariate(name="country", kind="categorical"),
                CupedCovariate(name="device", kind="categorical"),
                CupedCovariate(name="new_user", kind="categorical"),
            ),
        )

    metrics = [
        MetricSpec(
            name="revenue",
            decision_method=method(),
            winsorization=Winsorization(lower_value=7.0, upper_value=11.0),
        ),
        MetricSpec(
            name="rpo",
            type="ratio",
            numerator="revenue",
            denominator="orders",
            preferred_direction="increase",
            decision_method=method(),
        ),
        MetricSpec(
            name="signups",
            type="conversion",
            value_column="signup_conversion",
            decision_method=method(),
        ),
    ]
    plan = AnalysisPlan(
        primary="revenue",
        guardrails=(ExperimentMetric(metric="rpo", margin=0.02),),
        secondaries=("signups",),
    )
    design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})

    def definition_analysis(*, artifact: bool) -> Bound:
        con = ds.duckdb_connection(events)
        try:
            con.create_table("mixed_events", obj=events)
            native = _definitions_file_binding(
                con,
                "mixed_cuped.yaml",
                mixed_cuped_definitions_yaml("mixed_events", fixed_winsorization=True),
                "mixed_cuped",
            )
            return _publish_and_adopt(con, native) if artifact else _track_connection(native, con)
        except BaseException:
            con.disconnect()
            raise

    def moments_replay(*, alpha: float | None = None) -> Bound:
        from increment.semantics.loader import load

        native = definition_analysis(artifact=False)
        try:
            with tempfile.TemporaryDirectory(prefix="increment-fitted-cuped-") as directory:
                definition_path = Path(directory) / "mixed_cuped.yaml"
                definition_path.write_text(
                    mixed_cuped_definitions_yaml("mixed_events", fixed_winsorization=True)
                )
                experiment = load(definition_path).experiment("mixed_cuped")
                assert experiment is not None

                def replay_metric(spec: MetricSpec) -> MetricSpec:
                    bound_method = experiment.bindings[spec.name].decision_method
                    assert bound_method is not None
                    return spec.model_copy(
                        update={"decision_method": Method.model_validate(bound_method.model_dump())}
                    )

                replay_metrics = [replay_metric(spec) for spec in metrics]
                moments_path = Path(directory) / "fitted.parquet"
                workflows.export_moments(*native, moments_path)
                payload = pq.read_table(moments_path).to_pylist()
                envelopes = [
                    json.loads(row["cuped_evidence"])
                    for row in payload
                    if row.get("record_kind") == "cuped_evidence"
                ]
                assert {item["kind"] for item in envelopes} == {"fitted_multicovariate"}
                replay_plan = plan if alpha is None else plan.model_copy(update={"alpha": alpha})
                receipts = _moment_input_receipts(payload)
                replayed = builders.from_moments(
                    payload,
                    metrics=replay_metrics,
                    design=design,
                    plan=replay_plan,
                    experiment_id="mixed_cuped",
                )
                return BoundWithMomentInputs(replayed, receipts)
        finally:
            _close_parity_binding(native)

    def source_limited_switchback() -> Bound:
        from increment.semantics.assignment import SwitchbackAssignment, SwitchbackWindow
        from increment.semantics.design import Randomized as SwitchbackDesign

        return builders.from_switchback_frame(
            pd.DataFrame(),
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics=metrics,
            identification=SwitchbackDesign(
                control_group="control",
                allocation={"control": 0.5, "treatment": 0.5},
            ),
            assignment=SwitchbackAssignment(
                sequence=IndependentBernoulliOrder(probability_ct=0.5),
                window=SwitchbackWindow(washout_steps=0, observation_steps=1),
            ),
        )

    def fitted_alpha_probe(name: str, analysis: Bound) -> None:
        from increment.estimation.results import LiftEstimate

        if name != "from_moments":
            return
        baseline_rows = read(analysis, metrics=("revenue",))
        assert len(baseline_rows) == 1 and isinstance(baseline_rows[0], LiftEstimate)
        baseline = baseline_rows[0].require_lift()
        changed = moments_replay(alpha=0.2)
        try:
            replayed_rows = read(changed, metrics=("revenue",))
            assert len(replayed_rows) == 1 and isinstance(replayed_rows[0], LiftEstimate)
            replayed = replayed_rows[0].require_lift()
            assert replayed.value == pytest.approx(baseline.value, rel=1e-10, abs=1e-12)
            assert replayed.log_se == pytest.approx(baseline.log_se, rel=1e-10, abs=1e-12)
            assert replayed.lb != baseline.lb or replayed.ub != baseline.ub
        finally:
            changed[1].close()

    return ParityCase(
        id="mixed-cuped-multicovariate-fixed-horizon",
        slow=True,
        build={
            "from_definitions": lambda: definition_analysis(artifact=False),
            "from_unit_day_artifact": lambda: definition_analysis(artifact=True),
            "from_unit_summary": lambda: matrix_cases.linear_cuped_frame_case(
                units, panel=False, fixed_winsorization=True
            ),
            "from_unit_panel": lambda: matrix_cases.linear_cuped_frame_case(
                units, panel=True, fixed_winsorization=True
            ),
            "from_switchback_panel": source_limited_switchback,
            "from_moments": moments_replay,
        },
        source_probe=fitted_alpha_probe,
        metrics=("revenue", "rpo", "signups"),
        waive={"from_switchback_panel": "SOURCE: switchback is a different design."},
        waived_refusal_codes={"from_switchback_panel": "source.frame.switchback.metric"},
    )


def _categorical_cuped_moments_case() -> ParityCase:  # noqa: PLR0915
    """Categorical mixed CUPED mean/ratio, including the format-13 moments route."""
    import yaml

    from increment.semantics.assignment import (
        IndependentBernoulliOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )
    from tests.parity_harness import matrix_data
    from tests.warehouse_cuped_cases import mixed_cuped_definitions_yaml, mixed_cuped_event_rows

    rows = copy.deepcopy(matrix_data.linear_cuped_rows())
    for row in rows:
        if row["user_id"][-1].isdigit() and int(row["user_id"][1:]) % 11 == 0:
            row["country"] = None
        row["spend"] = 3.0 + 0.1 * row["orders"] + 0.03 * row["revenue"]
    method = Method.cuped_multicovariate(
        name="country",
        covariates=CupedCovariateBinding(
            name="country",
            kind="categorical",
            property="country",
            source="events",
            missing="impute-indicator",
        ),
    )
    metrics = (
        MetricSpec(name="revenue", decision_method=method),
        MetricSpec(
            name="revenue_per_spend",
            type="ratio",
            numerator="revenue",
            denominator="spend",
            preferred_direction="increase",
            decision_method=method,
        ),
    )
    plan = AnalysisPlan(
        primary="revenue", guardrails=(ExperimentMetric(metric="revenue_per_spend", margin=0.02),)
    )
    design = Randomized(control_group="control", allocation={"control": 0.5, "treatment": 0.5})
    events = mixed_cuped_event_rows(rows)
    outcome_time = dt.datetime(2025, 1, 11, 9)
    events.extend(
        {
            **dict.fromkeys(events[0]),
            "user_id": row["user_id"],
            "ts": outcome_time,
            "event": "spend",
            "value": row["spend"],
        }
        for row in rows
    )

    def frame_analysis(*, panel: bool) -> Bound:
        if panel:
            panel_rows = []
            for row in rows:
                for day in (dt.date(2025, 1, 10), dt.date(2025, 1, 11)):
                    panel_rows.append(
                        {
                            **row,
                            "date": day,
                            "revenue": row["revenue"] / 2,
                            "spend": row["spend"] / 2,
                            "orders": row["orders"] / 2,
                        }
                    )
            return builders.from_frame(
                pd.DataFrame(panel_rows),
                shape="panel",
                unit="user_id",
                group="variant",
                date="date",
                metrics=metrics,
                plan=plan,
                design=design,
                breakouts=("region",),
            )
        return builders.from_frame(
            pd.DataFrame(rows),
            shape="summary",
            unit="user_id",
            group="variant",
            metrics=metrics,
            plan=plan,
            design=design,
        )

    def definition_analysis(*, artifact: bool = False, breakout: bool = False) -> Bound:
        con = ds.duckdb_connection(events)
        # Rewrite the current plan's mixed method to the categorical-only identity.
        document = yaml.safe_load(mixed_cuped_definitions_yaml("events", breakout=breakout))
        document["fact_sources"][0]["facts"].append({"name": "spend", "column": "value"})
        document["metrics"].append(
            {
                "name": "revenue_per_spend",
                "type": "ratio",
                "entity": "user_id",
                "numerator": {"fact": "revenue", "aggregation": "sum", "window_days": 2},
                "denominator": {"fact": "spend", "aggregation": "sum", "window_days": 2},
                "preferred_direction": "increase",
            }
        )
        experiment = document["experiments"][0]
        method_data = method.model_dump(mode="json", exclude_none=True)
        configured_plan = experiment["plan"]
        configured_plan["primary"]["decision_method"] = method_data
        configured_plan["guardrails"] = [
            {"metric": "revenue_per_spend", "decision_method": method_data, "margin": 0.02}
        ]
        configured_plan.pop("secondaries")
        try:
            native = _definitions_file_binding(
                con, "categorical.yaml", yaml.safe_dump(document), "mixed_cuped"
            )
        except BaseException:
            con.disconnect()
            raise
        return _publish_and_adopt(con, native) if artifact else _track_connection(native, con)

    def moments_analysis() -> Bound:
        import json

        with tempfile.TemporaryDirectory(prefix="increment-categorical-moments-") as directory:
            native = definition_analysis()
            try:
                path = Path(directory) / "categorical.parquet"
                workflows.export_moments(*native, path)
                table = pq.read_table(path)
                payload = table.to_pylist()
                assert {row["moments_format"] for row in payload} == {13}
                assert table.schema.metadata[b"increment.moments_format"] == b"13"
                assert {
                    json.loads(row["cuped_evidence"])["kind"]
                    for row in payload
                    if row.get("record_kind") == "cuped_evidence"
                } == {"categorical_cells"}
            finally:
                _close_parity_binding(native)
        receipts = _moment_input_receipts(payload)
        replayed = builders.from_moments(
            payload,
            metrics=metrics,
            design=design,
            experiment_id="mixed_cuped",
        )
        return BoundWithMomentInputs(replayed, receipts)

    def switchback_analysis() -> Bound:
        from increment.semantics.design import Randomized as SwitchbackDesign

        return builders.from_switchback_frame(
            pd.DataFrame(),
            unit="unit",
            cycle="cycle",
            period="period",
            step="step",
            group="group",
            metrics=metrics,
            identification=SwitchbackDesign(
                control_group="control", allocation={"control": 0.5, "treatment": 0.5}
            ),
            assignment=SwitchbackAssignment(
                sequence=IndependentBernoulliOrder(probability_ct=0.5),
                window=SwitchbackWindow(washout_steps=0, observation_steps=1),
            ),
        )

    breakout_reference: dict[tuple[str, object], dict[str, object]] | None = None

    def breakout_probe(name: str, analysis: Bound) -> None:
        nonlocal breakout_reference
        from increment.errors import CodedError
        from tests.parity_harness.comparison import nested_close

        # A breakout cannot test the ratio guardrail's margin, so the segments read the mean.
        if name in {"from_definitions", "from_unit_day_artifact", "from_unit_panel"}:
            breakout_rows = read(analysis, "breakout", metrics=["revenue"])
            assert {(row.metric, row.dimension_value) for row in breakout_rows} == {
                ("revenue", region) for region in ("east", "west")
            }
            current = {
                (row.metric, row.dimension_value): {
                    "available": row.lift is not None,
                    "value": None if row.lift is None else row.lift.value,
                    "log_se": None if row.lift is None else row.lift.log_se,
                    "lower": None if row.lift is None else row.lift.lb,
                    "upper": None if row.lift is None else row.lift.ub,
                    "absolute_difference": row.abs_diff,
                    "absolute_se": row.abs_se,
                    "absolute_lower": row.abs_lb,
                    "absolute_upper": row.abs_ub,
                    "excluded": row.excluded,
                    "failure_code": row.failure_code,
                    "failure_context": row.failure_context,
                    "n_control": row.n_control,
                    "n_treat": row.n_treat,
                    "sampling_available": row.sampling_available,
                    "sampling_reason_code": row.sampling_reason_code,
                    "sampling_reason_context": row.sampling_reason_context,
                }
                for row in breakout_rows
            }
            if breakout_reference is None:
                breakout_reference = current
            else:
                assert nested_close(breakout_reference, current), (
                    f"{name} breakout estimates, intervals, or availability differ"
                )
            return
        with pytest.raises(CodedError) as raised:
            read(analysis, "breakout", metrics=["revenue"])
        assert raised.value.code == "evidence.breakout_unavailable"

    return ParityCase(
        id="categorical-cuped-moments-format-13",
        slow=True,
        build={
            "from_definitions": lambda: definition_analysis(breakout=True),
            "from_unit_day_artifact": lambda: definition_analysis(artifact=True, breakout=True),
            "from_unit_summary": lambda: frame_analysis(panel=False),
            "from_unit_panel": lambda: frame_analysis(panel=True),
            "from_moments": moments_analysis,
            "from_switchback_panel": switchback_analysis,
        },
        metrics=("revenue", "revenue_per_spend"),
        source_probe=breakout_probe,
        waive={"from_switchback_panel": "SOURCE: switchback is a different design."},
        waived_refusal_codes={"from_switchback_panel": "source.frame.switchback.metric"},
    )


def _arm_facts_parity_case(*, fixture: _Fixture = _NO_FIXTURE) -> ParityCase:
    case = _fixed_horizon_case(
        id="arm-facts-parity",
        breakout=False,
        include_cuped=False,
        fixture=fixture,
    )
    return replace(case, waive={"from_switchback_panel": "SOURCE: fixed-horizon frame inputs."})


def _bare_metric_name_frame_case() -> ParityCase:
    records = [
        {
            "unit_id": f"u{i}",
            "group": "control" if i < 20 else "treatment",
            "revenue": float(i % 20 + 1),
            "converted": i % 2 == 1,
        }
        for i in range(40)
    ]
    summary = pd.DataFrame(records)
    panel = summary.assign(day=dt.date(2025, 1, 10))
    design = Randomized(
        control_group="control",
        allocation={"control": 0.5, "treatment": 0.5},
    )
    long_form = [
        MetricSpec(name="revenue", type="mean"),
        MetricSpec(name="converted", type="conversion"),
    ]

    def build(frame: pd.DataFrame, metrics: Any, *, is_panel: bool = False) -> Bound:
        shape: dict[str, Any] = (
            {"shape": "panel", "date": "day"} if is_panel else {"shape": "summary"}
        )
        return builders.from_frame(
            frame,
            unit="unit_id",
            group="group",
            design=design,
            metrics=metrics,
            **shape,
        )

    def estimate_values(rows: Any) -> dict[tuple[str, str], Any]:
        return {(row.metric, row.group_id): row.require_lift() for row in rows}

    def compare_long_form(rows: Any) -> None:
        expected = estimate_values(rows)
        for frame, is_panel in ((summary, False), (panel, True)):
            source = build(frame, long_form, is_panel=is_panel)
            try:
                actual = estimate_values(read(source))
                assert actual.keys() == expected.keys()
                for identity, lift in actual.items():
                    for field in ("value", "lb", "ub"):
                        assert getattr(lift, field) == pytest.approx(
                            getattr(expected[identity], field)
                        )
            finally:
                source[1].close()

    return ParityCase(
        id="bare_metric_name_summary_panel",
        build={
            "from_unit_summary": lambda: build(summary, ["revenue", "converted"]),
            "from_unit_panel": lambda: build(panel, ["revenue", "converted"], is_panel=True),
        },
        metrics=("revenue", "converted"),
        readout_probe=compare_long_form,
        waive={
            "from_definitions": "SOURCE: column-name shorthand is for dataframe metric declarations.",
            "from_unit_day_artifact": "SOURCE: column-name shorthand is for dataframe metric declarations.",
            "from_moments": "SOURCE: moments have no dataframe schema for type inference.",
            "from_switchback_panel": "SOURCE: this parity case compares summary and panel frames.",
        },
    )


def _cuped_covariate_name_frame_case() -> ParityCase:
    records = [
        {
            "unit_id": f"u{i}",
            "group": "control" if i < 20 else "treatment",
            "revenue": float(i % 20 + 1) + 0.5 * (i % 7) + (2.0 if i >= 20 else 0.0),
            "pre": float(i % 7),
        }
        for i in range(40)
    ]
    summary = pd.DataFrame(records)
    panel = summary.assign(day=dt.date(2025, 1, 10))
    design = Randomized(
        control_group="control",
        allocation={"control": 0.5, "treatment": 0.5},
    )
    explicit = Method.cuped(covariates=CupedCovariate(name="pre", kind="continuous"))

    def build(frame: pd.DataFrame, method: Method, *, is_panel: bool = False) -> Bound:
        shape: dict[str, Any] = (
            {"shape": "panel", "date": "day"} if is_panel else {"shape": "summary"}
        )
        return builders.from_frame(
            frame,
            unit="unit_id",
            group="group",
            design=design,
            metrics=[MetricSpec(name="revenue", type="mean", decision_method=method)],
            **shape,
        )

    def estimate_values(rows: Any) -> dict[tuple[str, str], Any]:
        return {(row.metric, row.group_id): row.require_lift() for row in rows}

    def compare_explicit_kind(rows: Any) -> None:
        expected = estimate_values(rows)
        for frame, is_panel in ((summary, False), (panel, True)):
            source = build(frame, explicit, is_panel=is_panel)
            try:
                actual = estimate_values(read(source))
                assert actual.keys() == expected.keys()
                for identity, lift in actual.items():
                    for field in ("value", "lb", "ub"):
                        assert getattr(lift, field) == pytest.approx(
                            getattr(expected[identity], field)
                        )
            finally:
                source[1].close()

    named = Method.cuped(covariates="pre")
    return ParityCase(
        id="cuped_covariate_name_summary_panel",
        build={
            "from_unit_summary": lambda: build(summary, named),
            "from_unit_panel": lambda: build(panel, named, is_panel=True),
        },
        metrics=("revenue",),
        readout_probe=compare_explicit_kind,
        waive={
            "from_definitions": "SOURCE: this parity case compares summary and panel frames.",
            "from_unit_day_artifact": "SOURCE: this parity case compares summary and panel frames.",
            "from_moments": "SOURCE: moments carry no covariate column.",
            "from_switchback_panel": "SOURCE: this unit-level covariate is not a pre-assignment forecast for each scheduled period.",
        },
    )


def _edge_unit_summary_case(
    *, id: str, rows: list[dict[str, Any]], metric: MetricSpec, refusal_only: bool = True
) -> ParityCase:
    def build() -> Bound:
        import pyarrow as pa

        return builders.from_frame(
            pa.Table.from_pylist(rows),
            shape="summary",
            unit="unit",
            group="arm",
            control="control",
            metrics=[metric],
        )

    return ParityCase(
        id=id,
        build={"from_unit_summary": build},
        refusal_only=refusal_only,
        waive=dict.fromkeys(
            (
                "from_definitions",
                "from_unit_day_artifact",
                "from_unit_panel",
                "from_switchback_panel",
                "from_moments",
            ),
            "SOURCE: this edge scenario is exercised through the unit-summary public constructor.",
        ),
    )


def _edge_cases() -> tuple[ParityCase, ...]:
    empty_arm = [
        {"unit": f"c{i}", "arm": "control", "revenue": float(i), "sessions": 1.0} for i in range(4)
    ]
    zero_variance = [
        {"unit": f"{arm}{i}", "arm": arm, "revenue": 1.0, "sessions": 1.0}
        for arm in ("control", "treatment")
        for i in range(4)
    ]
    ratio_rows = [
        {
            "unit": f"{arm}{i}",
            "arm": arm,
            "revenue": float(i + 1),
            "sessions": 0.0 if arm == "control" else 1.0,
        }
        for arm in ("control", "treatment")
        for i in range(4)
    ]
    near_zero_positive_ratio_rows = [
        {
            "unit": f"{arm}{i}",
            "arm": arm,
            "sessions": 1e-12 if arm == "control" else 1.0,
            "revenue": (1e-12 if arm == "control" else 1.0) * float(i + 1),
        }
        for arm in ("control", "treatment")
        for i in range(4)
    ]
    nonfinite_ratio_rows = [
        {
            "unit": f"{arm}{i}",
            "arm": arm,
            "revenue": float(i + 1),
            "sessions": float("inf") if arm == "control" else 1.0,
        }
        for arm in ("control", "treatment")
        for i in range(4)
    ]
    return (
        _edge_unit_summary_case(
            id="edge-empty-arm", rows=empty_arm, metric=MetricSpec(name="revenue")
        ),
        _edge_unit_summary_case(
            id="edge-zero-variance-arm",
            rows=zero_variance,
            metric=MetricSpec(name="revenue"),
            refusal_only=False,
        ),
        _edge_unit_summary_case(
            id="edge-near-zero-ratio-denominator",
            rows=ratio_rows,
            metric=MetricSpec(name="r", type="ratio", numerator="revenue", denominator="sessions"),
            refusal_only=False,
        ),
        _edge_unit_summary_case(
            id="edge-near-zero-positive-ratio-denominator",
            rows=near_zero_positive_ratio_rows,
            metric=MetricSpec(name="r", type="ratio", numerator="revenue", denominator="sessions"),
            refusal_only=False,
        ),
        _edge_unit_summary_case(
            id="edge-nonfinite-ratio-denominator",
            rows=nonfinite_ratio_rows,
            metric=MetricSpec(name="r", type="ratio", numerator="revenue", denominator="sessions"),
        ),
    )


def _relative_prior_shape_cases() -> tuple[ParityCase, ...]:
    """Use existing evidence shapes for relative posterior replay and view parity."""
    prior = RelativeLiftPrior(distribution=Normal(mu=0.0, sigma=0.10))
    shapes = (
        _breakout_case(),
        _retention_breakout_cohorts_case(),
        _quantile_ties_case(),
        *(case for case in _triggered_day_axis_cases() if case.view in {"daily_lift", "asof_lift"}),
    )
    return tuple(replace(case, id=f"relative_prior_{case.id}", prior=prior) for case in shapes)


def _shared_order_value_case() -> ParityCase:
    """Read the same completed-order ratio as shared YAML and native input."""
    import yaml

    name = "average_order_value"
    plan = AnalysisPlan(
        primary=name, inference={"kind": "asymptotic_mean", "expected_decision_sample_size": 100}
    )
    native = ds.definitions_dict(plan=plan, allocation={"control": 0.5, "treatment": 0.5})
    native["experiments"][0]["n_pre_periods"] = 0
    native["fact_sources"].append(
        {
            "name": "orders",
            "sql": "SELECT 'order' AS event, * FROM fact_orders WHERE status = 'completed'",
            "timestamp_column": "ordered_at",
            "entities": ["user_id"],
            "facts": [{"name": "order", "column": "total_amount"}],
        }
    )
    metadata = {"preferred_direction": "increase", "description": "Value per completed order"}
    native["metrics"] = [
        {
            **metadata,
            "name": name,
            "type": "ratio",
            "entity": "user_id",
            "numerator": {"fact": "order", "aggregation": "sum", "window_days": 1},
            "denominator": {"fact": "order", "aggregation": "count", "window_days": 1},
        }
    ]
    shared = {
        **native,
        "metrics": [],
        "metric_definitions": {
            "file": "shop.metrics.yaml",
            "use": [name],
            "sources": {"orders": "orders"},
            "measures": {"revenue": "order", "order_count": "order"},
            "metrics": {name: {**metadata, "entity": "user", "window_days": 1}},
        },
    }
    portable = """\
version: 1
sources:
  orders: {table: fact_orders, row_key: order_id, entities: {user: user_id}, time: ordered_at}
measures:
  revenue: {source: orders, sum: total_amount}
  order_count: {source: orders, count_rows: true}
metrics:
  average_order_value: {formula: revenue / order_count}
  net_revenue: {formula: revenue - 1}
"""

    def build(*, shared_yaml: bool) -> Bound:
        rows = ds.event_rows(n_per_arm=60)
        con = cast("SQLBackend", ds.duckdb_connection(rows))
        directory = tempfile.TemporaryDirectory(prefix="increment-parity-")
        path = Path(directory.name)
        try:
            con.create_table(
                "fact_orders",
                con.sql("""
                    SELECT row_number() OVER () AS order_id, user_id, event_at AS ordered_at,
                           revenue AS total_amount, 'completed' AS status
                    FROM events WHERE event = 'purchase'
                    UNION ALL
                    SELECT -1, user_id, event_at, 1000000, 'cancelled'
                    FROM events WHERE event = 'purchase' LIMIT 10000
                """),
            )
            (path / "native.yaml").write_text(
                yaml.safe_dump(shared if shared_yaml else native), encoding="utf-8"
            )
            if shared_yaml:
                (path / "shop.metrics.yaml").write_text(portable, encoding="utf-8")
            bound = builders.from_definitions(path, con)
        except BaseException:
            directory.cleanup()
            con.disconnect()
            raise
        _track_cleanup(bound, directory.cleanup)
        if not shared_yaml:
            bound = _publish_and_adopt(con, bound)
        _mark_as_of(bound, ds._EXPERIMENT_END - dt.timedelta(days=1))
        return _track_connection(bound, con) if shared_yaml else bound

    return ParityCase(
        id="shared-completed-order-value",
        build={
            "from_definitions": partial(build, shared_yaml=True),
            "from_unit_day_artifact": partial(build, shared_yaml=False),
        },
        sequential=True,
        slow=True,
    )


def _custom_comparisons_whole_window_case() -> ParityCase:  # noqa: PLR0915
    """Compare one custom whole-window result across the four supported builders."""
    metric_name = "unwindowed_purchase_count"

    def copied_definitions() -> tuple[Path, Callable[[], None]]:
        directory = tempfile.TemporaryDirectory(prefix="increment-custom-comparison-")
        target = Path(directory.name) / "definitions"
        import shutil

        import yaml

        shutil.copytree(Path("examples/definitions"), target)
        metrics_path = target / "metrics.yaml"
        metrics_doc = yaml.safe_load(metrics_path.read_text())
        metrics_doc["metrics"].append(
            {
                "type": "mean",
                "name": metric_name,
                "description": "Purchase count per enrolled user",
                "entity": "user_id",
                "preferred_direction": "increase",
                "fact": "purchase",
                "aggregation": "count",
            }
        )
        metrics_path.write_text(yaml.safe_dump(metrics_doc, sort_keys=False))
        experiments_path = target / "experiments.yaml"
        experiments_doc = yaml.safe_load(experiments_path.read_text())
        experiment_doc = next(
            item for item in experiments_doc["experiments"] if item["name"] == "new_onboarding_v2"
        )
        experiment_doc["plan"]["secondaries"].append(metric_name)
        experiments_path.write_text(yaml.safe_dump(experiments_doc, sort_keys=False))
        return target, directory.cleanup

    def warehouse_pair(*, artifact: bool = False) -> Bound:
        import warnings

        import ibis

        from examples._seed import seed_event_log
        from increment.errors import IncrementWarning

        definitions, cleanup = copied_definitions()
        con = ibis.duckdb.connect()
        seed_event_log(con)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=f"metric '{metric_name}' has window_days=None",
                category=IncrementWarning,
            )
            native = builders.from_definitions(
                str(definitions), con, experiment_name="new_onboarding_v2", store="none"
            )
        _track_cleanup(native, cleanup)
        if artifact:
            return _publish_and_adopt(con, native)
        return _track_connection(native, con)

    def frame_pair(shape: Literal["summary", "panel"]) -> Bound:
        import warnings

        import ibis
        import narwhals.stable.v2 as nw

        from examples._seed import seed_event_log
        from increment._evidence_loaders import load_unit_slices
        from increment.errors import IncrementWarning
        from tests.analysis_factory import bound_source

        definitions, cleanup = copied_definitions()
        con = ibis.duckdb.connect()
        seed_event_log(con)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=f"metric '{metric_name}' has window_days=None",
                category=IncrementWarning,
            )
            native = builders.from_definitions(
                str(definitions), con, experiment_name="new_onboarding_v2", store="none"
            )
        try:
            source = bound_source(native[1])
            metric = next(item for item in source.context.metrics if item.name == metric_name)
            (unit_slice,) = tuple(load_unit_slices(source, metric, "total"))
            table = unit_slice.units.to_native()
            frame = nw.from_native(table, eager_only=True, allow_series=False).rename(
                {"value": metric_name}
            )
            if shape == "panel":
                first = frame.with_columns(
                    (nw.col(metric_name) / 2).alias(metric_name),
                    nw.lit(dt.date(2025, 2, 14)).alias("date"),
                )
                second = frame.with_columns(
                    (nw.col(metric_name) / 2).alias(metric_name),
                    nw.lit(dt.date(2025, 2, 15)).alias("date"),
                )
                frame = nw.concat([first, second], how="vertical")
        finally:
            _close_parity_binding(_track_connection(_track_cleanup(native, cleanup), con))
        metrics = [
            MetricSpec(
                name=metric_name,
                type="mean",
                missing="zero",
                preferred_direction="increase",
            )
        ]
        plan = AnalysisPlan(secondaries=[metric_name])
        if shape == "panel":
            return builders.from_frame(
                frame,
                shape="panel",
                unit="unit_id",
                group="group_id",
                date="date",
                control="control",
                metrics=metrics,
                plan=plan,
            )
        return builders.from_frame(
            frame,
            shape="summary",
            unit="unit_id",
            group="group_id",
            control="control",
            metrics=metrics,
            plan=plan,
        )

    def comparison_probe(name: str, bound: Bound) -> None:
        import narwhals.stable.v2 as nw

        from increment import run
        from increment.estimators import ComparisonResult, UnitComparison

        class MeanDifference(UnitComparison):
            def evaluate(self, units, *, control, treatments):
                control_values = units.filter(nw.col("group_id") == control)["value"].to_numpy()
                control_mean = float(control_values.mean())
                return {
                    arm: ComparisonResult(
                        estimate=float(
                            units.filter(nw.col("group_id") == arm)["value"].to_numpy().mean()
                        )
                        - control_mean
                    )
                    for arm in treatments
                }

        experiment, reader = bound
        result = run(
            experiment,
            reader,
            views=experiment.views,
            comparisons={metric_name: [MeanDifference()]},
        )
        rows = tuple(result.comparisons)
        captured[name] = rows
        if len(captured) != 4:
            return
        baseline = captured["from_unit_summary"]
        assert baseline and all(row.view == "total" for row in baseline)

        def identity(row):
            return (
                row.metric,
                row.comparison,
                row.view_hash,
                row.view,
                row.segment,
                row.population,
                row.ds,
                row.control,
                row.treatment,
            )

        from tests.parity_harness.comparison import nested_close

        expected = {identity(row): row for row in baseline}
        for ingress, ingress_rows in captured.items():
            assert len(ingress_rows) == len(baseline), f"{ingress} total row count differs"
            actual = {identity(row): row for row in ingress_rows}
            assert actual.keys() == expected.keys(), f"{ingress} comparison identities differ"
            for key, expected_row in expected.items():
                actual_row = actual[key]
                assert actual_row.n_control == expected_row.n_control
                assert actual_row.n_treatment == expected_row.n_treatment
                assert actual_row.estimate is not None and expected_row.estimate is not None
                assert nested_close(actual_row.estimate, expected_row.estimate), (
                    f"{ingress} comparison estimate differs for {key}"
                )

    captured: dict[str, tuple[Any, ...]] = {}
    return ParityCase(
        id="custom-comparisons-whole-window",
        build={
            "from_unit_summary": partial(frame_pair, "summary"),
            "from_unit_panel": partial(frame_pair, "panel"),
            "from_definitions": warehouse_pair,
            "from_unit_day_artifact": partial(warehouse_pair, artifact=True),
        },
        metrics=(metric_name,),
        source_probe=comparison_probe,
    )


PARITY_CASES: tuple[ParityCase, ...] = (
    *_edge_cases(),
    _shared_order_value_case(),
    _custom_comparisons_whole_window_case(),
    _arm_facts_parity_case(),
    _categorical_cuped_moments_case(),
    _bare_metric_name_frame_case(),
    _cuped_covariate_name_frame_case(),
    _triggered_sitewide_population_results_case(),
    *_triggered_day_axis_cases(),
    _triggered_sequential_case(),
    _triggered_encouragement_compliance_case(),
    _exact_conversion_case(export_from="from_definitions"),
    _exact_conversion_case(export_from="from_unit_panel"),
    _exact_retention_case(export_from="from_definitions"),
    _exact_retention_case(export_from="from_unit_panel"),
    _encouragement_multi_metric_breakout_case(),
    _inferred_null_metric_case(),
    _switchback_neighboring_integer_case(),
    _cuped_external_prediction_case(),
    _mean_ratio_conversion_cuped_case(),
    _artifact_context_format_two_case(),
    _artifact_context_format_one_refusal_case(),
    _dashboard_group_data_case(),
    _prior_reset_case(),
    _fixed_horizon_case(
        id="portable_subset_with_winsorized_sibling",
        breakout=False,
        include_cuped=False,
        unselected_winsorized_sibling=True,
    ),
    _fixed_horizon_case(
        id="audit-artifact-rounded-aggregates",
        breakout=False,
        include_cuped=False,
        rounded_events=True,
    ),
    _retention_breakout_cohorts_case(),
    _fixed_horizon_case(
        id="audit-cuped-covariate-rescaling",
        breakout=False,
        ratio_numerics="rescaled",
    ),
    _fixed_horizon_case(
        id="audit-ratio-neighboring-means",
        breakout=False,
        ratio_numerics="neighboring",
    ),
    _lift_prior_case("normal"),
    _lift_prior_case("student_t"),
    _lift_prior_case("mixture"),
    _lift_prior_case("normal", relative=True),
    _lift_prior_case("student_t", relative=True),
    _lift_prior_case("mixture", relative=True),
    *_relative_prior_shape_cases(),
    _breakout_case(),
    _breakout_case(boolean=True),
    _dashboard_breakout_reads_case(),
    _exploratory_metrics_case(),
    _window_spelling_case(native_spelling="zulu"),
    _window_spelling_case(native_spelling="offset"),
    _sequential_missing_zero_mean_ratio_case(),
    _sequential_missing_zero_mean_ratio_case(messy=True),
    _sequential_asymptotic_mean_case(),
    _source_horizon_case(),
    _source_horizon_case(pinned_dimension=True),
    _ratio_component_horizon_case(),
    _ratio_component_horizon_case(complete=True),
    _adjusted_ratio_anchor_case(),
    _adjusted_ratio_anchor_case(separated=True),
    _sequential_composed_itt_and_uptake_case(),
    _sequential_composed_itt_and_uptake_case(exclusion_declared=False),
    _sequential_composed_itt_and_uptake_case(metric_free=True),
    _sequential_unbounded_retention_catalog_case(),
    _sequential_composed_family_ebh_case(),
    _sequential_registered_breakout_discrete_case(),
    _sequential_registered_breakout_continuous_case(),
    _sequential_automatic_breakout_discrete_case(),
    _sequential_automatic_breakout_continuous_case(),
    _sequential_automatic_multi_arm_exact_case(),
    _sequential_automatic_multi_arm_exact_case(declared_registration="registered"),
    _sequential_automatic_multi_arm_exact_case(declared_registration="explicit"),
    _sequential_boolean_segment_case("always_valid", automatic=True),
    _sequential_boolean_segment_case("always_valid", automatic=False),
    _sequential_boolean_segment_case("asymptotic_mean", automatic=True),
    _sequential_boolean_segment_case("asymptotic_mean", automatic=False),
    _multiplicity_roles_case(),
    _nonpositive_mean_case(),
    _clustered_negative_mean_case(),
    _clustered_assignment_integrity_case(),
    _clustered_negative_mean_case(zero_treatment=True),
    _cluster_export_refusal_case(),
    _encouragement_itt_case(),
    _encouragement_itt_case(dense=True),
    _conversion_route_case(),
    _conversion_route_breakout_case(),
    _conversion_route_encouragement_case(),
    _conversion_route_observational_case(),
    _binary_breakout_ancillary_uptake_case(),
    _binary_breakout_ancillary_uptake_case(include_fact_only_unit=True),
    _encouragement_declared_definitions_case(),
    _encouragement_declared_definitions_case(exclusion_declared=False),
    _encouragement_declared_definitions_case(supplied_design=True),
    _uptake_timestamp_boundaries_case(),
    _encouragement_declared_definitions_case(missing_treatment_outcomes=True),
    _encouragement_declared_definitions_case(metric_free=True),
    _encouragement_guardrail_late_rows_case(),
    _encouragement_guardrail_late_only_case(),
    _encouragement_margin_guardrail_case(),
    _encouragement_margin_guardrail_late_only_case(),
    _encouragement_fcr_reestimation_case(),
    _observational_covariate_case(),
    _observational_conversion_case(),
    _observational_aipw_conversion_case(),
    _observational_multiplicity_case(),
    _observational_quantile_case(),
    _observational_aipw_dml_case(),
    _observational_aipw_dml_case(default_sensitivity=True),
    _observational_categorical_case(),
    _observational_categorical_case(missing_levels=True),
    _sequential_mixed_quantile_catalog_case(),
    _quantile_ties_case(),
    _quantile_ties_case(family=True),
    _quantile_ties_case(unselected_conversion_sibling=True),
    _exact_binomial_beyond_the_former_arm_ceiling_case(),
    _winsor_three_arm_case(),
    _winsor_zero_inclusive_case(1),
    _winsor_size_routed_case(),
    _mixed_cuped_multicovariate_case(),
) + capability_cases()

# Every pull request runs this covering subset; the other cases run in the exhaustive gate.
# Each constructor shows every capability family it has anywhere in `PARITY_CASES` (metric
# type, method and estimand, view, population, inference route, refusal code) through the case
# with the shortest recorded CI duration; `test_parity_harness` checks the coverage.
_PR_PARITY_CASE_IDS = (
    "edge-empty-arm",
    "edge-zero-variance-arm",
    "edge-near-zero-positive-ratio-denominator",
    "lift_prior_relative_normal_mean_ratio_conversion_cuped",
    "edge-nonfinite-ratio-denominator",
    "categorical-cuped-moments-format-13",
    "bare_metric_name_summary_panel",
    "cuped_covariate_name_summary_panel",
    "triggered_daily",
    "triggered_daily_lift",
    "triggered_asof",
    "triggered_sequential_asymptotic_mean",
    "triggered_encouragement_compliance_asof",
    "exact_counts_retention_cohort_boundary_export_from_unit_panel",
    "audit-switchback-neighboring-integers",
    "artifact_context_format_one_refusal",
    "audit-sequential-missing-zero",
    "audit-sequential-messy-mean-conversion",
    "audit-adjusted-ratio-anchor",
    "audit-compliance-only-sequential-unbounded-retention-catalog",
    "sequential_automatic_breakout_continuous_bonferroni",
    "sequential_automatic_multi_arm_exact",
    "sequential_registered_registration_native_artifact_identity",
    "sequential_boolean_segments_automatic_exact_bernoulli",
    "clustered_zero_relative_variance_preserves_point_and_additive_interval",
    "conversion_route_breakout_segments",
    "encouragement_supplied_design_definitions",
    "audit-compliance-only-outcome-missingness",
    "audit-compliance-only-empty-catalog",
    "encouragement_margin_guardrail_late_only",
    "observational_iptw_conversion_diagnostics",
    "observational_aipw_conversion_diagnostics",
    "observational_quantile_refused_at_the_readout_seam",
    "observational_aipw_dml_covariate_adjusted",
    "observational_categorical_covariate_missing_levels",
    "audit-quantile-family",
    "winsor-percentile-zero-inclusive-2-arm",
    "mixed-cuped-multicovariate-fixed-horizon",
    "scalar_sequential_mean_cuped_asymptotic",
    "shared-completed-order-value",
    "custom-comparisons-whole-window",
)
_CASES_BY_ID = {case.id: case for case in PARITY_CASES}
PR_PARITY_CASES: tuple[ParityCase, ...] = tuple(
    _CASES_BY_ID[case_id] for case_id in _PR_PARITY_CASE_IDS
)
