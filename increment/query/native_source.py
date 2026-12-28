"""DefinitionsMomentSource: the warehouse `MomentSource` over the
definitions/ibis pipeline - the raw-events sibling of `SqlPanelSource`,
`FrameTotalsSource`, `FramePanelSource`, `MomentsSource`. The only
substrate offering every grain plus SQL introspection, because it
alone retains raw fact tables.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import ibis
import ibis.expr.datatypes as ibis_dt
import ibis.expr.types as ir
from ibis import Table
from ibis import to_sql as ibis_to_sql

from increment._analysis_config import (
    effective_methods,
    ensure_covariate_binding_compatible,
    overlay_configs,
    resolve_configs,
)
from increment._compile_gaps import load_dialect_compiler, translating_compile_gaps
from increment._cuped_evidence import (
    CUPED_EVIDENCE_FORMAT,
    method_key,
    portable_cuped_rows,
    portable_requests,
)
from increment._evidence_refusals import winsorization_request_payload
from increment._evidence_types import (
    AssignmentEvidence,
    AssignmentRequest,
    BreakoutIdentity,
    EvidenceScope,
    MomentsRequest,
    evidence_scope_dependencies,
)
from increment._frame_validation import (
    COVARIATE_COLUMN_MISSING as _NATIVE_COVARIATE_MISSING,
)
from increment._frame_validation import (
    COVARIATE_IMPUTE_ALL_NULL as _NATIVE_COVARIATE_IMPUTE_ALL_NULL,
)
from increment._frame_validation import warn_covariate_filled
from increment._immutable import _FrozenMapping
from increment._moment_plan import COMPLIANCE_ARM_FROM_CLUSTER_ROW, DAY_GRAIN
from increment._source_operations import DashboardGroupData
from increment._source_types import (
    MOMENTS_BATCH_OWNERS,
    EvidenceCapabilities,
    ScalarEvidenceDeclaration,
)
from increment._window import NO_DATA_SIGNAL, outcome_band
from increment.errors import PACKAGE_FRAMES, CodedError, RefusalSpec
from increment.errors import refuse as _refuse
from increment.errors import warn as _warn_spec
from increment.estimation._readout_refusals import refuse_observational_quantile
from increment.query._native_dashboard import (
    _dashboard_quantiles,
    _observed_dashboard_group,
    _retained_dashboard_groups,
)
from increment.query._native_day_source import (
    _DaySource,
    _refuse_missing_pre_period,
    _refuse_unsupported_day_metric,
)
from increment.query._native_materialization import _NativeMaterializationMixin
from increment.query._native_refusals import (
    _NATIVE_COMPLIANCE_DESIGN_MISMATCH,
    _NATIVE_COVARIATE_AMBIGUOUS,
    _NATIVE_COVARIATE_AS_OF,
    _NATIVE_COVARIATE_DTYPE,
    _NATIVE_COVARIATE_KIND,
    _NATIVE_COVARIATE_UNRESOLVED,
    _NATIVE_EXPERIMENT_KEY_UNMATCHED,
    _NATIVE_FACT_NO_ROWS,
    _NATIVE_TRIGGER_EVIDENCE_REQUIRED,
    _percentile_winsorization,
    _refuse_operation,
)
from increment.query._native_triggered import TriggeredPopulationSource
from increment.query._summary_sql import SummarySqlStages
from increment.query._timestamps import _naive_utc, _naive_utc_ts, _utc_timestamp_literal
from increment.query.artifact_contract import ArtifactStore
from increment.query.artifact_ports import artifact_query_ports
from increment.query.builders import (
    _apply_filter,
    _attach_uptake_flag,
    _censor_to_observable_window,
    _dense_unit_days,
    _local_date,
    _observable_window_flags,
    _scope_exposure_events,
    _uptake_events_in_elapsed_window,
    _windowed_fact_sum,
    breakout_property_table,
    canonical_dimension_value,
    cluster_exposure_counts,
    cohort_group_summary,
    compliance_event_horizon,
    component_day_stats,
    component_window_values,
    daily_exposure_counts,
    daily_group_summary,
    emit_centered_moments,
    first_exposures,
    group_summary,
    join_breakout_dimension,
    join_pre_period_covariate,
    join_unit_covariates,
    measure_rows,
    metric_events,
    observed_outcome_cohort,
    outcome_rows,
    panel_rows,
    panel_spine,
    post_exposure_stats,
    pre_period_rows,
    pre_period_stats,
    resolved_measure_key,
    site_rows,
    site_volume,
    triggered_population,
    union_event_horizon,
    unit_day_panel,
    unit_day_spine_stats,
    unit_totals,
    units_after_cutoff,
    warn_censored_units,
    window_bound_stats,
    winsorize_unit_totals,
)
from increment.query.fact_resolution import (
    NullValueCount,
    OutcomeRows,
    PanelRows,
    PrePeriodRows,
    _dim_joined_fact_table,
    _find_fact_source,
    _rename_to_builder_cols,
    _resolve_breakout_fact_source,
    _resolve_value_column,
    checked_rows,
    covariate_ref,
    fact_null_policy,
    fact_refs,
    null_value_count,
    refuse_null_fact_values,
    resolve_fact_source_sql,
    resolve_shared_roster,
    validate_fact_source_schema,
    validate_shared_fact,
    validate_shared_roster,
    with_null_counts,
)
from increment.query.integrity import (
    arm_counts,
    enforce_mixed_assignments,
    mixed_assignment_snapshot,
    validate_cluster_labels,
    validate_cluster_uniqueness,
)
from increment.query.native_contract import (
    _NATIVE_COVARIATE_RESERVED,
    _OUTCOMES_INCOMPLETE_ROUTES,
    _SITEWIDE_OUTCOMES_INCOMPLETE,
    DayEvidenceSource,
    SitewideEvidence,
)
from increment.query.session import (
    SourceScope,
    SourceSnapshotEvidence,
    WarehouseSession,
    _remember_materialized,
    _temporary_relation_exists,
    _temporary_relation_locator,
)
from increment.query.session import _raise as session_raise
from increment.semantics.artifact import UnitDayArtifactRef
from increment.semantics.design import Encouragement
from increment.semantics.models import (
    Breakout,
    ConversionMetric,
    CupedCovariate,
    CupedCovariateBinding,
    Definitions,
    Experiment,
    FactNullPolicy,
    Factor,
    FactSource,
    MeanMetric,
    Measure,
    Metric,
    ObservationalDeclaration,
    QuantileMetric,
    RatioMetric,
    RetentionMetric,
    covariate_properties,
    outcome_properties,
    refuse_outcome_properties,
)
from increment.semantics.shared import (
    _refuse_shared_trigger,
    _refuse_uncaptured_shared_metric,
    refuse_shared_metric,
)
from increment.sequential_source import SequentialSourceMixin, registered_arms
from increment.sources import (
    MIXED_ASSIGNMENT_LABEL,
    UNASSIGNED_LABEL,
    BreakoutMomentsSource,
    ComplianceArm,
    ComplianceSummary,
    SourceContext,
    SourceOperation,
    _BuiltinMomentSource,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    import pyarrow as pa

    from increment._analysis_config import ResolvedMetricConfig
    from increment._evidence_types import RowValue
    from increment._interaction_types import InteractionHistoryCapture, InteractionHistoryRequest
    from increment.decision import CompiledDecisionPlan
    from increment.query.interaction_history import _HistorySession, _HistorySource
    from increment.semantics.design import Observational, Randomized
    from increment.semantics.interaction_history import HistoryRole
    from increment.semantics.interaction_scan import (
        CombinationCell,
        CombinationFeed,
        CombinationRegistration,
        ExperimentIdentity,
        FocalSourceFacts,
        InteractionCombination,
        InteractionScanPlan,
        StudyFeedFact,
        _PairAssignmentSource,
    )
    from increment.semantics.models import FactRef
    from increment.semantics.overlap import OverlapEvidence
    from increment.semantics.shared import BoundSharedMetric, SharedRoster
    from increment.sequential_state import SequentialCheckpoint
    from increment.sources import Grain, _BuiltinMomentSource


def ArtifactPublisher(*args: Any, **kwargs: Any) -> Any:
    return artifact_query_ports().publisher.ArtifactPublisher(*args, **kwargs)


def _effective_snapshot_edge(*args: Any, **kwargs: Any) -> Any:
    return artifact_query_ports().publisher._effective_snapshot_edge(*args, **kwargs)


_SNAPSHOT_HORIZON_RELATION_KEY = "__increment_readout_snapshot_horizon__"
_SHARED_ROSTER_STREAM_PREFIX = "shared-roster:"
_FACT_FRESHNESS_KEY_PREFIX = "fact-freshness:"


def _shared_roster_stream(roster: SharedRoster) -> str:
    return f"{_SHARED_ROSTER_STREAM_PREFIX}{roster.table}:{roster.key}"


def _shared_fact_keys(bindings: Sequence[BoundSharedMetric]) -> dict[str, set[str]]:
    keys: dict[str, set[str]] = {}
    for binding in bindings:
        for fact in binding.facts:
            keys.setdefault(fact.source, set()).add(fact.row_key)
    return keys


@dataclass(frozen=True, slots=True)
class _ScalarBreakoutPreparation:
    dimension: str
    properties: Table
    refusals: dict[str, list[tuple[str, str, RefusalSpec, Mapping[str, object]]]]


_RETAINED_SNAPSHOT_INTEGRITY_SOURCES: ContextVar[tuple[int, ...]] = ContextVar(
    "_RETAINED_SNAPSHOT_INTEGRITY_SOURCES", default=()
)


def _merged_column_hints(
    candidates: Mapping[str, list[tuple[str | None, str | None]]],
) -> dict[str, tuple[str | None, str | None]]:
    """Per-SQL hints that hold for every candidate; a disagreeing coordinate is unscoped."""
    hints: dict[str, tuple[str | None, str | None]] = {}
    for sql, candidate_hints in candidates.items():
        unit_col, timestamp_col = candidate_hints[0]
        hints[sql] = (
            unit_col if all(hint[0] == unit_col for hint in candidate_hints) else None,
            timestamp_col if all(hint[1] == timestamp_col for hint in candidate_hints) else None,
        )
    return hints


def _fact_freshness_key(fact: str) -> str:
    """Pin key of *fact*'s freshness aggregate, which no source SQL string can equal."""
    return f"{_FACT_FRESHNESS_KEY_PREFIX}{fact}"


def _fact_freshness_table(fact_tbl: Table, fact: str) -> Table:
    """One row: *fact*'s latest timestamp over its whole source, null when it has none.

    Nothing prunes this aggregate, so freshness survives a window that excludes
    every row of the fact.
    """
    scoped = fact_tbl.filter(fact_tbl.event == fact)
    return scoped.aggregate(loaded_through=scoped.ts.max())


def _enrolled_accounting(enrolled: Table, observed: Table, keys: Sequence[str]) -> Table:
    """Assigned accounting over every enrolled unit.

    *enrolled* holds one ``enrolled`` count per key. *observed* holds the units the
    observation cutoff left in the readout: ``observed_units`` is their number, and
    ``no_observed`` and ``not_mature`` their exclusions. An enrolled unit that *observed*
    omits was enrolled after the cutoff, so it has no observed outcome and counts as
    ``no_observed``.
    """
    joined = enrolled.left_join(observed, list(keys))
    return joined.mutate(
        assigned=joined.enrolled,
        no_observed=ibis.coalesce(joined.no_observed, 0)
        + joined.enrolled
        - ibis.coalesce(joined.observed_units, 0),
        not_mature=ibis.coalesce(joined.not_mature, 0),
    ).drop("enrolled", "observed_units")


def _display_group_summary(
    combined: Table, accounting_rows: Sequence[Table], metrics: Sequence[Metric], exposures: Table
) -> Table:
    """Display-grade group summary: normalized per-metric moments joined onto assigned accounting."""
    keys = ["metric", "__request", "group_id"]
    window = ibis.window(group_by=keys)
    scaled = combined.mutate(
        scale_y=combined.y.abs().max().over(window),
        scale_y_den=combined.y_den.abs().max().over(window),
    )
    normalized = scaled.mutate(
        y=scaled.y / (scaled.scale_y > 0).ifelse(scaled.scale_y, 1.0),
        y_den=scaled.y_den / (scaled.scale_y_den > 0).ifelse(scaled.scale_y_den, 1.0),
    )
    scales = scaled.group_by(keys).aggregate(
        scale_y=scaled.scale_y.max(), scale_y_den=scaled.scale_y_den.max()
    )
    summary = group_summary(normalized, by=["__request"]).left_join(scales, keys)
    all_units = ibis.union(*accounting_rows)
    enrolled = ibis.union(
        *(
            exposures.group_by("group_id")
            .aggregate(enrolled=exposures.unit_id.nunique())
            .mutate(metric=ibis.literal(item.name), __request=ibis.literal(index))
            for index, item in enumerate(metrics)
        )
    )
    observed_accounting = all_units.group_by(keys).aggregate(
        observed_units=all_units.count(),
        no_observed=ibis.coalesce(all_units.count(where=~all_units.observed), 0),
        not_mature=ibis.coalesce(
            all_units.count(where=all_units.observed & ~all_units.complete), 0
        ),
        observation_end=all_units.observation_end.max(),
        event_count=all_units.event_count.sum(where=all_units.observed & all_units.complete),
    )
    accounting = _enrolled_accounting(enrolled, observed_accounting, keys)
    return accounting.left_join(summary, keys, rname="{name}_summary")


class DefinitionsMomentSource(_NativeMaterializationMixin, SequentialSourceMixin):
    """MomentSource over the definitions/ibis pipeline - the warehouse
    sibling of SqlPanelSource, FrameTotalsSource, FramePanelSource,
    MomentsSource. The one substrate offering every grain plus SQL
    introspection, because it alone retains raw fact tables.

    Public ``design``/``plan`` read-only properties mirror the frame
    sources' convention (``FrameTotalsSource.design``/``.plan``,
    ``FramePanelSource.design``/``.plan``): the identification mechanism
    and the fully-resolved ``AnalysisPlan`` this instance was constructed
    under. ``plan`` is a required constructor argument, so it is always
    set (never ``None``). ``design`` defaults to ``None`` for direct source
    construction, while ``from_definitions`` resolves and passes the
    declared design. This instance has no
    ``design`` setter; callers that need a different design should build a
    new source through the appropriate constructor.

    """

    supports_retained_snapshot_integrity_reuse: bool = True

    capabilities: frozenset[Grain] = frozenset({"total", "daily", "asof"})
    operations: frozenset[SourceOperation] = frozenset(
        {
            "allocation_history",
            "readout_snapshot",
            "readout_execution",
            "dashboard_group_data",
            "materialize",
            "triggered_counts",
            "triggered_source",
            "sitewide_evidence",
            "export_moments",
            "moments_source",
            "panel_sql",
            "summary_sql",
            "breakout_summaries",
            "factor_summaries",
            "breakout_source",
            "breakout_sources",
            "day_source",
            "exploratory_source",
            "unit_counts",
        }
    )
    shape: Literal["unit_summary", "unit_panel"] | None = None

    @property
    def evidence(self) -> EvidenceCapabilities:
        shared = self._defs._shared_metrics
        return EvidenceCapabilities(
            kind="definitions",
            grains=self.capabilities,
            breakouts=tuple(self.breakouts),
            shape=self.shape,
            operations=self.operations,
            capture="snapshot",
            unit_rows=True,
            raw_outcomes=True,
            method_fit="warehouse",
            compliance_axis="asof" if isinstance(self.context.design, Encouragement) else "none",
            count_grains=frozenset(
                {"unit", "assignment"}
                | ({"cluster"} if self.context.cluster is not None else set())
                | ({"triggered"} if self.context.trigger_name is not None else set())
            ),
            populations=frozenset(
                {"assigned"} | ({"triggered"} if self.context.trigger_name is not None else set())
            ),
            sequential_capture="asof",
            scalar=ScalarEvidenceDeclaration(
                bindings=None,
                moments_only=False,
                recipe_fixed=False,
                recipe_configs=(),
                anonymous_metrics=frozenset(),
                method_evidence=True,
                breakout_evidence=True,
                covariate_grains=None,
            ),
            available_covariates=None,
            assignment_relation=(
                "ledger" if self._experiment.assignment_ledger is not None else "reduced"
            ),
            sql_grains=frozenset({"total"}),
            value_scale_overrides=False,
            fixed_triggered=True,
            windowed_breakout_quantiles=True,
            temporal_quantiles=False,
            temporal_clusters=False,
            dimensioned_daily_metrics="declared",
            snapshot_required_metrics=()
            if shared is None
            else tuple(binding.name for binding in shared.metrics),
            roster_required_metrics=()
            if shared is None
            else tuple(binding.name for binding in shared.metrics if binding.roster is not None),
        )

    def declaration_identity(self) -> Mapping[str, Any]:
        """Return source declarations without capture or observation values."""
        return {
            "experiment": self._experiment,
            "definitions": self._defs,
            "metrics": self._metrics,
            "observation_mapping": self._sequential_observation_mapping(),
        }

    def _interaction_history_supported(self) -> bool:
        if self._con.name != "duckdb":
            return False
        from ibis.backends.duckdb import Backend

        if not isinstance(self._con, Backend):
            return False
        rows = self._con.con.execute(
            "SELECT path, readonly FROM system.main.duckdb_databases() WHERE NOT internal"
        ).fetchall()
        if len(rows) != 1 or not rows[0][1] or rows[0][0] is None:
            return False
        path = Path(rows[0][0])
        return path.is_file() and not path.with_suffix(path.suffix + ".wal").exists()

    def _interaction_require_route(self) -> None:
        if not self._interaction_history_supported():
            _refuse_operation(
                operation="interaction_history",
                request={},
                offered=tuple(sorted(self.operations)),
                route=(
                    "use definitions over one checkpointed DuckDB file opened read-only, "
                    "or the manual overlap capture route"
                ),
            )

    @contextmanager
    def _interaction_pin(
        self,
        relations: Mapping[HistoryRole, Table],
        *,
        assignments: Mapping[str, Table],
        metrics: Sequence[str],
    ) -> Iterator[tuple[_HistorySource, Mapping[HistoryRole, Table], _HistorySession]]:
        from increment.query.interaction_history import _assignment_key
        from increment.query.overlap import _fact_queries

        snapshot = self._require_source_snapshot_evidence(operation="interaction_history")
        scratch = WarehouseSession(self._con, self._defs, source_snapshot_evidence=snapshot)
        owned = None
        try:
            by_name = {item.name: item for item in self._defs.metrics}
            queries = []
            for name in metrics:
                metric = by_name[name]
                assert isinstance(metric, (MeanMetric, ConversionMetric))
                dependencies = _fact_queries(self._defs, metric.fact)
                assert dependencies is not None
                queries.extend(dependencies)
            exposure = self._exp_lookup_exposures[self._experiment.exposure]
            if exposure.sql is not None:
                queries.append(exposure.sql)
            else:
                assert exposure.fact is not None
                dependencies = _fact_queries(self._defs, exposure.fact)
                assert dependencies is not None
                queries.extend(dependencies)
            if self._experiment.assignment_ledger is not None:
                queries.append(self._experiment.assignment_ledger.sql)
            assignment_streams = {
                _assignment_key(query): table for query, table in assignments.items()
            }
            owned = self._session.pin_sources(
                tuple(queries),
                extra_relations={
                    **assignment_streams,
                    **{f"interaction:{role}": table for role, table in relations.items()},
                },
                retain_snapshot_inputs=True,
            )
            originals = self._session._snapshot_inputs
            if originals is not None and owned._snapshot_inputs is not None:
                owned._snapshot_inputs = {
                    query: originals.get(query, table) if query in queries else table
                    for query, table in owned._snapshot_inputs.items()
                }
            pinned = DefinitionsMomentSource(
                owned,
                self._experiment,
                self._metrics,
                store="none",
                on_mixed_assignment=self._on_mixed_assignment,
                backend=self._backend,
                design=self.context.design,
                plan=self.context.plan,
            )
            relations = {role: owned.source_sql(f"interaction:{role}") for role in relations}
            yield cast("_HistorySource", pinned), relations, scratch
        finally:
            scratch.drop_materialized()
            if owned is not None:
                owned.drop_materialized()

    def _interaction_metric_watermarks(
        self, names: Sequence[str], cutoff: dt.datetime
    ) -> tuple[tuple[str, dt.datetime | None], ...]:
        snapshot = self._require_source_snapshot_evidence(operation="interaction_history")
        metrics = {metric.name: metric for metric in self._defs.metrics}
        result = []
        for name in names:
            metric = metrics[name]
            assert isinstance(metric, (MeanMetric, ConversionMetric))
            feed, _ = _find_fact_source(self._defs, metric.fact)
            mark = snapshot.complete_through_by_feed.get(feed.name)
            result.append((name, min(cutoff, mark) if mark is not None else None))
        return tuple(result)

    def _interaction_null_checks(self, metric: Metric, cohort: Table) -> None:
        from ibis.backends.duckdb import Backend

        from increment.query.overlap import _query

        anchors = self._get_exposures().semi_join(cohort.select("unit_id"), "unit_id")
        counts = self._null_value_counts((OutcomeRows(metric, anchors),))
        query = with_null_counts(ibis.literal(0).name("_").as_table(), counts)
        backend = cast("Backend", self._con)
        for row in _query(backend.con, backend, query):
            if row["_fact_null_count_row"]:
                refuse_null_fact_values(counts, row)

    def _interaction_sql_relation(self, query: str, scratch: _HistorySession) -> Table:
        from ibis.backends.duckdb import Backend
        from sqlglot import exp, parse_one

        from increment.query.overlap import _execute_sql

        backend = cast("Backend", self._con)
        session = cast("WarehouseSession", scratch)
        name = session.temp_name("interaction_draw", str(len(session._materialized)))
        relation = _temporary_relation_locator(backend, name)
        if relation is None or _temporary_relation_exists(backend, relation):
            session_raise("query.session.snapshot.materialization_failed")
        _remember_materialized(session._materialized, relation)
        quoted = exp.to_identifier(name, quoted=True).sql(dialect="duckdb")
        statement = parse_one(f"CREATE TEMP TABLE {quoted} AS {query}", dialect="duckdb")
        _execute_sql(backend.con, backend, statement)
        return backend.table(name, database=("temp", "main"))

    def _interaction_assignment_relation(self, experiment: Experiment) -> Table | None:
        from increment.query.interaction_history import _assignment_key

        def resolve(query: str) -> Table:
            return self._session.source_sql(_assignment_key(query))

        exposure_def = self._exp_lookup_exposures[experiment.exposure]
        if exposure_def.sql is not None:
            raw = resolve(exposure_def.sql)
            if not {"unit_id", "group_id", "ts"}.issubset(raw.columns):
                return None
        feed = _find_fact_source(self._defs, exposure_def.fact)[0] if exposure_def.fact else None
        dims = {dim.name: dim for dim in self._defs.dim_sources}
        for name in feed.dims if feed is not None else ():
            dim = dims[name]
            validity = dim.validity
            required = {
                dim.entity,
                *(prop.column for prop in dim.properties),
                *(
                    (validity.changed_at, validity.valid_from, validity.valid_to)
                    if validity is not None
                    else ()
                ),
            } - {None}
            if not required.issubset(resolve(dim.sql).columns):
                return None
        try:
            exposure, keyed = self._unscoped_exposure_events(
                experiment.exposure, dim_joined=False, source_sql=resolve
            )
        except CodedError as error:
            if feed is None:
                raise
            if error.code == "definition.fact_source.missing_columns":
                if error.context["fact_source"] != feed.name:
                    raise
                return None
            # A malformed candidate dimension affects only that candidate.
            if error.code.startswith("query.dims.") and error.context.get("name") in feed.dims:
                return None
            raise
        if not {"unit_id", "group_id", "ts"}.issubset(exposure.columns):
            return None
        if keyed:
            exposure = self._scope_to_experiment_key(exposure, experiment.name)
        for flt in exposure_def.filters:
            exposure = _apply_filter(exposure, flt)
        if not exposure.ts.type().is_timestamp():
            return None
        records = exposure.select(
            unit_id=exposure.unit_id.cast("string"),
            arm=exposure.group_id.cast("string"),
            recorded_at=_naive_utc(exposure.ts),
        )
        ledger = experiment.assignment_ledger
        if ledger is None:
            return records
        table = resolve(ledger.sql)
        roles = ledger.roles
        if any(
            role not in roles or roles[role] not in table.columns
            for role in ("experiment", "unit", "arm", "allocated_at")
        ):
            return None
        if not table[roles["allocated_at"]].type().is_timestamp():
            return None
        table = table.filter(table[roles["experiment"]] == experiment.name)
        ledger_time = _naive_utc(table[roles["allocated_at"]])
        exposure_type = cast("ibis_dt.Timestamp", records.recorded_at.type())
        ledger_type = cast("ibis_dt.Timestamp", ledger_time.type())
        clock = exposure_type.copy(scale=max(exposure_type.scale or 6, ledger_type.scale or 6))
        return records.mutate(recorded_at=records.recorded_at.cast(clock)).union(
            table.select(
                unit_id=table[roles["unit"]].cast("string"),
                arm=table[roles["arm"]].cast("string"),
                recorded_at=ledger_time.cast(clock),
            )
        )

    def interaction_history(self, request: InteractionHistoryRequest) -> InteractionHistoryCapture:
        """Acquire shared original assignments and bounded metric evidence."""
        self._interaction_require_route()
        from increment.query.interaction_history import interaction_history

        return interaction_history(cast("_HistorySource", self), request)

    def interaction_history_focal_facts(
        self, request: InteractionHistoryRequest
    ) -> FocalSourceFacts | None:
        """Recheck the sealed history and the reader's actual focal projections."""
        self._interaction_require_route()
        from increment.query.interaction_history import interaction_history_focal_facts

        return interaction_history_focal_facts(cast("_HistorySource", self), request)

    def _interaction_outcome_relation(
        self,
        metric: Metric,
        cohort: Table,
        *,
        start: dt.datetime,
        end: dt.datetime,
        cutoff: dt.datetime,
    ) -> Table:
        """Reconstruct ordinary metric values without replacing their original anchors."""
        snapshot = self._require_source_snapshot_evidence(operation="interaction_history")
        edge, certified = self._metric_snapshot_edges(metric, snapshot)
        final_day = end.date() - dt.timedelta(days=1)
        experiment = self._experiment.model_copy(
            update={"observation_end": dt.datetime.combine(final_day, dt.time())}
        )
        anchors = self._get_exposures().semi_join(cohort.select("unit_id").distinct(), "unit_id")
        events = self._metric_primary_events(metric)
        events = events.filter(
            events.ts >= _utc_timestamp_literal(events.ts, start),
            events.ts < _utc_timestamp_literal(events.ts, end),
            events.ts <= _utc_timestamp_literal(events.ts, cutoff),
        )
        spine, stats = unit_day_spine_stats(
            anchors, events, experiment, metric.name, end_date=ibis.literal(final_day)
        )
        totals = unit_totals(
            spine,
            stats,
            metric,
            experiment,
            data_as_of=edge,
            warn_on_censoring=False,
        )
        anchor_flags = anchors.mutate(
            first_exposure_date=_local_date(anchors.first_exposure_ts, experiment),
            ds=_local_date(anchors.first_exposure_ts, experiment),
        )
        observed_day, mature, _ = _observable_window_flags(anchor_flags, metric, experiment, edge)
        flags = anchor_flags.select(
            "unit_id", anchor_present=ibis.literal(True), mature=observed_day & mature
        )
        joined = cohort.left_join(flags, "unit_id").select(
            cohort, flags.anchor_present, flags.mature
        )
        joined = joined.left_join(totals, "unit_id").select(joined, value=totals.y)
        complete = cutoff >= end and certified is not None and certified >= final_day
        pending = cast(
            "ir.BooleanValue",
            joined.anchor_present.fill_null(False) & ~joined.mature.fill_null(False)
            if complete
            else ibis.literal(True),
        )
        return joined.select(
            cohort.columns,
            metric=ibis.literal(metric.name),
            value=pending.ifelse(ibis.null("float64"), joined.value),
            finalized_at=pending.ifelse(ibis.null("timestamp('UTC')"), ibis.literal(end)),
        )

    def interaction_focal_facts(self, plan: InteractionScanPlan) -> FocalSourceFacts | None:
        """Verify focal facts on this pinned source if its backend can seal them."""
        if self._con.name != "duckdb":
            return None
        from increment.query.overlap import interaction_focal_facts

        return interaction_focal_facts(self, plan)

    def interaction_pair_facts(
        self,
        evidence: OverlapEvidence,
        tables: Mapping[str, tuple[str, str, str]],
        focal: ExperimentIdentity,
    ) -> tuple[StudyFeedFact, ...]:
        """Verify the archived pair receipts on an already qualified DuckDB source."""
        from increment.query.overlap import interaction_pair_facts

        return interaction_pair_facts(self, evidence, tables, focal)

    def interaction_combination_cells(
        self,
        catalog: str,
        plan: InteractionScanPlan,
        combination: InteractionCombination,
        feed: CombinationFeed,
        pairs: Mapping[ExperimentIdentity, _PairAssignmentSource],
    ) -> tuple[CombinationCell, ...]:
        """Reduce joint source facts in the qualified DuckDB generation."""
        from increment.query.overlap import interaction_combination_cells

        return interaction_combination_cells(self, catalog, plan, combination, feed, pairs)

    def interaction_combination_registered(
        self, catalog: str, registration: CombinationRegistration
    ) -> bool:
        """Verify the archived joint-comparison registration commitment."""
        from increment.query.overlap import interaction_combination_registered

        return interaction_combination_registered(self, catalog, registration)

    def __init__(
        self,
        session: WarehouseSession,
        experiment: Experiment,
        metrics: Sequence[Metric],
        *,
        store: Literal["auto", "always", "none"],
        on_mixed_assignment: Literal["error", "warn", "exclude"],
        backend: str | None = None,
        design: Randomized | Encouragement | Observational | None = None,
        plan: CompiledDecisionPlan,
    ) -> None:
        self._session = session
        self._con = session.con
        self._defs: Definitions = session.defs
        self._experiment = experiment
        self._experiment_name = experiment.name
        self.breakouts: Sequence[str] = tuple(sorted({b.property for b in experiment.breakouts}))
        self._metrics: list[Metric] = list(metrics)
        self._horizon_metrics = tuple(self._metrics)
        self._store: Literal["auto", "always", "none"] = store
        self._on_mixed_assignment: Literal["error", "warn", "exclude"] = on_mixed_assignment
        self._backend = backend
        self._declaration_schema: dict[str, str] | None = None
        self._mixed_timestamp_kinds: bool | None = None
        self._unpruned_freshness_facts: frozenset[str] = frozenset()
        from increment.plan import refuse_observational_relative_margin

        refuse_observational_relative_margin(design, plan)

        self._context = SourceContext(
            study_id=self._experiment_name,
            design=design,
            plan=plan,
            metrics=self._horizon_metrics,
            configs=resolve_configs(
                self._metrics,
                bindings=self._experiment.bindings,
                specs=None,
                methods=None,
                prior=None,
                covariate_available_metrics=(
                    tuple(metric.name for metric in self._metrics)
                    if self._experiment.n_pre_periods > 0
                    else ()
                ),
            ),
            cluster=self._experiment.cluster,
            intervention_grain=self._experiment.intervention_grain,
            trigger_name=self._experiment.trigger,
            metric_outcome_columns={
                metric.name: frozenset(name for _, name in measured)
                for metric in self._metrics
                if (measured := outcome_properties(self._defs, metric))
            },
        )
        from increment._analysis_config import validate_scalar_route
        from increment.estimation.sequential import SEQUENTIAL_POLICIES

        if isinstance(plan.inference, SEQUENTIAL_POLICIES):
            validate_scalar_route(
                self.context.configs,
                route="native.sequential_capture",
                representation="native_sequential",
                design=design,
            )
        self._exposures_cache: Table | None = None
        from increment.sequential_source import validate_source_mapping

        validate_source_mapping(self._context, self._sequential_observation_mapping())
        self._trigger_cache: Table | None = None
        self._mixed_assignment_units: int | None = None
        self._unassigned_assignment_units: int | None = None
        self._mixed_assignment_fingerprint: int | None = None
        self._mixed_assignment_prefix_id: str | None = None
        self._retained_snapshot_integrity = False
        self._validated_shared_metrics: frozenset[str] = frozenset()
        self._mixed_assignment_warned = False
        self._union_horizon_cache: ir.Scalar | None = None
        self._union_horizon_metric_cache: dict[tuple[Metric, ...], ir.Scalar] = {}
        self._fixed_event_horizon: dt.date | None = None
        self._has_fixed_event_horizon_override = False
        self._captured_metric_horizons: dict[Metric, dt.date | None] = {}
        self._panel_cache: dict[
            tuple[str, Metric] | tuple[str, Metric, tuple[Metric, ...]],
            tuple[Table, Table, Table, Table, Table | None, Table, str | None, ir.Scalar],
        ] = {}
        self._cuped_relation_cache: dict[tuple[str, str, dt.date | None], Table] = {}
        self._unloaded_facts_warned: set[str] = set()
        self._reduction_calls = 0
        self._reduction_batch_depth = 0
        self._assignment_validation_depth = 0
        self._materialized = False
        self._exp_lookup_exposures = {e.name: e for e in self._defs.exposures}

    def _shared_bindings(self, metrics: Sequence[Metric]) -> tuple[BoundSharedMetric, ...]:
        shared = self._defs._shared_metrics
        if shared is None:
            return ()
        names = {metric.name for metric in metrics}
        return tuple(binding for binding in shared.metrics if binding.name in names)

    def _validate_shared_scope(self, bindings: Sequence[BoundSharedMetric]) -> None:
        for binding in bindings:
            if binding.unit != self._experiment.unit:
                refuse_shared_metric(
                    binding.name,
                    f"the metric uses {binding.unit!r} but the experiment uses {self._experiment.unit!r}",
                    route="bind the metric to the experiment's unit",
                )
            if binding.roster is not None and self._experiment.trigger is not None:
                _refuse_shared_trigger(binding.name, self._experiment.name)

    def validate_scope_capture(self, scope: EvidenceScope) -> None:
        """Refuse to read shared metrics outside a validated warehouse capture."""
        bindings = self._shared_bindings(scope.metrics)
        self._validate_shared_scope(bindings)
        if not scope.snapshot:
            self._require_validated_shared_capture(bindings)

    def _require_validated_shared_capture(self, bindings: Sequence[BoundSharedMetric]) -> None:
        for binding in bindings:
            if binding.name not in self._validated_shared_metrics:
                _refuse_uncaptured_shared_metric(binding.name)

    def _snapshot_auxiliary_relations(
        self, bindings: Sequence[BoundSharedMetric], horizon: Table | None
    ) -> dict[str, Table]:
        relations: dict[str, Table] = {}
        for binding in bindings:
            roster = binding.roster
            if roster is None:
                continue
            key = _shared_roster_stream(roster)
            if key not in relations:
                relations[key] = resolve_shared_roster(self._con, roster, metric=binding.name)
        if horizon is not None:
            relations[_SNAPSHOT_HORIZON_RELATION_KEY] = horizon
        return relations

    def validate_shared_metrics(self) -> None:
        """Check only the experiment's planned shared metrics at binding."""
        bindings = self._shared_bindings(self._metrics)
        self._validate_shared_scope(bindings)
        self._validate_shared_inputs(bindings)

    def _validate_shared_inputs(self, bindings: Sequence[BoundSharedMetric]) -> None:
        if not bindings:
            return
        captured = self._session._source_tables is not None
        sources = {source.name: source for source in self._defs.fact_sources}
        checked_facts = set()
        checked_rosters = set()
        for binding in bindings:
            for fact in binding.facts:
                if fact in checked_facts:
                    continue
                source = sources[fact.source]
                validate_shared_fact(
                    self._con,
                    resolve_fact_source_sql(self._session.source_sql, source),
                    source,
                    fact,
                    metric=binding.name,
                    unit=binding.unit,
                    captured=captured,
                )
                checked_facts.add(fact)
            roster = binding.roster
            if roster is not None and roster not in checked_rosters:
                eligible = (
                    self._session.source_sql(_shared_roster_stream(roster))
                    if captured
                    else resolve_shared_roster(self._con, roster, metric=binding.name)
                )
                validate_shared_roster(
                    self._con, self._get_exposures(), eligible, roster=roster, metric=binding.name
                )
                checked_rosters.add(roster)
        if captured:
            self._validated_shared_metrics = frozenset(binding.name for binding in bindings)

    @property
    def context(self) -> SourceContext:
        return self._context

    @property
    def design(self):
        """The identification design captured at construction."""
        return self._context.design

    @property
    def plan(self) -> CompiledDecisionPlan:
        """The compiled decision plan captured at construction."""
        return self._context.plan

    def _get_exposures(self) -> Table:
        """Return the cached lazy exposure expression without executing it."""
        if self._exposures_cache is None:
            exposure_events_table = self._build_exposure_events_table()
            self._exposures_cache = first_exposures(exposure_events_table, self._experiment)
        return self._exposures_cache

    def _get_trigger_population(self, *, operation: str) -> Table:
        """Eligible enrolled units with their true first-trigger anchors."""
        if self._trigger_cache is None:
            self._validate_trigger_capability(operation=operation)
            evidence = self._require_source_snapshot_evidence(operation=operation)
            trigger_events = self._build_trigger_events_table()
            self._trigger_cache = triggered_population(
                self._get_exposures(),
                trigger_events,
                observation_cutoff=evidence.observation_cutoff_ts,
            )
        return self._trigger_cache

    def _require_source_snapshot_evidence(self, *, operation: str) -> SourceSnapshotEvidence:
        evidence = self._session.source_snapshot_evidence
        if evidence is None:
            _refuse(
                _NATIVE_TRIGGER_EVIDENCE_REQUIRED,
                operation=operation,
                route=(
                    "pass source_snapshot_evidence=SourceSnapshotEvidence(...) to "
                    "from_definitions using the upstream source's explicit "
                    "event-time cutoff; provide feed watermarks only when certified"
                ),
            )
        return evidence

    def _validate_trigger_capability(self, *, operation: str) -> None:
        """Refuse a triggered population before resolving warehouse tables."""
        experiment = self._experiment
        if experiment.trigger is None:
            _refuse_operation(
                operation=operation,
                request={
                    "experiment": experiment.name,
                    "population": "triggered",
                    "trigger": experiment.trigger,
                },
                offered=("assigned",),
                route="declare `trigger: <exposure name>` on the experiment",
            )
        self._require_source_snapshot_evidence(operation=operation)

    def validate_populations(
        self,
        populations: Sequence[Literal["assigned", "triggered"]],
        *,
        operation: str,
    ) -> None:
        """Validate every requested population before starting a view reduction."""
        if "triggered" in populations:
            self._validate_trigger_capability(operation=operation)

    def _invalidate_materialization(self) -> None:
        """Drop the previous operation's TEMP tables and cached panel expressions."""
        if not self._materialized:
            return
        self._session.drop_materialized()
        self._materialized = False
        self._panel_cache = {}
        self._cuped_relation_cache = {}

    def _mixed_assignment_snapshot(self, exposure_events: Table) -> tuple[int, int, int]:
        """Count mixed and NULL assignments with one bounded aggregate."""
        return mixed_assignment_snapshot(self._con, exposure_events, self._experiment)

    def _mixed_assignment_count(self, exposure_events: Table) -> int:
        """Count mixed units with one bounded aggregate result."""
        return self._mixed_assignment_snapshot(exposure_events)[0]

    def _validate_mixed_assignments(self) -> None:
        """Enforce assignment integrity, refreshing only for live warehouse inputs."""
        if self._assignment_validation_depth:
            return
        retained_snapshot = getattr(self, "_sequential_snapshot", None)
        # A checkpoint's counts are authoritative only inside its checkpoint-backed run scope.
        retained_integrity = (
            self._retained_snapshot_integrity
            and retained_snapshot is not None
            and retained_snapshot.finalized
            and retained_snapshot.assignment_counts is not None
            and self._mixed_assignment_prefix_id == retained_snapshot.prefix_id
            and id(self) in _RETAINED_SNAPSHOT_INTEGRITY_SOURCES.get()
        )
        if retained_integrity:
            enforce_mixed_assignments(
                retained_snapshot.assignment_counts.get(MIXED_ASSIGNMENT_LABEL, 0),
                self._on_mixed_assignment,
                unassigned_count=retained_snapshot.assignment_counts.get(UNASSIGNED_LABEL, 0),
                already_warned=self._mixed_assignment_warned,
            )
            return
        if (
            self._session._source_tables is not None
            and self._mixed_assignment_fingerprint is not None
        ):
            assert self._mixed_assignment_units is not None
            assert self._unassigned_assignment_units is not None
            self._mixed_assignment_warned = enforce_mixed_assignments(
                self._mixed_assignment_units,
                self._on_mixed_assignment,
                unassigned_count=self._unassigned_assignment_units,
                already_warned=self._mixed_assignment_warned,
            )
            return
        exposure_events_table = self._build_exposure_events_table()
        mixed, unassigned, fingerprint = self._mixed_assignment_snapshot(exposure_events_table)
        previous_fingerprint = getattr(self, "_mixed_assignment_fingerprint", None)
        self._mixed_assignment_units = mixed
        self._unassigned_assignment_units = unassigned
        self._mixed_assignment_fingerprint = fingerprint
        sequential_snapshot = getattr(self, "_sequential_snapshot", None)
        self._mixed_assignment_prefix_id = (
            sequential_snapshot.prefix_id
            if sequential_snapshot is not None and sequential_snapshot.finalized
            else None
        )
        if previous_fingerprint is not None and previous_fingerprint != fingerprint:
            self._invalidate_materialization()
        self._mixed_assignment_warned = enforce_mixed_assignments(
            mixed,
            getattr(self, "_on_mixed_assignment", "error"),
            unassigned_count=unassigned,
            already_warned=getattr(self, "_mixed_assignment_warned", False),
        )

    def _adopt_assignment_validation(self, pinned: DefinitionsMomentSource) -> None:
        """Keep live integrity state and materialization caches aligned with a pinned read."""
        fingerprint = pinned._mixed_assignment_fingerprint
        if fingerprint is None:
            return
        previous = self._mixed_assignment_fingerprint
        if previous is not None and previous != fingerprint:
            self._invalidate_materialization()
        self._mixed_assignment_units = pinned._mixed_assignment_units
        self._unassigned_assignment_units = pinned._unassigned_assignment_units
        self._mixed_assignment_fingerprint = fingerprint
        self._mixed_assignment_prefix_id = pinned._mixed_assignment_prefix_id
        self._mixed_assignment_warned = pinned._mixed_assignment_warned

    @contextmanager
    def _validated_assignments(self) -> Iterator[None]:
        """Validate assignments once for a series of per-date reads."""
        self._validate_mixed_assignments()
        self._assignment_validation_depth += 1
        try:
            yield
        finally:
            self._assignment_validation_depth -= 1

    def _get_fact_table(self, fact_source: FactSource, *, require_event: bool = True) -> Table:
        """Memoized fact table with event-schema validation for event consumers."""
        return self._session.fact_table(
            fact_source,
            self._experiment.unit,
            require_event=require_event,
            naive_utc=self._timestamp_kinds_mixed(),
        )

    def _timestamp_kinds_mixed(self) -> bool:
        """Whether this experiment's relations mix time-zone-aware and naive timestamps.

        Decided once from the relations compared with exposure time (see
        `_timestamped_relations`). When they mix, every aware timestamp is read as naive UTC
        at ingress, so no comparison depends on the session time zone; relations of one kind
        keep their own type.
        """
        if self._mixed_timestamp_kinds is None:
            aware: set[bool] = set()
            for sql, column in self._timestamped_relations():
                try:
                    dtype = self._session.source_sql(sql).schema().get(column)
                except Exception:  # an unresolvable relation is never read, so never compared
                    continue
                if dtype is not None:
                    aware.add(getattr(dtype, "timezone", None) is not None)
            self._mixed_timestamp_kinds = len(aware) > 1
        return self._mixed_timestamp_kinds

    def _timestamped_relations(self) -> tuple[tuple[str, str], ...]:
        """``(sql, timestamp column)`` of each exposure, trigger, metric, uptake and CUPED
        relation and each source of a unit property taken before exposure."""
        relations: dict[tuple[str, str], None] = {}
        facts: list[str] = []
        for name in (self._experiment.exposure, self._experiment.trigger):
            if name is None:
                continue
            exposure = self._exp_lookup_exposures[name]
            if exposure.sql is not None:
                relations[(exposure.sql, "ts")] = None
            elif exposure.fact is not None:
                facts.append(exposure.fact)
        for metric in dict.fromkeys((*self._metrics, *self._horizon_metrics)):
            if isinstance(metric, RatioMetric):
                facts.extend((metric.numerator.fact, metric.denominator.fact))
            else:
                facts.append(metric.fact)
        uptake = getattr(self._context.design, "uptake", None)
        if uptake is not None:
            facts.append(uptake.fact)
        for config in self._context.configs:
            for method in effective_methods(config, design=self._context.design):
                for covariate in method.covariates or ():
                    covariate = self._resolve_covariate_binding(covariate, config.metric)
                    if (
                        isinstance(covariate, CupedCovariateBinding)
                        and covariate.measure is not None
                    ):
                        facts.append(covariate.measure.fact)
        for fact in facts:
            source, _ = _find_fact_source(self._defs, fact)
            relations[(source.sql, source.timestamp_column)] = None
        for source in self._pre_exposure_property_sources():
            relations[(source.sql, source.timestamp_column)] = None
        return tuple(relations)

    def _pre_exposure_property_sources(self) -> Iterator[FactSource]:
        """Sources with the experiment's unit and a property taken before exposure.

        A read can name any such property (a covariate, breakout, factor or CATE
        interaction, declared or not), so every one counts.
        """
        unit = self._experiment.unit
        for source in self._defs.fact_sources:
            if unit in source.entities and any(
                p.as_of == "pre_exposure" for p in self._defs.properties_of(source)
            ):
                yield source

    def _site_volume_scope_names(
        self, site_volume_metrics: frozenset[str], sources: dict[str, FactSource]
    ) -> tuple[set[str], set[str]]:
        """Resolve which fact sources (and the dims they join) back a
        requested site_volume metric, so `_pinned_source` can drop their
        unit hint without touching the window hint.

        A site_volume request reads whole-population events in [start, end]
        (artifact_publish.py's own _relevant_events site branch), never
        scoped to enrolled units -- resolve which fact source(s) back each
        requested site-volume metric name the same way add_fact already
        resolves an ordinary metric's fact. A dim a site_volume-referenced
        fact source joins (e.g. a property the metric filters on) must not
        keep its own unit filter either: the fact source's rows now include
        non-enrolled units, but a dim scoped to enrolled units only would
        left-join those rows to a NULL property and silently fail any
        filter on it, re-shrinking the "whole site" count back to roughly
        the enrolled population through the join instead of through the
        fact source directly.
        """
        site_volume_source_names: set[str] = set()
        if site_volume_metrics:
            for metric in self._metrics:
                if metric.name not in site_volume_metrics:
                    continue
                fact_names = (
                    (metric.numerator.fact, metric.denominator.fact)
                    if isinstance(metric, RatioMetric)
                    else (metric.fact,)
                )
                for fact_name in fact_names:
                    fact_source, _ = _find_fact_source(self._defs, fact_name)
                    site_volume_source_names.add(fact_source.name)
        site_volume_dim_names = {
            dim_name
            for source in sources.values()
            if source.name in site_volume_source_names
            for dim_name in source.dims
        }
        return site_volume_source_names, site_volume_dim_names

    def _scope_enrolled_units(self) -> Table:
        """Distinct enrolled ``(unit_id, experiment_id)`` pairs, used only to
        narrow the pinned snapshot's non-exposure branches (`SourceScope`).

        Reads the exposure's raw rows directly (``dim_joined=False``)
        rather than through `_get_exposures`'s dim-joined, first-exposure
        machinery: population membership never depends on a joined
        dimension property or on picking one row per unit -- being
        over-inclusive here only means a scoped branch copies a few extra
        rows, never that it drops one (see the margins note below). Reusing
        `_get_exposures` would force a second dim-joined build of the same
        fact source `_assemble_publication` builds again from the pinned
        snapshot.
        """
        events = self._build_events_table_for_exposure(self._experiment.exposure, dim_joined=False)
        return events.select("unit_id", "experiment_id").distinct()

    def evidence_scope_covariate_streams(
        self, scope: EvidenceScope
    ) -> Mapping[str, tuple[str, ...]]:
        dependencies = evidence_scope_dependencies(scope)
        bindings: dict[str, list[str]] = {}
        adjustments = dependencies["adjustments"]
        if adjustments is None:
            adjustments = tuple(
                config for config in self._context.configs if config.metric in scope.metrics
            )
        for config in adjustments:
            for method in effective_methods(config, design=self.context.design):
                for covariate in method.covariates or ():
                    covariate = self._resolve_covariate_binding(covariate, config.metric)
                    if isinstance(covariate, CupedCovariateBinding) and covariate.measure:
                        continue
                    property_name = getattr(covariate, "property", None) or covariate.name
                    source = self._resolve_unit_covariate_source(
                        property_name,
                        declared_source=getattr(covariate, "source", None),
                        kind=getattr(covariate, "kind", None),
                    )
                    source_names = bindings.setdefault(property_name, [])
                    if source.name not in source_names:
                        source_names.append(source.name)
        design = self._experiment.design
        if isinstance(design, ObservationalDeclaration):
            for covariate in design.covariates:
                property_name = covariate.property
                source_name = self._resolve_unit_covariate_source(
                    property_name,
                    declared_source=covariate.source,
                    kind=getattr(covariate, "kind", None),
                ).name
                source_names = bindings.setdefault(property_name, [])
                if source_name not in source_names:
                    source_names.append(source_name)
        return {
            property_name: tuple(source_names) for property_name, source_names in bindings.items()
        }

    def evidence_scope_breakout_streams(
        self, scope: EvidenceScope
    ) -> Mapping[BreakoutIdentity, str]:
        """Resolve each selected breakout to its captured fact-source stream."""
        bindings = {}
        for breakout in scope.breakouts:
            try:
                source = _resolve_breakout_fact_source(
                    self._defs,
                    self._experiment,
                    Breakout(property=breakout.property, source=breakout.source),
                )
            except CodedError:
                continue
            bindings[breakout] = source.name
        return bindings

    def identity_assignment_evidence(self, request: AssignmentRequest) -> AssignmentEvidence | None:
        """Reduce an explicitly role-mapped assignment relation inside the query boundary."""
        binding = self._experiment.assignment_ledger
        if binding is None:
            return None
        if request.experiment != self.context.study_id:
            from increment._evidence_refusals import refuse_assignment_selection

            refuse_assignment_selection(
                self,
                requested={"experiment": request.experiment},
                offered={"experiment": self.context.study_id},
            )
        from decimal import Decimal

        from increment.query.ledger import Ledger

        roles = binding.roles
        ledger = Ledger(self._session.source_sql(binding.sql), roles)
        reduced = ledger.reduce(
            experiment=request.experiment,
            population=request.population,
            version=request.version,
            period=request.period,
            all_periods=request.all_periods,
            key="cluster" if self._experiment.cluster is not None else None,
        )
        allocation = getattr(self.context.design, "allocation", None)
        probabilities: tuple[tuple[str, float], ...] = ()
        if allocation:
            weights = tuple((str(arm), Decimal(str(value))) for arm, value in allocation.items())
            scale = max(weight for _, weight in weights)
            total = sum((weight / scale for _, weight in weights), Decimal(0))
            probabilities = tuple(
                sorted((arm, float((weight / scale) / total)) for arm, weight in weights)
            )
        return AssignmentEvidence(
            experiment=request.experiment,
            population=request.population,
            versions=reduced.versions,
            periods=reduced.periods,
            arm_counts=reduced.arm_counts,
            independence_grain=reduced.independence_grain,
            probabilities=probabilities,
            randomization_law=getattr(self.context.design, "allocation_scheme", None),
        )

    def assignment_identity_rows(self) -> tuple[Mapping[str, Any], ...] | None:
        """Materialize the selected unit assignment ledger for artifact publication."""
        binding = self._experiment.assignment_ledger
        if binding is None:
            return None
        from increment.query.ledger import Ledger

        if "unit" not in binding.roles:
            return None

        ledger = Ledger(self._session.source_sql(binding.sql), binding.roles)
        key = "cluster" if self._experiment.cluster is not None else None
        rows = []
        for version in ledger.versions(self._experiment.name):
            reduced = ledger.rows(
                experiment=self._experiment.name,
                population="assigned",
                version=version,
                all_periods=True,
                key=key,
            )
            rows.extend(
                {
                    "experiment_id": row.experiment,
                    "unit_id": row.unit,
                    "version": row.version,
                    "period": json.dumps(row.period, ensure_ascii=False),
                    "arm": row.arm,
                }
                for row in reduced.rows
            )
        rows.sort(
            key=lambda row: (
                str(row["experiment_id"]).encode("utf-8"),
                str(row["unit_id"]).encode("utf-8"),
                int(row["version"]),
                str(row["period"]).encode("utf-8"),
                str(row["arm"]).encode("utf-8"),
            )
        )
        return tuple(rows)

    def declaration_schema(self) -> dict[str, str]:
        """Return recorded input dtypes, enabling capture for subsequent readouts."""
        if self._declaration_schema is None:
            self._declaration_schema = {}
        return dict(self._declaration_schema)

    def _record_declaration_schema(self, captured: DefinitionsMomentSource) -> None:
        """Retain relation dtypes from the selected inputs of an existing capture."""
        if self._declaration_schema is None:
            return
        queries = {
            **{source.name: source.sql for source in self._defs.fact_sources},
            **{f"dimension:{source.name}": source.sql for source in self._defs.dim_sources},
            **{
                f"exposure:{exposure.name}": exposure.sql
                for exposure in self._defs.exposures
                if exposure.sql is not None
            },
        }
        for name, query in queries.items():
            columns = captured._session.recorded_schema(query)
            if columns is not None:
                self._declaration_schema.update(
                    {f"{name}.{column}": dtype for column, dtype in columns.items()}
                )

    def evidence_scope_streams(self, scope: EvidenceScope) -> Mapping[str, str]:
        dependencies = evidence_scope_dependencies(scope)
        tables = self._session._source_tables
        fact_names = set(dependencies["uptake"])
        # Horizon metrics remain in scope for family identity, not capture access.
        for metric in dependencies["outcomes"]:
            numerator = getattr(metric, "numerator", None)
            denominator = getattr(metric, "denominator", None)
            if numerator is not None and denominator is not None:
                fact_names.update((numerator.fact, denominator.fact))
            else:
                fact_names.add(metric.fact)

        sources: dict[str, FactSource] = {}
        for config in dependencies["adjustments"] or ():
            for method in effective_methods(config, design=self.context.design):
                for covariate in method.covariates or ():
                    covariate = self._resolve_covariate_binding(covariate, config.metric)
                    if isinstance(covariate, CupedCovariateBinding) and covariate.measure:
                        fact_names.add(covariate.measure.fact)
        fact_sources = {source.name: source for source in self._defs.fact_sources}
        sources.update(
            {
                source_name: fact_sources[source_name]
                for source_names in self.evidence_scope_covariate_streams(scope).values()
                for source_name in source_names
            }
        )
        for breakout in dependencies["breakouts"]:
            try:
                source = _resolve_breakout_fact_source(
                    self._defs,
                    self._experiment,
                    Breakout(property=breakout.property, source=breakout.source),
                )
            except CodedError:
                continue
            sources[source.name] = source

        streams: dict[str, str] = {}
        for fact in fact_names:
            source, _ = _find_fact_source(self._defs, fact)
            sources[source.name] = source
        dimensions: set[str] = set()
        for source in sources.values():
            streams[source.name] = source.name
            dimensions.update(source.dims)
        streams.update({f"dimension:{name}": f"dimension:{name}" for name in dimensions})
        for request in dependencies["assignments"]:
            if self._experiment.assignment_ledger is not None:
                stream = f"assignment-ledger:{request.experiment}"
                streams[stream] = stream

        for name in (self._experiment.exposure, self._experiment.trigger):
            if name is None:
                continue
            exposure = self._exp_lookup_exposures[name]
            if exposure.sql is not None:
                streams[f"exposure:{name}"] = f"exposure:{name}"
            elif exposure.fact is not None:
                source, _ = _find_fact_source(self._defs, exposure.fact)
                streams[source.name] = source.name
                streams.update(
                    {
                        f"dimension:{dimension}": f"dimension:{dimension}"
                        for dimension in source.dims
                    }
                )

        for binding in self._shared_bindings(scope.metrics):
            if binding.roster is not None:
                stream = _shared_roster_stream(binding.roster)
                streams[stream] = stream
        if tables is None:
            return dict(sorted(streams.items()))
        return self._captured_streams(tables)

    def _captured_streams(self, tables: Any) -> Mapping[str, str]:
        labels: dict[str, set[str]] = {}
        for source in self._defs.fact_sources:
            labels.setdefault(source.sql, set()).add(source.name)
        for dimension in self._defs.dim_sources:
            labels.setdefault(dimension.sql, set()).add(f"dimension:{dimension.name}")
        for exposure in self._defs.exposures:
            if exposure.sql is not None:
                labels.setdefault(exposure.sql, set()).add(f"exposure:{exposure.name}")
        if self._experiment.assignment_ledger is not None:
            labels.setdefault(self._experiment.assignment_ledger.sql, set()).add(
                f"assignment-ledger:{self._experiment.name}"
            )
        captured_streams: dict[str, str] = {}
        for query in tables:
            # Freshness aggregates are read through the pinned session, not as evidence streams.
            if query.startswith(_FACT_FRESHNESS_KEY_PREFIX):
                continue
            identities = labels.get(query)
            if query.startswith(_SHARED_ROSTER_STREAM_PREFIX):
                captured_streams[query] = query
            elif identities is None:
                captured_streams[f"source:{query}"] = query
            else:
                captured_streams.update({identity: identity for identity in identities})
        return dict(sorted(captured_streams.items()))

    def _capture_window_start(self) -> dt.datetime:
        """UTC instant opening the calendar preperiod at the declared day boundary.

        Builder windows still apply the exact rules. This only bounds the physical
        capture, so no event that a builder could count is dropped.
        """
        preperiod_start_day = self._experiment.start_day - dt.timedelta(
            days=self._experiment.n_pre_periods
        )
        return (
            dt.datetime.combine(preperiod_start_day, dt.time(), tzinfo=dt.UTC)
            - self._experiment.day_boundary_offset
        )

    def _pinned_source(  # noqa: PLR0915, C901
        self,
        *,
        metrics: Sequence[Metric] | None = None,
        extra_sources: Sequence[str] = (),
        horizon_metrics: Sequence[Metric] = (),
        uptake_facts: Sequence[str] = (),
        site_volume_metrics: frozenset[str] = frozenset(),
        configs: Sequence[ResolvedMetricConfig] | None = None,
        snapshot_horizon_relation: Table | None = None,
        assignment_requests: Sequence[AssignmentRequest] = (),
        shared: Sequence[BoundSharedMetric] = (),
        interaction_facts: bool = False,
    ) -> DefinitionsMomentSource:
        """Capture the experiment's input streams before any data validation."""
        if self._session._source_tables is not None:
            return self
        capture_scope = EvidenceScope(
            metrics=tuple(self._horizon_metrics if metrics is None else metrics),
            horizon_metrics=tuple(horizon_metrics),
            configs=tuple(self._context.configs if configs is None else configs),
            uptake_facts=tuple(uptake_facts),
            assignment_requests=tuple(assignment_requests),
        )
        dependencies = evidence_scope_dependencies(capture_scope)
        requested_configs = tuple(
            config
            for config in dependencies["adjustments"]
            if metrics is None or config.metric in metrics
        )
        capture_scope = replace(capture_scope, configs=requested_configs)
        capture_streams = self.evidence_scope_streams(capture_scope)
        covariate_streams = self.evidence_scope_covariate_streams(capture_scope)
        fact_sources = {source.name: source for source in self._defs.fact_sources}
        sources = {name: fact_sources[name] for name in capture_streams if name in fact_sources}
        event_source_names: set[str] = set()
        required_facts: set[str] = set()
        queries: list[str] = []
        column_hint_candidates: dict[str, list[tuple[str | None, str | None]]] = {}
        column_projections: dict[str, tuple[str, ...]] = {}
        # Exposure/trigger SQL stays unscoped: it defines enrollment and the
        # observation window, so filtering it by those same values is circular.
        # Shared fact sources also remain unscoped.
        shared_keys = _shared_fact_keys(shared)
        unscoped_queries = {fact_sources[name].sql for name in shared_keys}
        exposure_sql_queries: set[str] = set()

        def add_fact(fact: str, *, unscoped: bool = False) -> str:
            source, _ = _find_fact_source(self._defs, fact)
            required_facts.add(fact)
            sources[source.name] = source
            event_source_names.add(source.name)
            if unscoped:
                unscoped_queries.add(source.sql)
            return source.name

        # Freshness-bearing sources are never unit-scoped, so their outcome streams keep every
        # unit. A pruned stream's freshness comes from its own per-fact aggregate instead
        # (see `_freshness_relations`).
        freshness_source_names: set[str] = set()
        # The family horizon is inventory, not permission to read every declared
        # metric's source. Only requested outcome metrics contribute source data.
        horizon_metrics = tuple(dependencies["outcomes"])
        for metric in horizon_metrics:
            if isinstance(metric, RatioMetric):
                freshness_source_names.add(add_fact(metric.numerator.fact))
                freshness_source_names.add(add_fact(metric.denominator.fact))
            else:
                freshness_source_names.add(add_fact(metric.fact))

        for name in (self._experiment.exposure, self._experiment.trigger):
            if name is None:
                continue
            exposure = self._exp_lookup_exposures[name]
            if exposure.sql is not None:
                queries.append(exposure.sql)
                exposure_sql_queries.add(exposure.sql)
                unscoped_queries.add(exposure.sql)
            else:
                assert exposure.fact is not None
                add_fact(exposure.fact, unscoped=True)
        if dependencies["assignments"] and self._experiment.assignment_ledger is not None:
            ledger = self._experiment.assignment_ledger
            ledger_sql = ledger.sql
            if ledger_sql not in queries:
                queries.append(ledger_sql)
            unscoped_queries.add(ledger_sql)
            column_projections[ledger_sql] = tuple(
                sorted(set(column_projections.get(ledger_sql, ())) | set(ledger.roles.values()))
            )
        if metrics is None:
            uptake = getattr(self._context.design, "uptake", None)
            if uptake is not None:
                add_fact(uptake.fact)
        for fact in dependencies["uptake"]:
            add_fact(fact)

        # Sources read only for a breakout/factor/covariate property lookup:
        # `_build_breakout_properties_table` takes the latest value over the
        # whole source (static) or strictly before exposure (pre_exposure),
        # so these never get the window's lower time bound either.
        property_source_names = set(extra_sources) | {
            source_name
            for source_names in covariate_streams.values()
            for source_name in source_names
        }
        for source_name in extra_sources:
            source = next(fs for fs in self._defs.fact_sources if fs.name == source_name)
            sources[source.name] = source
        for config in requested_configs:
            for method in effective_methods(config, design=self.context.design):
                for covariate in method.covariates or ():
                    covariate = self._resolve_covariate_binding(covariate, config.metric)
                    if (
                        isinstance(covariate, CupedCovariateBinding)
                        and covariate.measure is not None
                    ):
                        add_fact(covariate.measure.fact)

        site_volume_source_names, site_volume_dim_names = self._site_volume_scope_names(
            site_volume_metrics, sources
        )
        freshness_dim_names = {
            dim_name
            for source in sources.values()
            if source.name in freshness_source_names
            for dim_name in source.dims
        }
        dimensions = {name for source in sources.values() for name in source.dims}
        for source in sources.values():
            required_columns = {
                *source.entities,
                *shared_keys.get(source.name, ()),
                self._experiment.unit,
                *((self._experiment.cluster,) if self._experiment.cluster is not None else ()),
                source.timestamp_column,
                "experiment_id",
                "group_id",
                "event",
                *(property_.column for property_ in source.properties),
                *(
                    fact.column
                    for fact in source.facts
                    if fact.name in required_facts and fact.column is not None
                ),
            }
            column_projections[source.sql] = tuple(
                sorted(set(column_projections.get(source.sql, ())) | required_columns)
            )
            queries.append(source.sql)
            column_hint_candidates.setdefault(source.sql, []).append(
                self._source_column_hint(
                    source,
                    unscoped_queries=unscoped_queries,
                    site_volume_source_names=site_volume_source_names,
                    freshness_source_names=freshness_source_names,
                    property_source_names=property_source_names,
                )
            )
        dim_by_name = {d.name: d for d in self._defs.dim_sources}
        for dim_name in dimensions:
            dim = dim_by_name[dim_name]
            required_columns = {dim.entity, *(property_.column for property_ in dim.properties)}
            if dim.validity is not None:
                required_columns.update(
                    column
                    for column in (
                        dim.validity.valid_from,
                        dim.validity.valid_to,
                        dim.validity.changed_at,
                    )
                    if column is not None
                )
            column_projections[dim.sql] = tuple(
                sorted(set(column_projections.get(dim.sql, ())) | required_columns)
            )
            queries.append(dim.sql)
            hint = (
                (None, None)
                if dim_name in site_volume_dim_names or dim_name in freshness_dim_names
                else (dim.entity if dim.entity == self._experiment.unit else None, None)
            )
            column_hint_candidates.setdefault(dim.sql, []).append(hint)
        # A SQL-backed exposure can share a query with a fact or dimension
        # projection. Keep its enrollment coordinates in that physical stream.
        for sql in exposure_sql_queries & column_projections.keys():
            required_columns = {"unit_id", "ts", "group_id", "experiment_id"}
            column_projections[sql] = tuple(sorted(set(column_projections[sql]) | required_columns))
            column_hint_candidates.setdefault(sql, []).append((None, None))
        column_hints = _merged_column_hints(column_hint_candidates)
        # A fact whose source is pinned unpruned reads its freshness from that stream.
        unpruned_freshness_facts = self._unpruned_freshness_of(horizon_metrics, column_hints)
        if queries:
            self._session._require_snapshot_temp_privilege()
        # Scoping, preflight validation and the pin read one resolution of each live source.
        with self._session.resolving_each_source_once():
            # Capture starts at the preperiod's opening midnight, with no upper bound: the
            # event horizon reads every unit's later events. Builder windows still apply
            # the exact rules.
            window_start = self._capture_window_start()
            scope = SourceScope(
                enrolled_units=self._scope_enrolled_units(),
                window_start=window_start,
            )
            for source in sources.values():
                self._session.preflight_fact_source_schema(
                    source, require_event=source.name in event_source_names
                )
            pinned_session = self._session.pin_sources(
                tuple(queries),
                column_hints=column_hints,
                column_projections=column_projections,
                scope=scope,
                extra_relations={
                    **self._snapshot_auxiliary_relations(shared, snapshot_horizon_relation),
                    **self._freshness_relations(horizon_metrics, unpruned_freshness_facts),
                },
                retain_snapshot_inputs=interaction_facts,
            )
            mixed_timestamp_kinds = self._timestamp_kinds_mixed()

        pinned = DefinitionsMomentSource(
            pinned_session,
            self._experiment,
            self._metrics,
            store="none",
            on_mixed_assignment=self._on_mixed_assignment,
            backend=self._backend,
            design=self._context.design,
            plan=self._context.plan,
        )
        pinned._mixed_timestamp_kinds = mixed_timestamp_kinds
        for source in sources.values():
            validate_fact_source_schema(
                pinned._session.source_sql(source.sql),
                source,
                require_event=source.name in event_source_names,
                require_values=False,
            )
        pinned._horizon_metrics = horizon_metrics
        pinned._unpruned_freshness_facts = unpruned_freshness_facts
        if configs is not None:
            pinned._context = replace(pinned._context, configs=tuple(configs))
        sequential_snapshot = getattr(self, "_sequential_snapshot", None)
        if sequential_snapshot is not None:
            pinned.adopt_sequential_snapshot(sequential_snapshot)
        self._record_declaration_schema(pinned)
        return pinned

    def _add_observational_covariate_sources(
        self, sources: dict[str, FactSource], property_source_names: set[str]
    ) -> None:
        """Pin every source an observational design's declared covariates
        resolve to, the same way a breakout property source is pinned."""
        design = self._experiment.design
        if not isinstance(design, ObservationalDeclaration):
            return
        for covariate in design.covariates:
            cov_source = self._resolve_unit_covariate_source(covariate.property)
            sources[cov_source.name] = cov_source
            property_source_names.add(cov_source.name)

    def _source_column_hint(
        self,
        source: FactSource,
        *,
        unscoped_queries: set[str],
        site_volume_source_names: set[str],
        freshness_source_names: set[str],
        property_source_names: set[str],
    ) -> tuple[str | None, str | None]:
        """The `(unit_column, timestamp_column)` hint `pin_sources` scopes
        *source* by: never for an unscoped (exposure/trigger) or site-volume
        source; a freshness-bearing source (declared/selected metrics'
        numerator/denominator) never by unit, since the event horizon must see
        every unit; a property-bearing source (breakout/factor/covariate)
        never by the window's lower time bound, since it takes the latest
        value over the whole source or strictly before exposure."""
        if source.sql in unscoped_queries:
            return None, None
        if source.name in site_volume_source_names:
            return None, source.timestamp_column
        unit_col = (
            self._experiment.unit
            if self._experiment.unit in source.entities
            and source.name not in freshness_source_names
            else None
        )
        ts_col = None if source.name in property_source_names else source.timestamp_column
        return unit_col, ts_col

    @contextmanager
    def _pinned_source_execution(
        self,
        *,
        metrics: Sequence[Metric] | None = None,
        extra_sources: Sequence[str] = (),
        horizon_metrics: Sequence[Metric] = (),
        uptake_facts: Sequence[str] = (),
        site_volume_metrics: frozenset[str] = frozenset(),
        configs: Sequence[ResolvedMetricConfig] | None = None,
        snapshot_horizon_relation: Table | None = None,
        assignment_requests: Sequence[AssignmentRequest] = (),
        interaction_facts: bool = False,
    ):
        """Bind assignment, outcomes, freshness and extensions to one execution."""
        shared = self._shared_bindings(self._horizon_metrics if metrics is None else metrics)
        self._validate_shared_scope(shared)
        pinned = self._pinned_source(
            metrics=metrics,
            horizon_metrics=horizon_metrics,
            extra_sources=extra_sources,
            uptake_facts=uptake_facts,
            site_volume_metrics=site_volume_metrics,
            configs=configs,
            snapshot_horizon_relation=snapshot_horizon_relation,
            assignment_requests=assignment_requests,
            shared=shared,
            interaction_facts=interaction_facts,
        )
        try:
            if pinned is self:
                pinned._require_validated_shared_capture(shared)
            else:
                pinned._validate_shared_inputs(shared)
            yield pinned
        finally:
            if pinned is not self:
                self._adopt_assignment_validation(pinned)
                pinned.close()

    def _declared_breakout_sources(self) -> tuple[str, ...]:
        """Fact sources backing the declared breakouts, in declaration order.

        A breakout whose property cannot be resolved is skipped here: the readout that needs it
        refuses with the resolver's own coded error, so pinning must not pre-empt that refusal.
        """
        names: dict[str, None] = {}
        for breakout in self._experiment.breakouts:
            try:
                source = _resolve_breakout_fact_source(self._defs, self._experiment, breakout)
                names[source.name] = None
            except CodedError:
                continue
        return tuple(names)

    @contextmanager
    def readout_execution(self) -> Iterator[None]:
        """Share one warehouse reduction across the readout's metric and method cells."""
        with self._reduction_batch():
            yield

    @contextmanager
    def readout_snapshot(
        self,
        *,
        metrics: Sequence[Metric],
        population: Literal["assigned", "triggered"],
        uptake_facts: Sequence[str] = (),
        include_breakouts: bool = False,
        breakouts: Sequence[BreakoutIdentity] = (),
        configs: Sequence[ResolvedMetricConfig] | None = None,
        reuse_retained_snapshot_integrity: bool = False,
        assignment_requests: Sequence[Any] = (),
        horizon_metrics: Sequence[Metric] = (),
        interaction_facts: bool = False,
    ) -> Iterator[_BuiltinMomentSource]:
        """Pin selected metrics, requested uptake streams, and optionally breakout properties.

        ``include_breakouts`` also captures each declared breakout's property stream, so a
        segment or dimensioned readout of the pinned source reads the same execution snapshot
        as the headline instead of failing on, or silently re-reading, an unpinned stream.

        """
        # A finalized retained checkpoint owns both the result rows and assignment counts.
        # Reopening a live pin here would mix that checkpoint with warehouse state.
        retained = getattr(self, "_sequential_snapshot", None)
        if (
            reuse_retained_snapshot_integrity
            and retained is not None
            and retained.finalized
            and retained.assignment_counts is not None
            and self._retained_snapshot_integrity
            and self._mixed_assignment_prefix_id == retained.prefix_id
        ):
            token = _RETAINED_SNAPSHOT_INTEGRITY_SOURCES.set(
                (*_RETAINED_SNAPSHOT_INTEGRITY_SOURCES.get(), id(self))
            )
            try:
                yield self if population == "assigned" else self.triggered_source()
            finally:
                _RETAINED_SNAPSHOT_INTEGRITY_SOURCES.reset(token)
            return
        if self._session._source_tables is None:
            self._session._require_snapshot_temp_privilege()
        selected_breakouts = tuple(
            Breakout(property=item.property, source=item.source) for item in breakouts
        )
        extra_sources = (
            tuple(
                dict.fromkeys(
                    _resolve_breakout_fact_source(self._defs, self._experiment, item).name
                    for item in selected_breakouts
                )
            )
            if breakouts
            else self._declared_breakout_sources()
            if include_breakouts
            else ()
        )
        horizon_members = tuple(dict.fromkeys((*horizon_metrics, *metrics)))
        use_shared_horizon = (
            bool(horizon_members)
            and self._experiment.observation_horizon is None
            and self._session.source_snapshot_evidence is None
            and self._session._source_tables is None
        )
        snapshot_horizon_relation = None
        if use_shared_horizon:
            horizon_rows = [
                ibis.literal(1)
                .name("_one")
                .as_table()
                .select(
                    metric=ibis.literal(index).cast("int64"),
                    edge=self._union_event_horizon((metric,)).cast("date"),
                )
                for index, metric in enumerate(horizon_members)
            ]
            snapshot_horizon_relation = (
                ibis.union(*horizon_rows, distinct=False)
                if len(horizon_rows) > 1
                else horizon_rows[0]
            )
        with self._pinned_source_execution(
            metrics=metrics,
            horizon_metrics=horizon_metrics,
            uptake_facts=uptake_facts,
            extra_sources=extra_sources,
            configs=configs,
            snapshot_horizon_relation=snapshot_horizon_relation,
            assignment_requests=tuple(assignment_requests),
            interaction_facts=interaction_facts,
        ) as pinned:
            previous_horizon = pinned._fixed_event_horizon
            previous_override = pinned._has_fixed_event_horizon_override
            previous_metric_horizons = pinned._captured_metric_horizons
            if use_shared_horizon:
                rows = pinned._session.fetch_arrow(
                    pinned._session.source_sql(_SNAPSHOT_HORIZON_RELATION_KEY)
                ).to_pylist()
                metric_horizons: dict[Metric, dt.date | None] = {}
                for row in rows:
                    edge = row["edge"]
                    if isinstance(edge, dt.datetime):
                        edge = edge.date()
                    metric = horizon_members[int(row["metric"])]
                    metric_horizons[metric] = edge
                pinned._captured_metric_horizons = metric_horizons
                pinned._fixed_event_horizon = max(
                    (edge for edge in metric_horizons.values() if edge is not None),
                    default=None,
                )
                pinned._has_fixed_event_horizon_override = True
                pinned._union_horizon_cache = None
                pinned._union_horizon_metric_cache = {}
                pinned._panel_cache = {}
            try:
                yield pinned if population == "assigned" else pinned.triggered_source()
            finally:
                if use_shared_horizon:
                    pinned._fixed_event_horizon = previous_horizon
                    pinned._has_fixed_event_horizon_override = previous_override
                    pinned._captured_metric_horizons = previous_metric_horizons
                    pinned._union_horizon_cache = None
                    pinned._union_horizon_metric_cache = {}
                    pinned._panel_cache = {}

    def readout_view(
        self,
        template: DefinitionsMomentSource,
        *,
        metrics: Sequence[Metric],
        configs: Sequence[ResolvedMetricConfig] | None = None,
    ) -> DefinitionsMomentSource:
        """Lend declarations and selected metrics over this pinned session."""
        import copy

        view = copy.copy(self)
        view._metrics = template._metrics
        view._context = template._context
        if configs is not None:
            configs_by_name = {config.metric.name: config for config in configs}
            view._context = replace(
                template._context,
                configs=tuple(
                    configs_by_name.get(config.metric.name, config)
                    for config in template._context.configs
                ),
            )
        family_metrics = tuple(dict.fromkeys((*template._horizon_metrics, *metrics)))
        captured_horizons = self._captured_metric_horizons
        has_family_horizon = bool(family_metrics) and all(
            metric in captured_horizons for metric in family_metrics
        )
        if has_family_horizon:
            view._fixed_event_horizon = max(
                (
                    cast(dt.date, captured_horizons[metric])
                    for metric in family_metrics
                    if captured_horizons[metric] is not None
                ),
                default=None,
            )
            view._has_fixed_event_horizon_override = True
        else:
            view._fixed_event_horizon = self._fixed_event_horizon
            view._has_fixed_event_horizon_override = self._has_fixed_event_horizon_override
        selected_horizon = tuple(dict.fromkeys(metrics))
        view._horizon_metrics = (
            tuple(dict.fromkeys((*template._horizon_metrics, *selected_horizon)))
            if self._session._source_tables is None and not self._has_fixed_event_horizon_override
            else selected_horizon
        )
        view._union_horizon_cache = None
        view._union_horizon_metric_cache = {}
        view._panel_cache = {}
        view._cuped_relation_cache = {}
        return view

    def exploratory_source(self, *, metrics: Sequence[Metric]) -> DefinitionsMomentSource:
        """A sibling source over the declared metrics plus *metrics*, in this session.

        Each added metric compiles the default unassigned procedure at this plan's alpha
        (:func:`increment.plan.with_unassigned_procedures`), so no declared procedure,
        family, or configuration changes. It shares this source's session, so a pinned
        snapshot serves it from the same pin; it never materializes (``store="none"``)
        and holds nothing to close.
        """
        from increment.plan import with_unassigned_procedures

        added = tuple(metrics)
        adjustment = getattr(self._experiment.design, "covariates", ())
        for metric in added:
            # Loading checked the design's covariates against the plan's metrics only.
            refuse_outcome_properties(
                self._defs, metric, ((c.property, c.source) for c in adjustment), caller="run"
            )
        plan = with_unassigned_procedures(self._context.plan, added, design=self._context.design)
        sibling = DefinitionsMomentSource(
            self._session,
            self._experiment,
            [*self._metrics, *added],
            store="none",
            on_mixed_assignment=self._on_mixed_assignment,
            backend=self._backend,
            design=self._context.design,
            plan=plan,
        )
        sibling._horizon_metrics = (
            *self._horizon_metrics,
            *(metric for metric in added if metric not in self._horizon_metrics),
        )
        sibling._unpruned_freshness_facts = self._unpruned_freshness_facts
        return sibling

    def _metric_primary_events(self, metric: Metric) -> Table:
        """This metric's own primary events table (numerator events for a
        ``RatioMetric``).

        Reuses ``_get_fact_table``'s cache, so calling this per declared
        metric (as ``_union_event_horizon`` does) never re-scans a fact
        source already touched by this readout.
        """
        if isinstance(metric, RatioMetric):
            num_fs, num_fact_def = _find_fact_source(self._defs, metric.numerator.fact)
            num_fact_tbl = self._get_fact_table(num_fs)
            num_value_col = _resolve_value_column(num_fs, num_fact_def)
            return metric_events(
                num_fact_tbl,
                metric,
                value_column=num_value_col,
                part="numerator",
                null_policy=num_fact_def.missing,
            )
        fs, fact_def = _find_fact_source(self._defs, metric.fact)
        fact_tbl = self._get_fact_table(fs)
        value_col = _resolve_value_column(fs, fact_def)
        return metric_events(fact_tbl, metric, value_column=value_col, null_policy=fact_def.missing)

    def _union_event_horizon(self, metrics: Sequence[Metric] | None = None) -> ir.Scalar:
        """Memoized union of declared and any caller-selected metrics.

        Day-axis callers can supply an effective metric variant (including
        an ad-hoc fact) without changing this source's declared context. The
        selected streams must still extend the shared spine, or late events
        silently disappear from daily/as-of reductions.
        """
        if self._has_fixed_event_horizon_override:
            if self._fixed_event_horizon is None:
                return cast("ir.Scalar", ibis.null().cast("date"))
            return ibis.literal(self._fixed_event_horizon)
        if metrics is None:
            horizon_metrics = self._horizon_metrics
        else:
            horizon_metrics_list = list(self._horizon_metrics)
            for metric in metrics:
                if metric not in horizon_metrics_list:
                    horizon_metrics_list.append(metric)
            horizon_metrics = tuple(horizon_metrics_list)

        if horizon_metrics == self._horizon_metrics:
            if self._union_horizon_cache is None:
                self._union_horizon_cache = self._union_event_horizon_for(horizon_metrics)
            return self._union_horizon_cache

        cached = self._union_horizon_metric_cache.get(horizon_metrics)
        if cached is None:
            cached = self._union_event_horizon_for(horizon_metrics)
            self._union_horizon_metric_cache[horizon_metrics] = cached
        return cached

    def _union_event_horizon_for(self, metrics: Sequence[Metric]) -> ir.Scalar:
        """Build one event horizon for an explicit effective metric set."""
        event_tables: dict[Any, Table] = {}
        for metric in metrics:
            components = (
                (metric.numerator, metric.denominator)
                if isinstance(metric, RatioMetric)
                else (metric,)
            )
            for component in components:
                source, fact = _find_fact_source(self._defs, component.fact)
                rows = measure_rows(self._get_fact_table(source), component)
                column = _resolve_value_column(source, fact)
                if column is not None and fact.missing != "zero":
                    rows = rows.filter(rows[column].notnull())
                timestamps = rows.select("ts")
                event_tables.setdefault(timestamps.op(), timestamps)
        return union_event_horizon(tuple(event_tables.values()), self._experiment)

    @property
    def _publisher(self) -> Any:
        # Built per call: bound accessors and audit counters must stay live.
        return ArtifactPublisher(
            experiment=self._experiment,
            definitions=self._defs,
            connection=self._con,
            metrics=self._metrics,
            on_mixed_assignment=self._on_mixed_assignment,
            no_data_signal=self._NO_DATA_SIGNAL,
            get_exposures=self._get_exposures,
            get_fact_table=self._get_fact_table,
            build_breakout_properties_table=self._build_breakout_properties_table,
            counts_for_population=partial(
                self._counts_for_population, operation="publish_unit_day_artifact"
            ),
            get_trigger_population=partial(
                self._get_trigger_population, operation="publish_unit_day_artifact"
            ),
            validate_cluster_labels=self._validate_cluster_labels,
            validate_mixed_assignments=self._validate_mixed_assignments,
            data_as_of=self._data_as_of,
            source_snapshot_evidence=self._session.source_snapshot_evidence,
            null_value_counts=self._null_value_counts,
        )

    def publish_unit_day_artifact(
        self,
        store: ArtifactStore,
        *,
        extensions: Sequence[Any] = (),
        refresh_of: UnitDayArtifactRef | None = None,
    ) -> UnitDayArtifactRef:
        """Publish an immutable unit-day artifact; failures are not atomic.
        Inspect visible manifests and verify backing relations or drop the
        affected generation before retrying; see the data model guide.
        """
        return self._publisher.publish(
            store, extensions=extensions, source=self, refresh_of=refresh_of
        )

    def _build_breakout_properties_table(
        self, fact_source: FactSource, property_name: str, exposures: Table
    ) -> Table:
        """Build a deduplicated ``(unit_id, <property_name>)`` table for a
        breakout dimension or a unit covariate.

        One row per unit. ``Property.as_of == "static"`` takes the
        latest value over the whole source; ``"pre_exposure"`` takes the
        latest value strictly before the unit's ``first_exposure_ts``, so
        a segment never conditions on a post-exposure value.
        ``"event_time"`` never reaches here - it is rejected at
        definitions-load time. *exposures* is required so the
        ``pre_exposure`` branch is always exercisable; a unit with no
        qualifying value is absent from the result and lands in the
        ``"__null__"`` bin via the caller's left join.
        """
        raw = self._get_fact_table(fact_source, require_event=False)
        prop_def = next(p for p in self._defs.properties_of(fact_source) if p.name == property_name)
        scoped_exposures = exposures if prop_def.as_of == "pre_exposure" else None
        return breakout_property_table(raw, property_name, scoped_exposures)

    def _resolve_unit_covariate_source(
        self,
        name: str,
        *,
        declared_source: str | None = None,
        kind: Literal["continuous", "categorical"] | None = None,
    ) -> FactSource:
        """Resolve a covariate by its declared source or the existing unique-property rule."""
        unit = self._experiment.unit
        design = self._experiment.design
        declared = (
            next((c for c in design.covariates if c.property == name), None)
            if isinstance(design, ObservationalDeclaration)
            else None
        )
        source = declared_source or (declared.source if declared is not None else None)
        if source is not None:
            candidates = [
                fs
                for fs in self._defs.fact_sources
                if fs.name == source
                and unit in fs.entities
                and any(p.name == name for p in self._defs.properties_of(fs))
            ]
            if not candidates:
                _refuse(
                    _NATIVE_COVARIATE_UNRESOLVED,
                    covariate=name,
                    unit=unit,
                    source=source,
                )
        else:
            candidates = [
                fs
                for fs in self._defs.fact_sources
                if unit in fs.entities and any(p.name == name for p in self._defs.properties_of(fs))
            ]
            if not candidates:
                _refuse(_NATIVE_COVARIATE_UNRESOLVED, covariate=name, unit=unit, source=None)
            if len(candidates) > 1:
                _refuse(
                    _NATIVE_COVARIATE_AMBIGUOUS,
                    covariate=name,
                    candidates=tuple(sorted(fs.name for fs in candidates)),
                )
        fact_source = candidates[0]
        prop = next(p for p in self._defs.properties_of(fact_source) if p.name == name)
        if prop.as_of == "event_time":
            _refuse(
                _NATIVE_COVARIATE_AS_OF,
                covariate=name,
                source=fact_source.name,
                as_of=prop.as_of,
            )
        if prop.dtype not in ("int", "float", "bool", "string"):
            _refuse(
                _NATIVE_COVARIATE_DTYPE,
                covariate=name,
                source=fact_source.name,
                dtype=prop.dtype,
            )
        if kind is not None:
            compatible = (
                prop.dtype == "string"
                if kind == "categorical"
                else prop.dtype
                in (
                    "int",
                    "float",
                    "bool",
                )
            )
            if not compatible:
                _refuse(
                    _NATIVE_COVARIATE_KIND,
                    covariate=name,
                    source=fact_source.name,
                    dtype=prop.dtype,
                    kind=kind,
                )

        return fact_source

    def _pre_period_measure_covariate(self, measure: Measure, name: str, exposures: Table) -> Table:
        from increment.query.builders import _days_literal, _local_date

        if self._experiment.n_pre_periods <= 0:
            _refuse(
                _NATIVE_COVARIATE_UNRESOLVED,
                covariate=name,
                unit=self._experiment.unit,
                source="n_pre_periods=0",
            )
        fact_source, fact = _find_fact_source(self._defs, measure.fact)
        measure_metric = MeanMetric(
            name=name,
            entity=self._experiment.unit,
            fact=measure.fact,
            aggregation=measure.aggregation,
            filters=measure.filters,
            window_days=measure.window_days,
        )
        events = metric_events(
            self._get_fact_table(fact_source),
            measure_metric,
            value_column=_resolve_value_column(fact_source, fact),
            null_policy=fact.missing,
        )
        anchors = exposures.select(
            "unit_id",
            "first_exposure_ts",
            first_exposure_date=_local_date(exposures.first_exposure_ts, self._experiment),
        ).distinct()
        joined = events.join(anchors, events.unit_id == anchors.unit_id, rname="{name}_cuped")
        pre_start = joined.first_exposure_date - _days_literal(
            self._experiment.n_pre_periods
        ).as_interval("D")
        scoped = joined.filter(
            (_local_date(joined.ts, self._experiment) >= pre_start)
            & (joined.ts < joined.first_exposure_ts)
        )
        aggregation = measure.aggregation
        if aggregation == "sum":
            values = scoped.group_by("unit_id").agg(**{name: scoped.value.sum()})
        elif aggregation == "count":
            values = scoped.group_by("unit_id").agg(**{name: scoped.value.count().cast("float64")})
        elif aggregation == "avg_event":
            values = scoped.group_by("unit_id").agg(**{name: scoped.value.mean()})
        elif aggregation == "avg_calendar_day":
            values = scoped.group_by("unit_id").agg(
                **{
                    name: scoped.value.sum() / self._experiment.n_pre_periods,
                }
            )
        elif aggregation == "count_distinct":
            values = scoped.group_by("unit_id").agg(
                **{name: scoped.distinct_value.nunique().cast("float64")}
            )
        elif aggregation == "min":
            values = scoped.group_by("unit_id").agg(**{name: scoped.value.min()})
        else:
            values = scoped.group_by("unit_id").agg(**{name: scoped.value.max()})
        return values

    def _resolve_covariate_binding(
        self, covariate: CupedCovariate, metric: Metric
    ) -> CupedCovariate:
        if isinstance(covariate, CupedCovariateBinding):
            return covariate
        binding = self._experiment.bindings.get(metric.name)
        if binding is not None:
            methods = (
                () if binding.decision_method is None else (binding.decision_method,)
            ) + binding.sensitivity_methods
            for method in methods:
                for declared in method.covariates or ():
                    if declared.name == covariate.name and isinstance(
                        declared, CupedCovariateBinding
                    ):
                        return declared.model_copy(
                            update={"kind": covariate.kind, "missing": covariate.missing}
                        )
        return covariate

    def _check_method_covariates(self, metric: str, methods: Sequence[Any]) -> None:
        """Refuse a requested covariate bound to a property that reads what *metric* measures."""
        for declared in self._metrics:
            if declared.name == metric:
                refuse_outcome_properties(
                    self._defs,
                    declared,
                    covariate_properties(
                        self._resolve_covariate_binding(covariate, declared)
                        for method in methods
                        for covariate in method.covariates or ()
                    ),
                    caller="run",
                )

    def _declared_covariate_rows(
        self, covariate: Any, metric: Metric, exposures: Table
    ) -> tuple[PrePeriodRows, ...]:
        """The pre-period rows a declared CUPED covariate reads: a measure's own rows; a
        unit property reads no fact rows."""
        if covariate is None:
            return ()
        measure = getattr(self._resolve_covariate_binding(covariate, metric), "measure", None)
        return () if measure is None else (PrePeriodRows(measure, exposures),)

    def _bound_scalar_covariate_pre_stats(
        self,
        covariate: Any,
        exposures: Table,
        metric: Metric,
        *,
        breakout: _ScalarBreakoutPreparation | None = None,
    ) -> Table:
        covariate = self._resolve_covariate_binding(covariate, metric)
        measure = getattr(covariate, "measure", None)
        if measure is not None:
            values = self._pre_period_measure_covariate(measure, covariate.name, exposures)
        else:
            property_name = getattr(covariate, "property", None) or covariate.name
            source = self._resolve_unit_covariate_source(
                property_name,
                declared_source=getattr(covariate, "source", None),
                kind=getattr(covariate, "kind", None),
            )
            values = self._build_breakout_properties_table(source, property_name, exposures)
            if property_name != covariate.name:
                values = values.select("unit_id", **{covariate.name: values[property_name]})
        values = (
            exposures.select("unit_id")
            .distinct()
            .left_join(values, "unit_id")
            .select("unit_id", covariate.name)
        )
        value = values[covariate.name].cast("float64")
        normalized = ibis.ifelse(value.isnan(), ibis.null().cast("float64"), value)
        values = values.select("unit_id", **{covariate.name: normalized})
        any_missing = True
        if covariate.missing in ("refuse", "impute"):
            population = values
            if breakout is not None:
                population = values.left_join(breakout.properties, "unit_id")
                label = ibis.coalesce(
                    canonical_dimension_value(breakout.properties[breakout.dimension]), "__null__"
                ).name("__cuped_dimension__")
                grouped = population.group_by(label)
            else:
                grouped = population
            counts = self._session.fetch_arrow(
                grouped.aggregate(
                    n_missing=population[covariate.name].isnull().cast("int64").sum(),
                    n_observed=population[covariate.name].count(),
                )
            ).to_pylist()
            all_missing = not any(row["n_observed"] for row in counts)
            any_missing = any(row["n_missing"] for row in counts)
            for row in counts:
                n_missing = int(row["n_missing"] or 0)
                context: dict[str, object] = {"metric": metric.name, "covariate": covariate.name}
                if covariate.missing == "refuse" and n_missing:
                    spec = _NATIVE_COVARIATE_MISSING
                    context["n_missing"] = n_missing
                elif covariate.missing == "impute" and all_missing:
                    spec = _NATIVE_COVARIATE_IMPUTE_ALL_NULL
                else:
                    continue
                if breakout is None:
                    _refuse(spec, **context)
                breakout.refusals.setdefault(metric.name, []).append(
                    (
                        breakout.dimension,
                        str(row["__cuped_dimension__"]),
                        spec,
                        _FrozenMapping(context),
                    )
                )
        if covariate.missing in ("impute", "zero") and any_missing:
            self._warn_covariate_filled(covariate, values, exposures, metric)
        return values.select("unit_id", sum_value=values[covariate.name])

    def _warn_covariate_filled(
        self, covariate: Any, values: Table, exposures: Table, metric: Metric
    ) -> None:
        joined = values.join(exposures.select("unit_id", "group_id").distinct(), "unit_id")
        rows = self._session.fetch_arrow(
            joined.group_by("group_id").aggregate(
                n_missing=joined[covariate.name].isnull().cast("int64").sum(),
                n_units=joined.count(),
            )
        ).to_pylist()
        warn_covariate_filled(
            rows, metric=metric.name, covariate=covariate.name, missing=covariate.missing
        )

    def _build_exposure_events_table(self) -> Table:
        """Build the raw exposure-events table from the experiment's exposure.

        Scoped to this experiment's ``experiment_id``: two experiments
        can share one fact-based exposure definition (e.g. both trigger
        on "first page view"), so without this filter ``first_exposures``
        would silently mix cohorts whenever an ``experiment_id`` value
        collides across experiments sharing an exposure.
        """
        return self._build_events_table_for_exposure(self._experiment.exposure)

    def _build_trigger_events_table(self) -> Table:
        """Same as :meth:`_build_exposure_events_table`, for the declared
        trigger's own exposure definition rather than the assignment one.
        """
        assert self._experiment.trigger is not None
        return self._build_events_table_for_exposure(self._experiment.trigger)

    def _build_events_table_for_exposure(
        self, exposure_name: str, *, dim_joined: bool = True
    ) -> Table:
        """Shared body: raw events for the named exposure, scoped to this
        experiment's ``experiment_id`` (see :meth:`_build_exposure_events_table`).
        """
        exposure_def = self._exp_lookup_exposures[exposure_name]
        tbl, keyed = self._unscoped_exposure_events(exposure_name, dim_joined=dim_joined)
        if keyed:
            tbl = self._scope_to_experiment_key(tbl, self._experiment.name)
        elif exposure_def.sql is not None:
            # The column is documented as optional, and downstream reductions
            # read it unconditionally, so supply it rather than crashing on a
            # query that returned exactly the required three columns.
            tbl = tbl.mutate(experiment_id=ibis.literal(self._experiment.name))
        # Declared Exposure.filters (fact-based exposures only; validated at load
        # time) narrow enrollment.
        for flt in exposure_def.filters:
            tbl = _apply_filter(tbl, flt)
        return tbl

    def _unscoped_exposure_events(
        self,
        exposure_name: str,
        *,
        dim_joined: bool,
        source_sql: Callable[[str], Table] | None = None,
    ) -> tuple[Table, bool]:
        """The named exposure's rows before experiment-key scoping, and whether
        the source itself carries an ``experiment_id`` column."""
        exposure_def = self._exp_lookup_exposures[exposure_name]
        resolve = self._session.source_sql if source_sql is None else source_sql
        if exposure_def.sql is not None:
            tbl = resolve(exposure_def.sql)
            # first_exposures() requires unit_id/ts/group_id; a documented
            # (entity_id, first_exposure_ts)-only result would otherwise
            # surface as an opaque AttributeError deep inside first_exposures.
            required = frozenset({"unit_id", "ts", "group_id"})
            missing = sorted(required - set(tbl.columns))
            if missing:
                _refuse_operation(
                    operation="exposure_events",
                    request={
                        "experiment": self._experiment.name,
                        "exposure": exposure_name,
                        "required": tuple(sorted(required)),
                        "missing": tuple(missing),
                    },
                    offered=tuple(sorted(tbl.columns)),
                    route=(
                        "select unit_id, ts, and group_id (plus an optional experiment_id) "
                        "in the exposure sql; enrollment and arm assignment read them"
                    ),
                )
            if self._timestamp_kinds_mixed():
                tbl = _naive_utc_ts(tbl)
            return tbl, "experiment_id" in tbl.columns

        # Exposure._exactly_one_source enforces sql XOR fact, so fact is
        # guaranteed non-None once sql is None.
        assert exposure_def.fact is not None
        # Fact-based exposure: check raw columns for experiment_id first. On a sourceless
        # fact table, _get_fact_table synthesizes an all-NULL one, so a post-rename check
        # would always pass and silently drop every row.
        fs, _fact = _find_fact_source(self._defs, exposure_def.fact)
        source_table = resolve_fact_source_sql(resolve, fs)
        validate_fact_source_schema(
            source_table, fs, require_values=self._session._source_tables is None
        )
        raw_has_experiment_id = "experiment_id" in source_table.columns
        # Scoping before pinning (`dim_joined=False`) skips the dim join when the
        # source declares no dims: scoping reads no joined property, and
        # `_assemble_publication` rebuilds the joined table from the snapshot.
        # Declared dims still join because `exposure_def.filters` may read them.
        if dim_joined or fs.dims:
            if source_sql is None:
                tbl = self._get_fact_table(fs)
            else:
                # Assignment inputs have their own pin; do not reuse ordinary dim caches.
                tbl = _dim_joined_fact_table(
                    self._con,
                    self._defs,
                    fs,
                    self._experiment.unit,
                    {},
                    resolve_sql=resolve,
                    require_values=self._session._source_tables is None,
                    naive_utc=self._timestamp_kinds_mixed(),
                )
        else:
            tbl = _rename_to_builder_cols(
                source_table,
                fs,
                self._experiment.unit,
                naive_utc=self._timestamp_kinds_mixed(),
            )
        return tbl.filter(tbl.event == exposure_def.fact), raw_has_experiment_id

    def _scope_to_experiment_key(self, tbl: Table, experiment_name: str) -> Table:
        """Keep the rows whose ``experiment_id`` is this experiment's name.

        A NULL key can mark unrelated rows sharing the relation, such as pre-period
        events, and those stay excluded. An all-NULL column carries no key, so it
        enrolls every row like a missing column; one windowed aggregate detects it.
        """
        column_unused = ~tbl.experiment_id.notnull().any()
        tbl = tbl.mutate(
            experiment_id=ibis.ifelse(column_unused, experiment_name, tbl.experiment_id)
        )
        return tbl.filter(tbl.experiment_id == experiment_name)

    def _refuse_unmatched_experiment_key(self) -> None:
        """Refuse an empty enrollment whose exposure rows carry keys, none of them this one."""
        tbl, keyed = self._unscoped_exposure_events(self._experiment.exposure, dim_joined=False)
        if not keyed:
            return
        name = self._experiment.name
        (probe,) = self._session.fetch_arrow(
            tbl.aggregate(
                keyed=tbl.experiment_id.notnull().any(),
                matched=(tbl.experiment_id == name).any(),
            )
        ).to_pylist()
        if not probe["keyed"] or probe["matched"]:
            return
        keys = tbl.filter(tbl.experiment_id.notnull()).select(key=tbl.experiment_id.cast("string"))
        observed = self._session.fetch_arrow(keys.distinct().order_by("key").limit(5)).to_pylist()
        _refuse(
            _NATIVE_EXPERIMENT_KEY_UNMATCHED,
            experiment=name,
            observed_keys=tuple(row["key"] for row in observed),
        )

    def _build_panel_for_metric(
        self,
        exposures: Table,
        metric: Metric,
        population: Literal["assigned", "triggered"] = "assigned",
        *,
        horizon_metrics: Sequence[Metric] | None = None,
        use_cache: bool = True,
    ) -> tuple[Table, Table, Table, Table, Table | None, Table, str | None, ir.Scalar]:
        """Cached wrapper over ``_build_panel_for_metric_impl``.

        The cache is keyed by the effective metric object, not just its
        name, so a same-name caller variant cannot reuse a declared panel.
        Expanded horizons use a horizon-aware key, keeping them separate
        from the default entry with its shorter spine.
        Public lazy queries bypass this operation-owned cache so subsequent
        readouts cannot invalidate their relations by dropping TEMP tables.
        """
        effective_horizon = list(self._horizon_metrics)
        for candidate in (*tuple(horizon_metrics or ()), metric):
            if candidate not in effective_horizon:
                effective_horizon.append(candidate)
        horizon_key = tuple(effective_horizon)
        if horizon_key == self._horizon_metrics:
            key: tuple[str, Metric] | tuple[str, Metric, tuple[Metric, ...]] = (
                population,
                metric,
            )
            horizon_argument = None
        else:
            key = (population, metric, horizon_key)
            horizon_argument = horizon_key
        if not use_cache:
            return self._build_panel_for_metric_impl(
                exposures,
                metric,
                population=population,
                horizon_metrics=horizon_argument,
            )
        cached = self._panel_cache.get(key)
        if cached is None:
            cached = self._build_panel_for_metric_impl(
                exposures,
                metric,
                population=population,
                horizon_metrics=horizon_argument,
            )
            self._panel_cache[key] = cached
        return cached

    def _metric_snapshot_edges(
        self, metric: Metric, evidence: SourceSnapshotEvidence
    ) -> tuple[dt.date, dt.date | None]:
        measure_facts = (
            (metric.numerator.fact, metric.denominator.fact)
            if isinstance(metric, RatioMetric)
            else (metric.fact,)
        )
        contributing_feeds = tuple(
            _find_fact_source(self._defs, fact)[0].name for fact in measure_facts
        )
        effective_edges = tuple(
            _effective_snapshot_edge(
                evidence.observation_cutoff_ts,
                evidence.complete_through_by_feed.get(feed),
                self._experiment.day_boundary_offset,
                self._experiment.observation_horizon_day,
            )[0]
            for feed in contributing_feeds
        )
        observed_edge = min(effective_edges)
        certified_edge = (
            observed_edge
            if contributing_feeds
            and all(
                evidence.complete_through_by_feed.get(feed) is not None
                for feed in contributing_feeds
            )
            else None
        )
        return observed_edge, certified_edge

    def triggered_observation_edges(self, metric: Metric) -> tuple[dt.date, dt.date | None]:
        """Return the effective event edge and optional certification edge for one metric."""
        evidence = self._require_source_snapshot_evidence(operation="triggered_observation_edges")
        return self._metric_snapshot_edges(metric, evidence)

    def _require_sitewide_outcome_completeness(self, metric: Metric, *, certified: bool) -> None:
        """Refuse outcomes known to stop before the experiment end day.

        Triggered membership needs certified feed edges; assigned readings use
        the effective snapshot edge, which already honours declared watermarks.
        """
        end_day = self._experiment.end_day
        observed_edge, certified_edge = self.triggered_observation_edges(metric)
        edge = certified_edge if certified else observed_edge
        if end_day is None or edge is None or edge < end_day:
            _refuse(
                _SITEWIDE_OUTCOMES_INCOMPLETE,
                route=_OUTCOMES_INCOMPLETE_ROUTES[certified],
            )

    def _validate_triggered_sitewide_metric(self, metric: Metric) -> None:
        components = (
            (metric.numerator, metric.denominator) if isinstance(metric, RatioMetric) else (metric,)
        )
        if self._experiment.end is None or any(
            getattr(component, "window_days", None) is not None
            or getattr(component, "aggregation", None) not in ("sum", "count")
            for component in components
        ):
            _refuse_operation(
                operation="sitewide_evidence",
                request={
                    "metric": metric.name,
                    "window_days": getattr(metric, "window_days", None),
                    "aggregation": getattr(metric, "aggregation", None),
                },
                offered={"calendar_window": "unwindowed sum or count"},
                route="declare an unwindowed sum or count metric and an experiment end aligned to the calendar window",
            )
        self._require_sitewide_outcome_completeness(metric, certified=True)

    def triggered_health_evidence(self) -> Any:
        from increment._source_operations import TriggeredHealthEvidence, TriggeredHealthFeed

        snapshot = self._session.source_snapshot_evidence
        cutoff = None if snapshot is None else snapshot.observation_cutoff_ts
        watermarks = {} if snapshot is None else snapshot.complete_through_by_feed
        feeds: dict[tuple[str, str], None] = {}

        def add_feed(name: str, evidence_kind: str) -> None:
            feeds.setdefault((name, evidence_kind), None)

        def add_fact(fact: str) -> None:
            name = _find_fact_source(self._defs, fact)[0].name
            add_feed(name, "native_feed")

        assignment = self._exp_lookup_exposures[self._experiment.exposure]
        if assignment.fact is not None:
            add_fact(assignment.fact)
        else:
            add_feed(assignment.name, "native_sql_assignment")
        trigger_name = self._experiment.trigger
        if trigger_name is not None:
            trigger = self._exp_lookup_exposures[trigger_name]
            if trigger.fact is None:
                add_feed(trigger_name, "native_sql_trigger")
            else:
                add_fact(trigger.fact)
        for metric in self._metrics:
            facts = (
                (metric.numerator.fact, metric.denominator.fact)
                if isinstance(metric, RatioMetric)
                else (metric.fact,)
            )
            for fact in facts:
                add_fact(fact)
        uptake = getattr(self._context.design, "uptake", None)
        if uptake is not None:
            add_fact(uptake.fact)
        for covariate in getattr(self._experiment.design, "covariates", ()):
            source = self._resolve_unit_covariate_source(covariate.property)
            add_feed(source.name, "native_feed")
        return TriggeredHealthEvidence(
            observation_cutoff=cutoff,
            feeds=tuple(
                TriggeredHealthFeed(
                    evidence_kind=evidence_kind,
                    feed=name,
                    metric=None,
                    complete_through=(
                        None
                        if evidence_kind in {"native_sql_assignment", "native_sql_trigger"}
                        else watermarks.get(name)
                    ),
                )
                for name, evidence_kind in feeds
            ),
        )

    def _certify_sequential_feeds(self, registration, as_of: dt.date) -> None:
        """Refuse a trigger-declared capture unless every contributing feed is certified.

        The trigger feed and every registered outcome, denominator and uptake
        feed must carry a watermark whose certified whole day reaches ``as_of``;
        an inclusive timestamp cutoff alone certifies nothing. A trigger declared
        through SQL has no feed to certify and refuses.
        """
        certify_capture_feed = artifact_query_ports().sequential_capture.certify_capture_feed
        from increment.sequential_state import sequential_refuse

        evidence = self._require_source_snapshot_evidence(operation="capture_sequential")
        trigger_name = self._experiment.trigger
        if trigger_name is None:
            return
        trigger = self._exp_lookup_exposures[trigger_name]
        if trigger.fact is None:
            sequential_refuse(
                "source.invalid",
                f"trigger {trigger.name!r} is declared through SQL, so no feed watermark can "
                "certify its completeness; declare the trigger exposure through a fact on a "
                "fact source and certify that feed",
                feed=trigger.name,
                certified_day=None,
                as_of=as_of.isoformat(),
            )
        feeds = [_find_fact_source(self._defs, trigger.fact)[0].name]
        metrics = {m.name: m for m in self.context.metrics}
        design = self.context.design
        for model in registration.models:
            if model.observable == "uptake":
                if not isinstance(design, Encouragement):
                    sequential_refuse("source.invalid", "uptake requires encouragement assignment")
                facts = (design.uptake.fact,)
            else:
                metric = metrics[model.metric]
                facts = (
                    (metric.numerator.fact, metric.denominator.fact)
                    if isinstance(metric, RatioMetric)
                    else (metric.fact,)
                )
            feeds.extend(_find_fact_source(self._defs, fact)[0].name for fact in facts)
        for feed in dict.fromkeys(feeds):
            certify_capture_feed(
                feed=feed,
                cutoff=evidence.observation_cutoff_ts,
                complete_through=evidence.complete_through_by_feed.get(feed),
                experiment=self._experiment,
                as_of=as_of,
            )

    def _after_trigger_events(self, events: Table, exposures: Table) -> Table:
        """Events strictly after each unit's first eligible trigger, up to the pinned cutoff."""
        evidence = self._require_source_snapshot_evidence(operation="triggered_outcomes")
        anchors = exposures.select("unit_id", "first_trigger_ts")
        joined = events.join(anchors, events.unit_id == anchors.unit_id).filter(
            (events.ts > anchors.first_trigger_ts)
            & (events.ts <= _utc_timestamp_literal(events.ts, evidence.observation_cutoff_ts))
        )
        return joined.select(**{name: events[name] for name in events.columns})

    def _assignment_anchored(self, cohort: Table) -> Table:
        """The triggered cohort re-anchored at assignment for its pre-period covariate.

        Values observed between assignment and the trigger never become covariates.
        """
        exposures = self._get_exposures()
        assignment = exposures.select("unit_id", assignment_anchor=exposures.first_exposure_ts)
        joined = cohort.join(assignment, "unit_id")
        return joined.select(
            **{
                name: assignment.assignment_anchor if name == "first_exposure_ts" else cohort[name]
                for name in cohort.columns
            }
        )

    def _window_close_day(self, longest_window_days: int):
        """The boundary-local day each unit's longest registered window closes."""
        window = ibis.interval(days=max(0, longest_window_days - 1))

        def final_day(table: Table):
            return _local_date(table.first_exposure_ts, self._experiment) + window

        return final_day

    def _pinned_spine_experiment(
        self, metric: Metric, evidence: SourceSnapshotEvidence
    ) -> Experiment:
        """Build the bounded dense-panel experiment for pinned evidence."""
        spine_end, _ = self._metric_snapshot_edges(metric, evidence)
        return self._experiment.model_copy(
            update={"observation_end": dt.datetime.combine(spine_end, dt.time())}
        )

    def _metric_spine_bounds(
        self, metric: Metric, *, horizon_metrics: Sequence[Metric] | None = None
    ) -> tuple[Experiment, ir.Scalar, dt.date | None]:
        spine_experiment = self._experiment
        spine_end: dt.date | None = None
        evidence = self._session.source_snapshot_evidence
        if evidence is not None:
            spine_experiment = self._pinned_spine_experiment(metric, evidence)
            spine_end = spine_experiment.observation_horizon_day
        horizon = self._union_event_horizon(horizon_metrics)
        if spine_end is not None:
            horizon = cast("ir.Scalar", ibis.least(horizon, ibis.literal(spine_end)))
        return spine_experiment, horizon, spine_end

    def _build_panel_for_metric_impl(
        self,
        exposures: Table,
        metric: Metric,
        population: Literal["assigned", "triggered"] = "assigned",
        *,
        horizon_metrics: Sequence[Metric] | None = None,
    ) -> tuple[Table, Table, Table, Table, Table | None, Table, str | None, ir.Scalar]:
        """Build the dense unit-day panel and the spine + sufficient-stats
        pair for one metric.

        Shared by the un-broken-out pipelines (``_panel_sql_for_metrics``,
        ``_summary_sql_for_metrics``, ``_moments_for_metrics``) and the
        breakout pipeline (``breakout_summaries``), which all
        need the same panel/spine/stats/covariate-source tables per
        metric, built independently from the same underlying events.

        Returns ``(panel, spine, stats, events, den_events, fact_tbl,
        value_col, data_as_of)``: ``events`` is the raw events table
        ``spine``/``stats`` were derived from. ``spine``'s right edge is
        ``_union_event_horizon`` over the declared metrics plus any
        caller-selected effective metric, so a metric's numeric answer never
        depends on whether this is a fused or a later materialized readout.
        ``den_events`` is the raw denominator events for a ``RatioMetric``
        (else ``None``); ``fact_tbl``/``value_col`` carry the CUPED
        pre-period covariate through. ``data_as_of`` is a lazy scalar
        (never ``None`` - an absent signal is the coalesced sentinel
        instead), the earlier of numerator/denominator freshness for a ratio
        metric.
        """
        den_events: Table | None = None
        if isinstance(metric, RatioMetric):
            num_fs, num_fact_def = _find_fact_source(self._defs, metric.numerator.fact)
            num_fact_tbl = self._get_fact_table(num_fs)
            num_value_col = _resolve_value_column(num_fs, num_fact_def)
            events = metric_events(
                num_fact_tbl,
                metric,
                value_column=num_value_col,
                part="numerator",
                null_policy=num_fact_def.missing,
            )
            den_fs, den_fact_def = _find_fact_source(self._defs, metric.denominator.fact)
            den_fact_tbl = self._get_fact_table(den_fs)
            den_value_col = _resolve_value_column(den_fs, den_fact_def)
            den_events = metric_events(
                den_fact_tbl,
                metric,
                value_column=den_value_col,
                part="denominator",
                null_policy=den_fact_def.missing,
            )
            fact_tbl = num_fact_tbl
            value_col = num_value_col
            data_as_of = cast(
                ir.Scalar,
                ibis.least(
                    self._data_as_of(metric.numerator.fact),
                    self._data_as_of(metric.denominator.fact),
                ),
            )
        else:
            fs, fact_def = _find_fact_source(self._defs, metric.fact)
            fact_tbl = self._get_fact_table(fs)
            value_col = _resolve_value_column(fs, fact_def)
            events = metric_events(
                fact_tbl, metric, value_column=value_col, null_policy=fact_def.missing
            )
            data_as_of = self._data_as_of(metric.fact)

        outcome_exposures = exposures
        evidence = (
            self._require_source_snapshot_evidence(operation="triggered_outcomes")
            if population == "triggered"
            else self._session.source_snapshot_evidence
        )
        if evidence is not None:
            cutoff = _utc_timestamp_literal(events.ts, evidence.observation_cutoff_ts)
            events = events.filter(events.ts <= cutoff)
            if den_events is not None:
                den_cutoff = _utc_timestamp_literal(den_events.ts, evidence.observation_cutoff_ts)
                den_events = den_events.filter(den_events.ts <= den_cutoff)

        if population == "triggered" and evidence is not None:
            events = self._after_trigger_events(events, exposures)
            if den_events is not None:
                den_events = self._after_trigger_events(den_events, exposures)
            outcome_exposures = exposures.mutate(first_exposure_ts=exposures.first_trigger_ts)
        observed_cutoff = None if evidence is None else evidence.observation_cutoff_ts
        outcome_exposures = observed_outcome_cohort(
            outcome_exposures, outcome_exposures.first_exposure_ts, observed_cutoff
        )
        spine_experiment, horizon, spine_end = self._metric_spine_bounds(
            metric, horizon_metrics=horizon_metrics
        )
        if spine_end is not None:
            data_as_of = ibis.literal(spine_end)
        panel = unit_day_panel(
            outcome_exposures,
            events,
            spine_experiment,
            metric_name=metric.name,
            end_date=horizon,
        )
        spine, stats = unit_day_spine_stats(
            outcome_exposures, events, spine_experiment, metric.name, end_date=horizon
        )
        return panel, spine, stats, events, den_events, fact_tbl, value_col, data_as_of

    def _null_value_counts(
        self,
        outcomes: Sequence[OutcomeRows] = (),
        *,
        pre_period: Sequence[PrePeriodRows] = (),
        site: Sequence[Metric] = (),
        panels: Sequence[PanelRows] = (),
    ) -> dict[str, NullValueCount]:
        """Lazy counts of NULL values of a fact without a NULL rule among the rows a read uses.

        One count per fact, filters and scope: the *outcomes*' rows (each unit's rows
        strictly after its anchor, dated in the metric's window or retention band, through
        the observation horizon or a pinned snapshot's effective edge for the metric), the
        *pre_period* CUPED covariate rows, *site* metrics' whole-site rows, and the rows
        *panels* export (each unit's rows strictly after its anchor on every day of its
        unit-day panel, a ratio's numerator only). Every scope stops at any pinned snapshot
        cutoff. A read projects the counts beside its own aggregates, so the check issues
        no statement of its own.
        """
        evidence = self._session.source_snapshot_evidence
        counts: dict[str, NullValueCount] = {}
        seen: set[tuple[Any, ...]] = set()

        def count(ref: FactRef, scope: tuple[Any, ...], read: Callable[[Table], Table]) -> None:
            fs, fact = _find_fact_source(self._defs, ref.fact)
            key = (*scope, ref.fact, resolved_measure_key(ref, value_column=fact.column)[1])
            if fact.column is None or fact.missing != "error" or key in seen:
                return
            seen.add(key)
            rows = measure_rows(self._get_fact_table(fs), ref)
            if evidence is not None:
                rows = rows.filter(
                    rows.ts <= _utc_timestamp_literal(rows.ts, evidence.observation_cutoff_ts)
                )
            counts[f"_fact_null_rows_{len(counts)}"] = null_value_count(fact, read(rows))

        def anchored(cohort: Table) -> Table:
            # A triggered read takes each unit's rows from its trigger on.
            return (
                cohort.mutate(first_exposure_ts=cohort.first_trigger_ts)
                if "first_trigger_ts" in cohort.columns
                else cohort
            )

        def spine_experiment(metric: Metric) -> Experiment:
            return (
                self._experiment
                if evidence is None
                else self._pinned_spine_experiment(metric, evidence)
            )

        for metric, cohort in outcomes:
            experiment = spine_experiment(metric)
            band = outcome_band(metric)
            outcome = partial(
                outcome_rows, exposures=anchored(cohort), experiment=experiment, band=band
            )
            scope = ("outcome", id(cohort), band, experiment.observation_horizon_day)
            for ref in fact_refs(metric):
                count(ref, scope, outcome)
        for metric, cohort in panels:
            experiment = spine_experiment(metric)
            # Without a declared horizon the panel ends on the event horizon its spine uses.
            edge = self._union_event_horizon((metric,))
            panel = partial(
                panel_rows, exposures=anchored(cohort), experiment=experiment, end_date=edge
            )
            count(
                metric.numerator if isinstance(metric, RatioMetric) else metric,
                ("panel", id(cohort), experiment.observation_horizon_day, edge.op()),
                panel,
            )
        if self._experiment.n_pre_periods > 0:
            for covariate in pre_period:
                count(
                    covariate.ref,
                    ("pre_period", id(covariate.exposures)),
                    partial(
                        pre_period_rows,
                        exposures=covariate.exposures,
                        experiment=self._experiment,
                    ),
                )
        for metric in site:
            for ref in fact_refs(metric):
                count(ref, ("site",), partial(site_rows, experiment=self._experiment))
        return counts

    def _fetch_outcome(
        self, query: Table, metric: Metric, exposures: Table, *, covariate: bool = False
    ) -> pa.Table:
        """Fetch *query*, refusing NULL values of *metric*'s facts read beside it.

        With *covariate*, the read also uses *metric*'s CUPED pre-period rows. The
        counts arrive on their own row, so a result without rows refuses too.
        """
        counts = self._null_value_counts(
            (OutcomeRows(metric, exposures),),
            pre_period=(PrePeriodRows(covariate_ref(metric), exposures),) if covariate else (),
        )
        if not counts:
            return self._session.fetch_arrow(query)
        return checked_rows(self._session.fetch_arrow(with_null_counts(query, counts)), counts)

    def _check_null_counts(self, counts: Mapping[str, NullValueCount]) -> None:
        """Refuse a NULL value *counts* find, in one read of the counts alone."""
        if counts:
            sentinel = ibis.literal(0).name("_").as_table()
            checked_rows(self._session.fetch_arrow(with_null_counts(sentinel, counts)), counts)

    def _outcome_record_batches(
        self, relation: Table, counts: Mapping[str, NullValueCount]
    ) -> Iterator[pa.RecordBatch]:
        """Stream *relation*, refusing NULL values *counts* find before the first batch.

        The counts are read on their own, so a stream without rows refuses as any
        other read of the same rows does.
        """
        self._check_null_counts(counts)
        yield from artifact_query_ports().sequential_capture.record_batches(self._con, relation)

    _NO_DATA_SIGNAL = NO_DATA_SIGNAL

    def _unpruned_freshness_of(
        self,
        horizon_metrics: Sequence[Metric],
        column_hints: Mapping[str, tuple[str | None, str | None]],
    ) -> frozenset[str]:
        """Horizon facts whose source the pin keeps unpruned; their freshness reads that stream."""
        return frozenset(
            fact
            for fact in {ref.fact for metric in horizon_metrics for ref in fact_refs(metric)}
            if column_hints.get(_find_fact_source(self._defs, fact)[0].sql, (None, None))
            == (None, None)
        )

    def _freshness_relations(
        self, horizon_metrics: Sequence[Metric], unpruned: frozenset[str]
    ) -> dict[str, Table]:
        """Per-fact freshness aggregates for pruned sources, pinned beside their rows.

        Freshness reads each fact's whole source, unpruned by the capture window, so a
        time- or unit-pruned source gets its own aggregate. A source pinned unpruned
        already carries every row, so its freshness reads that stream instead.
        """
        facts = {ref.fact for metric in horizon_metrics for ref in fact_refs(metric)} - unpruned
        return {
            _fact_freshness_key(fact): _fact_freshness_table(self._fact_freshness_rows(fact), fact)
            for fact in sorted(facts)
        }

    def _fact_freshness_rows(self, fact: str) -> Table:
        """*fact*'s source rows in builder columns, without its dimension joins.

        Freshness reads only the event and timestamp columns, so a dimension join would
        add live dimension checks and a full-history join for no change to the result.
        """
        source, _ = _find_fact_source(self._defs, fact)
        tbl = resolve_fact_source_sql(self._session.source_sql, source)
        validate_fact_source_schema(tbl, source, require_values=False)
        return _rename_to_builder_cols(
            tbl, source, self._experiment.unit, naive_utc=self._timestamp_kinds_mixed()
        )

    def _fact_freshness(self, fact: str) -> Table:
        """One row: *fact*'s latest loaded timestamp over its whole source.

        A pruned source's aggregate is pinned beside its time-bounded rows, so freshness
        survives pruning. A source pinned unpruned reads its freshness from that stream.
        Live reads derive it from the source directly.
        """
        if self._session._source_tables is not None and fact not in self._unpruned_freshness_facts:
            return self._session.source_sql(_fact_freshness_key(fact))
        return _fact_freshness_table(self._fact_freshness_rows(fact), fact)

    def _data_as_of(self, fact: str) -> ir.Scalar:
        """Lazy scalar: the latest date *fact* has loaded through.

        A max(ts) lower bound on true pipeline freshness, not an exact
        watermark. Scoped to rows where ``event == fact``, since a fact
        source commonly backs several facts with different real-world
        latency, and an unfiltered max would let a fresher sibling fact
        mask a lagging one. The day is bucketed via ``_local_date``
        under the experiment's ``day_boundary`` so freshness censors in
        the same calendar the panel's day buckets live in.

        Stays lazy - composed into the same ibis expression
        ``unit_totals`` builds rather than resolved here, so
        ``panel_sql``/``summary_sql`` never trigger a warehouse
        round-trip just to compute it. Coalesced against a far-future
        sentinel so a fact with zero rows doesn't propagate SQL NULL
        through ``ibis.least`` and wrongly cap censoring to nothing;
        :meth:`_censoring_bookkeeping` reports that case instead.
        """
        loaded_through = self._fact_freshness(fact).loaded_through
        return cast(
            "ir.Scalar",
            ibis.coalesce(
                _local_date(loaded_through, self._experiment).as_scalar(),
                ibis.literal(self._NO_DATA_SIGNAL),
            ),
        )

    def _censoring_bookkeeping(
        self, metric: Metric, exposures: Table, pre_period: Sequence[PrePeriodRows] = ()
    ) -> Callable[[Table], list[dict[str, Any]]]:
        """Execute censoring bookkeeping rows for *metric* through this source.

        Each fact the metric reads gets a ``max(ts) IS NULL`` flag projected onto
        the one-row bookkeeping query, beside the freshness scalar that query
        already reads, so a fact with no loaded rows warns without another round
        trip; the query stays the same on every call, so repeats are served from
        the session's cache. Event labels are read, and the warning emitted once
        per fact, only on that path. The same query counts the NULL values the
        outcome reads for *exposures* and the *pre_period* covariate rows, refused
        before the outcome moments are read.
        """
        return self._metrics_censoring_bookkeeping((metric,), exposures, pre_period)

    def _metrics_censoring_bookkeeping(
        self, metrics: Sequence[Metric], exposures: Table, pre_period: Sequence[PrePeriodRows] = ()
    ) -> Callable[[Table], list[dict[str, Any]]]:
        """Validate nulls and unloaded feeds in one shared censoring census."""
        facts = tuple(dict.fromkeys(ref.fact for metric in metrics for ref in fact_refs(metric)))
        sources = [_find_fact_source(self._defs, fact)[0] for fact in facts]
        null_counts = self._null_value_counts(
            tuple(OutcomeRows(metric, exposures) for metric in metrics), pre_period=pre_period
        )

        def execute(query: Table) -> list[dict[str, Any]]:
            flags = {name: count.null_rows for name, count in null_counts.items()}
            for index, fact in enumerate(facts):
                never_loaded = self._fact_freshness(fact).loaded_through.isnull().as_scalar()
                flags[f"_fact_unloaded_{index}"] = never_loaded
            rows = self._session.fetch_arrow(query.mutate(**flags)).to_pylist()
            for row in rows:
                refuse_null_fact_values(null_counts, row)
                for name in null_counts:
                    del row[name]
            for index, (fact, source) in enumerate(zip(facts, sources, strict=True)):
                unloaded = any(row.pop(f"_fact_unloaded_{index}") for row in rows)
                if unloaded and fact not in self._unloaded_facts_warned:
                    self._unloaded_facts_warned.add(fact)
                    self._warn_fact_no_rows(fact, source)
            return rows

        return execute

    def _warn_fact_no_rows(self, fact: str, source: FactSource) -> None:
        fact_tbl = self._get_fact_table(source)
        labels = fact_tbl.filter(fact_tbl.event.notnull()).select(
            event=fact_tbl.event.cast("string")
        )
        observed = self._session.fetch_arrow(
            labels.distinct().order_by("event").limit(5)
        ).to_pylist()
        _warn_spec(
            _NATIVE_FACT_NO_ROWS,
            skip_file_prefixes=PACKAGE_FRAMES,
            context={
                "fact": fact,
                "fact_source": source.name,
                "observed_events": tuple(row["event"] for row in observed),
            },
        )

    def _resolve_breakout_props(
        self, breakouts: Sequence[Breakout | Factor], exposures: Table
    ) -> list[tuple[Breakout | Factor, FactSource, Table]]:
        """Resolve and build each breakout's/factor's deduplicated properties table.

        Shared by ``_panel_sql_for_metrics``/``_summary_sql_for_metrics``,
        ``breakout_summaries``, and
        ``factor_summaries``, which all need the same (breakout, fact
        source, properties table) triples, resolved once regardless of
        which metric is being processed. ``Factor`` shares ``Breakout``'s
        ``property``/``source`` shape, so this resolver serves both.

        The resolved ``FactSource`` travels with the properties table so
        callers can qualify per-breakout keys by source name: two
        breakouts can share a ``property`` name while resolving to
        different sources, so the source name keeps their keys from
        colliding. *exposures* is required (not defaulted to ``None``)
        since every caller already holds it.
        """
        result: list[tuple[Breakout | Factor, FactSource, Table]] = []
        for b in breakouts:
            fs = _resolve_breakout_fact_source(self._defs, self._experiment, b)
            props = self._build_breakout_properties_table(fs, b.property, exposures)
            result.append((b, fs, props))
        return result

    def _build_pre_events(
        self, fact_tbl: Table, metric: Metric, value_col: str | None
    ) -> Table | None:
        """Build the CUPED pre-period covariate events table, or None.

        Shared by ``_summary_sql_for_metrics``/``_moments_for_metrics`` and
        ``breakout_summaries``, which all build the pre-period events from the same
        fact/value_column/aggregation as the outcome, gated on
        ``Experiment.n_pre_periods``.

        A ratio metric's covariate is its NUMERATOR's pre-period total:
        ``fact_tbl``/``value_col`` are the numerator's here and
        ``metric_events`` defaults to the numerator part, so the same one
        covariate feeds both component slopes (docs/guides/cuped.md).
        """
        if self._experiment.n_pre_periods > 0:
            return metric_events(
                fact_tbl,
                metric,
                value_column=value_col,
                null_policy=fact_null_policy(self._defs, covariate_ref(metric).fact),
            )
        return None

    def _validate_cluster_labels(self, exposures: Table, cluster: str) -> None:
        """Loud data-quality gates on the declared cluster column.

        Checks the raw (undeduplicated) admitted exposure rows for a
        conflicting label first: `first_exposures` picks one label per
        unit (argmin on ts), which would otherwise hide two distinct
        non-null labels for the same unit behind a clean-looking result.
        """
        raw = _scope_exposure_events(self._build_exposure_events_table(), self._experiment)
        raw = raw.semi_join(
            exposures.select("unit_id", "experiment_id").distinct(),
            ["unit_id", "experiment_id"],
        )
        validate_cluster_uniqueness(raw, cluster, self._experiment.name, con=self._con)
        validate_cluster_labels(
            exposures,
            cluster,
            self._experiment.name,
            enforce_purity=getattr(self._context.design, "mechanism", None) != "observational",
            con=self._con,
        )

    def _uptake_source_events(self, fact_table: Table, fact_name: str) -> Table:
        """Resolve the uptake event stream within the pinned source snapshot."""
        events = fact_table.filter(fact_table.event == fact_name)
        evidence = self._session.source_snapshot_evidence
        if evidence is not None:
            cutoff = _utc_timestamp_literal(events.ts, evidence.observation_cutoff_ts)
            events = events.filter(events.ts <= cutoff)
            feed, _ = _find_fact_source(self._defs, fact_name)
            edge, _ = _effective_snapshot_edge(
                evidence.observation_cutoff_ts,
                evidence.complete_through_by_feed.get(feed.name),
                self._experiment.day_boundary_offset,
                self._experiment.observation_horizon_day,
            )
            events = events.filter(_local_date(events.ts, self._experiment) <= ibis.literal(edge))
        return events

    def _uptake_certified_edge(self, fact_name: str) -> dt.date | None:
        evidence = self._session.source_snapshot_evidence
        if evidence is None:
            return None
        feed, _ = _find_fact_source(self._defs, fact_name)
        _, certified_edge = _effective_snapshot_edge(
            evidence.observation_cutoff_ts,
            evidence.complete_through_by_feed.get(feed.name),
            self._experiment.day_boundary_offset,
            self._experiment.observation_horizon_day,
        )
        return certified_edge

    def _resolve_uptake(
        self, cluster: str | None, *, operation: str
    ) -> tuple[Table | None, int | None]:
        """An Encouragement design's uptake fact table and window, or
        ``(None, None)``.

        Resolved once per readout and shared across every metric's
        ``unit_totals`` call; depends only on ``self._design``, never on
        which metric is being processed. A declared ``cluster`` first runs
        :meth:`_refuse_clustered_encouragement`.
        """
        from increment.semantics.design import Encouragement as _Encouragement

        _design = self._context.design
        if isinstance(_design, _Encouragement) and cluster is not None:
            self._refuse_clustered_encouragement(_design, cluster, operation=operation)
        if isinstance(_design, _Encouragement):
            uptake_fs, _uptake_fact = _find_fact_source(self._defs, _design.uptake.fact)
            uptake_fact_tbl = self._get_fact_table(uptake_fs)
            uptake_events = self._uptake_source_events(uptake_fact_tbl, _design.uptake.fact)
            return uptake_events, _design.uptake.window_days
        return None, None

    def _refuse_clustered_encouragement(
        self, design: Encouragement, cluster: str, *, operation: str
    ) -> None:
        """Refuse what a clustered LATE reduction cannot carry.

        A declared ``cluster`` leaves no per-unit CUPED covariate moments to
        adjust with, and the clustered denominator family is already spoken
        for by the LATE first stage's cluster sizes, so a ratio/quantile
        metric's own denominator has nowhere to live under this design.
        Both checks read only declarations, never warehouse state.
        """
        n_pre_periods = self._experiment.n_pre_periods
        if n_pre_periods and n_pre_periods > 0:
            _refuse_operation(
                operation=operation,
                request={
                    "experiment": self._experiment.name,
                    "design": design.mechanism,
                    "cluster": cluster,
                    "n_pre_periods": n_pre_periods,
                },
                offered={"n_pre_periods": 0},
                route=(
                    "drop the cluster declaration or n_pre_periods; the clustered LATE "
                    "reduction has no per-unit covariate moments to adjust with"
                ),
            )
        unsupported = tuple(m for m in self._metrics if m.type in ("ratio", "quantile"))
        if unsupported:
            _refuse_operation(
                operation=operation,
                request={
                    "experiment": self._experiment.name,
                    "design": design.mechanism,
                    "cluster": cluster,
                    "metrics": tuple(m.name for m in unsupported),
                    "metric_types": tuple(m.type for m in unsupported),
                },
                offered=tuple(m.name for m in self._metrics if m.type not in ("ratio", "quantile")),
                route=(
                    "remove the ratio and quantile metrics from this clustered "
                    "encouragement experiment; the LATE first stage reads cluster sizes "
                    "from the denominator family, and LATE's Wald numerator is undefined "
                    "for a ratio metric"
                ),
            )

    def compliance_dates(self) -> Sequence[object]:
        """Enrollment spine before outcome missingness or completion filters."""
        self._validate_mixed_assignments()
        design = cast(Encouragement, self._context.design)
        uptake_fs, _ = _find_fact_source(self._defs, design.uptake.fact)
        table = self._get_fact_table(uptake_fs)
        uptake = self._uptake_source_events(table, design.uptake.fact)
        exposures = self._get_exposures()
        observed = observed_outcome_cohort(
            exposures, exposures.first_exposure_ts, self._site_observation_cutoff()
        )
        horizon = compliance_event_horizon(observed, uptake, self._experiment)
        spine = panel_spine(observed, self._experiment, end_date=horizon)
        evidence = self._session.source_snapshot_evidence
        if evidence is not None:
            # Uptake after the cutoff is unobserved even when the experiment declares a horizon;
            # panel_spine ignores end_date for declared horizons, so cap the built spine.
            snapshot_edge, _ = _effective_snapshot_edge(
                evidence.observation_cutoff_ts,
                evidence.complete_through_by_feed.get(uptake_fs.name),
                self._experiment.day_boundary_offset,
                self._experiment.observation_horizon_day,
            )
            spine = spine.filter(spine.ds <= ibis.literal(snapshot_edge))
        days = spine.filter(spine.ds.notnull()).select("ds").distinct().order_by("ds")
        return [row["ds"] for row in self._session.fetch_arrow(days).to_pylist()]

    def triggered_compliance_dates(self) -> Sequence[object]:
        """Dense trigger-entry history through the observed uptake horizon."""
        self._validate_trigger_capability(operation="compliance_dates")
        design = cast(Encouragement, self._context.design)
        trigger_exposures = self._get_trigger_population(operation="compliance_dates")
        trigger_days = (
            trigger_exposures.mutate(
                ds=_local_date(trigger_exposures.first_trigger_ts, self._experiment)
            )
            .filter(trigger_exposures.first_trigger_ts.notnull())
            .select("ds")
            .distinct()
        )
        trigger_bounds = (
            ibis.literal(1)
            .name("_one")
            .as_table()
            .select(
                first=trigger_days.ds.min(),
                last=trigger_days.ds.max(),
            )
        )
        bounds = self._session.fetch_arrow(trigger_bounds).to_pylist()[0]
        if bounds["first"] is None:
            return []
        assignment_exposures = self._get_exposures()
        uptake_fs, _ = _find_fact_source(self._defs, design.uptake.fact)
        uptake_table = self._get_fact_table(uptake_fs)
        uptake_events = self._uptake_source_events(uptake_table, design.uptake.fact)
        horizon = compliance_event_horizon(assignment_exposures, uptake_events, self._experiment)
        horizon_table = ibis.literal(1).name("_one").as_table().select(edge=horizon)
        horizon_day = self._session.fetch_arrow(horizon_table).to_pylist()[0]["edge"]
        snapshot_edge = None
        evidence = self._session.source_snapshot_evidence
        if evidence is not None:
            snapshot_edge, _ = _effective_snapshot_edge(
                evidence.observation_cutoff_ts,
                evidence.complete_through_by_feed.get(uptake_fs.name),
                self._experiment.day_boundary_offset,
                self._experiment.observation_horizon_day,
            )
            horizon_day = snapshot_edge if horizon_day is None else min(horizon_day, snapshot_edge)
        last = max(bounds["last"], horizon_day) if horizon_day is not None else bounds["last"]
        if snapshot_edge is not None:
            last = min(last, snapshot_edge)
        return [
            bounds["first"] + dt.timedelta(days=offset)
            for offset in range((last - bounds["first"]).days + 1)
        ]

    def dashboard_group_data(
        self,
        *,
        metrics: Sequence[Metric],
        checkpoints: Mapping[str, SequentialCheckpoint] | None = None,
        population: Literal["assigned", "triggered"] = "assigned",
    ) -> tuple[DashboardGroupData, ...]:
        """Read group aggregates, or decode the displayed retained checkpoints."""
        if checkpoints is not None:
            return _retained_dashboard_groups(
                metrics, checkpoints, self.sequential_snapshot().chain(population)
            )
        rows: list[DashboardGroupData] = []

        self._validate_mixed_assignments()
        with self._reduction_batch():
            exposures = (
                self._get_trigger_population(operation="dashboard_group_data")
                if population == "triggered"
                else self._get_exposures()
            )
            batched = self._moments_batch(
                tuple(MomentsRequest(metric, population=population) for metric in metrics),
                display=True,
            )
            for metric, batch_rows in zip(metrics, batched, strict=True):
                if batch_rows is not None:
                    rows.extend(
                        _observed_dashboard_group(
                            metric, record, outcome_band(metric), population=population
                        )
                        for record in batch_rows
                    )
                    continue
                _panel, spine, stats, _events, den_events, _facts, _value, data_as_of = (
                    self._build_panel_for_metric(exposures, metric, population=population)
                )
                den_stats = (
                    post_exposure_stats(
                        den_events,
                        exposures,
                        source_key=f"{metric.name}:den",
                        experiment=self._experiment,
                    )
                    if den_events is not None
                    else None
                )
                raw_totals = unit_totals(
                    spine,
                    stats,
                    metric,
                    self._experiment,
                    den_stats=den_stats,
                    data_as_of=data_as_of,
                    warn_on_censoring=False,
                )
                dense = _dense_unit_days(spine, stats)
                has_observed_day, window_complete, observation_end = _observable_window_flags(
                    dense, metric, self._experiment, data_as_of
                )
                if self._experiment.observation_horizon is None:
                    observation_end = (
                        dense.ds.max()
                        .as_scalar()
                        .notnull()
                        .ifelse(observation_end, ibis.null().cast("date"))
                    )
                flagged = dense.mutate(
                    _has_observed_day=has_observed_day,
                    _window_complete=window_complete,
                    _observation_end=observation_end,
                )
                enrolled = exposures.group_by("group_id").aggregate(
                    enrolled=exposures.unit_id.nunique()
                )
                observed = flagged.group_by("group_id").aggregate(
                    observed_units=flagged.unit_id.nunique(),
                    no_observed=flagged.unit_id.nunique(where=~flagged._has_observed_day),
                    not_mature=flagged.unit_id.nunique(
                        where=flagged._has_observed_day & ~flagged._window_complete
                    ),
                    observation_end=flagged._observation_end.max(),
                )
                accounting = _enrolled_accounting(enrolled, observed, ["group_id"])
                eligible_days = flagged.semi_join(raw_totals.select("unit_id"), "unit_id")
                event_dense = window_bound_stats(eligible_days, metric)
                if isinstance(metric, RetentionMetric):
                    event_dense = event_dense.filter(
                        event_dense.ds
                        >= event_dense.first_exposure_date + ibis.interval(days=metric.band[0])
                    )
                event_counts = event_dense.group_by("group_id").aggregate(
                    event_count=event_dense.n_events.sum()
                )
                # Normalize descriptive moments so finite means survive overflowing totals.
                # Raw unit values still supply the quantile and eligibility.
                group_window = ibis.window(group_by=["group_id"])
                value_columns = ("y", "y_den") if isinstance(metric, RatioMetric) else ("y",)
                scales = {
                    f"scale_{name}": raw_totals[name].abs().max().over(group_window)
                    for name in value_columns
                }
                scaled = raw_totals.mutate(**scales)
                normalized = scaled.mutate(
                    **{
                        name: scaled[name]
                        / (scaled[f"scale_{name}"] > 0).ifelse(scaled[f"scale_{name}"], 1.0)
                        for name in value_columns
                    }
                )
                scale_rows = scaled.group_by("group_id").aggregate(
                    **{name: scaled[name].max() for name in scales}
                )
                aggregates = group_summary(normalized).left_join(
                    scale_rows, "group_id", rname="{name}_scale"
                )
                if isinstance(metric, QuantileMetric):
                    quantiles = _dashboard_quantiles(raw_totals, metric.quantile)
                    aggregates = aggregates.left_join(quantiles, "group_id")
                result = accounting.left_join(
                    aggregates, "group_id", rname="{name}_summary"
                ).left_join(event_counts, "group_id", rname="{name}_events")
                window = outcome_band(metric)
                # One row per group with an enrolled unit, and the counts read only
                # enrolled units' rows: a result without rows has nothing to refuse.
                counts = self._null_value_counts((OutcomeRows(metric, exposures),))
                for record in self._checked_rows(result, counts):
                    rows.append(
                        _observed_dashboard_group(metric, record, window, population=population)
                    )
        return tuple(rows)

    def compliance_summary(
        self,
        design: Encouragement,
        *,
        as_of: object | None = None,
        completed_windows_only: bool = False,
        population: Literal["assigned", "triggered"] = "assigned",
    ) -> ComplianceSummary:
        """Design-level uptake sufficient state off the warehouse's own
        declared uptake fact -- independent of any outcome metric's
        maturity gate, missingness, or declaration order.

        Resolves the uptake fact directly (not through :meth:`_resolve_uptake`,
        whose CUPED/ratio guards are scoped to this source's whole declared
        metric set and would spuriously fire on a metric unrelated to
        compliance). Reuses
        :func:`~increment.query.builders._attach_uptake_flag`'s
        metric-independent uptake-window attachment and
        :func:`~increment.query.builders.group_summary`'s cluster bivariate
        collapse -- the same primitives a clustered metric's own
        compliance-relevant ``x`` family already goes through.
        """
        if completed_windows_only:
            from increment._evidence_types import validate_compliance_completion

            validate_compliance_completion(design, as_of=as_of)
        if design != self._context.design:
            expected = self._context.design
            _refuse(
                _NATIVE_COMPLIANCE_DESIGN_MISMATCH,
                expected=None if expected is None else expected.model_dump(mode="json"),
                received=design.model_dump(mode="json"),
            )
        if population == "triggered":
            self._validate_trigger_capability(operation="compliance_summary")
        self._validate_mixed_assignments()
        cluster = self._context.cluster
        uptake_fs, _uptake_fact = _find_fact_source(self._defs, design.uptake.fact)
        uptake_fact_tbl = self._get_fact_table(uptake_fs)
        uptake_events = self._uptake_source_events(uptake_fact_tbl, design.uptake.fact)
        window_days = design.uptake.window_days
        triggered = population == "triggered"
        exposures = (
            self._get_trigger_population(operation="compliance_summary")
            if triggered
            else self._get_exposures()
        )
        if cluster is not None:
            self._validate_cluster_labels(exposures, cluster)
        if as_of is not None:
            membership_anchor = (
                exposures.first_trigger_ts if triggered else exposures.first_exposure_ts
            )
            exposures = exposures.filter(
                _local_date(membership_anchor, self._experiment) <= ibis.literal(as_of)
            )
            uptake_events = uptake_events.filter(
                _local_date(uptake_events.ts, self._experiment) <= ibis.literal(as_of)
            )
        # The compliance cohort is the population the cutoff observed: a unit anchored after
        # the cutoff must not count as a non-uptaker. The summary names the cutoff only when
        # it removed an enrolled unit; otherwise the cohort is the full enrollment.
        anchor = exposures.first_trigger_ts if triggered else exposures.first_exposure_ts
        cutoff = self._site_observation_cutoff()
        removed_units = units_after_cutoff(exposures, anchor, cutoff)
        cutoff_removed_units = (
            removed_units is not None
            and self._session.fetch_arrow(removed_units.limit(1)).num_rows > 0
        )
        exposures = observed_outcome_cohort(exposures, anchor, cutoff)
        uptake_exposures = exposures
        if triggered:
            uptake_exposures = self._get_exposures().semi_join(
                exposures.select("unit_id").distinct(), "unit_id"
            )
        if completed_windows_only:
            uptake_exposures = uptake_exposures.filter(
                _local_date(uptake_exposures.first_exposure_ts, self._experiment)
                + ibis.interval(days=window_days)
                <= ibis.literal(as_of)
            )
            certified_edge = self._uptake_certified_edge(design.uptake.fact)
            if certified_edge is not None:
                certified_edge_exclusive = (
                    dt.datetime.combine(certified_edge + dt.timedelta(days=1), dt.time())
                    - self._experiment.day_boundary_offset
                ).replace(tzinfo=dt.UTC)
                uptake_exposures = uptake_exposures.filter(
                    uptake_exposures.first_exposure_ts
                    <= _utc_timestamp_literal(
                        uptake_exposures.first_exposure_ts,
                        certified_edge_exclusive - dt.timedelta(days=cast(int, window_days)),
                    )
                )
            exposures = exposures.semi_join(
                uptake_exposures.select("unit_id").distinct(), "unit_id"
            )
        totals = _attach_uptake_flag(exposures, uptake_exposures, uptake_events, window_days)
        totals = totals.mutate(y=totals.d, metric=ibis.literal("uptake"))
        base_rows = self._session.fetch_arrow(
            totals.group_by("group_id").agg(
                n_units=totals.count(),
                uptake_total=totals.d.sum(),
            )
        ).to_pylist()
        rows: dict[str, dict[str, Any]] = {
            str(r["group_id"]): {
                "group_id": str(r["group_id"]),
                "n_units": int(r["n_units"]),
                "uptake_total": float(r["uptake_total"]),
            }
            for r in base_rows
        }
        if cluster is not None:
            cluster_rows = self._session.fetch_arrow(
                group_summary(totals, cluster=cluster, uptake=True)
            ).to_pylist()
            for r in cluster_rows:
                group_id = str(r["group_id"])
                rows[group_id].update(
                    {
                        name: int(r[field]) if name == "n_clusters" else float(r[field])
                        for name, field in COMPLIANCE_ARM_FROM_CLUSTER_ROW.items()
                    }
                )
        return ComplianceSummary(
            study_id=self._experiment_name,
            control_group=str(design.control_group),
            cohort=design.uptake.fact,
            window_days=design.uptake.window_days,
            one_sided=design.one_sided,
            cluster=cluster,
            as_of=as_of,
            arms=tuple(ComplianceArm(**row) for row in rows.values()),
            observation_cutoff=cutoff if cutoff_removed_units else None,
        )

    def _preflight_breakout(self, breakout: Breakout, *, operation: str) -> FactSource:
        """Resolve and validate one breakout without touching warehouse state.

        A request is declared only when both its property and resolved
        ``FactSource`` identity match an experiment breakout. Inferred and
        explicit source forms therefore share the same declaration check.
        """
        property_name = getattr(breakout, "property", None)
        requested_source = getattr(breakout, "source", None)
        declared = tuple(b for b in self._experiment.breakouts if b.property == property_name)
        if not declared:
            from increment._evidence_refusals import refuse_breakout

            refuse_breakout(
                self,
                () if property_name is None else (property_name,),
                tuple(sorted({b.property for b in self._experiment.breakouts})),
                route="declare the breakout on the experiment or request a declared property",
            )

        declared_sources = {
            _resolve_breakout_fact_source(self._defs, self._experiment, item).name
            for item in declared
        }
        try:
            resolved = _resolve_breakout_fact_source(self._defs, self._experiment, breakout)
        except ValueError:
            if requested_source is not None:
                from increment._evidence_refusals import refuse_breakout

                refuse_breakout(
                    self,
                    () if property_name is None else (property_name,),
                    tuple(sorted(declared_sources)),
                    route="request the breakout with one of its declared sources",
                )
            raise
        if resolved.name not in declared_sources:
            from increment._evidence_refusals import refuse_breakout

            refuse_breakout(
                self,
                () if property_name is None else (property_name,),
                tuple(sorted(declared_sources)),
                route="request the breakout with one of its declared sources",
            )
        return resolved

    def _preflight_day_request(
        self,
        metrics: Sequence[Metric],
        *,
        dimension: str | None,
        include_covariate: bool,
        operation: str,
        require_uptake: bool = False,
    ) -> None:
        """Reject unsupported day evidence before any panel is built."""
        if dimension is not None:
            declared = sorted({b.property for b in self._experiment.breakouts})
            if dimension not in declared:
                from increment._evidence_refusals import refuse_breakout

                refuse_breakout(
                    self,
                    (dimension,),
                    tuple(declared),
                    route="declare the breakout on the experiment or request a declared property",
                )
        if include_covariate:
            _refuse_missing_pre_period(self._experiment, metrics, operation=operation)
        cluster = self._experiment.cluster
        if cluster is not None:
            # Clustered day-axis evidence is unsupported.  Keep the
            # encouragement-specific compatibility refusals local and pure so
            # an unsupported request never resolves the uptake fact first.
            from increment.semantics.design import Encouragement as _Encouragement

            design = self._context.design
            if isinstance(design, _Encouragement):
                self._refuse_clustered_encouragement(design, cluster, operation=operation)
            _refuse_operation(
                operation=operation,
                request={
                    "experiment": self._experiment.name,
                    "cluster": cluster,
                    "metrics": tuple(metric.name for metric in metrics),
                    "dimension": dimension,
                },
                offered=("total",),
                route="request total-grain readouts; cluster-robust inference is total-grain only",
            )
        if require_uptake:
            self._resolve_uptake(None, operation=operation)

    def _refuse_observational_quantile(self, metric: Metric) -> None:
        """An observational design has no quantile estimator on any ingress path."""
        if metric.type == "quantile" and getattr(self._context.design, "mechanism", None) == (
            "observational"
        ):
            refuse_observational_quantile(metric)

    def _refuse_quantile_metrics(self, effective: Sequence[Metric], *, operation: str) -> None:
        """A quantile has no moments representation: there is no summary
        SQL to introspect and nothing an exported moments cube could carry.
        """
        non_additive = [m.name for m in effective if m.type == "quantile"]
        if operation == "moments":
            for metric in effective:
                self._refuse_observational_quantile(metric)
        if non_additive:
            _refuse_operation(
                operation=operation,
                request={"metrics": tuple(non_additive), "metric_type": "quantile"},
                offered=tuple(m.name for m in effective if m.type != "quantile"),
                route=(
                    "estimate quantiles with run(), which reads retained per-unit rows; "
                    "a quantile has no moments representation"
                ),
            )

    def _refuse_percentile_winsorized(self, metrics: Sequence[Metric], operation: str) -> None:
        """Percentile winsorization needs an executed quantile, which the
        totals-grain breakout/factor summary paths never compute."""
        for metric in metrics:
            config = _percentile_winsorization(metric)
            if config is not None:
                _refuse_operation(
                    operation=operation,
                    request=winsorization_request_payload((metric,)),
                    offered=tuple(m.name for m in metrics if _percentile_winsorization(m) is None),
                    route=(
                        "use fixed-value winsorization (lower_value/upper_value); breakout "
                        "and factor summaries never compute an executed quantile"
                    ),
                )

    def _refuse_declared_trigger(self, operation: str) -> None:
        """Reject views that cannot preserve the declared population."""
        trigger = self._experiment.trigger
        if trigger is not None:
            _refuse_operation(
                operation=operation,
                request={"experiment": self._experiment.name, "trigger": trigger},
                offered=("assigned",),
                route=(
                    "use run() for the triggered readout, or analyze an experiment with no "
                    "declared trigger"
                ),
            )

    def _panel_sql_for_metrics(
        self,
        breakouts: list[Breakout] | None = None,
        selected: Sequence[Metric] | None = None,
        population: Literal["assigned", "triggered"] = "assigned",
    ) -> dict[str, str]:
        """Per-metric panel SQL, keyed by metric name, plus one dimensioned
        entry per requested breakout, keyed
        ``f"{metric.name}:{breakout.property}:{source_name}"`` (qualified by
        source name so two breakouts sharing a property but resolving to
        different sources don't collide).

        *selected*, when given, narrows the metric set this call builds
        for; ``None`` (default) uses ``self._metrics`` (every declared
        metric).
        """
        effective = self._metrics if selected is None else list(selected)
        self._refuse_quantile_metrics(effective, operation="panel_sql")
        if not effective:
            return {}
        exposures = (
            self._get_trigger_population(operation="panel_sql")
            if population == "triggered"
            else self._get_exposures()
        )
        breakout_props = self._resolve_breakout_props(breakouts or [], exposures)
        # Uptake fact (Encouragement only): unused here, but resolving it also
        # runs the cluster+CUPED/ratio-quantile refusal gate every stage shares.
        self._resolve_uptake(self._experiment.cluster, operation="panel_sql")
        self._check_null_counts(
            self._null_value_counts(
                panels=tuple(PanelRows(metric, exposures) for metric in effective)
            )
        )
        sql_results: dict[str, str] = {}
        for metric in effective:
            panel, *_rest = self._build_panel_for_metric(exposures, metric, population)
            sql_results[metric.name] = ibis_to_sql(panel, dialect=self._backend or self._con.name)
            for breakout, fs, properties_table in breakout_props:
                dim_panel = join_breakout_dimension(panel, properties_table, [breakout.property])
                key = f"{metric.name}:{breakout.property}:{fs.name}"
                sql_results[key] = ibis_to_sql(dim_panel, dialect=self._backend or self._con.name)
        return sql_results

    def _summary_sql_for_metrics(
        self,
        breakouts: list[Breakout] | None = None,
        selected: Sequence[Metric] | None = None,
        population: Literal["assigned", "triggered"] = "assigned",
    ) -> dict[str, str]:
        """Per-metric ``group_summary`` SQL, keyed by metric name, plus one
        dimensioned entry per requested breakout (same keying as
        `_panel_sql_for_metrics`).

        *selected* narrows the metric set the same way as
        `_panel_sql_for_metrics`.
        """
        effective = self._metrics if selected is None else list(selected)
        self._refuse_quantile_metrics(effective, operation="summary_sql")
        if not effective:
            return {}
        exposures = (
            self._get_trigger_population(operation="summary_sql")
            if population == "triggered"
            else self._get_exposures()
        )
        cluster = self._experiment.cluster
        breakout_props = self._resolve_breakout_props(breakouts or [], exposures)
        uptake_events, uptake_window_days = self._resolve_uptake(cluster, operation="summary_sql")
        self._check_null_counts(
            self._null_value_counts(
                tuple(OutcomeRows(metric, exposures) for metric in effective),
                pre_period=tuple(
                    PrePeriodRows(covariate_ref(metric), exposures) for metric in effective
                ),
            )
        )
        sql_results: dict[str, str] = {}
        for metric in effective:
            stages = SummarySqlStages()
            stages.mark("enrolled_units", exposures)
            panel, spine, stats, _events, den_events, fact_tbl, value_col, data_as_of = (
                self._build_panel_for_metric(exposures, metric, population, use_cache=False)
            )
            stages.mark("outcome_events", _events)
            stages.mark("outcome_day_stats", stats)
            summary, _pre_stats, _den_stats, _totals = self._build_metric_summary(
                metric,
                exposures,
                spine,
                stats,
                den_events,
                fact_tbl,
                value_col,
                data_as_of,
                cluster=cluster,
                uptake_events=uptake_events,
                uptake_window_days=uptake_window_days,
                warn_on_censoring=False,
                _sql_stages=stages,
            )
            sql_results[metric.name] = stages.to_sql(
                summary, dialect=self._backend or self._con.name
            )
            for breakout, fs, properties_table in breakout_props:
                summary_by, _pre_stats_by, _den_stats_by, _totals_by = self._build_metric_summary(
                    metric,
                    exposures,
                    spine,
                    stats,
                    den_events,
                    fact_tbl,
                    value_col,
                    data_as_of,
                    cluster=None,
                    uptake_events=uptake_events,
                    uptake_window_days=uptake_window_days,
                    warn_on_censoring=False,
                    by=[breakout.property],
                    properties_table=properties_table,
                    _sql_stages=stages,
                )
                key = f"{metric.name}:{breakout.property}:{fs.name}"
                sql_results[key] = stages.to_sql(
                    summary_by, dialect=self._backend or self._con.name
                )
        return sql_results

    def _component_batch_key(self, request: MomentsRequest) -> tuple[Any, ...] | None:
        """Admit additive component evidence without changing unsupported requests."""
        metric = request.metric
        if (
            request.by
            or request.include_covariate
            or self._experiment.cluster is not None
            or isinstance(self.context.design, Encouragement)
            or getattr(metric, "winsorization", None) is not None
            or metric.type not in ("conversion", "mean", "ratio")
            or (request.method is not None and request.method.variance_reduction != "none")
        ):
            return None
        if request.grain == "total" and not any(
            config.metric.name == metric.name for config in self.context.configs
        ):
            overlay_configs((metric,), self.context.configs, methods=None, prior=None)
        refs = (
            (metric.numerator, metric.denominator) if isinstance(metric, RatioMetric) else (metric,)
        )
        keys = []
        for ref in refs:
            if getattr(ref, "aggregation", "count") not in ("sum", "count"):
                return None
            source, fact = _find_fact_source(self._defs, ref.fact)
            if (
                _resolve_value_column(source, fact) is None
                and getattr(ref, "aggregation", "count") != "count"
            ):
                return None
            keys.append(
                (
                    source.name,
                    tuple(
                        sorted(
                            (flt.property, flt.op, tuple(map(repr, flt.values)))
                            for flt in ref.filters
                        )
                    ),
                    fact.missing,
                )
            )
        if any(key != keys[0] for key in keys):
            return None
        return (
            *keys[0],
            request.population,
            request.grain,
            request.completed_windows_only,
            repr(request.experiment),
            self._site_observation_cutoff(),
        )

    @staticmethod
    def _metric_horizon_streams(metric: Metric) -> frozenset[tuple[Any, ...]]:
        return frozenset(
            (
                ref.fact,
                tuple(
                    sorted(
                        (flt.property, flt.op, tuple(map(repr, flt.values))) for flt in ref.filters
                    )
                ),
            )
            for ref in fact_refs(metric)
        )

    def _moments_batch(
        self,
        requests: Sequence[MomentsRequest],
        *,
        display: bool = False,
        day_source: bool = False,
        horizon_metrics: Sequence[Metric] | None = None,
    ) -> tuple[tuple[Mapping[str, Any], ...] | None, ...]:
        """Acquire compatible requests from one component and one shared unit reduction."""
        groups: dict[tuple[Any, ...], list[int]] = {}
        answers: list[tuple[Mapping[str, Any], ...] | None] = [None] * len(requests)
        common_horizon = frozenset(
            stream
            for metric in dict.fromkeys((*self._horizon_metrics, *(horizon_metrics or ())))
            for stream in self._metric_horizon_streams(metric)
        )
        for index, request in enumerate(requests):
            if request.population == "triggered" and request.grain != "total" and not day_source:
                continue
            key = self._component_batch_key(request)
            if key is not None:
                key = (*key, common_horizon | self._metric_horizon_streams(request.metric))
                groups.setdefault(key, []).append(index)
        for indices in groups.values():
            if len(indices) < 2:
                continue
            selected = [requests[index] for index in indices]
            component_names: list[str] = []
            try:
                group_rows = self._component_batch_rows(
                    selected,
                    display=display,
                    horizon_metrics=horizon_metrics,
                    component_names=component_names,
                )
            except CodedError as error:
                if error.code != "query.session.snapshot.materialization_failed":
                    raise
                continue
            finally:
                for relation in tuple(self._session._materialized):
                    if relation.requested_name not in component_names:
                        continue
                    try:
                        self._session._drop_materialized_relation(relation)
                    except Exception:
                        continue
                    self._session._materialized.remove(relation)
            for index, rows in zip(indices, group_rows, strict=True):
                answers[index] = rows
        return tuple(answers)

    def _component_batch_values(
        self,
        requests: Sequence[MomentsRequest],
        horizon_metrics: Sequence[Metric] | None,
        component_names: list[str],
    ) -> tuple[Table, Table, list[int | None], list[tuple[int, ...]]]:
        """Build shared conditional component values before metric projections."""
        first = requests[0]
        metrics = [request.metric for request in requests]
        horizon_metrics = tuple(
            dict.fromkeys(
                (*(self._horizon_metrics if horizon_metrics is None else horizon_metrics), *metrics)
            )
        )
        components: list[tuple[str, str | None, FactNullPolicy, bool]] = []
        component_indices: dict[tuple[str, str | None, FactNullPolicy], int] = {}
        parts = []
        for metric in metrics:
            refs = (
                (metric.numerator, metric.denominator)
                if isinstance(metric, RatioMetric)
                else (metric,)
            )
            indices = []
            for ref in refs:
                source, fact = _find_fact_source(self._defs, ref.fact)
                key = (ref.fact, _resolve_value_column(source, fact), fact.missing)
                index = component_indices.setdefault(key, len(component_indices))
                value_required = (
                    getattr(ref, "type", None) != "conversion"
                    and getattr(ref, "aggregation", "count") != "count"
                )
                if index == len(components):
                    components.append((*key, value_required))
                elif value_required:
                    components[index] = (*key, True)
                indices.append(index)
            parts.append(tuple(indices))
        ref = metrics[0].numerator if isinstance(metrics[0], RatioMetric) else metrics[0]
        source, _ = _find_fact_source(self._defs, ref.fact)
        raw = self._get_fact_table(source)
        facts = raw
        for flt in ref.filters:
            facts = _apply_filter(facts, flt)
        self._validate_mixed_assignments()
        exposures = (
            self._get_trigger_population(operation="moments")
            if first.population == "triggered"
            else self._get_exposures()
        )
        anchors = exposures
        if first.population == "triggered":
            anchors = exposures.mutate(first_exposure_ts=exposures.first_trigger_ts)
        evidence = self._session.source_snapshot_evidence
        observed_cutoff = None if evidence is None else evidence.observation_cutoff_ts
        anchors = observed_outcome_cohort(anchors, anchors.first_exposure_ts, observed_cutoff)
        experiment = self._experiment
        horizon = self._union_event_horizon(horizon_metrics)
        pinned_end = None
        if evidence is not None:
            facts = facts.filter(
                facts.ts <= _utc_timestamp_literal(facts.ts, evidence.observation_cutoff_ts)
            )
            experiment = self._pinned_spine_experiment(metrics[0], evidence)
            pinned_end = experiment.observation_horizon_day
            if pinned_end is not None:
                horizon = (
                    ibis.literal(pinned_end)
                    if first.grain != "total"
                    else ibis.least(horizon, ibis.literal(pinned_end))
                )
        spine = panel_spine(anchors, experiment, end_date=cast(ir.Scalar, horizon))
        if first.grain != "total":
            spine = spine.filter(spine.ds.notnull())
        stats = component_day_stats(facts, anchors, self._experiment, components)
        joined = spine.left_join(stats, ["unit_id", "ds"], rname="{name}_stats")
        dense = joined.select(
            *(spine[column] for column in spine.columns),
            **{
                f"{name}_{index}": ibis.coalesce(joined[f"{name}_{index}"], 0)
                for index in range(len(components))
                for name in ("n_events", "sum_value")
            },
        )
        windows = list(dict.fromkeys(outcome_band(item)[1] for item in metrics))
        values = component_window_values(
            dense, windows, grain=first.grain, n_components=len(components)
        )
        for index, (fact, _, _, _) in enumerate(components):
            edge = ibis.literal(pinned_end) if pinned_end is not None else self._data_as_of(fact)
            values = values.cross_join(edge.name(f"__data_as_of_{index}").as_table())
        # Small selections stay in the statement's common relation; wider ones
        # amortize a TEMP relation across their projections and eligibility count.
        if len(requests) >= 5:
            name = self._session.temp_name(
                "component_values", str(len(self._session._materialized))
            )
            component_names.append(name)
            values = self._session.materialize_table(name, values, required=True)
        return values, exposures, windows, parts

    def _component_censoring(
        self,
        values: Table,
        metrics: Sequence[Metric],
        data_as_of: Sequence[ir.Scalar],
        parts: Sequence[tuple[int, ...]],
        exposures: Table,
    ) -> None:
        """Count maturity per request on the shared one-row-per-enrollee relation."""
        eligibility: dict[str, ir.Scalar] = {}
        observed_edges = [
            cast(
                ir.Scalar,
                values[f"__data_as_of_{indices[0]}"].max()
                if len(indices) == 1
                else ibis.least(*(values[f"__data_as_of_{index}"].max() for index in indices)),
            )
            for indices in parts
        ]
        for index, metric in enumerate(metrics):
            observed, complete, _ = _observable_window_flags(
                values, metric, self._experiment, data_as_of[index]
            )
            eligibility[f"kept_{index}"] = cast(
                ir.Scalar, ibis.coalesce(values.count(where=observed & complete), 0)
            )
        census = self._metrics_censoring_bookkeeping(metrics, exposures)(
            values.aggregate(
                [
                    values.count().name("enrolled"),
                    *(edge.name(f"_as_of_{index}") for index, edge in enumerate(observed_edges)),
                    *(value.name(name) for name, value in eligibility.items()),
                ]
            )
        )[0]
        for index, metric in enumerate(metrics):
            warn_censored_units(
                metric,
                self._experiment,
                census["enrolled"],
                census[f"kept_{index}"],
                census[f"_as_of_{index}"],
            )

    @staticmethod
    def _component_batch_day_summary(
        combined: Table, grain: Grain, metrics: Sequence[Metric]
    ) -> Table:
        daily_ratio_rows: bool | str = False
        if grain == "daily":
            ratio_requests = [
                index for index, metric in enumerate(metrics) if isinstance(metric, RatioMetric)
            ]
            if len(ratio_requests) == len(metrics):
                daily_ratio_rows = True
            elif ratio_requests:
                daily_ratio_rows = "__daily_ratio"
                combined = combined.mutate(__daily_ratio=combined["__request"].isin(ratio_requests))
        return emit_centered_moments(
            combined,
            DAY_GRAIN,
            keys=["ds", "experiment_id", "metric", "group_id", "__request"],
            columns={"y": "y", "den": "y_den"},
            _daily_ratio_rows=daily_ratio_rows,
        )

    def _component_batch_rows(
        self,
        requests: Sequence[MomentsRequest],
        *,
        display: bool = False,
        horizon_metrics: Sequence[Metric] | None = None,
        component_names: list[str],
    ) -> tuple[tuple[Mapping[str, Any], ...], ...]:
        first = requests[0]
        metrics = [request.metric for request in requests]
        values, exposures, windows, parts = self._component_batch_values(
            requests, horizon_metrics, component_names
        )
        edges = [
            cast(
                ir.Scalar,
                values[f"__data_as_of_{indices[0]}"].max().as_scalar()
                if len(indices) == 1
                else ibis.least(
                    *(values[f"__data_as_of_{index}"].max().as_scalar() for index in indices)
                ),
            )
            for indices in parts
        ]
        if first.grain == "total" and not display:
            self._component_censoring(values, metrics, edges, parts, exposures)
        long = []
        accounting_rows = []
        for index, request in enumerate(requests):
            item = request.metric
            data_as_of = edges[index]
            numerator_component = parts[index][0]
            window_index = windows.index(outcome_band(item)[1])
            counts = values[f"n_events_{numerator_component}_{window_index}"].cast("float64")
            summed = values[f"sum_value_{numerator_component}_{window_index}"]
            numerator = item.numerator if isinstance(item, RatioMetric) else item
            y = counts if getattr(numerator, "aggregation", None) == "count" else summed
            if item.type == "conversion":
                y = (counts > 0).cast("int32").cast("float64")
            denominator = ibis.null().cast("float64")
            if isinstance(item, RatioMetric):
                denominator_component = parts[index][1]
                denominator = values[
                    f"{'n_events' if item.denominator.aggregation == 'count' else 'sum_value'}_{denominator_component}_{window_index}"
                ].cast("float64")
            rows = values.mutate(
                metric=ibis.literal(item.name),
                __request=ibis.literal(index),
                y=y,
                y_den=denominator,
                x=ibis.null().cast("float64"),
                successes=y.cast("int64")
                if item.type == "conversion"
                else ibis.null().cast("int64"),
            )
            if display:
                observed, complete, edge = _observable_window_flags(
                    rows, item, self._experiment, data_as_of
                )
                if self._experiment.observation_horizon is None:
                    edge = (
                        rows.ds.max().as_scalar().notnull().ifelse(edge, ibis.null().cast("date"))
                    )
                accounting_rows.append(
                    rows.select(
                        "metric",
                        "__request",
                        "group_id",
                        "unit_id",
                        observed=observed,
                        complete=complete,
                        observation_end=edge,
                        event_count=counts,
                    )
                )
            if first.grain == "total":
                rows = _censor_to_observable_window(
                    rows, item, self._experiment, data_as_of, warn_on_censoring=False
                )
            elif first.grain == "daily":
                rows = window_bound_stats(rows, item)
            elif request.completed_windows_only:
                days = outcome_band(item)[1]
                if days is not None:
                    rows = rows.filter(
                        rows.ds >= rows.first_exposure_date + ibis.interval(days=days)
                    )
                    rows = _censor_to_observable_window(
                        rows, item, self._experiment, data_as_of, warn_on_censoring=False
                    )
            columns = [
                "experiment_id",
                "unit_id",
                "group_id",
                "metric",
                "__request",
                "y",
                "y_den",
                "x",
                "successes",
            ]
            if first.grain != "total":
                columns.insert(0, "ds")
            long.append(rows.select(*columns))
        combined = ibis.union(*long)
        if display:
            summary = _display_group_summary(combined, accounting_rows, metrics, exposures)
        elif first.grain == "total":
            summary = group_summary(combined, by=["__request"])
        else:
            summary = self._component_batch_day_summary(combined, first.grain, metrics)
        null_counts = self._null_value_counts(
            tuple(OutcomeRows(item, exposures) for item in metrics)
        )
        result: list[list[Mapping[str, Any]]] = [[] for _ in requests]
        for row in self._checked_rows(summary, null_counts):
            result[int(row.pop("__request"))].append(row)
        return tuple(tuple(rows) for rows in result)

    def _moments_for_metrics(
        self,
        methods: list[Any] | None = None,
        selected: Sequence[Metric] | None = None,
        prior: Any | None = None,
        population: Literal["assigned", "triggered"] = "assigned",
        # Internal flag controlling whether CUPED narrowing is applied.
        narrow_cuped: bool = False,  # noqa: FBT001, FBT002
        include_covariate: bool = True,  # noqa: FBT001, FBT002
    ) -> pa.Table:
        """Every selected metric's ``group_summary`` moments, unioned into
        one arrow table -- the shared substrate ``export()``/``moments()``/
        ``DefinitionsMomentSource.moments_source()`` all serve from.

        Compatible additive metrics share component windows and a centered
        group reduction; other evidence retains its independent source route.

        *methods*/*prior* are opaque here (typed loosely to keep this
        module's own imports SQL/query-only, never reaching into the
        estimator layer): forwarded verbatim to
        `_analysis_config.resolve_configs`, which types and interprets
        them, and never inspected in this module.

        *narrow_cuped* (default ``False``) narrows "want cuped" to only
        the metrics whose resolved *methods* request it, instead of the
        unconditional default (an exported moments cube must carry the
        covariate whenever ``n_pre_periods>0`` allows it). Set only by
        ``DefinitionsMomentSource.moments_source``, whose cube is consumed immediately by
        the same call that resolved *methods*.
        ``include_covariate=False`` excludes pre-period moments even when available.
        """
        # Import lazily because pyarrow is provided by live ibis connections.
        import pyarrow as pa

        effective = self._metrics if selected is None else list(selected)
        self._refuse_quantile_metrics(effective, operation="moments")
        if not effective:
            return pa.table({})
        configs = overlay_configs(
            effective,
            self._context.configs,
            methods=methods,
            prior=prior,
        )
        if population == "triggered":
            self._validate_trigger_capability(operation="moments")
        if not self._reduction_batch_depth:
            self._note_reduction()
        # Build exposure events once (shared across all metrics)
        exposures = (
            self._get_trigger_population(operation="moments")
            if population == "triggered"
            else self._get_exposures()
        )

        cluster = self._experiment.cluster
        if cluster is not None:
            self._validate_cluster_labels(exposures, cluster)

        # Uptake fact (Encouragement only): resolved once and shared like
        # `exposures`; the cluster+CUPED/ratio-quantile refusals live in _resolve_uptake.
        uptake_events, uptake_window_days = self._resolve_uptake(cluster, operation="moments")

        tables: list[pa.Table] = []
        batched = self._moments_batch(
            tuple(
                MomentsRequest(
                    metric,
                    population=population,
                    include_covariate=include_covariate
                    and (
                        self._experiment.n_pre_periods > 0
                        or any(
                            method.variance_reduction == "cuped"
                            for method in effective_methods(config, design=self.context.design)
                        )
                    ),
                )
                for metric, config in zip(effective, configs, strict=True)
            )
        )
        batch_schema = None
        if any(rows is not None for rows in batched):
            schema_rows = exposures.select("experiment_id", "group_id").mutate(
                metric=ibis.literal(""),
                y=ibis.null().cast("float64"),
                x=ibis.null().cast("float64"),
                y_den=ibis.null().cast("float64"),
            )
            batch_schema = group_summary(schema_rows).schema().to_pyarrow()
        for metric, config, batch_rows in zip(effective, configs, batched, strict=True):
            if batch_rows is not None:
                tables.append(pa.Table.from_pylist(list(batch_rows), schema=batch_schema))
                continue
            panel, spine, stats, _events, den_events, fact_tbl, value_col, data_as_of = (
                self._build_panel_for_metric(exposures, metric, population)
            )
            families = {
                method_key(method): method
                for method in effective_methods(config, design=self.context.design)
                if method.variance_reduction == "cuped"
            }
            family = next(iter(families.values())) if len(families) == 1 else None
            covariate = (
                next(iter(family.covariates or ()), None)
                if include_covariate and family is not None
                else None
            )
            pre_stats_override = (
                self._bound_scalar_covariate_pre_stats(covariate, exposures, metric)
                if covariate is not None
                else None
            )
            # Several scalar families cannot share one cube's x columns: the cube then
            # carries outcome moments only, and each family is acquired by its own request.
            want_cuped = (
                include_covariate
                and len(families) <= 1
                and (family is not None if narrow_cuped else True)
            )
            summary, _pre_stats, _den_stats, _totals = self._build_metric_summary(
                metric,
                exposures,
                spine,
                stats,
                den_events,
                fact_tbl,
                value_col,
                data_as_of,
                cluster=cluster,
                uptake_events=uptake_events,
                uptake_window_days=uptake_window_days,
                warn_on_censoring=True,
                want_cuped=want_cuped,
                pre_stats_override=pre_stats_override,
                covariate_missing=covariate.missing if covariate is not None else None,
                covariate_rows=self._declared_covariate_rows(covariate, metric, exposures),
            )
            tables.append(self._session.fetch_arrow(summary))

        return pa.concat_tables(tables, promote_options="default") if tables else pa.table({})

    def _windowed_metric_sum(
        self,
        fact_tbl: Table,
        metric: Metric,
        value_col: str | None,
        part: Literal["numerator", "denominator"],
    ) -> Table:
        """One ratio part's whole-site windowed sum over *fact_tbl*.

        Delegates to ``builders._windowed_fact_sum`` -- shared with
        ``site_volume`` -- because ``_site_volume_row`` needs two
        independently-resolved fact tables rather than one shared table.
        A missing-rows sum is a typed 0.0, never SQL NULL, matching
        ``site_volume``'s convention, so an empty window cannot reach
        ``sitewide_evidence``'s ``float(row["y"])`` as NULL.
        """
        ref = getattr(metric, part) if isinstance(metric, RatioMetric) else metric
        return _windowed_fact_sum(
            fact_tbl,
            metric,
            self._experiment,
            value_column=value_col,
            part=part,
            observation_cutoff=self._site_observation_cutoff(),
            null_policy=fact_null_policy(self._defs, ref.fact),
        )

    def _site_observation_cutoff(self) -> dt.datetime | None:
        """The pinned snapshot's cutoff, which arm moments also respect."""
        evidence = self._session.source_snapshot_evidence
        return None if evidence is None else evidence.observation_cutoff_ts

    def _site_volume_row(self, metric: Metric) -> dict[str, Any]:
        """Whole-site ``{"metric", "y", "y_den"}`` for *metric*.

        ``site_volume`` takes a single fact table and reuses it for both
        a ratio metric's numerator and denominator, correct only when
        the two share one physical fact source. A ratio metric's
        numerator and denominator may resolve to different fact
        sources, so this always resolves them independently via two
        ``_windowed_metric_sum`` calls; a non-ratio metric has only one
        fact table and calls ``site_volume`` directly. The first query
        also counts the NULL values among the whole-site rows.
        """
        counts = self._null_value_counts(site=(metric,))
        if isinstance(metric, RatioMetric):
            num_fs, num_fact_def = _find_fact_source(self._defs, metric.numerator.fact)
            num_fact_tbl = self._get_fact_table(num_fs)
            num_value_col = _resolve_value_column(num_fs, num_fact_def)
            den_fs, den_fact_def = _find_fact_source(self._defs, metric.denominator.fact)
            den_fact_tbl = self._get_fact_table(den_fs)
            den_value_col = _resolve_value_column(den_fs, den_fact_def)
            num_row = self._checked_row(
                self._windowed_metric_sum(num_fact_tbl, metric, num_value_col, "numerator"),
                counts,
            )
            den_row = self._session.fetch_arrow(
                self._windowed_metric_sum(den_fact_tbl, metric, den_value_col, "denominator")
            ).to_pylist()[0]
            return {"metric": metric.name, "y": num_row["y"], "y_den": den_row["y"]}
        fs, fact_def = _find_fact_source(self._defs, metric.fact)
        fact_tbl = self._get_fact_table(fs)
        value_col = _resolve_value_column(fs, fact_def)
        volume = site_volume(
            fact_tbl,
            metric,
            self._experiment,
            value_column=value_col,
            observation_cutoff=self._site_observation_cutoff(),
            null_policy=fact_def.missing,
        )
        return self._checked_row(volume, counts)

    def _checked_row(self, query: Table, counts: Mapping[str, NullValueCount]) -> dict[str, Any]:
        """Fetch the one row of the aggregate *query*, refusing a NULL value *counts* find."""
        return self._checked_rows(query, counts)[0]

    def _checked_rows(
        self, query: Table, counts: Mapping[str, NullValueCount]
    ) -> list[dict[str, Any]]:
        """Fetch *query* with *counts* projected onto each of its rows, refusing a NULL
        value they find. A result without rows reads the counts on their own and
        refuses all the same."""
        if counts:
            query = query.mutate(**{name: count.null_rows for name, count in counts.items()})
        rows = self._session.fetch_arrow(query).to_pylist()
        if rows:
            refuse_null_fact_values(counts, rows[0])
        else:
            self._check_null_counts(counts)
        for row in rows:
            for name in counts:
                del row[name]
        return rows

    def sitewide_evidence(
        self,
        metric: Metric,
        *,
        include_ratio: bool = False,
        population: Literal["assigned", "triggered"] = "assigned",
    ) -> SitewideEvidence:
        """Prepare calendar-window evidence for assigned or triggered units."""
        if isinstance(metric, RatioMetric) and not include_ratio:
            _refuse_operation(
                operation="sitewide_evidence",
                request={
                    "metric": metric.name,
                    "metric_type": metric.type,
                    "include_ratio": include_ratio,
                },
                offered={"include_ratio": True},
                route=(
                    "request the ratio reducer with include_ratio=True; the named "
                    "evidence carries one site total"
                ),
            )
        winsorization = getattr(metric, "winsorization", None)
        if winsorization is not None:
            _refuse_operation(
                operation="sitewide_evidence",
                request=winsorization_request_payload((metric,)),
                offered={"winsorization": None},
                route=(
                    "use the unwinsorized metric; whole-site outcomes cannot reuse the "
                    "per-unit transformed experiment metric"
                ),
            )
        if population == "triggered":
            self._validate_triggered_sitewide_metric(metric)
            self._validate_trigger_capability(operation="sitewide_evidence")
            self._validate_mixed_assignments()
        else:
            if (
                self._session.source_snapshot_evidence is not None
                and self._experiment.end_day is not None
            ):
                self._require_sitewide_outcome_completeness(metric, certified=False)
            self._note_reduction()
        exposures = self._get_exposures()
        if population == "triggered":
            members = self._get_trigger_population(operation="sitewide_evidence")
            exposures = exposures.join(members.select("unit_id"), "unit_id")
        cluster = self._experiment.cluster
        cluster_counts: dict[str, int] | None = None
        unit_counts: dict[str, int] | None = None
        if cluster is not None:
            self._validate_cluster_labels(exposures, cluster)
            count_rows = self._session.fetch_arrow(
                cluster_exposure_counts(exposures, self._experiment)
            ).to_pylist()
            cluster_counts = {str(r["group_id"]): int(r["n_clusters"]) for r in count_rows}
            unit_counts = {str(r["group_id"]): int(r["n_units"]) for r in count_rows}
        uptake_events, uptake_window_days = self._resolve_uptake(
            cluster, operation="sitewide_evidence"
        )
        original_experiment = self._experiment
        if self._experiment.end is not None:
            self._experiment = self._experiment.model_copy(
                update={"observation_end": self._experiment.end}
            )
        try:
            _panel, spine, stats, _events, den_events, fact_tbl, value_col, data_as_of = (
                self._build_panel_for_metric(exposures, metric, use_cache=False)
            )
            summary, _pre_stats, _den_stats, _totals = self._build_metric_summary(
                metric,
                exposures,
                spine,
                stats,
                den_events,
                fact_tbl,
                value_col,
                data_as_of,
                cluster=cluster,
                uptake_events=uptake_events,
                uptake_window_days=uptake_window_days,
                warn_on_censoring=True,
            )
        finally:
            self._experiment = original_experiment
        from increment.estimation.engine import _df_to_arms

        row = self._site_volume_row(metric)
        arm_stats = tuple(_df_to_arms(self._session.fetch_arrow(summary)))
        assigned_counts: dict[str, int] = {}
        all_exposures = self._get_exposures()
        count_rows = self._session.fetch_arrow(
            all_exposures.group_by("group_id").aggregate(n_units=all_exposures.unit_id.nunique())
        ).to_pylist()
        for count_row in count_rows:
            group_id = count_row["group_id"]
            if group_id is not None:
                assigned_counts[str(group_id)] = int(count_row["n_units"])
        population_counts: dict[str, int] = {}
        population_count_rows = self._session.fetch_arrow(
            exposures.group_by("group_id").aggregate(n_units=exposures.unit_id.nunique())
        ).to_pylist()
        for count_row in population_count_rows:
            group_id = count_row["group_id"]
            if group_id is not None:
                population_counts[str(group_id)] = int(count_row["n_units"])
        for group_id in assigned_counts:
            population_counts.setdefault(group_id, 0)
        snapshot = self._session.source_snapshot_evidence
        snapshot_id = None
        if snapshot is not None:
            from hashlib import sha256

            from increment._canonical import canonical_json_bytes

            snapshot_identity = {
                "observation_cutoff_ts": snapshot.observation_cutoff_ts.isoformat(),
                "complete_through_by_feed": {
                    feed: None if instant is None else instant.isoformat()
                    for feed, instant in sorted(snapshot.complete_through_by_feed.items())
                },
            }
            snapshot_id = "sha256:" + sha256(canonical_json_bytes(snapshot_identity)).hexdigest()
        return SitewideEvidence(
            metric=metric,
            site_total=float(row["y"]),
            arm_stats=arm_stats,
            control_group=self._experiment.control_group,
            cluster=cluster,
            site_total_denominator=(
                float(row["y_den"]) if isinstance(metric, RatioMetric) else None
            ),
            cluster_counts=cluster_counts,
            unit_counts=unit_counts,
            analysis_population=population,
            window=(
                None
                if self._experiment.end is None
                else (
                    self._experiment.start_day,
                    self._experiment.end_day or self._experiment.start_day,
                )
            ),
            membership_cutoff=(
                None
                if population == "assigned" or snapshot is None
                else snapshot.observation_cutoff_ts
            ),
            snapshot_id=snapshot_id,
            population_counts=population_counts,
            assigned_counts=assigned_counts,
        )

    def _day_axis_source(
        self,
        *,
        selected: Sequence[Metric] | None = None,
        population: Literal["assigned", "triggered"] = "assigned",
        _legacy_facade: bool = True,
    ) -> _DaySource:
        """This experiment's day-axis panels, served as a `MomentSource`."""
        if population == "triggered":
            self._validate_trigger_capability(operation="day_axis_source")
        if selected is None:
            context = self._context
        else:
            selected_metrics = tuple(selected)
            configs_by_name = {config.metric.name: config for config in self._context.configs}
            missing = [metric for metric in selected_metrics if metric.name not in configs_by_name]
            if missing:
                configs_by_name.update(
                    {
                        config.metric.name: config
                        for config in resolve_configs(
                            missing,
                            bindings=None,
                            specs=None,
                            methods=None,
                            prior=None,
                        )
                    }
                )
            procedures = {
                name: procedure
                for name, procedure in self._context.plan.procedures.items()
                if name in {metric.name for metric in selected_metrics}
            }
            if missing:
                from increment.plan import with_unassigned_procedures

                defaults = with_unassigned_procedures(self._context.plan, missing, design=None)
                procedures.update(
                    {metric.name: defaults.procedures[metric.name] for metric in missing}
                )
            context_plan = type(self._context.plan)(
                declared=self._context.plan.declared,
                alpha=self._context.plan.alpha,
                q=self._context.plan.q,
                path=self._context.plan.path,
                inference=self._context.plan.inference,
                procedures=procedures,
                view_policies=self._context.plan.view_policies,
            )
            context = replace(
                self._context,
                metrics=selected_metrics,
                configs=tuple(configs_by_name[metric.name] for metric in selected_metrics),
                plan=context_plan,
            )
        selected_metrics = tuple(self._metrics if selected is None else selected)
        horizon_metrics = list(self._horizon_metrics)
        for metric in selected_metrics:
            if metric not in horizon_metrics:
                horizon_metrics.append(metric)
        effective_horizon = tuple(horizon_metrics)

        def build_panel(exposures: Table, metric: Metric, horizon_metrics: tuple[Metric, ...]):
            return self._build_panel_for_metric(
                exposures,
                metric,
                population=population,
                horizon_metrics=horizon_metrics,
            )

        def build_asof_panel(
            exposures: Table,
            metric: Metric,
            horizon_metrics: tuple[Metric, ...],
            include_covariate: bool = False,  # noqa: FBT001, FBT002
            include_uptake_horizon: bool = False,  # noqa: FBT001, FBT002
        ):
            return self._build_asof_panels(
                exposures,
                metric,
                horizon_metrics=horizon_metrics,
                include_covariate=include_covariate,
                include_uptake_horizon=include_uptake_horizon,
                population=population,
            )

        exposures = (
            (lambda: self._get_trigger_population(operation="day_axis_source"))
            if population == "triggered"
            else self._get_exposures
        )
        return _DaySource(
            self._experiment,
            context,
            exposures,
            build_panel,
            build_asof_panel,
            breakouts=tuple(sorted({b.property for b in self._experiment.breakouts})),
            triggered_observation_edges=self.triggered_observation_edges,
            build_breakout_properties=self._build_breakout_properties_table,
            fetch_outcome=self._fetch_outcome,
            defs=self._defs,
            preflight_breakout=self._preflight_breakout,
            preflight_day_request=self._preflight_day_request,
            note_reduction=self._note_reduction,
            horizon_metrics=effective_horizon,
            population=population,
            legacy_facade=_legacy_facade,
            compliance_provider=self.compliance_summary,
            compliance_dates_provider=self.compliance_dates,
            validated_assignments=self._validated_assignments,
            batch_moments=partial(
                self._moments_batch, day_source=True, horizon_metrics=effective_horizon
            ),
        )

    def _breakout_moments_source(
        self,
        breakout: Breakout,
        *,
        metrics: Sequence[Metric],
        population: Literal["assigned", "triggered"] = "assigned",
        configs: Sequence[ResolvedMetricConfig] | None = None,
    ) -> BreakoutMomentsSource:
        """One declared `Breakout`'s totals-grain moments, served as a
        `MomentSource` scoped to exactly this breakout.

        Reuses the same ``pre_stats``/``den_stats`` construction
        ``breakout_summaries()`` performs per metric, so CUPED stays
        correct by construction. Builds only the totals-grain half
        ``breakout_summaries()`` also builds, skipping its day-axis half
        entirely since ``run_breakout`` never reads it.

        Passes ``cluster=None`` to ``_build_metric_summary``, matching
        ``breakout_summaries()``'s own totals-grain call; ``ratio_metrics=``
        still flows through underneath but stays inert at this grain, since
        ``group_summary`` only reads it under a declared ``cluster``. Under
        the declared uptake fact is joined at unit grain before this
        breakout-scoped reduction so its additive moments stay available.
        """
        from increment._analysis_config import validate_scalar_route

        configs = self._context.configs if configs is None else configs
        names = {metric.name for metric in metrics}
        validate_scalar_route(
            tuple(config for config in configs if config.metric.name in names),
            route="native.breakout_source",
            representation="breakout",
            design=self.context.design,
        )
        exposures = (
            self._get_trigger_population(operation="breakout_moments")
            if population == "triggered"
            else self._get_exposures()
        )
        breakout_source = _resolve_breakout_fact_source(self._defs, self._experiment, breakout)
        properties_table = self._build_breakout_properties_table(
            breakout_source,
            breakout.property,
            exposures,
        )
        by = [breakout.property]
        effective_horizon = list(self._horizon_metrics)
        for requested in metrics:
            if requested not in effective_horizon:
                effective_horizon.append(requested)
        effective_horizon = tuple(effective_horizon)
        uptake_events, uptake_window_days = self._resolve_uptake(
            self._experiment.cluster, operation="breakout_moments"
        )

        rows: list[dict[str, RowValue]] = []
        scalar_preparation = _ScalarBreakoutPreparation(breakout.property, properties_table, {})
        for metric in metrics:
            _panel, spine, stats, _events, den_events, fact_tbl, value_col, data_as_of = (
                self._build_panel_for_metric(
                    exposures,
                    metric,
                    horizon_metrics=effective_horizon,
                    population=population,
                )
            )
            config = next(item for item in configs if item.metric.name == metric.name)
            scalar_covariate = next(
                (
                    covariate
                    for method in effective_methods(config, design=self.context.design)
                    if method.variance_reduction == "cuped"
                    for covariate in method.covariates or ()
                ),
                None,
            )
            pre_stats_override = (
                self._bound_scalar_covariate_pre_stats(
                    scalar_covariate, exposures, metric, breakout=scalar_preparation
                )
                if scalar_covariate is not None
                else None
            )
            summary_by, _pre_stats, _den_stats, _totals_by = self._build_metric_summary(
                metric,
                exposures,
                spine,
                stats,
                den_events,
                fact_tbl,
                value_col,
                data_as_of,
                cluster=None,
                uptake_events=uptake_events,
                uptake_window_days=uptake_window_days,
                warn_on_censoring=True,
                by=by,
                properties_table=properties_table,
                want_cuped=any(
                    method.variance_reduction == "cuped"
                    for method in effective_methods(config, design=self.context.design)
                ),
                pre_stats_override=pre_stats_override,
                covariate_missing=(
                    getattr(scalar_covariate, "missing", None)
                    if scalar_covariate is not None
                    else None
                ),
                covariate_rows=self._declared_covariate_rows(scalar_covariate, metric, exposures),
            )
            # Row dicts, never pa.concat_tables: differently winsorized metrics get
            # different winsor-column dtypes (null vs double), which it rejects.
            rows.extend(self._session.fetch_arrow(summary_by).to_pylist())

        return BreakoutMomentsSource(
            rows,
            dimension=breakout.property,
            metrics=list(metrics),
            study_id=self._experiment_name,
            source_name=breakout_source.name,
            design=self._context.design,
            plan=self._context.plan,
            configs=configs,
            _source=self,
            population=population,
            scalar_refusals=scalar_preparation.refusals,
        )

    def breakout_summaries(
        self,
        *,
        metrics: Sequence[Metric],
        population: Literal["assigned", "triggered"] = "assigned",
    ) -> dict[str, dict[str, pa.Table]]:
        """Build totals and activity-day or retention-cohort breakout summaries."""

        from increment.breakout.estimates import reject_retention_metrics

        breakouts = self._experiment.breakouts

        if not breakouts or not metrics:
            return {}
        self._refuse_quantile_metrics(metrics, operation="breakout_summaries")
        self._refuse_percentile_winsorized(metrics, "breakout_summaries")
        reject_retention_metrics(metrics, "breakout_summaries", view="cohort")
        self.validate_populations((population,), operation="breakout_summaries")
        self._note_reduction()
        exposures = (
            self._get_trigger_population(operation="breakout_summaries")
            if population == "triggered"
            else self._get_exposures()
        )
        breakout_props = self._resolve_breakout_props(breakouts, exposures)
        effective_horizon = list(self._horizon_metrics)
        for requested in metrics:
            if requested not in effective_horizon:
                effective_horizon.append(requested)
        effective_horizon = tuple(effective_horizon)
        uptake_events, uptake_window_days = self._resolve_uptake(
            self._experiment.cluster, operation="breakout_summaries"
        )
        results: dict[str, dict[str, pa.Table]] = {}
        for metric in metrics:
            _panel, spine, stats, _events, den_events, fact_tbl, value_col, data_as_of = (
                self._build_panel_for_metric(
                    exposures,
                    metric,
                    horizon_metrics=effective_horizon,
                    population=population,
                )
            )
            den_panel: Table | None = None
            daily_panel: Table | None = None
            den_end_date = self._union_event_horizon(effective_horizon)
            den_spine_experiment = self._experiment
            spine_evidence = self._session.source_snapshot_evidence
            if population == "triggered":
                spine_evidence = self._require_source_snapshot_evidence(
                    operation="breakout_summaries"
                )
            if spine_evidence is not None:
                den_spine_experiment = self._pinned_spine_experiment(metric, spine_evidence)
                pinned_end = den_spine_experiment.observation_end
                assert pinned_end is not None
                den_end_date = cast(
                    "ir.Scalar", ibis.least(den_end_date, ibis.literal(pinned_end.date()))
                )
            if not isinstance(metric, RetentionMetric):
                if den_events is not None:
                    den_exposures = exposures
                    if population == "triggered":
                        den_exposures = exposures.mutate(
                            first_exposure_ts=exposures.first_trigger_ts
                        )
                    den_panel = unit_day_panel(
                        den_exposures,
                        den_events,
                        den_spine_experiment,
                        metric_name=metric.name,
                        end_date=den_end_date,
                    )
                    den_panel = window_bound_stats(den_panel, metric)
                daily_panel = window_bound_stats(_panel, metric)
            for breakout, fs, properties_table in breakout_props:
                by = [breakout.property]
                summary_by, pre_stats_by, _den_stats_by, _totals_by = self._build_metric_summary(
                    metric,
                    exposures,
                    spine,
                    stats,
                    den_events,
                    fact_tbl,
                    value_col,
                    data_as_of,
                    cluster=None,
                    uptake_events=uptake_events,
                    uptake_window_days=uptake_window_days,
                    warn_on_censoring=True,
                    by=by,
                    properties_table=properties_table,
                )
                if isinstance(metric, RetentionMetric):
                    daily_by = cohort_group_summary(
                        spine,
                        stats,
                        metric,
                        self._experiment,
                        pre_stats=pre_stats_by,
                        by=by,
                        properties_table=properties_table,
                        data_as_of=data_as_of,
                        warn_on_censoring=False,
                    )
                else:
                    assert daily_panel is not None
                    dim_panel = join_breakout_dimension(daily_panel, properties_table, by)
                    daily_by = daily_group_summary(
                        dim_panel, metric=metric, by=by, den_panel=den_panel
                    )
                key = f"{metric.name}:{breakout.property}:{fs.name}"
                results[key] = {
                    "group_summary": self._session.fetch_arrow(summary_by),
                    "daily_group_summary": self._session.fetch_arrow(daily_by),
                }
        return results

    def factor_summaries(
        self,
        *,
        metrics: Sequence[Metric],
        population: Literal["assigned", "triggered"] = "assigned",
    ) -> dict[str, pa.Table]:
        """Build whole-window summaries for every declared absorption factor."""
        factors = self._experiment.factors
        if not factors or not metrics:
            return {}
        self._refuse_quantile_metrics(metrics, operation="factor_summaries")
        self._refuse_percentile_winsorized(metrics, "factor_summaries")
        self.validate_populations((population,), operation="factor_summaries")
        self._note_reduction()
        exposures = (
            self._get_trigger_population(operation="factor_summaries")
            if population == "triggered"
            else self._get_exposures()
        )
        factor_props = self._resolve_breakout_props(factors, exposures)
        uptake_events, uptake_window_days = self._resolve_uptake(
            self._experiment.cluster, operation="factor_summaries"
        )
        results: dict[str, pa.Table] = {}
        for metric in metrics:
            _panel, spine, stats, _events, den_events, fact_tbl, value_col, data_as_of = (
                self._build_panel_for_metric(exposures, metric, population=population)
            )
            for factor, fs, properties_table in factor_props:
                by = [factor.property]
                summary_by, _pre_stats_by, _den_stats_by, _totals_by = self._build_metric_summary(
                    metric,
                    exposures,
                    spine,
                    stats,
                    den_events,
                    fact_tbl,
                    value_col,
                    data_as_of,
                    cluster=None,
                    uptake_events=uptake_events,
                    uptake_window_days=uptake_window_days,
                    warn_on_censoring=True,
                    by=by,
                    properties_table=properties_table,
                )
                key = f"{metric.name}:{factor.property}:{fs.name}"
                results[key] = self._session.fetch_arrow(summary_by)
        return results

    def assigned_breakout_values(
        self, breakout: Breakout, *, source_name: str | None = None
    ) -> Sequence[str]:
        """Return dimension values among assigned units without reducing outcomes."""
        fact_source = self._preflight_breakout(breakout, operation="assigned_breakout_values")
        if source_name is not None and fact_source.name != source_name:
            return []
        exposures = self._get_exposures()
        properties = self._build_breakout_properties_table(
            fact_source, breakout.property, exposures
        )
        joined = join_breakout_dimension(exposures, properties, [breakout.property])
        values = self._session.fetch_arrow(joined.select(breakout.property).distinct()).to_pylist()
        return sorted(
            {str(row[breakout.property]) for row in values if row[breakout.property] is not None}
        )

    def breakout_source(
        self,
        breakout: Breakout,
        *,
        metrics: Sequence[Metric],
        population: Literal["assigned", "triggered"] = "assigned",
        configs: Sequence[ResolvedMetricConfig] | None = None,
    ) -> BreakoutMomentsSource:
        """Return one breakout-scoped moments source."""
        self._refuse_quantile_metrics(metrics, operation="breakout_source")
        self._preflight_breakout(breakout, operation="breakout_source")
        with self._reduction_batch():
            return self._breakout_moments_source(
                breakout, metrics=metrics, population=population, configs=configs
            )

    def breakout_sources(
        self,
        breakouts: Sequence[Breakout],
        *,
        metrics: Sequence[Metric],
        population: Literal["assigned", "triggered"] = "assigned",
        configs: Sequence[ResolvedMetricConfig] | None = None,
    ) -> tuple[BreakoutMomentsSource, ...]:
        """Return every breakout view in one reduction batch."""
        self._refuse_quantile_metrics(metrics, operation="breakout_sources")
        ordered = tuple(breakouts)
        for breakout in ordered:
            self._preflight_breakout(breakout, operation="breakout_sources")
        with self._reduction_batch():
            return tuple(
                self._breakout_moments_source(
                    breakout, metrics=metrics, population=population, configs=configs
                )
                for breakout in ordered
            )

    def day_source(
        self,
        *,
        metrics: Sequence[Metric],
        population: Literal["assigned", "triggered"] = "assigned",
    ) -> DayEvidenceSource:
        """Return the source-owned daily/as-of evidence view."""
        if population == "triggered":
            self._validate_trigger_capability(operation="day_source")
        self._refuse_quantile_metrics(metrics, operation="day_source")
        for metric in metrics:
            _refuse_unsupported_day_metric(metric, operation="day_source")
        return self._day_axis_source(selected=metrics, population=population, _legacy_facade=False)

    def _build_asof_panels(
        self,
        exposures: Table,
        metric: Metric,
        *,
        horizon_metrics: Sequence[Metric] | None = None,
        include_covariate: bool = False,
        include_uptake_horizon: bool = False,
        population: Literal["assigned", "triggered"] = "assigned",
    ) -> tuple[
        Table,
        Table | None,
        Table | None,
        int | None,
        ir.Scalar | None,
        dt.date | None,
    ]:
        """Build outcome/uptake panels, the uptake window and outcome coverage edge.

        Shared by ``run_asof`` and ``run_asof_lift``, both un-dimensioned
        and per-segment: all four paths need the identical
        ``(panel, den_panel)`` pair and deliberately omit
        ``window_bound_stats`` on either side, since
        ``asof_group_summary`` does its own per-unit window masking -
        binding first would filter post-window rows away before the
        builder ever saw them.

        ``include_covariate`` attaches one fixed, zero-filled pre-period
        total per unit before the as-of reduction. It is requested only by
        CUPED lift readouts; value-only paths leave the panel unchanged.

        ``den_panel`` is ``None`` for every non-ratio metric. On the
        per-segment paths it is never dimension-joined: the builder
        joins it to the already-dimensioned numerator panel at
        ``(unit_id, ds)`` and reads every grouping column off that
        side, so joining the dimension onto the denominator too would
        produce a column nothing reads.

        ``uptake_panel``/``uptake_window_days`` mirror
        ``_summary_sql_for_metrics``/``_moments_for_metrics``'s own uptake resolution.
        They are built only when the requested readout needs uptake; non-Encouragement
        designs and ITT-only requests leave them ``None``.
        """
        (
            panel,
            _spine,
            stats,
            _events,
            den_events,
            fact_tbl,
            value_col,
            _data_as_of,
        ) = self._build_panel_for_metric(
            exposures,
            metric,
            population=population,
            horizon_metrics=horizon_metrics,
        )
        outcome_exposures = exposures
        if population == "triggered":
            outcome_exposures = exposures.mutate(
                __uptake_first_exposure_date=_local_date(
                    exposures.first_exposure_ts, self._experiment
                ),
                __uptake_first_exposure_ts=exposures.first_exposure_ts,
                first_exposure_ts=exposures.first_trigger_ts,
            )

        horizon = self._union_event_horizon(horizon_metrics)
        evidence = (
            self._require_source_snapshot_evidence(operation="triggered_outcomes")
            if population == "triggered"
            else self._session.source_snapshot_evidence
        )
        spine_experiment = self._experiment
        pinned_edge: dt.date | None = None
        outcome_edge: ir.Scalar | None = None
        if evidence is not None:
            spine_experiment = self._pinned_spine_experiment(metric, evidence)
            pinned_edge = spine_experiment.observation_horizon_day
            if pinned_edge is not None:
                horizon = ibis.literal(pinned_edge)
                outcome_edge = horizon
                outcome_cohort = observed_outcome_cohort(
                    outcome_exposures,
                    outcome_exposures.first_exposure_ts,
                    evidence.observation_cutoff_ts,
                )
                spine = panel_spine(outcome_cohort, spine_experiment, end_date=horizon)
                panel = _dense_unit_days(spine.filter(spine.ds.notnull()), stats).mutate(
                    metric=ibis.literal(metric.name)
                )
        uptake_panel: Table | None = None
        uptake_window_days: int | None = None
        uptake_certified_edge: dt.date | None = None
        _design = self._context.design
        if isinstance(_design, Encouragement) and include_uptake_horizon:
            uptake_certified_edge = self._uptake_certified_edge(_design.uptake.fact)
            uptake_fs, _uptake_fact = _find_fact_source(self._defs, _design.uptake.fact)
            uptake_fact_tbl = self._get_fact_table(uptake_fs)
            # unit_day_panel needs metric_events's (unit_id, ts, metric, value) shape;
            # a synthetic ConversionMetric lets metric_events filter and stamp rows.
            uptake_events = metric_events(
                self._uptake_source_events(uptake_fact_tbl, _design.uptake.fact),
                ConversionMetric(
                    name="__uptake", entity=self._experiment.unit, fact=_design.uptake.fact
                ),
            )
            if (
                include_uptake_horizon
                and evidence is None
                and self._experiment.observation_horizon is None
            ):
                outcome_edge = horizon
                uptake_edge = compliance_event_horizon(exposures, uptake_events, self._experiment)
                horizon = cast(
                    "ir.Scalar",
                    ibis.coalesce(ibis.greatest(horizon, uptake_edge), horizon, uptake_edge),
                )
                spine = panel_spine(outcome_exposures, spine_experiment, end_date=horizon)
                panel = _dense_unit_days(spine.filter(spine.ds.notnull()), stats).mutate(
                    metric=ibis.literal(metric.name)
                )
            uptake_events = _uptake_events_in_elapsed_window(
                exposures, uptake_events, _design.uptake.window_days
            )
            uptake_panel = unit_day_panel(
                exposures,
                uptake_events,
                spine_experiment,
                metric_name="__uptake",
                end_date=horizon,
                include_exposure=True,
            )
            uptake_window_days = _design.uptake.window_days
        if include_covariate and self._experiment.n_pre_periods > 0:
            pre_events = self._build_pre_events(fact_tbl, metric, value_col)
            if pre_events is not None:
                pre_stats = pre_period_stats(
                    pre_events,
                    exposures,
                    self._experiment,
                    source_key=f"{metric.name}:pre",
                )
                panel = join_pre_period_covariate(panel, pre_stats)
        den_panel: Table | None = None
        if den_events is not None:
            den_panel = unit_day_panel(
                outcome_exposures,
                den_events,
                self._experiment,
                metric_name=metric.name,
                end_date=horizon,
            )

        return (
            panel,
            den_panel,
            uptake_panel,
            uptake_window_days,
            outcome_edge,
            uptake_certified_edge,
        )

    def triggered_source(self) -> _BuiltinMomentSource:
        """Return a source-owned view of the triggered population."""
        return TriggeredPopulationSource(self)

    def _compliance_wire_payload(
        self, *, population: Literal["assigned", "triggered"] = "assigned"
    ) -> str | None:
        """JSON ``compliance_summary()`` payload for the moments-cube wire
        format (mirrors ``ASSIGNMENT_COUNTS_FIELD``/``DECISION_PLAN_FIELD``),
        or ``None`` when the design has no declared uptake cohort (only an
        Encouragement design does). Clustered payloads retain the cluster
        identity, member counts, and full bivariate uptake/size moments.
        """
        from increment.semantics.design import Encouragement as _Encouragement

        design = self._context.design
        if not isinstance(design, _Encouragement):
            return None
        summary = self.compliance_summary(design, population=population)
        return json.dumps(summary.to_wire(), sort_keys=True, separators=(",", ":"))

    def moments_source(
        self,
        *,
        metrics: Sequence[Metric],
        methods: list[Any] | None = None,
        prior: Any | None = None,
        population: Literal["assigned", "triggered"] = "assigned",
        narrow_cuped: bool = False,
    ) -> _BuiltinMomentSource:
        """Build an in-process moments source for *metrics*.

        This is the source-owned counterpart to the export/from-moments wire
        boundary. The cube is reduced once, stamped with the same format and
        source-level assignment counts as an export, then rehydrated through
        :class:`MomentsSource` without exposing warehouse builders or caches.
        Several scalar families of one metric travel as format-13 envelopes;
        mixed requests stay with this source, which serves their unit evidence.
        """
        cluster = self._context.cluster
        if cluster is not None and not isinstance(self._context.design, Encouragement):
            from increment.sources import refuse_cluster_grain_transport

            refuse_cluster_grain_transport(
                operation="moments_source",
                source="native",
                cluster=cluster,
                design=self._context.design,
                route_forward=(
                    "analyse the clustered source directly; direct clustered inference "
                    "preserves cluster-grain degrees of freedom and counts"
                ),
            )
        from increment._source_identity import source_identity
        from increment.decision_wire import compiled_plan_to_json
        from increment.sources import MOMENTS_FORMAT, stamp_fixed_rows

        identity_record = source_identity(self)
        identity_payload = json.dumps(identity_record, sort_keys=True, separators=(",", ":"))
        selected = list(metrics)
        requests = portable_requests(
            overlay_configs(selected, self._context.configs, methods=methods, prior=prior),
            design=self._context.design,
            categorical=False,
        )
        if requests is not None:
            view = self if population == "assigned" else self.triggered_source()
            portable = portable_cuped_rows(
                cast(_BuiltinMomentSource, view),
                requests,
                categorical_cells=None,
                identity=identity_record,
            )
            _grain, assignment_counts, unit_counts = self._counts_for_population(
                population, operation="moments_source"
            )
            assignment_counts.update(unit_counts)
            rows = stamp_fixed_rows(
                portable,
                version=CUPED_EVIDENCE_FORMAT,
                identity=identity_payload,
                counts=json.dumps(assignment_counts, sort_keys=True, separators=(",", ":")),
                compliance=self._compliance_wire_payload(population=population),
                metric_missingness=self._context.metric_missingness,
            )
            return self._rehydrated_moments(rows, identity_record, view)
        cube = self._moments_for_metrics(
            methods=methods,
            selected=selected,
            prior=prior,
            population=population,
            narrow_cuped=narrow_cuped,
        )
        _grain, assignment_counts, unit_counts = self._counts_for_population(
            population, operation="moments_source"
        )
        assignment_counts.update(unit_counts)
        counts_payload = json.dumps(assignment_counts, sort_keys=True, separators=(",", ":"))
        compliance_payload = self._compliance_wire_payload(population=population)
        rows = stamp_fixed_rows(
            cube.to_pylist(),
            version=MOMENTS_FORMAT,
            identity=None,
            counts=counts_payload,
            compliance=compliance_payload,
            metric_missingness=self._context.metric_missingness,
        )
        if not rows and not self._metrics:
            from increment.sources import MomentsSource, _design_summary_row

            row = _design_summary_row(
                self._experiment_name,
                compiled_plan_to_json(self._context.plan),
                counts_payload,
                compliance_payload,
                self.context.trigger_name,
                identity_payload,
            )
            return MomentsSource(
                [row],
                metrics=self._metrics,
                study_id=self._experiment_name,
                bindings_by_name=self._experiment.bindings,
                design=self._context.design,
                plan=self._context.plan,
                path="warehouse",
                _source=self if population == "assigned" else self.triggered_source(),
                configs=self.context.configs,
                _source_identity_record=identity_record,
            )
        return self._rehydrated_moments(
            rows,
            identity_record,
            self if population == "assigned" else self.triggered_source(),
        )

    def _rehydrated_moments(
        self, rows: list[dict[str, Any]], identity_record: dict[str, Any], source: Any
    ) -> _BuiltinMomentSource:
        from increment.sources import MomentsSource

        return MomentsSource(
            rows,
            metrics=self._metrics,
            study_id=self._experiment_name,
            bindings_by_name=self._experiment.bindings,
            design=self._context.design,
            plan=self._context.plan,
            path="warehouse",
            _trusted_trigger_name=self.context.trigger_name,
            _source_snapshot_evidence=self._session.source_snapshot_evidence,
            _source_identity_record=identity_record,
            _source=source,
            configs=self.context.configs,
        )

    def build_panel_for_metric(
        self,
        metric: Metric,
        *,
        population: Literal["assigned", "triggered"] = "assigned",
        horizon_metrics: Sequence[Metric] | None = None,
    ) -> tuple[Table, Table, Table, Table, Table | None, Table, str | None, ir.Scalar]:
        """Return live panel relations independent of operation-owned TEMP tables."""
        exposures = (
            self._get_trigger_population(operation="build_panel_for_metric")
            if population == "triggered"
            else self._get_exposures()
        )
        return self._build_panel_for_metric(
            exposures,
            metric,
            population,
            horizon_metrics=horizon_metrics,
            use_cache=False,
        )

    def panel_sql(self, *, breakouts: Sequence[Breakout] = ()) -> dict[str, str]:
        """Return panel SQL for every declared metric and requested breakout."""
        load_dialect_compiler(self._backend or self._con.name)
        with translating_compile_gaps():
            return self._panel_sql_for_metrics(breakouts=list(breakouts))

    def summary_sql(self, *, breakouts: Sequence[Breakout] = ()) -> dict[str, str]:
        """Return group-summary SQL for every declared metric and breakout."""
        load_dialect_compiler(self._backend or self._con.name)
        with translating_compile_gaps():
            return self._summary_sql_for_metrics(breakouts=list(breakouts))

    def export_moments(self, path: str | Path) -> None:
        """Write this experiment's moments (per-metric ``group_summary``
        rows, unioned) to a parquet file at *path*.

        The native family's transport format for ``from_moments``; see
        ``docs/guides/data-model.md`` for the wire-format contract.

        Fixed-horizon exports carry ``group_summary`` rows, or one metric-free
        ``design_summary`` envelope, stamped ``moments_format=12`` with the
        originating source identity. A metric with several scalar families or
        a categorical-only ``cuped_multicovariate`` request is exported in
        format 13 with method-scoped evidence envelopes; categorical evidence
        is reduced to compact cells in the warehouse, or the export refuses
        with ``query.cuped.general_qr_required``. Registered sequential
        exports carry one typed ``sequential_checkpoint`` envelope stamped
        ``moments_format=10`` with the same identity. The earlier
        fixed-horizon formats 10 and 11
        and sequential format 9 remain readable. ``from_moments`` validates
        and strips these transport columns before constructing its immutable
        context. Formats 1-8 and missing or partial
        decision-plan payloads are refused; supported inference variants and
        view policies round-trip without fallback.
        """
        if getattr(self.context.plan.inference, "registration", None) is not None:
            from increment.sources import export_source_moments

            return export_source_moments(
                self, path, observational_refusal=self._refuse_observational_quantile
            )

        if self._experiment.cluster is not None and not isinstance(
            self._context.design, Encouragement
        ):
            from increment.sources import refuse_cluster_grain_transport

            refuse_cluster_grain_transport(
                operation="export_moments",
                source="native",
                cluster=self._experiment.cluster,
                design=self._context.design,
                route_forward=(
                    "analyse the clustered source directly; direct clustered inference "
                    "preserves cluster-grain degrees of freedom and counts"
                ),
            )
        from increment.sources import refuse_quantile_moments_export

        refuse_quantile_moments_export(
            self._metrics,
            design=self._context.design,
            observational_refusal=self._refuse_observational_quantile,
        )
        if not self._metrics:
            from increment.sources import export_source_moments

            return export_source_moments(
                self, path, observational_refusal=self._refuse_observational_quantile
            )
        if self._session._source_tables is None and self._shared_bindings(self._metrics):
            with self._pinned_source_execution(metrics=self._metrics) as pinned:
                return pinned.export_moments(path)
        from increment._source_identity import source_identity
        from increment.decision_wire import compiled_plan_to_json
        from increment.query.cuped import (
            categorical_request_cells,
            portable_qr_requests,
        )
        from increment.sources import MOMENTS_FORMAT, stamp_fixed_rows, write_moments_table

        identity_record = source_identity(self)
        identity_payload = json.dumps(identity_record, sort_keys=True, separators=(",", ":"))
        requests = portable_requests(
            self.context.configs, design=self.context.design, categorical=True
        )
        if requests is not None:
            with self.readout_snapshot(
                metrics=tuple(metric for metric, _, _, _ in requests),
                population="assigned",
                configs=self.context.configs,
            ) as pinned:
                requests = portable_qr_requests(pinned, requests, population="assigned")
                pinned_identity = source_identity(pinned)
                pinned_identity_payload = json.dumps(
                    pinned_identity, sort_keys=True, separators=(",", ":")
                )
                portable = portable_cuped_rows(
                    pinned,
                    requests,
                    categorical_cells=lambda metric, method: categorical_request_cells(
                        pinned, metric, method, population="assigned"
                    ),
                    identity=pinned_identity,
                )
                rows = stamp_fixed_rows(
                    portable,
                    version=CUPED_EVIDENCE_FORMAT,
                    plan=compiled_plan_to_json(self._context.plan),
                    identity=pinned_identity_payload,
                    counts=json.dumps(pinned.unit_counts(), sort_keys=True, separators=(",", ":")),
                    compliance=cast("DefinitionsMomentSource", pinned)._compliance_wire_payload(),
                    metric_missingness=self._context.metric_missingness,
                )
                write_moments_table(
                    path,
                    rows,
                    CUPED_EVIDENCE_FORMAT,
                    constructor=type(self).__name__,
                    metric_declared=bool(self._context.metrics),
                )
            return
        moments = self._moments_for_metrics().to_pylist()
        counts = json.dumps(self.unit_counts(), sort_keys=True, separators=(",", ":"))
        rows = stamp_fixed_rows(
            moments,
            version=MOMENTS_FORMAT,
            plan=compiled_plan_to_json(self._context.plan),
            identity=identity_payload,
            counts=counts,
            compliance=self._compliance_wire_payload(),
            metric_missingness=self._context.metric_missingness,
        )
        write_moments_table(
            path,
            rows,
            MOMENTS_FORMAT,
            constructor=type(self).__name__,
            metric_declared=bool(self._context.metrics),
        )

    # - integrity/counting helpers ------------------------------------

    def _arm_counts(self, population: Table) -> dict[str, int]:
        """Unit counts per arm off an already-narrowed population table."""
        return arm_counts(self._session.fetch_arrow, population)

    def trigger_rates(self) -> dict[str, float]:
        """Observed triggered share per arm."""
        self._validate_trigger_capability(operation="trigger_rates")
        self._validate_mixed_assignments()
        assigned = self._arm_counts(self._get_exposures())
        triggered = self._arm_counts(self._get_trigger_population(operation="trigger_rates"))
        return {arm: (triggered.get(arm, 0) / n if n else 0.0) for arm, n in assigned.items()}

    def _counts_for_population(
        self,
        population: Literal["assigned", "triggered"],
        *,
        operation: str,
        through: dt.date | None = None,
        arms: Sequence[str] = (),
    ) -> tuple[Literal["unit", "cluster"], dict[str, int], dict[str, int]]:
        """Return assignment counts for one source-owned population.

        With *through*, a unit counts once its population anchor falls on or
        before that day, so enrollment does not move with later assignments.
        Registered *arms* with no unit enrolled by then are reported at zero.
        """
        if population == "triggered":
            self._validate_trigger_capability(operation=operation)
        self._validate_mixed_assignments()
        exposures = (
            self._get_trigger_population(operation=operation)
            if population == "triggered"
            else self._get_exposures()
        )
        whole_source = exposures
        if through is not None:
            anchor = (
                exposures.first_trigger_ts
                if population == "triggered"
                else exposures.first_exposure_ts
            )
            exposures = exposures.filter(
                _local_date(anchor, self._experiment) <= ibis.literal(through)
            )
        cluster = self._experiment.cluster
        if cluster is None:
            counts = self._arm_counts(exposures)
            unit_counts: dict[str, int] = {}
            grain: Literal["unit", "cluster"] = "unit"
        else:
            self._validate_cluster_labels(exposures, cluster)
            rows = self._session.fetch_arrow(
                cluster_exposure_counts(exposures, self._experiment)
            ).to_pylist()
            counts = {str(r["group_id"]): int(r["n_clusters"]) for r in rows}
            unit_counts = {str(r["group_id"]): int(r["n_units"]) for r in rows}
            grain = "cluster"
        enrolled = bool(counts)
        if through is not None:
            counts = {**dict.fromkeys(arms, 0), **counts}
        if population == "assigned":
            mixed = self._mixed_assignment_units or 0
            unassigned = self._unassigned_assignment_units or 0
            # A horizon before every exposure narrows the counts, not the match: the
            # experiment key is probed against the whole source.
            matched = enrolled or (through is not None and bool(self._arm_counts(whole_source)))
            if not (matched or mixed or unassigned):
                self._refuse_unmatched_experiment_key()
            if mixed:
                counts[MIXED_ASSIGNMENT_LABEL] = mixed
            if unassigned:
                counts[UNASSIGNED_LABEL] = unassigned
        return grain, counts, unit_counts

    def triggered_counts(
        self,
    ) -> tuple[Literal["unit", "cluster"], dict[str, int], dict[str, int]]:
        """Return assignment counts for the source's triggered population."""
        return self._counts_for_population("triggered", operation="triggered_counts")

    def assignment_counts(
        self, *, population: Literal["assigned", "triggered"] = "assigned"
    ) -> dict[str, int]:
        """Source-level enrolled counts independent of metric maturity."""
        return self._counts_for_population(population, operation="assignment_counts")[1]

    def _enrolled_counts(
        self,
        population: Literal["assigned", "triggered"],
        *,
        through: dt.date,
        arms: Sequence[str],
    ) -> dict[str, int]:
        """Enrolled counts at a capture horizon, independent of outcome maturity."""
        return self._counts_for_population(
            population, operation="capture_sequential", through=through, arms=arms
        )[1]

    def allocation_history(
        self, *, population: Literal["assigned", "triggered"] = "assigned"
    ) -> pa.Table:
        """Return enrolled-unit history at the assigned or trigger date."""
        cluster = self._experiment.cluster
        if cluster is not None:
            _refuse_operation(
                operation="allocation_history",
                request={"experiment": self._experiment.name, "cluster": cluster},
                offered=("unit",),
                route="use srm() or triggered_counts() for the cluster-grain randomization check",
            )
        self._validate_mixed_assignments()
        exposures = (
            self._get_trigger_population(operation="allocation_history")
            if population == "triggered"
            else self._get_exposures()
        )
        if population == "triggered":
            exposures = exposures.mutate(first_exposure_ts=exposures.first_trigger_ts)
        history = daily_exposure_counts(exposures, self._experiment).order_by(["ds", "group_id"])
        import pyarrow as pa

        result = self._session.fetch_arrow(history)
        return cast(
            "pa.Table",
            result.append_column("analysis_population", pa.array([population] * result.num_rows)),
        )

    # - MomentSource protocol -------------------------------------------

    def moments(
        self,
        metric: Metric,
        *,
        grain: Grain = "total",
        by: Sequence[str] = (),
        completed_windows_only: bool = False,
        include_covariate: bool = False,
        population: Literal["assigned", "triggered"] = "assigned",
    ) -> list[dict[str, Any]]:
        if grain != "total" and population != "assigned":
            from increment._evidence_refusals import refuse_grain

            refuse_grain(
                self,
                grain,
                ("total",),
                route="request grain='total' for the triggered population",
            )
        if grain != "total":
            # Preserve direct MomentSource calls as source-owned lazy reads.
            return self._day_axis_source(selected=[metric], _legacy_facade=False).moments(
                metric,
                grain=grain,
                by=by,
                completed_windows_only=completed_windows_only,
                include_covariate=include_covariate,
            )
        if by:
            from increment._evidence_refusals import refuse_breakout

            refuse_breakout(
                self,
                tuple(by),
                self.breakouts,
                route="use breakout_moments() for a dimensioned totals view",
            )
        combined = self._moments_for_metrics(
            selected=[metric], population=population, include_covariate=include_covariate
        )
        return cast("list[dict[str, Any]]", combined.to_pylist())

    def moments_for_method(
        self,
        metric: Metric,
        method: Any,
        *,
        by: Sequence[str] = (),
        population: Literal["assigned", "triggered"] = "assigned",
    ) -> list[dict[str, Any]]:
        """Materialize the scalar family for exactly one method request."""
        if by:
            from increment._evidence_refusals import refuse_breakout

            refuse_breakout(
                self,
                tuple(by),
                self.breakouts,
                route="use breakout_moments() for dimensioned totals",
            )
        combined = self._moments_for_metrics(
            methods=[method],
            selected=[metric],
            narrow_cuped=True,
            population=population,
        )
        return cast("list[dict[str, Any]]", combined.to_pylist())

    def _sequential_observation_mapping(self):
        from increment.sequential_source import native_observation_mapping

        return native_observation_mapping(
            self._defs, self._experiment, on_mixed_assignment=self._on_mixed_assignment
        )

    def capture_sequential(self, *, finalized: bool, as_of: dt.date, previous=None):
        """Capture only units finalized through the explicit common horizon."""
        artifact_context = artifact_query_ports().publisher.artifact_context
        capture_relations = artifact_query_ports().sequential_capture.capture_relations
        validate_relational_capture = (
            artifact_query_ports().sequential_capture.validate_relational_capture
        )
        from increment.sequential_state import resolve_capture_parent, sequential_refuse

        recipe_id = artifact_context(
            self._defs,
            self._experiment,
            self._on_mixed_assignment,
            metrics=self.context.metrics,
            encouragement_uptake=self.context.design
            if isinstance(self.context.design, Encouragement)
            else None,
        ).sha256
        previous = resolve_capture_parent(previous, getattr(self, "_sequential_snapshot", None))
        covariate = self._experiment.n_pre_periods > 0
        registration, _ = validate_relational_capture(
            self, finalized=finalized, as_of=as_of, previous=previous, covariate=covariate
        )
        monitor_triggered = self.context.trigger_name is not None and (
            previous is None or previous.triggered is not None
        )
        if monitor_triggered:
            self._certify_sequential_feeds(registration, as_of)
        uptake_facts = (
            (self.context.design.uptake.fact,)
            if isinstance(self.context.design, Encouragement)
            and any(model.observable == "uptake" for model in registration.models)
            else ()
        )
        with self._pinned_source_execution(
            metrics=[
                metric
                for metric in self.context.metrics
                if any(
                    model.metric == metric.name and model.observable == "outcome"
                    for model in registration.models
                )
            ],
            uptake_facts=uptake_facts,
        ) as pinned:
            pinned._validate_mixed_assignments()

            def capture_population(population, parent, triggered=None):
                selected_registration = (
                    registration
                    if population == "assigned"
                    else pinned.context.plan.inference.triggered_registration
                )
                anchors = (
                    pinned._get_exposures()
                    if population == "assigned"
                    else pinned._get_trigger_population(operation="capture_sequential")
                )
                if population == "triggered":
                    anchors = anchors.mutate(first_exposure_ts=anchors.first_trigger_ts)
                final_day = pinned._window_close_day(
                    selected_registration.reveal.longest_window_days
                )
                enrolled_counts = pinned._enrolled_counts(
                    population, through=as_of, arms=registered_arms(selected_registration)
                )
                observed = observed_outcome_cohort(
                    anchors, anchors.first_exposure_ts, pinned._site_observation_cutoff()
                )
                cohort = observed.filter(final_day(observed) <= ibis.literal(as_of))
                metrics = {metric.name: metric for metric in pinned.context.metrics}
                outcomes = [
                    metrics[model.metric]
                    for model in selected_registration.models
                    if model.observable == "outcome"
                ]
                # The covariate is scoped to before assignment, whichever population is read.
                covariate_cohort = (
                    pinned._assignment_anchored(cohort) if population == "triggered" else cohort
                )
                null_counts = pinned._null_value_counts(
                    tuple(OutcomeRows(metric, cohort) for metric in outcomes),
                    pre_period=tuple(
                        PrePeriodRows(covariate_ref(metric), covariate_cohort)
                        for metric in outcomes
                    )
                    if covariate
                    else (),
                )

                def relation_for(model):
                    if model.observable == "uptake":
                        return uptake(cohort)
                    return outcome(metrics[model.metric], cohort, population)

                return capture_relations(
                    pinned,
                    relation_for,
                    cohort,
                    lambda relation: pinned._outcome_record_batches(relation, null_counts),
                    recipe_id=recipe_id,
                    finalized=finalized,
                    as_of=as_of,
                    previous=parent,
                    covariate=covariate,
                    assignment_counts=enrolled_counts,
                    population=population,
                    triggered=triggered,
                    final_day=final_day if monitor_triggered else None,
                )

            def outcome(metric, cohort, population):
                events = pinned._metric_primary_events(metric)
                den_events = None
                if isinstance(metric, RatioMetric):
                    dfs, dfact = _find_fact_source(pinned._defs, metric.denominator.fact)
                    den_events = metric_events(
                        pinned._get_fact_table(dfs),
                        metric,
                        value_column=_resolve_value_column(dfs, dfact),
                        part="denominator",
                        null_policy=dfact.missing,
                    )
                pre_events = events
                pre_cohort = cohort
                if population == "triggered":
                    events = pinned._after_trigger_events(events, cohort)
                    if den_events is not None:
                        den_events = pinned._after_trigger_events(den_events, cohort)
                    pre_cohort = pinned._assignment_anchored(cohort)
                den_stats = (
                    post_exposure_stats(
                        den_events,
                        cohort,
                        source_key=f"{metric.name}:den",
                        experiment=pinned._experiment,
                    )
                    if den_events is not None
                    else None
                )
                spine, stats = unit_day_spine_stats(
                    cohort, events, pinned._experiment, metric.name, end_date=ibis.literal(as_of)
                )
                # The same zero-filled pre-period total fixed-horizon CUPED reads.
                pre_stats = (
                    pre_period_stats(
                        pre_events, pre_cohort, pinned._experiment, source_key=f"{metric.name}:pre"
                    )
                    if covariate
                    else None
                )
                totals = unit_totals(
                    spine,
                    stats,
                    metric,
                    pinned._experiment,
                    pre_stats=pre_stats,
                    den_stats=den_stats,
                    data_as_of=as_of,
                    warn_on_censoring=False,
                )
                # A fixed threshold clips each unit's finalized total as it is revealed.
                return winsorize_unit_totals(totals, metric)

            def uptake(cohort):
                design = pinned.context.design
                if not isinstance(design, Encouragement):
                    sequential_refuse("source.invalid", "uptake requires encouragement assignment")
                fs, _ = _find_fact_source(pinned._defs, design.uptake.fact)
                table = pinned._get_fact_table(fs)
                events = pinned._uptake_source_events(table, design.uptake.fact)
                return _attach_uptake_flag(cohort, cohort, events, design.uptake.window_days)

            triggered = None
            if (
                monitor_triggered
                and pinned.context.plan.inference.triggered_registration is not None
            ):
                triggered = capture_population(
                    "triggered", None if previous is None else previous.triggered
                )
            snapshot = capture_population("assigned", previous, triggered)
        return self._retain_sequential_snapshot_integrity(snapshot)

    def _retain_sequential_snapshot_integrity(self, snapshot):
        self._sequential_snapshot = snapshot
        if snapshot.finalized and snapshot.assignment_counts is not None:
            self._retained_snapshot_integrity = True
            self._mixed_assignment_prefix_id = snapshot.prefix_id
            self._mixed_assignment_units = snapshot.assignment_counts.get(MIXED_ASSIGNMENT_LABEL, 0)
            self._unassigned_assignment_units = snapshot.assignment_counts.get(UNASSIGNED_LABEL, 0)
        else:
            self._retained_snapshot_integrity = False
            self._mixed_assignment_prefix_id = None
        return snapshot

    def breakout_unit_frame(
        self,
        metric: Metric,
        *,
        breakout: Breakout,
        covariates: Sequence[str] = (),
        population: Literal["assigned", "triggered"] = "assigned",
        outcome_stage: Literal["transformed", "raw"] = "transformed",
    ) -> pa.Table:
        from increment._source_types import breakout_dimension_column

        units = self.unit_frame(
            metric, covariates=covariates, population=population, outcome_stage=outcome_stage
        )
        exposures = (
            self._get_trigger_population(operation="breakout_unit_frame")
            if population == "triggered"
            else self._get_exposures()
        )
        fact_source = _resolve_breakout_fact_source(self._defs, self._experiment, breakout)
        properties = self._build_breakout_properties_table(
            fact_source, breakout.property, exposures
        )
        dimensions = self._session.fetch_arrow(
            properties.select(
                "unit_id",
                **{breakout_dimension_column(covariates): properties[breakout.property]},
            )
        )
        return units.join(dimensions, keys="unit_id", join_type="left outer")

    def fit_cuped_multicovariate(
        self,
        metric: Metric,
        method,
        *,
        control: str,
        arm_order: tuple[str, ...],
        population: Literal["assigned", "triggered"] = "assigned",
        breakout_dimension: str | None = None,
        breakout_source: str | None = None,
        breakout_value: str | None = None,
        breakout_is_null: bool = False,
        return_components: bool = False,
    ):
        from increment.query.cuped import fit_multicovariate_request

        return fit_multicovariate_request(
            self,
            metric,
            method,
            control=control,
            arm_order=arm_order,
            population=population,
            breakout_dimension=breakout_dimension,
            breakout_source=breakout_source,
            breakout_value=breakout_value,
            breakout_is_null=breakout_is_null,
            return_components=return_components,
        )

    def cuped_outcome_domains(self, metric: Metric) -> tuple[str, ...]:
        """Return declared SQL domains for outcome components without reading rows."""
        from increment.query._cuped_cells import component_domain

        components = (
            (metric.numerator, metric.denominator) if isinstance(metric, RatioMetric) else (metric,)
        )
        domains = []
        for measure in components:
            fact_source, fact = _find_fact_source(self._defs, measure.fact)
            column = _resolve_value_column(fact_source, fact)
            datatype = self._get_fact_table(fact_source)[column].type() if column else None
            domains.append(component_domain(measure, datatype))
        return tuple(domains)

    def method_fit_input_digest(self, method_request) -> str:
        from increment.query.cuped import method_fit_input_digest

        return method_fit_input_digest(self, method_request)

    def _spine_scope(self) -> tuple[dict[str, object], tuple[str, ...]] | None:
        """The horizon and captured relations a fit reads; None while reads are live."""
        captured = self._session.captured_relation_names
        if captured is None:
            return None
        evidence = self._session.source_snapshot_evidence
        fixed = self._has_fixed_event_horizon_override
        horizon = {
            "observation_horizon": self._experiment.observation_horizon_day,
            "snapshot_cutoff": None if evidence is None else evidence.observation_cutoff_ts,
            "event_edge": self._fixed_event_horizon if fixed else None,
            # Without a captured edge, the union of these metrics' events cuts the spine.
            "horizon_metrics": () if fixed else tuple(self._horizon_metrics),
        }
        return horizon, captured

    @contextmanager
    def cuped_relation(self, metric: Metric, request):
        """Keep the complete CUPED relation inside one pinned source execution."""
        from increment.query._cuped_cells import component_domain, general_qr_required

        configs = overlay_configs(
            (metric,), self.context.configs, methods=[request.method], prior=None
        )
        with self._pinned_source_execution(metrics=(metric,), configs=configs) as pinned:
            components = (
                (metric.numerator, metric.denominator)
                if isinstance(metric, RatioMetric)
                else (metric,)
            )
            for measure in components:
                source, fact = _find_fact_source(pinned._defs, measure.fact)
                column = _resolve_value_column(source, fact)
                datatype = (
                    pinned._get_fact_table(source)[column].type() if column is not None else None
                )
                if component_domain(measure, datatype) == "unknown":
                    general_qr_required(metric, "outcome_domain")
            cache_key = (
                metric.name,
                repr(request.identity),
                pinned._fixed_event_horizon,
            )
            cached = pinned._cuped_relation_cache.get(cache_key)
            if cached is not None:
                yield cached, pinned._session.fetch_arrow, pinned._session.qr_scratch
                return
            with pinned._unit_relation(
                metric,
                covariates=tuple(item.name for item in request.method.covariates or ()),
                population=request.population,
            ) as (relation, execute):
                if request.breakout_dimension is not None:
                    from increment.semantics.models import Breakout

                    breakout = Breakout(
                        property=request.breakout_dimension,
                        source=request.breakout_source,
                    )
                    exposures = (
                        pinned._get_trigger_population(operation="breakout_cuped")
                        if request.population == "triggered"
                        else pinned._get_exposures()
                    )
                    source = _resolve_breakout_fact_source(
                        pinned._defs, pinned._experiment, breakout
                    )
                    properties = pinned._build_breakout_properties_table(
                        source, breakout.property, exposures
                    )
                    relation = relation.left_join(
                        properties.select(
                            "unit_id",
                            **{"__qr_breakout_value": properties[breakout.property]},
                        ),
                        "unit_id",
                    )
                    if request.breakout_is_null:
                        relation = relation.filter(relation["__qr_breakout_value"].isnull())
                    else:
                        relation = relation.filter(
                            canonical_dimension_value(relation["__qr_breakout_value"])
                            == request.breakout_value
                        )
                if pinned._session._source_tables is None:
                    table_name = pinned._session.temp_name(
                        "cuped_qr_relation", str(len(pinned._cuped_relation_cache))
                    )
                    relation = pinned._session.materialize_table(
                        table_name, relation, required=True
                    )
                pinned._cuped_relation_cache[cache_key] = relation
                yield relation, execute, pinned._session.qr_scratch

    def _population_membership(self, metric: Metric) -> pa.Table:
        components = (
            (metric.numerator, metric.denominator) if isinstance(metric, RatioMetric) else (metric,)
        )
        event_dependent = any(
            getattr(component, "aggregation", None) == "avg_event" for component in components
        )
        covariate_methods = any(
            method.covariates
            for config in self.context.configs
            if config.metric.name == metric.name
            for method in effective_methods(config, design=self.context.design)
        )
        if event_dependent or covariate_methods:
            with self._unit_relation(metric) as (relation, execute):
                return cast("pa.Table", execute(relation.select("unit_id", "group_id")))
        with self._reduction_batch():
            exposures = self._get_exposures()
            cluster = self._experiment.cluster
            if cluster is not None:
                self._validate_cluster_labels(exposures, cluster)
            self._resolve_uptake(cluster, operation="unit_frame")
            _panel, _spine, _stats, _events, _den, _facts, _value, data_as_of = (
                self._build_panel_for_metric(exposures, metric)
            )
            spine_experiment, horizon, _spine_end = self._metric_spine_bounds(
                metric, horizon_metrics=(metric,)
            )
            edge = (
                ibis.literal(spine_experiment.observation_horizon_day)
                if spine_experiment.observation_horizon is not None
                else horizon
            )
            anchors = observed_outcome_cohort(
                exposures, exposures.first_exposure_ts, self._site_observation_cutoff()
            ).mutate(first_exposure_date=_local_date(exposures.first_exposure_ts, self._experiment))
            # Zero-defined outcomes keep every mature unit with an observed day.
            # Its last spine day suffices; no day expansion or outcome join is needed.
            anchors = anchors.mutate(
                ds=(anchors.first_exposure_date <= edge).ifelse(edge, ibis.null().cast("date"))
            )
            members = _censor_to_observable_window(
                anchors,
                metric,
                self._experiment,
                data_as_of,
                warn_on_censoring=True,
                censor_population=anchors,
                execute=self._censoring_bookkeeping(metric, exposures),
            )
            return self._session.fetch_arrow(members.select("unit_id", "group_id"))

    def unit_frame(
        self,
        metric: Metric,
        *,
        covariates: Sequence[str] = (),
        population: Literal["assigned", "triggered"] = "assigned",
        outcome_stage: Literal["transformed", "raw"] = "transformed",
    ) -> pa.Table:
        with self._unit_relation(
            metric, covariates=covariates, population=population, outcome_stage=outcome_stage
        ) as (relation, execute):
            return cast("pa.Table", execute(relation))

    @contextmanager
    def _unit_relation(
        self,
        metric: Metric,
        *,
        covariates: Sequence[str] = (),
        population: Literal["assigned", "triggered"] = "assigned",
        outcome_stage: Literal["transformed", "raw"] = "transformed",
    ):
        if outcome_stage not in ("raw", "transformed"):
            from increment.winsor import winsor_refuse

            winsor_refuse("invalid_state", "Unknown unit outcome stage.")
        if population == "triggered":
            self._validate_trigger_capability(operation="unit_frame")
        cluster = self._experiment.cluster
        if "cluster_id" in covariates and cluster != "cluster_id":
            _refuse(_NATIVE_COVARIATE_RESERVED, covariate="cluster_id", cluster=cluster)
        metric_methods = tuple(
            method
            for config in self.context.configs
            if config.metric.name == metric.name
            for method in effective_methods(config, design=self.context.design)
        )
        declared_covariates = {
            covariate.name: self._resolve_covariate_binding(covariate, metric)
            for method in metric_methods
            for covariate in method.covariates or ()
        }
        design = self._experiment.design
        adjustment_covariates = {
            covariate.property: covariate for covariate in getattr(design, "covariates", ())
        }
        covariate_sources: dict[str, tuple[Any, str, bool]] = {}
        covariate_measures: dict[str, Measure] = {}
        for name in dict.fromkeys(covariates):
            if name == "cluster_id":
                continue
            adjustment_declared = adjustment_covariates.get(name)
            metric_declared = declared_covariates.get(name)
            if (
                adjustment_declared is not None
                and isinstance(metric_declared, CupedCovariateBinding)
                and metric_declared.measure is None
            ):
                ensure_covariate_binding_compatible(
                    adjustment_declared,
                    metric_declared,
                    current_alias=name,
                )
            if (
                adjustment_declared is None
                and isinstance(metric_declared, CupedCovariateBinding)
                and metric_declared.measure is not None
            ):
                covariate_measures[name] = metric_declared.measure
                continue
            declared = adjustment_declared or metric_declared
            declared_property = getattr(declared, "property", None)
            property_name = declared_property if declared_property is not None else name
            fact_source = self._resolve_unit_covariate_source(
                property_name,
                declared_source=getattr(declared, "source", None),
                kind=getattr(declared, "kind", None) if declared is not None else None,
            )
            prop = next(p for p in self._defs.properties_of(fact_source) if p.name == property_name)
            covariate_sources[name] = (
                fact_source,
                property_name,
                prop.dtype == "string",
            )
        if self._session._source_tables is None and (
            outcome_stage == "raw" or self._shared_bindings((metric,))
        ):
            measure_sources = tuple(
                _find_fact_source(self._defs, covariate.measure.fact)[0].name
                for covariate in declared_covariates.values()
                if isinstance(covariate, CupedCovariateBinding)
                and covariate.measure is not None
                and covariate.name not in adjustment_covariates
                and covariate.name in covariates
            )
            property_sources = tuple(
                source.name for source, _property, _categorical in covariate_sources.values()
            )
            extra_sources = tuple(dict.fromkeys((*measure_sources, *property_sources)))
            with self._pinned_source_execution(
                metrics=(metric,), extra_sources=extra_sources
            ) as pinned:
                with pinned._unit_relation(
                    metric,
                    covariates=covariates,
                    population=population,
                    outcome_stage=outcome_stage,
                ) as evidence:
                    yield evidence
                return
        with self._reduction_batch():
            exposures = (
                self._get_trigger_population(operation="unit_frame")
                if population == "triggered"
                else self._get_exposures()
            )
            # Covariates are scoped to before assignment, whichever population is read.
            assigned = exposures if population == "assigned" else self._get_exposures()
            if cluster is not None:
                self._validate_cluster_labels(exposures, cluster)
            uptake_events, uptake_window_days = self._resolve_uptake(
                cluster, operation="unit_frame"
            )
            panel, spine, stats, _events, den_events, fact_tbl, value_col, data_as_of = (
                self._build_panel_for_metric(exposures, metric, population)
            )
            _summary, _pre_stats, _den_stats, totals = self._build_metric_summary(
                metric,
                exposures,
                spine,
                stats,
                den_events,
                fact_tbl,
                value_col,
                data_as_of,
                cluster=cluster,
                uptake_events=uptake_events,
                uptake_window_days=uptake_window_days,
                warn_on_censoring=True,
                want_cuped=False,
                # The cohort's units, still anchored at assignment: those the covariates join.
                covariate_rows=tuple(
                    PrePeriodRows(measure, exposures) for measure in covariate_measures.values()
                ),
            )
            if (
                outcome_stage == "raw"
                and getattr(metric, "winsorization", None) is not None
                and "y_raw" not in totals.columns
            ):
                from increment._evidence_refusals import refuse_raw_outcomes

                refuse_raw_outcomes(
                    self,
                    offered=False,
                    route="use a source that retains pre-winsor outcomes",
                )
            for name, measure in covariate_measures.items():
                values = self._pre_period_measure_covariate(measure, name, assigned)
                join_key = f"_cuped_unit_id_{name}"
                values = values.rename({join_key: "unit_id"})
                totals = totals.left_join(values, totals["unit_id"] == values[join_key]).drop(
                    join_key
                )
            for name, (fact_source, property_name, categorical) in covariate_sources.items():
                properties = self._build_breakout_properties_table(
                    fact_source, property_name, assigned
                )
                if property_name != name:
                    properties = properties.select(
                        unit_id=properties["unit_id"], **{name: properties[property_name]}
                    )
                totals = join_unit_covariates(totals, properties, name, categorical=categorical)
            relation = self._project_unit_relation(
                totals, metric, (*covariate_sources, *covariate_measures), cluster, outcome_stage
            )
            yield relation, self._session.fetch_arrow

    @staticmethod
    def _project_unit_relation(totals, metric, covariates, cluster, outcome_stage):
        select_cols = {
            "unit_id": totals["unit_id"],
            "group_id": totals["group_id"],
            "y": totals["y_raw"]
            if outcome_stage == "raw" and "y_raw" in totals.columns
            else totals["y"],
        }
        if isinstance(metric, RatioMetric):
            select_cols["y_den"] = totals["y_den"]
        for name in covariates:
            select_cols[name] = totals[name]
        if cluster is not None:
            select_cols["cluster_id"] = totals[cluster].cast("string")
        return totals.select(**select_cols)

    def sql(self, *, grain: Grain = "total") -> dict[str, str]:
        if grain != "total":
            from increment._evidence_refusals import require_evidence

            require_evidence(self, grain=grain, operation="sql")
        return self._summary_sql_for_metrics()

    def unit_counts(self) -> dict[str, int]:
        """Per-arm enrolled unit counts, with the mixed-assignment
        accounting entry folded in - matches every other native
        readout's "refresh the integrity policy, then count" contract.
        """
        self._validate_mixed_assignments()
        counts = self._arm_counts(self._get_exposures())
        mixed = self._mixed_assignment_units or 0
        unassigned = self._unassigned_assignment_units or 0
        if not (counts or mixed or unassigned):
            self._refuse_unmatched_experiment_key()
        if mixed:
            counts[MIXED_ASSIGNMENT_LABEL] = mixed
        if unassigned:
            counts[UNASSIGNED_LABEL] = unassigned
        return counts

    def cluster_counts(self) -> dict[str, int]:
        from increment._evidence_refusals import refuse_cluster, require_evidence

        cluster = self._experiment.cluster
        if cluster is None:
            require_evidence(self, cluster=True)
            refuse_cluster(
                self,
                offered=(),
                route="use a source that retains cluster identities or cluster counts",
            )
        exposures = self._get_exposures()
        self._validate_cluster_labels(exposures, cluster)
        rows = self._session.fetch_arrow(
            cluster_exposure_counts(exposures, self._experiment)
        ).to_pylist()
        return {str(r["group_id"]): int(r["n_clusters"]) for r in rows}

    def close(self) -> None:
        self._session.drop_materialized()
        self._exposures_cache = None
        self._trigger_cache = None
        self._mixed_assignment_units = None
        self._unassigned_assignment_units = None
        self._mixed_assignment_warned = False
        self._mixed_assignment_fingerprint = None
        self._union_horizon_cache = None
        self._union_horizon_metric_cache = {}
        self._panel_cache = {}
        self._cuped_relation_cache = {}
        self._unloaded_facts_warned = set()
        self._reduction_calls = 0
        self._materialized = False
        self._reduction_batch_depth = 0
        self._assignment_validation_depth = 0

    # - public aliases for the native-only capability names -------------

    sitewide_volume = _site_volume_row

    def day_axis_source(self, *, selected: Sequence[Metric] | None = None) -> _DaySource:
        """Public direct adapter with source-owned reduction accounting."""
        return self._day_axis_source(selected=selected, _legacy_facade=False)

    breakout_moments = _breakout_moments_source


MOMENTS_BATCH_OWNERS[DefinitionsMomentSource] = DefinitionsMomentSource._moments_batch
MOMENTS_BATCH_OWNERS[_DaySource] = lambda source, requests: source._batch_moments(requests)
