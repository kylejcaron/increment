"""Build a MomentSource straight from a dataframe - no YAML, no warehouse.

    import increment as inc

    experiment, reader = inc.from_frame(
        df, shape="summary", unit="user_id", group="variant",
        design=inc.Randomized(control_group="control"),
        metrics={"revenue": "mean", "converted": "conversion"},
    )
    result = inc.run(experiment, reader)

Pure narwhals over pandas/polars/pyarrow, so this works with no backend
installed and can never import ibis or `increment/query/`. `from_unit_panel`
additionally supports windows, retention thresholds and late-enrollee
censoring.
"""

from __future__ import annotations

import datetime as dt
import weakref
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from copy import copy
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, cast

import narwhals as nw
import pyarrow as pa
from narwhals.typing import IntoDataFrame

from increment._evidence_types import (
    AssignmentRequest,
    ComplianceArm,
    ComplianceSummary,
    MissingValueAccount,
    SourceContext,
    unit_frame_covariate_columns,
)
from increment._frame_moments import (
    _ASOF_QUANTILE_UNSUPPORTED,
    _apply_spec_missing,
    _apply_winsorization,
    _asof_moment_rows,
    _asof_stream_frames,
    _asof_unit_rows,
    _AsOfSettings,
    _collapse_to_unit_totals,
    _compliance_arm_rows_panel,
    _compliance_arm_rows_totals,
    _conversion_total_failures,
    _CovariateReduction,
    _daily_moment_rows,
    _daily_unit_frames,
    _DeferredRefusal,
    _exact_mean,
    _moment_rows,
    _total_moment_rows,
)
from increment._frame_panel import (
    _admit_panel_totals,
    _day_axis_label_order,
    _densify_panel,
    _exposed_through,
    _fact_max_observed_dates,
    _labels_through,
    _normalize_observation_end,
    _normalize_panel_day,
    _prepare_panel,
    _resolve_empty_panel_axis,
    _scratch_name,
    _validate_panel_declarations,
)
from increment._frame_validation import (  # noqa: F401
    _CLUSTER_CAPABILITY,
    FRAME_UNIT_FRAME_PANEL,
    _canonicalize_group_identity,
    _coerce_metric_columns,
    _coerce_source_metrics,
    _enforce_missing_policy,
    _group_counts,
    _normalize_breakout_names,
    _normalized_breakout_expr,
    _panel_validation_summary,
    _refuse_noncanonical_boolean_levels,
    _reject_cluster_request,
    _reject_covariates,
    _reject_duplicate_unit_days,
    _reject_duplicate_units,
    _reject_windowed_specs,
    _resolve_design_and_plan,
    _resolve_null_exposure,
    _resolve_unassigned,
    _resolve_uptake_column,
    _unit_identity,
    _validate_cluster_labels,
    _validate_columns,
    _validate_control,
    _validate_conversion_binary,
    _validate_day_grain_columns,
    _validate_exposure_date,
    _validate_frame_boundary,
    _validate_single_group_per_unit,
    _validate_uptake_binary,
    canonical_control_for_frame,
    canonical_design_for_frame,
    check_covariate_columns,
    eager_frame,
    refuse_observational_quantile,
    require_eager_frame,
    skip_missing_accounts,
)
from increment._metric_specs import (
    CupedCovariate,
    MetricsArg,
    MetricSpec,
    _metrics_need_schema,
    coerce_metrics,
    method_covariate_names,
    synthesise_metric,
)
from increment._source_types import (
    EvidenceCapabilities,
    ScalarBreakoutRows,
    ScalarEvidenceDeclaration,
)
from increment._window import (
    maturity_days as _maturity_days,  # noqa: F401 - retained as the private parity alias
)
from increment._window import (
    resolve_window_days as _resolve_window_days,
)
from increment.decision import CompiledDecisionPlan
from increment.errors import (
    CapabilityError,
    InvalidRequestError,
    RefusalSpec,
    _capture_advisories,
    _DeferredAdvisory,
    _replay_advisories,
    _safe_error_value,
    raiser,
    refusals,
    refuse,
)
from increment.semantics.design import (
    Encouragement,
    Observational,
    Randomized,
    refuse_outcome_covariates,
)
from increment.semantics.models import (
    AnalysisPlan,
    Metric,
    QuantileMetric,
    RetentionMetric,
)
from increment.sequential_source import SequentialSourceMixin
from increment.sources import SOURCE_QUANTILE_NO_MOMENTS, UNASSIGNED_LABEL, Grain, SourceOperation

__all__ = [
    "FramePanelSource",
    "FrameSwitchbackSource",
    "FrameTotalsSource",
    "SwitchbackAssignmentDiagnostic",
    "CupedCovariate",
    "MetricSpec",
    "coerce_metrics",
    "from_switchback_panel",
    "from_unit_panel",
    "from_unit_summary",
    "synthesise_metric",
]

# _metric_specs.py is a narwhals-free leaf module; these three stay branded
# as frame's own public names rather than the module that defines them.
MetricSpec.__module__ = __name__
coerce_metrics.__module__ = __name__
CupedCovariate.__module__ = __name__
synthesise_metric.__module__ = __name__


_FRAME_WINDOWED_ENCOURAGEMENT_TOTAL = RefusalSpec(
    "source.frame.windowed_encouragement_total",
    CapabilityError,
    template="total moments for windowed metric {metric!r} under encouragement are unavailable from a unit panel. {route}",
)
_FRAME_RETENTION_DAILY = RefusalSpec(
    "source.frame.retention_daily",
    CapabilityError,
    template="retention metric {metric!r} has no independent per-day reading. {route}",
)
_FRAME_QUANTILE_DAILY = RefusalSpec(
    "source.frame.quantile_daily",
    CapabilityError,
    template="quantile metric {metric!r} does not decompose into per-day moments. {route}",
)
_FRAME_COMPLIANCE_ASOF = RefusalSpec(
    "source.frame.compliance_asof",
    CapabilityError,
    template="{operation} cannot serve as_of={as_of!r} from a totals-shape frame without a day axis. {route}",
)
_FRAME_COMPLIANCE_NO_UPTAKE = RefusalSpec(
    "source.frame.compliance_no_uptake",
    CapabilityError,
    template="{source} has no declared encouragement uptake column. {route}",
)
_FRAME_COMPLIANCE_DESIGN_MISMATCH = RefusalSpec(
    "source.frame.compliance_design_mismatch",
    InvalidRequestError,
    template="requested design {requested_design!r} differs from source design {source_design!r}. {route}",
)
_FRAME_INTERVENTION_GRAIN = RefusalSpec(
    "source.frame.intervention_grain_without_cluster",
    InvalidRequestError,
    template="intervention_grain={intervention_grain!r} declares a whole-cluster policy deployment, but no cluster= column was declared; there is no cluster grain to intervene on.",
)
_FRAME_SEQUENTIAL_EXPOSURE = RefusalSpec(
    "source.frame.sequential_exposure_date",
    InvalidRequestError,
    template="{constructor}: sequential inference reveals units in exposure order, so it needs each unit's exposure date. {route}",
)


_DAY_PANEL_SCRATCH_BUDGET_BYTES = 64 * 1024 * 1024

_REFUSALS = refusals(
    InvalidRequestError,
    {
        "frame.frame_totals.metric_was_declared": "metric {name!r} was not declared on this source",
        "frame.frame_totals.unit_covariate_column": "unit_frame: covariate column(s) {missing!r} not found in the retained frame; available columns: {columns}",
        "frame.frame_totals.unit_covariate_reserved": "unit_frame: {column!r} is reserved for declared cluster metadata; the declared cluster is {cluster!r}",
        "frame.frame_panel.unit_covariate_column": "unit_frame: covariate {missing!r} is not a column in this panel frame; available columns: {columns}",
        "frame.frame_panel.unit_covariate_varies": "unit_frame: covariate {covariate!r} varies within at least one unit's own rows ({units}); not a per-unit covariate; aggregate it to one value per unit first (e.g. take its pre-exposure value) before declaring it as an adjustment covariate.",
        "frame.frame_totals.moments_metric_undeclared": RefusalSpec(
            "frame.frame_totals.moments_metric_undeclared",
            InvalidRequestError,
            lambda *, names, declared: (
                f"moments rows reference undeclared metric(s) {sorted(names)!r}; "
                f"declared metrics: {sorted(declared)!r}"
            ),
        ),
        "frame.frame_totals.control_group_absent": RefusalSpec(
            "frame.frame_totals.control_group_absent",
            InvalidRequestError,
            lambda *, control, groups: (
                f"control group {control!r} does not appear among the moments rows' "
                f"group_id values {sorted(groups)!r}"
            ),
        ),
        "frame.frame_panel.asof_moments_completed": "asof moments: completed_windows_only=True is contradictory for retention metric {name!r} with unbounded band {band!r}",
    },
)
_raise = raiser(_REFUSALS)


# Null/NaN policy, applied only after every metric/denominator/covariate/uptake
# column is coerced to numeric (_coerce_metric_columns): a null group is not an arm.


def _apply_plan_methods(specs: Sequence[MetricSpec], plan: AnalysisPlan | None) -> list[MetricSpec]:
    if plan is None:
        return list(specs)
    from increment._analysis_config import method_from_spec

    resolved: list[MetricSpec] = []
    for spec in specs:
        binding = plan.entry(spec.name)
        if binding is None:
            resolved.append(spec)
            continue
        updates: dict[str, Any] = {}
        if "decision_method" in binding.model_fields_set:
            updates["decision_method"] = (
                None
                if binding.decision_method is None
                else method_from_spec(binding.decision_method)
            )
        if "sensitivity_methods" in binding.model_fields_set:
            updates["sensitivity_methods"] = tuple(
                method_from_spec(method) for method in binding.sensitivity_methods
            )
        resolved.append(spec.model_copy(update=updates) if updates else spec)
    return resolved


class FrameTotalsSource(SequentialSourceMixin):
    """``MomentSource`` built from a one-row-per-unit frame.

    Returned by :func:`from_unit_summary` / :meth:`from_frame`. Only
    ``"total"`` grain: this shape carries no day axis.

    Construction captures the caller's rows (:func:`_owned_frame`) and reduces
    the moment rows, so later changes to the caller's dataframe reach no read.
    """

    shape: Literal["unit_summary", "unit_panel"] | None = "unit_summary"
    capabilities: frozenset[Grain] = frozenset({"total"})
    operations: frozenset[SourceOperation] = frozenset(
        {"export_moments", "unit_counts", "readout_snapshot"}
    )
    breakouts: tuple[str, ...] = ()

    @property
    def evidence(self) -> EvidenceCapabilities:
        return EvidenceCapabilities(
            kind="unit_summary",
            grains=self.capabilities,
            breakouts=tuple(self.breakouts),
            shape=self.shape,
            operations=self.operations,
            capture="snapshot",
            unit_rows=True,
            raw_outcomes=True,
            method_fit="local",
            compliance_axis=(
                "total"
                if isinstance(self.context.design, Encouragement) and self._uptake is not None
                else "none"
            ),
            count_grains=frozenset(
                {"unit", "cluster"} if self.context.cluster is not None else {"unit"}
            ),
            populations=frozenset({"assigned"}),
            sequential_capture=(
                "construction"
                if getattr(self, "_sequential_snapshot", None) is not None
                else "none"
            ),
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
            available_covariates=frozenset(self._frame.columns),
            assignment_relation="reduced",
            value_scale_overrides=True,
            fixed_triggered=False,
            windowed_breakout_quantiles=True,
            temporal_quantiles=True,
            temporal_clusters=True,
            dimensioned_daily_metrics="any",
        )

    def declaration_identity(self) -> Mapping[str, Any]:
        """Describe frame columns and metric declarations without row values."""
        return {
            "study_id": self.context.study_id,
            "unit": self._unit,
            "group": self._group,
            "exposure_date": self._exposure_date,
            "specs": self._specs,
            "control": self._control,
            "uptake": self._uptake,
            "cluster": self.context.cluster,
            "segment_columns": dict(self._segment_columns),
        }

    def readout_snapshot(
        self,
        *,
        metrics: Sequence[Metric],
        population: Literal["assigned", "triggered"],
        uptake_facts: Sequence[str] = (),
        include_breakouts: bool = False,
        breakouts: Sequence[Any] = (),
        configs: Sequence[Any] | None = None,
        assignment_requests: Sequence[AssignmentRequest] = (),
    ):
        """Enter a readout scope; the rows were captured when the source was built."""
        del (
            metrics,
            population,
            uptake_facts,
            include_breakouts,
            breakouts,
            configs,
            assignment_requests,
        )
        return nullcontext(copy(self))

    # Public constructor signature is the API for frame-backed sources.
    def __init__(  # noqa: PLR0913
        self,
        *,
        frame: nw.DataFrame[Any],
        unit: str,
        group: str,
        moments: list[dict[str, Any]],
        metrics: list[MetricSpec],
        control: str,
        experiment_id: str,
        design: Randomized | Encouragement | Observational,
        plan: CompiledDecisionPlan,
        uptake: str | None = None,
        unassigned: int = 0,
        cluster: str | None = None,
        intervention_grain: Literal["unit", "cluster"] = "unit",
        exposure_date: str | None = None,
        synthesised_metrics: Sequence[Metric] | None = None,
        segment_columns: Mapping[str, str] | None = None,
        moment_failures: Mapping[str, _DeferredRefusal] | None = None,
    ) -> None:
        if intervention_grain == "cluster" and cluster is None:
            refuse(_FRAME_INTERVENTION_GRAIN, intervention_grain=intervention_grain)
        frame = _owned_frame(frame)
        registration = getattr(plan.inference, "registration", None)
        if registration is not None:
            self.breakouts = tuple(sorted({k for c in registration.roster for k, _ in c.segment}))
        if segment_columns is None:
            # Direct construction: read the registered segment labels from the
            # frame's own typed columns, exactly as ``from_frame`` does.
            segment_columns = {}
            _validate_columns(
                frame,
                roles=[(f"registered segment {name!r}", name) for name in self.breakouts],
                metrics=(),
            )
            for dimension in self.breakouts:
                scratch = _scratch_name(frame, "__segment__")
                frame = frame.with_columns(
                    _normalized_breakout_expr(frame, dimension).alias(scratch)
                )
                segment_columns[dimension] = scratch
        self._frame = frame
        self._summary_breakout_source = None
        self._segment_columns: Mapping[str, str] = MappingProxyType(dict(segment_columns))
        self._unit = unit
        self._unit_dtype = frame[unit].dtype
        self._exposure_date = exposure_date
        self._group = group
        self._moments: tuple[Mapping[str, Any], ...] = tuple(
            MappingProxyType(dict(row)) for row in moments
        )
        self._moment_failures = MappingProxyType(dict(moment_failures or {}))
        self._outcome_moments: dict[str, tuple[Mapping[str, Any], ...]] = {}
        self._specs: tuple[MetricSpec, ...] = tuple(metrics)
        self._specs_by_name: Mapping[str, MetricSpec] = MappingProxyType(
            {s.name: s for s in self._specs}
        )
        self._control = control
        self._experiment_id = experiment_id
        self._uptake = uptake
        self._unassigned = unassigned
        self._cluster = cluster
        declared_names = set(self._specs_by_name)
        undeclared = {r["metric"] for r in self._moments if r["metric"] not in declared_names}
        if undeclared:
            _raise(
                "frame.frame_totals.moments_metric_undeclared",
                names=undeclared,
                declared=declared_names,
            )
        self._missing_value_accounts: Mapping[str, MissingValueAccount] = MappingProxyType(
            skip_missing_accounts(frame, self._specs, group=group, cluster=cluster)
        )
        if self._moments and getattr(plan.inference, "registration", None) is None:
            groups = {str(r["group_id"]) for r in self._moments}
            # Every metric skipping all values of an enrolled control leaves no control row.
            control_skipped = all(
                (account := self._missing_value_accounts.get(spec.name)) is not None
                and account.units_by_arm.get(str(control), 0) > 0
                and not account.observed_by_arm.get(str(control))
                for spec in self._specs
            )
            if str(control) not in groups and not control_skipped:
                _raise("frame.frame_totals.control_group_absent", control=control, groups=groups)
        metric_catalog = tuple(
            synthesised_metrics
            if synthesised_metrics is not None
            else [synthesise_metric(s) for s in metrics]
        )
        from increment._analysis_config import resolve_configs

        self._context = SourceContext(
            study_id=experiment_id,
            design=design,
            plan=plan,
            metrics=metric_catalog,
            configs=resolve_configs(
                metric_catalog,
                bindings=None,
                specs=self._specs_by_name,
                methods=None,
                prior=None,
            ),
            cluster=cluster,
            intervention_grain=intervention_grain,
            metric_missingness={name: spec.missing for name, spec in self._specs_by_name.items()},
            metric_outcome_columns=_metric_outcome_columns(self._specs, uptake),
        )
        # Snapshot exact values so later caller mutation cannot change the
        # inferred population while leaving the constructed moments fixed.
        snapshots = {}
        for metric in metric_catalog:
            if getattr(getattr(metric, "winsorization", None), "has_percentile", False):
                raw = nw.from_native(self.unit_frame(metric, outcome_stage="raw"), eager_only=True)
                snapshots[metric.name] = MappingProxyType(
                    {column: tuple(raw[column].to_list()) for column in raw.columns}
                )
        self._raw_winsor_frames = MappingProxyType(snapshots)

        from increment._frame_sequential import capture_frame_totals

        capture_frame_totals(self)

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

    @property
    def summary_breakout_source(self) -> Any | None:
        """Restricted panel reducer used only for whole-window breakouts."""
        return self._summary_breakout_source

    def __repr__(self) -> str:
        names = ", ".join(repr(s.name) for s in self._specs)
        groups = sorted({str(r["group_id"]) for r in self._moments})
        return f"<FrameTotalsSource metrics=[{names}] groups={groups} control={self._control!r}>"

    @property
    def raw_moments(self) -> list[dict[str, Any]]:
        """The per-(metric, group) centered moments, as row mappings.

        Introspection only - the ``MomentSource`` protocol's ``moments()``
        name is a grain-dispatched method (see below), not this property.
        """
        return [dict(row) for row in self._moments]

    def moments(
        self,
        metric: Metric,
        *,
        grain: Grain = "total",
        by: Sequence[str] = (),
        completed_windows_only: bool = False,
        include_covariate: bool = False,
    ) -> list[dict[str, Any]]:
        from increment._evidence_refusals import require_evidence

        require_evidence(self, grain=grain, by=by)
        if getattr(metric, "type", None) == "quantile":
            if getattr(self.design, "mechanism", None) == "observational":
                refuse_observational_quantile(metric)
            refuse(
                SOURCE_QUANTILE_NO_MOMENTS,
                metric=metric.name,
                route="use readouts.run, which routes quantiles automatically",
            )
        if by:
            if self._summary_breakout_source is not None:
                return self._summary_breakout_source.moments(
                    metric,
                    grain=grain,
                    by=by,
                    completed_windows_only=completed_windows_only,
                    include_covariate=include_covariate,
                )
            from increment._evidence_refusals import refuse_breakout

            refuse_breakout(
                self,
                tuple(by),
                (),
                route="use a source with a breakout reducer to retrieve segmented rows",
            )
        if not include_covariate and self._moments and self._declares_scalar_covariate(metric):
            return [dict(r) for r in self._outcome_only_moments(metric)]
        failure = self._moment_failures.get(metric.name)
        if failure is not None:
            failure_spec, context = failure
            refuse(failure_spec, **context)
        return [dict(r) for r in self._moments if r["metric"] == metric.name]

    def _declares_scalar_covariate(self, metric: Metric) -> bool:
        spec = self._specs_by_name.get(metric.name)
        return spec is not None and any(
            method.variance_reduction == "cuped" for method in spec._methods
        )

    def _outcome_only_moments(self, metric: Metric) -> tuple[Mapping[str, Any], ...]:
        """Outcome moments for one metric, without its declared covariate, built on first use."""
        rows = self._outcome_moments.get(metric.name)
        if rows is None:
            rows = tuple(
                MappingProxyType(dict(row))
                for row in _moment_rows(
                    self._frame,
                    group=self._group,
                    metrics=(self._specs_by_name[metric.name],),
                    experiment_id=self._experiment_id,
                    uptake=self._uptake,
                    cluster=self._cluster,
                    select_covariate=False,
                )
            )
            self._outcome_moments[metric.name] = rows
        return rows

    @property
    def available_covariates(self) -> frozenset[str]:
        return frozenset(self._frame.columns)

    def _check_method_covariates(self, metric: str, methods: Sequence[Any]) -> None:
        refuse_outcome_covariates(
            metric,
            self.context.metric_outcome_columns.get(metric, ()),
            method_covariate_names(methods),
            caller="run",
        )
        check_covariate_columns(self._frame, metric, methods)

    def breakout_moments_for_method(
        self, metric: Metric, method: Any, *, by: Sequence[str]
    ) -> ScalarBreakoutRows:
        """Delegate the effective input to the summary's segment reducer."""
        source = self._summary_breakout_source
        if source is None:
            from increment._evidence_refusals import refuse_breakout

            refuse_breakout(
                self,
                tuple(by),
                (),
                route="use a source with a breakout reducer to retrieve segmented rows",
            )
        return source.breakout_moments_for_method(metric, method, by=by)

    def moments_for_method(
        self,
        metric: Metric,
        method: Any,
        *,
        by: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        """Reduce the effective scalar input or reuse compatible outcome moments."""
        if method.variance_reduction == "cuped" and method.covariates is None:
            return self.moments(metric, by=by, include_covariate=True)
        spec = self._spec_for(metric)
        if method.variance_reduction != "cuped" and not any(
            declared.variance_reduction == "cuped" for declared in spec._methods
        ):
            return self.moments(metric, by=by)
        if by:
            from increment._evidence_refusals import refuse_breakout

            refuse_breakout(
                self,
                tuple(by),
                tuple(self.breakouts),
                route="use breakout_moments_for_method() to retain the requested dimensions",
            )
        method_spec = MetricSpec.model_validate(
            {
                **spec.model_dump(),
                "decision_method": method,
                "sensitivity_methods": (),
            }
        )
        if method.variance_reduction == "cuped":
            _enforce_missing_policy(self._frame, (method_spec,), shape="summary")
            declared_scalar = next(
                (declared for declared in spec._methods if declared.variance_reduction == "cuped"),
                None,
            )
            if declared_scalar is not None and method.covariates == declared_scalar.covariates:
                return self.moments(metric, by=by, include_covariate=True)
        if self._cluster is not None:
            _reject_cluster_request(
                (method_spec,), cluster=self._cluster, design=self.design, uptake=self._uptake
            )
        return _moment_rows(
            self._frame,
            group=self._group,
            metrics=(method_spec,),
            experiment_id=self._experiment_id,
            uptake=self._uptake,
            cluster=self._cluster,
        )

    def _spec_for(self, metric: Metric) -> MetricSpec:
        spec = self._specs_by_name.get(metric.name)
        if spec is None:
            _raise("frame.frame_totals.metric_was_declared", name=metric.name)
        return spec

    def unit_frame(
        self,
        metric: Metric,
        *,
        covariates: Sequence[str] = (),
        outcome_stage: Literal["transformed", "raw"] = "transformed",
    ) -> IntoDataFrame:
        """Per-unit rows for *metric*: ``unit_id``, ``group_id``, ``y``, plus
        any requested *covariates* retained on the source panel. A
        ratio metric (``spec.denominator`` set) additionally carries
        ``y_den``, the per-unit denominator - ``y`` alone is the
        NUMERATOR for a ratio metric, never the ratio itself. A caller
        that needs the ratio reads both columns and combines them itself;
        this extends the return shape rather than adding a separate
        accessor because every existing non-ratio caller reads columns by
        name, so an extra ratio-only column is invisible to them.

        This is the unit-grain view used by the IPTW/DML estimators. Requested
        *covariates* are property columns from the original frame (e.g.
        propensity-model features); CUPED inputs are method-owned and requested
        here through the same argument.

        When this source declares ``cluster=``, an aligned ``cluster_id``
        column carries that identity at its ORIGINAL native dtype (never one
        of *covariates* and never a model feature) - absent entirely when no
        cluster is declared. Requesting the declared ``cluster_id`` reuses
        that metadata column; any other covariate with that name refuses.
        Not string-cast here deliberately: canonical
        identity collision detection (two distinct native values that render
        the same string, e.g. the int ``1`` and the str ``"1"``) needs the
        raw native values, which a cast in this layer would already have
        erased.

        The metric's declared null/NaN policy applies here exactly as it
        does to the moments (mirroring ``_apply_spec_missing``'s combined
        predicate over ``y``/``y_den``): ``missing="zero"`` fills both,
        ``missing="skip"`` excludes a row null in either - a quantile or
        observational readout served from this view must see the same
        values the moments path declared, never a raw null the entry
        chokepoint already ruled on.
        """
        spec = self._spec_for(metric)
        if outcome_stage not in ("raw", "transformed"):
            from increment.winsor import winsor_refuse

            winsor_refuse("invalid_state", "Unknown unit outcome stage.")
        snapshots = getattr(self, "_raw_winsor_frames", {})
        if metric.name in snapshots and (outcome_stage == "raw" or not covariates):
            if covariates:
                from increment.winsor import winsor_refuse

                winsor_refuse(
                    "design_unsupported",
                    "Raw winsor snapshots do not support adjustment covariates.",
                )
            out = nw.from_dict(
                {column: list(values) for column, values in snapshots[metric.name].items()},
                backend=self._frame.implementation,
            )
            if outcome_stage == "transformed":
                out, _ = _apply_winsorization(out, spec, key_cols=("group_id",))
                if "y_raw" in out.columns:
                    out = out.drop("y_raw")
            return out.to_native()
        if "cluster_id" in covariates and self._context.cluster != "cluster_id":
            _raise(
                "frame.frame_totals.unit_covariate_reserved",
                column="cluster_id",
                cluster=self._context.cluster,
            )
        missing = [c for c in covariates if c not in self._frame.columns]
        if missing:
            _raise(
                "frame.frame_totals.unit_covariate_column",
                missing=missing,
                columns=sorted(self._frame.columns),
            )
        unit_dtype = self._unit_dtype
        ambiguous_ids = isinstance(unit_dtype, (nw.Object, nw.Categorical, nw.Enum))
        unit_ids = nw.col(self._unit)
        if not ambiguous_ids and unit_dtype != nw.String:
            unit_ids = unit_ids.cast(nw.String)
        exprs = [
            unit_ids.alias("unit_id"),
            nw.col(self._group).alias("group_id"),
            nw.col(spec.y_column).cast(nw.Float64).alias("y"),
        ]
        if spec.denominator is not None:
            exprs.append(nw.col(spec.denominator).cast(nw.Float64).alias("y_den"))
        if self._context.cluster is not None:
            # Keep raw cluster values: `_unit_design`'s `canonical_id_strings` must
            # see int `1` and str `"1"` as distinct native identities, and a string
            # cast here would merge them before the collision check.
            exprs.append(nw.col(self._context.cluster).alias("cluster_id"))
        columns = unit_frame_covariate_columns(tuple(dict.fromkeys(covariates)))
        exprs += [nw.col(c).alias(column) for c, column in columns.items() if c != "cluster_id"]
        out = self._frame.select(*exprs)
        value_cols = ["y"] + (["y_den"] if spec.denominator is not None else [])
        if spec.missing == "zero":
            out = out.with_columns(
                *(nw.col(c).fill_nan(None).fill_null(0.0).alias(c) for c in value_cols)
            )
        elif spec.missing == "skip":
            predicate = nw.col(value_cols[0]).is_null() | nw.col(value_cols[0]).is_nan()
            for c in value_cols[1:]:
                predicate = predicate | nw.col(c).is_null() | nw.col(c).is_nan()
            out = out.filter(~predicate)
        if ambiguous_ids:
            from increment._identity import canonical_id_strings

            identities = canonical_id_strings(out["unit_id"].to_numpy(), what="unit_ids")
            out = out.with_columns(
                nw.new_series("unit_id", identities, dtype=nw.String, backend=out.implementation)
            )
        if outcome_stage == "transformed":
            out, _ = _apply_winsorization(out, spec, key_cols=("group_id",))
            if "y_raw" in out.columns:
                out = out.drop("y_raw")
        return out.to_native()

    def _per_group(self, expr: nw.Expr) -> dict[str, int]:
        """*expr* aggregated over the retained frame, keyed by group label."""
        rows = self._frame.group_by(self._group).agg(expr.alias("__count__"))
        return {str(r[self._group]): int(r["__count__"]) for r in rows.iter_rows(named=True)}

    def unit_counts(self) -> dict[str, int]:
        """Per-group unit counts.

        Counted off the retained one-row-per-unit frame - the enrolled
        population, before any metric's ``missing="skip"`` is applied at
        moment construction. Reading a metric's moment ``n`` instead would
        report that metric's post-skip count and vary with declaration
        order; the enrolled count is what the sample-ratio check needs.
        The clustered branch counts the same retained rows as units, while
        :meth:`cluster_counts` serves the randomization grain there.

        Units excluded via ``on_unassigned="exclude"`` are surfaced under
        the ``UNASSIGNED_LABEL`` key - an accounting entry, not an arm:
        the SRM check reports it without a chi-square degree of freedom
        and no estimate is ever produced for it.
        """
        counts = self._per_group(nw.len())
        if self._unassigned:
            counts[UNASSIGNED_LABEL] = self._unassigned
        return counts

    def missing_value_account(self, metric: Metric) -> MissingValueAccount | None:
        """Enrolled and observed units per arm of a ``missing="skip"`` metric, else None."""
        return self._missing_value_accounts.get(metric.name)

    def cluster_counts(self) -> dict[str, int]:
        """Per-group distinct cluster counts - the randomization grain.

        Counted off the retained frame, which is the enrolled population:
        cluster labels were validated non-null and single-arm at
        construction, so every unit contributes to exactly one arm's count.
        """
        from increment._evidence_refusals import refuse_cluster, require_evidence

        cluster = self._context.cluster
        if cluster is None:
            require_evidence(self, cluster=True)
            refuse_cluster(
                self,
                offered=(),
                route="use a source that retains cluster identities or cluster counts",
            )
        return self._per_group(nw.col(cluster).n_unique())

    def compliance_dates(self) -> Sequence[object]:
        refuse(
            _FRAME_COMPLIANCE_ASOF,
            operation="compliance_dates",
            as_of=None,
            route="build with from_unit_panel",
        )

    def compliance_summary(
        self,
        design: Encouragement,
        *,
        as_of: object | None = None,
        completed_windows_only: bool = False,
    ) -> ComplianceSummary:
        """Design-level uptake sufficient state off the retained enrolled
        frame -- independent of any metric's moments, declaration order,
        count, or missingness policy.
        """
        if completed_windows_only:
            from increment._evidence_types import validate_compliance_completion

            validate_compliance_completion(design, as_of=as_of)
        if as_of is not None:
            refuse(
                _FRAME_COMPLIANCE_ASOF,
                operation="compliance_summary",
                as_of=_safe_error_value(as_of),
                route="build with from_unit_panel for an as-of cohort",
            )
        if self._uptake is None:
            refuse(
                _FRAME_COMPLIANCE_NO_UPTAKE,
                source=type(self).__name__,
                route="construct from_unit_summary with an Encouragement design or uptake=",
            )
        if design != self._context.design:
            refuse(
                _FRAME_COMPLIANCE_DESIGN_MISMATCH,
                source_design=self._context.design.model_dump(mode="json")
                if self._context.design is not None
                else None,
                requested_design=design.model_dump(mode="json")
                if isinstance(design, Encouragement)
                else _safe_error_value(design),
                route="rebuild the source for the requested design",
            )
        rows = _compliance_arm_rows_totals(
            self._frame, group=self._group, uptake=self._uptake, cluster=self._cluster
        )
        return ComplianceSummary(
            study_id=self._experiment_id,
            control_group=str(design.control_group),
            cohort=design.uptake.fact,
            window_days=design.uptake.window_days,
            one_sided=design.one_sided,
            cluster=self._cluster,
            as_of=None,
            arms=tuple(ComplianceArm(**row) for row in rows),
        )

    def export_moments(self, path: str | Path) -> None:
        from increment.sources import export_source_moments

        export_source_moments(self, path, observational_refusal=refuse_observational_quantile)

    def sql(self, *, grain: Grain = "total") -> dict[str, str]:
        from increment._evidence_refusals import refuse_operation

        refuse_operation(
            self,
            "sql",
            tuple(sorted(self.operations)),
            route="use a SQL-backed source for SQL rendering",
        )

    def close(self) -> None:
        pass

    @classmethod
    # Public constructor signature is the API for summary-backed sources.
    def from_frame(  # noqa: PLR0913, PLR0915
        cls,
        frame: IntoDataFrame,
        *,
        unit: str,
        group: str,
        control: str,
        metrics: MetricsArg,
        experiment_id: str = "frame",
        uptake: str | None = None,
        design: Randomized | Encouragement | Observational | None = None,
        plan: AnalysisPlan | None = None,
        on_unassigned: Literal["error", "exclude"] = "error",
        cluster: str | None = None,
        intervention_grain: Literal["unit", "cluster"] = "unit",
        exposure_date: str | None = None,
    ) -> FrameTotalsSource:
        require_eager_frame(frame, constructor="from_unit_summary")
        schema = eager_frame(frame).schema if _metrics_need_schema(metrics) else None
        specs = _apply_plan_methods(
            _coerce_source_metrics(metrics, design=design, schema=schema), plan
        )
        uptake, uptake_role = _resolve_uptake_column(design, uptake)
        _refuse_measured_covariates(specs, design, uptake)
        _reject_windowed_specs(specs)
        synthesised_metrics = [synthesise_metric(s) for s in specs]
        from increment._analysis_config import resolve_configs, validate_scalar_route

        frame_configs = resolve_configs(
            synthesised_metrics,
            bindings=None,
            specs={s.name: s for s in specs},
            methods=None,
            prior=None,
        )
        sequential = plan is not None and plan.inference is not None
        validate_scalar_route(
            frame_configs,
            route="sequential.registration" if sequential else "from_unit_summary",
            representation="registered" if sequential else "unit",
            retained_configs=frame_configs,
            design=design,
        )
        from increment.sequential_source import (
            frame_observation_mapping,
            validate_frame_registration,
        )

        control = canonical_control_for_frame(frame, group, control)
        design = canonical_design_for_frame(frame, group, design)
        design, compiled_plan = _resolve_design_and_plan(
            design,
            control,
            plan,
            synthesised_metrics,
            frame_configs,
            source_id=experiment_id,
            source_mapping=frame_observation_mapping(
                unit=unit, group=group, uptake=uptake, exposure_date=exposure_date
            ),
            transformations=specs,
        )
        registration = getattr(compiled_plan.inference, "registration", None)
        if registration is not None and exposure_date is None:
            refuse(
                _FRAME_SEQUENTIAL_EXPOSURE,
                constructor="from_unit_summary",
                route="pass exposure_date=<column> naming each unit's exposure date or day index",
            )

        validate_frame_registration(
            registration,
            metrics=synthesised_metrics,
            specs=specs,
            design=design,
            configs=frame_configs,
            source_id=experiment_id,
            cluster=cluster,
            source_mapping=frame_observation_mapping(
                unit=unit, group=group, uptake=uptake, exposure_date=exposure_date
            ),
        )
        if cluster is not None:
            _reject_cluster_request(specs, cluster=cluster, design=design, uptake=uptake)
        segment_dimensions = (
            sorted({k for c in registration.roster for k, _ in c.segment})
            if registration is not None
            else []
        )
        nwf = eager_frame(frame)
        roles = [("unit", unit), ("group", group)]
        if exposure_date is not None:
            roles.append(("exposure_date", exposure_date))
        roles.extend((f"registered segment {name!r}", name) for name in segment_dimensions)
        if cluster is not None:
            roles.append(("cluster", cluster))
        if uptake is not None:
            roles.append((uptake_role, uptake))
        _validate_columns(nwf, roles=roles, metrics=specs)
        _refuse_noncanonical_boolean_levels(nwf, registration)
        # Labels are read from the original typed columns, before group or
        # metric coercion can rewrite a column that also serves another role.
        segment_columns: dict[str, str] = {}
        for dimension in segment_dimensions:
            scratch = _scratch_name(nwf, "__segment__")
            nwf = nwf.with_columns(_normalized_breakout_expr(nwf, dimension).alias(scratch))
            segment_columns[dimension] = scratch
        for spec in specs:
            check_covariate_columns(nwf, spec.name, spec._methods)
        nwf = _canonicalize_group_identity(nwf, group)
        metric_columns = sorted(_numeric_metric_columns(specs))
        if uptake is not None:
            metric_columns = sorted({*metric_columns, uptake})
        nwf = _coerce_metric_columns(nwf, metric_columns)
        _validate_frame_boundary(
            nwf, unit=unit, date=None, exposure_date=exposure_date, specs=specs
        )
        if exposure_date is not None:
            _validate_day_grain_columns(nwf, [("exposure_date", exposure_date)])
        # Summary uptake is one value per unit, so it counts no days.
        _validate_exposure_date(
            nwf, unit=unit, exposure_date=exposure_date, specs=specs, design=None
        )
        nwf, unassigned = _resolve_unassigned(
            nwf,
            unit=unit,
            group=group,
            on_unassigned=on_unassigned,
            constructor="from_unit_summary",
        )
        null_exposure = 0
        if exposure_date is not None:
            nwf, null_exposure = _resolve_null_exposure(
                nwf,
                unit=unit,
                exposure_date=exposure_date,
                on_unassigned=on_unassigned,
                constructor="from_unit_summary",
            )
        _reject_duplicate_units(nwf, unit)
        if registration is None:
            _validate_control(nwf, group, control)
        if uptake is not None:
            _validate_uptake_binary(nwf, uptake)
        nwf = _enforce_missing_policy(
            nwf,
            specs,
            shape="summary",
            warn_by=(unit, group),
            defer_scalar_failures=registration is None,
        )
        _validate_conversion_binary(nwf, specs)
        if cluster is not None:
            # A declared cluster-randomization (or encouragement) requires
            # arm purity; a declared observational design carries dependence
            # clusters that may legitimately span both treatment values.
            _validate_cluster_labels(
                nwf,
                cluster=cluster,
                group=group,
                enforce_purity=getattr(design, "mechanism", None) != "observational",
            )

        moment_failures: dict[str, _DeferredRefusal] = {}
        moments = (
            []
            if registration is not None
            else _moment_rows(
                nwf,
                group=group,
                metrics=specs,
                experiment_id=experiment_id,
                uptake=uptake,
                cluster=cluster,
                covariates=_CovariateReduction(failures=moment_failures),
            )
        )
        return cls(
            frame=nwf,
            unit=unit,
            group=group,
            moments=moments,
            moment_failures=moment_failures,
            metrics=specs,
            control=control,
            experiment_id=experiment_id,
            design=design,
            plan=compiled_plan,
            uptake=uptake,
            unassigned=unassigned + null_exposure,
            cluster=cluster,
            exposure_date=exposure_date,
            intervention_grain=intervention_grain,
            synthesised_metrics=synthesised_metrics,
            segment_columns=segment_columns,
        )


def _metric_outcome_columns(
    specs: Sequence[MetricSpec], uptake: str | None
) -> dict[str, frozenset[str]]:
    """The columns each metric's effect is read from: its value, any denominator and the uptake."""
    return {
        spec.name: frozenset(
            column for column in (spec.y_column, spec.denominator, uptake) if column
        )
        for spec in specs
    }


def _refuse_measured_covariates(
    specs: Sequence[MetricSpec],
    design: Randomized | Encouragement | Observational | None,
    uptake: str | None,
) -> None:
    """Refuse a declared CUPED or observational covariate that a metric itself measures."""
    adjustment = design.adjustment.covariates if isinstance(design, Observational) else ()
    outcome = _metric_outcome_columns(specs, uptake)
    for spec in specs:
        refuse_outcome_covariates(
            spec.name,
            outcome[spec.name],
            (*method_covariate_names(spec._methods), *adjustment),
            caller="from_frame",
        )


def _numeric_metric_columns(specs: Sequence[MetricSpec]) -> set[str]:
    columns = {column for spec in specs for column in (spec.y_column, spec.denominator) if column}
    columns.update(
        covariate.name
        for spec in specs
        for method in spec._methods
        for covariate in (method.covariates or ())
        if covariate.kind == "continuous"
    )
    return columns


def _remap_method_covariates(method: Any, columns: Mapping[str, str]) -> Any:
    if not method.covariates:
        return method
    covariates = tuple(
        covariate.model_copy(update={"name": columns[covariate.name]})
        if covariate.name in columns
        else covariate
        for covariate in method.covariates
    )
    return method.model_copy(update={"covariates": covariates})


# Public factory signature is the API for summary-backed sources.
def from_unit_summary(  # noqa: PLR0913
    frame: IntoDataFrame,
    *,
    unit: str,
    group: str,
    control: str,
    metrics: MetricsArg,
    experiment_id: str = "frame",
    uptake: str | None = None,
    design: Randomized | Encouragement | Observational | None = None,
    plan: AnalysisPlan | None = None,
    on_unassigned: Literal["error", "exclude"] = "error",
    cluster: str | None = None,
    intervention_grain: Literal["unit", "cluster"] = "unit",
    exposure_date: str | None = None,
    breakouts: Sequence[str] = (),
) -> FrameTotalsSource:
    """Analyse an experiment from a one-row-per-unit dataframe.

    Parameters
    ----------
    frame : IntoDataFrame
        A narwhals-supported eager frame with one row per unit. A lazy Polars frame
        must be collected first; ibis tables should use
        :func:`increment.from_definitions`.
    unit, group : str
        Columns identifying the unit and its variant label.
    control : str
        Which value of *group* is the control arm; never guessed.
    metrics : Mapping[str, str] | Sequence[MetricSpec | Mapping]
        The terse ``{"revenue": "mean"}`` form or explicit ``MetricSpec``
        objects for covariates and ratio metrics.
    experiment_id : str
        Label carried through to the estimates.
    uptake : str | None
        Binary uptake column for an ``Encouragement`` design; defaults to
        the design's ``UptakeSpec.fact``.
    design : Randomized | Encouragement | Observational | None
        Real construction state, stored on the returned source as
        ``src.design``: omitted, it derives ``Randomized(control_group=
        control)``; given explicitly, its ``control_group`` must agree
        with *control* (refused otherwise) - one control, declared once.
    plan : AnalysisPlan | None
        Resolved against the declared *metrics* (see
        ``increment.plan.compile_decision_plan``) into ``src.plan`` - the
        primary/secondary/guardrail roles and alpha allocation
        downstream estimation reads. Omitted, every metric resolves
        ``role="unassigned"`` and ``src.plan.declared`` is ``False``.
    on_unassigned : {"error", "exclude"}
        Null-*group* policy: refuse (default), or exclude with the count
        surfaced in ``unit_counts()``.
    cluster : str | None
        Randomization-grain column when coarser than *unit*: switches
        every metric to a cluster collapse and cluster-robust variance
        (points unchanged; rejected with CUPED, non-Encouragement
        uptake, quantile, or Encouragement-ratio metrics).
    intervention_grain : {"unit", "cluster"}
        Declares that a policy fit from this source intervenes at the
        whole-*cluster* grain, not the member/unit grain. *cluster* alone
        (a randomization/dependence grain) never implies ``"cluster"``
        here; ``"cluster"`` without a declared *cluster* refuses.
    exposure_date : str | None
        Each unit's exposure date or day index. Sequential inference
        requires it and reveals units in ascending exposure order, ties
        broken by unit id, never in row order. A null exposure follows
        *on_unassigned*.
    breakouts : Sequence[str]
        Unit-stable columns to expose for whole-window breakout readouts.

    Returns
    -------
    FrameTotalsSource
        A ``MomentSource``; feed it to ``increment.readouts.run``.

    Raises
    ------
    ValueError
        Missing/duplicated columns, an absent *control*, group nulls under
        ``on_unassigned="error"``, a non-binary conversion/uptake column,
        or an explicit *design* whose ``control_group`` disagrees with
        *control*.
    """
    if breakouts and cluster is not None:
        refuse(
            _CLUSTER_CAPABILITY,
            cluster=cluster,
            feature="breakout",
            metrics=(),
            uptake=uptake,
            mechanism=getattr(design, "mechanism", "randomized"),
            route="drop cluster= or use a nonclustered source for breakouts",
        )
    source = FrameTotalsSource.from_frame(
        frame,
        unit=unit,
        group=group,
        control=control,
        metrics=metrics,
        experiment_id=experiment_id,
        uptake=uptake,
        design=design,
        plan=plan,
        on_unassigned=on_unassigned,
        cluster=cluster,
        intervention_grain=intervention_grain,
        exposure_date=exposure_date,
    )
    if breakouts:
        registration = getattr(source.plan.inference, "registration", None)
        if registration is not None:
            from increment.sequential_state import sequential_refuse

            sequential_refuse(
                "route.unsupported",
                "unit-summary breakouts do not expose registered sequential segment paths",
            )
        panel_frame = source._frame
        canonical_columns = {"unit_id", "group_id", "ds"}
        remapped_columns: dict[str, str] = {}
        for spec in source._specs:
            for column in spec.source_columns:
                if column in canonical_columns and column not in remapped_columns:
                    remapped_columns[column] = _scratch_name(
                        panel_frame, f"__summary_value_{len(remapped_columns)}__"
                    )
        if source._uptake in canonical_columns and source._uptake not in remapped_columns:
            remapped_columns[source._uptake] = _scratch_name(
                panel_frame, f"__summary_value_{len(remapped_columns)}__"
            )
        if remapped_columns:
            panel_frame = panel_frame.with_columns(
                [nw.col(column).alias(scratch) for column, scratch in remapped_columns.items()]
            )
        panel_specs = []
        for spec in source._specs:
            updates: dict[str, Any] = {}
            if spec.type == "ratio":
                if spec.numerator in remapped_columns:
                    updates["numerator"] = remapped_columns[spec.numerator]
            elif spec.y_column in remapped_columns:
                updates["value_column"] = remapped_columns[spec.y_column]
            if spec.denominator in remapped_columns:
                updates["denominator"] = remapped_columns[spec.denominator]
            if spec.decision_method is not None:
                updates["decision_method"] = _remap_method_covariates(
                    spec.decision_method, remapped_columns
                )
            updates["sensitivity_methods"] = tuple(
                _remap_method_covariates(method, remapped_columns)
                for method in spec.sensitivity_methods
            )
            panel_specs.append(spec.model_copy(update=updates) if updates else spec)
        panel_uptake = remapped_columns.get(source._uptake, source._uptake)
        # One synthetic day serves as both every row's date and every unit's
        # exposure, so an uptake window anchors on that day.
        synthetic_date = _scratch_name(panel_frame, "__summary_day__")
        panel_frame = panel_frame.with_columns(nw.lit(dt.date(2000, 1, 1)).alias(synthetic_date))
        panel = FramePanelSource.from_frame(
            panel_frame.to_native(),
            unit=unit,
            group=group,
            date=synthetic_date,
            exposure_date=synthetic_date,
            control=source._control,
            metrics=panel_specs,
            experiment_id=experiment_id,
            uptake=panel_uptake,
            design=source.design,
            plan=plan,
            breakouts=breakouts,
            on_unassigned=on_unassigned,
            _summary_reducer=True,
        )
        source.breakouts = panel.breakouts
        source._summary_breakout_source = _RestrictedSummaryBreakoutSource(panel, remapped_columns)
    return source


class _RestrictedSummaryBreakoutSource:
    """A total-grain-only view over a summary's private panel reducer."""

    shape: Literal["unit_panel"] = "unit_panel"
    capabilities: frozenset[Grain] = frozenset({"total"})

    @property
    def evidence(self) -> EvidenceCapabilities:
        scalar = self._source.evidence.scalar
        return replace(
            self._source.evidence,
            kind="breakout",
            grains=self.capabilities,
            breakouts=tuple(self.breakouts),
            shape=self.shape,
            operations=self.operations,
            sequential_capture="none",
            available_covariates=self.available_covariates,
            scalar=replace(scalar, method_evidence=False) if scalar is not None else None,
        )

    def __init__(self, source: FramePanelSource, covariate_columns: Mapping[str, str]) -> None:
        self._source = source
        self.operations = source.operations
        self.breakouts = source.breakouts
        self._covariate_columns = MappingProxyType(dict(covariate_columns))

    @property
    def available_covariates(self) -> frozenset[str]:
        return self._source.available_covariates | self._covariate_columns.keys()

    @contextmanager
    def readout_snapshot(
        self,
        *,
        metrics: Sequence[Metric],
        population: Literal["assigned", "triggered"],
        uptake_facts: Sequence[str] = (),
        include_breakouts: bool = False,
        breakouts: Sequence[Any] = (),
        configs: Sequence[Any] | None = None,
        assignment_requests: Sequence[AssignmentRequest] = (),
    ) -> Iterator[_RestrictedSummaryBreakoutSource]:
        with self._source.readout_snapshot(
            metrics=metrics,
            population=population,
            uptake_facts=uptake_facts,
            include_breakouts=include_breakouts,
            breakouts=breakouts,
            configs=configs,
            assignment_requests=assignment_requests,
        ) as source:
            yield _RestrictedSummaryBreakoutSource(source, self._covariate_columns)

    def moments(
        self,
        metric: Metric,
        *,
        grain: Grain = "total",
        by: Sequence[str] = (),
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        from increment._evidence_refusals import require_evidence

        require_evidence(self, grain=grain, by=by)
        return self._source.moments(
            metric,
            grain=grain,
            by=by,
            **kwargs,
        )

    def breakout_moments_for_method(
        self, metric: Metric, method: Any, *, by: Sequence[str]
    ) -> ScalarBreakoutRows:
        return self._source.breakout_moments_for_method(
            metric, _remap_method_covariates(method, self._covariate_columns), by=by
        )

    def _check_method_covariates(self, metric: str, methods: Sequence[Any]) -> None:
        self._source._check_method_covariates(
            metric,
            [_remap_method_covariates(method, self._covariate_columns) for method in methods],
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._source, name)


def _preserve_empty_summary_segments(
    rows: list[dict[str, Any]],
    roster: list[dict[str, Any]],
    *,
    dimension: str,
    metric: str,
    experiment_id: str,
) -> None:
    """Retain missing summary segment/arm cells as zero-count moment rows."""
    if not roster:
        return
    present = {(row[dimension], row["group_id"]) for row in rows}
    zero_fields = (
        "n",
        "successes",
        "ref_y",
        "cy1",
        "cy2",
        "cx1",
        "cx2",
        "cxy",
        "cxden",
        "ref_den",
        "cden1",
        "cden2",
        "cden3",
        "cyden",
        "sum_d",
        "cyd",
        "cy2d",
        "cxd",
        "winsor_n",
        "winsor_n_lower",
        "winsor_n_upper",
    )
    for entry in roster:
        segment, group_id = entry[dimension], entry["group_id"]
        if (segment, group_id) in present:
            continue
        empty = dict(rows[0]) if rows else {}
        empty.update(
            {
                "experiment_id": experiment_id,
                "metric": metric,
                dimension: str(segment),
                "group_id": group_id,
            }
        )
        for column in zero_fields:
            empty[column] = 0
        rows.append(empty)


def _owned_frame(frame: nw.DataFrame[Any]) -> nw.DataFrame[Any]:
    """Return ``frame`` detached from later in-place changes to the caller's dataframe.

    Narwhals wraps the native frame without copying it. A Polars clone shares
    the immutable column buffers, Arrow columns are captured into immutable
    bytes unless they already are, and under pandas 3 copy-on-write a shallow
    copy is independent; other pandas-like frames are copied deeply.
    """
    implementation = frame.implementation
    if implementation.is_pyarrow():
        return _owned_arrow(frame)
    native = frame.to_native()
    if implementation.is_polars():
        return nw.from_native(native.clone(), eager_only=True)
    copy_on_write = implementation.is_pandas() and (
        int(implementation.to_native_namespace().__version__.split(".", 1)[0]) >= 3
    )
    return nw.from_native(native.copy(deep=not copy_on_write), eager_only=True)


# Address ranges of Arrow captures this module made from immutable bytes. An
# entry is removed when its bytes are collected, so it is live exactly while
# the memory it describes is.
_LIVE_ARROW_CAPTURES: dict[int, int] = {}


def _arrow_buffer_is_owned(buffer: pa.Buffer) -> bool:
    """Whether ``buffer`` lies inside memory this module captured itself."""
    if buffer.size == 0:
        return True
    start = buffer.address
    end = start + buffer.size
    captures = _LIVE_ARROW_CAPTURES.copy()
    return any(low <= start and end <= high for low, high in captures.items())


def _arrow_array_is_owned(array: pa.Array) -> bool:
    """Whether every buffer backing ``array`` is memory this module captured."""
    if any(buffer is not None and not _arrow_buffer_is_owned(buffer) for buffer in array.buffers()):
        return False
    if pa.types.is_dictionary(array.type):
        return _arrow_array_is_owned(array.dictionary)
    # Dictionaries nested under another type are not walked, so they are copied.
    return "dictionary<" not in str(array.type)


def _capture_arrow(table: pa.Table) -> pa.Table:
    """Copy ``table`` into immutable bytes whose lifetime this module tracks."""
    sink = pa.BufferOutputStream()
    options = pa.ipc.IpcWriteOptions(compression=None)
    with pa.ipc.new_stream(sink, table.schema, options=options) as writer:
        writer.write_table(table)
    raw = memoryview(sink.getvalue().to_pybytes())
    buffer = pa.py_buffer(raw)
    start = buffer.address
    _LIVE_ARROW_CAPTURES[start] = start + buffer.size
    weakref.finalize(raw, _LIVE_ARROW_CAPTURES.pop, start, None)
    return pa.ipc.open_stream(buffer).read_all()


def _owned_arrow(frame: nw.DataFrame[Any]) -> nw.DataFrame[Any]:
    """Return an Arrow ``frame`` whose columns are memory this module captured.

    Arrow buffers can alias writable NumPy memory the caller keeps mutating, so
    the whole table is copied into immutable bytes unless every column is already
    proven captured. A frame that is already captured is returned unchanged.
    """
    if not frame.implementation.is_pyarrow():
        return frame
    native = frame.to_native()
    if all(_arrow_array_is_owned(chunk) for column in native.columns for chunk in column.chunks):
        return frame
    return nw.from_native(_capture_arrow(native), eager_only=True)


@dataclass(frozen=True, slots=True, eq=False)
class _MomentCacheEntry:
    """A reduction and replayable diagnostics, without retained tracebacks."""

    rows: list[dict[str, Any]]
    failures: dict[str, _DeferredRefusal]
    advisories: tuple[_DeferredAdvisory, ...]

    def rows_for(self, metric_name: str) -> list[dict[str, Any]]:
        """Replay deferred refusals before returning copied rows for one metric."""
        failure = self.failures.get(metric_name)
        if failure is not None:
            failure_spec, context = failure
            refuse(failure_spec, **context)
        return [dict(row) for row in self.rows if row["metric"] == metric_name]


# from_unit_panel: one row per unit per day.


# Windowing/censoring/retention mirror increment.query.builders exactly
# (tests/test_frame_window_parity.py); both share the canonical
# increment._window.resolve_window_days rather than each carrying its own copy.


# Rows alone cannot say whether a unit's absent days are before its exposure or
# after it with no activity, so every day-relative quantity needs a declared date.
_PANEL_EXPOSURE_DATE_ROUTE = (
    "pass exposure_date=<column> naming each unit's exposure date; if every unit was "
    "exposed on the same day, add a column holding that date"
)


class FramePanelSource(SequentialSourceMixin):
    """``MomentSource`` built from a one-row-per-unit-per-day frame.

    Returned by :func:`from_unit_panel` / :meth:`from_frame`. Construction
    captures the caller's rows (:func:`_owned_frame`) and retains the validated
    sparse observations and enrolled identity roster, so later changes to the
    caller's dataframe reach no read. A dense unit x day spine is materialized
    only when a day-grain consumer requests one.

    Offers whole-panel ``"total"`` moments. Independent-day ``"daily"`` and
    cumulative ``"asof"`` moments, and as-of compliance, count days from each
    unit's declared ``exposure_date`` and are offered only when it is given.

    Returned moments and counts are defensive copies.
    """

    shape: Literal["unit_summary", "unit_panel"] | None = "unit_panel"
    scalar_covariate_grains: frozenset[Grain] = frozenset({"total"})
    operations: frozenset[SourceOperation] = frozenset(
        {"export_moments", "unit_counts", "readout_snapshot"}
    )
    #: `from_unit_panel` takes no `cluster=` argument, so this shape never
    #: carries a randomization-cluster column (see `cluster_counts` below).

    @property
    def capabilities(self) -> frozenset[Grain]:
        if self._exposure is None:
            return frozenset({"total"})
        return frozenset({"total", "daily", "asof"})

    @property
    def evidence(self) -> EvidenceCapabilities:
        frame = self._source_frame if self._source_frame is not None else self._sparse_panel
        clocked = self._exposure is not None
        return EvidenceCapabilities(
            kind="unit_panel",
            grains=self.capabilities,
            breakouts=tuple(self.breakouts),
            shape=self.shape,
            operations=self.operations,
            capture="snapshot",
            unit_rows=True,
            raw_outcomes=False,
            method_fit="local",
            compliance_axis="asof" if clocked else "total",
            count_grains=frozenset({"unit"}),
            populations=frozenset({"assigned"}),
            sequential_capture="asof",
            scalar=ScalarEvidenceDeclaration(
                bindings=None,
                moments_only=False,
                recipe_fixed=False,
                recipe_configs=(),
                anonymous_metrics=frozenset(),
                method_evidence=True,
                breakout_evidence=True,
                covariate_grains=self.scalar_covariate_grains,
            ),
            available_covariates=frozenset(frame.columns),
            assignment_relation="reduced",
            grain_route=None if clocked else _PANEL_EXPOSURE_DATE_ROUTE,
            value_scale_overrides=True,
            fixed_triggered=False,
            windowed_breakout_quantiles=True,
            temporal_quantiles=True,
            temporal_clusters=True,
            dimensioned_daily_metrics="any",
        )

    def declaration_identity(self) -> Mapping[str, Any]:
        """Describe panel columns and metric declarations without row values."""
        return {
            "study_id": self._context.study_id,
            "unit_column": self._unit_column,
            "control": self._control,
            "uptake": self._uptake,
            "window_days": self._window_days,
            "specs": self._specs,
            "observation_mapping": dict(self._sequential_mapping),
            "breakouts": self.breakouts,
        }

    @contextmanager
    def readout_snapshot(
        self,
        *,
        metrics: Sequence[Metric],
        population: Literal["assigned", "triggered"],
        uptake_facts: Sequence[str] = (),
        include_breakouts: bool = False,
        breakouts: Sequence[Any] = (),
        configs: Sequence[Any] | None = None,
        assignment_requests: Sequence[AssignmentRequest] = (),
    ):
        """Read one scope from the captured panel and keep its reductions for later exports."""
        del (
            metrics,
            population,
            uptake_facts,
            include_breakouts,
            breakouts,
            configs,
            assignment_requests,
        )
        pinned = copy(self)

        pinned._identity = None
        pinned._moment_rows_cache = {}
        pinned._scalar_cell_failures = None
        yield pinned
        self._identity = pinned._identity
        self._moment_rows_cache = pinned._moment_rows_cache
        self._scalar_cell_failures = pinned._scalar_cell_failures

    # Public constructor signature is the API for frame-backed sources.
    def __init__(  # noqa: PLR0913
        self,
        *,
        panel: nw.DataFrame[Any],
        metrics: list[MetricSpec],
        control: str,
        experiment_id: str,
        design: Randomized | Encouragement | Observational,
        plan: CompiledDecisionPlan,
        group_counts: dict[str, int],
        n_filled: int,
        breakouts: Sequence[str] = (),
        uptake: str | None = None,
        window_days: int | None = None,
        exposure: nw.DataFrame[Any] | None = None,
        observation_end: dt.date | dt.datetime | str | int | float | None = None,
        fact_max_ds: Mapping[str, Any] | None = None,
        sequential_mapping: Mapping[str, object] | None = None,
        unassigned: int = 0,
        synthesised_metrics: Sequence[Metric] | None = None,
        source_frame: nw.DataFrame[Any] | None = None,
        unit_column: str | None = None,
    ) -> None:
        panel = _owned_frame(panel)
        self._sparse_panel = panel
        self._identity: nw.DataFrame[Any] | None = None
        self._identity_ordinal = _scratch_name(panel, "__unit_ordinal__")
        self._value_columns = tuple(
            sorted(
                {c for spec in metrics for c in (spec.y_column, spec.denominator) if c}
                | ({uptake} if uptake is not None else set())
            )
        )
        self._sequential_mapping = MappingProxyType(dict(sequential_mapping or {}))
        if getattr(plan.inference, "registration", None) is not None and not sequential_mapping:
            from increment.sequential_state import sequential_refuse

            sequential_refuse(
                "source.invalid", "registered panels require their original observation mapping"
            )
        self._specs: tuple[MetricSpec, ...] = tuple(metrics)
        self._specs_by_name: Mapping[str, MetricSpec] = MappingProxyType(
            {s.name: s for s in self._specs}
        )
        self._control = control
        self._experiment_id = experiment_id
        self._group_counts: Mapping[str, int] = MappingProxyType(dict(group_counts))
        self._n_filled = n_filled
        self._source_frame = None if source_frame is None else _owned_frame(source_frame)
        self._unit_column = unit_column
        self.breakouts = tuple(breakouts)
        self._uptake = uptake
        self._window_days = window_days
        self._exposure = None if exposure is None else _owned_frame(exposure)
        self._observation_end = observation_end
        self._fact_max_ds: Mapping[str, Any] = MappingProxyType(
            dict(fact_max_ds) if fact_max_ds else {}
        )
        self._unassigned = unassigned
        self._summary_reducer = False
        self._moment_rows_cache: dict[
            tuple[Grain, str | None, bool, str | None, bool], _MomentCacheEntry
        ] = {}
        self._scalar_cell_failures: dict[tuple[str, str, str], _DeferredRefusal] | None = None
        metric_catalog = tuple(
            synthesised_metrics
            if synthesised_metrics is not None
            else [synthesise_metric(s) for s in metrics]
        )
        from increment._analysis_config import resolve_configs

        self._context = SourceContext(
            study_id=experiment_id,
            design=design,
            plan=plan,
            metrics=metric_catalog,
            configs=resolve_configs(
                metric_catalog,
                bindings=None,
                specs={s.name: s for s in metrics},
                methods=None,
                prior=None,
            ),
            cluster=None,
            metric_missingness={spec.name: spec.missing for spec in metrics},
            metric_outcome_columns=_metric_outcome_columns(metrics, uptake),
        )

    def _day_identity(self) -> nw.DataFrame[Any]:
        """Return the complete per-unit roster and a stable positional index."""
        if self._identity is None:
            self._identity = (
                self._sparse_panel.select("unit_id", "group_id", *self.breakouts)
                .unique(subset=["unit_id"], maintain_order=True)
                .with_row_index(self._identity_ordinal)
            )
        return self._identity

    def _declared_exposure(self) -> nw.DataFrame[Any]:
        """The exposure anchor the declaration requires for every day grain."""
        assert self._exposure is not None
        return self._exposure

    def _asof_settings(
        self, *, bounded_dense: bool, by: Sequence[str], completed_windows_only: bool
    ) -> _AsOfSettings:
        """Build the shared as-of reducer settings for this panel."""
        return _AsOfSettings(
            identity=self._day_identity(),
            identity_ordinal=self._identity_ordinal,
            bounded_dense=bounded_dense,
            synthesised=cast("Sequence[Metric]", self._context.metrics),
            experiment_id=self._experiment_id,
            uptake=self._uptake,
            uptake_window_days=self._window_days,
            exposure=self._declared_exposure(),
            completed_windows_only=completed_windows_only,
            observation_end=self._observation_end,
            fact_max_ds=self._fact_max_ds,
            by=by,
        )

    def _observed_days_panel(self) -> nw.DataFrame[Any]:
        """The sparse rows dated on or before the declared observation end."""
        if self._observation_end is None:
            return self._sparse_panel
        labels = self._sparse_panel.get_column("ds").unique().to_list()
        return self._sparse_panel.filter(
            nw.col("ds").is_in(_labels_through(labels, self._observation_end))
        )

    def _observable_through(self, as_of: object) -> object:
        """*as_of*, or the declared observation end when that comes first."""
        end = self._observation_end
        if end is None:
            return as_of
        order = _day_axis_label_order([as_of, end])
        return end if order[end] < order[as_of] else as_of

    def _bounded_day_panel(self) -> tuple[nw.DataFrame[Any], bool]:
        """Select the dense kernel using cell and variable-width identity estimates."""
        identity = self._day_identity()
        panel = self._observed_days_panel()
        days = panel.get_column("ds").n_unique()
        cells = identity.shape[0] * days
        identity_bytes = identity.estimated_size()
        estimated_bytes = cells * (192 + 16 * len(self._value_columns)) + identity_bytes * (
            2 * days + 1
        )
        if estimated_bytes <= _DAY_PANEL_SCRATCH_BUDGET_BYTES:
            return (
                _densify_panel(
                    panel,
                    identity=identity,
                    value_columns=self._value_columns,
                ),
                True,
            )
        return panel, False

    def capture_sequential(self, *, as_of, finalized: bool, previous=None):
        from increment._frame_sequential import capture_frame_panel

        return capture_frame_panel(self, as_of=as_of, finalized=finalized, previous=previous)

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

    def __repr__(self) -> str:
        names = ", ".join(repr(s.name) for s in self._specs)
        groups = sorted(self._group_counts)
        return (
            f"<FramePanelSource metrics=[{names}] groups={groups} "
            f"control={self._control!r} densified_cells={self._n_filled}>"
        )

    @property
    def densified_cells(self) -> int:
        """Count of implicit or observed-null cells requiring zero fill.

        Independent of whether the day spine has been materialized.
        """
        return self._n_filled

    def _breakout_key(self, by: Sequence[str]) -> str | None:
        names = tuple(by)
        if len(names) > 1:
            from increment._evidence_refusals import refuse_breakout

            refuse_breakout(
                self,
                names,
                tuple(self.breakouts),
                route="request one declared breakout dimension at a time",
            )
        if not names:
            return None
        name = names[0]
        return name

    def moments(
        self,
        metric: Metric,
        *,
        grain: Grain = "total",
        by: Sequence[str] = (),
        completed_windows_only: bool = False,
        include_covariate: bool = False,
    ) -> list[dict[str, Any]]:
        from increment._evidence_refusals import require_evidence

        require_evidence(self, grain=grain)
        if (
            grain == "total"
            and self._uptake is not None
            and _resolve_window_days(metric) is not None
        ):
            refuse(
                _FRAME_WINDOWED_ENCOURAGEMENT_TOTAL,
                metric=metric.name,
                route=(
                    "use grain='asof', or compute each unit's windowed value upstream and "
                    "declare it as an unwindowed metric on from_unit_summary"
                ),
            )
        require_evidence(self, by=by)
        breakout = self._breakout_key(by)
        if grain == "daily" and isinstance(metric, RetentionMetric):
            refuse(_FRAME_RETENTION_DAILY, metric=metric.name, route="read the total grain instead")
        if grain == "daily" and isinstance(metric, QuantileMetric):
            refuse(_FRAME_QUANTILE_DAILY, metric=metric.name, route="read the total grain instead")
        if grain == "asof" and isinstance(metric, QuantileMetric):
            refuse(_ASOF_QUANTILE_UNSUPPORTED, metric=metric.name)
        if (
            grain == "total"
            and isinstance(metric, QuantileMetric)
            and getattr(self.design, "mechanism", None) == "observational"
        ):
            refuse_observational_quantile(metric)
        if (
            grain == "asof"
            and completed_windows_only
            and isinstance(metric, RetentionMetric)
            and metric.band[1] is None
        ):
            _raise("frame.frame_panel.asof_moments_completed", band=metric.band, name=metric.name)
        # memoize per grain and breakout, so an M-metric readout does one pass,
        # while independent dimensions retain independent cached rows.
        cache_key = (
            grain,
            breakout,
            completed_windows_only if grain == "asof" else False,
            metric.name if self._summary_reducer else None,
            include_covariate if grain == "total" else False,
        )
        entry = self._moment_rows_cache.get(cache_key)
        if entry is None:
            with _capture_advisories() as advisories:
                synthesised = cast("Sequence[Metric]", self._context.metrics)
                reducer_by = (breakout,) if breakout is not None else ()
                failures: dict[str, _DeferredRefusal] = {}
                if grain in ("daily", "asof"):
                    day_panel, bounded_dense = self._bounded_day_panel()
                if grain == "daily":
                    rows, failures = _daily_moment_rows(
                        day_panel,
                        bounded_dense=bounded_dense,
                        identity=self._day_identity(),
                        identity_ordinal=self._identity_ordinal,
                        metrics=self._specs,
                        synthesised=synthesised,
                        experiment_id=self._experiment_id,
                        exposure=self._declared_exposure(),
                        by=reducer_by,
                    )
                elif grain == "asof":
                    rows, failures = _asof_moment_rows(
                        day_panel,
                        self._specs,
                        self._asof_settings(
                            bounded_dense=bounded_dense,
                            by=reducer_by,
                            completed_windows_only=completed_windows_only,
                        ),
                    )
                else:
                    specs = [self._spec_for(metric)] if self._summary_reducer else self._specs
                    summary_metrics = [metric] if self._summary_reducer else list(synthesised)
                    summary_roster = (
                        self._sparse_panel.select(*reducer_by, "group_id").unique().rows(named=True)
                        if self._summary_reducer and reducer_by and specs[0].missing == "skip"
                        else []
                    )
                    covariates, covariate_failures = self._total_covariates(
                        specs, include=include_covariate
                    )
                    total_panel = (
                        self._observed_panel(specs[0])
                        if self._summary_reducer
                        else self._sparse_panel
                    )

                    def scalar_names(spec: MetricSpec) -> tuple[str, ...]:
                        return tuple(
                            covariate.name
                            for method in spec._methods
                            if method.variance_reduction == "cuped"
                            for covariate in method.covariates or ()
                        )

                    usable_pairs = [
                        (spec, metric)
                        for spec, metric in zip(specs, summary_metrics, strict=True)
                        if not (set(scalar_names(spec)) & covariate_failures.keys())
                    ]
                    usable_specs = [spec for spec, _metric in usable_pairs]
                    usable_synthesised = [metric for _spec, metric in usable_pairs]
                    rows, total_failures = _total_moment_rows(
                        total_panel,
                        usable_specs,
                        synthesised=usable_synthesised,
                        experiment_id=self._experiment_id,
                        uptake=self._uptake,
                        uptake_window_days=self._window_days,
                        exposure=self._exposure,
                        observation_end=self._observation_end,
                        fact_max_ds=self._fact_max_ds,
                        by=reducer_by,
                        covariates=_CovariateReduction(
                            tables=covariates, cell_failures=self._scalar_cell_failures
                        ),
                        select_covariate=include_covariate,
                    )
                    if summary_roster and breakout is not None:
                        _preserve_empty_summary_segments(
                            rows,
                            summary_roster,
                            dimension=breakout,
                            metric=specs[0].name,
                            experiment_id=self._experiment_id,
                        )
                    failures = {
                        spec.name: covariate_failures[name]
                        for spec in specs
                        for name in scalar_names(spec)
                        if name in covariate_failures
                    }
                    failures.update(total_failures)
            entry = _MomentCacheEntry(rows, failures, tuple(advisories))
            self._moment_rows_cache[cache_key] = entry
            _replay_advisories(entry, entry.advisories, already_emitted=True)
        else:
            _replay_advisories(entry, entry.advisories)
        return entry.rows_for(metric.name)

    def _total_covariates(
        self, specs: Sequence[MetricSpec], *, include: bool
    ) -> tuple[dict[str, nw.DataFrame[Any]], dict[str, _DeferredRefusal]]:
        if not include:
            return {}, {}
        covariate_names = {
            covariate.name
            for spec in specs
            if spec.window_days is None and spec.type != "retention"
            for method in spec._methods
            if method.variance_reduction == "cuped"
            for covariate in method.covariates or ()
        }
        covariates: dict[str, nw.DataFrame[Any]] = {}
        failures: dict[str, _DeferredRefusal] = {}
        for name in covariate_names:
            try:
                covariates[name] = self._resolve_panel_covariate(name)
            except InvalidRequestError as exc:
                if exc.code != "frame.frame_panel.unit_covariate_varies":
                    raise
                failures[name] = (_REFUSALS[exc.code], exc.context)
        return covariates, failures

    @property
    def available_covariates(self) -> frozenset[str]:
        frame = self._source_frame if self._source_frame is not None else self._sparse_panel
        return frozenset(frame.columns)

    def _check_method_covariates(self, metric: str, methods: Sequence[Any]) -> None:
        refuse_outcome_covariates(
            metric,
            self.context.metric_outcome_columns.get(metric, ()),
            method_covariate_names(methods),
            caller="run",
        )
        frame = self._source_frame if self._source_frame is not None else self._sparse_panel
        check_covariate_columns(frame, metric, methods)

    def _spec_for(self, metric: Metric) -> MetricSpec:
        spec = self._specs_by_name.get(metric.name)
        if spec is None:
            _raise("frame.frame_totals.metric_was_declared", name=metric.name)
        return spec

    def _observed_panel(self, spec: MetricSpec) -> nw.DataFrame[Any]:
        """The rows *spec* is totalled over: a ``missing="skip"`` metric's observed rows only.

        They are selected before units are totalled, because a sum reads a missing
        value as 0.
        """
        panel = self._sparse_panel
        if spec.missing != "skip":
            return panel
        observed = []
        for column in (spec.y_column, spec.denominator):
            if column is None:
                continue
            observed.append(~nw.col(column).is_null())
            if panel.schema[column] in (nw.Float32, nw.Float64):
                observed.append(~nw.col(column).is_nan())
        return panel.filter(*observed)

    def _unit_total_spec(self, metric: Metric) -> MetricSpec:
        spec = self._spec_for(metric)
        if spec.window_days is not None or spec.type == "retention":
            refuse(
                FRAME_UNIT_FRAME_PANEL,
                metric=metric.name,
                shape="a unit panel",
                route=(
                    "compute each unit's windowed value upstream and declare it as an "
                    "unwindowed metric on from_unit_summary"
                    if spec.window_days is not None
                    else "no frame source serves unit-grain estimators for a retention metric"
                ),
            )
        return spec

    def breakout_moments_for_method(
        self,
        metric: Metric,
        method: Any,
        *,
        by: Sequence[str],
    ) -> ScalarBreakoutRows:
        """Reduce one effective input while retaining segment-local refusals."""
        from increment._evidence_refusals import require_evidence

        require_evidence(self, by=by)
        from increment._analysis_config import overlay_configs

        spec = (
            self._unit_total_spec(metric)
            if method.variance_reduction == "cuped" and method.covariates
            else self._spec_for(metric)
        )
        method_spec = spec.model_copy(update={"decision_method": method, "sensitivity_methods": ()})
        prepared = copy(self)
        prepared._specs = (method_spec,)
        prepared._specs_by_name = {metric.name: method_spec}
        prepared._context = replace(
            self.context,
            metrics=(metric,),
            configs=overlay_configs((metric,), self.context.configs, methods=[method], prior=None),
        )
        prepared._moment_rows_cache = {}
        prepared._scalar_cell_failures = {}
        refusing = tuple(
            covariate for covariate in method.covariates or () if covariate.missing == "refuse"
        )
        if self._summary_reducer and by and refusing:
            from increment._frame_validation import SCALAR_COVARIATE_REFUSALS

            prepared._breakout_key(by)
            population = self._sparse_panel
            for covariate in refusing:
                if covariate.name not in population.columns:
                    population = population.join(
                        self._resolve_panel_covariate(covariate.name), on="unit_id", how="left"
                    )
            for key, partition in population.group_by(list(by)):
                try:
                    _enforce_missing_policy(partition, (method_spec,), shape="summary")
                except InvalidRequestError as exc:
                    if exc.code not in SCALAR_COVARIATE_REFUSALS:
                        raise
                    label = "__null__" if key[0] is None else str(key[0])
                    prepared._scalar_cell_failures[(metric.name, by[0], label)] = (
                        SCALAR_COVARIATE_REFUSALS[exc.code],
                        exc.context,
                    )
        rows = tuple(
            prepared.moments(metric, by=by, include_covariate=method.variance_reduction == "cuped")
        )
        return ScalarBreakoutRows(
            rows,
            tuple(
                (dimension, value, failure_spec, context)
                for (_metric, dimension, value), (
                    failure_spec,
                    context,
                ) in prepared._scalar_cell_failures.items()
            ),
        )

    def moments_for_method(
        self,
        metric: Metric,
        method: Any,
        *,
        by: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        """Reduce the effective scalar input or reuse compatible outcome moments."""
        if method.variance_reduction != "cuped":
            spec = self._spec_for(metric)
            if not any(declared.variance_reduction == "cuped" for declared in spec._methods):
                return self.moments(metric, by=by)
            method_spec = spec.model_copy(
                update={"decision_method": method, "sensitivity_methods": ()}
            )
            rows, failures = _total_moment_rows(
                self._sparse_panel,
                (method_spec,),
                synthesised=(metric,),
                experiment_id=self._experiment_id,
                uptake=self._uptake,
                uptake_window_days=self._window_days,
                exposure=self._exposure,
                observation_end=self._observation_end,
                fact_max_ds=self._fact_max_ds,
                by=by,
            )
            if metric.name in failures:
                failure_spec, context = failures[metric.name]
                refuse(failure_spec, **context)
            return rows
        if method.covariates is None:
            return self.moments(metric, by=by, include_covariate=True)
        if by:
            from increment._evidence_refusals import refuse_breakout

            refuse_breakout(
                self,
                tuple(by),
                tuple(self.breakouts),
                route="use breakout_moments_for_method() to retain the requested dimensions",
            )
        spec = self._unit_total_spec(metric)
        method_spec = MetricSpec.model_validate(
            {
                **spec.model_dump(),
                "decision_method": method,
                "sensitivity_methods": (),
            }
        )
        if self._source_frame is not None:
            _enforce_missing_policy(self._source_frame, (method_spec,), shape="panel")
        covariate_names = tuple(item.name for item in method.covariates or ())
        acquired_columns = unit_frame_covariate_columns(covariate_names)
        admitted = _admit_panel_totals(
            self._sparse_panel,
            self._exposure,
            value_columns=[name for name in (spec.y_column, spec.denominator) if name],
            observation_end=self._observation_end,
        )
        unit_totals = _collapse_to_unit_totals(
            admitted,
            [spec],
            uptake=self._uptake,
            window_days=self._window_days,
            exposure=self._exposure,
        )
        collapsed = unit_totals.frame
        failures = _conversion_total_failures(collapsed, (spec,))
        if metric.name in failures:
            failure_spec, context = failures[metric.name]
            refuse(failure_spec, **context)
        expressions = [
            nw.col("unit_id"),
            nw.col("group_id"),
            nw.col(spec.y_column).cast(nw.Float64).alias("y"),
        ]
        if spec.denominator is not None:
            expressions.append(nw.col(spec.denominator).cast(nw.Float64).alias("y_den"))
        if unit_totals.uptake is not None:
            expressions.append(nw.col(unit_totals.uptake))
        unit_data = collapsed.select(*expressions)
        for name, column in acquired_columns.items():
            unit_data = unit_data.join(
                self._resolve_panel_covariate(name, column=column),
                on="unit_id",
                how="left",
            )
        for covariate in method.covariates or ():
            if covariate.missing == "impute":
                column = acquired_columns[covariate.name]
                full_values = self._resolve_panel_covariate(covariate.name)
                mean_value = _exact_mean(full_values.get_column(covariate.name))
                unit_data = unit_data.with_columns(
                    nw.col(column).fill_null(mean_value).alias(column)
                )
        return _moment_rows(
            unit_data,
            metrics=(method_spec,),
            group="group_id",
            experiment_id=self._experiment_id,
            uptake=unit_totals.uptake,
            covariates=_CovariateReduction(columns=acquired_columns),
            outcome_column="y",
            denominator_column="y_den",
        )

    def unit_frame(
        self,
        metric: Metric,
        *,
        covariates: Sequence[str] = (),
        outcome_stage: Literal["transformed", "raw"] = "transformed",
    ) -> IntoDataFrame:
        """Per-unit rows for an unwindowed, non-retention *metric*
        (mean/ratio/conversion/quantile): the same ``_collapse_to_unit_totals``
        sum ``moments(grain="total")`` already uses, over the same observed rows
        for a ``missing="skip"`` metric, with the same declared
        ``missing``/winsorization policy applied afterward (mirroring
        ``_moment_rows``, which ``moments(grain="total")`` itself feeds
        the identical collapsed frame through -- this method and that
        grain must see the same per-unit ``y``/``y_den`` values), plus any
        requested *covariates* taken from the pre-densification panel --
        one value per unit, refusing by name if a covariate genuinely
        varies across a unit's own rows (including a unit null on some
        rows and set on others: that is not a stable per-unit value
        either). A retention metric, or a windowed metric of any type,
        stays refused by name: a retention row's per-unit value depends
        on evaluating its band against the full day axis, and a windowed
        metric has no per-unit window/censoring concept in this sum --
        compute each unit's windowed value upstream and declare it as an unwindowed
        metric on from_unit_summary. No frame source serves unit-grain estimators
        for a retention metric.
        """
        if outcome_stage == "raw":
            from increment._evidence_refusals import require_evidence

            require_evidence(self, raw_outcomes=True)
        spec = self._unit_total_spec(metric)
        admitted = _admit_panel_totals(
            self._observed_panel(spec),
            self._exposure,
            value_columns=[c for c in (spec.y_column, spec.denominator) if c],
            observation_end=self._observation_end,
        )
        collapsed = _collapse_to_unit_totals(admitted, [spec]).frame
        failures = _conversion_total_failures(collapsed, (spec,))
        if metric.name in failures:
            failure_spec, context = failures[metric.name]
            refuse(failure_spec, **context)
        has_den = spec.denominator is not None
        exprs = [
            nw.col("unit_id"),
            nw.col("group_id"),
            nw.col(spec.y_column).cast(nw.Float64).alias("y"),
        ]
        if has_den:
            exprs.append(nw.col(spec.denominator).cast(nw.Float64).alias("y_den"))
        out = collapsed.select(*exprs)
        out = _apply_spec_missing(out, spec, has_x=False, has_den=has_den)
        out, _winsor_metadata = _apply_winsorization(out, spec, key_cols=("group_id",))
        if "y_raw" in out.columns:
            out = out.drop("y_raw")
        for name, column in unit_frame_covariate_columns(tuple(dict.fromkeys(covariates))).items():
            out = out.join(
                self._resolve_panel_covariate(name, column=column), on="unit_id", how="left"
            )
        return out.to_native()

    def _resolve_panel_covariate(
        self, name: str, *, column: str | None = None
    ) -> nw.DataFrame[Any]:
        """The panel's per-unit value for covariate column *name*, returned
        under *column* (default *name*): constant across a unit's own rows,
        refused by name when it genuinely varies.

        Shared by `unit_frame()`'s ad hoc covariate reads and by
        `moments(grain="total")`'s CUPED wiring, which joins this same
        per-unit frame onto the collapsed unit totals before computing
        centered moments -- one resolution, not two.
        """
        if (
            self._source_frame is None
            or self._unit_column is None
            or name not in self._source_frame.columns
        ):
            _raise(
                "frame.frame_panel.unit_covariate_column",
                missing=name,
                columns=sorted(self._source_frame.columns)
                if self._source_frame is not None
                else [],
            )
        unit_column = self._unit_column
        source = self._source_frame
        # Normalize floating NaNs so missing covariates have the same value
        # representation on every backend.
        if source.schema[name] in (nw.Float32, nw.Float64):
            source = source.with_columns(nw.col(name).fill_nan(None).alias(name))
        count_name = _scratch_name(source, "__n_values__")
        value_name = _scratch_name(source, "__value__")
        per_unit = source.group_by(nw.col(unit_column).alias("unit_id")).agg(
            nw.col(name).first().alias(value_name),
            nw.col(name).n_unique().alias(count_name),
        )
        # Null counts as a value: all-null units are constant, mixed units vary.
        varying = per_unit.filter(nw.col(count_name) > 1)
        if varying.shape[0] > 0:
            _raise(
                "frame.frame_panel.unit_covariate_varies",
                covariate=name,
                units=sorted(varying.get_column("unit_id").to_list(), key=repr)[:5],
            )
        return per_unit.select(nw.col("unit_id"), nw.col(value_name).alias(column or name))

    def unit_day_rows(self, request: Any) -> Iterator[tuple[object, IntoDataFrame]]:
        """Per-unit per-day rows for custom unit comparisons.

        Yields (ds, frame) tuples with per-unit rows and columns ds, unit_id,
        group_id, y, and y_den when the metric has a denominator.
        """
        metric = request.metric
        grain = request.grain

        if grain == "daily":
            spec = self._spec_for(metric)
            day_panel, bounded_dense = self._bounded_day_panel()

            daily_frames = _daily_unit_frames(
                day_panel,
                bounded_dense=bounded_dense,
                identity=self._day_identity(),
                identity_ordinal=self._identity_ordinal,
                spec=spec,
                metric=metric,
                exposure=self._declared_exposure(),
                by=(),
            )
            for ds, frame in daily_frames:
                if ds is None and bounded_dense:
                    grouped = {key[0]: part for key, part in frame.group_by("ds")}
                    from increment._frame_panel import _day_labels

                    for day in _day_labels(day_panel):
                        if day in grouped:
                            yield day, grouped[day]
                else:
                    yield ds, frame
        elif grain == "asof":
            spec = self._spec_for(metric)
            day_panel, bounded_dense = self._bounded_day_panel()
            # Completion policy applies to windowed metrics, which comparisons refuse.
            settings = self._asof_settings(
                bounded_dense=bounded_dense, by=(), completed_windows_only=False
            )

            if bounded_dense:
                from increment._frame_moments import _asof_metric_identity
                from increment._frame_panel import _day_labels

                labels = _day_labels(day_panel)
                metric_identity = _asof_metric_identity(spec, metric, settings, labels)
                metric_panel = day_panel.join(
                    metric_identity.select("unit_id"), on="unit_id", how="semi"
                )
                rows = _asof_unit_rows(
                    metric_panel,
                    spec=spec,
                    metric=metric,
                    by=(),
                    exposure=settings.exposure,
                    uptake=settings.uptake,
                    uptake_window_days=settings.uptake_window_days,
                    completed_windows_only=settings.completed_windows_only,
                    identity_ordinal=settings.identity_ordinal,
                )
                for ds in labels:
                    day_rows = rows.filter(nw.col("ds") == ds)
                    if day_rows.is_empty():
                        continue
                    yield (
                        ds,
                        day_rows.select(
                            "ds",
                            "unit_id",
                            "group_id",
                            "y",
                            *(["y_den"] if spec.denominator is not None else []),
                        ),
                    )
            else:
                # Streaming path: maintain state day-by-day
                settings = self._asof_settings(
                    bounded_dense=False, by=(), completed_windows_only=False
                )
                yield from _asof_stream_frames(
                    day_panel,
                    spec=spec,
                    metric=metric,
                    settings=settings,
                )

    def unit_counts(self) -> dict[str, int]:
        """Enrolled per-group unit counts.

        Units excluded via ``on_unassigned="exclude"`` (a null group label
        or, when *exposure_date* was given, a null exposure date) are
        surfaced under the ``UNASSIGNED_LABEL`` key - an accounting
        entry, not an arm: the SRM check reports it without a chi-square
        degree of freedom and no estimate is ever produced for it.
        """
        counts = dict(self._group_counts)
        if self._unassigned:
            counts[UNASSIGNED_LABEL] = self._unassigned
        return counts

    def cluster_counts(self) -> dict[str, int]:
        from increment._evidence_refusals import CLUSTER_UNAVAILABLE, refuse

        refuse(
            CLUSTER_UNAVAILABLE,
            constructor="FramePanelSource",
            requested="cluster",
            offered=(),
            route="use from_unit_summary with cluster identities",
        )

    def compliance_dates(self) -> Sequence[object]:
        """Panel labels before outcome missingness or completion filters.

        They index an as-of compliance series, which needs a declared
        ``exposure_date``, the same as ``compliance_summary(as_of=...)``.
        """
        if self._exposure is None:
            from increment._evidence_refusals import refuse_operation

            refuse_operation(self, "compliance_series", ("asof",), route=_PANEL_EXPOSURE_DATE_ROUTE)
        return self._observed_days_panel().get_column("ds").unique().to_list()

    def compliance_summary(
        self,
        design: Encouragement,
        *,
        as_of: object | None = None,
        completed_windows_only: bool = False,
    ) -> ComplianceSummary:
        """Design-level uptake sufficient state off the unit x day panel --
        independent of any metric's own y-column, missingness policy, or
        per-day emission gate. *as_of*, when given, matches this source's
        own ``ds`` day-axis values (calendar columns also accept dates, naive
        datetimes and ISO-8601 strings) and freezes the cumulative cohort of units
        exposed through that day, so it needs a declared ``exposure_date``;
        ``None`` reads the declared window in full.
        ``from_unit_panel`` never carries a declared cluster, so the
        returned summary is always unclustered.
        """
        if as_of is not None and self._exposure is None:
            from increment._evidence_refusals import refuse_operation

            refuse_operation(self, "compliance", ("asof",), route=_PANEL_EXPOSURE_DATE_ROUTE)
        if self._uptake is None:
            refuse(
                _FRAME_COMPLIANCE_NO_UPTAKE,
                source=type(self).__name__,
                route="construct from_unit_panel with an Encouragement design or uptake=",
            )
        if design != self._context.design:
            refuse(
                _FRAME_COMPLIANCE_DESIGN_MISMATCH,
                source_design=self._context.design.model_dump(mode="json")
                if self._context.design is not None
                else None,
                requested_design=design.model_dump(mode="json")
                if isinstance(design, Encouragement)
                else _safe_error_value(design),
                route="rebuild the source for the requested design",
            )
        if completed_windows_only:
            from increment._evidence_types import validate_compliance_completion

            validate_compliance_completion(design, as_of=as_of)
        normalized_as_of = _normalize_panel_day(
            self._sparse_panel, date="ds", value=as_of, purpose="compliance"
        )
        rows = _compliance_arm_rows_panel(
            self._sparse_panel,
            uptake=self._uptake,
            window_days=self._window_days,
            exposure=self._exposure,
            as_of=None if as_of is None else self._observable_through(normalized_as_of),
            completed_windows_only=completed_windows_only,
        )
        return ComplianceSummary(
            study_id=self._experiment_id,
            control_group=str(design.control_group),
            cohort=design.uptake.fact,
            window_days=design.uptake.window_days,
            one_sided=design.one_sided,
            cluster=None,
            as_of=as_of,
            arms=tuple(ComplianceArm(**row) for row in rows),
        )

    def export_moments(self, path: str | Path) -> None:
        from increment.sources import export_source_moments

        export_source_moments(self, path, observational_refusal=refuse_observational_quantile)

    def sql(self, *, grain: Grain = "total") -> dict[str, str]:
        from increment._evidence_refusals import refuse_operation

        refuse_operation(
            self,
            "sql",
            tuple(sorted(self.operations)),
            route="use a SQL-backed source for SQL rendering",
        )

    def close(self) -> None:
        pass

    @classmethod
    # Public factory signature is the API for panel-backed sources.
    def from_frame(  # noqa: PLR0913, PLR0915
        cls,
        frame: IntoDataFrame,
        *,
        unit: str,
        group: str,
        date: str,
        control: str,
        metrics: MetricsArg,
        experiment_id: str = "frame",
        uptake: str | None = None,
        design: Randomized | Encouragement | Observational | None = None,
        plan: AnalysisPlan | None = None,
        exposure_date: str | None = None,
        observation_end: dt.date | dt.datetime | str | int | float | None = None,
        breakouts: Sequence[str] = (),
        on_unassigned: Literal["error", "exclude"] = "error",
        _summary_reducer: bool = False,
    ) -> FramePanelSource:
        """Build a source from a one-row-per-unit-per-day dataframe. See :func:`from_unit_panel`."""
        require_eager_frame(frame, constructor="from_unit_panel")
        schema = eager_frame(frame).schema if _metrics_need_schema(metrics) else None
        specs = _apply_plan_methods(
            _coerce_source_metrics(metrics, design=design, schema=schema), plan
        )
        uptake, uptake_role = _resolve_uptake_column(design, uptake)
        _refuse_measured_covariates(specs, design, uptake)
        if isinstance(design, Encouragement):
            retention = [spec.name for spec in specs if spec.type == "retention"]
            if retention:
                from increment.semantics.design import RETENTION_UNDER_ENCOURAGEMENT

                refuse(RETENTION_UNDER_ENCOURAGEMENT, names=retention)
        _reject_covariates(specs)
        synthesised_metrics = [synthesise_metric(s) for s in specs]
        from increment._analysis_config import resolve_configs, validate_scalar_route

        frame_configs = resolve_configs(
            synthesised_metrics,
            bindings=None,
            specs={s.name: s for s in specs},
            methods=None,
            prior=None,
        )
        sequential = plan is not None and plan.inference is not None
        validate_scalar_route(
            frame_configs,
            route="sequential.registration" if sequential else "from_unit_panel",
            representation="registered" if sequential else "unit",
            retained_configs=frame_configs,
            design=design,
        )
        from increment.sequential_source import (
            frame_observation_mapping,
            validate_frame_registration,
        )

        control = canonical_control_for_frame(frame, group, control)
        design = canonical_design_for_frame(frame, group, design)
        sequential_mapping = frame_observation_mapping(
            unit=unit, group=group, uptake=uptake, date=date, exposure_date=exposure_date
        )
        design, compiled_plan = _resolve_design_and_plan(
            design,
            control,
            plan,
            synthesised_metrics,
            frame_configs,
            source_id=experiment_id,
            source_mapping=sequential_mapping,
            transformations=specs,
        )
        registration = getattr(compiled_plan.inference, "registration", None)
        if registration is not None and exposure_date is None:
            refuse(
                _FRAME_SEQUENTIAL_EXPOSURE,
                constructor="from_unit_panel",
                route="pass exposure_date=<column> naming each unit's exposure date or day index",
            )

        validate_frame_registration(
            registration,
            metrics=synthesised_metrics,
            specs=specs,
            design=design,
            configs=frame_configs,
            source_id=experiment_id,
            source_mapping=sequential_mapping,
        )

        if registration is not None:
            registered_dimensions = {k for cell in registration.roster for k, _ in cell.segment}
            breakouts = tuple(sorted(set(breakouts) | registered_dimensions))
        breakouts = _normalize_breakout_names(
            breakouts,
            unit=unit,
            group=group,
            date=date,
            uptake=uptake,
            exposure_date=exposure_date,
            specs=specs,
        )
        nwf = eager_frame(frame)
        roles = [("unit", unit), ("group", group), ("date", date)]
        if uptake is not None:
            roles.append((uptake_role, uptake))
        if exposure_date is not None:
            roles.append(("exposure_date", exposure_date))
        roles.extend((f"breakout {name!r}", name) for name in breakouts)
        _validate_columns(nwf, roles=roles, metrics=specs)
        _refuse_noncanonical_boolean_levels(nwf, registration)
        if not _summary_reducer:
            declarations = [("metric value", spec.y_column) for spec in specs]
            declarations.extend(
                ("metric denominator", spec.denominator)
                for spec in specs
                if spec.denominator is not None
            )
            if uptake is not None:
                declarations.append(("uptake", uptake))
            _validate_panel_declarations(declarations)
        for spec in specs:
            check_covariate_columns(nwf, spec.name, spec._methods)
        nwf = _canonicalize_group_identity(nwf, group)
        metric_columns = sorted(_numeric_metric_columns(specs))
        if uptake is not None:
            metric_columns = sorted({*metric_columns, uptake})
        nwf = _coerce_metric_columns(nwf, metric_columns)
        nwf = _resolve_empty_panel_axis(
            nwf, date=date, exposure_date=exposure_date, observation_end=observation_end
        )
        _validate_frame_boundary(
            nwf, unit=unit, date=date, exposure_date=exposure_date, specs=specs
        )
        _validate_day_grain_columns(
            nwf,
            [("date", date)]
            + ([("exposure_date", exposure_date)] if exposure_date is not None else []),
        )
        observation_end = _normalize_observation_end(nwf, date=date, value=observation_end)
        nwf, unassigned = _resolve_unassigned(
            nwf,
            unit=unit,
            group=group,
            on_unassigned=on_unassigned,
            constructor="from_unit_panel",
        )
        if registration is None:
            _validate_control(nwf, group, control)
        validation = _panel_validation_summary(
            nwf, unit=unit, group=group, date=date, exposure_date=exposure_date, breakouts=breakouts
        )
        if validation.duplicate_days:
            _reject_duplicate_unit_days(nwf, unit, date)
        if validation.multiple_groups:
            _validate_single_group_per_unit(nwf, unit, group)
        _validate_exposure_date(
            nwf,
            unit=unit,
            exposure_date=exposure_date,
            specs=specs,
            design=design,
            constant=not validation.multiple_exposures,
        )
        null_exposure = 0
        late = 0
        if exposure_date is not None:
            nwf, null_exposure = _resolve_null_exposure(
                nwf,
                unit=unit,
                exposure_date=exposure_date,
                on_unassigned=on_unassigned,
                constructor="from_unit_panel",
            )
            if null_exposure and registration is None:
                # The exclusion may have removed an arm entirely - the
                # control check must hold on what is actually analysed.
                _validate_control(nwf, group, control)
            if observation_end is not None:
                # A unit exposed after the observation end is not enrolled.
                nwf, late = _exposed_through(
                    nwf, unit=unit, exposure_date=exposure_date, observation_end=observation_end
                )
                if late and registration is None:
                    _validate_control(nwf, group, control)
        if uptake is not None:
            _validate_uptake_binary(nwf, uptake)
        if not _summary_reducer:
            nwf = _enforce_missing_policy(
                nwf,
                specs,
                shape="panel",
                warn_by=(unit, group),
                defer_scalar_failures=registration is None,
            )
        _validate_conversion_binary(nwf, specs)
        identity = _unit_identity(
            nwf,
            unit=unit,
            group=group,
            breakouts=breakouts,
            summary=validation,
            excluded=bool(null_exposure or late),
        )
        del validation

        value_columns = sorted({c for s in specs for c in (s.y_column, s.denominator) if c})
        if uptake is not None:
            value_columns = sorted({*value_columns, uptake})

        # Only a windowed/retention spec's running-experiment fallback reads
        # this; computed from raw nwf, before densification erases which column had a value.
        # Windowed ratios need a raw freshness bound for both components;
        # densification/zero fill must not make either side appear observed.
        windowed_y_columns = {
            column
            for spec in specs
            if spec.window_days is not None or spec.type == "retention"
            for column in (spec.y_column, spec.denominator)
            if column is not None
        }
        fact_max_ds = (
            _fact_max_observed_dates(nwf, date=date, columns=windowed_y_columns)
            if windowed_y_columns
            else {}
        )

        exposure: nw.DataFrame[Any] | None = None
        if exposure_date is not None:
            exposure = nwf.group_by(nw.col(unit).alias("unit_id")).agg(
                nw.col(exposure_date).alias("__exposure__").min()
            )

        sparse, group_counts, n_filled = _prepare_panel(
            nwf,
            identity=identity,
            unit=unit,
            date=date,
            value_columns=value_columns,
            zero_fill=not _summary_reducer,
            exposure=exposure,
            observation_end=observation_end,
        )

        window_days = design.uptake.window_days if isinstance(design, Encouragement) else None

        source = cls(
            panel=sparse,
            source_frame=nwf,
            unit_column=unit,
            sequential_mapping=sequential_mapping,
            metrics=specs,
            control=control,
            experiment_id=experiment_id,
            design=design,
            plan=compiled_plan,
            group_counts=group_counts,
            n_filled=n_filled,
            breakouts=breakouts,
            uptake=uptake,
            window_days=window_days,
            exposure=exposure,
            observation_end=observation_end,
            fact_max_ds=fact_max_ds,
            unassigned=unassigned + null_exposure,
            synthesised_metrics=synthesised_metrics,
        )
        source._identity = identity.with_row_index(source._identity_ordinal)
        source._summary_reducer = _summary_reducer
        return source


# Public factory signature is the API for panel-backed sources.
def from_unit_panel(  # noqa: PLR0913
    frame: IntoDataFrame,
    *,
    unit: str,
    group: str,
    date: str,
    control: str,
    metrics: MetricsArg,
    experiment_id: str = "frame",
    uptake: str | None = None,
    design: Randomized | Encouragement | Observational | None = None,
    plan: AnalysisPlan | None = None,
    exposure_date: str | None = None,
    observation_end: dt.date | dt.datetime | str | int | float | None = None,
    on_unassigned: Literal["error", "exclude"] = "error",
    breakouts: Sequence[str] = (),
    cluster: str | None = None,
) -> FramePanelSource:
    """Analyse an experiment from a one-row-per-unit-per-day dataframe.

    Parameters
    ----------
    frame : IntoDataFrame
        Eager frame with at most one row per (*unit*, *date*). A lazy Polars frame
        must be collected first; ibis tables should use
        :func:`increment.from_definitions`.
    unit, group, control, cluster : str
        As :func:`from_unit_summary`.
    date : str
        Per-row date column, day-grain; caller owns day bucketing.
    metrics : Mapping[str, str] | Sequence[MetricSpec | Mapping]
        As :func:`from_unit_summary`. An unwindowed mean, ratio or conversion
        metric may declare a CUPED covariate that is constant within each
        unit; a covariate that varies within a unit refuses. Windowed and
        retention metrics refuse a panel covariate: for a windowed metric,
        compute each unit's windowed value upstream and declare it as an
        unwindowed metric on :func:`from_unit_summary`; no frame source
        serves a per-unit retention value, so remove the covariate to run
        retention without CUPED. Sequential CUPED is not
        available from this constructor.
    breakouts : Sequence[str]
        Unit-stable reporting columns; nulls normalize to ``"__null__"``.
    experiment_id : str
        Label carried through to the estimates.
    uptake : str | None
        Binary per-(unit, day) uptake column, collapsed via MAX per unit.
    design : Randomized | Encouragement | Observational | None
        Real construction state, stored on the returned source as
        ``src.design``: omitted, it derives ``Randomized(control_group=
        control)`` (also consulted to derive the uptake column/window);
        given explicitly, its ``control_group`` must agree with *control*
        (refused otherwise) - one control, declared once.
    plan : AnalysisPlan | None
        Resolved against the declared *metrics* (see
        ``increment.plan.compile_decision_plan``) into ``src.plan`` - the
        primary/secondary/guardrail roles and alpha allocation
        downstream estimation reads. Omitted, every metric resolves
        ``role="unassigned"`` and ``src.plan.declared`` is ``False``.
    exposure_date : str | None
        Each unit's day-0 date, the panel's only unit clock. Required for daily
        and as-of grains, a windowed or retention metric, an encouragement
        uptake window, as-of compliance and sequential inference; a panel whose
        units were all exposed on one day declares a column holding that date.
    observation_end : datetime.date | datetime.datetime | str | int | float | None
        Last observed day, in the date column's form (an ISO-8601 string names a
        calendar day). Values dated after it are ignored and units exposed after
        it are not analysed; windowed metrics censor units not mature by it.
    on_unassigned : {"error", "exclude"}
        Null-*group*/exposure-date policy: refuse (default) or exclude.
        Duplicate days and changing assignment/exposure values refuse before
        exposure exclusions; breakout labels need be constant only for retained units.

    Returns
    -------
    FramePanelSource
        A ``MomentSource`` offering ``"total"`` grain, and ``"daily"``/``"asof"``
        grain when *exposure_date* is given.

    Raises
    ------
    ValueError
        Missing/duplicate columns, a timezone-aware date, disallowed
        nulls, a non-binary uptake column, or an explicit *design* whose
        ``control_group`` disagrees with *control*.
    InvalidRequestError
        A windowed or retention metric, or an encouragement uptake window,
        without *exposure_date* (``source.panel.exposure_date``); a sequential
        plan without it (``source.frame.sequential_exposure_date``); an
        *observation_end* that names no day of the date column
        (``source.panel.observation_end``); or a metric
        value, ratio denominator or uptake column is named ``unit_id``,
        ``group_id`` or ``ds`` (``frame.panel.declaration_canonical_collision``).
        Rename that value column. These names remain valid for the unit/group/date
        roles themselves, and ``ds``/``group_id`` remain valid for CUPED-only covariates.
    CapabilityError
        A retention metric read at ``grain="daily"``, or a daily or as-of read
        without *exposure_date* (``evidence.grain_unavailable``).
    """
    if cluster is not None:
        from increment._evidence_refusals import CLUSTER_UNAVAILABLE, refuse

        refuse(
            CLUSTER_UNAVAILABLE,
            constructor="from_frame",
            requested=cluster,
            offered=(),
            route='aggregate to one row per unit and use from_frame(shape="summary", cluster=...)',
        )
    return FramePanelSource.from_frame(
        frame,
        unit=unit,
        group=group,
        date=date,
        control=control,
        metrics=metrics,
        experiment_id=experiment_id,
        uptake=uptake,
        design=design,
        plan=plan,
        exposure_date=exposure_date,
        observation_end=observation_end,
        breakouts=breakouts,
        on_unassigned=on_unassigned,
    )


# Public switchback constructor lives in its own narrow module to keep the
# ordinary panel/summary source implementation independent of contrast code.
from increment.switchback import (  # noqa: E402
    FrameSwitchbackSource,
    SwitchbackAssignmentDiagnostic,
    from_switchback_panel,
)

FrameSwitchbackSource.__module__ = __name__
SwitchbackAssignmentDiagnostic.__module__ = __name__
from_switchback_panel.__module__ = __name__
