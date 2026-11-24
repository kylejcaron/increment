from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal, cast

from increment._analysis_config import UNSET, _Unset, effective_methods
from increment._evidence_types import MetricEvidence, MetricEvidenceRequest, MissingValueAccount
from increment._literals import ValueScale
from increment._readout_request import _raise as _raise_readout_request
from increment.breakout.estimates import EstimateList, LiftEstimates, reject_quantile_metrics
from increment.declarations import Method
from increment.estimation.results import LiftEstimate
from increment.estimation.sequential import (
    SEQUENTIAL_POLICIES,
    AlwaysValid,
    AsymptoticMean,
    MixedFamily,
)
from increment.readouts._common import (
    _raise,
    _refuse_if_no_treatment_arm,
    _refuse_segmented_registration,
    _require_design,
    _sequential_inference,
)
from increment.readouts._design_scope import _config_snapshot
from increment.readouts._encouragement import encouragement_rows
from increment.readouts._evidence import (
    acquire_observational_inputs,
    artifact_provenance,
    load_missing_value_account,
    prior_exclusions,
)
from increment.readouts._metric_rows import load_metric_evidence
from increment.readouts._observational import _estimate_observational
from increment.readouts._randomized import (
    _estimate_randomized_non_secondary,
    _estimate_randomized_secondary_family,
)
from increment.readouts._randomized_scope import _scoped_randomized_results
from increment.readouts._requests import _design_compliance_only
from increment.readouts._run_acquisition import RunAcquisitionOwner, RunAcquisitionRequest
from increment.sources import EvidenceSource

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from increment._analysis_config import ResolvedMetricConfig
    from increment._source_types import _BuiltinMomentSource
    from increment.estimation.inference import Prior
    from increment.kernel.context import EvidenceExecutionContext
    from increment.semantics.models import Metric


# Scheduled decomposition target; public parameter count is the API.
def run(
    src: EvidenceSource,
    *,
    decision_method: Method | _Unset = UNSET,
    sensitivity_methods: Sequence[Method] | _Unset = UNSET,
    prior: Prior | None | _Unset = UNSET,
    metrics: Sequence[str] | None = None,
    by: Sequence[str] = (),
    estimands: Sequence[str] | None = None,
    value_scale: Mapping[str, ValueScale] | None = None,
    _population: Literal["assigned", "triggered"] = "assigned",
    coherence: Literal["captured", "live"] = "captured",
    execution_context: EvidenceExecutionContext | None = None,
) -> LiftEstimates:
    """Whole-window relative lift, one row per (metric, method, non-control arm).

    Design and statistical plan are both read off *src* (``src.design``,
    ``src.plan``) rather than passed in - a `MomentSource` owns both as
    construction state. Every row is stamped with its resolved
    `role` (None only when `src.plan.declared` is False, i.e. no
    `AnalysisPlan` was ever declared).

    On the randomized fixed-horizon-or-sequential path: a primary's alpha
    (compiled procedure ``alpha``, already split evenly across every declared
    primary) is split again across this metric's own non-control arms; a
    guardrail/unassigned metric estimates at its compiled ``alpha`` unsplit. A
    secondary estimates every in-family (metric x arm) cell at the plan's
    nominal `alpha` first; under a fixed-horizon plan those p-values feed
    one `bh_select` across the whole secondary family, and the selected
    cells' intervals are re-estimated (a second pass over the same
    retained moments) at the Benjamini-Yekutieli FCR level; under an
    AlwaysValid plan, registered raw likelihood evidence drives `e_bh_select`.
    Selected intervals are reinverted at the capped FCR allocation from the
    same stopped checkpoint; unselected cells retain their nominal intervals.
    A non-family secondary (explicitly outside the declared family, or a
    quantile metric under an AlwaysValid plan) estimates once at nominal, with no discovery verdict.

    Under Encouragement, dispatches to encouragement_rows, which delegates
    per metric group to estimate_encouragement instead of estimate_lift;
    estimands (default itt/compliance/late) picks which rows to report.
    Registered sequential plans instead evaluate their declared ITT and
    compliance cells; binary-uptake LATE is refused. Fixed-horizon per-metric
    shifted nulls (declared or plan-bound margins) are refused. A primary's alpha splits across
    its own treatment arms, an in-family secondary faces the same
    BH/e-BH selection every other design gets, and the design-level
    compliance row is estimated once at the plan's own alpha. A
    cluster on src uses cluster-level covariance: additive ITT and LATE
    intervals use Welch references, while relative ITT uses fixed-t Fieller
    sets with ``min(K_T - 1, K_C - 1)`` degrees of freedom. These are working
    approximations. Compliance reports the first-stage lift on the absolute
    scale; complier-relative LATE and any CUPED method are refused under a cluster.

    Under Observational, dispatches to estimate_ate (IPTW by default); a
    nonempty by= (per-segment IPTW) raises NotImplementedError. Only the
    absolute axis (a declared/plan-bound margin_abs) and value_scale are
    supported there; a relative-axis margin is refused. value_scale
    switches a metric to reporting the additive ATE in its own units, for
    when relative lift is unidentified because the control mean sits
    within 4 SEs of 0. This path applies the same role machinery the
    randomized path does: a primary's alpha is Bonferroni-split across its
    treatment arms, secondaries join a BH family at ``plan.q`` with
    Benjamini-Yekutieli FCR re-estimation for selected cells, and a
    guardrail keeps its full compiled ``alpha`` outside any family. Each
    metric's moments are reduced once, and a source that owns a snapshot is
    read through one: the arm gate, family size and routing level, estimates
    and FCR re-estimates all come from that one execution.

    Every arm row carries an explicit ``analysis_population`` axis (``assigned`` or
    ``triggered``); rows from distinct populations are separate identities.
    Registered triggered cells that a source cannot estimate are retained as typed
    unavailable rows and make the triggered decision scope incomplete.
    decision_method, sensitivity_methods, and prior are call-wide overrides; without one, each metric
    falls back to its own declared value, then the design default.
    """
    design = _require_design(src, "run")
    prepared = RunAcquisitionOwner.prepare(
        RunAcquisitionRequest(
            source=src,
            decision_method=decision_method,
            sensitivity_methods=sensitivity_methods,
            prior=prior,
            metrics=metrics,
            by=by,
            estimands=estimands,
            value_scale=value_scale,
            request_population=_population,
            design=design,
        )
    )
    selected, configs = prepared.selected, prepared.configs
    if design.mechanism == "observational" and not isinstance(
        src.context.plan.inference, SEQUENTIAL_POLICIES
    ):
        from increment.estimation.adjust import _validate_adjustment_methods
        from increment.readouts._common import _runtime_methods

        for config in configs:
            _validate_adjustment_methods(_runtime_methods(config, design))

    # Raw frames and method-scoped covariates share one capture across the
    # selected metrics, including their common observation horizon.
    # Request validation is complete before capture.
    if not selected and not prepared.scope.execution:
        return _as_collection(
            _label_skipped_populations(
                _run_prepared(
                    RunAcquisitionOwner.loader_for(src),
                    selected,
                    configs,
                    prior=prior,
                    by=by,
                    estimands=estimands,
                    value_scale=value_scale,
                    population=_population,
                    scope_active=False,
                ),
                src,
                selected,
                by=by,
            )
        )
    from uuid import uuid4

    def execute(context: EvidenceExecutionContext) -> LiftEstimates:
        context.validate_observational_streams(src, design)
        with context.borrow(source=src, metrics=selected, configs=configs) as scoped:
            rows = _run_prepared(
                RunAcquisitionOwner.loader_for(scoped),
                selected,
                configs,
                prior=prior,
                by=by,
                estimands=estimands,
                value_scale=value_scale,
                population=_population,
                scope_active=True,
                snapshot_source=src,
            )
        return _as_collection(_label_skipped_populations(rows, src, selected, by=by))

    if execution_context is None:
        context, result = RunAcquisitionOwner.execute(
            src,
            (prepared,),
            run_id=uuid4().hex,
            coherence=coherence,
            shared_capture=False,
            executor=lambda owner: (owner, execute(owner)),
        )
    else:
        context = execution_context
        context.validate_requested_coherence(coherence)
        context.validate_request(src, selected, configs, population=_population)
        uptake = getattr(design, "uptake", None)
        if uptake is not None and (
            estimands is None or {"compliance", "late"}.intersection(estimands)
        ):
            context.validate_uptake_fact(uptake.fact)
        result = execute(context)
    if result.metadata is not None:
        from increment._immutable import _FrozenMapping
        from increment.estimation.readout_types import ReadoutCapture

        result._metadata = result.metadata.model_copy(
            update={
                "coherence": (
                    None if "provider" in context.effective_modes.values() else context.coherence
                ),
                "effective_modes": _FrozenMapping(context.effective_modes),
                "captures": (
                    ReadoutCapture(
                        snapshot_id=context.run_id,
                        coherence=context.coherence,
                        effective_modes=context.effective_modes,
                    ),
                )
                if context.shared_capture
                else result.metadata.captures,
            }
        )
    return result


def _as_collection(rows: list[LiftEstimate]) -> LiftEstimates:
    return rows if isinstance(rows, LiftEstimates) else LiftEstimates(rows)


_SOURCE_LIMITED_POPULATION = "observed-only population; counts not recorded in moments"
# No source counts a segment's or a day's enrolled units, so slice rows say so.
_SEGMENT_LIMITED_POPULATION = "observed-only population; counts not recorded per segment"
_DAY_LIMITED_POPULATION = "observed-only population; counts not recorded per day"


def _observed_population_label(account: MissingValueAccount | None) -> str:
    """Name the observed-only population of a ``missing="skip"`` metric.

    States the metric and, per arm, its observed out of enrolled units. Without an
    account (a moments cube records no enrolled units) the label says so.
    """
    if account is None:
        return _SOURCE_LIMITED_POPULATION
    arms = ", ".join(
        f"{arm} {account.observed_by_arm[arm]} of {account.units_by_arm[arm]} units"
        for arm in sorted(account.units_by_arm)
    )
    return f"observed {account.metric} only ({arms})"


def _skipped_metric_accounts(
    src: EvidenceSource, selected: Sequence[Metric]
) -> dict[str, MissingValueAccount | None]:
    """Each selected ``missing="skip"`` metric's account, None where the source counted none."""
    accounts: dict[str, MissingValueAccount | None] = {}
    for metric in selected:
        account = load_missing_value_account(src, metric)
        if account is not None or src.context.metric_missingness.get(metric.name) == "skip":
            accounts[metric.name] = account
    return accounts


def _with_population_labels[R: list[Any]](rows: R, labels: Mapping[str, str]) -> R:
    """Qualify each non-compliance row of a labelled metric with its population.

    The skip label comes first; an identification restriction already on the row
    (complete-case or overlap trimming) follows it after ``"; "``.
    """
    if not labels:
        return rows
    relabelled = [
        row.model_copy(
            update={"population": label if row.population is None else f"{label}; {row.population}"}
        )
        if (label := labels.get(row.metric)) is not None and row.estimand != "compliance"
        else row
        for row in rows
    ]
    if not isinstance(rows, EstimateList):
        return cast("R", relabelled)
    return cast(
        "R",
        type(rows)(
            relabelled,
            metadata=rows.metadata,
            source=rows.source,
            sequential_snapshot=rows.sequential_snapshot,
            default_backend=rows._default_backend,
        ),
    )


def _label_skipped_populations(
    rows: list[LiftEstimate], src: EvidenceSource, selected: Sequence[Metric], *, by: Sequence[str]
) -> list[LiftEstimate]:
    """Qualify each whole-window row of a ``missing="skip"`` metric with its population.

    Assembly owns the label because observational rows carry no metric evidence; segment rows
    (``by``) and compliance rows are left as estimated.
    """
    if by:
        return rows
    accounts = _skipped_metric_accounts(src, selected)
    return _with_population_labels(
        rows, {name: _observed_population_label(account) for name, account in accounts.items()}
    )


def _label_skipped_slices[R: list[Any]](
    rows: R, src: EvidenceSource, selected: Sequence[Metric], *, label: str
) -> R:
    """Qualify each breakout or day row of a ``missing="skip"`` metric with *label*.

    Applied after scoping, so the label stays out of the rows' source snapshot, as on
    whole-window rows.
    """
    labels = dict.fromkeys(_skipped_metric_accounts(src, selected), label)
    return _with_population_labels(rows, labels)


def _observational_adjustment_identity(src, selected, configs, design, rows, unit_frame_memo):
    from increment._analysis_config import effective_methods

    adjusted_methods = {
        (config.metric.name, method.name)
        for config in configs
        for method in effective_methods(config, design=design)
        if method.name in {"iptw", "dml", "aipw"}
    }
    used = {
        (row.metric, row.method)
        for row in rows
        if row.failure_code is None and (row.metric, row.method) in adjusted_methods
    }
    adjusted = {metric for metric, _method in used}
    if not adjusted:
        return None

    import narwhals as nw

    from increment.estimation.readout_types import StreamingDigest

    identity = {}
    for metric in selected:
        if metric.name not in adjusted:
            continue
        frame = nw.from_native(
            unit_frame_memo(metric, design.adjustment.covariates),
            eager_only=True,
        )
        digest = StreamingDigest()
        rows = sorted(
            frame.iter_rows(named=True),
            key=lambda row: (str(row.get("group_id")), str(row.get("unit_id"))),
        )
        for row in rows:
            digest.update({key: _digestable(value) for key, value in row.items()})
        identity[metric.name] = {
            "columns": tuple(frame.columns),
            "sha256": digest.hexdigest(),
            "n_rows": digest.count,
        }
    return identity


def _digestable(value):
    """Missing covariates arrive as NaN; canonical JSON admits only finite
    numbers, so non-finite floats are encoded as tagged strings."""
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    return value


def _preflight_roster(src, design, population, observed_by_metric=None, base_roster=None):
    if design.mechanism == "observational":
        return None
    from increment.readouts._design_scope import resolve_roster

    return resolve_roster(
        src,
        design,
        population,
        {} if observed_by_metric is None else observed_by_metric,
        base_roster=base_roster,
    )


def _restore_legacy_prior_exclusion(src, configs, plan):
    """Reapply an old wire exclusion only while its bound prior remains active."""
    from increment.decision import MultiplicityFamily

    base_configs = {config.metric.name: config for config in src.context.configs}
    procedures = dict(plan.procedures)
    changed = False
    for config in configs:
        procedure = procedures.get(config.metric.name)
        base = base_configs.get(config.metric.name)
        if (
            config.metric.name not in prior_exclusions(src)
            or procedure is None
            or base is None
            or base.prior is None
            or config.prior is not None
            or not config.prior_is_global
            or procedure.role != "secondary"
            or procedure.family.member
            or not isinstance(procedure.family.family, MultiplicityFamily)
        ):
            continue
        family = procedure.family.model_copy(update={"member": True})
        procedures[config.metric.name] = procedure.model_copy(update={"family": family})
        changed = True
    return plan.model_copy(update={"procedures": procedures}) if changed else plan


def _run_plan_and_roster(src, design, configs, population):
    plan = _restore_legacy_prior_exclusion(src, configs, src.context.plan)
    if isinstance(plan.inference, SEQUENTIAL_POLICIES):
        return plan, None
    return plan, _preflight_roster(src, design, population)


def _load_encouragement_evidence(
    src, selected, configs, design, by, *, population, scope_active, enrollment_counts
):
    config_by_metric = {config.metric.name: config for config in configs}
    return {
        metric.name: load_metric_evidence(
            src,
            MetricEvidenceRequest(
                metric=metric,
                control_group=design.control_group,
                by=tuple(by),
                methods=tuple(effective_methods(config_by_metric[metric.name], design=design)),
                population=population,
            ),
            scope_active=scope_active,
            enrollment_counts=enrollment_counts,
        )
        for metric in selected
    }


def _run_prepared(  # noqa: PLR0915
    src: _BuiltinMomentSource,
    selected: Sequence[Metric],
    configs: Sequence[ResolvedMetricConfig],
    *,
    prior: Prior | None | _Unset,
    by: Sequence[str],
    estimands: Sequence[str] | None,
    value_scale: Mapping[str, ValueScale] | None,
    population: Literal["assigned", "triggered"],
    scope_active: bool = False,
    snapshot_source: Any = None,
) -> list[LiftEstimate]:
    """Estimate a validated request inside its source-owned snapshot lifetime."""
    design = _require_design(src, "run")
    plan, preflight_roster = _run_plan_and_roster(src, design, configs, population)

    if isinstance(plan.inference, SEQUENTIAL_POLICIES):
        from increment._sequential_readouts import sequential_readout
        from increment.estimation.readout_types import cell_advisories
        from increment.readouts._evidence import current_source_snapshot
        from increment.readouts._sequential_scope import scope_sequential_results

        _refuse_segmented_registration(plan.inference)
        snapshot = current_source_snapshot(src if snapshot_source is None else snapshot_source)
        from dataclasses import replace

        selected_names = {config.metric.name for config in configs}
        sequential_configs = (
            *configs,
            *(
                replace(
                    config,
                    sensitivity_methods=(),
                    source_methods=(config.decision_method,),
                )
                for config in src.context.configs
                if config.metric.name not in selected_names
            ),
        )
        rows, advisories = sequential_readout(
            src,
            metrics=selected,
            estimands=estimands,
            snapshot=snapshot,
            _include_unrequested=True,
            configs=sequential_configs,
        )
        return scope_sequential_results(
            src,
            rows,
            snapshot,
            base_roster=preflight_roster,
            metrics=[metric.name for metric in selected],
            estimands=estimands,
            configs=sequential_configs,
            advisories=cell_advisories(rows, advisories),
        )
    call_prior = cast("Prior | None", None if prior is UNSET else prior)
    cluster = src.context.cluster
    if design.mechanism == "encouragement":
        if value_scale:
            _raise("readout.encouragement.value_scale")
        if isinstance(plan.inference, SEQUENTIAL_POLICIES):
            _raise("readout.sequential_inference_supported")
        compliance_only = _design_compliance_only(src.context, estimands)
        if by and compliance_only:
            _raise_readout_request("readout.run.segment_unsupported", metric="uptake")
        rows_by_metric: dict[str, list[Mapping[str, Any]]] = {}
        evidence_by_metric: dict[str, MetricEvidence] = {}
        if not compliance_only:
            reject_quantile_metrics(
                selected,
                "run() under an encouragement design",
                reason="estimate_encouragement consumes mean-based group_summary moments, "
                "which a quantile metric has none of",
                remedy="Drop the encouragement design or the quantile metric.",
            )
            evidence_by_metric = _load_encouragement_evidence(
                src,
                selected,
                configs,
                design,
                by,
                population=population,
                scope_active=scope_active,
                enrollment_counts=None if preflight_roster is None else preflight_roster.counts,
            )
            rows_by_metric = {
                name: list(evidence.rows) for name, evidence in evidence_by_metric.items()
            }
            if selected:
                _refuse_if_no_treatment_arm(
                    {
                        str(row["group_id"])
                        for rows in rows_by_metric.values()
                        for row in rows
                        if row.get("group_id") is not None
                    },
                    design.control_group,
                    preflight_roster,
                )
                preflight_roster = _preflight_roster(
                    src,
                    design,
                    population,
                    {
                        metric: {
                            str(row["group_id"])
                            for row in metric_rows
                            if row.get("group_id") is not None
                        }
                        for metric, metric_rows in rows_by_metric.items()
                    },
                    preflight_roster,
                )
        from increment.readouts._design_scope import (
            encouragement_expected,
            scope_design_results,
        )

        capture: dict[str, Any] = {}
        rows = encouragement_rows(
            src=src,
            metrics=selected,
            rows_by_metric=rows_by_metric,
            configs=configs,
            evidence_by_metric=evidence_by_metric,
            design=design,
            plan=plan,
            estimands=estimands,
            population=population,
            cluster=cluster,
            caller="run() under an encouragement design",
            capture=capture,
        )
        observed = {
            name: {str(row["group_id"]) for row in metric_rows if row.get("group_id") is not None}
            for name, metric_rows in rows_by_metric.items()
        }
        summary = capture.get("compliance_summary")
        if summary is not None:
            observed["uptake"] = {arm.group_id for arm in summary.arms}
        return scope_design_results(
            src,
            design,
            plan,
            rows,
            capture.get("computations", []),
            configs=configs,
            population=population,
            estimands=estimands,
            expected_for=lambda arms: encouragement_expected(
                selected,
                configs,
                design,
                plan,
                estimands=estimands,
                arms=arms,
                cluster=cluster,
            ),
            evidence_rows=rows_by_metric,
            method_evidence=evidence_by_metric,
            observed_by_metric=observed,
            compliance_summary=summary,
            base_roster=preflight_roster,
            request_extra={
                "metrics": [
                    m.model_dump(mode="json") for m in sorted(selected, key=lambda m: m.name)
                ],
                "configs": [
                    _config_snapshot(config, design)
                    for config in sorted(configs, key=lambda c: c.metric.name)
                ],
            },
        )
    if design.mechanism == "observational":
        from increment.readouts._design_scope import (
            observational_expected,
            resolve_roster,
            scope_design_results,
        )

        # The one moments reduction per metric: it gates on a treatment arm, and sizes every
        # family and routing level, and every estimate and FCR re-estimate reads it.
        evidence, unit_frame_memo = acquire_observational_inputs(
            src, selected, population=population
        )
        enrollment = None
        if selected:
            observed = set().union(*(evidence.arms(metric) for metric in selected))
            # Without an observed contrast, enrollment counts tell an empty enrollment from
            # enrolled arms none of whose outcomes were observed.
            if not observed - {str(design.control_group)}:
                enrollment = resolve_roster(src, design, population, {})
            _refuse_if_no_treatment_arm(observed, design.control_group, enrollment)
        observed_by_metric = {m.name: set(evidence.arms(m)) for m in selected}
        # The scope's roster, resolved before estimation so a secondary family is sized by
        # every arm the scope lists, not only the arms each metric observed.
        roster = resolve_roster(src, design, population, observed_by_metric, base_roster=enrollment)
        obs_computations: list[Any] = []
        rows = _estimate_observational(
            src,
            selected,
            configs,
            design,
            plan,
            value_scale=value_scale,
            call_prior=call_prior,
            evidence=evidence,
            unit_frame_memo=unit_frame_memo,
            roster=roster,
            computations=obs_computations,
        )
        return scope_design_results(
            src,
            design,
            plan,
            rows,
            obs_computations,
            configs=configs,
            population=population,
            expected_for=lambda arms: observational_expected(
                selected, configs, design, plan, value_scale=value_scale, arms=arms
            ),
            evidence_rows=evidence.rows,
            observed_by_metric=observed_by_metric,
            base_roster=roster,
            request_extra={
                "metrics": [
                    m.model_dump(mode="json") for m in sorted(selected, key=lambda m: m.name)
                ],
                "configs": [
                    _config_snapshot(config, design)
                    for config in sorted(configs, key=lambda c: c.metric.name)
                ],
                "value_scale": value_scale,
                "adjustment_input_identity": _observational_adjustment_identity(
                    src, selected, configs, design, rows, unit_frame_memo
                ),
            },
        )
    if value_scale:
        _raise("readout.value_scale_randomized_absolute")
    effective_inference: AsymptoticMean | AlwaysValid | MixedFamily | None = _sequential_inference(
        plan
    )
    advisory_seen: set[tuple[object, ...]] = set()
    observed_arms: set[str] = set()
    observed_by_metric: dict[str, set[str]] = {}
    evidence_by_metric = {}
    computations: list[Any] = []
    # Every arm the counts enroll a unit in is a cell of each metric's family and alpha split,
    # whether or not that metric's moments read observed it.
    counted_arms = () if preflight_roster is None else preflight_roster.counted_arms
    out, secondary_entries, computations = _estimate_randomized_non_secondary(
        src,
        selected,
        configs,
        design,
        plan,
        by=by,
        population=population,
        effective_inference=effective_inference,
        advisory_seen=advisory_seen,
        observed_arms=observed_arms,
        computations=computations,
        observed_by_metric=observed_by_metric,
        evidence_by_metric=evidence_by_metric,
        scope_active=scope_active,
        counted_arms=counted_arms,
        enrollment_counts=None if preflight_roster is None else preflight_roster.counts,
    )
    secondary_out = _estimate_randomized_secondary_family(
        src,
        secondary_entries,
        design,
        plan,
        by=by,
        population=population,
        effective_inference=effective_inference,
        advisory_seen=advisory_seen,
        observed_arms=observed_arms,
        computations=computations,
        observed_by_metric=observed_by_metric,
        evidence_by_metric=evidence_by_metric,
        scope_active=scope_active,
        counted_arms=counted_arms,
    )
    out.extend(secondary_out)
    if selected:
        _refuse_if_no_treatment_arm(observed_arms, design.control_group, preflight_roster)
    order = {metric.name: i for i, metric in enumerate(selected)}
    out.sort(key=lambda row: order[row.metric])
    identity_source = src if snapshot_source is None else snapshot_source
    identity_plan = _restore_legacy_prior_exclusion(
        identity_source, configs, identity_source.context.plan
    )
    return _scoped_randomized_results(
        src,
        selected,
        configs,
        design,
        plan,
        out,
        computations,
        observed_by_metric,
        evidence_by_metric,
        artifact_provenance(src),
        population,
        preflight_roster,
        identity_source=identity_source,
        identity_plan=identity_plan,
    )


def arm_moments(
    src: EvidenceSource,
    *,
    decision_method: Method | _Unset = UNSET,
    sensitivity_methods: Sequence[Method] | _Unset = UNSET,
    prior: Prior | None | _Unset = UNSET,
    metrics: Sequence[str] | None = None,
    by: Sequence[str] = (),
    estimands: Sequence[str] | None = None,
    value_scale: Mapping[str, ValueScale] | None = None,
    population: Literal["assigned", "triggered"] = "assigned",
    coherence: Literal["captured", "live"] = "captured",
    execution_context: EvidenceExecutionContext | None = None,
) -> list[LiftEstimate]:
    """Run the existing parallel arm-moment readout implementation."""
    return run(
        src,
        decision_method=decision_method,
        sensitivity_methods=sensitivity_methods,
        prior=prior,
        metrics=metrics,
        by=by,
        estimands=estimands,
        value_scale=value_scale,
        _population=population,
        coherence=coherence,
        execution_context=execution_context,
    )
