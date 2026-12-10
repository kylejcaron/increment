from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, cast

from increment._analysis_config import effective_methods
from increment._labels import MIXED_ASSIGNMENT_LABEL, UNASSIGNED_LABEL
from increment._readout_request import _raise as _raise_readout_request
from increment._window import resolve_window_days
from increment.compatibility import Unsupported, refuse_unsupported
from increment.declarations import Method, freeze
from increment.errors import (
    IncrementWarning,
    InvalidRequestError,
    RefusalSpec,
    UnsupportedRequestError,
    WarningSpec,
    raiser,
    refusals,
    warn,
)
from increment.estimation.adjust import ESTIMATION_ADJUST_ESTIMATE_ATE_EVERY
from increment.estimation.assignment_integrity import (
    ALLOCATION_MISSING_OR_NONCONSTANT_REFUSAL,
    ALLOCATION_SCHEME_MISSING_REFUSAL,
)
from increment.estimation.encouragement import (
    ESTIMATION_ENCOURAGEMENT_UNKNOWN_ESTIMAND_SUPPORTED,
    READOUT_ENCOURAGEMENT_VALUE_SCALE,
)
from increment.estimation.readout_types import (
    LEARNED_PRIOR_COVERAGE_INCOMPLETE,
    LEARNED_PRIOR_COVERAGE_UNKNOWN,
)
from increment.estimation.results import LiftEstimate
from increment.estimation.sequential import (
    SEQUENTIAL_POLICIES,
    AlwaysValid,
    AsymptoticMean,
    MixedFamily,
)
from increment.semantics.design import Encouragement
from increment.semantics.models import RelativeHistoricalSpec
from increment.sources import EvidenceSource

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from increment._analysis_config import ResolvedMetricConfig
    from increment._evidence_types import LikelihoodCoverage
    from increment.decision import CompiledDecisionPlan
    from increment.readouts._design_scope import ResolvedRoster
    from increment.semantics.design import Observational, Randomized
    from increment.semantics.models import Metric


# Reasons a Fieller joint construction records when its set is unavailable;
# every other relative refusal sits on an ordinary additive Wald row.
_JOINT_UNAVAILABLE_REASONS = frozenset(
    {"joint_covariance_indefinite", "joint_covariance_unrepresentable", "zero_relative_variance"}
)


def _joint_relative_rows(rows: Sequence[LiftEstimate], *, metric: str | None = None) -> bool:
    """Joint decision rows use actual FCR alpha, not the legacy central
    equivalent. A row whose relative projection was withheld for a
    nonpositive arm mean or an unrepresentable relative scale is an ordinary
    additive Wald result (never a joint/Fieller construction, which is
    inherently two-sided), so it must not force two-sided re-estimation on
    its metric's other, healthy, directional arms.
    """
    return any(
        row.method_role == "decision"
        and row.estimand == "itt"
        and (metric is None or row.metric == metric)
        and (
            row.relative_confidence_set is not None
            or row.relative_unavailable_reason in _JOINT_UNAVAILABLE_REASONS
        )
        for row in rows
    )


Renderer = Callable[..., str]


_REFUSALS = refusals(
    InvalidRequestError,
    {
        "readout.alwaysvalid_under_encouragement": "{method}: AlwaysValid under an encouragement design requires completed_windows_only=True so repeated looks use finalized observations",
        "readout.completed_encouragement_inference": "{method}: completed encouragement inference requires bounded outcome and uptake windows; unbounded metrics={unbound!r}, uptake_window_days={uptake_window_days!r}",
        "readout.value_scale_names": "value_scale= names metrics this source does not report on this call: {unknown_value_scale!r} (selected: {metric_names!r}); refusing rather than silently dropping the request",
        "readout.sequential_inference_supported": RefusalSpec(
            "readout.sequential_inference_supported",
            UnsupportedRequestError,
            template="sequential inference is not supported on the whole-window run() entry point under an encouragement design; for sequential monitoring of an encouragement rollout, use asof_lift() instead, which carries time-uniform intervals on its ITT and compliance rows (binary-uptake LATE has no sequential interval; request estimands=('itt',) or ('compliance',)); declare inference=InferenceSpec(kind='always_valid', registration=...) on the source's AnalysisPlan (asof_lift() reads it from there, not a call kwarg)",
        ),
        "readout.value_scale_randomized_absolute": RefusalSpec(
            "readout.value_scale_randomized_absolute",
            UnsupportedRequestError,
            template="value_scale= is an observational-only reporting selector; the randomized path already reports the absolute axis (abs_diff/abs_se/abs_lb/abs_ub) on every row, and a row whose relative scale is undefined (a non-positive arm mean) is decided on that additive axis automatically.",
        ),
        "readout.metric_declare_non": RefusalSpec(
            "readout.metric_declare_non",
            UnsupportedRequestError,
            template="metric(s) {combined} declare a non-inferiority margin (Metric.margin/margin_abs, or a plan-bound ExperimentMetric.margin), but a per-metric shifted null is not built for the as-of encouragement view; run() applies the margin to the whole-window ITT row, or declare a one-sided plan alternative for a test against null_lift=0.0",
        ),
        "readout.srm_source_declared": "srm() requires a source with a declared design; this source was constructed without one (design=None). Pass design= at construction (or control=/control_group= to derive Randomized).",
        "integrity.allocation_missing_or_nonconstant": ALLOCATION_MISSING_OR_NONCONSTANT_REFUSAL,
        "integrity.allocation_scheme_missing": ALLOCATION_SCHEME_MISSING_REFUSAL,
        "readout.roster.undeclared_observed_arms": RefusalSpec(
            "readout.roster.undeclared_observed_arms",
            InvalidRequestError,
            template=(
                "allocation declares arms {declared_arms!r} but source assignment evidence "
                "contains undeclared arms {undeclared_arms!r} for population "
                "{analysis_population!r}; declare every assigned arm in allocation, or omit "
                "allocation to use source-observed arms"
            ),
            keys=frozenset({"declared_arms", "undeclared_arms", "analysis_population"}),
        ),
        "readout.scope.invalid_axis": RefusalSpec(
            "readout.scope.invalid_axis",
            InvalidRequestError,
            template="readout scope received unsupported {axis}={value!r}",
        ),
        "readout.scope.cell_unresolved": RefusalSpec(
            "readout.scope.cell_unresolved",
            InvalidRequestError,
            template="expected readout cell has neither an estimate nor a failure: {cell!r}",
        ),
        "readout.scope.cell_incomplete": RefusalSpec(
            "readout.scope.cell_incomplete",
            InvalidRequestError,
            template="cannot project incomplete readout cell: {cell!r}",
        ),
        "readout.scope.metric_undeclared": RefusalSpec(
            "readout.scope.metric_undeclared",
            InvalidRequestError,
            template="readout row names metric {metric!r}, which the metrics in scope {declared!r} do not declare",
        ),
    },
)

_REFUSALS["estimation.encouragement.unknown_estimand_supported"] = (
    ESTIMATION_ENCOURAGEMENT_UNKNOWN_ESTIMAND_SUPPORTED
)

_REFUSALS["estimation.adjust.estimate_ate_every"] = ESTIMATION_ADJUST_ESTIMATE_ATE_EVERY

_REFUSALS["readout.encouragement.value_scale"] = READOUT_ENCOURAGEMENT_VALUE_SCALE


_raise = raiser(_REFUSALS)

_WARNINGS: dict[str, WarningSpec] = {}


def _register_warning(
    code: str, warning_type: type[IncrementWarning], render: Renderer
) -> WarningSpec:
    spec = WarningSpec(code, warning_type, render)
    _WARNINGS[code] = spec
    return spec


def _warn(code: str, /, *, stacklevel: int = 2, **context: object) -> None:
    # +1 absorbs this helper's own frame; errors.warn() absorbs its own via
    # its internal stacklevel + 1, so call sites keep their original literal.
    warn(_WARNINGS[code], stacklevel=stacklevel + 1, context=context)


_register_warning(
    "readouts.run.cell_refused",
    IncrementWarning,
    lambda *, metric_name, group_id, method_name, reason: (
        f"run: metric={metric_name!r} group_id={group_id!r} "
        f"method={method_name!r}; {reason}; cell refused."
    ),
)


_register_warning(
    "readouts.breakout.segment_no_control_arm",
    IncrementWarning,
    lambda *, dimension, value, control_group: (
        f"breakout: segment {dimension}={value!r} has no "
        f"'{control_group}' control arm for any metric; skipped."
    ),
)


def _sequential_inference(plan: CompiledDecisionPlan):
    """Return the optional sequential runtime object; fixed is a sentinel."""
    return plan.inference if isinstance(plan.inference, SEQUENTIAL_POLICIES) else None


def _refuse_segmented_registration(inference: AsymptoticMean | AlwaysValid | MixedFamily) -> None:
    """Only breakout() reports a segmented roster: its rows carry each cell's
    segment and exploratory role, which whole-window and as-of rows cannot."""
    if any(cell.segment for cell in inference.registration.roster):
        from increment.sequential_state import sequential_refuse

        sequential_refuse(
            "route.unsupported",
            "segmented registrations require breakout() so segment identities are retained",
        )


def _require_design(src: EvidenceSource, view: str) -> Randomized | Encouragement | Observational:
    design = src.context.design
    if design is None:
        _raise_readout_request("readout.design.required", view=view)
    return design


def _runtime_methods(
    config: ResolvedMetricConfig,
    design: Randomized | Encouragement | Observational,
) -> list[Method]:
    return list(effective_methods(config, design=design))


def _runtime_method_roles(
    methods: Sequence[Method],
) -> dict[str, Literal["decision", "sensitivity"]]:
    return {
        method.name: ("decision" if index == 0 else "sensitivity")
        for index, method in enumerate(methods)
    }


@dataclass(frozen=True, slots=True)
class WithheldLearnedPrior:
    """Why a metric's prior learned from past experiments gets no posterior in this pass."""

    code: str
    context: Mapping[str, object]


def withhold_learned_prior(
    config: ResolvedMetricConfig, coverage: LikelihoodCoverage
) -> tuple[ResolvedMetricConfig, WithheldLearnedPrior | None]:
    """Estimate without a learned prior unless the measurement covers every assigned unit.

    A learned prior predicts the effect on every assigned unit, so only a ``complete``
    coverage fact may update it. Otherwise the prior is withheld from estimation, whose
    sampling results are those of the same metric without a prior, and the reason
    distinguishes a known omission from coverage the evidence cannot show.
    """
    learned = isinstance(getattr(config.prior, "distribution", None), RelativeHistoricalSpec)
    if not learned or coverage.status == "complete":
        return config, None
    metric = config.metric.name
    if coverage.status == "incomplete":
        withheld = WithheldLearnedPrior(
            LEARNED_PRIOR_COVERAGE_INCOMPLETE.code,
            freeze(
                {
                    "metric": metric,
                    "enrolled_by_arm": dict(sorted(coverage.enrolled_by_arm.items())),
                    "observed_by_arm": dict(sorted(coverage.observed_by_arm.items())),
                }
            ),
        )
    else:
        withheld = WithheldLearnedPrior(
            LEARNED_PRIOR_COVERAGE_UNKNOWN.code, freeze({"metric": metric})
        )
    return replace(config, prior=None), withheld


def mark_withheld_posterior(
    rows: Sequence[LiftEstimate], withheld: WithheldLearnedPrior | None
) -> list[LiftEstimate]:
    """Keep each row's sampling result and record why its learned posterior is unavailable."""
    if withheld is None:
        return list(rows)
    return [
        row.model_copy(
            update={
                "posterior_available": False,
                "posterior_reason_code": withheld.code,
                "posterior_reason_context": withheld.context,
            }
        )
        for row in rows
    ]


def _validate_encouragement_asof_inference(
    metrics: Sequence[Metric],
    design: Randomized | Encouragement | Observational,
    *,
    inference: AsymptoticMean | AlwaysValid | MixedFamily | None,
    completed_windows_only: bool,
    method: str,
) -> None:
    """Require finalized bounded windows for AlwaysValid or MixedFamily inference
    under an Encouragement design; a no-op for every other combination.

    Both policies carry an exact Bernoulli uptake cell, which needs the same
    finalized-bounded-window guarantee AlwaysValid needs; AsymptoticMean alone
    (no compliance cell) does not. Shared by asof_lift and the as-of view of
    run() so both as-of routes enforce the same contract.
    """
    from increment.estimation.sequential import UPTAKE_COMPLETION_POLICIES
    from increment.semantics.design import Encouragement as _Encouragement

    if not isinstance(design, _Encouragement) or not isinstance(
        inference, UPTAKE_COMPLETION_POLICIES
    ):
        return
    if not completed_windows_only:
        _raise("readout.alwaysvalid_under_encouragement", method=method)
    unbounded = [metric.name for metric in metrics if resolve_window_days(metric) is None]
    if unbounded or design.uptake.window_days is None:
        _raise(
            "readout.completed_encouragement_inference",
            method=method,
            unbound=unbounded,
            uptake_window_days=design.uptake.window_days,
        )


def _declared_margin_names(metrics: Sequence[object]) -> list[str]:
    """Names among *metrics* declaring a guardrail margin, relative
    (Metric.margin) or absolute (Metric.margin_abs) - used to refuse
    rather than silently test two-sided vs 0 where a per-metric shifted
    null isn't supported.
    """
    return [
        cast("Metric", m_).name
        for m_ in metrics
        if any(getattr(m_, f, None) is not None for f in ("margin", "margin_abs"))
    ]


def refuse_encouragement_asof_margin(metrics: Sequence[Metric], plan: CompiledDecisionPlan) -> None:
    """Refuse a margin on the fixed-horizon as-of encouragement view.

    The view builds no per-metric shifted null, so a margin declared on a metric or bound by
    the plan would otherwise reach every estimand's row, LATE included.
    """
    shifted = [
        metric.name
        for metric in metrics
        if getattr(plan.procedures.get(metric.name), "null_lift", 0.0) != 0.0
        or getattr(plan.procedures.get(metric.name), "null_abs", None) is not None
    ]
    combined = list(dict.fromkeys([*shifted, *_declared_margin_names(metrics)]))
    if combined:
        _raise("readout.metric_declare_non", combined=combined)


def _refuse_unsupported_quantile(
    metric: Metric, test: Any, *, cluster: str | None, by: Sequence[str]
) -> None:
    """Structural refusals shared by every quantile-metric estimation site
    in `run()`: no cluster-grain quantile moments, no breakout dimensions,
    and (for now) no one-sided/shifted-null quantile test."""
    if cluster is not None:
        refuse_unsupported(
            Unsupported("arm.metric.quantile_cluster"),
            metric=metric.name,
            cluster=cluster,
            metric_type="quantile",
        )
    if by:
        _raise_readout_request("readout.metric.quantile_breakout", metric=metric.name)
    if (
        test.alternative != "two-sided"
        or getattr(test, "null_lift", 0.0) != 0.0
        or getattr(test, "null_abs", None) is not None
    ):
        _raise_readout_request("readout.metric.quantile_alternative", metric=metric.name)


def _refuse_unsupported_by(metric: Metric, by: Sequence[str]) -> None:
    """`run()`'s non-quantile lift-cell estimator indexes rows by (metric,
    arm) only, so a nonempty by= would silently let one segment's row
    overwrite another's; refuse rather than guess. Quantile metrics take
    their own more specific path (`_refuse_unsupported_quantile`)."""
    if by:
        _raise_readout_request("readout.run.segment_unsupported", metric=metric.name)


def _refuse_if_no_treatment_arm(
    observed_arms: set[str], control_group: str, roster: ResolvedRoster | None = None
) -> None:
    """A lift readout needs a contrast: refuse once every metric has been read
    and no non-control arm can carry a cell, instead of returning no rows.

    The roster's enrollment counts, when the source has them, decide: no enrolled
    unit refuses as an empty enrollment, units in the control arm alone as a
    control-only one, and an enrolled arm without observed outcomes is left to cell
    assembly. Without counts, the observed arms decide the same way.
    """
    control = str(control_group)
    counts = None if roster is None else roster.counts
    enrolled = {
        arm
        for arm, units in (counts or {}).items()
        if units > 0 and arm not in {MIXED_ASSIGNMENT_LABEL, UNASSIGNED_LABEL}
    }
    if (observed_arms | enrolled) - {control}:
        return
    if not observed_arms and not enrolled:
        arms = () if roster is None else roster.arms
        _raise_readout_request(
            "readout.arms.none_enrolled",
            control_group=control_group,
            counts=dict(sorted({**dict.fromkeys(arms, 0), **(counts or {})}.items())),
        )
    _raise_readout_request(
        "readout.arms.no_treatment",
        control_group=control_group,
        observed_arms=tuple(sorted(observed_arms)),
    )
