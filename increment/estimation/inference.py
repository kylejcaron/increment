"""Bayesian Normal-Normal inference for lift estimation.

``normal_posterior`` performs the conjugate update of a ``Normal`` prior.

``infer_lift`` is the shared tail for every delta-metric lift: a joint
``log_rr`` point estimate and the two per-arm standard errors update a
flat Normal prior, returning a ``LiftEstimate`` on the RELATIVE scale
from the closed-form quantile of the log-scale posterior.

``infer_ate`` is its sibling for observational (IPTW/DML/AIPW) estimands:
one contrast's collapsed ``ScoreStats`` is already a point/SE pair on the
reported scale, so the update runs directly on the ADDITIVE scale - no
log transform, and lifts ``<= -1`` are representable.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal, TypedDict

from increment._literals import (
    VALUE_SCALE_VALUES,
    Alternative,
    PreferredDirection,
    ValueScale,
)
from increment.errors import (
    CodedError,
    InvalidRequestError,
    RefusalSpec,
    raiser,
    refusals,
    refuse,
)
from increment.estimation._fixed_horizon import (
    ARM_NS_EACH,
    INFER_LIFT_ABS_DIFF_FINITE,
    INFER_LIFT_ABS_SE_FINITE,
    INFER_LIFT_ABS_SE_POSITIVE,
    ONE_SIDED_ALPHA_DOUBLES,
    PRIOR_EXCLUDES_CLUSTER_ROBUST_T,
    PRIOR_EXCLUDES_WELCH_REFERENCE,
    _alpha_eff_for,
    _joint_additive_bounds,
    _resolve_fixed_horizon,
)
from increment.estimation._relative_conjugate import (
    _UPDATED_WEIGHT_ERROR,
    RelativeMixturePosterior,
    RelativeNormalPosterior,
    _refine_conjugate_parameters,
)
from increment.estimation._relative_posterior import (
    RelativeStudentTPosterior,
    RelativeStudentTState,
    _PosteriorNumericalError,
    _relative_likelihood,
)
from increment.estimation.diagnostics import ESTIMATION_DIAGNOSTICS_ALPHA
from increment.estimation.priors import (
    LiftPosterior,
    MixturePrior,
    Normal,
    Prior,
    RelativeLiftPrior,
    StudentTPrior,
    mixture_posterior,
)
from increment.semantics.models import RelativeHistoricalSpec

if TYPE_CHECKING:
    from increment._readout_request import ReadoutRequest

from increment.estimation._tails import (
    resolvable_expm1,
    two_sided_critical_value,
    wald_bounds,
)
from increment.estimation.armstats import (
    ArmStats,
    IndependentMeanComponent,
    IndependentMeanReference,
    ScoreStats,
)
from increment.estimation.results import (
    Estimate,
    HistoricalRelativeState,
    JointContrastReference,
    LiftEstimate,
    PosteriorComponents,
    RelativePosteriorModel,
    RelativeUnavailableReason,
    historical_relative_digest,
    relative_confidence_set,
)
from increment.estimation.sequential import AlwaysValid, AsymptoticMean, MixedFamily

_REFUSALS = refusals(
    InvalidRequestError,
    {
        "estimation.inference.arm_ns_each": ARM_NS_EACH,
        "estimation.inference.prior_excludes_welch_reference": PRIOR_EXCLUDES_WELCH_REFERENCE,
        "estimation.inference.null_lift_log": "null_lift must be > -1.0 (log scale), got {null_lift}",
        "estimation.diagnostics.alpha": "alpha must be in (0, 1), got {alpha}",
        "estimation.inference.one_sided_alpha_doubles": ONE_SIDED_ALPHA_DOUBLES,
        "estimation.inference.prior_excludes_cluster_robust_t": PRIOR_EXCLUDES_CLUSTER_ROBUST_T,
        "estimation.inference.prior_excludes_joint_reference": "an informative prior cannot be combined with a joint frequentist relative set",
        "estimation.inference.joint_reference_invalid": RefusalSpec(
            "estimation.inference.joint_reference_invalid",
            InvalidRequestError,
            lambda *, reason: reason,
        ),
        "estimation.inference.infer_lift_abs_diff_finite": INFER_LIFT_ABS_DIFF_FINITE,
        "estimation.inference.infer_lift_abs_se_finite": INFER_LIFT_ABS_SE_FINITE,
        "estimation.inference.infer_lift_abs_se_positive": INFER_LIFT_ABS_SE_POSITIVE,
        "estimation.inference.unknown_value_scale": 'Unknown value_scale={value_scale!r}: must be "relative" or "absolute"',
        "estimation.inference.infer_ate_null_abs_on_absolute_metric": RefusalSpec(
            "estimation.inference.infer_ate_null_abs_on_absolute_metric",
            InvalidRequestError,
            lambda *, name: ABSOLUTE_NULL_ABS_REFUSAL.format(name=name),
        ),
        "estimation.inference.infer_ate_null_lift_on_absolute_metric": RefusalSpec(
            "estimation.inference.infer_ate_null_lift_on_absolute_metric",
            InvalidRequestError,
            lambda *, name: ABSOLUTE_NULL_LIFT_REFUSAL.format(name=name),
        ),
        "estimation.inference.degenerate_data_zero": "Degenerate data: zero variance, cannot estimate lift uncertainty",
        "estimation.inference.abs_dof_requires_dof": "abs_dof is only meaningful alongside a cluster-robust dof (the absolute sidecar's own reference df exists only when the primary contrast is already on the cluster-robust t-reference path); got abs_dof set with dof=None.",
        "estimation.inference.infer_ate_null_lift_finite": "null_lift must be finite, got {null_lift}",
        "estimation.inference.infer_ate_null_abs_finite": "null_abs must be finite, got {null_abs}",
        "estimation.adjust.prior.type": (
            "This prior needs a randomized relative-lift analysis; this contrast does not "
            "retain the required relative likelihood. Use an eligible randomized analysis, "
            "or an unwrapped Normal prior for this contrast."
        ),
    },
)

INFER_ATE_ABS_DIFF_FINITE = INFER_LIFT_ABS_DIFF_FINITE
INFER_ATE_ABS_SE_FINITE = INFER_LIFT_ABS_SE_FINITE
INFER_ATE_ABS_SE_POSITIVE = INFER_LIFT_ABS_SE_POSITIVE
INFER_ATE_NULL_LIFT_FINITE = _REFUSALS["estimation.inference.infer_ate_null_lift_finite"]
INFER_ATE_NULL_ABS_FINITE = _REFUSALS["estimation.inference.infer_ate_null_abs_finite"]
MIXTURE_PRIORS_ARE = _REFUSALS["estimation.adjust.prior.type"]

_REFUSALS["estimation.diagnostics.alpha"] = ESTIMATION_DIAGNOSTICS_ALPHA
_raise = raiser(_REFUSALS)

#: ``infer_lift`` refuses a combined log-scale SE at or above this value
#: (``delta_method_unreliable``); power planning sizes and detects only below it.
LOG_DELTA_METHOD_MAX_SE = 0.5

# An absolute-native row carries no abs_diff/abs_se sidecar (it would
# merely re-represent ``lift``), so an absolute margin on one reads empty.
ABSOLUTE_NULL_ABS_REFUSAL = (
    "margins_abs/null_abs cannot target metric {name!r}: its rows are "
    "absolute-native (value_scale='absolute'), so the abs_diff/abs_se fields the "
    "absolute-margin decision reads are None by design. A shifted null for an "
    "absolute-native row is a null_lift in the metric's own units, which this row "
    "does not support. Testing against 0 with alternative= runs but drops the "
    "margin, so it answers a different question."
)

# A relative shifted null on an absolute-native row compares a unitless
# fraction against additive units - a silent scale mismatch; zero is exempt.
ABSOLUTE_NULL_LIFT_REFUSAL = (
    "null_lifts/margins cannot target metric {name!r} with a nonzero value: its "
    "rows are absolute-native (value_scale='absolute'), so `lift` is in the "
    "metric's own units and a unitless relative null would be compared against "
    "an additive interval. A nonzero shifted null is not available on an "
    "absolute-native row. Testing against 0 with alternative= runs but drops the "
    "margin, so it answers a different question."
)


class LiftGuardError(CodedError):
    """A data-quality guard in ``infer_lift`` refused to estimate.

    ``reason`` is a stable short code identifying which guard fired; callers
    bucket on it rather than parsing ``str(self)``.
    """

    _CODE = "estimation.inference.lift_guard"

    def __init__(
        self,
        message: str,
        *,
        reason: Literal[
            "zero_variance",
            "nonfinite_se",
            "delta_method_unreliable",
            "non_positive_mean",
        ],
    ) -> None:
        super().__init__(message, code=self._CODE, context={"reason": reason})
        self.reason = reason


_DEFAULT_PRIOR = Normal(mu=0.0, sigma=1e6)


def validate_readout_inference(request: ReadoutRequest) -> None:
    """Validate static prior/inference combinations before moments are read."""
    from increment.estimation.decision_types import FixedInference

    plan = request.plan
    inference = plan.inference
    configs = tuple(request.configs)
    if not isinstance(inference, FixedInference) and any(
        getattr(config, "prior", None) is not None for config in configs
    ):
        from increment.compatibility import Unsupported, refuse_unsupported

        refuse_unsupported(
            Unsupported("arm.adjustment.sequential_prior"),
            metrics=tuple(c.metric.name for c in configs if getattr(c, "prior", None) is not None),
        )


def normal_posterior(
    estimate: float,
    standard_error: float,
    prior: Normal | None = None,
) -> Normal:
    """Return the conjugate posterior for a normally distributed estimate."""
    observed = Normal(mu=estimate, sigma=standard_error)
    base = prior if prior is not None else _DEFAULT_PRIOR
    # Form the posterior around the smaller scale so no absolute sigma is
    # ever squared: squaring/hypot-ing raw sigmas overflows or underflows
    # to zero long before the sigmas themselves become unrepresentable.
    small, large = (base, observed) if base.sigma <= observed.sigma else (observed, base)
    r = small.sigma / large.sigma
    if r == 0.0:
        # r underflowed to exactly zero: small.sigma is the representable
        # dominant limit, and large's contribution is unresolvable at
        # this scale.
        return small
    denominator = 1.0 + r * r
    posterior_sigma = small.sigma / math.hypot(1.0, r)
    if (small.mu >= 0.0) == (large.mu >= 0.0):
        # Same sign: difference first to avoid catastrophic cancellation
        # when small.mu and large.mu are both large.
        delta = large.mu - small.mu
        posterior_mu = small.mu + r * ((r * delta) / denominator)
    else:
        posterior_mu = small.mu / denominator + r * ((r * large.mu) / denominator)
    return Normal(mu=posterior_mu, sigma=posterior_sigma)


class PosteriorFields(TypedDict, total=False):
    posterior_available: bool
    posterior_model: Literal["normal", "mixture", "student_t_normal", "historical_relative"]
    posterior_scale: Literal["log", "linear"]
    posterior_estimate: float
    posterior_lb: float
    posterior_ub: float
    posterior_level: float
    posterior_alpha: float
    posterior_latent_mean: float | None
    posterior_latent_sd: float | None
    posterior_prob_favorable: float | None
    posterior_prob_favorable_reason_code: str | None
    posterior_components: PosteriorComponents | None
    prior_spec: Prior | None
    posterior_relative_model: RelativePosteriorModel | None
    posterior_student_t_state: RelativeStudentTState | None
    posterior_historical_state: HistoricalRelativeState | None
    posterior_reason_code: str | None
    posterior_reason_context: Mapping[str, object] | None


def _posterior_summary(
    posterior: LiftPosterior,
    *,
    alpha: float,
    alternative: str,
    scale: Literal["log", "linear"],
    preferred_direction: PreferredDirection | None,
    null_lift: float,
    null_abs: float | None,
) -> PosteriorFields:
    from scipy.stats import norm as _norm

    alpha_eff = _alpha_eff_for(alternative, alpha)
    if isinstance(posterior, Normal):
        center = posterior.mu
        crit = two_sided_critical_value(_norm.isf, alpha_eff, what="posterior credible interval")
        lower, upper = wald_bounds(
            center, crit, posterior.sigma, what="posterior credible interval"
        )
    else:
        center = posterior.quantile(0.5)
        lower = posterior.quantile(alpha_eff / 2.0)
        upper = posterior.isf(alpha_eff / 2.0)

    def transform(value: float) -> float:
        return (
            resolvable_expm1(value, what="posterior relative quantile") if scale == "log" else value
        )

    return {
        "posterior_available": True,
        "posterior_scale": scale,
        "posterior_estimate": transform(center),
        "posterior_lb": transform(lower),
        "posterior_ub": transform(upper),
        "posterior_level": math.fsum((1.0, -alpha_eff)),
        "posterior_alpha": alpha_eff,
        "posterior_prob_favorable": (
            posterior.cdf(null_lift if scale == "linear" else math.log1p(null_lift))
            if null_abs is None and preferred_direction == "decrease"
            else posterior.survival(null_lift if scale == "linear" else math.log1p(null_lift))
            if null_abs is None and preferred_direction == "increase"
            else None
        ),
        "posterior_prob_favorable_reason_code": (
            "estimation.posterior.favorable_absolute_null"
            if null_abs is not None
            else "estimation.posterior.favorable_direction_required"
            if preferred_direction is None
            else "estimation.posterior.favorable_direction_neutral"
            if preferred_direction == "neutral"
            else None
        ),
    }


def _updated_posterior_fields(
    point: float,
    se: float,
    prior: Prior,
    *,
    alpha: float,
    alternative: str,
    scale: Literal["log", "linear"],
    preferred_direction: PreferredDirection | None,
    null_lift: float,
    null_abs: float | None,
) -> PosteriorFields:
    distribution: Normal | StudentTPrior | MixturePrior | RelativeHistoricalSpec
    if isinstance(prior, RelativeLiftPrior):
        if scale != "log":
            refuse(MIXTURE_PRIORS_ARE)
        observed = _relative_likelihood(point, se)
        point, se, scale = observed.mu, observed.sigma, "linear"
        distribution = prior.distribution
    else:
        distribution = prior

    posterior: LiftPosterior
    fields: PosteriorFields
    if isinstance(prior, RelativeLiftPrior) and isinstance(distribution, RelativeHistoricalSpec):
        measurement = HistoricalRelativeState(
            version=1,
            likelihood_point=point,
            likelihood_se=se,
            digest=historical_relative_digest(prior, point, se),
        )
        # Built here for the summary, then kept for every later query on the row.
        posterior = measurement.posterior(distribution)
        fields = {
            "posterior_model": "historical_relative",
            "posterior_historical_state": measurement,
            "posterior_latent_mean": None,
            "posterior_latent_sd": None,
            "posterior_components": None,
        }
    elif isinstance(prior, RelativeLiftPrior) and isinstance(distribution, StudentTPrior):
        state = RelativeStudentTState(
            version=1, likelihood_point=point, likelihood_se=se, prior=distribution
        )
        posterior = RelativeStudentTPosterior(state)
        fields = {
            "posterior_model": "student_t_normal",
            "posterior_student_t_state": state,
            "posterior_latent_mean": None,
            "posterior_latent_sd": None,
            "posterior_components": None,
        }
    elif isinstance(distribution, (StudentTPrior, MixturePrior)):
        components = distribution.components()
        mixture = mixture_posterior(point, se, components)
        if isinstance(prior, RelativeLiftPrior):
            for index, (weight, original_mean, original_sigma, mean, sigma) in enumerate(
                zip(
                    mixture.weights,
                    components.means,
                    components.sigmas,
                    mixture.means,
                    mixture.sigmas,
                    strict=True,
                )
            ):
                if weight > 0:
                    mixture.means[index], mixture.sigmas[index] = _refine_conjugate_parameters(
                        point,
                        se,
                        prior_mean=float(original_mean),
                        prior_sigma=float(original_sigma),
                        mean=float(mean),
                        sigma=float(sigma),
                    )
        posterior = (
            RelativeMixturePosterior(mixture, weight_relative_error=_UPDATED_WEIGHT_ERROR)
            if isinstance(prior, RelativeLiftPrior)
            else mixture
        )
        fields = {
            "posterior_model": "mixture",
            "posterior_latent_mean": None,
            "posterior_latent_sd": None,
            "posterior_components": PosteriorComponents(
                weights=tuple(float(weight) for weight in mixture.weights),
                means=tuple(float(mean) for mean in mixture.means),
                sigmas=tuple(float(sigma) for sigma in mixture.sigmas),
            ),
        }
    else:
        assert isinstance(distribution, Normal)
        normal = normal_posterior(point, se, distribution)
        if isinstance(prior, RelativeLiftPrior):
            mean, sigma = _refine_conjugate_parameters(
                point,
                se,
                prior_mean=distribution.mu,
                prior_sigma=distribution.sigma,
                mean=normal.mu,
                sigma=normal.sigma,
            )
            if mean != normal.mu or sigma != normal.sigma:
                normal = Normal(mu=mean, sigma=sigma)
        posterior = (
            RelativeNormalPosterior(normal) if isinstance(prior, RelativeLiftPrior) else normal
        )
        fields = {
            "posterior_model": "normal",
            "posterior_latent_mean": normal.mu,
            "posterior_latent_sd": normal.sigma,
            "posterior_components": None,
        }
    fields.update(
        _posterior_summary(
            posterior,
            alpha=alpha,
            alternative=alternative,
            scale=scale,
            preferred_direction=preferred_direction,
            null_lift=null_lift,
            null_abs=null_abs,
        )
    )
    fields["prior_spec"] = (
        prior if isinstance(prior, (RelativeLiftPrior, StudentTPrior, MixturePrior)) else None
    )
    if isinstance(prior, RelativeLiftPrior):
        fields["posterior_relative_model"] = RelativePosteriorModel()
    return fields


def posterior_fields(
    point: float,
    se: float,
    prior: Prior | None,
    *,
    alpha: float,
    alternative: str,
    scale: Literal["log", "linear"],
    preferred_direction: PreferredDirection | None,
    null_lift: float = 0.0,
    null_abs: float | None = None,
) -> PosteriorFields:
    """Persist supported posteriors without changing sampling evidence."""
    if prior is None:
        return {}
    if not isinstance(prior, RelativeLiftPrior):
        return _updated_posterior_fields(
            point,
            se,
            prior,
            alpha=alpha,
            alternative=alternative,
            scale=scale,
            preferred_direction=preferred_direction,
            null_lift=null_lift,
            null_abs=null_abs,
        )
    try:
        return _updated_posterior_fields(
            point,
            se,
            prior,
            alpha=alpha,
            alternative=alternative,
            scale=scale,
            preferred_direction=preferred_direction,
            null_lift=null_lift,
            null_abs=null_abs,
        )
    except _PosteriorNumericalError as error:
        return {
            "posterior_available": False,
            "posterior_reason_code": error.code,
            "posterior_reason_context": error.context,
            "prior_spec": prior,
        }


# Shared lift-inference function


# Public inference signature is the API for estimate construction.
def infer_lift(  # noqa: PLR0913
    metric: str,
    group_id: str,
    method: str,
    log_rr: float,
    se_t: float,
    se_c: float,
    prior: Prior | None = None,
    alpha: float = 0.05,
    alternative: str = "two-sided",
    inference_spec: AsymptoticMean | AlwaysValid | MixedFamily | None = None,
    n_comparison: int | None = None,
    abs_diff: float | None = None,
    abs_se: float | None = None,
    null_lift: float = 0.0,
    null_abs: float | None = None,
    preferred_direction: PreferredDirection | None = None,
    dof: float | None = None,
    arm_ns: tuple[int, int] | None = None,
    n_clusters: int | None = None,
    *,
    abs_dof: float | None = None,
    method_role: Literal["decision", "sensitivity"],
) -> LiftEstimate:
    """Infer a relative lift from a caller-supplied joint log ratio and
    per-arm log-scale SEs: the shared tail for every delta-metric lift
    computation.

    ``log_rr`` is the caller's ``log(point_t / point_c)``.  Callers with raw
    arm point estimates should form it jointly (``stable_log_ratio`` for a
    single point per arm, or the ratio metric's exact component cross-ratio)
    rather than subtracting independently rounded per-arm logs.  Independent
    logs carry an absolute error of ``|log(point)| * eps`` that can swallow a
    small effect at a large offset.  ``se_t``/``se_c`` remain the per-arm
    delta-method SEs of ``log(point)``, which the offset does not disturb.

    The ordinary interval is prior-free sampling inference. Unwrapped
    ``Normal``, ``StudentTPrior`` and ``MixturePrior`` use the log-ratio
    likelihood for a separate posterior. ``RelativeLiftPrior`` instead puts
    its distribution on fractional lift and uses the relative Normal
    working likelihood. Neither changes sampling results.

    For ``alternative != "two-sided"``, the sampling interval is computed
    at ``alpha_eff = 2 * alpha`` through the same two-sided path (both
    bounds kept), labeled with the honest two-sided coverage
    ``1 - alpha_eff`` and the caller's direction - the standard one-sided
    display convention. A direct prior-plus-Welch ``arm_ns`` request
    remains structurally refused; engine routes obtain that prior-free
    sampling reference separately before adding a supported posterior.
    A prior is mutually exclusive with ``inference_spec`` (frequentist
    sequential coverage cannot be changed into posterior inference) and
    with cluster-robust ``dof`` (no authorized conjugate construction exists
    against that reference).

    ``null_lift``/``null_abs`` are decision metadata only (stamped onto
    the result for ``stat_sig``/``prob_favorable``) and never shift the
    posterior or either interval; both must be finite, and ``null_lift``
    must be ``> -1`` (the log scale has no representation at or below
    total loss).

    Refuses (``LiftGuardError``) when either arm has zero variance or a
    non-finite SE, or the combined log-scale SE is ``>= 0.5`` (a 95% interval already
    spans a ~7x ratio range there, past where the log-Normal
    approximation holds). These guards do not catch the ratio-of-means'
    first-order small-sample bias, approximately ``(1 + lift) *
    CV_c**2 / n_c``, material only in the low-event-count regime.

    ``arm_ns``, when supplied (each arm's unit count), swaps the fixed-
    horizon Normal critical value for a Welch-Satterthwaite t reference
    fitted to ``se_t``/``se_c`` -- better small-n calibration than the
    Normal approximation, which is anticonservative there, though still
    approximate rather than exact; omit it to keep the Normal approximation.

    ``abs_diff``/``abs_se``, when supplied, get their own prior-free Wald
    interval (fixed-horizon only) alongside the relative one. A Welch
    reference requires an independent ``abs_dof`` to publish those bounds:
    log-scale degrees of freedom do not define an additive reference. The
    sidecar's reference is persisted separately from the primary reference.
    """
    if inference_spec is not None:
        from increment.sequential_state import sequential_refuse

        sequential_refuse(
            "route.unsupported",
            "SE-only sequential inference was removed; use estimate_sequential with registered exact state",
        )
    # A zero-variance arm silently drops its uncertainty from se_log_rr,
    # collapsing coverage; refuse per-arm, not only when both are degenerate.
    if se_t <= 0 or se_c <= 0:
        raise LiftGuardError(
            "Degenerate data: an arm has zero variance (e.g. all-identical "
            "outcomes or a saturated conversion arm), cannot estimate lift "
            "uncertainty for that arm",
            reason="zero_variance",
        )

    if not math.isfinite(se_t) or not math.isfinite(se_c):
        raise LiftGuardError(
            "Cannot estimate lift uncertainty from a non-finite arm SE",
            reason="nonfinite_se",
        )

    # Combine SEs (arms are independent).
    se_log_rr = math.hypot(se_t, se_c)

    # The log-Normal approximation degrades with se_log_rr, not with the
    # ratio; at 0.5 a 95% interval already spans ~7x, past where it holds.
    if se_log_rr >= LOG_DELTA_METHOD_MAX_SE:
        raise LiftGuardError(
            "An arm mean is close to zero relative to its standard error, so the log-scale "
            "relative lift is unreliable (combined log-scale standard error "
            f"{se_log_rr:g} >= {LOG_DELTA_METHOD_MAX_SE})",
            reason="delta_method_unreliable",
        )

    ref = _resolve_fixed_horizon(
        alpha,
        alternative,
        dof=dof,
        arm_ns=arm_ns,
        se_t=se_t,
        se_c=se_c,
        prior=prior,
    )
    alpha_eff = ref.alpha_eff
    if not math.isfinite(null_lift):
        refuse(INFER_ATE_NULL_LIFT_FINITE, null_lift=null_lift)
    if null_lift <= -1.0:
        _raise("estimation.inference.null_lift_log", null_lift=null_lift)
    if null_abs is not None and not math.isfinite(null_abs):
        refuse(INFER_ATE_NULL_ABS_FINITE, null_abs=null_abs)

    # Keep the exact prior=None construction, including its near-flat update.
    if dof is not None:
        mu_n, sigma_n = log_rr, se_log_rr
    else:
        sampling = normal_posterior(log_rr, se_log_rr, prior=None)
        mu_n, sigma_n = sampling.mu, sampling.sigma
    assert ref.crit is not None
    lower_log, upper_log = wald_bounds(
        mu_n, ref.crit * sigma_n, 1.0, what="infer_lift relative interval"
    )
    value = resolvable_expm1(mu_n, what="infer_lift relative point estimate")
    lb = resolvable_expm1(lower_log, what="infer_lift relative interval lower bound")
    ub = resolvable_expm1(upper_log, what="infer_lift relative interval upper bound")
    inference_label = "fixed"

    # Additive Wald endpoints: the prior-free absolute-scale reading,
    # fixed-horizon only (no sequential coverage guarantee exists for them).
    abs_lb = abs_ub = None
    abs_ref = None
    if inference_spec is None and abs_diff is not None and abs_se is not None:
        if not math.isfinite(abs_diff):
            refuse(INFER_LIFT_ABS_DIFF_FINITE, abs_diff=abs_diff)
        if not math.isfinite(abs_se):
            refuse(INFER_LIFT_ABS_SE_FINITE, abs_se=abs_se)
        if abs_se <= 0.0:
            refuse(INFER_LIFT_ABS_SE_POSITIVE, abs_se=abs_se)
        if abs_dof is not None or ref.reference.kind != "t":
            abs_ref = _resolve_fixed_horizon(
                alpha, alternative, dof=abs_dof, arm_ns=None, prior=None
            )
            assert abs_ref.crit is not None
            abs_lb, abs_ub = wald_bounds(
                abs_diff, abs_ref.crit, abs_se, what="infer_lift absolute interval"
            )

    estimate = Estimate(
        value=value,
        lb=lb,
        ub=ub,
        level=math.fsum((1.0, -alpha_eff)),
        alpha=alpha_eff,
        # Raw pre-update stats (log_rr/se_log_rr), not the conjugately
        # updated posterior - the two differ only under an informative prior.
        log_mean=log_rr,
        log_se=se_log_rr,
    )

    return LiftEstimate(
        metric=metric,
        group_id=group_id,
        method=method,
        method_role=method_role,
        inference=inference_label,
        alternative=alternative,
        null_lift=null_lift,
        preferred_direction=preferred_direction,
        lift=estimate,
        sampling_available=True,
        **posterior_fields(
            log_rr,
            se_log_rr,
            prior,
            alpha=alpha,
            alternative=alternative,
            scale="log",
            preferred_direction=preferred_direction,
            null_lift=null_lift,
            null_abs=null_abs,
        ),
        scale="log",
        abs_diff=abs_diff,
        abs_se=abs_se,
        null_abs=null_abs,
        abs_lb=abs_lb,
        abs_ub=abs_ub,
        abs_reference_kind=("t" if abs_ref.reference.df is not None else "normal")
        if abs_ref is not None
        else None,
        abs_reference_df=abs_ref.reference.df if abs_ref is not None else None,
        abs_alpha=abs_ref.alpha_eff if abs_ref is not None else None,
        n_clusters=n_clusters,
        dof=dof,
        reference_kind=ref.reference.kind,
        reference_df=ref.reference.df,
    )


def _validate_additive_sidecar(abs_diff: float, abs_se: float) -> None:
    """Require finite additive inputs and positive uncertainty."""
    if not math.isfinite(abs_diff):
        refuse(INFER_ATE_ABS_DIFF_FINITE, abs_diff=abs_diff)
    if not math.isfinite(abs_se):
        refuse(INFER_ATE_ABS_SE_FINITE, abs_se=abs_se)
    if abs_se <= 0.0:
        refuse(INFER_ATE_ABS_SE_POSITIVE, abs_se=abs_se)


# Public inference signature is the API for estimate construction.
def infer_ate(  # noqa: PLR0913
    metric: str,
    group_id: str,
    method: str,
    point: float | None,
    scores: ScoreStats | IndependentMeanReference,
    prior: Prior | None = None,
    alpha: float = 0.05,
    alternative: str = "two-sided",
    population: str | None = None,
    null_lift: float = 0.0,
    preferred_direction: PreferredDirection | None = None,
    abs_diff: float | None = None,
    abs_se: float | None = None,
    null_abs: float | None = None,
    value_scale: ValueScale = "relative",
    dof: float | None = None,
    n_clusters: int | None = None,
    estimand: Literal["ate", "plr_slope", "overlap_subpopulation_ate"] = "ate",
    abs_dof: float | None = None,
    joint_reference: JointContrastReference | None = None,
    relative_unavailable_reason: RelativeUnavailableReason | None = None,
    *,
    method_role: Literal["decision", "sensitivity"],
) -> LiftEstimate:
    """Infer one contrast's lift from its collapsed influence scores.

    ``IndependentMeanReference`` explicitly selects unweighted independent
    means on the absolute scale, with within-component ddof=1 and Welch df.
    Adjusted ``ScoreStats`` retain their own normal or cluster reference.

    Unlike ``infer_lift`` (two independent arms on the LOG scale, needing
    a transform plus degeneracy/precision guards), ``infer_ate`` operates
    directly on the ADDITIVE (already-relative-lift) scale: ``scores``
    already collapses one contrast's per-unit influence function into a
    single lift-scale point/SE pair, so lifts ``<= -1`` are representable
    (there is no log floor).

    ``value_scale`` picks the sampling point's units: relative lift by
    default (with an additive pair riding alongside as ``abs_diff``/
    ``abs_se``), or the additive ATE itself in the metric's own units.
    The sampling point and interval are always the prior-free construction;
    a supported Normal posterior is stored separately on the row.

    When ``joint_reference`` is available, it is authoritative for the additive
    point and SE as well as relative inference; redundant caller ``abs_diff``
    and ``abs_se`` inputs are replaced by its canonical projection. Zero
    variance retains a numeric-null SE and no additive bounds. ``abs_dof``
    selects a separate additive reference (Normal when omitted on this path).

    ``prior`` here is on the relative-lift scale (not log-RR); a mixture
    prior is refused since this path does not support its posterior
    construction - use ``infer_lift`` where mixture posteriors are supported.
    ``alternative``/``alpha_eff`` follow the same one-sided doubling
    convention as ``infer_lift``, with no log/exp transform to carry
    through. ``null_lift`` has no floor at -1 and, like ``null_abs``, is
    decision metadata only; both must be finite and are refused on
    ``"absolute"`` rows where the corresponding sidecar field is ``None``.

    ``dof``/``n_clusters`` select the sampling reference directly and remain
    structurally incompatible with a prior. A direct request combining a prior
    with ``joint_reference`` is also refused; the readout adapter may keep the
    prior-free joint sampling construction and persist a separately computed
    posterior for supported observational Normal-prior cases.
    ``abs_dof`` requires a set ``dof`` and cuts the additive
    ``abs_diff``/``abs_se`` sidecar's Wald interval at its OWN reference
    instead of reusing the relative lift's critical value: the two
    scales can have different variance-component geometry. Omitting it on
    that scalar path retains the shared reference; callers with independent
    scale-specific references must supply both. The sidecar reference is
    persisted separately in the result.

    ``estimand`` labels which quantity this contrast identifies: ``"ate"``
    (default) for a nonparametric average treatment effect, ``"plr_slope"``
    for DML's partially-linear model coefficient, or
    ``"overlap_subpopulation_ate"`` when ``gate.overlap="trim"`` dropped
    units and the ATE is only identified over the retained overlap band.
    The caller (one of the three contrast handlers in ``_adjust/``)
    derives this from its own method and trim outcome; every observational
    row that reaches this function carries one of these three values,
    never the randomized/encouragement estimands ``"itt"``/``"compliance"``/
    ``"late"``.
    """
    if isinstance(prior, (StudentTPrior, MixturePrior, RelativeLiftPrior)):
        refuse(MIXTURE_PRIORS_ARE)
    has_joint_result = joint_reference is not None or relative_unavailable_reason is not None
    if has_joint_result and (
        value_scale != "relative"
        or (joint_reference is not None and relative_unavailable_reason is not None)
    ):
        _raise(
            "estimation.inference.joint_reference_invalid",
            reason="joint relative inference requires one reference or one unavailable reason",
        )
    if abs_dof is not None and dof is None and not has_joint_result:
        _raise("estimation.inference.abs_dof_requires_dof")
    if value_scale not in VALUE_SCALE_VALUES:
        _raise("estimation.inference.unknown_value_scale", value_scale=value_scale)
    if value_scale == "absolute" and null_abs is not None:
        _raise("estimation.inference.infer_ate_null_abs_on_absolute_metric", name=metric)
    if value_scale == "absolute" and null_lift != 0.0:
        _raise("estimation.inference.infer_ate_null_lift_on_absolute_metric", name=metric)
    if not math.isfinite(null_lift):
        refuse(INFER_ATE_NULL_LIFT_FINITE, null_lift=null_lift)
    if null_abs is not None and not math.isfinite(null_abs):
        refuse(INFER_ATE_NULL_ABS_FINITE, null_abs=null_abs)
    independent = scores if isinstance(scores, IndependentMeanReference) else None
    if independent is not None:
        from increment.estimation.armstats import _raise as component_refuse

        if (
            method != "independent_mean"
            or value_scale != "absolute"
            or prior is not None
            or dof is not None
            or n_clusters is not None
            or abs_diff is not None
            or abs_se is not None
            or point != independent.point
        ):
            component_refuse(
                "estimation.armstats.independent_mean_contract",
                reason="Welch components require their unadjusted independent mean point, absolute scale, and no prior or cluster reference.",
            )
    if has_joint_result:
        if prior is not None:
            _raise("estimation.inference.prior_excludes_joint_reference")
        confidence_set = (
            relative_confidence_set(joint_reference, alpha=alpha, alternative=alternative)
            if joint_reference is not None
            else None
        )
        displayed = (
            confidence_set.estimate()
            if confidence_set is not None
            else Estimate(value=point)
            if point is not None and math.isfinite(point)
            else None
        )
        if joint_reference is not None:
            # Persist exactly the same projection that row validation reconstructs.
            abs_diff = joint_reference.a
            abs_se = math.sqrt(joint_reference.var_a) or None
        elif abs_se is None:
            abs_se = scores.se() or None
        additive_lb, additive_ub = _joint_additive_bounds(
            abs_diff, abs_se, alpha, alternative, abs_dof
        )
        return LiftEstimate(
            metric=metric,
            group_id=group_id,
            method=method,
            method_role=method_role,
            alternative=alternative,
            null_lift=null_lift,
            preferred_direction=preferred_direction,
            sampling_available=True,
            lift=displayed,
            population=population,
            scale="linear",
            value_scale="relative",
            abs_diff=abs_diff,
            abs_se=abs_se,
            null_abs=null_abs,
            abs_lb=additive_lb,
            abs_ub=additive_ub,
            abs_reference_kind=("t" if abs_dof is not None else "normal")
            if abs_se is not None
            else None,
            abs_reference_df=abs_dof if abs_se is not None else None,
            abs_alpha=_alpha_eff_for(alternative, alpha) if additive_lb is not None else None,
            n_clusters=n_clusters,
            dof=joint_reference.df if joint_reference is not None else dof,
            reference_kind=joint_reference.kind
            if joint_reference is not None
            else ("t" if dof is not None else "normal"),
            reference_df=joint_reference.df if joint_reference is not None else dof,
            estimand=estimand,
            relative_confidence_set=confidence_set,
            relative_unavailable_reason=relative_unavailable_reason,
        )
    if point is None:
        _raise("estimation.inference.degenerate_data_zero")
    se = scores.se()

    # Degenerate guard: zero variability -> no uncertainty to propagate.
    if se <= 0:
        _raise("estimation.inference.degenerate_data_zero")
    ref = _resolve_fixed_horizon(
        alpha,
        alternative,
        dof=dof,
        arm_ns=None,
        prior=prior,
        independent_means=independent,
    )
    alpha_eff = ref.alpha_eff

    # The sampling estimate and interval always use the unshrunk working
    # likelihood; the declared prior is persisted as a separate posterior.
    mu_n, sigma_n = point, se
    assert ref.crit is not None, "unreachable: infer_ate never passes a sequential spec"
    z = ref.crit
    lb = mu_n - z * sigma_n
    ub = mu_n + z * sigma_n

    # The additive scale uses its own reference when its variance components
    # differ from those of the relative contrast.
    abs_lb = abs_ub = None
    abs_ref = None
    if abs_diff is not None and abs_se is not None:
        _validate_additive_sidecar(abs_diff, abs_se)
        abs_ref = _resolve_fixed_horizon(
            alpha,
            alternative,
            dof=abs_dof if abs_dof is not None else dof,
            arm_ns=None,
            prior=None,
        )
        assert abs_ref.crit is not None
        abs_lb, abs_ub = wald_bounds(
            abs_diff, abs_ref.crit, abs_se, what="infer_ate absolute interval"
        )

    estimate = Estimate(
        value=mu_n,
        lb=lb,
        ub=ub,
        level=math.fsum((1.0, -alpha_eff)),
        alpha=alpha_eff,
        log_mean=point,
        log_se=se,
    )

    result = LiftEstimate(
        metric=metric,
        group_id=group_id,
        method=method,
        method_role=method_role,
        alternative=alternative,
        lift=estimate,
        population=population,
        scale="linear",
        value_scale=value_scale,
        null_lift=null_lift,
        preferred_direction=preferred_direction,
        sampling_available=True,
        **posterior_fields(
            point,
            se,
            prior,
            alpha=alpha,
            alternative=alternative,
            scale="linear",
            preferred_direction=preferred_direction,
            null_lift=null_lift,
            null_abs=null_abs,
        ),
        abs_diff=abs_diff,
        abs_se=abs_se,
        null_abs=null_abs,
        abs_lb=abs_lb,
        abs_ub=abs_ub,
        abs_reference_kind=("t" if abs_ref.reference.df is not None else "normal")
        if abs_ref is not None
        else None,
        abs_reference_df=abs_ref.reference.df if abs_ref is not None else None,
        abs_alpha=abs_ref.alpha_eff if abs_ref is not None else None,
        n_clusters=n_clusters,
        dof=dof,
        reference_kind=ref.reference.kind,
        reference_df=ref.reference.df,
        estimand=estimand,
        independent_mean_reference=(
            independent.model_copy(
                update={"alpha": alpha, "alternative": alternative, "interval": "central"}
            )
            if independent is not None
            else None
        ),
    )
    return result


def infer_independent_mean(
    control: ArmStats,
    treatment: ArmStats,
    *,
    alpha: float = 0.05,
    alternative: Alternative = "two-sided",
) -> LiftEstimate:
    """Absolute difference of independent means from native/frame centered moments.

    The caller declares independent iid unweighted units by selecting this
    operation. Adjusted, clustered and estimated-cutoff moments are refused.
    """
    from increment.estimation.armstats import _raise as component_refuse

    if control.group_id == treatment.group_id or (control.study_id, control.metric) != (
        treatment.study_id,
        treatment.metric,
    ):
        component_refuse(
            "estimation.armstats.independent_mean_contract",
            reason="Independent mean arms must be distinct and belong to the same study and metric.",
        )
    reference = IndependentMeanReference(
        components=(
            IndependentMeanComponent.from_arm_stats(control, coefficient=-1),
            IndependentMeanComponent.from_arm_stats(treatment, coefficient=1),
        )
    )
    return infer_ate(
        control.metric,
        treatment.group_id,
        "independent_mean",
        reference.point,
        reference,
        alpha=alpha,
        alternative=alternative,
        value_scale="absolute",
        method_role="decision",
    )
