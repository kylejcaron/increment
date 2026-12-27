"""Power analysis — sample size, achieved power, minimum detectable effect.

The three arm solvers invert the log-ratio-of-means estimator's variance
with each arm evaluated at ITS OWN mean under the alternative. With
``v = baseline.effective_var``, ``m0 = baseline.mean``, the effective log
ratio ``theta = log1p(relative_lift * compliance)`` and ``m1 = m0 * exp(theta)``,
the planning variance at analyzed arm counts is::

    S^2(theta) = v1 / (n_T * m1^2) + v / (n_C * m0^2)

where ``v1 = v`` for a mean-like metric (equal absolute variance in both
arms) and ``v1 = v * m1 * (1 - m1) / (m0 * (1 - m0))`` for a conversion or
retention metric (a Bernoulli shape sharing the baseline's declared
variance multiplier). Both are planning assumptions, not guarantees for
every data-generating process. A bounded metric's alternative rate must
stay at or below one; the treatment rate exactly one contributes zero
treatment variance.

A conversion or retention plan the runtime routes by counts (unadjusted,
unclustered, fixed horizon, no prior, raw counts; ``Method.conversion_inference``)
is planned the way the runtime decides it: the delta-method contrast where every one of
the four per-arm success and failure counts is dense (``increment.estimation.
conversion_route``) and the finite-sample binomial risk-ratio inversion on the rest. Its power
is the rejection probability of that union over the binomial count lattice
(``increment.power._binomial``), enclosed by what the plan leaves undecided and by the
numerical error of its sum: neither route's power alone, and no function of the two. The
The lattice is enumerated while it fits. Its computed rejection mass is published only when
the internal enclosure bounds its absolute error by ``1e-6`` conditional on the deployed
SciPy/Boost special-function error model; this is not a cross-build floating-point proof.
An enclosure the evaluation budgets leave wider than that is stated by its lower end
(``power_basis="lower_bound"``), and a size or effect reaches a target only when the lower
end does. ``conversion_inference="finite_sample"`` always enumerates. Where the
counts are dense with near certainty and the lattice is too large to enumerate, this model's
closed form applies (``power_basis="asymptotic"``) and ``power`` is the model's own value, not
a bound on the runtime. The Bernoulli shape above applies to every conversion and retention
plan the delta-method route decides.

Because the variance depends on the alternative, a decreasing direction's
noncentrality ``d / S(theta0 - d)`` rises to a single peak and then falls:
the minimum detectable effect is the FIRST distance reaching the target
power inside the admissible distance interval, which can start above zero
or be empty when a shifted null lies outside the effective alternatives
partial compliance can reach. A target above the reachable maximum has no
minimum detectable effect; supplied-effect queries still answer and carry
the missing companion as a numeric null with its reason.

"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import TYPE_CHECKING, Literal, NoReturn, Self, Unpack, cast

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    computed_field,
    field_validator,
    model_validator,
)
from pydantic_core import from_json
from scipy.special import ndtr as _ndtr
from scipy.special import ndtri as _ndtri

from increment._finite_sample_refusals import refuse_finite_sample_metric_type
from increment._literals import Alternative, ConversionInference
from increment.compatibility import PowerDesign, Unsupported, refuse_unsupported
from increment.decision import FixedInference
from increment.errors import (
    PACKAGE_FRAMES,
    CodedModel,
    IncrementRuntimeWarning,
    InvalidRequestError,
    RefusalSpec,
    WarningSpec,
    raiser,
    refusals,
    refuse,
    warn,
)
from increment.estimation._readout_refusals import READOUT_REFUSALS, refuse_percentile_winsorization
from increment.estimation.arm_contract import (
    PERCENTILE_WINSOR_REFUSAL,
    ArmPlanningProcedure,
    RelativeDecisionPolicy,
    arm_planning_support,
)
from increment.estimation.armstats import SummaryStats
from increment.estimation.binomial_rr import FINITE_SAMPLE_MAX_ARM_SIZE, nuisance_beta
from increment.estimation.conversion_route import (
    PlanningRoute,
    dense_extent,
    dense_min_count,
    finite_sample_blocker,
    planning_route,
    refuse_finite_sample_unavailable,
)
from increment.estimation.diagnostics import ESTIMATION_DIAGNOSTICS_ALPHA
from increment.estimation.inference import LOG_DELTA_METHOD_MAX_SE
from increment.estimation.meta import ESTIMATION_META_VAR_FINITE_STRICTLY
from increment.estimation.quantile import (
    QuantileArm,
    _bracket_half_width,
    _bracket_ranks,
    _quantile_n_min,
    quantile_half_width,
)
from increment.estimation.quantile import _raise as _quantile_raise
from increment.estimation.sequential import GaussianScoreMixture
from increment.power._binomial import (
    _PROBABILITY_UNRESOLVED,
    ENUMERATION_CELLS,
    PLANNING_CELL_CEILING,
    RESOLUTION,
    BinomialDecision,
    BinomialPower,
    FiniteRouteUnavailable,
    RejectionGeometry,
    ReplayBoundExceeded,
    Route,
    Routing,
    _Evaluation,
    margin_dominates,
    refused,
    solver_floor,
    solver_refuses,
    structural_floor,
    tail_margin,
    window_cell_bounds,
    window_cells,
    window_decided,
)
from increment.power._search import (
    _LOG_FLOAT_MAX,
    _MDE_NUMERICAL_RESOLUTION,
    _MdeRefusal,
    _noncentrality,
    _se_from_log,
    bisect_first_true,
    float_from_ordinal,
    float_ordinal,
)
from increment.power._sequential_certificate import _BoundaryFamily, _CoefficientModel
from increment.power._sequential_inverse import (
    _resolved_point,
    _SequentialMde,
    _SequentialMdeSearch,
    _SizeBeyondCap,
    _SizeProblem,
    _SizeSearch,
    _SizeUnresolved,
)
from increment.power._shared import POWER_SOLVERS_RELATIVE
from increment.power._shared import (
    cluster_counts as _cluster_counts,
)
from increment.power._shared import (
    compute_arms as _compute_arms,
)
from increment.power._shared import (
    derive_axes_from_baseline as _derive_axes_from_baseline,
)
from increment.power._shared import (
    mde_theta as _mde_theta,
)
from increment.power._shared import (
    power_at as _shared_power_at,
)
from increment.power._shared import (
    power_from_nc as _power_from_nc,
)
from increment.power._shared import (
    validate_relative_lift as _validate_relative_lift,
)
from increment.power._validation import (
    _as_count,
    _require_finite,
    _require_relative_domain,
    _validate_planned_looks,
)
from increment.power.sequential import (
    SequentialPlanningSpec,
    _CountSchedule,
    _CrossingEnclosure,
    _PlannedLooks,
    _require_prospective,
    _resolve_counts,
    _resolve_looks,
    _resolved_estimates,
)
from increment.semantics.models import InferenceSpec, QuantileMetric

if TYPE_CHECKING:
    from increment.errors import _PythonValidationOptions, _ValidationOptions


def _power_at(
    theta: float,
    se2: float,
    design: PowerDesign,
    procedure: ArmPlanningProcedure,
    *,
    dof: float | None = None,
) -> float:
    """Power at a fixed variance, retained for core's existing consumers."""
    return _shared_power_at(theta, se2, design, procedure, dof=dof)


_FLOAT_MAX = sys.float_info.max
# Largest treatment arm the quantile size search probes: the binomial bracket
# ranks stay accurate to well past it, and it exceeds any real population.
_MAX_QUANTILE_ARM = 2**40

MdeUnavailableReason = Literal[
    "unattainable",
    "unrepresentable",
    "numerical_resolution",
    "delta_method_unreliable",
    "at_or_below_null_power",
]
PowerBasis = Literal["asymptotic", "exact", "lower_bound"]


# ``limiting_condition`` is "recording_grid" when target power is at or above
# ``maximum_power``, the largest power the size search found on its grid of
# sizes or in the large-sample limit; "sample_size_limit" when the target is
# reachable only beyond 2**40 units per arm.

_REFUSALS = refusals(
    InvalidRequestError,
    {
        "power.mde_relative_unavailable": "mde_relative is unavailable but mde_unavailable_reason is None: a missing minimum detectable effect must state why",
        "power.mde_unavailable_reason": "mde_unavailable_reason={mde_unavailable_reason!r} contradicts an available mde_relative={mde_relative}",
        "power.cuped_linear_unavailable": RefusalSpec(
            "power.cuped_linear_unavailable",
            InvalidRequestError,
            template="power planning does not construct the requested multicovariate CUPED estimator; plan without variance reduction, or use scalar CUPED on one continuous covariate as an approximation that is not a multicovariate CUPED power claim",
        ),
        "power.minimum_detectable_effect.design_search_minimum": "fixed-horizon design cannot search for a minimum detectable effect when target_power={target} is at or below the null's own crossing probability ({estimate:.6g}); zero distance already qualifies, so no strictly nonzero minimum detectable effect exists",
        "power.baseline.mean": "mean must be > 0",
        "power.baseline.var_zero_variance": "var must be > 0; a zero-variance (deterministic) metric has no power question to answer (every solver divides by the log-ratio variance); from_proportion(p) requires 0 < p < 1",
        "power.baseline.cuped_rho": "cuped_rho must be in (-1, 1)",
        "power.baseline.compliance": "compliance must be in (0, 1]",
        "power.baseline.trigger_rate": "trigger_rate must be in (0, 1]",
        "power.baseline.observed_rate": "observed_rate must be in (0, 1]",
        "power.baseline.cluster_participation": RefusalSpec(
            "power.baseline.cluster_participation",
            InvalidRequestError,
            template="cluster_participation must be finite in (0, 1]",
            keys=frozenset({"cluster_participation", "route"}),
        ),
        "power.baseline.cluster_participation_triggered": RefusalSpec(
            "power.baseline.cluster_participation_triggered",
            InvalidRequestError,
            template="clustered planning requires cluster_participation where trigger_rate or observed_rate leaves out assigned units: count contributing analyzed clusters and recruited assigned clusters in the pilot",
            keys=frozenset(
                {
                    "avg_cluster_size",
                    "cluster_participation",
                    "trigger_rate",
                    "observed_rate",
                    "route",
                }
            ),
        ),
        "power.baseline.cluster_participation_untriggered": RefusalSpec(
            "power.baseline.cluster_participation_untriggered",
            InvalidRequestError,
            template="cluster_participation must be 1.0 where every assigned unit is analyzed (trigger_rate and observed_rate are 1.0)",
            keys=frozenset({"cluster_participation", "trigger_rate", "observed_rate", "route"}),
        ),
        "power.baseline.cluster_analyzed_mean": RefusalSpec(
            "power.baseline.cluster_analyzed_mean",
            InvalidRequestError,
            template="assigned mean {avg_cluster_size}, trigger fraction {trigger_rate}, observed fraction {observed_rate}, and cluster participation {cluster_participation} imply analyzed mean {analyzed_mean}; it must be finite and at least one; recount assigned units and contributing pilot clusters",
            keys=frozenset({"route"}),
        ),
        "power.baseline.icc": "icc must be in [0, 1)",
        "power.baseline.cluster_icc": "cluster_icc must be in [0, 1)",
        "power.baseline.avg_cluster_size": "avg_cluster_size must be >= 1.0 (expected assigned units per randomized cluster), got {avg_cluster_size}",
        "power.baseline.cluster_size_cv": "cluster_size_cv must be >= 0",
        "power.baseline.cluster_icc_avg": RefusalSpec(
            "power.baseline.cluster_icc_avg",
            InvalidRequestError,
            template="cluster_icc={cluster_icc} > 0 requires analyzed mean cluster size > 1 (got {analyzed_mean}); a one-unit contributing cluster does not identify within-cluster correlation; use a pilot with repeated observations within contributing clusters, or leave cluster_icc at 0",
            keys=frozenset({"route"}),
        ),
        "power.baseline.summarystats_bound_pilot": "SummaryStats.n must be >= 2 to bound the pilot variance's own sampling uncertainty (got n={n}); a single unit has no degrees of freedom for a variance estimate",
        "power.baseline.confidence": "confidence must be in (0, 1)",
        "power.baseline.confidence_produces_non": "confidence produces a non-finite variance inflation",
        "power.baseline.mean_den": "mean_den must be > 0, got {mean_den}",
        "power.quantile_baseline.cuped_unsupported": "cuped_rho={cuped_rho} was declared, but a quantile metric has no runtime CUPED route to credit; QuantileBaseline always plans without variance reduction",
        "power.quantile_baseline.metric_not_quantile": "a QuantileBaseline plans a quantile metric, but {metric!r} is declared as {metric_type!r}; plan a quantile metric with ArmPlanningProcedure.standard('quantile'), and any other metric with workflows.planning_baseline(experiment, reader, metric) or a Baseline constructor",
        "power.quantile_baseline.pilot_values_missing": RefusalSpec(
            "power.quantile_baseline.pilot_values_missing",
            InvalidRequestError,
            lambda *, metric_name, n_values, route: (
                "a quantile baseline"
                + ("" if metric_name is None else f" for metric {metric_name!r}")
                + f" carries {n_values} pilot values, but quantile planning needs at least 2 of"
                f" the pilot's per-unit control values; {route}"
            ),
        ),
        "power.quantile_size_search_unreachable": RefusalSpec(
            "power.quantile_size_search_unreachable",
            InvalidRequestError,
            lambda *, power, maximum_power, limiting_condition: (
                f"target power {power} is not reachable for this quantile metric: "
                + (
                    "the pilot's recording grid keeps the quantile's standard error above "
                    f"a floor, so no sample size exceeds power {maximum_power:.6g}; lower "
                    "the target power, plan a larger relative_lift, or record the metric at "
                    "a finer resolution"
                    if limiting_condition == "recording_grid"
                    else "it needs more than 2**40 (about 1.1e12) units per arm; plan a "
                    "larger relative_lift"
                )
            ),
        ),
        "power.quantile_size_search_delta_method_unreliable": RefusalSpec(
            "power.quantile_size_search_delta_method_unreliable",
            InvalidRequestError,
            template="no sample size gives this quantile metric a lift the readout can report: wherever power reaches {power}, the pilot's recording grid keeps the planned combined log-scale standard error at about {log_se:.4g} or more, and the readout refuses a relative lift whose log-scale standard error is {log_se_limit} or more (delta_method_unreliable); record the metric at a finer resolution",
        ),
        "power.power.check": "power must be in [0, 1], got {power}",
        "power.power.effective_var": "effective_var must be > 0, got {effective_var}",
        "power.power_bounds_paired": "power_lower and power_upper are stated together, got power_lower={power_lower!r}, power_upper={power_upper!r}",
        "power.power_bounds_enclose": "the enclosure must satisfy 0 <= power_lower <= power <= power_upper <= 1, got power_lower={power_lower}, power={power}, power_upper={power_upper}",
        "power.power_bounds_required": "power_basis='lower_bound' states the enclosure whose lower end power is: power_lower and power_upper are required",
        "power.power_is_lower_bound": "power_basis='lower_bound' means power is the enclosure's lower end, got power={power} and power_lower={power_lower}",
        "power.log_exp_needs": "log(1 - exp(x)) needs x <= 0, got {x}",
        "power.procedure_armplanningprocedure": "procedure must be ArmPlanningProcedure, got {procedure_type}",
        "power.power_solvers_relative": POWER_SOLVERS_RELATIVE,
        "power.binomial_enclosure_requires_counts": "a binomial planning enclosure requires an unadjusted fixed-horizon conversion or retention count decision, not this {metric_type!r} plan; use achieved_power for model-based point power",
        "power.core.n_per_arm_int": "n_per_arm must be an integer (got {n_per_arm!r})",
        "power.core.n_per_arm_min": "n_per_arm must be >= {minimum} for metric {metric_type!r} (got {n_per_arm})",
        "power.sequential_sample_size": "sequential sample-size power could not meet its numerical tolerance at n_per_arm={n_per_arm}: {reason}",
        "power.sequential_sample_size_target_inside_enclosure": "sequential sample-size target lies inside the certified power enclosure at n_per_arm={n_per_arm}: ({lower}, {upper})",
        "power.relative_lift_lies": "relative_lift={relative_lift} lies below the null boundary (null_lift={null_lift}) but alternative='greater'; no sample size gives this design more than alpha power; flip the alternative or the sign of relative_lift",
        "power.relative_lift_lies_above_null": "relative_lift={relative_lift} lies above the null boundary (null_lift={null_lift}) but alternative='less'; no sample size gives this design more than alpha power; flip the alternative or the sign of relative_lift",
        "power.size_design_relative": "cannot size a design for a relative_lift exactly at the null boundary (relative_lift={relative_lift}, null_lift={null_lift}): the distance to detect is zero, so no finite sample size reaches any power above alpha; pass a lift away from the null (the same refusal segment_pairwise_required_sample_size makes for theta=0)",
        "power.sample_size_detecting": "the sample size detecting relative_lift={relative_lift} against null_lift={null_lift} at this baseline exceeds the sizes the planner can evaluate: the log-scale distance is too small for the planning variance, or the required per-arm count is beyond the closed-form search's range",
        "power.sequential_design_more": "sequential design requires more than 1024x the fixed-horizon sample size to reach power={power}; check the InferenceSpec(kind='asymptotic_mean') declared on ArmPlanningProcedure.standard() for a mismatch with the target relative_lift",
        "power.tau_b": "tau_b must be >= 0, got {tau_b}",
        "power.theta_var_one": "theta and var must be 1-D (one value per segment), got shapes {theta_shape} and {var_shape}",
        "power.theta_var_same": "theta and var must have the same shape, got {theta_shape} vs {var_shape}",
        "power.need_least_segments": "Need at least 2 segments for a joint Q-test power calculation, got {k}",
        "power.theta_contains_non": "theta contains non-finite values",
    },
)

_REFUSALS["estimation.diagnostics.alpha"] = ESTIMATION_DIAGNOSTICS_ALPHA

_REFUSALS["estimation.meta.var_finite_strictly"] = ESTIMATION_META_VAR_FINITE_STRICTLY
_raise = raiser(_REFUSALS)
#: A target at or below the null's own power: shared by every fixed-horizon MDE solver.
_MDE_DESIGN_SEARCH_MINIMUM = _REFUSALS["power.minimum_detectable_effect.design_search_minimum"]


def _require_companion_mde(
    mde_relative: float | None, mde_unavailable_reason: MdeUnavailableReason | None
) -> None:
    """An available minimum detectable effect stays above the shared
    ``-1.0`` floor and carries no unavailability reason; a missing one
    always carries a reason. Shared by every result row that reports the
    companion effect."""
    from increment.power._search import require_reason_when_null

    def invalid(_message: str) -> None:
        if mde_relative is None:
            _raise("power.mde_relative_unavailable")
        _raise(
            "power.mde_unavailable_reason",
            mde_relative=mde_relative,
            mde_unavailable_reason=mde_unavailable_reason,
        )

    require_reason_when_null(
        mde_relative, mde_unavailable_reason, name="mde_relative", invalid=invalid
    )
    if mde_relative is not None:
        _require_relative_domain("mde_relative", mde_relative)


# Domain models


def ratio_linearized_variance(
    mean_num: float, mean_den: float, var_num: float, var_den: float, cov_num_den: float
) -> float:
    """Per-unit variance of a ratio metric, ``Var(Num - R*Den) / mean_den**2`` with
    ``R = mean_num / mean_den``, unvalidated so callers can inspect a degenerate value.

    The quadratic is evaluated exactly over the float inputs: its three terms are of
    comparable size near a proportional cell, so rounding them one by one cancels the
    residual. A non-finite input falls back to plain float arithmetic so it propagates."""
    inputs = (mean_num, mean_den, var_num, var_den, cov_num_den)
    if not all(math.isfinite(x) for x in inputs):
        r = mean_num / mean_den
        return (var_num + r * r * var_den - 2.0 * r * cov_num_den) / (mean_den**2)
    r = Fraction(mean_num) / Fraction(mean_den)
    quad = Fraction(var_num) + r * r * Fraction(var_den) - 2 * r * Fraction(cov_num_den)
    try:
        return float(quad / Fraction(mean_den) ** 2)
    except OverflowError:
        return math.inf if quad > 0 else -math.inf


def _pilot_variance_bound(var: float, df: int, confidence: float = 0.80) -> float:
    """``var`` at its ``confidence``-level one-sided chi-square upper bound on
    ``df`` degrees of freedom, ``var * df / chi2.isf(confidence, df)``.

    A pilot's point-estimate variance understates its own sampling
    uncertainty, so a plug-in would size a 20-unit pilot like a 2M-unit one;
    the factor tends to 1 as ``df`` grows.
    """
    if not 0.0 < confidence < 1.0:
        _raise("power.baseline.confidence")
    from scipy.stats import chi2 as _chi2

    bound = var * df / _chi2.isf(confidence, df)
    if not math.isfinite(bound):
        _raise("power.baseline.confidence_produces_non")
    return bound


_PILOT_VALUES_ROUTE = (
    "rebuild it from the pilot with workflows.planning_baseline(experiment, reader, metric) "
    "or QuantileBaseline.from_control_values(metric, values), or restore a saved dump with "
    "Baseline.model_validate / model_validate_json"
)


def _require_pilot_values(metric_name: object, n_values: int) -> None:
    if n_values < 2:
        _raise(
            "power.quantile_baseline.pilot_values_missing",
            metric_name=metric_name if isinstance(metric_name, str) else None,
            n_values=n_values,
            route=_PILOT_VALUES_ROUTE,
        )


# Three pilot ratios, two operations, and comparison incur at most six
# roundings; eight unit roundoffs bound their error for normal inputs.
_CLUSTER_MEAN_ROUNDOFF = 4 * math.ulp(1.0)


def _analyzed_cluster_mean(
    assigned_mean: float, trigger_rate: float, participation: float
) -> float:
    """Recover a one-unit mean obscured by rounded pilot ratios."""
    mean = assigned_mean * trigger_rate / participation
    return 1.0 if abs(mean - 1.0) <= _CLUSTER_MEAN_ROUNDOFF else mean


def _restores_quantile(payload: object) -> bool:
    """Whether a payload restored through ``Baseline`` names a quantile baseline;
    one that carries no pilot values refuses."""
    if not (isinstance(payload, Mapping) and payload.get("metric_type") == "quantile"):
        return False
    if payload.get("pilot_values") is None:
        _require_pilot_values(payload.get("metric_name"), 0)
    return True


class Baseline(CodedModel, BaseModel):
    """Control-arm assumptions.

    ``model_dump_json()`` is a baseline's saved form, and
    ``Baseline.model_validate_json`` (or ``model_validate`` of ``model_dump()``)
    restores it as the class its ``metric_type`` names: a quantile baseline
    comes back with the pilot values it plans from. A quantile baseline cannot
    be constructed as a plain ``Baseline``.

    Parameters
    ----------
    mean : float
        Control mean; relative lift is expressed against this.
    var : float
        Per-unit outcome variance (control arm, ddof=1 scale).
    cuped_rho : float
        |correlation| with a pre-period covariate; reduces variance by
        ``(1 - rho^2)``. Default 0.0.
    compliance : float
        Expected first-stage uptake lift under encouragement, in
        ``(0, 1]``; inflates required n by ``1 / compliance**2`` since
        the ITT machinery must detect ``delta * compliance``. Default 1.0.
    icc : float
        Intraclass correlation of a factor absorbed via
        ``absorb_one_way`` (categorical CUPED); reduces variance by
        ``(1 - icc)``. See ``from_absorption``. Opposite direction from
        ``cluster_icc``, which inflates variance. Default 0.0.
    cluster_icc : float
        Intraclass correlation of the analyzed score within contributing
        analyzed clusters; inflates variance through the design effect.
    avg_cluster_size : float
        Expected assigned units per randomized cluster; drives recruitment
        counts. Triggered analyses convert this to an analyzed mean size using
        ``avg_cluster_size * trigger_rate * observed_rate / cluster_participation``.
    cluster_size_cv : float
        Coefficient of variation of analyzed sizes among contributing clusters.
    cluster_participation : float | None
        Pilot fraction of recruited clusters contributing analyzed observations.
        Required for clustered planning when some assigned units are not
        analyzed, and defaults to 1.0 only when all of them are.
    trigger_rate : float
        Share of assigned units expected to become treatment-eligible,
        in ``(0, 1]``; inflates required n by 1 / ``trigger_rate``.
        Distinct from ``compliance``, which inflates by the square - use
        ``compliance`` for a diluted-effect readout instead. Default 1.0.
    observed_rate : float
        Share of those units expected to have a value of the metric, in
        ``(0, 1]``, for a metric that leaves out units without one (an order
        value, ``missing="skip"``); inflates required n by
        1 / ``observed_rate``. Default 1.0.
    """

    model_config = ConfigDict(frozen=True)

    mean: float
    var: float
    cuped_rho: float = 0.0
    compliance: float = 1.0
    trigger_rate: float = 1.0
    observed_rate: float = Field(default=1.0, exclude_if=lambda v: v == 1.0)
    icc: float = 0.0
    # Cluster knobs live on Baseline, not PowerDesign: every solver reads variance
    # only through Baseline.effective_var, and `compliance` set that precedent.
    cluster_icc: float = 0.0
    avg_cluster_size: float = 1.0
    cluster_size_cv: float = 0.0
    cluster_participation: float | None = None
    metric_type: Literal["mean", "conversion", "retention", "ratio", "quantile"] = Field(
        default="mean", exclude_if=lambda v: v == "mean"
    )

    # A quantile payload restores as the subclass that keeps its pilot values,
    # with the caller's options and validation mode.
    @classmethod
    def model_validate(cls, obj: object, **options: Unpack[_PythonValidationOptions]) -> Self:
        if cls is Baseline and _restores_quantile(obj):
            return cast("Self", QuantileBaseline.model_validate(obj, **options))
        return super().model_validate(obj, **options)

    @classmethod
    def model_validate_json(
        cls, json_data: str | bytes | bytearray, **options: Unpack[_ValidationOptions]
    ) -> Self:
        if cls is Baseline:
            try:
                payload = from_json(json_data)
            except ValueError:
                payload = None  # malformed JSON refuses in the ordinary validation below
            if _restores_quantile(payload):
                return cast("Self", QuantileBaseline.model_validate_json(json_data, **options))
        return super().model_validate_json(json_data, **options)

    @classmethod
    def model_validate_strings(cls, obj: object, **options: Unpack[_ValidationOptions]) -> Self:
        if cls is Baseline and _restores_quantile(obj):
            return cast("Self", QuantileBaseline.model_validate_strings(obj, **options))
        return super().model_validate_strings(obj, **options)

    @model_validator(mode="after")
    def _check(self) -> Baseline:
        if type(self) is Baseline and self.metric_type == "quantile":
            # A plain Baseline has no field for the pilot values a quantile plans from.
            _require_pilot_values(None, 0)
        _require_finite("mean", self.mean)
        if self.mean <= 0:
            _raise("power.baseline.mean")
        _require_finite("var", self.var)
        if self.var <= 0:
            _raise("power.baseline.var_zero_variance")
        if not -1 < self.cuped_rho < 1:
            _raise("power.baseline.cuped_rho")
        if not 0 < self.compliance <= 1:
            _raise("power.baseline.compliance")
        if not 0 < self.trigger_rate <= 1:
            _raise("power.baseline.trigger_rate")
        if not 0 < self.observed_rate <= 1:
            _raise("power.baseline.observed_rate")
        if not 0.0 <= self.icc < 1.0:
            _raise("power.baseline.icc")
        if not 0.0 <= self.cluster_icc < 1.0:
            _raise("power.baseline.cluster_icc")
        if self.cluster_participation is not None:
            _require_finite("cluster_participation", self.cluster_participation)
            if not 0.0 < self.cluster_participation <= 1.0:
                _raise(
                    "power.baseline.cluster_participation",
                    cluster_participation=self.cluster_participation,
                    route="count contributing clusters / assigned clusters in the pilot",
                )
        if self._analyzed_share == 1.0:
            if self.cluster_participation not in (None, 1.0):
                _raise(
                    "power.baseline.cluster_participation_untriggered",
                    trigger_rate=self.trigger_rate,
                    observed_rate=self.observed_rate,
                    cluster_participation=self.cluster_participation,
                    route="use full participation, or set the rate that leaves units out",
                )
        elif self.avg_cluster_size > 1.0 and self.cluster_participation is None:
            _raise(
                "power.baseline.cluster_participation_triggered",
                trigger_rate=self.trigger_rate,
                observed_rate=self.observed_rate,
                avg_cluster_size=self.avg_cluster_size,
                cluster_participation=None,
                route="count contributing clusters / assigned clusters in the pilot",
            )
        _require_finite("avg_cluster_size", self.avg_cluster_size)
        if self.avg_cluster_size < 1.0:
            _raise("power.baseline.avg_cluster_size", avg_cluster_size=self.avg_cluster_size)
        _require_finite("cluster_size_cv", self.cluster_size_cv)
        if self.cluster_size_cv < 0.0:
            _raise("power.baseline.cluster_size_cv")
        analyzed_mean = self.avg_cluster_size
        if self.cluster_participation is not None:
            analyzed_mean = _analyzed_cluster_mean(
                self.avg_cluster_size, self._analyzed_share, self.cluster_participation
            )
            if not math.isfinite(analyzed_mean) or analyzed_mean < 1.0:
                _raise(
                    "power.baseline.cluster_analyzed_mean",
                    avg_cluster_size=self.avg_cluster_size,
                    trigger_rate=self.trigger_rate,
                    observed_rate=self.observed_rate,
                    cluster_participation=self.cluster_participation,
                    analyzed_mean=analyzed_mean,
                    route="recount assigned units and contributing pilot clusters",
                )
        if self.cluster_icc > 0.0 and analyzed_mean <= 1.0:
            _raise(
                "power.baseline.cluster_icc_avg",
                cluster_icc=self.cluster_icc,
                analyzed_mean=analyzed_mean,
                route="use a pilot with within-cluster replication, or leave cluster_icc at 0",
            )
        return self

    # Computed
    @property
    def _analyzed_share(self) -> float:
        """The share of assigned units that the analysis uses."""
        return self.trigger_rate * self.observed_rate

    @property
    def design_effect(self) -> float:
        """Kish DEFF on analyzed sizes of contributing clusters."""
        if self.avg_cluster_size <= 1.0 or self.cluster_icc == 0.0:
            return 1.0
        participation = 1.0 if self.cluster_participation is None else self.cluster_participation
        analyzed_mean = _analyzed_cluster_mean(
            self.avg_cluster_size, self._analyzed_share, participation
        )
        m_eff = (1.0 + self.cluster_size_cv**2) * analyzed_mean
        return 1.0 + (m_eff - 1.0) * self.cluster_icc

    @property
    def effective_var(self) -> float:
        """Variance after CUPED / absorption reduction and cluster inflation.

        ``var * (1 - rho^2) * (1 - icc) * design_effect``. The factors are
        applied independently for planning purposes only: the underlying
        estimators (CUPED regression, factor absorption, cluster-robust
        variance) are not jointly fit and do not compose in production
        (see ``docs/guides/cuped.md``). ``icc`` reduces variance by
        absorbing a nuisance factor; ``cluster_icc`` inflates it because
        randomization happened at a coarser grain - stacking them is an
        independent-factors approximation, not a fitted joint model.
        """
        return self.var * (1 - self.cuped_rho**2) * (1 - self.icc) * self.design_effect

    # Constructors

    @classmethod
    def from_summary(
        cls,
        s: SummaryStats,
        cuped_rho: float = 0.0,
        *,
        confidence: float = 0.80,
        metric_type: Literal["mean", "conversion", "retention", "ratio", "quantile"] = "mean",
    ) -> Baseline:
        """Build from a pilot experiment's summary statistics.

        ``s.var`` is inflated to its ``confidence``-level one-sided upper
        confidence bound (chi-square, ``s.n - 1`` degrees of freedom)
        before use: a point-estimate variance from a small pilot
        understates the true sampling uncertainty in the variance itself,
        so a naive plug-in would size/power a 20-unit pilot identically to
        a 2M-unit one. The inflation factor is ``df / chi2.isf(confidence, df)``
        and vanishes as ``s.n -> inf`` (that ratio -> 1).

        Raises ``ValueError`` if ``s.n < 2``: a variance has no degree of
        freedom to bound below that.
        """
        if s.n < 2:
            _raise("power.baseline.summarystats_bound_pilot", n=s.n)
        var = _pilot_variance_bound(s.var, s.n - 1, confidence)
        return cls(mean=s.mean, var=var, cuped_rho=cuped_rho, metric_type=metric_type)

    @classmethod
    def from_proportion(cls, p: float, cuped_rho: float = 0.0) -> Baseline:
        """Build from a Bernoulli proportion (mean=p, var=p*(1-p)).

        This is the natural constructor for conversion / retention metrics.
        """
        return cls(mean=p, var=p * (1 - p), cuped_rho=cuped_rho, metric_type="conversion")

    @classmethod
    def from_absorption(cls, mean: float, var: float, icc: float) -> Baseline:
        """Build a Baseline that credits an absorbed factor's SE reduction.

        Absorption-aware analogue of ``cuped_rho``: ``icc`` is the
        intraclass correlation a live ``AbsorptionResult.icc`` (from
        ``absorb_one_way``) measures for a one-way factor - the share of
        ``var`` between factor levels. ``effective_var`` applies the
        first-order reduction ``var * (1 - icc)``, the absorption
        analogue of CUPED's ``var * (1 - rho^2)``; not to be confused
        with ``cluster_icc``, which inflates variance via the design
        effect instead of reducing it.

        Only changes ``effective_var`` on the input side, so it feeds
        every solver's ``se2`` the same way regardless of inference axis.

        The ``(1 - icc)`` mapping is a planning approximation, calibrated in
        simulation: on one-way-factor data at ICC 0.04-0.80 (see
        ``tests/power/test_absorption_knob.py``), the predicted SE cut
        ``1 - sqrt(1 - icc)`` lies within about a percentage point of the
        ``AbsorptionResult.se_reduction`` it was compared with. That diagnostic
        is a mixed-reference comparison against the independent-unit SE on the
        same cells, so the calibration holds only in that regime and is not a
        general guarantee of variance reduction. At ``icc=0`` this returns
        ``effective_var == var`` exactly: ``absorb_one_way`` reports a nonzero
        ``se_reduction`` (about 0.5-1%) even at true ICC 0, a finite-K
        clustering artifact, so the ``icc`` knob here must not credit it.

        Does not compose with CUPED in the estimator: ``absorb_one_way``
        and a CUPED regression are not jointly fit against the same
        data, so stacking ``icc`` and ``cuped_rho`` is a planning
        approximation, not a guarantee both reductions are
        simultaneously achievable.
        """
        return cls(mean=mean, var=var, icc=icc)

    @classmethod
    def from_ratio(
        cls,
        mean_num: float,
        mean_den: float,
        var_num: float,
        var_den: float,
        cov_num_den: float,
        cuped_rho: float = 0.0,
    ) -> Baseline:
        """Build from a ratio metric's pilot moments (numerator over denominator).

        The per-unit quantity a ratio's power question needs is NOT the
        numerator's variance -- it is the linearized ``Var(y - R*den) /
        mean_den**2`` (``R = mean_num / mean_den``), which also charges
        for the denominator's own variance and its covariance with the
        numerator. Passing the numerator's variance alone (e.g. via the
        bare constructor) silently under- or over-states the required
        sample size for any ratio metric whose denominator varies across
        units (sessions per user, items per cart, and so on).

        ``mean_num``/``mean_den``: per-unit numerator/denominator means.
        ``var_num``/``var_den``: per-unit numerator/denominator variances
        (ddof=1). ``cov_num_den``: per-unit covariance between numerator
        and denominator (ddof=1).

        This is the same linearization the estimation-side
        ``RatioVarianceModel`` uses from ``ArmStats``' ``cyden`` / ``cden2``
        / ``ref_den`` moments (see
        ``increment.estimation.variance.ratio_moments``); it is not a new
        statistic, just a missing constructor for the same math.
        """
        if mean_den <= 0:
            _raise("power.baseline.mean_den", mean_den=mean_den)
        var = ratio_linearized_variance(mean_num, mean_den, var_num, var_den, cov_num_den)
        return cls(mean=mean_num / mean_den, var=var, cuped_rho=cuped_rho, metric_type="ratio")


class _ProjectionMemo:
    """A cache that never takes part in equality: two baselines from the same
    pilot compare equal whether or not either has been planned yet."""

    __slots__ = ("entries",)

    def __init__(self) -> None:
        self.entries: dict[tuple[float, float], _QuantileProjection] = {}

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _ProjectionMemo)

    __hash__ = None  # type: ignore[assignment]


def _finite_pilot(raw: np.ndarray) -> np.ndarray:
    """``raw`` when every pilot value is finite; otherwise the quantile
    readout's own non-finite refusal."""
    if not np.isfinite(raw).all():
        _quantile_raise(
            "estimation.quantile.values_contain_non", n_bad=int((~np.isfinite(raw)).sum())
        )
    return raw


class QuantileBaseline(Baseline):
    """A ``Baseline`` for quantile-metric planning.

    Build one with ``workflows.planning_baseline(experiment, reader, metric)``, which passes the
    declared metric and the pilot's control-arm values to
    ``from_control_values``. Its variance comes from the
    runtime's own order-statistic construction
    (``increment.estimation.quantile.log_quantile_se``) re-evaluated at
    each candidate sample size, not from a single statistical quantity a
    caller could otherwise be asked to supply.

    Records which metric it was built for (``metric_name``) alongside the
    quantile level (``quantile_q``); every solver echoes both on
    ``PowerResult`` so reusing one metric's baseline to plan a different
    metric is visible in the answer rather than silently mis-sizing a
    design. ``cuped_rho`` is refused (not merely defaulted and silently
    trusted): a quantile metric has no runtime CUPED route to credit.

    ``pilot_values`` holds the pilot's control-arm values in ascending order.
    They are part of the saved form, so a restored baseline plans as the
    original did, and they are left out of the repr. Fewer than two, or any
    value that is not finite, refuse.
    """

    model_config = ConfigDict(frozen=True)
    metric_name: str
    quantile_q: float = Field(gt=0.0, lt=1.0)
    metric_type: Literal["mean", "conversion", "retention", "ratio", "quantile"] = Field(
        default="quantile", frozen=True, exclude_if=lambda v: v == "mean"
    )
    cuped_rho: float = Field(default=0.0, frozen=True)
    # The pilot's own control-arm values, ascending -- the deterministic
    # SE projection's only input: not a fitted parametric quantity, not a
    # precomputed SE-at-n table.
    pilot_values: tuple[float, ...] = Field(default=(), repr=False)
    # The pilot's projection at each (quantile, alpha) it has been planned at.
    _projections: _ProjectionMemo = PrivateAttr(default_factory=lambda: _ProjectionMemo())

    @field_validator("pilot_values")
    @classmethod
    def _finite_sorted_pilot(cls, values: tuple[float, ...]) -> tuple[float, ...]:
        return tuple(np.sort(_finite_pilot(np.asarray(values, dtype=float))).tolist())

    @model_validator(mode="after")
    def _check_quantile(self) -> QuantileBaseline:
        if self.cuped_rho != 0.0:
            _raise("power.quantile_baseline.cuped_unsupported", cuped_rho=self.cuped_rho)
        _require_pilot_values(self.metric_name, len(self.pilot_values))
        return self

    @classmethod
    def from_control_values(cls, metric: QuantileMetric, values: np.ndarray) -> QuantileBaseline:
        """Plan the declared quantile ``metric`` from a pilot's control-arm
        per-unit values.

        ``mean`` is the pilot's sample quantile. ``var`` is the per-unit
        variance the runtime's standard error implies at the pilot's own
        size ``m`` and a reference alpha of 0.05, ``m * (mean * se)**2``
        (the delta method on ``log Q``). The solvers never read ``var``:
        they re-evaluate the order-statistic construction at each
        candidate sample size and the procedure's own alpha.
        """
        if not isinstance(metric, QuantileMetric):
            _raise(
                "power.quantile_baseline.metric_not_quantile",
                metric=getattr(metric, "name", None),
                metric_type=getattr(metric, "type", type(metric).__name__),
            )
        raw = np.asarray(values, dtype=float)
        if raw.ndim != 1:
            _quantile_raise("estimation.quantile.values_one_dimensional", shape=raw.shape)
        pilot = np.sort(_finite_pilot(raw))
        projection = _QuantileProjection.of(pilot, metric.quantile, 0.05)
        return cls(
            metric_name=metric.name,
            quantile_q=metric.quantile,
            mean=projection.arm.point,
            var=pilot.size * (projection.arm.point * projection.se(pilot.size)) ** 2,
            pilot_values=tuple(pilot.tolist()),
        )

    def _projection(self, alpha: float) -> _QuantileProjection:
        key = (self.quantile_q, alpha)
        projection = self._projections.entries.get(key)
        if projection is None:
            projection = _QuantileProjection.of(
                np.asarray(self.pilot_values), self.quantile_q, alpha
            )
            self._projections.entries[key] = projection
        return projection


class PowerResult(CodedModel, BaseModel):
    """Result of a power-analysis solver.

    Parameters
    ----------
    n_per_arm : int
        Number of units in the treatment arm.
    n_total : int
        Total N across both arms.
    power : float
        Planned power at the computed / given sample size, under the model
        named by ``power_basis``. For ``required_sample_size`` and
        ``achieved_power`` it describes the SUPPLIED effect; for
        ``minimum_detectable_effect`` it describes the returned effect's
        implied absolute alternative, which can exceed the target when the
        answer is a domain endpoint. Enumerated binomial power is computed rejection
        mass: the point when its enclosure resolves maximum absolute error to
        ``1e-6``, otherwise the enclosure's lower end (``power_basis="lower_bound"``).
        Either is conditional on the deployed SciPy/Boost special-function error
        model; this is not a cross-build proof, and it is not a confidence bound.
        Where the basis is ``"asymptotic"``, power is the planning model's own value.
    power_lower, power_upper : float | None
        The computed enclosure of an enumerated binomial power: the runtime's rejection
        probability lies in ``[power_lower, power_upper]`` conditional on the same error
        model, and ``power`` lies in it too. ``None`` for a closed-form or sequential plan.
    power_basis : {"asymptotic", "exact", "lower_bound"}
        How ``power`` was computed. ``"asymptotic"`` is the log-ratio planning
        model; ``"exact"`` is the runtime's decision summed over the binomial count
        lattice with a resolved computed enclosure; ``"lower_bound"`` is the lower
        end of an enclosure the evaluation budgets leave wider than ``1e-6``, which
        sizing and detection decide from (a target is reached only when the lower
        end reaches it).
    numerical_qualification : {"closed_form_model_only_v1", "sequential_crossing_quadrature_v1", "scipy_special_function_error_model_conditional_v1"}
        Arithmetic scope accompanying the planning basis in saved results.
        Sequential asymptotic power uses its crossing quadrature; finite-sample
        enclosure claims, resolved or a lower bound, are conditional on deployed SciPy
        special-function error allowance, not uniform across builds.
    mde_relative : float | None
        Minimum detectable relative effect on the complier scale, expressed
        RELATIVE TO the declared null; a lower compliance rescales it up. Its
        ABSOLUTE alternative composes against the null rather than adding
        lifts: ``(decision.null_lift + (1 + decision.null_lift) *
        (mde_relative * baseline.compliance)) / baseline.compliance``, which
        is ``null_lift + (1 + null_lift) * mde_relative`` at ``compliance=1``.
        The search scores each candidate at that composed lift as
        ``achieved_power`` evaluates it, so it reaches the target power there
        even where float64 rounding moves it off the exact composition; a
        composed lift on the null's wrong side counts as the null itself.
        Positive for two-sided and one-sided
        "greater"; negative for one-sided "less". ``None`` when no minimum
        detectable effect exists at the design's target power -- a valid
        supplied-effect answer can still be reported then -- with the cause
        in ``mde_unavailable_reason``. Fixed-horizon binomial searches may skip a
        straddling band whose unprobed interior could already certify the target under the
        same budgets. The returned effect certifies its own target; it does not certify global
        minimality.
    mde_unavailable_reason : {"unattainable", "unrepresentable", "numerical_resolution", "delta_method_unreliable", "at_or_below_null_power"} | None
        Why ``mde_relative`` is ``None``: the target power exceeds every
        admissible alternative's power (``unattainable``), the admissible
        answer has no float64 representation (``unrepresentable``), the
        search could not resolve it within its numerical limits
        (``numerical_resolution``), every effect reaching the target has a
        planned combined log-scale standard error at or above the 0.5 at
        which the runtime's relative-lift estimate refuses
        (``delta_method_unreliable``, the runtime's own reason), or the
        target is at or below the null's own rejection probability, so zero
        distance already reaches it and no strictly nonzero effect is the
        minimum (``at_or_below_null_power``). ``None`` whenever
        ``mde_relative`` is available; a missing effect always carries a reason.
    effective_var : float
        Per-unit variance for asymptotic planning, after the effective decision
        method's CUPED / factor-absorption reduction and cluster design effect.
        Sensitivity-only CUPED receives no reduction, so this may differ from
        the caller's ``Baseline.effective_var``. Exact and approximate binomial
        plans report it as metadata; their power uses event rates and counts.
        For a ``QuantileBaseline``, the per-unit variance its pilot's standard
        error implies (see ``QuantileBaseline.from_control_values``).
    n_clusters_per_arm : int | None
        Randomization clusters needed in the treatment arm,
        ``ceil(n_per_arm / baseline.avg_cluster_size)``. ``None`` under
        unit randomization.
    n_clusters_total : int | None
        Randomization clusters across both arms, ceiled per arm and
        summed (not ceiled once on ``n_total``, since a part-cluster in
        each arm costs two whole clusters). ``None`` under unit
        randomization.
    n_triggered_per_arm, n_triggered_total : int | None
        Units actually entering a triggered analysis (``n_per_arm``/``n_total``
        times ``trigger_rate`` and ``observed_rate``). ``None`` when
        no ``trigger_rate`` was declared; ``n_per_arm``/``n_total``
        always count assigned units.
    expected_n_total : int | None
        Expected total assigned units a sequential design has enrolled when
        it stops under the solved-for effect, rounded once. Each planned look
        is resolved to the integer arm counts it analyzes; a first boundary
        exit on either side is charged the units enrolled at its look, and
        the never-crossing remainder ``n_total``. This is the economic
        counterpart to ``n_total`` (the worst-case, never-stops-early size).
        ``None`` when no ``inference`` spec was given (a fixed-horizon design
        always runs to ``n_total``).
    inference_to_declare : InferenceSpec | None
        The exact runtime ``InferenceSpec`` this plan assumed -- pass it to
        ``InferenceSpec`` (or a YAML ``inference:`` block) at runtime
        declaration so the runtime's boundary is tuned from the same N
        planning assumed. ``None`` for a fixed-horizon result.
    planned_metric_name, planned_quantile : str | None, float | None
        The metric name and quantile level a ``QuantileBaseline`` was
        built for (``workflows.planning_baseline``), echoed here so
        a caller who reuses one metric's baseline to plan a different
        metric sees the mismatch stated in the answer instead of
        discovering it, if at all, from a silently mis-sized design.
        ``None`` for every non-quantile metric.
    """

    @computed_field
    @property
    def numerical_qualification(
        self,
    ) -> Literal[
        "closed_form_model_only_v1",
        "sequential_crossing_quadrature_v1",
        "scipy_special_function_error_model_conditional_v1",
    ]:
        """Arithmetic scope of the reported model, not its statistical guarantee."""
        if self.power_basis == "asymptotic":
            return (
                "sequential_crossing_quadrature_v1"
                if self.inference_to_declare is not None
                else "closed_form_model_only_v1"
            )
        return "scipy_special_function_error_model_conditional_v1"

    model_config = ConfigDict(frozen=True)

    n_per_arm: int
    n_total: int
    power: float
    power_lower: float | None = None
    power_upper: float | None = None
    power_basis: PowerBasis
    mde_relative: float | None
    mde_unavailable_reason: MdeUnavailableReason | None = None
    effective_var: float
    n_clusters_per_arm: int | None = None  # None = unit randomization
    n_clusters_total: int | None = None
    n_triggered_per_arm: int | None = None  # None = no trigger rate declared
    n_triggered_total: int | None = None
    expected_n_total: int | None = None  # None = no inference spec (fixed-horizon)
    inference_to_declare: InferenceSpec | None = None
    planned_metric_name: str | None = None
    planned_quantile: float | None = None

    @property
    def planned_for(self) -> str | None:
        """``"planned for metric <name> at quantile <q>"`` when this
        result was sized for a quantile metric, else ``None``."""
        if self.planned_metric_name is None:
            return None
        name, q = self.planned_metric_name, self.planned_quantile
        return f"planned for metric {name!r} at quantile {q}"

    def __repr__(self) -> str:
        size = f"n_per_arm={self.n_per_arm}, n_total={self.n_total}"
        if self.expected_n_total is not None:
            size += f", expected_n_total={self.expected_n_total} (sequential)"
        if self.n_triggered_total is not None:
            size += f", n_triggered_total={self.n_triggered_total}"
        if self.n_clusters_total is not None:
            size += f", n_clusters_total={self.n_clusters_total}"
        mde = (
            f"{self.mde_relative:+.4g} relative to null"
            if self.mde_relative is not None
            else f"unavailable ({self.mde_unavailable_reason})"
        )
        sequential = (
            "fixed-horizon"
            if self.inference_to_declare is None
            else f"sequential ({self.inference_to_declare.kind})"
        )
        planned = "" if self.planned_for is None else f", {self.planned_for}"
        bounds = (
            ""
            if self.power_basis != "lower_bound"
            else f"power_lower={self.power_lower:.4g}, power_upper={self.power_upper:.4g}, "
        )
        return (
            "PowerResult(\n"
            f"  {size},\n"
            f"  power={self.power:.4g}, power_basis={self.power_basis!r}, {bounds}\n"
            f"  mde_relative={mde}, effective_var={self.effective_var:.4g},\n"
            f"  plan={sequential}{planned}\n"
            ")"
        )

    __str__ = __repr__

    def __repr_args__(self) -> list[tuple[str, object]]:
        size = f"n_per_arm={self.n_per_arm}, n_total={self.n_total}"
        if self.expected_n_total is not None:
            size += f", expected_n_total={self.expected_n_total} (sequential)"
        if self.n_triggered_total is not None:
            size += f", n_triggered_total={self.n_triggered_total}"
        if self.n_clusters_total is not None:
            size += f", n_clusters_total={self.n_clusters_total}"
        mde = (
            f"{self.mde_relative:+.4g} relative to null"
            if self.mde_relative is not None
            else f"unavailable ({self.mde_unavailable_reason})"
        )
        sequential = (
            "fixed-horizon"
            if self.inference_to_declare is None
            else f"sequential ({self.inference_to_declare.kind})"
        )
        args: list[tuple[str, object]] = [
            ("size", size),
            ("power", self.power),
            ("power_basis", self.power_basis),
        ]
        if self.power_basis == "lower_bound":
            args.append(("power_lower", self.power_lower))
            args.append(("power_upper", self.power_upper))
        args += [
            ("mde_relative", mde),
            ("effective_var", self.effective_var),
            ("plan", sequential),
        ]
        if self.planned_for is not None:
            args.append(("planned_for", self.planned_for))
        return args

    @model_validator(mode="after")
    def _check(self) -> PowerResult:
        """Closing invariant every solver's result satisfies regardless
        of path: a probability stays in ``[0, 1]``, stated bounds enclose it (and are
        the power itself when the basis is its lower end), an available relative
        effect stays above the shared ``-1.0`` floor and carries no
        unavailability reason, a missing one always does, and every
        numeric field is finite."""
        _require_finite("power", self.power)
        if not 0.0 <= self.power <= 1.0:
            _raise("power.power.check", power=self.power)
        self._check_bounds()
        _require_companion_mde(self.mde_relative, self.mde_unavailable_reason)
        _require_finite("effective_var", self.effective_var)
        if self.effective_var <= 0.0:
            _raise("power.power.effective_var", effective_var=self.effective_var)
        return self

    def _check_bounds(self) -> None:
        lower, upper = self.power_lower, self.power_upper
        if (lower is None) != (upper is None):
            _raise("power.power_bounds_paired", power_lower=lower, power_upper=upper)
        if lower is None or upper is None:
            if self.power_basis == "lower_bound":
                _raise("power.power_bounds_required")
            return
        _require_finite("power_lower", lower)
        _require_finite("power_upper", upper)
        if not 0.0 <= lower <= self.power <= upper <= 1.0:
            _raise(
                "power.power_bounds_enclose", power_lower=lower, power=self.power, power_upper=upper
            )
        if self.power_basis == "lower_bound" and self.power != lower:
            _raise("power.power_is_lower_bound", power=self.power, power_lower=lower)


# Internal helpers


def _expected_n_total(expected_fraction: float | None, n_total: int) -> int | None:
    """Expected stopping enrollment, rounded once.

    ``expected_fraction`` is the expected enrollment of a resolved count
    schedule as a fraction of its final enrollment ``n_total``, or ``None``
    for fixed-horizon designs.
    """
    if expected_fraction is None:
        return None
    return round(expected_fraction * n_total)


def _planned_quantile_fields(baseline: Baseline) -> tuple[str | None, float | None]:
    """``(planned_metric_name, planned_quantile)``: the metric and
    quantile level a ``QuantileBaseline`` was built for, or ``(None,
    None)`` for every other baseline."""
    if isinstance(baseline, QuantileBaseline):
        return baseline.metric_name, baseline.quantile_q
    return None, None


def _is_bounded_metric(procedure: ArmPlanningProcedure) -> bool:
    """Conversion and retention rates live in ``(0, 1]`` and carry a Bernoulli shape."""
    return procedure.metric.metric_type in ("conversion", "retention")


def _log1mexp(x: float) -> float:
    """``log(1 - exp(x))`` for ``x <= 0``; ``-inf`` exactly at ``x == 0``."""
    if x == 0.0:
        return -math.inf
    if x > 0.0:
        _raise("power.log_exp_needs", x=x)
    if x < -math.log(2.0):
        return math.log1p(-math.exp(x))
    return math.log(-math.expm1(x))


def _require_bracket(n: int, q: float, alpha: float) -> tuple[int, int]:
    """1-based ranks of the runtime's order-statistic bracket at size ``n``,
    refusing with the runtime's own code where none exists."""
    ranks = _bracket_ranks(n, q, alpha)
    if ranks is None:
        _quantile_raise(
            "estimation.quantile.too_small_bound",
            n=n,
            q=q,
            level=1.0 - alpha,
            n_min=_quantile_n_min(q, alpha),
        )
    return ranks


# Shift standard deviations spanned by the exact integration below: the
# normal mass beyond eight is under 1.3e-15, folded into the end pieces.
_SHIFT_SPAN = 8.0


@dataclass(frozen=True, slots=True)
class _QuantileProjection:
    """The runtime's quantile SE on a pilot of size ``m``, projected onto
    another sample size ``n`` and evaluated by the runtime's own rule,
    ``increment.estimation.quantile.quantile_half_width``.

    Where the pilot's bracket holds no tie, its log distances from the point
    shrink by ``s = sqrt(m / n)``, the asymptotic quantile-SE rate. Where it
    holds one, the data are recorded on a grid and the runtime's point and
    bracket ends fall on recorded values, so they are read from the pilot's
    recorded distribution at the bracket's rank probabilities ``a / n`` and
    ``b / n``. A sample of size ``n`` sharing ``min(m, n)`` units with the
    pilot sees that distribution through an ECDF differing from the pilot's
    near ``q`` by a normal shift of variance ``q (1 - q) |1/m - 1/n|``, so
    the half-width is averaged over that shift, which moves the point and
    both ends together: where the quantile falls within its recording cell
    is known only to the pilot's own precision. The shared units also bound
    the shift: a subsample's ``a``-th smallest value is at least the pilot's
    ``a``-th, and a sample extending the pilot has its ``a``-th smallest at
    most the pilot's ``a``-th, with the mirror bounds at ``b``.

    The integrand is constant between the shifts at which one of the three
    reads crosses a change of recorded value, so the average is the sum of
    each piece's half-width times its normal mass, exactly.

    The pilot's tie flag is kept, and the count of repeated values the 95%
    bracket spans shrinks with the bracket (``1 + (r - 1) s``). Beyond the
    pilot's size the point settles on a recorded value, so the floor and
    cell move from the pilot's own values by ``1 - m / n`` toward ``limit``:
    every value repeats, and the floor is one recording step from the point.
    At ``n == m`` the shift is zero and this is the runtime's SE on the
    pilot, bit for bit.
    """

    pilot: np.ndarray  # ascending
    alpha: float
    z: float
    arm: QuantileArm  # the pilot's own facts
    limit: QuantileArm  # the facts as n grows without bound
    lower: float  # Y_(a)
    upper: float  # Y_(b)
    tied: bool
    # Probabilities at which the pilot's recorded value changes, reading
    # rank ``k`` for probabilities in ``[(k - 1/2) / m, (k + 1/2) / m)``.
    edges: np.ndarray

    @classmethod
    def of(cls, pilot_sorted: np.ndarray, q: float, alpha: float) -> _QuantileProjection:
        a, b = _require_bracket(pilot_sorted.size, q, alpha)
        arm = QuantileArm.of(pilot_sorted, q)
        lower, upper = float(pilot_sorted[a - 1]), float(pilot_sorted[b - 1])
        if arm.point <= 0.0 or lower <= 0.0:
            _quantile_raise(
                "estimation.quantile.quantile_positive_log", q=q, point=arm.point, lo=lower
            )
        bracket = pilot_sorted[a - 1 : b]
        # With every value recorded twice, the runtime's cell is the full step.
        step = QuantileArm.of(np.repeat(pilot_sorted, 2), q).cell
        limit = replace(
            arm,
            floor=math.log1p(step / arm.point),
            cell=step,
            repeated=min(arm.repeated, 1),
        )
        changes = np.flatnonzero(pilot_sorted[1:] != pilot_sorted[:-1]) + 1
        from scipy.stats import norm as _norm

        return cls(
            pilot=pilot_sorted,
            alpha=alpha,
            z=float(_norm.isf(alpha / 2.0)),
            arm=arm,
            limit=limit,
            lower=lower,
            upper=upper,
            tied=bool(np.any(bracket[1:] == bracket[:-1])),
            edges=(changes + 0.5) / pilot_sorted.size,
        )

    def arm_at(self, n: int) -> QuantileArm:
        """The runtime's arm facts projected to size ``n``."""
        m, r = self.pilot.size, self.arm.repeated
        repeated = 0 if r == 0 else math.floor(1.0 + (r - 1) * math.sqrt(m / n))
        settle = max(0.0, 1.0 - m / n)
        return replace(
            self.arm,
            floor=self.arm.floor + (self.limit.floor - self.arm.floor) * settle,
            cell=self.arm.cell + (self.limit.cell - self.arm.cell) * settle,
            repeated=repeated,
        )

    def _half_width(self, arm: QuantileArm, lower: float, upper: float) -> float:
        """The runtime's rule before its positivity check: zero where the
        bracket has collapsed onto one value; refuses a non-positive end."""
        if lower <= 0.0:
            _quantile_raise(
                "estimation.quantile.quantile_positive_log", q=arm.q, point=arm.point, lo=lower
            )
        return _bracket_half_width(arm, lower, upper, tied=self.tied)

    def _recorded(self, probability: float) -> float:
        """The pilot's recorded value at ``probability``: its order statistic
        of rank ``round(m * probability)``, clipped to the sample."""
        m = self.pilot.size
        return float(self.pilot[min(max(math.floor(m * probability + 0.5), 1), m) - 1])

    def _cuts(self, offset: float, lo: float, hi: float) -> np.ndarray:
        """Shifts strictly inside ``(lo, hi)`` at which the read at
        ``offset + shift`` crosses a change of recorded value."""
        start, stop = np.searchsorted(self.edges, (lo + offset, hi + offset), side="right")
        cuts = self.edges[start:stop] - offset
        return cuts[cuts < hi]

    def _shifted_half_width(
        self,
        arm: QuantileArm,
        lower_p: float,
        upper_p: float,
        shift_sd: float,
        shift_lo: float,
        shift_hi: float,
    ) -> float:
        """The runtime's half-width on the pilot's recorded distribution with
        the bracket at probabilities ``(lower_p, upper_p)``, averaged exactly
        over a normal shift of the ECDF near ``q`` with standard deviation
        ``shift_sd`` and support clipped to ``[shift_lo, shift_hi]``."""
        lo = max(shift_lo, -_SHIFT_SPAN * shift_sd)
        hi = min(shift_hi, _SHIFT_SPAN * shift_sd)
        cuts = np.unique(np.concatenate([self._cuts(p, lo, hi) for p in (lower_p, upper_p, arm.q)]))
        # Piece j lies between cuts j-1 and j; the end pieces take the tails.
        below = np.concatenate(([-math.inf], cuts)) / shift_sd
        above = np.concatenate((cuts, [math.inf])) / shift_sd
        mass = np.where(below >= 0.0, _ndtr(-below) - _ndtr(-above), _ndtr(above) - _ndtr(below))
        mids = (np.concatenate(([lo], cuts)) + np.concatenate((cuts, [hi]))) / 2.0
        total = 0.0
        for weight, shift in zip(mass.tolist(), mids.tolist(), strict=True):
            total += weight * self._half_width(
                replace(arm, point=self._recorded(arm.q + shift)),
                self._recorded(lower_p + shift),
                self._recorded(upper_p + shift),
            )
        return total

    def _positive(self, half: float, q: float) -> float:
        if half <= 0.0:
            _quantile_raise("estimation.quantile.degenerate_spread_order", q=q)
        return half

    def shift(self, n: int) -> tuple[float, float, float, float, float]:
        """``(lower_p, upper_p, shift_sd, shift_lo, shift_hi)`` of the average
        at a tied size ``n != m``: the bracket's rank probabilities, the
        shift's standard deviation and its support from the shared units."""
        a, b = _require_bracket(n, self.arm.q, self.alpha)
        m, q = self.pilot.size, self.arm.q
        shift_sd = math.sqrt(q * (1.0 - q) * abs(1.0 / m - 1.0 / n))
        if n < m:
            shift_lo, shift_hi = (a - 0.5) / m - a / n, (m - n + b + 0.5) / m - b / n
        else:
            shift_lo, shift_hi = (b - n + m - 0.5) / m - b / n, (a + 0.5) / m - a / n
        return a / n, b / n, shift_sd, shift_lo, shift_hi

    def se(self, n: int) -> float:
        """The runtime's log-scale quantile SE projected to size ``n``."""
        _require_bracket(n, self.arm.q, self.alpha)
        m, q = self.pilot.size, self.arm.q
        arm = self.arm_at(n)
        if not self.tied:
            keep = 1.0 - math.sqrt(m / n)
            log_point = math.log(self.arm.point)
            lower = self.lower * math.exp(keep * (log_point - math.log(self.lower)))
            upper = self.upper * math.exp(-keep * (math.log(self.upper) - log_point))
            return self._positive(self._half_width(arm, lower, upper), q) / self.z
        if n == m:
            return quantile_half_width(arm, self.lower, self.upper, tied=True) / self.z
        half = self._shifted_half_width(arm, *self.shift(n))
        return self._positive(half, q) / self.z

    @property
    def se_floor(self) -> float:
        """The limit of ``se(n)`` as ``n`` grows: zero for an untied bracket,
        else the averaged half-width of a bracket closed onto ``q``."""
        if not self.tied:
            return 0.0
        q = self.arm.q
        shift_sd = math.sqrt(q * (1.0 - q) / self.pilot.size)
        half = self._shifted_half_width(self.limit, q, q, shift_sd, -math.inf, math.inf)
        return self._positive(half, q) / self.z


def _deterministic_quantile_se(
    pilot_sorted: np.ndarray, q: float, alpha: float, n_candidate: int
) -> float:
    """The runtime's quantile SE (``increment.estimation.quantile.
    log_quantile_se``) projected from a pilot onto ``n_candidate``; see
    ``_QuantileProjection``. Refuses with the runtime's own codes where the
    runtime would refuse: no bracket at either size, a non-positive
    quantile, or a collapsed spread."""
    return _QuantileProjection.of(pilot_sorted, q, alpha).se(n_candidate)


def _quantile_arm_log_ses(
    baseline: QuantileBaseline, n_T: float, n_C: float, alpha: float
) -> tuple[float, float]:
    """``(se_t, se_c)``: each arm's log-scale quantile SE, the pilot's
    projection at that arm's ANALYZED count, read by both the power model and
    the planned log-scale guard. Control is evaluated first, so where neither
    arm has a bracket the refusal names the control arm's size."""
    projection = baseline._projection(alpha)
    se_c = projection.se(int(round(n_C)))
    return projection.se(int(round(n_T))), se_c


def _arm_log_se_sq(
    n_T: float, n_C: float, baseline: Baseline, *, theta: float, bounded: bool, alpha: float = 0.05
) -> float:
    """``log S^2(theta)``: the log-ratio planning variance with the treatment
    arm evaluated at its own mean ``m1 = m0 * exp(theta)``.

    ``theta`` is the absolute effective log ratio ``log1p(relative_lift *
    compliance)``, not a distance from a shifted null. ``n_T``/``n_C`` are
    ANALYZED counts (or allocation fractions for a per-unit coefficient).
    The two arm terms are formed in log space and combined with
    log-add-exp so a huge or tiny mean never squares into overflow first.
    ``bounded`` selects the Bernoulli shape ``v1 = v * m1 (1 - m1) / (m0 (1 -
    m0))``, whose treatment term vanishes (``-inf``) at a rate of exactly
    one; the control term keeps the total positive. Callers preflight a
    bounded baseline to ``0 < m0 < 1`` and every rate to ``<= 1``.

    A ``QuantileBaseline`` takes a separate branch: the variance is not a
    fixed per-unit quantity but a function of the arm's own analyzed
    count, the runtime's own construction on the pilot projected to that
    count (``_QuantileProjection``) at ``alpha``, the procedure's own
    compiled alpha, which the runtime's interval also tracks.
    Under this module's multiplicative-effect convention (``Q_t = Q_c *
    exp(theta)``), the treatment arm's log-scale quantile SE has the SAME
    asymptotic shape as control's own construction at its own n -- an
    exact algebraic identity, not the default "same absolute variance"
    assumption the ``else`` branch below applies -- so both arms reuse
    the SAME pilot values and recording grid (a property of the
    instrument, not of the hypothesized shift; ``n_T`` alone changes what
    that instrument's construction resolves to for treatment).
    """
    if isinstance(baseline, QuantileBaseline):
        se_t, se_c = _quantile_arm_log_ses(baseline, n_T, n_C, alpha)
        return float(np.logaddexp(2.0 * math.log(se_t), 2.0 * math.log(se_c)))
    log_v = math.log(baseline.effective_var)
    log_m0 = math.log(baseline.mean)
    per_unit = log_v - 2.0 * log_m0
    control = per_unit - math.log(n_C)
    if bounded:
        treatment = (
            per_unit
            - math.log(n_T)
            - math.log1p(-baseline.mean)
            - theta
            + _log1mexp(log_m0 + theta)
        )
    else:
        treatment = per_unit - math.log(n_T) - 2.0 * theta
    return float(np.logaddexp(treatment, control))


def _bernoulli_log_se_sq(allocation: float, mean_c: float, mean_t: float) -> float:
    """``log`` of the per-unit log-ratio variance of two Bernoulli arms at the allocation.

    Each arm contributes ``(1 - p) / p`` over its own count, so the total is set by the two
    rates and the allocation alone. A treatment rate of zero gives ``+inf``, which the caller
    refuses; a rate of one gives ``-inf`` for that arm, and the control term keeps the total.
    """
    treatment = _bernoulli_log_odds(mean_t) - math.log(allocation)
    control = _bernoulli_log_odds(mean_c) - math.log1p(-allocation)
    return float(np.logaddexp(treatment, control))


def _bernoulli_log_odds(rate: float) -> float:
    """``log((1 - rate) / rate)`` on ``[0, 1]``, with the boundary rates as infinities."""
    if rate <= 0.0:
        return math.inf
    if rate >= 1.0:
        return -math.inf
    return math.log1p(-rate) - math.log(rate)


def _distance_from_null(effective_lift: float, null_lift: float) -> float:
    """Signed log-scale distance ``log1p(effective_lift) - log1p(null_lift)``.

    Formed as ``log1p((effective - null) / (1 + null))`` so two adjacent
    representable lifts keep their distance instead of cancelling in a
    difference of two nearly equal logarithms; the difference form is used
    only when that ratio overflows or rounds onto the log domain boundary.
    """
    ratio = (effective_lift - null_lift) / (1.0 + null_lift)
    if math.isfinite(ratio) and ratio > -1.0:
        return math.log1p(ratio)
    return math.log1p(effective_lift) - math.log1p(null_lift)


_BOUNDED_METRIC_BASELINE = RefusalSpec(
    "power.bounded_metric.baseline",
    InvalidRequestError,
    template="{metric_type} planning needs a baseline rate strictly inside (0, 1), got mean={mean!r}: a bounded metric's control mean is a probability, and an alternative rate p0 * (1 + lift) has no room to move from a rate at or above one",
)
_BOUNDED_METRIC_RATE_ABOVE_ONE = RefusalSpec(
    "power.bounded_metric.rate_above_one",
    InvalidRequestError,
    template="{metric_type} planning at baseline rate {mean:.6g}: the {role} lift implies a rate of {implied_rate!r}, which exceeds one; an alternative that cannot occur is not a conservative approximation; lower the lift or the baseline rate",
)


def _written(value: float) -> Fraction:
    """A float as written: the shortest decimal that reads back as it."""
    return Fraction(repr(float(value)))


def _refuse_rate_above_one(
    procedure: ArmPlanningProcedure,
    baseline: Baseline,
    rate: Fraction,
    *,
    role: str,
    **lifts: float,
) -> NoReturn:
    """Refuse a bounded rate above one, reported as a float above one even
    where the float nearest the rate is one itself."""
    refuse(
        _BOUNDED_METRIC_RATE_ABOVE_ONE,
        metric_type=procedure.metric.metric_type,
        mean=baseline.mean,
        role=role,
        implied_rate=max(float(rate), math.nextafter(1.0, math.inf)),
        **lifts,
    )


def _bounded_preflight(
    procedure: ArmPlanningProcedure, baseline: Baseline, *, null_lift: float
) -> bool:
    """Whether the Bernoulli variance shape applies, refusing a bounded
    baseline outside ``(0, 1)`` or a null rate above one as written before
    any calculation. Invalid bounded inputs never fall through to the
    unbounded model. A null at a rate of exactly one is planned: every
    alternative the solvers evaluate places its own rate by
    ``_bounded_point``, so a null log rate that rounds above zero never
    reaches the treatment variance."""
    if not _is_bounded_metric(procedure):
        return False
    if not 0.0 < baseline.mean < 1.0:
        refuse(
            _BOUNDED_METRIC_BASELINE,
            metric_type=procedure.metric.metric_type,
            mean=baseline.mean,
        )
    rate = _written(baseline.mean) * (1 + _written(null_lift))
    if rate > 1:
        _refuse_rate_above_one(procedure, baseline, rate, role="null")
    return True


def _written_rate(mean: float, lift: float, compliance: float, null_lift: float = 0.0) -> Fraction:
    """The bounded rate ``mean * (1 + null_lift) * (1 + lift * compliance)``
    computed exactly on the inputs as written. A lift of 0.25 on 0.8 is one,
    although ``log(0.8) + log1p(0.25)`` rounds above zero; the next float lift
    above 1.0 on 0.5 is above one. A supplied effect is absolute
    (``null_lift = 0``); a minimum-detectable-effect candidate composes with
    the null."""
    return _written(mean) * (1 + _written(null_lift)) * (1 + _written(lift) * _written(compliance))


def _bounded_point(
    rate: Fraction, *, log_m0: float, theta: float, distance: float
) -> tuple[float, float] | None:
    """``(theta, distance)`` of a bounded effect whose rate as written is
    ``rate``, or ``None`` above one. A rate of one, or a rate below one whose
    ``log(m0) + theta`` rounds above zero, takes the boundary ``theta =
    -log(m0)``, where the treatment rate is one exactly in log space; the
    caller's lift-based distance is kept, since ``-log(m0) - theta0`` cancels
    for a null adjacent to the effect. A supplied effect and a candidate
    minimum detectable effect share this rule."""
    if rate > 1:
        return None
    if rate == 1 or log_m0 + theta > 0.0:
        return -log_m0, distance
    return theta, distance


_CLUSTER_TOO_FEW = RefusalSpec(
    "power.cluster.too_few_clusters",
    InvalidRequestError,
    template="cluster-randomized fixed-horizon power requires at least two represented clusters per arm (got k_t={k_t}, k_c={k_c}, {k_total} total)",
    keys=frozenset({"recruited_k_total", "route"}),
)


def _represented_clusters(k_recruited: int, baseline: Baseline) -> int:
    """Floor represented clusters, allowing for rounded pilot ratios."""
    p = baseline.cluster_participation
    if p is None:
        return k_recruited
    recruited = float(k_recruited)
    product = recruited * p
    nearest = round(product)
    # The source ratio, integer conversion, and product each round.
    # Propagating one ULP per input plus one product ULP bounds those
    # errors, including their smaller cross term, on either side.
    tolerance = math.ulp(product) + recruited * math.ulp(p) + p * math.ulp(recruited)
    return nearest if abs(product - nearest) <= tolerance else math.floor(product)


def _cluster_dof(
    n_T: int, n_C: int, baseline: Baseline, *, enforce_floor: bool = True
) -> float | None:
    """Return conservative ``min(Krepresented_t - 1, Krepresented_c - 1)``."""
    k_t, k_total = _cluster_counts(n_T, n_C, baseline)
    if k_total is None:
        return None
    assert k_t is not None
    k_c = k_total - k_t
    represented_t = _represented_clusters(k_t, baseline)
    represented_c = _represented_clusters(k_c, baseline)
    if enforce_floor and (represented_t < 2 or represented_c < 2):
        refuse(
            _CLUSTER_TOO_FEW,
            k_total=represented_t + represented_c,
            k_t=represented_t,
            k_c=represented_c,
            recruited_k_total=k_total,
            route="recruit enough clusters for at least two contributing clusters per arm "
            "at the pilot participation rate",
        )
    return float(min(represented_t - 1, represented_c - 1))


def _refuse_cuped_linear_planning(procedure: ArmPlanningProcedure) -> None:
    if any(
        method.variance_reduction == "cuped_multicovariate"
        for method in (procedure.decision_method, *procedure.sensitivity_methods)
    ):
        _raise("power.cuped_linear_unavailable")


def _prepare_solver(
    procedure: ArmPlanningProcedure,
    baseline: Baseline,
    *,
    solver: str,
) -> tuple[ArmPlanningProcedure, Baseline]:
    """Revalidate planning policy, derive undeclared axes from the
    baseline, and refuse unsupported baseline combinations."""
    if not isinstance(procedure, ArmPlanningProcedure):
        _raise("power.procedure_armplanningprocedure", procedure_type=type(procedure).__name__)
    procedure = ArmPlanningProcedure.model_validate(procedure)
    if not isinstance(procedure.decision, RelativeDecisionPolicy):
        _raise("power.power_solvers_relative")
    _refuse_cuped_linear_planning(procedure)
    baseline = Baseline.model_validate(baseline)
    if isinstance(baseline, QuantileBaseline) and procedure.metric.metric_type != "quantile":
        _raise(
            "power.quantile_baseline.metric_not_quantile",
            metric=baseline.metric_name,
            metric_type=procedure.metric.metric_type,
        )
    procedure = _derive_axes_from_baseline(procedure, baseline)
    if procedure.decision_method.variance_reduction == "none" and baseline.cuped_rho != 0.0:
        baseline = baseline.model_copy(update={"cuped_rho": 0.0})
    support = arm_planning_support(procedure, baseline=baseline)
    if isinstance(support, Unsupported):
        if support.refusal_code == PERCENTILE_WINSOR_REFUSAL:
            refuse_percentile_winsorization(solver)
        refuse_unsupported(support)
    if procedure.metric.metric_type == "quantile":
        if not isinstance(baseline, QuantileBaseline):
            _require_pilot_values(None, 0)
        _refuse_unanalyzable_quantile_plan(procedure, baseline)
    _require_finite_sample_plannable(procedure)
    return procedure, baseline


def _require_finite_sample_plannable(procedure: ArmPlanningProcedure) -> None:
    """Refuse an explicit finite-sample plan the runtime cannot decide."""
    if _conversion_mode(procedure) != "finite_sample" or _runtime_binomial(procedure):
        return
    if procedure.metric.metric_type not in ("conversion", "retention"):
        refuse_finite_sample_metric_type(procedure.metric.metric_type)
    reason = finite_sample_blocker(
        cluster="the plan's cluster" if procedure.dependence == "cluster" else None,
        prior_present=procedure.prior_present,
        sequential=not isinstance(procedure.inference, FixedInference),
    )
    refuse_finite_sample_unavailable(
        procedure.metric.metric_type,
        reason
        or "the plan adjusts the outcome (variance adjustment, factor absorption or winsorization)",
    )


def _refuse_unanalyzable_quantile_plan(procedure: ArmPlanningProcedure, baseline: Baseline) -> None:
    """The quantile readout tests two-sided against a zero null only, and
    refuses anything else with this same code; planning refuses it too."""
    decision = cast("RelativeDecisionPolicy", procedure.decision)
    if decision.alternative != "two-sided" or decision.null_lift != 0.0:
        refuse(
            READOUT_REFUSALS["readout.metric.quantile_alternative"],
            metric=baseline.metric_name if isinstance(baseline, QuantileBaseline) else None,
            alternative=decision.alternative,
            null_lift=decision.null_lift,
            route=(
                "plan the two-sided test against a zero null the quantile readout runs: "
                "ArmPlanningProcedure.standard('quantile') with no one-sided alternative, "
                "null_lift or guardrail role"
            ),
        )


def _procedure_inference(procedure: ArmPlanningProcedure) -> SequentialPlanningSpec | None:
    """Return the declared planning approximation, or the fixed-horizon sentinel."""
    inference = procedure.inference
    if isinstance(inference, FixedInference):
        return None
    return _require_prospective(inference)


def _planned_looks(
    procedure: ArmPlanningProcedure, planned_looks: int | None
) -> _PlannedLooks | None:
    """Resolve the procedure's look schedule once; a fixed-horizon procedure
    plans no looks but still rejects an invalid supplied count."""
    inference = _procedure_inference(procedure)
    if inference is None:
        if planned_looks is not None:
            _validate_planned_looks(planned_looks)
        return None
    return _resolve_looks(inference, planned_looks)


def _minimum_per_arm(procedure: ArmPlanningProcedure) -> int:
    return 20 if procedure.metric.metric_type == "quantile" else 2


def _assigned_minimum_per_arm(procedure: ArmPlanningProcedure, baseline: Baseline) -> int:
    return math.ceil(_minimum_per_arm(procedure) / baseline._analyzed_share)


def _count_schedule(
    looks: _PlannedLooks,
    n_t: int,
    design: PowerDesign,
    procedure: ArmPlanningProcedure,
    baseline: Baseline,
) -> _CountSchedule:
    """The assigned arm counts each nominal look analyzes for final treatment
    size ``n_t``, rounded through the same allocation rule as the final arms."""
    minimum = _assigned_minimum_per_arm(procedure, baseline)
    return _resolve_counts(
        looks.looks, n_t, lambda m: _compute_arms(m, design, minimum_per_arm=minimum)
    )


def _refuse_non_integer_n_per_arm(n_per_arm: object) -> NoReturn:
    _raise("power.core.n_per_arm_int", n_per_arm=n_per_arm)


def _validate_per_arm_floor(
    n_per_arm: object, procedure: ArmPlanningProcedure, baseline: Baseline
) -> int:
    count = _as_count(n_per_arm)
    if count is None:
        _refuse_non_integer_n_per_arm(n_per_arm)
    minimum = _assigned_minimum_per_arm(procedure, baseline)
    if count < minimum:
        _raise(
            "power.core.n_per_arm_min",
            minimum=minimum,
            n_per_arm=n_per_arm,
            metric_type=procedure.metric.metric_type,
        )
    return count


def _quantile_search_floor(procedure: ArmPlanningProcedure, baseline: QuantileBaseline) -> int:
    """The search's lower probing bound, clamped to the closed-form
    bracket-existence floor: a search seeded low
    by a large MDE must not refuse merely because its first probed n
    sits below the bracket's own feasibility floor when a larger, still
    reachable n is feasible. Reuses ``log_quantile_se``'s own formula,
    not a reimplementation, so the two floors can never disagree."""
    return max(
        _minimum_per_arm(procedure), _quantile_n_min(baseline.quantile_q, procedure.compiled_alpha)
    )


# Grid ratio of the quantile size search: four steps per doubling, finer than
# the projection's variation between the sizes it probes directly.
_QUANTILE_GRID_STEPS_PER_DOUBLING = 4


def _quantile_size_search(  # noqa: PLR0915
    procedure: ArmPlanningProcedure,
    baseline: QuantileBaseline,
    design: PowerDesign,
    *,
    theta: float,
    distance: float,
    mean_t: float,
    bounded: bool,
) -> tuple[int, int, bool]:
    """The smallest ASSIGNED treatment-arm size for a quantile metric whose
    power reaches the target and whose planned arms the readout's log-scale
    guard admits (``_ArmPlan.passes_log_guard``), its control size, and
    whether the guard rather than power set it: one unit fewer reaches the
    target power but not the guard. A candidate is planned as
    ``achieved_power`` plans it: the allocation's control size and analyzed
    counts ``assigned * _analyzed_share``. Its per-arm variance (the pilot's
    projection) is a function of each arm's analyzed count, so it cannot be
    solved in the single closed-form step a fixed-variance baseline uses --
    the search re-evaluates it at each candidate it probes.

    Power is not monotone in n: it passes through the pilot's own power at
    the pilot's size, drops where an arm's bracket stops spanning enough
    repeated values to be resolved (the runtime switches to its wider tied
    interval), and on a coarse grid wavers with the runtime's own bracket
    ranks. The search therefore evaluates a grid of sizes in increasing
    order -- the first size whose two analyzed arms both have the readout's
    order-statistic bracket, the size whose treatment arm analyzes the
    pilot's size, the last size each arm stays resolved at and the one
    after, and a geometric ladder of ``_QUANTILE_GRID_STEPS_PER_DOUBLING``
    steps per doubling up to ``_MAX_QUANTILE_ARM`` analyzed units -- and
    bisects between the first grid size meeting both conditions and the one
    before it. Both are thresholds on the same projected arm SEs, so the
    answer's predecessor fails one of them and no coarser feature hides a
    smaller size; only a rank-level waver within one grid step can.

    A size at which the projected bracket reaches a non-positive value has
    no log-scale interval, as at the runtime; the search passes over it. On
    tied data the projected SE falls to a floor fixed by the recording step
    (``_QuantileProjection.se_floor``), so power has a ceiling below one; a
    target never reached is refused naming the largest power found on the
    grid or in that limit, or the count limit when the target lies below it.
    A target reached only at sizes the guard refuses, as on a recording grid
    whose step from the quantile keeps the SE past the guard's limit, is
    refused naming the smallest such combined SE.
    """
    trigger = baseline._analyzed_share
    q, alpha = baseline.quantile_q, procedure.compiled_alpha
    projection = baseline._projection(alpha)
    minimum = _assigned_minimum_per_arm(procedure, baseline)
    bracket = _quantile_search_floor(procedure, baseline)
    limit = math.ceil(_MAX_QUANTILE_ARM / trigger)
    unanswerable: list[InvalidRequestError] = []
    # Sizes per turn of the slower arm's bracket-rank rounding: an arm's ranks
    # advance by about q times its analyzed share of a treatment unit per size.
    share = min(1.0, (1.0 - design.allocation) / design.allocation)
    turn = math.ceil(1.0 / (min(q, 1.0 - q) * share * trigger))

    def _arms(n_t: int) -> tuple[int, int]:
        return _compute_arms(n_t, design, minimum_per_arm=minimum)

    def _analyzed(n_t: int) -> tuple[int, int]:
        """Both arms' analyzed counts at ``n_t``, as their projections read them."""
        assigned_t, assigned_c = _arms(n_t)
        return int(round(assigned_t * trigger)), int(round(assigned_c * trigger))

    def _bracketed(n_t: int) -> bool:
        return min(_analyzed(n_t)) >= bracket

    # An allocation within rounding of one can leave the smaller arm without a
    # bracket at every size; the search then evaluates the limit alone, which
    # refuses with the readout's own code.
    floor = bisect_first_true(minimum, limit, _bracketed) if _bracketed(limit) else limit

    def _evaluate(n_t: int) -> tuple[float, _ArmPlan] | None:
        """``(power, plan)`` at ``n_t``, or ``None`` where no interval exists."""
        assigned_t, assigned_c = _arms(n_t)
        plan = _ArmPlan(
            procedure, baseline, assigned_t * trigger, assigned_c * trigger, None, bounded
        )
        try:
            return plan.power(distance, theta), plan
        except InvalidRequestError as refusal:
            # The runtime's two "no log-scale interval at this size" refusals.
            if refusal.code not in (
                "estimation.quantile.quantile_positive_log",
                "estimation.quantile.degenerate_spread_order",
            ):
                raise
            unanswerable.append(refusal)
            return None

    def _reaches(n_t: int) -> bool:
        evaluated = _evaluate(n_t)
        return (
            evaluated is not None
            and evaluated[0] >= design.power
            and evaluated[1].passes_log_guard(mean_t)
        )

    def _run_start(n_t: int) -> int:
        """The smallest size from ``floor`` analyzing the counts ``n_t`` does.
        Power and the guard read only those counts, so every size from there
        to ``n_t`` plans the same test."""
        counts = _analyzed(n_t)
        return bisect_first_true(floor, n_t, lambda n: _analyzed(n) == counts)

    def _first_reaching(lo: int, hi: int) -> tuple[int, int, bool]:
        # Below a crossing, power wavers with the runtime's bracket ranks: walk
        # down a run of equally analyzed sizes at a time until a whole turn of
        # sizes past the last reaching one falls short.
        first = n_t = _run_start(bisect_first_true(lo, hi, _reaches))
        misses = 0
        while n_t > floor and misses < turn:
            start = _run_start(n_t - 1)
            if _reaches(start):
                first, misses = start, 0
            else:
                misses += n_t - start
            n_t = start
        # The walk-down rejected ``first - 1``; reaching the target there, it
        # failed the guard alone.
        below = _evaluate(first - 1) if first > floor else None
        return (*_arms(first), below is not None and below[0] >= design.power)

    def _last_resolved(arm: int) -> int | None:
        def resolved(n_t: int) -> bool:
            return projection.arm_at(_analyzed(n_t)[arm]).resolved

        if not resolved(floor) or resolved(limit):
            return None
        first_unresolved = bisect_first_true(floor, limit, lambda n: not resolved(n))
        return first_unresolved - 1

    m = projection.pilot.size
    steps = _QUANTILE_GRID_STEPS_PER_DOUBLING
    doublings = math.ceil(steps * math.log2(limit / floor))
    grid = {floor, math.floor(m / trigger), math.ceil(m / trigger), limit}
    grid.update(math.ceil(floor * 2.0 ** (k / steps)) for k in range(doublings))
    for end in (_last_resolved(0), _last_resolved(1)):
        if end is not None:
            grid.update((end, end + 1))

    peak = 0.0
    previous = floor - 1
    answered = False
    # The smallest combined log SE among sizes reaching the target that the guard refuses.
    guarded_log_se = math.inf
    for n_t in sorted(n for n in grid if floor <= n <= limit):
        evaluated = _evaluate(n_t)
        if evaluated is not None:
            power, plan = evaluated
            if power >= design.power:
                if plan.passes_log_guard(mean_t):
                    return _first_reaching(previous + 1, n_t)
                guarded_log_se = min(guarded_log_se, plan.runtime_log_se(mean_t))
            answered = True
            peak = max(peak, power)
        previous = n_t
    if not answered:
        # No size up to the count limit has a log-scale interval.
        raise unanswerable[-1]
    if math.isfinite(guarded_log_se):
        _raise(
            "power.quantile_size_search_delta_method_unreliable",
            power=design.power,
            log_se=guarded_log_se,
            log_se_limit=LOG_DELTA_METHOD_MAX_SE,
        )
    _refuse_unreached_quantile_power(projection.se_floor, peak, distance, procedure, design)


def _refuse_unreached_quantile_power(
    se_floor: float,
    peak: float,
    distance: float,
    procedure: ArmPlanningProcedure,
    design: PowerDesign,
) -> NoReturn:
    """Refuse a target no searched size reached, naming the largest power any
    size reaches: the grid's peak or the limit with both arms at the SE floor."""
    ceiling = (
        1.0
        if se_floor == 0.0
        else _power_from_nc(
            _noncentrality(distance, math.log(2.0) + 2.0 * math.log(se_floor)),
            procedure,
            dof=None,
        )
    )
    maximum_power = max(peak, ceiling)
    _raise(
        "power.quantile_size_search_unreachable",
        power=design.power,
        maximum_power=maximum_power,
        limiting_condition=(
            "recording_grid" if design.power >= maximum_power else "sample_size_limit"
        ),
    )


def _represented_effect(
    baseline: Baseline, relative_lift: float, *, null_lift: float, bounded: bool
) -> tuple[float, float] | None:
    """``(theta, distance)`` of an absolute complier-scale ``relative_lift``:
    its effective log ratio ``log1p(relative_lift * compliance)`` and its
    signed log-distance from ``null_lift``. For a bounded metric a rate of
    one as written takes the boundary log ratio (``_bounded_point``) and a
    rate above one gives ``None``. Supplied effects and replayed minimum
    detectable effect candidates share this conversion."""
    effective_lift = relative_lift * baseline.compliance
    theta = math.log1p(effective_lift)
    distance = _distance_from_null(effective_lift, null_lift)
    if not bounded:
        return theta, distance
    return _bounded_point(
        _written_rate(baseline.mean, relative_lift, baseline.compliance),
        log_m0=math.log(baseline.mean),
        theta=theta,
        distance=distance,
    )


def _supplied_effect(
    procedure: ArmPlanningProcedure, baseline: Baseline, relative_lift: float, *, bounded: bool
) -> tuple[float, float]:
    """``(theta, distance)`` of a supplied complier-scale ``relative_lift``
    (``_represented_effect``), validating the public domain and refusing a
    bounded rate above one as written. Sizing and achieved power share this
    conversion, so their supplied effect is the same alternative the
    companion solver measures distance from.
    """
    decision = cast("RelativeDecisionPolicy", procedure.decision)
    _validate_relative_lift(relative_lift)
    point = _represented_effect(
        baseline, relative_lift, null_lift=decision.null_lift, bounded=bounded
    )
    if point is None:
        _refuse_rate_above_one(
            procedure,
            baseline,
            _written_rate(baseline.mean, relative_lift, baseline.compliance),
            role="alternative",
            relative_lift=relative_lift,
            compliance=baseline.compliance,
        )
    return point


def _sequential_side(
    procedure: ArmPlanningProcedure,
) -> tuple[float, Literal["both", "upper"], bool]:
    """(alpha, exit side, e-value dual) of the sequential boundary the runtime
    builds for this procedure's registered cell. The mixture is tuned at the
    raw compiled alpha; its log term follows
    estimation.asymptotic_mean.boundary_alpha (see
    power.sequential._always_valid_z_bound). A registered family member is
    the dual of its sign-gated e-value, built at alpha on either side; any
    other one-sided cell spends one tail of the two-sided boundary at twice
    alpha. A planning procedure declares membership through its family axes:
    a metric-axis family is a secondary family (``standard(role="secondary")``)
    and a segment-axis family a registered breakout family, whose cells the
    runtime registers with ``family=True``; an arm-only family is a primary's
    split across its own arms, whose cells are not family members. Sequential
    planning refuses a prior, so a planned secondary is never the prior-bound
    secondary the runtime leaves outside its family."""
    decision = cast("RelativeDecisionPolicy", procedure.decision)
    exit_side: Literal["both", "upper"] = "both" if decision.alternative == "two-sided" else "upper"
    member = not {"metric", "segment"}.isdisjoint(decision.family.axes)
    return procedure.compiled_alpha, exit_side, member


def _sequential_drift(procedure: ArmPlanningProcedure, distance: float) -> float:
    """Drift toward the decision side, measured from the null as at
    analysis: a ``less`` alternative's decrease exits through the upper
    boundary."""
    decision = cast("RelativeDecisionPolicy", procedure.decision)
    return -distance if decision.alternative == "less" else distance


# Context: target_power, direction, limiting_condition, and maximum_power (the most detectable
# admissible alternative's power; None for "empty_admissible_direction"). Sequential designs
# report the largest certified upper bound instead ("sequential_exclusion").
_MDE_UNATTAINABLE = RefusalSpec(
    "power.minimum_detectable_effect.unattainable",
    InvalidRequestError,
    lambda *, target_power, maximum_power, direction, limiting_condition, power_basis=None: (
        f"no minimum detectable effect reaches power={target_power} in the {direction} "
        "direction: "
        + (
            "no admissible alternative exists on that side of the null (empty_admissible_direction)"
            if maximum_power is None
            else (
                f"the most detectable admissible alternative reaches power "
                f"{maximum_power:.6g}, limited by {limiting_condition}"
            )
        )
        + (
            ""
            if power_basis is None
            else (
                " (power_basis='asymptotic': the delta-method model, not an enumeration of "
                "the runtime's decision)"
                if power_basis == "asymptotic"
                else f" (power_basis={power_basis!r}: the runtime's decision, enumerated)"
            )
        )
        + "; raise n_per_arm, lower the target power, or revisit the null and compliance"
    ),
)
_MDE_UNREPRESENTABLE = RefusalSpec(
    "power.minimum_detectable_effect.unrepresentable",
    InvalidRequestError,
    template="the minimum detectable effect at power={target_power} in the {direction} direction exists but has no float64 representation as a relative lift ({limiting_condition}); the standard error or compliance is too extreme for a relative-scale answer",
)
# Context: target_power, direction, log_se (the smallest planned combined log-scale SE among
# the effects reaching the target) and log_se_limit (the runtime's refusal threshold).
_MDE_DELTA_METHOD_UNRELIABLE = RefusalSpec(
    "power.minimum_detectable_effect.delta_method_unreliable",
    InvalidRequestError,
    template="no effect that reaches power={target_power} in the {direction} direction is one the runtime can estimate: each has a planned combined log-scale standard error of at least {log_se:.4g}, and the runtime refuses a relative lift whose log-scale standard error is {log_se_limit} or more (delta_method_unreliable); raise n_per_arm",
)
# Context: n_per_arm (the planned treatment size), log_se (its planned combined
# log-scale SE) and log_se_limit (the readout's refusal threshold).
_QUANTILE_SIZE_AT_GUARD = WarningSpec(
    "power.quantile_size_at_delta_method_limit",
    IncrementRuntimeWarning,
    lambda *, n_per_arm, log_se, log_se_limit: (
        f"{n_per_arm} per arm is the smallest size the quantile readout's reliability limit "
        "admits, not the size the target power needs: its planned combined log-scale "
        f"standard error, {log_se:.4g}, is just below {log_se_limit}, where the readout "
        "reports no relative lift (delta_method_unreliable). At sizes this small the "
        "readout's own standard error is often larger than planned, so many readouts at "
        "this size can still report no lift; check the size against the pilot as in "
        "'Checking a quantile plan against the readout' in the power analysis guide"
    ),
)


def _runtime_log_guarded(procedure: ArmPlanningProcedure) -> bool:
    """Whether the runtime decides this plan with ``infer_lift``'s log-ratio
    contrast, which refuses a combined log-scale SE of
    ``LOG_DELTA_METHOD_MAX_SE`` or more: a fixed-horizon, unclustered,
    randomized, unabsorbed plan the runtime does not route by its counts,
    including every quantile plan, whose readout passes its order-statistic
    arm SEs to the same contrast. Clustered, encouragement and absorbed-factor
    estimates use other constructions, a count-routed plan's delta-method
    region lies inside the guard by construction (with or without a prior),
    and sequential plans have no such guard."""
    analysis = procedure.analysis
    return (
        isinstance(procedure.inference, FixedInference)
        and procedure.dependence == "iid"
        and analysis.identification == "randomized"
        and analysis.variance_adjustment == "none"
        and not _runtime_count_routed(procedure)
    )


def _log_mean_se(var: float, mean: float, n: float) -> float:
    """One arm's log-mean SE exactly as ``se_log_mean`` forms it,
    ``exp(0.5 * (log(var) - log(n) - 2 log(mean)))``, saturating where that
    refuses: zero for zero variance, infinite for a mean that underflows to
    zero or an SE that overflows."""
    if var == 0.0:
        return 0.0
    if mean <= 0.0:
        return math.inf
    return _se_from_log(math.log(var) - math.log(n) - 2.0 * math.log(mean))


@dataclass(frozen=True, slots=True)
class _ArmPlan:
    """One arm trio's fixed-horizon planning model at ANALYZED counts."""

    procedure: ArmPlanningProcedure
    baseline: Baseline
    n_T: float
    n_C: float
    dof: float | None
    bounded: bool

    def log_se_sq(self, theta: float) -> float:
        return _arm_log_se_sq(
            self.n_T,
            self.n_C,
            self.baseline,
            theta=theta,
            bounded=self.bounded,
            alpha=self.procedure.compiled_alpha,
        )

    def look_log_se_sq(self, schedule: _CountSchedule, theta: float) -> tuple[float, ...]:
        """``log S^2(theta)`` at each resolved look's assigned counts; the
        final pair is this plan's own."""
        trigger = self.baseline._analyzed_share
        return tuple(
            _arm_log_se_sq(
                n_t * trigger,
                n_c * trigger,
                self.baseline,
                theta=theta,
                bounded=self.bounded,
                alpha=self.procedure.compiled_alpha,
            )
            for n_t, n_c in schedule.pairs
        )

    def power(self, distance: float, theta: float) -> float:
        """Power at the signed log-distance ``distance`` from the null of an
        alternative whose absolute effective log ratio is ``theta``."""
        nc = _noncentrality(distance, self.log_se_sq(theta))
        return _power_from_nc(nc, self.procedure, dof=self.dof)

    def log_guarded(self) -> bool:
        return _runtime_log_guarded(self.procedure)

    def runtime_log_se(self, mean_t: float) -> float:
        """The combined log-scale SE ``infer_lift`` judges at the planned
        arms, ``hypot(se_t, se_c)``, with the treatment arm at the mean the
        runtime receives, ``mean_t = m0 * (1 + effective_lift)`` as written
        (``log(m0) + log1p(lift)`` can round to the other side of the guard),
        and its variance (the Bernoulli shape when bounded, at a rate of at
        most one). A quantile plan's arm SEs are the pilot projections its
        power reads; under the multiplicative effect they do not depend on
        ``mean_t``."""
        baseline = self.baseline
        if isinstance(baseline, QuantileBaseline):
            return math.hypot(
                *_quantile_arm_log_ses(baseline, self.n_T, self.n_C, self.procedure.compiled_alpha)
            )
        var = baseline.effective_var
        var_t = var
        if self.bounded:
            m0, mean_t = baseline.mean, min(mean_t, 1.0)
            var_t = var * mean_t * (1.0 - mean_t) / (m0 * (1.0 - m0))
        return math.hypot(
            _log_mean_se(var_t, mean_t, self.n_T), _log_mean_se(var, baseline.mean, self.n_C)
        )

    def passes_log_guard(self, mean_t: float) -> bool:
        """Whether the runtime's log-scale guard admits the planned arms with
        treatment mean ``mean_t``; always true on a route that guard does not
        decide."""
        return not self.log_guarded() or self.runtime_log_se(mean_t) < LOG_DELTA_METHOD_MAX_SE


def _first_ordinal_accepted(rejected: int, accepted: int, accept: Callable[[float], bool]) -> int:
    """Bisect float64 ordinals from a rejected float to an accepted one and
    return the accepted ordinal adjacent to a rejected one. ``accept`` takes
    the candidate float and must switch exactly once; at most 64 evaluations."""
    lo, hi = rejected, accepted
    while abs(hi - lo) > 1:
        mid = lo + (hi - lo) // 2
        if accept(float_from_ordinal(mid)):
            hi = mid
        else:
            lo = mid
    return hi


def _decreasing_noncentrality_peak(r: float, q: float, log_q: float) -> float:
    """Distance ``d > 0`` maximizing ``d / sqrt(A e^{r d} + B)`` for ``q = B / A``.

    The derivative changes sign exactly once, at ``A e^{r d} (2 - r d) + 2 B
    = 0``. For ``B >= 0`` the root lies at or beyond ``2 / r``: with ``u =
    r d - 2`` it solves ``u + log u = log(2 B / A) - 2``, handled in ``l =
    log u`` as ``e^l + l = rhs`` so a tiny ``u`` keeps its precision and a
    huge ``B / A`` enters only through ``log_q``. For ``B < 0`` (a Bernoulli
    control term below the treatment constant) the root lies in ``(1 / r,
    2 / r)`` and is bracketed there, away from the cancellation-prone
    origin.
    """
    from scipy.optimize import brentq

    if q < 0.0:
        return float(
            brentq(
                lambda d: math.exp(r * d) * (2.0 - r * d) + 2.0 * q, 1.0 / r, 2.0 / r, xtol=1e-14
            )
        )
    if q == 0.0:
        return 2.0 / r
    rhs = math.log(2.0) + log_q - 2.0
    if rhs >= 1.0:
        lo, hi = 0.0, math.log(rhs)
    else:
        lo, hi = rhs - 1.0, rhs
    if hi <= lo:
        log_u = lo
    else:
        log_u = float(brentq(lambda l: math.exp(l) + l - rhs, lo, hi, xtol=1e-14))
    return (math.exp(log_u) + 2.0) / r


@dataclass(frozen=True, slots=True)
class _MdeSearch:
    """Candidate space of one fixed-horizon minimum-detectable-effect solve.

    A candidate is a public float ``m`` (the emitted ``mde_relative``). Zero
    is the declared null itself, at distance zero; at a zero null ``m`` is
    its own absolute alternative. Otherwise ``m`` is scored at the absolute
    lift it replays to (``represented_lift``), converted as a supplied effect
    is (``_represented_effect``), so its power is the power
    ``achieved_power`` reports there. A replayed lift on the null's wrong
    side is scored as the null, keeping ``sigma * distance >= 0``. Every
    candidate's absolute alternative must be a representable relative lift
    above the ``-1`` floor and, for a bounded metric, a rate at most one as
    written, placed by ``_bounded_point``.
    The admissible candidates form one interval along the direction of
    increasing distance; its endpoints are located by bisecting float64
    ordinals between a rejected and an accepted float, as is the first
    crossing of the target power.
    """

    plan: _ArmPlan
    target: float
    null_lift: float
    theta0: float
    sigma: float
    compliance: float
    log_m0: float
    # Absolute effective log ratios keep their implied complier lift above -1
    # only above this floor (exclusive); compliance 1 has none.
    theta_floor: float

    @classmethod
    def build(
        cls,
        plan: _ArmPlan,
        *,
        target: float,
        null_lift: float,
        alternative: Alternative,
    ) -> _MdeSearch:
        compliance = plan.baseline.compliance
        return cls(
            plan=plan,
            target=target,
            null_lift=null_lift,
            theta0=math.log1p(null_lift),
            sigma=-1.0 if alternative == "less" else 1.0,
            compliance=compliance,
            log_m0=math.log(plan.baseline.mean),
            theta_floor=math.log1p(-compliance) if compliance < 1.0 else -math.inf,
        )

    @property
    def direction(self) -> str:
        return "decreasing" if self.sigma < 0.0 else "increasing"

    def represented_lift(self, m: float) -> float:
        """The absolute complier-scale lift candidate ``m`` replays to,
        ``(null + (1 + null) * (m * compliance)) / compliance``; ``m`` itself
        at a zero null."""
        if self.null_lift == 0.0:
            return m
        return (self.null_lift + (1.0 + self.null_lift) * (m * self.compliance)) / self.compliance

    def composed(self, m: float) -> tuple[float, float] | None:
        """``(signed distance, theta)`` of ``m`` composed exactly with the
        null, ``theta0 + log1p(m * compliance)``: the null itself at ``m = 0``
        and the replayed effect at a zero null. The null's own domain check
        uses the lift it replays to, as every nearby candidate's does."""
        distance = math.log1p(m * self.compliance)
        theta = self.theta0 + distance
        if theta >= _LOG_FLOAT_MAX:
            return None
        implied = self.represented_lift(0.0) if m == 0.0 else math.expm1(theta) / self.compliance
        if not math.isfinite(implied) or implied <= -1.0:
            return None
        if not self.plan.bounded:
            return distance, theta
        point = _bounded_point(
            _written_rate(self.plan.baseline.mean, m, self.compliance, self.null_lift),
            log_m0=self.log_m0,
            theta=theta,
            distance=distance,
        )
        if point is None:
            return None
        theta, distance = point
        return distance, theta

    def candidate(self, m: float) -> tuple[float, float] | None:
        """``(signed distance, theta)`` of public candidate ``m``, or ``None``
        when it or the absolute alternative it replays to leaves the public
        domain."""
        if not math.isfinite(m) or m <= -1.0:
            return None
        if (m < 0.0) if self.sigma > 0.0 else (m > 0.0):
            return None
        if m == 0.0 or self.null_lift == 0.0:
            return self.composed(m)
        relative = self.represented_lift(m)
        if not math.isfinite(relative) or relative <= -1.0:
            return None
        point = _represented_effect(
            self.plan.baseline, relative, null_lift=self.null_lift, bounded=self.plan.bounded
        )
        if point is None:
            # A decrease whose replayed rate rounds above one lies above the
            # null's rate, which is at most one: it is the null's wrong side.
            return self.composed(0.0) if self.sigma < 0.0 else None
        theta, distance = point
        if theta >= _LOG_FLOAT_MAX:
            return None
        if self.sigma * distance < 0.0:
            # Rounding put the replayed lift past the null: it detects nothing
            # the null does not.
            return self.composed(0.0)
        return distance, theta

    def unresolved_null_replay(self, m: float) -> _MdeRefusal | None:
        """Refuse an answer ``m`` that replays to the same lift as the null
        does (``null_lift / compliance`` rounded off the null). Its power is
        that rounding offset's, so no detectable effect is resolved."""
        if self.null_lift == 0.0 or self.represented_lift(m) != self.represented_lift(0.0):
            return None
        return _MdeRefusal(
            "numerical_resolution",
            _MDE_NUMERICAL_RESOLUTION,
            {
                "target_power": self.target,
                "direction": self.direction,
                "unresolved_interval": (min(0.0, m), max(0.0, m)),
                "power_enclosure": None,
                "stopping_reason": "the null's own replayed lift, null_lift / compliance in "
                "float64, already reaches the target",
            },
        )

    def admissible(self, m: float) -> bool:
        return self.candidate(m) is not None

    def power_of(self, point: tuple[float, float]) -> float:
        distance, theta = point
        return self.plan.power(distance, theta)

    def reaches(self, m: float) -> bool:
        point = self.candidate(m)
        return point is not None and self.power_of(point) >= self.target

    def unattainable(
        self,
        maximum_power: float | None,
        limiting_condition: str,
        *,
        power_basis: str | None = None,
    ) -> _MdeRefusal:
        context: dict[str, object] = {
            "target_power": self.target,
            "maximum_power": maximum_power,
            "direction": self.direction,
            "limiting_condition": limiting_condition,
        }
        if power_basis is not None:
            context["power_basis"] = power_basis
        return _MdeRefusal("unattainable", _MDE_UNATTAINABLE, context)

    def unrepresentable(self, limiting_condition: str) -> _MdeRefusal:
        return _MdeRefusal(
            "unrepresentable",
            _MDE_UNREPRESENTABLE,
            {
                "target_power": self.target,
                "direction": self.direction,
                "limiting_condition": limiting_condition,
            },
        )

    def at_or_below_null_power(self, estimate: float) -> _MdeRefusal:
        """The null's own rejection probability ``estimate`` already reaches
        the target, so no strictly nonzero minimum exists."""
        return _MdeRefusal(
            "at_or_below_null_power",
            _MDE_DESIGN_SEARCH_MINIMUM,
            {"estimate": estimate, "target": self.target},
        )

    def treatment_mean(self, m: float) -> float:
        """The treatment mean the runtime receives for candidate ``m``: the
        mean ``achieved_power`` plans for its absolute alternative."""
        if m == 0.0 or self.null_lift == 0.0:
            return self.plan.baseline.mean * ((1.0 + self.null_lift) * (1.0 + m * self.compliance))
        return self.plan.baseline.mean * (1.0 + self.represented_lift(m) * self.compliance)

    def decides(self, m: float) -> bool:
        point = self.candidate(m)
        return (
            point is not None
            and self.power_of(point) >= self.target
            and self.plan.passes_log_guard(self.treatment_mean(m))
        )

    def decidable(self, m: float, power: float) -> tuple[float, float] | _MdeRefusal:
        """The smallest effect from ``m``, the first reaching the target, whose
        planned arms the runtime's log-scale guard also admits, with its power.
        Growing an effect shrinks only the treatment arm's log SE, so in the
        increasing direction the answer is the first admitted effect past ``m``
        (at most the last admissible one); in the decreasing direction it
        only grows, so ``m`` is admitted or nothing is. A quantile plan's log
        SEs do not depend on the effect, so there too ``m`` is admitted or
        nothing is."""
        plan = self.plan
        if plan.passes_log_guard(self.treatment_mean(m)):
            return m, power
        limit = m
        if self.sigma > 0.0:
            limit = self.upper_endpoint(m)
            if self.decides(limit):
                found = float_from_ordinal(
                    _first_ordinal_accepted(float_ordinal(m), float_ordinal(limit), self.decides)
                )
                admitted = self.candidate(found)
                assert admitted is not None
                return found, self.power_of(admitted)
        return _MdeRefusal(
            "delta_method_unreliable",
            _MDE_DELTA_METHOD_UNRELIABLE,
            {
                "target_power": self.target,
                "direction": self.direction,
                "log_se": plan.runtime_log_se(self.treatment_mean(limit)),
                "log_se_limit": LOG_DELTA_METHOD_MAX_SE,
            },
        )

    def lower_endpoint(self) -> float | _MdeRefusal:
        """First admissible candidate in increasing-distance order.

        Zero when the null itself is reachable. Under partial compliance a
        shifted null can sit below every reachable effective lift: the
        decreasing direction is then empty, and the increasing one opens
        where the implied complier lift first exceeds -1 and closes at the
        smaller of float64 range and the bounded rate ceiling. A null above
        that floor is rejected only when its own complier-scale lift
        overflows float64 (``overflowed_null``).
        """
        if self.candidate(0.0) is not None:
            return 0.0
        if self.theta0 > self.theta_floor:
            return self.overflowed_null()
        if self.sigma < 0.0:
            return self.unattainable(None, "empty_admissible_direction")
        d_floor = self.theta_floor - self.theta0
        d_ceiling = math.log1p(self.compliance * _FLOAT_MAX) - self.theta0
        if self.plan.bounded:
            d_ceiling = min(d_ceiling, -self.log_m0 - self.theta0)
        if d_ceiling <= d_floor:
            return self.unattainable(None, "empty_admissible_direction")
        # An admissible anchor inside the physical interval, approaching the
        # floor until one is representable.
        span = min(1.0, 0.5 * (d_ceiling - d_floor))
        for _ in range(64):
            inside = math.expm1(d_floor + span) / self.compliance
            if self.admissible(inside):
                return float_from_ordinal(
                    _first_ordinal_accepted(
                        float_ordinal(0.0), float_ordinal(inside), self.admissible
                    )
                )
            span *= 0.5
        return self.unrepresentable("float64_relative_lift")

    def overflowed_null(self) -> float | _MdeRefusal:
        """Lower endpoint when the null is physical but its complier-scale
        lift overflows float64. Every increase overflows too. A decrease is
        representable only past the band of small distances whose implied
        lift still overflows; that band is physical, so when its most
        detectable distance already reaches the target the answer lies
        inside it without a representation, and otherwise the first
        representable decrease opens the interval.
        """
        if self.sigma > 0.0:
            return self.unrepresentable("float64_relative_lift")
        edge = math.nextafter(-1.0, 0.0)
        if not self.admissible(edge):
            return self.unrepresentable("float64_relative_lift")
        m_min = float_from_ordinal(
            _first_ordinal_accepted(float_ordinal(0.0), float_ordinal(edge), self.admissible)
        )
        # The band ends at m_min's neighbour toward zero.
        d_band = -math.log1p(float_from_ordinal(float_ordinal(m_min) + 1) * self.compliance)
        d_check = min(d_band, self.peak_distance())
        if self.plan.power(-d_check, self.theta0 - d_check) >= self.target:
            return self.unrepresentable("float64_relative_lift")
        return m_min

    def peak_distance(self) -> float:
        """Distance of the decreasing direction's noncentrality peak
        (``_decreasing_noncentrality_peak``). Along ``theta = theta0 - d``
        the variance is ``A e^{r d} + B``. With constant absolute variance
        ``r = 2`` and ``B / A = (n_T / n_C) e^{2 theta0}``. With the
        Bernoulli shape the treatment term is ``v (e^{-theta} - m0) / (n_T
        m0^2 (1 - m0))``, so ``r = 1`` and, at the null rate ``p = m0
        e^{theta0}``, ``A = v / (n_T m0 (1 - m0) p)`` and ``B / A = p ((1 -
        m0) n_T / (m0 n_C) - 1)``; the rate ratio is formed in log space.
        """
        plan = self.plan
        if plan.bounded:
            ratio = (
                math.log1p(-plan.baseline.mean)
                + math.log(plan.n_T)
                - self.log_m0
                - math.log(plan.n_C)
            )
            log_null_rate = self.log_m0 + self.theta0
            log_q = log_null_rate + ratio + _log1mexp(-ratio) if ratio > 0.0 else -math.inf
            q = (
                (math.exp(log_q) if log_q < _LOG_FLOAT_MAX else math.inf)
                if ratio > 0.0
                else math.exp(log_null_rate) * math.expm1(ratio)
            )
            return _decreasing_noncentrality_peak(1.0, q, log_q)
        log_q = math.log(plan.n_T) - math.log(plan.n_C) + 2.0 * self.theta0
        q = math.exp(log_q) if log_q < _LOG_FLOAT_MAX else math.inf
        return _decreasing_noncentrality_peak(2.0, q, log_q)

    def upper_endpoint(self, m_min: float) -> float:
        """Last admissible candidate before the far side of the domain."""
        beyond = math.inf if self.sigma > 0.0 else -1.0
        return float_from_ordinal(
            _first_ordinal_accepted(float_ordinal(beyond), float_ordinal(m_min), self.admissible)
        )

    def increasing_top(self, m_max: float, power_max: float) -> float | _MdeRefusal:
        """The increasing direction's noncentrality grows with distance, so
        the upper endpoint bounds the reachable power."""
        if power_max >= self.target:
            return m_max
        if not self.plan.bounded:
            # Noncentrality grows without bound in exact arithmetic.
            return self.unrepresentable("float64_relative_lift")
        ceiling = -self.log_m0 - self.theta0
        if self.plan.power(ceiling, -self.log_m0) >= self.target:
            return self.unrepresentable("float64_relative_lift")
        return self.unattainable(power_max, "bounded_rate_ceiling")

    def decreasing_top(self, m_max: float, d_max: float) -> float | _MdeRefusal:
        """The decreasing direction's variance grows with distance, so its
        noncentrality has a single peak (``peak_distance``) located
        analytically and clamped into the interval: sampling could skip a
        narrow reachable band. An interval opening past the peak (after an
        overflow band) lies on the falling side, where its endpoint's power
        bounds it."""
        plan = self.plan
        d_peak = self.peak_distance()
        m_top = m_max
        if d_peak < d_max:
            inside = math.expm1(-d_peak) / self.compliance
            if self.admissible(inside):
                m_top = inside
        top = self.candidate(m_top)
        assert top is not None
        if self.power_of(top) >= self.target:
            return m_top
        # Exclusive physical limit: both the emitted decrease and its implied
        # absolute alternative stay above the -1 floor.
        d_physical = min(-self.theta_floor, self.theta0 - self.theta_floor)
        d_limit = min(d_peak, d_physical)
        physical = plan.power(-d_limit, self.theta0 - d_limit)
        if physical >= self.target:
            return self.unrepresentable("float64_relative_lift")
        limiting = "noncentrality_peak" if d_peak < d_physical else "relative_lift_floor"
        return self.unattainable(physical, limiting)


def _solve_arm_mde(
    plan: _ArmPlan,
    *,
    target: float,
    null_lift: float,
    alternative: Alternative,
) -> tuple[float, float] | _MdeRefusal:
    """Smallest admissible complier-scale relative effect reaching ``target``
    power at the plan's counts, with that effect's own power.

    A zero lower endpoint already reaching the target (the target is at or
    below the null's own power) has no strictly nonzero minimum and is
    ``at_or_below_null_power``. A partial-compliance-shifted null's nonzero
    lower endpoint reaching it is returned with its power. A peak or
    endpoint below target means no answer exists. Otherwise the first
    crossing is isolated to adjacent float64 candidates by bisecting their
    ordinals between the failing lower endpoint and the passing peak or
    endpoint, so the answer reaches the target and its predecessor in
    distance order does not. Where the runtime decides the plan with its
    log-scale delta-method contrast, the answer is also the first effect
    that contrast's guard admits (``_MdeSearch.decidable``), or
    ``delta_method_unreliable`` when none is.
    """
    search = _MdeSearch.build(plan, target=target, null_lift=null_lift, alternative=alternative)
    m_min = search.lower_endpoint()
    if isinstance(m_min, _MdeRefusal):
        return m_min
    low = search.candidate(m_min)
    assert low is not None
    power_min = search.power_of(low)
    if power_min >= target:
        if m_min == 0.0:
            return search.at_or_below_null_power(power_min)
        return search.decidable(m_min, power_min)

    m_max = search.upper_endpoint(m_min)
    high = search.candidate(m_max)
    assert high is not None
    if search.sigma > 0.0:
        m_top = search.increasing_top(m_max, search.power_of(high))
    else:
        m_top = search.decreasing_top(m_max, abs(high[0]))
    if isinstance(m_top, _MdeRefusal):
        return m_top

    m = float_from_ordinal(
        _first_ordinal_accepted(float_ordinal(m_min), float_ordinal(m_top), search.reaches)
    )
    point = search.candidate(m)
    assert point is not None
    return search.decidable(m, search.power_of(point))


def _sequential_point(
    looks: _PlannedLooks, plan: _ArmPlan, schedule: _CountSchedule, *, theta: float, delta: float
) -> _CrossingEnclosure:
    """Resolved power enclosure of ``plan`` at ``schedule`` for the
    alternative ``theta`` with drift numerator ``delta``. Looks closer than
    the walk resolves are merged only while the coupling allowance stays
    within the point tolerance; otherwise the estimate refuses
    (``_resolved_point``)."""
    alpha_seq, exit_side, e_value_dual = _sequential_side(plan.procedure)
    baseline = plan.baseline
    return _resolved_point(
        looks.spec,
        schedule,
        plan.look_log_se_sq(schedule, theta),
        model=_CoefficientModel(
            effective_var=baseline.effective_var,
            mean=baseline.mean,
            bounded=plan.bounded,
            trigger=baseline._analyzed_share,
        ),
        family=_BoundaryFamily(alpha_seq, exit_side, e_value_dual),
        theta=theta,
        delta=delta,
    )


# The Normal seed bounds the sequential size search's region, not its start.
SEQUENTIAL_SIZE_MULTIPLE = 1024


def _sequential_size(
    looks: _PlannedLooks,
    procedure: ArmPlanningProcedure,
    baseline: Baseline,
    design: PowerDesign,
    *,
    theta: float,
    delta: float,
    seed: int,
    bounded: bool,
) -> int:
    """First final treatment size whose resolved sequential power is
    certified to reach ``design.power``, every smaller size from two being
    certified below it (``_SizeSearch``). Sizes beyond
    ``SEQUENTIAL_SIZE_MULTIPLE`` times the Normal ``seed`` refuse with
    ``power.sequential_design_more``. A size the search cannot classify
    refuses with ``power.sequential_sample_size_target_inside_enclosure``
    when the target lies inside its resolved enclosure and with
    ``power.sequential_sample_size`` otherwise, including an exhausted work
    ceiling."""
    alpha_seq, exit_side, e_value_dual = _sequential_side(procedure)
    minimum = _assigned_minimum_per_arm(procedure, baseline)

    def point(n_t: int) -> _CrossingEnclosure:
        schedule = _count_schedule(looks, n_t, design, procedure, baseline)
        n_T, n_C = schedule.pairs[-1]
        candidate = _ArmPlan(procedure, baseline, n_T, n_C, None, bounded)
        return _sequential_point(looks, candidate, schedule, theta=theta, delta=delta)

    problem = _SizeProblem(
        looks=looks.looks,
        arms=lambda m: _compute_arms(m, design, minimum_per_arm=minimum),
        allocation=design.allocation,
        minimum=minimum,
        model=_CoefficientModel(
            effective_var=baseline.effective_var,
            mean=baseline.mean,
            bounded=bounded,
            trigger=baseline._analyzed_share,
        ),
        family=_BoundaryFamily(alpha_seq, exit_side, e_value_dual),
        theta=theta,
        delta=delta,
        target=design.power,
        cap=SEQUENTIAL_SIZE_MULTIPLE * seed,
        point=point,
    )
    outcome = _SizeSearch(problem).solve()
    if isinstance(outcome, _SizeBeyondCap):
        _raise("power.sequential_design_more", power=design.power)
    if isinstance(outcome, _SizeUnresolved):
        if outcome.enclosure is not None:
            lower, upper = outcome.enclosure
            _raise(
                "power.sequential_sample_size_target_inside_enclosure",
                n_per_arm=outcome.size,
                lower=lower,
                upper=upper,
            )
        _raise("power.sequential_sample_size", n_per_arm=outcome.size, reason=outcome.reason)
    return outcome


def _solve_sequential_mde(
    looks: _PlannedLooks,
    plan: _ArmPlan,
    schedule: _CountSchedule,
    *,
    target: float,
    null_lift: float,
    alternative: Alternative,
    alpha_seq: float,
    exit_side: Literal["both", "upper"],
    e_value_dual: bool,
    require_expected: bool = True,
) -> _SequentialMde | _MdeRefusal:
    """Smallest admissible complier-scale relative effect whose sequential
    boundary-crossing power is certified to reach ``target`` at the plan's
    resolved count schedule, with the alternative's own variances behind the
    drift, the information clock and the boundary at every candidate. Every
    missing answer is an ``_MdeRefusal``, including a target at or below the
    null's own certified crossing probability when zero is admissible
    (``at_or_below_null_power``)."""
    search = _MdeSearch.build(plan, target=target, null_lift=null_lift, alternative=alternative)
    solved = _SequentialMdeSearch.build(
        looks,
        schedule,
        search,
        alpha_seq=alpha_seq,
        exit_side=exit_side,
        e_value_dual=e_value_dual,
        require_expected=require_expected,
    ).solve()
    if isinstance(solved, _MdeRefusal):
        return solved
    return search.unresolved_null_replay(solved.mde_relative) or solved


# prose: allow-long what a runtime-binomial plan's power is
# Runtime-binomial planning: the decision the runtime applies to eligible conversion and
# retention contrasts. Under ``auto`` the counts route it (``increment.estimation.
# conversion_route``): the delta-method contrast on the rectangle where all four per-arm counts
# are dense, the finite-sample risk-ratio inversion elsewhere. A plan's power is the rejection
# probability of that union over the count lattice (``increment.power._binomial``), not either
# model's power and not a function of the two.

#: Point-power construction: the hybrid runtime rejection mass is admitted only when
#: its absolute numerical error is resolved. Earlier saved constructions are recomputed.
BINOMIAL_PLANNING_MODEL = "hybrid_finite_plus_delta_v3"

_GeometryCache = dict[tuple[BinomialDecision, Routing | None, Route], RejectionGeometry]


def _runtime_count_routed(procedure: ArmPlanningProcedure) -> bool:
    """Whether the runtime picks this plan's route from its counts.

    Mirrors ``increment.estimation.engine._binomial_eligible`` -- a declared
    conversion or retention metric, unclustered, not CUPED-adjusted, with raw
    binary counts -- plus that routing's own entry conditions: fixed-horizon
    inference, and a prior only under ``conversion_inference="auto"``, which
    routes by the counts whether or not a prior is set. An absorbed factor or
    winsorized outcome is no longer a raw binomial count, so those plans keep
    the log-ratio model.
    """
    return (
        _is_bounded_metric(procedure)
        and procedure.dependence == "iid"
        and procedure.decision_method.variance_reduction == "none"
        and isinstance(procedure.inference, FixedInference)
        and (not procedure.prior_present or _conversion_mode(procedure) == "auto")
        and procedure.analysis.variance_adjustment == "none"
        and procedure.metric.winsorization == "none"
    )


def _runtime_binomial(procedure: ArmPlanningProcedure) -> bool:
    """Whether planning replays the runtime's count-routed decision: a
    count-routed plan without a prior. A prior-carrying plan keeps the
    log-ratio model."""
    return _runtime_count_routed(procedure) and not procedure.prior_present


def _conversion_mode(procedure: ArmPlanningProcedure) -> ConversionInference:
    """The decision method's ``conversion_inference``: the route the runtime takes."""
    return procedure.decision_method.conversion_inference


def _alternative_rate(log_p_c: float, theta: float) -> float:
    """Treatment rate of effect ``theta`` over the control rate ``exp(log_p_c)``."""
    return min(1.0, math.exp(log_p_c + theta))


def _modelled(power: float) -> BinomialPower:
    """A closed-form power as an enclosure of itself: the model has no numerical error to carry
    beyond the value, and its basis (``asymptotic``) says it is not an enumeration of the
    decision."""
    return BinomialPower(plus=power, minus=0.0, omitted=0.0, inflation=1.0, closed_form=True)


def _enclosure_fields(
    enclosure: BinomialPower | None,
) -> tuple[PowerBasis, float | None, float | None]:
    """The basis and bounds a result states for its power: an enumerated enclosure's basis and
    both ends; the closed-form model, or a plan without one, states ``asymptotic`` alone."""
    if enclosure is None or enclosure.closed_form:
        return "asymptotic", None, None
    return enclosure.basis, enclosure.lower, enclosure.upper


#: A decision nothing is known of: the plan's finite-sample route does not exist and the counts
#: it would decide carry the probability. Enclosed by ``[0, 1]``.
_UNDECIDED = BinomialPower(0.0, 0.0, 0.0, 1.0, ambiguous=1.0)


@dataclass(frozen=True, slots=True)
class _BinomialPlan:
    """The runtime's decision at one analyzed integer pair, with the baseline's control rate;
    effects enter through the treatment rate ``p_c * exp(theta)``.

    Every effect's power is the rejection probability of the runtime's decision over the count
    lattice, summed from ``geometry``: under ``mode="finite_sample"`` the finite-sample replay
    at every count pair, under ``"auto"`` the production delta decision on the routed rectangle
    and the replay on the rest. It is the closed-form model ``arm`` only where the counts are
    dense with near certainty (``planning_route``) and the lattice is too large to enumerate
    (`ENUMERATION_CELLS`)."""

    geometry: RejectionGeometry
    arm: _ArmPlan
    p_c: float
    log_p_c: float
    mode: ConversionInference
    tail_alpha: float
    key: BinomialDecision
    procedure: ArmPlanningProcedure

    def rate(self, theta: float) -> float:
        return _alternative_rate(self.log_p_c, theta)

    def route(self, theta: float) -> PlanningRoute:
        """How the runtime routes counts drawn at effect ``theta``."""
        decision = self.key
        return planning_route(
            decision.n_c,
            decision.n_t,
            self.p_c,
            self.rate(theta),
            tail_alpha=self.tail_alpha,
            mode=self.mode,
        )

    def closed(self, theta: float) -> bool:
        """Whether effect ``theta`` is planned by the closed-form model: its counts are dense
        with near certainty and its lattice is too large to enumerate."""
        if self.mode != "auto" or self.route(theta) != "dense":
            return False
        return window_cells(self.key, self.p_c, self.rate(theta)) > ENUMERATION_CELLS

    def replays(self, theta: float) -> bool:
        """Whether deciding effect ``theta`` replays the finite-sample route: the counts the
        runtime keeps there are not negligible. This is the computational route a sizing search
        dispatches on, apart from the basis the result reports."""
        return self.mode == "finite_sample" or self.route(theta) != "dense"

    def evaluate(self, theta: float, distance: float) -> BinomialPower:
        """The rejection mass at effect ``theta``, ``distance`` from the null on the log scale,
        enclosed by what the plan leaves undecided and its numerical error. Raises
        `ReplayBoundExceeded` when the cells its alternative window adds would leave the geometry
        storing more than the planning bound, and `FiniteRouteUnavailable` when the runtime
        refuses the finite-sample decision it would take for a non-negligible share of the
        counts."""
        if self.closed(theta):
            return _modelled(self.arm.power(distance, theta))
        return self.geometry.evaluate(self.p_c, self.rate(theta))

    def prepare(self, theta: float, distance: float) -> BinomialPower | _Evaluation:
        """`evaluate` in two steps: the closed-form value where the effect is planned in closed
        form, otherwise the evaluation reserved on the geometry (`RejectionGeometry.prepare`,
        with `evaluate`'s refusals) for `complete` to decide."""
        if self.closed(theta):
            return _modelled(self.arm.power(distance, theta))
        return self.geometry.prepare(self.p_c, self.rate(theta))

    def complete(self, evaluation: _Evaluation) -> BinomialPower:
        return self.geometry.complete(evaluation)

    def routing_context(self) -> dict[str, object]:
        """The route fields a replay-bound refusal carries: the count from which the runtime
        takes the delta-method route (its own tail, `ArmPlanningProcedure.routing_tail_alpha`)
        and, for a family member read below that level, the larger count from which the plan
        reads the delta decision in closed form (the compiled tail; the plan's rejection set
        contains the runtime's, so its power is an upper bound)."""
        context: dict[str, object] = {"conversion_inference": self.mode}
        if self.mode == "auto":
            runtime = dense_min_count(self.procedure.routing_tail_alpha)
            planned = dense_min_count(self.tail_alpha)
            context["dense_min_count"] = runtime
            if planned != runtime:
                context["planned_dense_min_count"] = planned
        return context

    def supplied(
        self, theta: float, distance: float, *, undecided: bool = False, **sizing: float
    ) -> BinomialPower:
        """`evaluate` of an effect the caller supplied: beyond the planning bound it is refused,
        and so is one the runtime cannot decide (`_refuse_undecided`) unless the caller is a
        size search probing sizes, which takes it as an enclosure of ``[0, 1]``."""
        try:
            return self.evaluate(theta, distance)
        except ReplayBoundExceeded as exceeded:
            decision = self.key
            _refuse_replay_bound(
                self.p_c,
                decision.n_t,
                decision.n_c,
                exceeded.cells,
                p_t=exceeded.p_t,
                **self.routing_context(),
                **sizing,
            )
        except FiniteRouteUnavailable:
            if undecided:
                return _UNDECIDED
            _refuse_undecided(self.procedure, self.key, p_c=self.p_c, scope="requested")

    def closed_extent(self, theta_a: float, theta_b: float) -> tuple[bool, bool]:
        """Whether some, and whether every, effect between two is planned in closed form.
        Quantile-window intersections and unions bound the lattice size across the interval."""
        if self.mode != "auto":
            return False, False
        low, high = sorted((self.rate(theta_a), self.rate(theta_b)))
        decision = self.key
        some_dense, every_dense = dense_extent(
            decision.n_c,
            decision.n_t,
            self.p_c,
            low,
            high,
            tail_alpha=self.tail_alpha,
            mode=self.mode,
        )
        if not some_dense:
            return False, False
        narrowest, widest = window_cell_bounds(decision, self.p_c, low, high)
        return widest > ENUMERATION_CELLS, every_dense and narrowest > ENUMERATION_CELLS


def _render_replay_bound(
    *,
    n_c: int,
    n_t: int,
    p_c: float,
    cells: int,
    max_cells: int,
    max_arm_size: int,
    conversion_inference: str = "finite_sample",
    dense_min_count: int | None = None,
    planned_dense_min_count: int | None = None,
    p_t: float | None = None,
    power: float | None = None,
    power_reached: float | None = None,
) -> str:
    rates = f"a {p_c:.6g} control rate" + (
        "" if p_t is None else f" and a {p_t:.6g} alternative treatment rate"
    )
    where = f"n_c={n_c}/n_t={n_t} analyzed units at {rates}"
    replay = f"{cells:,} (control, treatment) count cells against a bound of {max_cells:,}"
    scope = (
        f"The bound is the replay's cost, not a limit of the analysis: the runtime decides "
        f"arms of up to {max_arm_size:,} analyzed units on its finite-sample route"
    )
    if conversion_inference == "auto" and planned_dense_min_count is not None:
        route = (
            f"; counts of at least {dense_min_count:,} successes and failures per arm take "
            "the runtime's delta-method route at the member's own level, and the plan reads "
            f"that decision in closed form without a replay from {planned_dense_min_count:,} "
            "(the family's read level, an upper bound on the member's power), so a larger "
            "relative_lift or more units that reach them avoid it"
        )
    elif conversion_inference == "auto":
        route = (
            f"; counts of at least {dense_min_count:,} successes and failures per arm take "
            "the runtime's delta-method route, which is planned in closed form without a "
            "replay, so a larger relative_lift or more units that reach them avoid it"
        )
    else:
        route = (
            "; conversion_inference='auto' (the default) plans counts the runtime takes the "
            "delta-method route at in closed form without a replay"
        )
    if power is None:
        return (
            f"planning the runtime's finite-sample binomial decision at {where} is not "
            f"supported: its replay spans {replay}. {scope}; plan fewer analyzed units per "
            f"arm (a larger relative_lift needs fewer){route}"
        )
    return (
        f"target power {power} is not reached by the runtime's finite-sample binomial decision "
        f"within the planning replay bound (power {power_reached:.6g} at {where}, whose replay "
        f"spans {replay}). {scope}; plan a larger relative_lift or a lower target power{route}"
    )


_BINOMIAL_REPLAY_BOUND = RefusalSpec(
    "power.binomial_replay_bound_exceeded", InvalidRequestError, _render_replay_bound
)


def _replay_bound_context(
    p_c: float, n_T: int, n_C: int, cells: int, **extra: object
) -> dict[str, object]:
    """Context of the replay-bound refusal for ``cells`` count cells at analyzed counts
    ``(n_T, n_C)``; ``p_t`` names the alternative rate behind them, a size search adds its
    target ``power`` and the ``power_reached`` at its ceiling, and a plan routed by counts
    adds its ``conversion_inference``, ``dense_min_count`` and, for a family member, the
    ``planned_dense_min_count`` its closed form reads from."""
    return {
        "n_c": n_C,
        "n_t": n_T,
        "p_c": p_c,
        "cells": cells,
        "max_cells": PLANNING_CELL_CEILING,
        "max_arm_size": FINITE_SAMPLE_MAX_ARM_SIZE,
        **{key: value for key, value in extra.items() if value is not None},
    }


def _refuse_replay_bound(p_c: float, n_T: int, n_C: int, cells: int, **extra: object) -> NoReturn:
    refuse(_BINOMIAL_REPLAY_BOUND, **_replay_bound_context(p_c, n_T, n_C, cells, **extra))


def _binomial_key(procedure: ArmPlanningProcedure, n_T: int, n_C: int) -> BinomialDecision:
    """The runtime decision at analyzed counts ``(n_T, n_C)``: the compiled decision alpha
    fixes the nuisance budget, the compiled tail allocation the rejection threshold, and
    ``1 + null_lift`` the tested risk ratio."""
    decision = cast("RelativeDecisionPolicy", procedure.decision)
    return BinomialDecision(
        n_c=n_C,
        n_t=n_T,
        null_ratio=1.0 + decision.null_lift,
        beta=nuisance_beta(procedure.compiled_alpha),
        tail_alpha=procedure.compiled_tail_alpha,
        alternative=decision.alternative,
    )


def _binomial_plan(
    procedure: ArmPlanningProcedure,
    baseline: Baseline,
    arm: _ArmPlan,
    cache: _GeometryCache,
    *,
    route: Route = "exact",
) -> _BinomialPlan:
    """The runtime decision at the analyzed integer counts of ``arm``. An explicitly
    ``finite_sample`` decision the runtime refuses in full decides no count pair, so it has no
    power to plan and is refused (`_refuse_undecided`); so is one whose control window at the
    baseline rate holds a count the runtime refuses under a dominating float margin
    (`window_decided`), and one whose replay would span more than ``PLANNING_CELL_CEILING``
    count cells at the null rate is refused before any is built. Under ``auto`` all three are
    charged where the finite-sample route is used: the counts the runtime takes the
    delta-method route at need no replay, and the counts it keeps on a route it refuses, in
    full or below `finite_floor`, are undecided (`FiniteRouteUnavailable`). The geometry
    refuses an alternative whose window would take it past the bound. ``route`` selects the
    heuristic replay a size search proposes from; it is never a claim on the runtime."""
    n_T, n_C = int(arm.n_T), int(arm.n_C)
    mode = _conversion_mode(procedure)
    key = _binomial_key(procedure, n_T, n_C)
    routing: Routing | None = None
    if mode == "finite_sample":
        if refused(key) or not window_decided(key, baseline.mean):
            _refuse_undecided(procedure, key, p_c=baseline.mean, scope="requested")
        cells = window_cells(key, baseline.mean)
        if cells > PLANNING_CELL_CEILING:
            _refuse_replay_bound(baseline.mean, n_T, n_C, cells, conversion_inference=mode)
    else:
        decision = cast("RelativeDecisionPolicy", procedure.decision)
        routing = Routing(dense_min_count(key.tail_alpha), decision.null_lift)
    geometry = cache.get((key, routing, route))
    if geometry is None:
        geometry = cache[key, routing, route] = RejectionGeometry(
            key, route, PLANNING_CELL_CEILING, routing
        )
    geometry.begin_solve()
    return _BinomialPlan(
        geometry,
        arm,
        baseline.mean,
        math.log(baseline.mean),
        mode,
        procedure.compiled_tail_alpha,
        key,
        procedure,
    )


def _inference_to_declare(n_total: int, baseline: Baseline) -> InferenceSpec:
    """The runtime boundary's tuning size counts the units its looks analyze."""
    analyzed = max(2, round(n_total * baseline._analyzed_share))
    return InferenceSpec(kind="asymptotic_mean", expected_decision_sample_size=analyzed)


def _analyzed_counts(n_T: int, n_C: int, baseline: Baseline) -> tuple[int, int]:
    """Integer analyzed counts behind assigned arms: the binomial law needs
    whole units, and these are the triggered counts the result reports."""
    if baseline._analyzed_share == 1.0:
        return n_T, n_C
    return round(n_T * baseline._analyzed_share), round(n_C * baseline._analyzed_share)


# Evaluations and interval bounds one binomial effect search may spend.
_BINOMIAL_MDE_EVALUATIONS = 512
_BINOMIAL_MDE_ATOL = 1e-8
_BINOMIAL_MDE_RTOL = 1e-8


class _SearchBudgetExhausted(Exception):
    """The ordered interval search exhausted its evaluation allowance."""


def _binomial_curvature_gap(n: int, low: float, high: float) -> Fraction:
    """Bound the linear-interpolation error of a fixed rejection probability.

    On ``[a,b]`` inside ``(0,1)``, the score identity gives
    ``|P''| <= 2n/min(p(1-p))``. The Bernstein second-difference formula
    also gives ``|P''| <= 2n(n-1)``, including deterministic endpoints.
    Multiplying the smaller bound by ``(b-a)**2/8`` bounds interpolation error.
    This bounds the complete rejection probability, not budget-selected point power.
    """
    a, b = Fraction(low), Fraction(high)
    curvature = Fraction(2 * n * (n - 1))
    if 0 < a <= b < 1:
        curvature = min(curvature, 2 * n / min(a * (1 - a), b * (1 - b)))
    return curvature * (b - a) ** 2 / 8


@dataclass(slots=True)
class _Probe:
    """One candidate effect of a search. Its evaluation is reserved when the probe is made
    (the search's budget and the geometry's bound are charged then) and decided when its
    power is first read (`_BinomialMdeSearch.value`)."""

    theta: float
    distance: float
    pending: _Evaluation | None
    power: BinomialPower | None


@dataclass(slots=True)
class _BinomialMdeState:
    evaluations: int = 0
    unresolved: tuple[float, float] | None = None
    # The first band the budgets left straddling the target that the search passed over.
    straddled: tuple[float, float] | None = None
    lower: float = 0.0
    upper: float = 0.0
    basis: PowerBasis = "exact"
    # Probes reserved and not yet decided, in the order they were made.
    deferred: list[_Probe] = field(default_factory=list)

    def passed_over(
        self, lo: float, hi: float, left: BinomialPower, right: BinomialPower, bound: float
    ) -> None:
        """Record the first band the evaluation budgets leave straddling the target that the
        search passes over: an answer found later certifies its own target, but without one
        the search has not established unattainability. The enclosure kept is the better of
        the endpoints' lower ends and the band's interval ``bound``, which covers its interior
        (an endpoint's upper end does not, since power need not be monotone in the effect)."""
        if self.straddled is None and self.unresolved is None:
            self.straddled = (lo, hi)
            self.lower = max(left.lower, right.lower)
            self.upper = bound
            self.basis = "lower_bound"


@dataclass(frozen=True, slots=True)
class _BinomialMdeSearch(_MdeSearch):
    """Search intervals in distance order without assuming point-power monotonicity.

    Discard an interval only if an upper bound excludes every computed point.
    Otherwise subdivide left first. A returned evaluated point certifies the target: the lower
    end of its enclosure reaches it. Every unexcluded earlier effect is within
    ``atol + rtol * abs(effect)`` of it or lies in a band the evaluation budgets leave
    straddling the target (an unresolved enclosure holding it) at both evaluated ends, at any
    width, or at either end once the band is at tolerance width: such a band is passed over,
    since no bound excludes certification inside it and none establishes it. Its unprobed interior
    may already contain an effect certified under the same evaluation budgets. A band the bound cannot
    exclude whose evaluated ends both fall short with resolved enclosures at tolerance width
    is unresolved and refuses.

    An interval's far endpoint is reserved when the interval is formed and decided only once
    its power is read (a narrow interval, the curvature term of an interval narrow enough for
    it to be below one, the unattainable report, the far end of an interval whose near end
    straddles); an interval bound decides of its cells only those the bound could depend on
    (`RejectionGeometry.closure_bound_before`). The intervals formed, the bounds read and the
    answer are those of deciding every endpoint when it is formed; an endpoint no bound reads
    (the far end of the admissible effects, the far endpoints of wide intervals above the
    answer) is never replayed.
    """

    model: _BinomialPlan
    state: _BinomialMdeState

    @classmethod
    def of(
        cls,
        plan: _ArmPlan,
        model: _BinomialPlan,
        *,
        target: float,
        null_lift: float,
        alternative: Alternative,
    ) -> _BinomialMdeSearch:
        base = _MdeSearch.build(plan, target=target, null_lift=null_lift, alternative=alternative)
        return cls(
            plan=base.plan,
            target=base.target,
            null_lift=base.null_lift,
            theta0=base.theta0,
            sigma=base.sigma,
            compliance=base.compliance,
            log_m0=base.log_m0,
            theta_floor=base.theta_floor,
            model=model,
            state=_BinomialMdeState(),
        )

    def _charge(self) -> None:
        self.state.evaluations += 1
        if self.state.evaluations > _BINOMIAL_MDE_EVALUATIONS:
            raise _SearchBudgetExhausted

    def asymptotic_bound(self, theta_a: float, theta_b: float) -> float:
        """The increasing model peaks at the far end; the decreasing model has one peak."""
        low, high = sorted((theta_a, theta_b))
        if self.sigma > 0.0:
            return self.plan.power(high - self.theta0, high)
        near, far = self.theta0 - high, self.theta0 - low
        magnitude = min(max(self.peak_distance(), near), far)
        return self.plan.power(-magnitude, self.theta0 - magnitude)

    def overflowed_null(self) -> float | _MdeRefusal:
        """Exclude an unrepresentable initial band before searching representable effects."""
        if self.sigma > 0.0:
            return self.unrepresentable("float64_relative_lift")
        edge = math.nextafter(-1.0, 0.0)
        if not self.admissible(edge):
            return self.unrepresentable("float64_relative_lift")
        m_min = float_from_ordinal(
            _first_ordinal_accepted(float_ordinal(0.0), float_ordinal(edge), self.admissible)
        )
        d_band = -math.log1p(float_from_ordinal(float_ordinal(m_min) + 1) * self.compliance)
        left = self._begin_theta(self.theta0, 0.0)
        self.value(left)
        right = self._begin_theta(self.theta0 - d_band, -d_band)
        if self.detected(self.value(left)) or self.detected(self.value(right)):
            return self.unrepresentable("float64_relative_lift")
        bound = self._theta_bound(self.theta0, self.theta0 - d_band, left, right)
        if bound >= self.target:
            self.state.unresolved = (0.0, m_min)
            self.state.lower = max(self.value(left).lower, self.value(right).lower)
            self.state.upper = bound
            return self.unresolved(
                0.0, m_min, "the initial unrepresentable band remains unresolved"
            )
        return m_min

    def begin(self, effect: float) -> _Probe:
        point = self.candidate(effect)
        assert point is not None
        return self._begin_theta(point[1], point[0])

    def _begin_theta(self, theta: float, distance: float) -> _Probe:
        """Reserve the evaluation of an effect, charging the search's budget."""
        self._charge()
        try:
            prepared = self.model.prepare(theta, distance)
        except FiniteRouteUnavailable:
            return _Probe(theta, distance, None, _UNDECIDED)
        if isinstance(prepared, BinomialPower):
            return _Probe(theta, distance, None, prepared)
        probe = _Probe(theta, distance, prepared, None)
        self.state.deferred.append(probe)
        return probe

    def value(self, probe: _Probe) -> BinomialPower:
        """The probe's power, decided now if not yet."""
        if probe.power is None:
            assert probe.pending is not None
            self.state.deferred.remove(probe)
            probe.power = self.model.complete(probe.pending)
            probe.pending = None
        return probe.power

    def detected(self, power: BinomialPower) -> bool:
        """Whether the enclosure certifies the target: its lower end reaches it."""
        return power.lower >= self.target

    def straddles(self, power: BinomialPower) -> bool:
        """Whether an unresolved enclosure holds the target: the budgets, not the decision,
        leave it uncertified."""
        return not power.resolved and power.lower < self.target <= power.upper

    @staticmethod
    def tolerance(effect: float) -> float:
        return _BINOMIAL_MDE_ATOL + _BINOMIAL_MDE_RTOL * abs(effect)

    def unresolved(self, lo: float, hi: float, reason: str) -> _MdeRefusal:
        state = self.state
        interval = state.unresolved or (lo, hi)
        return _MdeRefusal(
            "numerical_resolution",
            _MDE_NUMERICAL_RESOLUTION,
            {
                "target_power": self.target,
                "direction": self.direction,
                "unresolved_interval": tuple(sorted(interval)),
                "power_enclosure": (state.lower, state.upper) if state.unresolved else None,
                "stopping_reason": reason,
                "power_basis": state.basis,
            },
        )

    def _bound(self, lo: float, hi: float, left: _Probe, right: _Probe) -> float:
        a, b = self.candidate(lo), self.candidate(hi)
        assert a is not None and b is not None
        return self._theta_bound(a[1], b[1], left, right)

    def _closure(self, low_rate: float, high_rate: float) -> float:
        """Upper bound on computed point power over the treatment rates ``[low_rate,
        high_rate]`` from the decided cells, deciding of the reserved probes' cells only those
        the bound could depend on."""
        geometry, p_c = self.model.geometry, self.model.p_c
        bound = geometry.closure_bound_before(p_c, low_rate, high_rate)
        return geometry.point_upper(p_c, low_rate, high_rate, bound)

    def _theta_bound(self, theta_a: float, theta_b: float, left: _Probe, right: _Probe) -> float:
        """Bound every reported point over both the enumerated and closed-form routes."""
        self._charge()
        low_rate, high_rate = sorted((self.model.rate(theta_a), self.model.rate(theta_b)))
        some, every = self.model.closed_extent(theta_a, theta_b)
        bound = 0.0 if every else self._closure(low_rate, high_rate)
        if some:
            bound = max(bound, self.asymptotic_bound(theta_a, theta_b))
            self.state.basis = "asymptotic"
            return bound
        gap = _binomial_curvature_gap(self.model.key.n_t, low_rate, high_rate)
        if gap >= 1:
            # The endpoint powers cannot lower a bound the gap alone takes to one.
            true_upper = 1.0
        else:
            upper = max(self.value(left).upper, self.value(right).upper)
            true_upper = min(1.0, math.nextafter(float(Fraction(upper) + gap), math.inf))
        point_upper = self.model.geometry.point_upper(
            self.model.p_c, low_rate, high_rate, true_upper
        )
        return min(bound, point_upper)

    def _midpoint(self, lo: float, hi: float) -> float:
        """Bisect log distance, keeping large relative effects within float64 range."""
        a = math.log1p(lo * self.compliance)
        b = math.log1p(hi * self.compliance)
        mid = math.expm1(a + (b - a) / 2.0) / self.compliance
        if min(lo, hi) < mid < max(lo, hi):
            return mid
        first, last = float_ordinal(lo), float_ordinal(hi)
        return float_from_ordinal(first + (last - first) // 2)

    def between(
        self, lo: float, hi: float, left: _Probe, right: _Probe
    ) -> tuple[float, float] | _MdeRefusal | None:
        pending = self.state.unresolved
        if pending is not None and abs(lo - pending[0]) > self.tolerance(lo):
            return self.unresolved(lo, hi, "an earlier detectable region remains unresolved")
        first = self.value(left)
        if self.detected(first):
            return lo, first.published
        bound = self._bound(lo, hi, left, right)
        if bound < self.target:
            return None
        if self.straddles(first) and self.straddles(last := self.value(right)):
            self.state.passed_over(lo, hi, first, last, bound)
            return None
        width = abs(hi - lo)
        adjacent = abs(float_ordinal(hi) - float_ordinal(lo)) <= 1
        if width <= self.tolerance(hi) / 4.0 or adjacent:
            last = self.value(right)
            if self.detected(last):
                if pending is not None and abs(hi - pending[0]) > self.tolerance(hi):
                    return self.unresolved(
                        lo, hi, "an earlier detectable region remains unresolved"
                    )
                return hi, last.published
            if self.straddles(first) or self.straddles(last):
                self.state.passed_over(lo, hi, first, last, bound)
            elif pending is None:
                self.state.unresolved = (lo, hi)
                self.state.lower = max(first.lower, last.lower)
                self.state.upper = bound
                self.state.basis = (
                    "lower_bound" if not first.resolved or not last.resolved else first.basis
                )
            return None
        mid = self._midpoint(lo, hi)
        middle = self.begin(mid)
        earlier = self.between(lo, mid, left, middle)
        if earlier is not None:
            return earlier
        return self.between(mid, hi, middle, right)


def _solve_binomial_mde(
    plan: _ArmPlan,
    model: _BinomialPlan,
    *,
    target: float,
    null_lift: float,
    alternative: Alternative,
) -> tuple[float, float] | _MdeRefusal:
    """Conservative bounded search: a skipped straddling band may contain an unprobed interior
    that certifies the target under the same budgets. The returned effect is certified, not a
    global minimum. The geometry memoizes each search independently of the supplied effect it
    accompanies."""
    memo = model.geometry.effects
    key = (model.p_c, plan.baseline.compliance, target, plan.baseline.effective_var, model.mode)
    if key not in memo:
        memo[key] = _search_binomial_mde(
            plan, model, target=target, null_lift=null_lift, alternative=alternative
        )
    return cast("tuple[float, float] | _MdeRefusal", memo[key])


def _dense_mde(
    plan: _ArmPlan,
    model: _BinomialPlan,
    *,
    target: float,
    null_lift: float,
    alternative: Alternative,
) -> tuple[float, float] | _MdeRefusal | None:
    """The closed-form effect, when every effect from the null up to it is planned in closed
    form (counts dense with near certainty, lattices too large to enumerate).

    The closed form is the power of each such effect, and ``_solve_arm_mde`` isolates its
    first crossing, so that crossing is also the first the plan reaches: no effect before it
    is planned any other way, and no lattice is built. A null the closed form plans that
    already reaches the target is ``at_or_below_null_power`` the same way. Any other plan (an
    enumerated, sparse or borderline effect on the way, or no closed-form answer) returns
    ``None`` and is searched against the enumerated decision.
    """
    if model.mode != "auto":
        return None
    solved = _solve_arm_mde(plan, target=target, null_lift=null_lift, alternative=alternative)
    if isinstance(solved, _MdeRefusal) and solved.reason != "at_or_below_null_power":
        return None
    search = _MdeSearch.build(plan, target=target, null_lift=null_lift, alternative=alternative)
    point = search.candidate(0.0 if isinstance(solved, _MdeRefusal) else solved[0])
    if point is None:
        return None
    _, every = model.closed_extent(search.theta0, point[1])
    return solved if every else None


def _search_binomial_mde(
    plan: _ArmPlan,
    model: _BinomialPlan,
    *,
    target: float,
    null_lift: float,
    alternative: Alternative,
) -> tuple[float, float] | _MdeRefusal:
    dense = _dense_mde(plan, model, target=target, null_lift=null_lift, alternative=alternative)
    if dense is not None:
        return dense
    # Interval closure depends on known decisions. Start each uncached effect solve with
    # the same knowledge, so its numerical stopping point cannot depend on earlier queries;
    # the cells themselves are the runtime's own decisions, copied from the shared store.
    geometry = model.geometry
    model = replace(
        model,
        geometry=RejectionGeometry(
            model.key,
            geometry.route,
            geometry.max_cells,
            geometry.routing,
            geometry.store,
            geometry.pmf_cache,
        ),
    )
    search = _BinomialMdeSearch.of(
        plan, model, target=target, null_lift=null_lift, alternative=alternative
    )
    try:
        return _ordered_exclusion(search)
    except ReplayBoundExceeded as exceeded:
        # A candidate's alternative window takes the replay past the planning bound: the search
        # ends unresolved, so a companion effect is unavailable (``numerical_resolution``) and a
        # direct request is refused with the bound.
        decision = model.key
        context = _replay_bound_context(
            model.p_c,
            decision.n_t,
            decision.n_c,
            exceeded.cells,
            p_t=exceeded.p_t,
            **model.routing_context(),
        )
        return _MdeRefusal("numerical_resolution", _BINOMIAL_REPLAY_BOUND, context)


def _ordered_exclusion(search: _BinomialMdeSearch) -> tuple[float, float] | _MdeRefusal:
    m_min = search.lower_endpoint()
    if isinstance(m_min, _MdeRefusal):
        return m_min
    m_max = search.upper_endpoint(m_min)
    try:
        first = search.begin(m_min)
        if search.detected(search.value(first)):
            published = search.value(first).published
            if m_min == 0.0:
                return search.at_or_below_null_power(published)
            return m_min, published
        last = search.begin(m_max)
        found = search.between(m_min, m_max, first, last)
        if found is not None:
            return found
        if search.state.unresolved is not None:
            return search.unresolved(m_min, m_max, "no resolved point reaches the target")
        final = search.value(last)
        if search.straddles(final):
            # No effect certifies the target and the far end's enclosure holds it: the
            # evaluation budgets, not the decision, leave the answer open.
            search.state.unresolved = (m_max, m_max)
            search.state.lower, search.state.upper = final.lower, final.upper
            search.state.basis = final.basis
            return search.unresolved(
                m_min, m_max, "the evaluation budgets leave the far end's enclosure unresolved"
            )
        if search.state.straddled is not None:
            # No effect certifies the target, and a band the budgets left holding it was passed
            # over: unattainability is not established.
            search.state.unresolved = search.state.straddled
            return search.unresolved(
                m_min,
                m_max,
                "a band the evaluation budgets leave straddling the target was passed over",
            )
        limiting = "bounded_rate_ceiling" if search.sigma > 0.0 else "relative_lift_floor"
        # The maximum named is the far end's computed mass, or the upper end of its
        # enclosure when the budgets leave that mass unresolved.
        maximum = final.power if final.resolved else final.upper
        return search.unattainable(maximum, limiting, power_basis=final.basis)
    except _SearchBudgetExhausted:
        return search.unresolved(m_min, m_max, "the ordered interval search exhausted its budget")


def _fixed_mde(
    plan: _ArmPlan,
    model: _BinomialPlan | None,
    *,
    target: float,
    decision: RelativeDecisionPolicy,
) -> tuple[float, float] | _MdeRefusal:
    """The fixed-horizon minimum detectable effect, refusing an answer that
    replays to the null's own replayed lift (``unresolved_null_replay``)."""
    if model is not None:
        solved = _solve_binomial_mde(
            plan,
            model,
            target=target,
            null_lift=decision.null_lift,
            alternative=decision.alternative,
        )
    else:
        solved = _solve_arm_mde(
            plan, target=target, null_lift=decision.null_lift, alternative=decision.alternative
        )
    if isinstance(solved, _MdeRefusal):
        return solved
    search = _MdeSearch.build(
        plan, target=target, null_lift=decision.null_lift, alternative=decision.alternative
    )
    return search.unresolved_null_replay(solved[0]) or solved


def _companion_mde(
    plan: _ArmPlan,
    design: PowerDesign,
    decision: RelativeDecisionPolicy,
    model: _BinomialPlan | None = None,
) -> tuple[float | None, MdeUnavailableReason | None]:
    """Fixed-horizon companion effect for a supplied-effect answer: the
    minimum detectable effect at the plan's counts, or a numeric null with
    the reason it does not exist. Only the solver's own recognized
    unavailability outcomes become nulls; anything else propagates."""
    solved = _fixed_mde(plan, model, target=design.power, decision=decision)
    if isinstance(solved, _MdeRefusal):
        return None, solved.reason
    mde_relative, _ = solved
    return mde_relative, None


_AUTO_ROUTE_HINT = (
    "; conversion_inference='auto' (the default) takes the delta-method route at counts it "
    "finds dense, which has no arm ceiling and no nuisance budget"
)


def _render_size_limit(
    *,
    power: float,
    max_arm_size: int,
    maximum_power: float,
    n_per_arm: int,
    conversion_inference: str = "finite_sample",
) -> str:
    return (
        f"target power {power} is not reached by the runtime's finite-sample binomial decision "
        f"within its arm ceiling of {max_arm_size} analyzed units per arm (power "
        f"{maximum_power:.6g} at n_per_arm={n_per_arm}); plan a larger relative_lift "
        "or a lower target power"
        + (_AUTO_ROUTE_HINT if conversion_inference == "finite_sample" else "")
    )


_BINOMIAL_SIZE_LIMIT = RefusalSpec(
    "power.binomial_size_search_unreachable", InvalidRequestError, _render_size_limit
)


def _render_tail_level(
    *,
    alpha: float,
    beta: float,
    tail_alpha: float,
    margin: float,
    n_c: int,
    n_t: int,
    p_c: float,
    decided_from: int | None,
    solver_floor: float,
    cause: str,
    scope: str,
    conversion_inference: str = "finite_sample",
) -> str:
    if cause == "solver_floor":
        why = (
            f"its nuisance budget {beta:.3g} (alpha / 32) is below the {solver_floor:g} floor of "
            "the Clopper-Pearson endpoint solver"
        )
    else:
        where = (
            f"at the smallest plannable design (n_c={n_c}, n_t={n_t} analyzed units)"
            if scope == "smallest"
            else f"at n_c={n_c}, n_t={n_t} analyzed units"
        )
        why = (
            f"its float margin {margin:.3g} {where} reaches what the tail level {tail_alpha:.3g} "
            f"leaves after the nuisance budget {beta:.3g}: no tail it evaluates can fall below "
            "the level"
        )
    if decided_from is None:
        way = (
            "so no arm size has power; plan a larger alpha"
            if cause == "solver_floor" or scope == "smallest"
            else "so this size has no power to plan; plan fewer analyzed units per arm or a "
            "larger alpha"
        )
        return (
            f"the runtime's finite-sample binomial decision refuses every count pair at "
            f"alpha={alpha}: {why}, {way}"
            + (_AUTO_ROUTE_HINT if conversion_inference == "finite_sample" else "")
        )
    structural = (
        f"a control count of at least {decided_from} rejects the null on its Clopper-Pearson "
        "bound alone and every smaller count is refused"
    )
    if scope == "smallest":
        way = (
            "whatever the treatment arm shows, so no size can be sized for an effect; plan a "
            "larger alpha"
        )
    elif conversion_inference == "finite_sample":
        way = (
            f"and the plan's control window at a {p_c:.6g} control rate holds smaller counts, "
            "so this size has no power to plan; plan fewer analyzed units per arm or a larger "
            "alpha"
        )
    else:
        way = (
            f"and at a {p_c:.6g} control rate the counts the count rule keeps on the "
            "finite-sample route below it carry more than the planning resolution, so this size "
            "has no power to plan; plan fewer analyzed units per arm or a larger alpha"
        )
    return (
        f"the runtime's finite-sample binomial decision at alpha={alpha} decides a count pair on "
        f"its control arm alone: {why}; {structural}, {way}"
        + (_AUTO_ROUTE_HINT if conversion_inference == "finite_sample" else "")
    )


_BINOMIAL_TAIL_LEVEL = RefusalSpec(
    "power.binomial_tail_level_unrepresentable", InvalidRequestError, _render_tail_level
)


def _render_arm_at_floor(
    *,
    n_t: int,
    n_c: int,
    allocation: float,
    max_arm_size: int,
    conversion_inference: str = "finite_sample",
) -> str:
    return (
        f"the smallest plannable design (n_t={n_t}, n_c={n_c} analyzed units at allocation "
        f"{allocation}) already has an arm above the finite-sample runtime's ceiling of "
        f"{max_arm_size} analyzed units, so no size can be planned; use a less lopsided "
        "allocation" + (_AUTO_ROUTE_HINT if conversion_inference == "finite_sample" else "")
    )


_BINOMIAL_ARM_AT_FLOOR = RefusalSpec(
    "power.binomial_arm_ceiling_below_smallest_design", InvalidRequestError, _render_arm_at_floor
)

_BINOMIAL_ARM_CEILING = RefusalSpec(
    "power.binomial_arm_ceiling_exceeded",
    InvalidRequestError,
    template=(
        "n_c={n_c}/n_t={n_t} analyzed units has an arm above the runtime's ceiling of "
        "{max_arm_size} analyzed units, where it refuses every count pair, so no power can be "
        "planned; plan fewer units per arm"
    ),
)


def _refuse_undecided(
    procedure: ArmPlanningProcedure,
    key: BinomialDecision,
    *,
    p_c: float,
    scope: Literal["smallest", "requested"],
    allocation: float | None = None,
) -> NoReturn:
    """Refuse a decision the runtime refuses in full, by its cause (`refused`): an arm above
    its ceiling, a nuisance budget below the solver's floor, or a tail level the float margin
    dominates; or one it decides only on control counts the plan's control window at ``p_c``
    does not hold alone (`window_decided`), whose smallest is the context's ``decided_from``
    (``None`` when the runtime decides no count pair). ``scope`` is ``smallest`` for the
    smallest design a size search can plan (then no size has power to size an effect) and
    ``requested`` for the analyzed counts a caller asked about."""
    if max(key.n_c, key.n_t) > FINITE_SAMPLE_MAX_ARM_SIZE:
        if scope == "smallest":
            refuse(
                _BINOMIAL_ARM_AT_FLOOR,
                n_t=key.n_t,
                n_c=key.n_c,
                allocation=allocation,
                max_arm_size=FINITE_SAMPLE_MAX_ARM_SIZE,
                conversion_inference=_conversion_mode(procedure),
            )
        refuse(
            _BINOMIAL_ARM_CEILING,
            n_t=key.n_t,
            n_c=key.n_c,
            max_arm_size=FINITE_SAMPLE_MAX_ARM_SIZE,
        )
    refuse(
        _BINOMIAL_TAIL_LEVEL,
        alpha=procedure.compiled_alpha,
        beta=key.beta,
        tail_alpha=key.tail_alpha,
        margin=tail_margin(key),
        n_c=key.n_c,
        n_t=key.n_t,
        p_c=p_c,
        decided_from=structural_floor(key),
        solver_floor=solver_floor(),
        cause="solver_floor" if solver_refuses(key) else "float_margin",
        scope=scope,
        conversion_inference=_conversion_mode(procedure),
    )


# Proposal, verification and bracketing share one search state.
def _binomial_size(
    procedure: ArmPlanningProcedure,
    baseline: Baseline,
    design: PowerDesign,
    *,
    theta: float,
    distance: float,
    bounded: bool,
    proposal: int,
    relative_lift: float,
    null_lift: float,
    cache: _GeometryCache,
) -> tuple[int, int, _BinomialPlan, BinomialPower]:
    """Assigned ``(n_T, n_C)`` whose enclosure certifies the target (its lower end reaches it)
    while assigned ``n_T - 1`` does not (or ``n_T`` is the per-arm floor), with its plan and
    power. A candidate whose enclosure's upper end falls short fails; one the enclosure
    straddles is not reached either, and the search continues upward from it. Each
    candidate's binomial law uses its analyzed counts (``_analyzed_counts``), exactly as
    ``achieved_power`` evaluates the returned size.

    Every candidate is evaluated at its own size. The
    search starts at ``proposal`` and brackets upward or downward, stepping
    by a probit-secant in ``sqrt(n)`` (power ``~ Phi(b sqrt(n) - z_alpha)``),
    then narrows the bracket to adjacent sizes, halving whenever the secant
    stalls. Power need not be monotone in the sample size, so the answer is
    the smallest passing size of its bracket, not a global minimum.
    """
    target = design.power
    floor = _assigned_minimum_per_arm(procedure, baseline)
    z_target = float(_ndtri(target))
    from scipy.stats import norm as _norm

    z_alpha = float(_norm.isf(procedure.compiled_tail_alpha))
    rate = _alternative_rate(math.log(baseline.mean), theta)
    dense_ceiling = _analyzed_count_ceiling(design, floor, baseline, _MAX_DENSE_COUNT)
    dense_from = (
        _dense_size(procedure, baseline, design, floor, rate, proposal, dense_ceiling)
        if _conversion_mode(procedure) == "auto"
        else None
    )
    if dense_from is None:
        arm_ceiling = _binomial_admitted_ceiling(
            procedure, baseline, design, floor, _binomial_arm_ceiling(design, floor, baseline)
        )
        ceiling = _binomial_replay_ceiling(procedure, baseline, design, floor, arm_ceiling, rate)
    else:
        # From `dense_from` the runtime takes the delta-method route at this effect's rates,
        # which has no replay or nuisance budget; the search stops at `dense_ceiling`.
        arm_ceiling = ceiling = dense_ceiling
    powers: dict[int, BinomialPower] = {}

    def plan_at(n: int, route: Route = "exact") -> _BinomialPlan:
        n_T, n_C = _analyzed_counts(*_compute_arms(n, design, minimum_per_arm=floor), baseline)
        arm = _ArmPlan(procedure, baseline, n_T, n_C, None, bounded)
        return _binomial_plan(procedure, baseline, arm, cache, route=route)

    def power_at(n: int) -> BinomialPower:
        if n not in powers:
            powers[n] = plan_at(n).supplied(theta, distance, undecided=True)
        return powers[n]

    def unreachable(lo: int, reached: BinomialPower) -> NoReturn:
        """Refuse a final search whose largest failing size is the ceiling: a decision the
        runtime refuses there, an enclosure the evaluation budgets leave holding the target
        (nothing is established either way, so the probability is refused as unresolved), the
        replay bound when it stopped the search short of the arm ceiling, or the arm ceiling
        itself; the power named by the last two is the enclosure's published end."""
        if dense_from is not None:
            _raise("power.sample_size_detecting", relative_lift=relative_lift, null_lift=null_lift)
        n_T, n_C = _analyzed_counts(*_compute_arms(lo, design, minimum_per_arm=floor), baseline)
        if reached is _UNDECIDED:
            _refuse_undecided(
                procedure, _binomial_key(procedure, n_T, n_C), p_c=baseline.mean, scope="requested"
            )
        if reached.lower < target <= reached.upper:
            # The ceiling's enclosure holds the target: the point request's refusal states it,
            # with the size the search reached.
            refuse(
                _PROBABILITY_UNRESOLVED,
                point=reached.power,
                lower=reached.lower,
                upper=reached.upper,
                error=reached.absolute_error,
                tolerance=RESOLUTION,
                n_per_arm=_compute_arms(lo, design, minimum_per_arm=floor)[0],
            )
        if ceiling < arm_ceiling:
            cells, p_t = _sizing_cells(_binomial_key(procedure, n_T, n_C), baseline.mean, rate)
            _refuse_replay_bound(
                baseline.mean,
                n_T,
                n_C,
                cells,
                p_t=p_t,
                power=target,
                power_reached=reached.published,
                **plan_at(lo).routing_context(),
            )
        refuse(
            _BINOMIAL_SIZE_LIMIT,
            power=target,
            max_arm_size=max(
                _analyzed_counts(
                    *_compute_arms(arm_ceiling, design, minimum_per_arm=floor), baseline
                )
            ),
            maximum_power=reached.published,
            n_per_arm=_compute_arms(lo, design, minimum_per_arm=floor)[0],
            conversion_inference=_conversion_mode(procedure),
        )

    search = _SizeBracket(target, floor, ceiling, z_target, z_alpha)
    start = min(max(proposal, floor), ceiling)
    slope: float | None = None
    if plan_at(start).replays(theta):
        # The heuristic replay costs a fraction of the runtime's own and agrees with it closely;
        # its crossing proposes the size the runtime's decision then verifies (the proposal and
        # its predecessor) and corrects, stepping first by the slope the heuristic measured. It
        # is never a certificate.
        start, slope = search.crossing(
            lambda m: plan_at(m, "approximate").supplied(theta, distance, undecided=True),
            start,
            unreachable=None,
        )
    hi, _ = search.crossing(power_at, start, slope=slope, unreachable=unreachable)
    n_T, n_C = _compute_arms(hi, design, minimum_per_arm=floor)
    return n_T, n_C, plan_at(hi), powers[hi]


@dataclass(frozen=True, slots=True)
class _SizeBracket:
    """The stepping of a binomial size search between ``floor`` and ``ceiling``: a candidate
    reaches the target when its enclosure's lower end does (a heuristic candidate, which
    certifies nothing, when its computed mass does), and the search brackets the crossing by
    a probit-secant in ``sqrt(n)`` (power ``~ Phi(b sqrt(n) - z_alpha)``), narrowing to adjacent
    sizes and halving whenever the secant stalls."""

    target: float
    floor: int
    ceiling: int
    z_target: float
    z_alpha: float

    def crossing(
        self,
        evaluate: Callable[[int], BinomialPower],
        n: int,
        *,
        slope: float | None = None,
        unreachable: Callable[[int, BinomialPower], NoReturn] | None,
    ) -> tuple[int, float | None]:
        """Smallest passing size of the bracket closed from ``n``, with the probit slope per
        ``sqrt(n)`` its closing bracket measures (``None`` when the bracket has one end). The
        final search, which admits enclosures, refuses through ``unreachable`` when every size
        up to the ceiling falls short; the heuristic proposal (``None``) returns the ceiling
        instead, and its ``slope`` carries over so the final search's first step from a proposal
        that falls short is the secant's, not a fixed fraction of the size."""
        values: dict[int, BinomialPower] = {}

        def probit(m: int) -> float:
            return float(_ndtri(min(max(values[m].power, 1e-15), 1.0 - 1e-15)))

        def gradient(a: int, b: int) -> float:
            """Probit rise per unit of ``sqrt(n)`` between two sizes, as the rise over the
            integer gap times ``sqrt(a) + sqrt(b)``: adjacent sizes near ``2**60`` share a
            float square root, so their difference is never divided by."""
            return (probit(b) - probit(a)) * (math.sqrt(a) + math.sqrt(b)) / (b - a)

        def secant(a: int, b: int | None) -> float:
            """Size where the probit line through the evaluated sizes reaches the target; one
            size uses the carried slope, or the line through ``(0, -z_alpha)`` without one."""
            z_target, z_alpha = self.z_target, self.z_alpha
            if b is not None and a != b:
                rise = gradient(a, b)
                root_n = math.sqrt(a) + (z_target - probit(a)) / rise if rise > 0.0 else math.inf
            elif slope is not None and slope > 0.0 and math.isfinite(slope):
                root_n = math.sqrt(a) + (z_target - probit(a)) / slope
            else:
                rise = (probit(a) + z_alpha) / math.sqrt(a)
                root_n = (z_target + z_alpha) / rise if rise > 0.0 else math.inf
            return root_n * root_n if math.isfinite(root_n) and root_n > 0.0 else math.inf

        floor, ceiling = self.floor, self.ceiling
        lo: int | None = None  # largest failing size of the bracket
        hi: int | None = None  # smallest passing size of the bracket
        previous: int | None = None
        stalls = 0
        strides = 0  # consecutive steps past the bracket's one end without closing it
        adjacent = False  # the last probe was next to an end of the bracket
        while True:
            width = None if lo is None or hi is None else hi - lo
            candidate = values[n] = evaluate(n)
            reached = candidate.power if unreachable is None else candidate.lower
            if reached >= self.target:
                hi = n if hi is None else min(hi, n)
            else:
                lo = n if lo is None else max(lo, n)
            if hi is not None and (hi <= floor or (lo is not None and hi - lo <= 1)):
                return hi, None if lo is None else gradient(lo, hi)
            if hi is None:
                assert lo is not None
                if lo >= ceiling:
                    if unreachable is None:
                        return ceiling, None
                    unreachable(lo, candidate)
                # Climb by the secant, at least a stride that doubles from the third step on,
                # so a secant that undershoots cannot walk one size at a time; a step landing a
                # size short costs one more evaluation where an overshoot costs two.
                strides += 1
                guess = min(secant(lo, previous), 4.0 * lo + 4.0)
                n, previous = min(ceiling, max(lo + self._stride(strides), math.floor(guess))), n
            elif lo is None:
                if previous is None:
                    # A proposal that passes is checked against its predecessor first.
                    n, previous = hi - 1, n
                    continue
                strides += 1
                guess = secant(hi, previous)
                guess = guess if math.isfinite(guess) else 0.0
                below = max(math.floor(guess), hi // 4)
                n, previous = max(floor, min(hi - self._stride(strides), below)), n
            else:
                if width is not None and 2 * (hi - lo) > width:
                    stalls += 0 if adjacent else 1
                else:
                    stalls = 0
                guess = secant(lo, hi)
                if stalls >= 2 or not math.isfinite(guess):
                    n = lo + (hi - lo) // 2
                else:
                    n = min(hi - 1, max(lo + 1, round(guess)))
                # A probe next to an end is the bracket's closing move when the secant is
                # right, so one at a time is not a stall when it shrinks the bracket by one.
                adjacent = n in (lo + 1, hi - 1) and not adjacent

    @staticmethod
    def _stride(strides: int) -> int:
        return 2 ** max(0, strides - 2)


# Largest analyzed count, in either arm, the closed-form search evaluates. Beyond it scipy's
# binomial quantiles (the window bounds) turn NaN at some rates (a count of 9 * 2**50 at rate
# 0.5), so the search refuses there as undetectable.
_MAX_DENSE_COUNT = 2**50


def _dense_size(
    procedure: ArmPlanningProcedure,
    baseline: Baseline,
    design: PowerDesign,
    floor: int,
    rate: float,
    start: int,
    ceiling: int,
) -> int | None:
    """Smallest assigned treatment size from which the runtime takes the delta-method
    route with certainty (``planning_route`` is ``dense``) at treatment rate ``rate``, or
    ``None`` when no size up to ``ceiling`` does (a rate of exactly one has no
    failures to count). Growing
    arms only raise each expected count against the fixed dense threshold, so the
    classification flips once."""

    def dense(n: int) -> bool:
        n_T, n_C = _analyzed_counts(*_compute_arms(n, design, minimum_per_arm=floor), baseline)
        return (
            planning_route(
                n_C,
                n_T,
                baseline.mean,
                rate,
                tail_alpha=procedure.compiled_tail_alpha,
                mode="auto",
            )
            == "dense"
        )

    hi = min(max(start, floor), ceiling)
    lo = floor - 1
    while not dense(hi):
        if hi == ceiling:
            return None
        lo, hi = hi, min(2 * hi, ceiling)
    while hi - lo > 1:
        mid = lo + (hi - lo) // 2
        if dense(mid):
            hi = mid
        else:
            lo = mid
    return hi


def _binomial_arm_ceiling(design: PowerDesign, floor: int, baseline: Baseline) -> int:
    """Largest assigned treatment size whose analyzed arms both stay within the runtime's
    arm ceiling (beyond it every count pair is refused)."""
    return _analyzed_count_ceiling(design, floor, baseline, FINITE_SAMPLE_MAX_ARM_SIZE)


def _analyzed_count_ceiling(design: PowerDesign, floor: int, baseline: Baseline, limit: int) -> int:
    """Largest assigned treatment size whose analyzed arms both stay within ``limit``."""
    lo, hi = floor, math.ceil(limit / baseline._analyzed_share) + 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        arms = _compute_arms(mid, design, minimum_per_arm=floor)
        if max(_analyzed_counts(*arms, baseline)) <= limit:
            lo = mid
        else:
            hi = mid - 1
    return lo


# The retained-cell count is not monotone in the size (each window's integer edges move
# independently), so a bisection's crossing is not the largest size that fits: the search
# ceiling stays a fraction under it, so `_binomial_plan` never refuses a proposed size. The
# predicate counts the rectangles an evaluation classifies (`_sizing_cells`).
_REPLAY_CEILING_JITTER = 128


def _sizing_cells(key: BinomialDecision, p_c: float, rate: float) -> tuple[int, float | None]:
    """Cells of the larger of the rectangles a size search evaluates at ``key``: the null
    rectangle every plan is checked against, and the one at the supplied effect's treatment
    ``rate``. The rate comes back when its rectangle is the larger."""
    null, alternative = window_cells(key, p_c), window_cells(key, p_c, rate)
    return (alternative, rate) if alternative > null else (null, None)


def _binomial_admitted_ceiling(
    procedure: ArmPlanningProcedure,
    baseline: Baseline,
    design: PowerDesign,
    floor: int,
    upper: int,
) -> int:
    """Largest assigned treatment size at most ``upper`` whose finite-sample decision the
    runtime decides on both arms: from the size where the float margin dominates the tail level,
    that route evaluates no tail, and a count pair is decided, if at all, on the control arm's
    structural certificate alone (`structural_floor`), which no treatment effect moves, so no
    size there can be sized for an effect on that route. A decision the margin dominates even
    at the smallest arms has no such size and is refused. A size search that is dense from some
    size on (`_dense_size`) does not consult this ceiling."""

    def key_at(n: int) -> BinomialDecision:
        n_T, n_C = _analyzed_counts(*_compute_arms(n, design, minimum_per_arm=floor), baseline)
        return _binomial_key(procedure, n_T, n_C)

    def admitted(n: int) -> bool:
        key = key_at(n)
        return not margin_dominates(key) and not refused(key)

    if not admitted(floor):
        _refuse_undecided(
            procedure,
            key_at(floor),
            p_c=baseline.mean,
            scope="smallest",
            allocation=design.allocation,
        )
    if admitted(upper):
        return upper
    lo, hi = floor, upper - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if admitted(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def _binomial_replay_ceiling(
    procedure: ArmPlanningProcedure,
    baseline: Baseline,
    design: PowerDesign,
    floor: int,
    upper: int,
    rate: float,
) -> int:
    """The ceiling of a size search: the assigned treatment size at most ``upper`` whose analyzed
    arms span at most ``PLANNING_CELL_CEILING`` count cells at the null rate and at the supplied
    effect's treatment ``rate``, found by bisection (``upper`` itself when it fits), less
    ``1 / _REPLAY_CEILING_JITTER`` of it. The count of cells is not monotone in the size, so that
    size is not the largest that fits, and sizes above the ceiling may fit too."""

    def within(n: int) -> bool:
        n_T, n_C = _analyzed_counts(*_compute_arms(n, design, minimum_per_arm=floor), baseline)
        cells, _ = _sizing_cells(_binomial_key(procedure, n_T, n_C), baseline.mean, rate)
        return cells <= PLANNING_CELL_CEILING

    if within(upper):
        return upper
    lo, hi = floor, upper - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if within(mid):
            lo = mid
        else:
            hi = mid - 1
    return max(floor, lo - lo // _REPLAY_CEILING_JITTER)


def _sequential_companion(
    looks: _PlannedLooks,
    plan: _ArmPlan,
    schedule: _CountSchedule,
    *,
    design: PowerDesign,
    alpha_seq: float,
    exit_side: Literal["both", "upper"],
    e_value_dual: bool,
) -> tuple[float | None, float | None, MdeUnavailableReason | None]:
    """Sequential companion effect for a supplied-effect answer as
    ``(complier-scale mde_relative, its crossing power, None)``, or ``(None,
    None, reason)`` when none exists at the plan's counts. Only the solver's
    own recognized unavailability outcomes become nulls; anything else
    propagates."""
    decision = cast("RelativeDecisionPolicy", plan.procedure.decision)
    solved = _solve_sequential_mde(
        looks,
        plan,
        schedule,
        target=design.power,
        null_lift=decision.null_lift,
        alternative=decision.alternative,
        alpha_seq=alpha_seq,
        exit_side=exit_side,
        e_value_dual=e_value_dual,
        require_expected=False,
    )
    if isinstance(solved, _MdeRefusal):
        return None, None, solved.reason
    return solved.mde_relative, solved.power, None


def _smallest_admissible_size(
    seed: int, floor: int, ceiling: int, admissible: Callable[[int], bool]
) -> int | None:
    """Smallest size in ``[floor, ceiling]`` that ``admissible`` accepts, searched
    from ``seed``: gallop down from an accepted seed or up from a rejected one,
    then bisect between a rejected and an accepted size. Whatever the predicate,
    the answer is accepted and its predecessor is rejected (or the answer is
    ``floor``); it is the smallest accepted size when acceptance switches once.
    ``None`` when ``ceiling`` itself is rejected."""
    seed = min(max(seed, floor), ceiling)
    step = 1
    if admissible(seed):
        accepted = seed
        while True:
            if accepted == floor:
                return floor
            probe = max(floor, accepted - step)
            if not admissible(probe):
                rejected = probe
                break
            accepted = probe
            step *= 2
    else:
        rejected = seed
        while True:
            if rejected == ceiling:
                return None
            probe = min(ceiling, rejected + step)
            if admissible(probe):
                accepted = probe
                break
            rejected = probe
            step *= 2
    while accepted - rejected > 1:
        mid = rejected + (accepted - rejected) // 2
        if admissible(mid):
            accepted = mid
        else:
            rejected = mid
    return accepted


def _fixed_horizon_size(
    procedure: ArmPlanningProcedure,
    baseline: Baseline,
    design: PowerDesign,
    *,
    theta: float,
    distance: float,
    mean_t: float,
    bounded: bool,
    seed: int,
    clustered: bool,
) -> tuple[int, int] | None:
    """Smallest assigned arm pair whose planned power at the supplied effect
    reaches the target and, where the runtime decides the plan with its
    log-scale delta-method contrast, whose planned arms that contrast's guard
    admits at the treatment mean ``mean_t``; ``None`` beyond float64 sizes. A
    candidate is planned as ``achieved_power`` plans it: the allocation's
    control size, analyzed counts ``assigned * _analyzed_share`` (triggering
    follows recruitment) and, clustered, the conservative cluster reference.
    Power and the guard both improve as either arm grows, and the control size
    never shrinks with the treatment size, so acceptance switches once."""
    floor = _assigned_minimum_per_arm(procedure, baseline)
    trigger = baseline._analyzed_share

    def admissible(assigned_t: int) -> bool:
        assigned_t, assigned_c = _compute_arms(assigned_t, design, minimum_per_arm=floor)
        dof = None
        if clustered:
            dof = _cluster_dof(assigned_t, assigned_c, baseline, enforce_floor=False)
            assert dof is not None
            # Candidates without a t reference lie outside the search domain.
            if dof <= 0.0:
                return False
        plan = _ArmPlan(
            procedure, baseline, assigned_t * trigger, assigned_c * trigger, dof, bounded
        )
        return plan.power(distance, theta) >= design.power and plan.passes_log_guard(mean_t)

    # The control arm, n_T (1 - a) / a, stays within float64 up to this size.
    ceiling = math.floor(_FLOAT_MAX * min(design.allocation, 1.0 - design.allocation))
    n_t = _smallest_admissible_size(seed, floor, ceiling, admissible)
    if n_t is None:
        return None
    return _compute_arms(n_t, design, minimum_per_arm=floor)


# Solvers


def default_procedure(baseline: Baseline) -> ArmPlanningProcedure:
    """Choose the ordinary procedure implied by a baseline's declared metric."""
    return ArmPlanningProcedure.standard(
        baseline.metric_type,
        clustered=baseline.cluster_icc > 0.0 or baseline.avg_cluster_size > 1.0,
    )


def required_sample_size(  # noqa: PLR0915
    relative_lift: float,
    baseline: Baseline,
    procedure: ArmPlanningProcedure | None = None,
    design: PowerDesign | None = None,
    *,
    planned_looks: int | None = None,
) -> PowerResult:
    """Compute the sample size needed to detect *relative_lift* with the
    given *baseline* assumptions and *design* parameters.

    ``n_per_arm`` is the treatment-arm size after ceiling to whole units;
    ``power`` is the actual (slightly >= target) power at that integer size.
    A fixed-horizon closed-form plan returns the smallest assigned treatment
    size whose power, evaluated as ``achieved_power`` evaluates it, reaches
    the target. Where the runtime estimates the lift with its log-scale
    delta-method contrast (unclustered, randomized, unabsorbed and not routed
    by counts, which includes every quantile metric), that size must also
    keep the planned combined log-scale standard error below 0.5, the level
    at which the runtime refuses the estimate (``delta_method_unreliable``),
    so a high-variance baseline at a large lift can size above the power
    target. One unit fewer either falls short of the target or fails that
    guard. A quantile plan whose size the guard sets warns with
    ``power.quantile_size_at_delta_method_limit``: the projected standard
    error can understate the readout's own at small sizes, so many readouts
    at that size can still refuse. A quantile target reached only at sizes the
    guard refuses is refused with
    ``power.quantile_size_search_delta_method_unreliable``.
    A runtime-binomial plan sizes from its computed enclosure: a size reaches the target
    when the enclosure's lower end does, and the result states the point when the enclosure
    resolves to ``1e-6`` or that lower end otherwise (``power_basis="lower_bound"``), with
    both ends in ``power_lower``/``power_upper``; every claim is conditional on the deployed
    SciPy/Boost special-function error model, not a cross-build proof. A size the enclosure
    straddles is never returned, so a wide enclosure sizes conservatively rather than short.
    ``mde_relative`` is the companion minimum detectable effect at that size,
    ``None`` with ``mde_unavailable_reason`` when none exists at ``design.power``;
    a target at or below the null's own rejection probability is still sized,
    and its companion is ``at_or_below_null_power``.

    ``GaussianScoreMixture`` computes the always-valid Gaussian-model
    planning approximation of the runtime's ``asymptotic_mean`` boundary
    family; equal-look batches default to 14 looks. The planned boundary is
    evaluated on the information clock of each look's resolved counts, so
    on unequal arm counts it can differ at an intermediate look from the
    runtime's count-clock boundary. Its crossing enclosures do not certify
    power for Beta/NIG/NIW runtime likelihood evidence. Registered runtime
    policies are refused.

    A sequential procedure with a ``trigger_rate < 1`` baseline is refused
    with ``sequential.route.unsupported``. Size a triggered experiment at a
    fixed horizon, where ``PowerResult.n_triggered_total`` reports its
    analyzed units and ``n_total`` its assigned units.

    A *relative_lift* exactly at the null boundary raises ``ValueError``
    instead of returning a degenerate sentinel: no finite sample size
    reaches above-alpha power at zero distance. A one-sided design whose
    *relative_lift* lies on the wrong side of the null boundary is
    refused too - the closed form squares the distance, so it would
    otherwise size for the reflected effect at ~alpha power.

    For a cluster-randomized design, set ``baseline.cluster_icc`` and
    ``baseline.avg_cluster_size``: the design effect inflates
    ``effective_var``, so the solved ``n_total`` is already
    cluster-corrected, and ``n_clusters_per_arm``/``n_clusters_total``
    report the clusters to recruit. Triggered designs also require
    ``baseline.cluster_participation``: contributing analyzed pilot clusters
    divided by recruited pilot clusters. ``workflows.planning_baseline`` derives
    it from the source; manual baselines use those pilot counts.
    Omitting clustering is anticonservative by the design effect -- at ICC
    0.05 and 50 units per cluster it under-sizes by 3.45x.

    A supplied ``planned_looks`` must be a positive integer, validated even
    when ``inference`` is fixed.
    """
    procedure = default_procedure(baseline) if procedure is None else procedure
    procedure, baseline = _prepare_solver(procedure, baseline, solver="required_sample_size")
    decision = cast("RelativeDecisionPolicy", procedure.decision)
    if design is None:
        design = PowerDesign()
    else:
        design = PowerDesign.model_validate(design)
    looks = _planned_looks(procedure, planned_looks)
    bounded = _bounded_preflight(procedure, baseline, null_lift=decision.null_lift)
    theta, distance = _supplied_effect(procedure, baseline, relative_lift, bounded=bounded)

    alternative = decision.alternative
    if alternative == "greater" and distance < 0.0:
        _raise(
            "power.relative_lift_lies", relative_lift=relative_lift, null_lift=decision.null_lift
        )
    if alternative == "less" and distance > 0.0:
        _raise(
            "power.relative_lift_lies_above_null",
            relative_lift=relative_lift,
            null_lift=decision.null_lift,
        )
    alpha_seq, exit_side, e_value_dual = _sequential_side(procedure)
    theta_dir = _sequential_drift(procedure, distance)

    clustered = baseline.avg_cluster_size > 1.0 and looks is None
    binomial = _runtime_binomial(procedure)
    model: _BinomialPlan | None = None
    binomial_power: BinomialPower | None = None
    searched_assigned = False
    # Set when the readout's log-scale guard, not power, sets a quantile size.
    guard_set = False
    mean_t = baseline.mean * (1.0 + relative_lift * baseline.compliance)
    if distance == 0.0:
        _raise(
            "power.size_design_relative",
            relative_lift=relative_lift,
            null_lift=decision.null_lift,
        )
    elif isinstance(baseline, QuantileBaseline):
        # A QuantileBaseline's per-arm variance depends on the arm's analyzed count, so search
        # ASSIGNED sizes instead of taking the closed-form step below. Quantile metrics refuse
        # clustering and sequential inference upstream (arm_planning_support): looks is None and
        # clustered false.
        n_T, n_C, guard_set = _quantile_size_search(
            procedure,
            baseline,
            design,
            theta=theta,
            distance=distance,
            mean_t=mean_t,
            bounded=bounded,
        )
        searched_assigned = True
    else:
        # Normal seed: the per-unit H1 variance coefficient at the allocation
        # fractions times the dimensionless quantile sum, over the squared distance,
        # in log space. Rounding, clusters, triggering, the runtime's log-scale
        # guard and the sequential search refine it.
        z_sum = abs(_mde_theta(1.0, design, procedure))
        if z_sum == 0.0:
            n_total_float = 0.0
        else:
            if binomial:
                # The binomial seed takes the Bernoulli variance of the two rates, not the
                # baseline's manual variance; the search that follows verifies the size.
                log_se_sq = _bernoulli_log_se_sq(design.allocation, baseline.mean, mean_t)
            else:
                log_se_sq = _arm_log_se_sq(
                    design.allocation,
                    1.0 - design.allocation,
                    baseline,
                    theta=theta,
                    bounded=bounded,
                )
            log_n_total = log_se_sq + 2.0 * math.log(z_sum) - 2.0 * math.log(abs(distance))
            if log_n_total >= _LOG_FLOAT_MAX:
                _raise(
                    "power.sample_size_detecting",
                    relative_lift=relative_lift,
                    null_lift=decision.null_lift,
                )
            n_total_float = math.exp(log_n_total)
        n_T = max(_minimum_per_arm(procedure), math.ceil(n_total_float * design.allocation))
        n_T, n_C = _compute_arms(n_T, design, minimum_per_arm=_minimum_per_arm(procedure))

        if binomial:
            # The Normal seed proposes; the runtime binomial decision decides,
            # searching assigned sizes whose analyzed counts it integrates.
            n_T, n_C, model, binomial_power = _binomial_size(
                procedure,
                baseline,
                design,
                theta=theta,
                distance=distance,
                bounded=bounded,
                proposal=math.ceil(n_T / baseline._analyzed_share),
                relative_lift=relative_lift,
                null_lift=decision.null_lift,
                cache={},
            )
        elif looks is not None:
            # The search classifies ASSIGNED final treatment sizes, resolved
            # with the same assigned minimum as every look's counts.
            n_T, n_C = _compute_arms(
                _sequential_size(
                    looks,
                    procedure,
                    baseline,
                    design,
                    theta=theta,
                    delta=theta_dir,
                    seed=n_T,
                    bounded=bounded,
                ),
                design,
                minimum_per_arm=_assigned_minimum_per_arm(procedure, baseline),
            )
            searched_assigned = True
        else:
            # Search ASSIGNED treatment units. Triggering is applied after
            # recruitment, so the analyzed SE, the guard and any cluster
            # reference are reconstructed from the same assigned pair.
            sized = _fixed_horizon_size(
                procedure,
                baseline,
                design,
                theta=theta,
                distance=distance,
                mean_t=mean_t,
                bounded=bounded,
                seed=math.ceil(n_T / baseline._analyzed_share),
                clustered=clustered,
            )
            if sized is None:
                _raise(
                    "power.sample_size_detecting",
                    relative_lift=relative_lift,
                    null_lift=decision.null_lift,
                )
            n_T, n_C = sized
            searched_assigned = True
    # Re-compute power and MDE at the actual integer n.
    if searched_assigned:
        # The fixed-horizon and sequential searches already chose assigned
        # units; do not ceil a second, independently rounded analyzed pair.
        assigned_T, assigned_C = n_T, n_C
        analyzed_T = assigned_T * baseline._analyzed_share
        analyzed_C = assigned_C * baseline._analyzed_share
    elif model is not None:
        # The binomial search already chose assigned units; report the
        # analyzed counts its power was integrated at.
        assigned_T, assigned_C = n_T, n_C
        n_T, n_C = _analyzed_counts(assigned_T, assigned_C, baseline)
        analyzed_T, analyzed_C = n_T, n_C
    else:
        assigned_T = math.ceil(n_T / baseline._analyzed_share)
        assigned_C = math.ceil(n_C / baseline._analyzed_share)
        analyzed_T, analyzed_C = n_T, n_C
    cluster_dof = _cluster_dof(assigned_T, assigned_C, baseline) if clustered else None
    plan = _ArmPlan(procedure, baseline, analyzed_T, analyzed_C, cluster_dof, bounded)

    # Achieved power and companion MDE at this n, for the SUPPLIED effect;
    # the MDE is on the complier scale.
    if looks is not None:
        schedule = _count_schedule(looks, assigned_T, design, procedure, baseline)
        power, expected_t = _resolved_estimates(
            _sequential_point(looks, plan, schedule, theta=theta, delta=theta_dir)
        )
        mde_relative, _, mde_unavailable_reason = _sequential_companion(
            looks,
            plan,
            schedule,
            design=design,
            alpha_seq=alpha_seq,
            exit_side=exit_side,
            e_value_dual=e_value_dual,
        )
    else:
        if binomial_power is not None:
            power = binomial_power.published
        else:
            power = plan.power(distance, theta)
        expected_t = None
        mde_relative, mde_unavailable_reason = _companion_mde(plan, design, decision, model)

    triggered = baseline.trigger_rate < 1.0
    n_total = assigned_T + assigned_C
    k_per_arm, k_total = _cluster_counts(assigned_T, assigned_C, baseline)
    planned_metric_name, planned_quantile = _planned_quantile_fields(baseline)
    basis, power_lower, power_upper = _enclosure_fields(binomial_power)
    if guard_set:
        warn(
            _QUANTILE_SIZE_AT_GUARD,
            skip_file_prefixes=PACKAGE_FRAMES,
            context={
                "n_per_arm": assigned_T,
                "log_se": plan.runtime_log_se(mean_t),
                "log_se_limit": LOG_DELTA_METHOD_MAX_SE,
            },
        )
    return PowerResult(
        n_per_arm=assigned_T,
        n_total=n_total,
        power=min(power, 1.0),
        power_basis=basis,
        power_lower=power_lower,
        power_upper=power_upper,
        mde_relative=mde_relative,
        mde_unavailable_reason=mde_unavailable_reason,
        effective_var=baseline.effective_var,
        n_clusters_per_arm=k_per_arm,
        n_clusters_total=k_total,
        n_triggered_per_arm=(round(analyzed_T) if searched_assigned else n_T)
        if triggered
        else None,
        n_triggered_total=(round(analyzed_T + analyzed_C) if searched_assigned else (n_T + n_C))
        if triggered
        else None,
        expected_n_total=_expected_n_total(expected_t, n_total),
        inference_to_declare=(
            _inference_to_declare(n_total, baseline)
            if isinstance(procedure.inference, GaussianScoreMixture)
            else None
        ),
        planned_metric_name=planned_metric_name,
        planned_quantile=planned_quantile,
    )


def achieved_power(
    n_per_arm: int,
    relative_lift: float,
    baseline: Baseline,
    procedure: ArmPlanningProcedure | None = None,
    design: PowerDesign | None = None,
    *,
    planned_looks: int | None = None,
) -> PowerResult:
    """Compute achieved power at a fixed arm size under a planning procedure.

    ``power`` describes the supplied ``relative_lift``. A runtime-binomial plan sums
    the hybrid rejection decision over the count law and states its computed point
    when the enclosure's absolute numerical error is at most ``1e-6``, otherwise the
    enclosure's lower end (``power_basis="lower_bound"``); ``power_lower`` and
    ``power_upper`` carry the enclosure either way. A closed-form plan reports its model
    power, with treatment variance evaluated at the alternative, even at a size whose
    planned log-scale standard error the runtime's delta-method estimate refuses.
    ``mde_relative`` is the minimum detectable effect at the same size and target under
    the same model, as ``minimum_detectable_effect`` finds it; when none exists there
    (including ``delta_method_unreliable`` and ``at_or_below_null_power``) it is ``None``
    with ``mde_unavailable_reason`` set, and the supplied-effect answer stands.
    A binomial plan whose decision the runtime refuses in full (an arm above
    its ceiling, a nuisance budget below the endpoint solver's floor, a tail
    level its float margin dominates) decides no count pair and is refused
    with a ``power.binomial_*`` code, not given a power; under a dominating
    margin only a count pair whose control count alone rejects a shifted null
    is decided, and a plan whose control window holds any other is refused too.
    The look schedule resolves as in ``required_sample_size``.
    """
    procedure = default_procedure(baseline) if procedure is None else procedure
    return _achieved_power(
        n_per_arm, relative_lift, baseline, procedure, design, planned_looks, cache={}
    )


def planned_enclosure(
    n_per_arm: int,
    relative_lift: float,
    baseline: Baseline,
    procedure: ArmPlanningProcedure,
    design: PowerDesign | None = None,
) -> BinomialPower:
    """Diagnostic rejection-mass enclosure, including materially unresolved integrals.

    Unlike ``achieved_power``, this does not admit or publish a point probability.
    Calibration may retain ``power`` with its bounds even when ``reported`` refuses.
    """
    procedure = default_procedure(baseline) if procedure is None else procedure
    procedure, baseline = _prepare_solver(procedure, baseline, solver="planned_enclosure")
    decision = cast("RelativeDecisionPolicy", procedure.decision)
    design = PowerDesign() if design is None else PowerDesign.model_validate(design)
    bounded = _bounded_preflight(procedure, baseline, null_lift=decision.null_lift)
    n_per_arm = _validate_per_arm_floor(n_per_arm, procedure, baseline)
    theta, distance = _supplied_effect(procedure, baseline, relative_lift, bounded=bounded)
    if not _runtime_binomial(procedure):
        _raise("power.binomial_enclosure_requires_counts", metric_type=procedure.metric.metric_type)
    assigned = _compute_arms(
        n_per_arm, design, minimum_per_arm=_assigned_minimum_per_arm(procedure, baseline)
    )
    n_t, n_c = _analyzed_counts(*assigned, baseline)
    arm = _ArmPlan(procedure, baseline, n_t, n_c, None, bounded)
    return _binomial_plan(procedure, baseline, arm, {}).supplied(theta, distance)


def _achieved_power(
    n_per_arm: int,
    relative_lift: float,
    baseline: Baseline,
    procedure: ArmPlanningProcedure,
    design: PowerDesign | None,
    planned_looks: int | None,
    *,
    cache: _GeometryCache,
) -> PowerResult:
    procedure, baseline = _prepare_solver(procedure, baseline, solver="achieved_power")
    decision = cast("RelativeDecisionPolicy", procedure.decision)
    if design is None:
        design = PowerDesign()
    else:
        design = PowerDesign.model_validate(design)
    looks = _planned_looks(procedure, planned_looks)
    bounded = _bounded_preflight(procedure, baseline, null_lift=decision.null_lift)
    n_per_arm = _validate_per_arm_floor(n_per_arm, procedure, baseline)
    theta, distance = _supplied_effect(procedure, baseline, relative_lift, bounded=bounded)
    n_T, n_C = _compute_arms(
        n_per_arm, design, minimum_per_arm=_assigned_minimum_per_arm(procedure, baseline)
    )
    analyzed_T = n_T * baseline._analyzed_share
    analyzed_C = n_C * baseline._analyzed_share
    alpha_seq, exit_side, e_value_dual = _sequential_side(procedure)
    theta_dir = _sequential_drift(procedure, distance)

    runtime_binomial = _runtime_binomial(procedure)
    if runtime_binomial:
        analyzed_T, analyzed_C = _analyzed_counts(n_T, n_C, baseline)
    clustered = baseline.avg_cluster_size > 1.0 and looks is None
    cluster_dof = _cluster_dof(n_T, n_C, baseline) if clustered else None
    plan = _ArmPlan(procedure, baseline, analyzed_T, analyzed_C, cluster_dof, bounded)
    model: _BinomialPlan | None = (
        _binomial_plan(procedure, baseline, plan, cache) if runtime_binomial else None
    )
    enclosure: BinomialPower | None = None
    if looks is not None:
        schedule = _count_schedule(looks, n_T, design, procedure, baseline)
        power, expected_t = _resolved_estimates(
            _sequential_point(looks, plan, schedule, theta=theta, delta=theta_dir)
        )
        mde_relative, _, mde_unavailable_reason = _sequential_companion(
            looks,
            plan,
            schedule,
            design=design,
            alpha_seq=alpha_seq,
            exit_side=exit_side,
            e_value_dual=e_value_dual,
        )
    else:
        if model is not None:
            enclosure = model.supplied(theta, distance)
            power = enclosure.published
        else:
            power = plan.power(distance, theta)
        expected_t = None
        mde_relative, mde_unavailable_reason = _companion_mde(plan, design, decision, model)

    triggered = baseline.trigger_rate < 1.0
    k_per_arm, k_total = _cluster_counts(n_T, n_C, baseline)
    n_total = n_T + n_C
    planned_metric_name, planned_quantile = _planned_quantile_fields(baseline)
    basis, power_lower, power_upper = _enclosure_fields(enclosure)
    return PowerResult(
        n_per_arm=n_T,
        n_total=n_total,
        power=min(power, 1.0),
        power_basis=basis,
        power_lower=power_lower,
        power_upper=power_upper,
        mde_relative=mde_relative,
        mde_unavailable_reason=mde_unavailable_reason,
        effective_var=baseline.effective_var,
        n_clusters_per_arm=k_per_arm,
        n_clusters_total=k_total,
        n_triggered_per_arm=round(analyzed_T) if triggered else None,
        n_triggered_total=round(analyzed_T + analyzed_C) if triggered else None,
        expected_n_total=_expected_n_total(expected_t, n_total),
        inference_to_declare=(
            _inference_to_declare(n_total, baseline)
            if isinstance(procedure.inference, GaussianScoreMixture)
            else None
        ),
        planned_metric_name=planned_metric_name,
        planned_quantile=planned_quantile,
    )


def minimum_detectable_effect(
    n_per_arm: int,
    baseline: Baseline,
    procedure: ArmPlanningProcedure | None = None,
    design: PowerDesign | None = None,
    *,
    planned_looks: int | None = None,
) -> PowerResult:
    """Compute the minimum detectable relative effect at a fixed arm size.

    The returned effect reaches ``design.power`` under the model named by
    ``power_basis``; ``power`` is the evaluated power at its implied absolute
    alternative, not the target substituted for it.

    Fixed-horizon binomial searches locate the earliest detectable region within
    ``1e-8 + 1e-8 * abs(mde_relative)`` in relative effect. Interval upper bounds,
    not monotonicity assumptions, exclude earlier regions, and an effect is detected when
    the lower end of its computed enclosure reaches the target; the result states the
    enumerated point when that enclosure resolves to ``1e-6`` and the lower end otherwise
    (``power_basis="lower_bound"``, both ends in ``power_lower``/``power_upper``),
    conditional on the deployed SciPy/Boost special-function error model, not a cross-build
    floating-point proof. A band whose evaluated ends fall short with resolved enclosures
    refuses with ``numerical_resolution``. A band the evaluation budgets leave straddling the
    target (both evaluated ends at any width, or either end once the band is at tolerance
    width) is passed over and the search continues, so the returned effect certifies its
    target but may lie above an effect a fuller evaluation would certify. Closed-form power is the delta-method
    model's own value. Where the runtime estimates the lift with its log-scale delta-method
    contrast (see ``required_sample_size``), the answer is the smallest effect that both reaches
    the target and keeps the planned combined log-scale standard error below 0.5, where the
    runtime refuses the estimate; its ``power`` can then exceed the target. When no effect
    does, the request refuses with ``delta_method_unreliable``. A target excluded throughout the
    admissible domain is ``unattainable``;
    one with no representable answer is ``unrepresentable``. Refusals carry a
    ``power.minimum_detectable_effect.*`` code. The look schedule resolves as in
    ``required_sample_size``. For fixed-horizon inference, a target at or below the null's own
    crossing probability is also refused: zero distance already qualifies, so no strictly
    nonzero minimum detectable effect exists.
    """
    return _minimum_detectable_effect(
        n_per_arm,
        baseline,
        default_procedure(baseline) if procedure is None else procedure,
        design,
        planned_looks,
        cache={},
    )


def _minimum_detectable_effect(
    n_per_arm: int,
    baseline: Baseline,
    procedure: ArmPlanningProcedure,
    design: PowerDesign | None,
    planned_looks: int | None,
    *,
    cache: _GeometryCache,
) -> PowerResult:
    procedure, baseline = _prepare_solver(procedure, baseline, solver="minimum_detectable_effect")
    decision = cast("RelativeDecisionPolicy", procedure.decision)
    if design is None:
        design = PowerDesign()
    else:
        design = PowerDesign.model_validate(design)
    looks = _planned_looks(procedure, planned_looks)
    bounded = _bounded_preflight(procedure, baseline, null_lift=decision.null_lift)
    n_per_arm = _validate_per_arm_floor(n_per_arm, procedure, baseline)
    n_T, n_C = _compute_arms(
        n_per_arm, design, minimum_per_arm=_assigned_minimum_per_arm(procedure, baseline)
    )
    analyzed_T = n_T * baseline._analyzed_share
    analyzed_C = n_C * baseline._analyzed_share
    runtime_binomial = _runtime_binomial(procedure)
    if runtime_binomial:
        analyzed_T, analyzed_C = _analyzed_counts(n_T, n_C, baseline)
    clustered = baseline.avg_cluster_size > 1.0 and looks is None
    cluster_dof = _cluster_dof(n_T, n_C, baseline) if clustered else None
    plan = _ArmPlan(procedure, baseline, analyzed_T, analyzed_C, cluster_dof, bounded)
    model: _BinomialPlan | None = (
        _binomial_plan(procedure, baseline, plan, cache) if runtime_binomial else None
    )
    enclosure: BinomialPower | None = None

    if looks is not None:
        alpha_seq, exit_side, e_value_dual = _sequential_side(procedure)
        sequential = _solve_sequential_mde(
            looks,
            plan,
            _count_schedule(looks, n_T, design, procedure, baseline),
            target=design.power,
            null_lift=decision.null_lift,
            alternative=decision.alternative,
            alpha_seq=alpha_seq,
            exit_side=exit_side,
            e_value_dual=e_value_dual,
        )
        if isinstance(sequential, _MdeRefusal):
            refuse(sequential.spec, **sequential.context)
        mde_relative, power = sequential.mde_relative, sequential.power
        # The answer's own enclosure carries expected enrollment at its
        # alternative's variances.
        expected_t = sequential.enclosure.expected_fraction
    else:
        solved = _fixed_mde(plan, model, target=design.power, decision=decision)
        if isinstance(solved, _MdeRefusal):
            refuse(solved.spec, **solved.context)
        mde_relative, power = solved
        if model is not None:
            # The answer's own alternative decides how its power was planned.
            answer = _MdeSearch.build(
                plan,
                target=design.power,
                null_lift=decision.null_lift,
                alternative=decision.alternative,
            ).candidate(mde_relative)
            assert answer is not None
            enclosure = model.evaluate(answer[1], answer[0])
        expected_t = None

    triggered = baseline.trigger_rate < 1.0
    k_per_arm, k_total = _cluster_counts(n_T, n_C, baseline)
    n_total = n_T + n_C
    planned_metric_name, planned_quantile = _planned_quantile_fields(baseline)
    basis, power_lower, power_upper = _enclosure_fields(enclosure)
    return PowerResult(
        n_per_arm=n_T,
        n_total=n_total,
        power=min(power, 1.0),
        power_basis=basis,
        power_lower=power_lower,
        power_upper=power_upper,
        mde_relative=mde_relative,
        effective_var=baseline.effective_var,
        n_clusters_per_arm=k_per_arm,
        n_clusters_total=k_total,
        n_triggered_per_arm=round(analyzed_T) if triggered else None,
        n_triggered_total=round(analyzed_T + analyzed_C) if triggered else None,
        expected_n_total=_expected_n_total(expected_t, n_total),
        inference_to_declare=(
            _inference_to_declare(n_total, baseline)
            if isinstance(procedure.inference, GaussianScoreMixture)
            else None
        ),
        planned_metric_name=planned_metric_name,
        planned_quantile=planned_quantile,
    )


@dataclass(frozen=True, slots=True)
class _GridQuery:
    """One scalar solve of a power grid: power for ``relative_lift``, or the
    minimum detectable effect when it is ``None``."""

    n_per_arm: int
    relative_lift: float | None
    procedure: ArmPlanningProcedure
    design: PowerDesign


def _solve_together(
    queries: Sequence[_GridQuery], *, baseline: Baseline, planned_looks: int | None
) -> list[PowerResult]:
    """Solve ``queries`` in order, each exactly as its public solver would,
    reusing one runtime-binomial rejection geometry (and its solved companion
    effects) across every query with the same size and procedure."""
    cache: _GeometryCache = {}
    return [
        _achieved_power(
            query.n_per_arm,
            query.relative_lift,
            baseline,
            query.procedure,
            query.design,
            planned_looks,
            cache=cache,
        )
        if query.relative_lift is not None
        else _minimum_detectable_effect(
            query.n_per_arm, baseline, query.procedure, query.design, planned_looks, cache=cache
        )
        for query in queries
    ]


# Cochran's Q (increment.estimation.meta.cochran_q) tests whether K
# segments' effects are equal; see each solver below for its exact/approximate power formula.


def _fixed_q_noncentrality(theta: np.ndarray, var: np.ndarray) -> float:
    """Cochran's Q noncentrality ``sum_k w_k (theta_k - theta_bar_w)^2`` with ``w = 1/var``.

    Computed relative to the minimum-variance segment (the anchor) using
    ``r_k = s_min / s_k``, so no absolute centre and no raw reciprocal weight
    is formed. Returns ``inf`` when a difference or standardized residual
    overflows float64, i.e. when the noncentrality exceeds float64 range.
    """
    s = np.sqrt(var)
    anchor = int(np.argmin(var))
    with np.errstate(over="ignore", invalid="ignore"):
        d = theta - theta[anchor]
        r = s[anchor] / s
        big_w = math.fsum(r * r)
        centre = math.fsum((d * r) * (r / big_w))
        z = (d - centre) / s
        if not (np.isfinite(d).all() and np.isfinite(z).all()):
            return math.inf
        h = math.hypot(*z)
        return h * h


def joint_q_power_fixed(
    theta: Sequence[float] | np.ndarray,
    var: Sequence[float] | np.ndarray,
    alpha: float = 0.05,
) -> float:
    """Exact power of Cochran's Q to detect FIXED, named per-segment deviations.

    Parameters
    ----------
    theta : array-like of float
        Each segment's true log-scale effect (or any per-segment quantity
        Q is computed over). Only relative differences matter: adding a
        common shift to every ``theta_k`` does not change the result when
        the shifted values are exact in float64.
    var : array-like of float
        Each segment's sampling variance, same length and order as ``theta``.
    alpha : float
        Significance level for Cochran's Q test (default 0.05).

    Returns
    -------
    float
        Power = P(Q > chi2_crit(K-1, alpha)) under the noncentral chi2(K-1,
        lambda) distribution Q follows exactly at these ``theta``/``var``.

    Fixed-horizon only; sequential planning for segment contrasts is not
    yet supported.

    Verified against a 100k-rep simulation at a 5-segment unequal-share
    fixture: predicted 0.0533 vs. empirical 0.0543 (see
    ``tests/power/test_core.py``).
    """
    theta_arr = np.asarray(theta, dtype=float)
    var_arr = np.asarray(var, dtype=float)
    k = _validate_joint_q_inputs(theta_arr, var_arr, alpha)

    lam = _fixed_q_noncentrality(theta_arr, var_arr)
    from scipy.stats import chi2 as _chi2
    from scipy.stats import ncx2 as _ncx2

    crit = _chi2.isf(alpha, k - 1)
    # Once sqrt(lam) >= sqrt(crit) + 40, P(Q <= crit) <= Phi(-40) underflows, so power is
    # exactly 1.0. scipy's ncx2.sf returns NaN for very large lam, so this shortcut is required.
    if not math.isfinite(lam) or math.sqrt(lam) >= math.sqrt(crit) + 40.0:
        return 1.0
    return float(_ncx2.sf(crit, k - 1, lam))


def joint_q_power_random(
    tau_b: float,
    var: Sequence[float] | np.ndarray,
    alpha: float = 0.05,
) -> float:
    """Power of Cochran's Q under a random-effects model of segment spread.

    Segment effects are modelled as ``theta_k ~ iid N(mu, tau_b^2)``: the
    design-time question "if segments typically differ by about
    ``tau_b``, what's my power to detect that?", vs.
    ``joint_q_power_fixed``'s "if they differ by exactly these amounts".

    Parameters
    ----------
    tau_b : float
        Standard deviation of segment effects around their common mean
        (same scale as ``joint_q_power_fixed``'s ``theta``).
    var : array-like of float
        Each segment's sampling variance.
    alpha : float
        Significance level for Cochran's Q test (default 0.05).

    Returns
    -------
    float
        Power estimate. Exact when every ``var`` entry is equal: Q is
        then a scaled central chi-square, ``Q ~ (1 + tau_b^2/v) *
        chi2(K-1)`` (verified against a 100k-rep simulation: 0.1078
        exact vs. 0.1099 empirical at K=5, v=1.0, tau_b=0.5).

        Approximate for unequal ``var``: Q's true distribution is a
        generalised (Satterthwaite-type) weighted sum of independent
        central chi2(1) variables, not a noncentral chi-square exactly.
        This returns a mean-matched noncentral-chi2(K-1, E[lambda])
        approximation, ``E[lambda] = tau_b^2 * (sum(w) - sum(w^2)/sum(w))``
        (the same building block as ``cochran_q``'s DerSimonian-Laird
        denominator). Measured against 60k-rep simulation across 7
        configurations (K=5-10, per-segment variance ratios 1x-50x):
        relative error within +/-4% up to an 8x ratio, growing to +12.8%
        at a 50x ratio - treat as an approximation, not a calibrated
        design tool, when segment variances are wildly unequal.

    Fixed-horizon only; sequential planning for segment contrasts is not
    yet supported.
    """
    var_arr = np.asarray(var, dtype=float)
    k = _validate_joint_q_inputs(np.zeros_like(var_arr), var_arr, alpha)
    _require_finite("tau_b", tau_b)
    if tau_b < 0:
        _raise("power.tau_b", tau_b=tau_b)

    from scipy.stats import chi2 as _chi2
    from scipy.stats import ncx2 as _ncx2

    crit = _chi2.isf(alpha, k - 1)
    if np.ptp(var_arr) < 1e-12 * var_arr.max():
        # Equal variances -> exact scaled-central-chi2 closed form.
        v0 = float(var_arr[0])
        scale = 1.0 + tau_b**2 / v0
        return float(_chi2.sf(crit / scale, k - 1))

    w = 1.0 / var_arr
    lam = float(tau_b**2 * (w.sum() - (w**2).sum() / w.sum()))
    return float(_ncx2.sf(crit, k - 1, lam))


def _validate_joint_q_inputs(theta: np.ndarray, var: np.ndarray, alpha: float) -> int:
    if theta.ndim != 1 or var.ndim != 1:
        _raise("power.theta_var_one", theta_shape=theta.shape, var_shape=var.shape)
    if theta.shape != var.shape:
        _raise("power.theta_var_same", theta_shape=theta.shape, var_shape=var.shape)
    k = theta.shape[0]
    if k < 2:
        _raise("power.need_least_segments", k=k)
    if not np.all(np.isfinite(var)) or np.any(var <= 0):
        _raise("estimation.meta.var_finite_strictly")
    if not np.all(np.isfinite(theta)):
        _raise("power.theta_contains_non")
    if not 0.0 < alpha < 1.0:
        _raise("estimation.diagnostics.alpha", alpha=alpha)
    return k
