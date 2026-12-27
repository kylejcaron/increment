"""Plan two-segment lift contrasts with the baseline-only variance model.

For each segment, the planning variance is ``v / m^2 * (1/n_T + 1/n_C)``
using that segment's baseline in both arms. This is a documented approximation
that is distinct from the arm solvers' variance evaluated at each alternative.
Quantile metrics are refused because quantile readouts have no segments.
"""

from __future__ import annotations

import math
import struct
import sys
from collections.abc import Callable
from fractions import Fraction
from typing import cast

from increment._finite_sample_refusals import refuse_finite_sample_metric_type
from increment.compatibility import Unsupported, refuse_unsupported
from increment.decision import FixedInference
from increment.errors import CodedError, InvalidRequestError, RefusalSpec, raiser, refusals, refuse
from increment.estimation._readout_refusals import (
    READOUT_REFUSALS,
    SEGMENT_CONTRAST_REFERENCE_FIXED_HORIZON,
    refuse_percentile_winsorization,
)
from increment.estimation.arm_contract import (
    ArmPlanningProcedure,
    RelativeDecisionPolicy,
    arm_percentile_winsor_refused,
    arm_planning_support,
)
from increment.estimation.conversion_route import (
    dense_min_count,
    finite_sample_blocker,
    refuse_finite_sample_unavailable,
)
from increment.power._shared import (
    POWER_SOLVERS_RELATIVE,
    derive_axes_from_baseline,
)
from increment.power._shared import (
    cluster_counts as _cluster_counts,
)
from increment.power._shared import (
    compute_arms as _compute_arms,
)
from increment.power._shared import (
    mde_theta as _mde_theta,
)
from increment.power._shared import (
    power_at as _power_at,
)
from increment.power._shared import (
    validate_relative_lift as _validate_relative_lift,
)
from increment.power.core import (
    _MDE_DESIGN_SEARCH_MINIMUM,
    Baseline,
    MdeUnavailableReason,
    PowerDesign,
    PowerResult,
    QuantileBaseline,
    _as_count,
    _bounded_preflight,
    _distance_from_null,
    _is_bounded_metric,
    _refuse_cuped_linear_planning,
    _refuse_non_integer_n_per_arm,
    _refuse_rate_above_one,
    _runtime_count_routed,
    _smallest_admissible_size,
    _written_rate,
)

_PAIRWISE_N_PER_ARM_TOO_SMALL = RefusalSpec(
    "power.segment_pairwise_achieved_n_per_arm_too_small",
    InvalidRequestError,
    template=(
        "n_per_arm={n_per_arm} is too small to split segments A (q={q_a}) and B "
        "(q={q_b}) into 2-arm designs ({exc}); increase n_per_arm or the "
        "smaller segment's share"
    ),
)

_PAIRWISE_REFUSALS = refusals(
    InvalidRequestError,
    {
        "power.segment_share_n": "segment {segment}'s {arm} group holds {cell} of the {margin} units in that arm, too few for a 2-arm split (need at least 2); increase n_per_arm or the segment's share",
        "power.q_a": "q_a must be in (0, 1)",
        "power.q_b": "q_b must be in (0, 1)",
        "power.q_a_q": "q_a + q_b must be <= 1, got {q_a_plus_q_b}",
        "power.segment_pairwise_solvers": RefusalSpec(
            "power.segment_pairwise_solvers",
            InvalidRequestError,
            lambda *, unsupported: (
                "segment-pairwise solvers do not support non-default Baseline fields: "
                + ", ".join(unsupported)
            ),
        ),
        "power.segment_clustered_baseline": "segment {segment}'s clustered baseline requires at least two clusters per arm (got {k_total} total, n_t={n_t}, n_c={n_c}); increase n_total or the segment's share",
        "power.power_solvers_relative": POWER_SOLVERS_RELATIVE,
        "power.supports_fixed_horizon": "{caller} supports fixed-horizon ArmPlanningProcedure only",
        "power.r_a_below": "r_a ({r_a}) is below r_b ({r_b}) (theta={theta:.6g}) but alternative='greater'; no sample size gives this design more than alpha power; flip the alternative or the order of r_a and r_b",
        "power.r_a_above": "r_a ({r_a}) is above r_b ({r_b}) (theta={theta:.6g}) but alternative='less'; no sample size gives this design more than alpha power; flip the alternative or the order of r_a and r_b",
        "power.r_a_r": "r_a ({r_a}) and r_b ({r_b}) give the same relative lift (theta=0); no finite sample size can distinguish segment A from segment B in this design",
        "power.segment_pairwise_contrast_range": "segment comparison planning: the log contrast between r_a ({r_a}) and r_b ({r_b}) is {theta:.6g}, which is real but too small to size in float64 at this variance; no sample size is reported",
        "power.segment_pairwise_variance_underflow": "segment comparison planning: the variance of the log contrast between the segments underflows to zero in float64 at n_per_arm={n_per_arm} (q_a={q_a}, q_b={q_b}); the standard error is zero, so no sample size, power, or minimum detectable effect is reported",
        "power.segment_pairwise_required": "segment_pairwise_required_sample_size does not support a shifted null (null_lift={null_lift}): the underlying formula has no theta0 term, so a nonzero null is not well-defined here",
        "power.segment_pairwise_achieved": "segment_pairwise_achieved_power does not support a shifted null (null_lift={null_lift}): the underlying formula has no theta0 term, so a nonzero null is not well-defined here",
        "power.segment_pairwise_minimum": "segment_pairwise_minimum_detectable_effect does not support a shifted null (null_lift={null_lift}): the underlying formula has no theta0 term, so a nonzero null is not well-defined here",
        "power.segment_pairwise_achieved_n_per_arm_too_small": _PAIRWISE_N_PER_ARM_TOO_SMALL,
        "power.segment_pairwise_reference_floor": (
            "segment comparison planning: the {segment} segment's {arm} group holds {cell} units, "
            "below the {floor} needed for each segment-by-arm group to show enough successes and "
            "non-successes at the planned error tail {tail}; increase n_per_arm or the smaller "
            "segment's share"
        ),
        "power.segment_pairwise_reference_degenerate": (
            "segment comparison planning: segment {segment}'s treatment rate is {rate}, so every "
            "treated unit converts and there is no non-conversion to compare; use a lift that "
            "keeps the rate below one"
        ),
    },
)
_raise = raiser(_PAIRWISE_REFUSALS)


def _per_arm_count(n_per_arm: object) -> int:
    count = _as_count(n_per_arm)
    if count is None:
        _refuse_non_integer_n_per_arm(n_per_arm)
    return count


def _se_sq(n_T: float, n_C: float, baseline: Baseline) -> float:
    """Baseline-only log-ratio variance ``v / m^2 * (1/n_T + 1/n_C)``.

    Retained for the segment-pairwise solvers, whose documented model
    evaluates every arm at its segment's baseline. The arm trio uses
    ``_arm_log_se_sq`` instead.
    """
    n_T, n_C = n_T * baseline.observed_rate, n_C * baseline.observed_rate
    return baseline.effective_var / (baseline.mean**2) * (1.0 / n_T + 1.0 / n_C)


_EXPM1_SAFE_THETA = 700.0


def _float_bits(x: float) -> int:
    """Bit pattern of a non-negative float; integer order matches float order."""
    return struct.unpack("<q", struct.pack("<d", x))[0]


def _bits_float(n: int) -> float:
    return struct.unpack("<d", struct.pack("<q", n))[0]


def _first_reaching(fails: int, hi: int, reaches: Callable[[int], bool]) -> int:
    """First bit pattern in ``(fails, hi]`` that reaches the target, given that
    ``fails`` does not and ``hi`` does. Replay power is monotone in magnitude."""
    while hi - fails > 1:
        mid = (fails + hi) // 2
        if reaches(mid):
            hi = mid
        else:
            fails = mid
    return hi


def _replayed_relative(
    theta: float, se2: float, design: PowerDesign, procedure: ArmPlanningProcedure
) -> float | None:
    """Relative effect ``expm1(theta)`` whose own ``log1p`` replay at the same
    variance still reaches the target, or ``None`` when no representable relative
    effect does.

    Rounding through ``expm1`` can leave the start a few ulps off the solved lift. A
    start short of the target moves outward along the float grid, galloping then
    bisecting over the bit pattern; a start that already reaches it searches inward.
    Either way the result is the first representable magnitude whose replay reaches
    the target. A negative theta below about -37
    rounds to -1, where the replay is undefined, so the magnitude stays below 1."""
    # expm1 overflows past about 709.78. Capping theta keeps the start a lower bound:
    # its replay is below target, so the search gallops from there to the answer.
    relative = math.expm1(min(theta, _EXPM1_SAFE_THETA))
    sign = math.copysign(1.0, theta)
    limit = _float_bits(1.0) - 1 if sign < 0 else _float_bits(sys.float_info.max)

    def reaches(bits: int) -> bool:
        magnitude = _bits_float(bits)
        return _power_at(math.log1p(sign * magnitude), se2, design, procedure) >= design.power

    start = min(_float_bits(abs(relative)), limit)
    if reaches(start):
        return sign * _bits_float(_first_reaching(0, start, reaches))
    if not reaches(limit):
        return None
    fails, step = start, 1
    hi = min(fails + step, limit)
    while hi < limit and not reaches(hi):
        fails = hi
        step *= 2
        hi = min(fails + step, limit)
    return sign * _bits_float(_first_reaching(fails, hi, reaches))


def _companion_mde(
    se2: float, design: PowerDesign, procedure: ArmPlanningProcedure
) -> tuple[float | None, MdeUnavailableReason | None]:
    """Companion minimum detectable relative effect at a fixed variance
    ``se2`` (segment-pairwise model), or a null with the reason it is absent:
    ``at_or_below_null_power`` when ``mde_theta``'s zero endpoint has no strictly
    nonzero minimum, ``unrepresentable`` when no representable relative lift
    reaches the target."""
    theta = _mde_theta(se2, design, procedure)
    if theta == 0.0:
        return None, "at_or_below_null_power"
    relative = _replayed_relative(theta, se2, design, procedure)
    if relative is None:
        return None, "unrepresentable"
    return relative, None


# Pairwise segment-difference solvers - detect a difference between two
# segments' lifts; see segment_pairwise_required_sample_size for the formula.


def _apportion(total: int, weights: tuple[Fraction, ...]) -> tuple[int, ...]:
    """Split ``total`` units across ``weights`` by Jefferson highest averages.

    Each weight starts at its floor quota ``floor(total * w / sum(w))``. The
    fewer than ``len(weights)`` units left over go one at a time to the weight
    with the largest ``w / (count + 1)``; ties go to the earlier weight. Exact
    rationals keep the split deterministic and conserve ``total``.
    """
    weight_sum = sum(weights)
    counts = [math.floor(total * w / weight_sum) for w in weights]
    for _ in range(total - sum(counts)):
        best = max(range(len(weights)), key=lambda i: (weights[i] / (counts[i] + 1), -i))
        counts[best] += 1
    return tuple(counts)


def _segment_cells(
    q_a: float, q_b: float, n_t: int, n_c: int
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Jointly split each arm's margin into segment A, segment B and the unselected rest.

    Returns ``((a_t, a_c), (b_t, b_c))``. The unselected remainder
    ``1 - q_a - q_b`` takes the units the two segments do not, so the cells of
    A and B partition each arm exactly.
    """
    weights = (
        Fraction(q_a),
        Fraction(q_b),
        max(Fraction(0), 1 - Fraction(q_a) - Fraction(q_b)),
    )
    a_t, b_t, _ = _apportion(n_t, weights)
    a_c, b_c, _ = _apportion(n_c, weights)
    return (a_t, a_c), (b_t, b_c)


def _require_segment_cells(cells: tuple[int, int], *, segment: str, n_t: int, n_c: int) -> None:
    """Require each arm of a segment to hold two actual units; never top a cell up."""
    for arm, cell, margin in (("treatment", cells[0], n_t), ("control", cells[1], n_c)):
        if cell < 2:
            _raise("power.segment_share_n", segment=segment, arm=arm, cell=cell, margin=margin)


def _pairwise_theta(r_a: float, r_b: float) -> float:
    _validate_relative_lift(r_a)
    _validate_relative_lift(r_b)
    return _distance_from_null(r_a, r_b)


def _validate_segment_shares(q_a: float, q_b: float) -> None:
    if not 0 < q_a < 1:
        _raise("power.q_a")
    if not 0 < q_b < 1:
        _raise("power.q_b")
    if q_a + q_b > 1.0 + 1e-9:
        _raise("power.q_a_q", q_a_plus_q_b=q_a + q_b)


def _validate_pairwise_baselines(baseline_a: Baseline, baseline_b: Baseline) -> None:
    unsupported = [
        field
        for field in ("compliance", "trigger_rate")
        if any(getattr(baseline, field) != 1.0 for baseline in (baseline_a, baseline_b))
    ]
    if unsupported:
        _raise("power.segment_pairwise_solvers", unsupported=unsupported)


def _percentile_segment_route(
    procedure: ArmPlanningProcedure, baseline: Baseline, other: Baseline | None
) -> str | None:
    """Name the next step for a segment comparison on a percentile-winsorized metric, if any.

    Segment comparisons are breakouts, which percentile winsorization never supports.
    The route is the plan itself or its two-sided copy, when whole-population planning
    support accepts one, else a fixed winsorization threshold when the segment solvers'
    preamble admits that copy with both segment baselines; otherwise the refusal keeps
    its default guidance.
    """
    whole_population = (
        "plan the whole-population lift with required_sample_size, "
        "achieved_power or minimum_detectable_effect"
    )
    if _whole_population_plannable(procedure, baseline):
        return whole_population
    two_sided = procedure.model_copy(
        update={"decision": procedure.decision.model_copy(update={"alternative": "two-sided"})}
    )
    if _whole_population_plannable(two_sided, baseline):
        return f"switch to alternative='two-sided', then {whole_population}"
    if _fixed_threshold_plannable(procedure, baseline, other):
        return "winsorize at a fixed value instead"
    return None


def _fixed_threshold_plannable(
    procedure: ArmPlanningProcedure, baseline: Baseline, other: Baseline | None
) -> bool:
    # The fixed-threshold copy earns the route only if the segment solvers' own preamble
    # admits it; it is not percentile-winsorized, so this does not re-enter the route.
    metric = procedure.metric.model_copy(update={"winsorization": "fixed"})
    fixed = procedure.model_copy(update={"metric": metric})
    try:
        _prepare_pairwise(fixed, baseline, other, None, q_a=0.5, q_b=0.5, caller="segment_pairwise")
    except CodedError:
        return False
    return True


def _whole_population_plannable(procedure: ArmPlanningProcedure, baseline: Baseline) -> bool:
    # The percentile rule runs first: planning support raises the sequential refusal for a
    # triggered sequential plan, which the percentile refusal must precede.
    if arm_percentile_winsor_refused(procedure):
        return False
    return not isinstance(arm_planning_support(procedure, baseline=baseline), Unsupported)


def _prepare_pairwise_baseline(
    procedure: ArmPlanningProcedure, baseline: Baseline, caller: str, other: Baseline | None = None
) -> tuple[ArmPlanningProcedure, Baseline]:
    procedure = derive_axes_from_baseline(procedure, baseline)
    _refuse_cuped_linear_planning(procedure)
    if procedure.decision_method.variance_reduction == "none" and baseline.cuped_rho != 0.0:
        baseline = baseline.model_copy(update={"cuped_rho": 0.0})
    if procedure.metric.winsorization == "percentile":
        refuse_percentile_winsorization(
            caller, route=_percentile_segment_route(procedure, baseline, other)
        )
    support = arm_planning_support(procedure, baseline=baseline)
    if isinstance(support, Unsupported):
        refuse_unsupported(support)
    return procedure, baseline


def _pairwise_count_routed(procedure: ArmPlanningProcedure) -> bool:
    """Whether the runtime routes this plan's segment cells by their binomial counts."""
    return _runtime_count_routed(procedure)


def _require_pairwise_finite_sample_plannable(procedure: ArmPlanningProcedure) -> None:
    if procedure.decision_method.conversion_inference != "finite_sample":
        return
    if _pairwise_count_routed(procedure):
        # A forced finite-sample route has no Normal reference for a segment
        # contrast at any size; planning names the routing choice instead.
        refuse(
            SEGMENT_CONTRAST_REFERENCE_FIXED_HORIZON,
            dimension_value="planned segment pair",
            dof=None,
            inference="fixed",
            reference_kind="binomial",
            reference_df=None,
            planning=True,
        )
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


def _validate_pairwise_cluster_floor(
    n_t: int, n_c: int, baseline: Baseline, *, segment: str
) -> None:
    """Require the analyzer's structural minimum of two clusters per arm."""
    if baseline.avg_cluster_size <= 1.0:
        return
    k_t, k_total = _cluster_counts(n_t, n_c, baseline)
    assert k_t is not None and k_total is not None
    k_c = k_total - k_t
    if k_t < 2 or k_c < 2:
        _raise(
            "power.segment_clustered_baseline",
            segment=segment,
            k_total=k_total,
            n_t=n_t,
            n_c=n_c,
        )


def _validate_pairwise_reference_floor(n_t: int, n_c: int, *, segment: str, tail: float) -> None:
    """Require each segment-by-arm cell to hold the success and failure minima of
    the asymptotic reference at the allocated tail: two ``dense_min_count``."""
    floor = 2 * dense_min_count(tail)
    for arm, cell in (("treatment", n_t), ("control", n_c)):
        if cell < floor:
            _raise(
                "power.segment_pairwise_reference_floor",
                segment=segment,
                arm=arm,
                cell=cell,
                floor=floor,
                tail=tail,
            )


def _pairwise_se_sq(
    n_t: int,
    n_c: int,
    q_a: float,
    q_b: float,
    baseline_a: Baseline,
    baseline_b: Baseline,
    procedure: ArmPlanningProcedure,
) -> float:
    """Variance of the segment-A-minus-segment-B log-lift contrast at arm sizes ``n_t`` and ``n_c``.

    Each margin is split jointly, so every cell is an actual unit count.
    """
    (a_t, a_c), (b_t, b_c) = _segment_cells(q_a, q_b, n_t, n_c)
    _require_segment_cells((a_t, a_c), segment="A", n_t=n_t, n_c=n_c)
    _require_segment_cells((b_t, b_c), segment="B", n_t=n_t, n_c=n_c)
    _validate_pairwise_cluster_floor(a_t, a_c, baseline_a, segment="A")
    _validate_pairwise_cluster_floor(b_t, b_c, baseline_b, segment="B")
    if _pairwise_count_routed(procedure):
        tail = procedure.compiled_tail_alpha
        for segment, t, c, baseline in (("A", a_t, a_c, baseline_a), ("B", b_t, b_c, baseline_b)):
            observed = (math.floor(n * baseline.observed_rate) for n in (t, c))
            _validate_pairwise_reference_floor(*observed, segment=segment, tail=tail)
    return _se_sq(a_t, a_c, baseline_a) + _se_sq(b_t, b_c, baseline_b)


def _require_representable_se(se2: float, n_per_arm: float, q_a: float, q_b: float) -> None:
    """Refuse a contrast whose variance underflows to zero in float64.

    A zero standard error has no representable power or minimum detectable
    effect, so the variance is reported rather than dividing by zero.
    """
    if se2 == 0.0:
        _raise("power.segment_pairwise_variance_underflow", n_per_arm=n_per_arm, q_a=q_a, q_b=q_b)


def _prepare_pairwise(
    procedure: ArmPlanningProcedure,
    baseline_a: Baseline,
    baseline_b: Baseline | None,
    design: PowerDesign | None,
    *,
    q_a: float,
    q_b: float,
    caller: str,
) -> tuple[ArmPlanningProcedure, Baseline, Baseline, PowerDesign, RelativeDecisionPolicy]:
    """Shared preamble for the three segment-pairwise solvers: baseline
    prep, design defaulting, and the fixed-horizon/segment-share guards.

    A quantile metric is refused with the readout's own breakout code: its
    segments have no readout to plan for, and a ``QuantileBaseline``
    carries no per-unit variance the segment model could scale."""
    baseline_a = Baseline.model_validate(baseline_a)
    if baseline_b is not None:
        baseline_b = Baseline.model_validate(baseline_b)
    quantile_baseline = next(
        (b for b in (baseline_a, baseline_b) if isinstance(b, QuantileBaseline)), None
    )
    procedure = ArmPlanningProcedure.model_validate(procedure)
    if quantile_baseline is not None or procedure.metric.metric_type == "quantile":
        refuse(
            READOUT_REFUSALS["readout.metric.quantile_breakout"],
            metric=None if quantile_baseline is None else quantile_baseline.metric_name,
            solver=caller,
            route=(
                "plan the whole-population quantile lift with required_sample_size, "
                "achieved_power or minimum_detectable_effect"
            ),
        )
    if not isinstance(procedure.decision, RelativeDecisionPolicy):
        _raise("power.power_solvers_relative")
    procedure, baseline_a = _prepare_pairwise_baseline(procedure, baseline_a, caller, baseline_b)
    if baseline_b is None:
        baseline_b = baseline_a
    else:
        procedure, baseline_b = _prepare_pairwise_baseline(procedure, baseline_b, caller)
    _validate_pairwise_baselines(baseline_a, baseline_b)
    _require_pairwise_finite_sample_plannable(procedure)

    if design is None:
        design = PowerDesign()
    else:
        design = PowerDesign.model_validate(design)
    if not isinstance(procedure.inference, FixedInference):
        _raise("power.supports_fixed_horizon", caller=caller)
    _validate_segment_shares(q_a, q_b)
    decision = cast("RelativeDecisionPolicy", procedure.decision)
    return procedure, baseline_a, baseline_b, design, decision


def _reraise_structural_refusal(exc: ValueError) -> None:
    """Structural refusals keep their own codes: a cluster floor or a segment
    reference floor. Other split failures become the calling solver's refusal."""
    if isinstance(exc, CodedError) and exc.code in _STRUCTURAL_REFUSALS:
        raise exc


_STRUCTURAL_REFUSALS = frozenset(
    {"power.segment_clustered_baseline", "power.segment_pairwise_reference_floor"}
)
_SPLIT_FLOORS = frozenset(
    {
        "power.segment_share_n",
        "power.segment_clustered_baseline",
        "power.segment_pairwise_reference_floor",
    }
)


def _refuse_segment_bounded_baselines(
    procedure: ArmPlanningProcedure, baseline_a: Baseline, baseline_b: Baseline
) -> None:
    """Refuse an invalid bounded baseline in either segment before any lift or size is read."""
    _bounded_preflight(procedure, baseline_a, null_lift=0.0)
    _bounded_preflight(procedure, baseline_b, null_lift=0.0)


def _refuse_segment_rates_above_one(
    procedure: ArmPlanningProcedure,
    baseline_a: Baseline,
    baseline_b: Baseline,
    r_a: float,
    r_b: float,
) -> None:
    """Refuse a bounded segment whose relative lift implies a rate above one.

    Each segment is checked against its own baseline, on the lift as written:
    the contrast uses ``r_a`` and ``r_b`` directly, so a segment's rate is
    ``mean * (1 + r)``, the rule the single-arm solvers apply to a supplied lift.
    A rate of exactly one leaves no failures in that segment's treatment arm, so
    on the count route no realization supplies the asymptotic reference at any
    size; that is refused as degenerate once both segments pass the domain check.
    """
    if not _is_bounded_metric(procedure):
        return
    _refuse_segment_bounded_baselines(procedure, baseline_a, baseline_b)
    checked = []
    for segment, baseline, lift in (("A", baseline_a, r_a), ("B", baseline_b, r_b)):
        rate = _written_rate(baseline.mean, lift, 1.0)
        if rate > 1:
            _refuse_rate_above_one(
                procedure, baseline, rate, role="alternative", relative_lift=lift
            )
        checked.append((segment, rate))
    if not _pairwise_count_routed(procedure):
        return
    for segment, rate in checked:
        if rate == 1.0:
            _raise(
                "power.segment_pairwise_reference_degenerate",
                segment=segment,
                rate=float(rate),
            )


def segment_pairwise_required_sample_size(
    r_a: float,
    r_b: float,
    q_a: float,
    q_b: float,
    baseline_a: Baseline,
    procedure: ArmPlanningProcedure,
    baseline_b: Baseline | None = None,
    design: PowerDesign | None = None,
) -> PowerResult:
    """Experiment-wide N needed to detect segment A's lift differing from segment B's.

    ``r_a``/``r_b`` are the two segments' relative lifts; ``q_a``/``q_b``
    are their shares of the *whole* experiment (a 10% segment out of ten
    still has ``q=0.10`` regardless of how many other segments exist).
    The Normal approximation ``n_total = n_ATE(delta) * (1/q_a + 1/q_b)`` seeds
    the search, where
    ``delta = log1p(r_a) - log1p(r_b)`` is the log-scale contrast (not
    ``log1p(r_a - r_b)``: that errs -27.7% at (0.50, 0.20) and +19.4% at
    (0.30, -0.10)), and ``n_ATE(delta)`` is the total N a standard
    50/50-allocation experiment would need to detect ``delta`` as a plain
    ATE. ``1/q_a + 1/q_b`` reduces to the simpler ``n_ATE(delta)/(q(1-q))``
    form only when ``q_a + q_b = 1`` (a 2-segment breakout); with more
    segments the two forms diverge and the simpler one understates N. The
    reported size is the smallest per-arm size whose forward power on
    whole-unit cells reaches the target, which can differ from the seed.

    ``n_per_arm``/``n_total`` are experiment-wide (summed across every
    segment, not just A and B). ``effective_var`` reflects segment A's
    baseline only. ``baseline_b`` defaults to ``baseline_a``;
    ``design.allocation`` governs the treatment/control split within
    each segment. Cluster design effects flow in via each baseline's
    ``effective_var``, but ``PowerResult.n_clusters_*`` stays ``None``:
    no single cluster count is meaningful across two possibly-different
    baselines. Fixed-horizon only; sequential planning for segment
    contrasts is not yet supported. A target at or below the null's own
    power is reached at zero distance, so its size is the smallest whose
    segments split into two arms, and its companion ``mde_relative`` is
    ``None`` with ``at_or_below_null_power``, as ``required_sample_size``
    reports it.

    Raises
    ------
    ValueError
        If ``r_a`` and ``r_b`` give the same relative lift (theta=0), the
        same refusal ``required_sample_size`` makes for a lift exactly
        at its null boundary. Also raised if no representable size reaches the target.
        Required sizing searches upward past split, cluster and reference floors.

    InvalidRequestError
        Coded refusals for structural admission: ``power.segment_pairwise_reference_floor``
        (a segment-by-arm cell below the floor; required sizing raises the size instead),
        ``power.segment_pairwise_reference_degenerate`` (a treatment rate of exactly one),
        ``power.segment_pairwise_contrast_range`` (a log contrast too small to size in float64),
        ``power.segment_pairwise_variance_underflow`` (a variance that underflows to zero in float64),
        and ``breakout.segment_contrast_reference_fixed_horizon`` (a forced finite-sample plan).
    """
    procedure, baseline_a, baseline_b, design, decision = _prepare_pairwise(
        procedure,
        baseline_a,
        baseline_b,
        design,
        q_a=q_a,
        q_b=q_b,
        caller="segment_pairwise_required_sample_size",
    )
    theta = _pairwise_theta(r_a, r_b)
    if decision.null_lift != 0.0:
        _raise("power.segment_pairwise_required", null_lift=decision.null_lift)
    _refuse_segment_rates_above_one(procedure, baseline_a, baseline_b, r_a, r_b)
    alternative = decision.alternative
    if alternative == "greater" and theta < 0.0:
        _raise("power.r_a_below", r_a=r_a, r_b=r_b, theta=theta)
    if alternative == "less" and theta > 0.0:
        _raise("power.r_a_above", r_a=r_a, r_b=r_b, theta=theta)

    if r_a == r_b:
        _raise("power.r_a_r", r_a=r_a, r_b=r_b)
    ceiling = math.floor(sys.float_info.max * min(design.allocation, 1.0 - design.allocation))
    nc = abs(_mde_theta(1.0, design, procedure))
    if nc == 0.0:
        # Zero distance already reaches a target at or below the null's own
        # power, so the smallest split-feasible size is the answer.
        seed = 2
    else:
        cell_variance = baseline_a.effective_var / (baseline_a.mean**2 * q_a) + (
            baseline_b.effective_var / (baseline_b.mean**2 * q_b)
        )
        if cell_variance == 0.0:
            # A variance ratio that underflows to zero puts the Normal seed below
            # the smallest split-feasible size; the upward search starts there.
            seed = 2
        else:
            # Two-tail Normal seed for the margin, in log scale so that a tiny
            # representable contrast neither underflows theta**2 nor overflows.
            log_seed = (
                math.log(1.0 + design.allocation / (1.0 - design.allocation))
                + 2.0 * math.log(nc)
                + math.log(cell_variance)
                - 2.0 * math.log(abs(theta))
            )
            if log_seed >= math.log(ceiling):
                _raise("power.segment_pairwise_contrast_range", r_a=r_a, r_b=r_b, theta=theta)
            seed = max(2, math.ceil(math.exp(log_seed)))

    def meets_target(n_t: int) -> bool:
        """A split-feasible margin whose Normal power reaches the target."""
        n_t_arm, n_c_arm = _compute_arms(n_t, design)
        try:
            se2 = _pairwise_se_sq(n_t_arm, n_c_arm, q_a, q_b, baseline_a, baseline_b, procedure)
        except InvalidRequestError as exc:
            if exc.code not in _SPLIT_FLOORS:
                raise
            return False
        if se2 == 0.0:
            # Zero variance has unbounded power, so the search may pass through it;
            # the size the search settles on is refused below if it is still zero.
            return True
        return _power_at(theta, se2, design, procedure) >= design.power

    n_t = _smallest_admissible_size(seed, 2, ceiling, meets_target)
    if n_t is None:
        _raise("power.segment_pairwise_contrast_range", r_a=r_a, r_b=r_b, theta=theta)
    n_t, n_c = _compute_arms(n_t, design)
    se2 = _pairwise_se_sq(n_t, n_c, q_a, q_b, baseline_a, baseline_b, procedure)
    _require_representable_se(se2, n_t, q_a, q_b)
    mde_relative, mde_unavailable_reason = _companion_mde(se2, design, procedure)
    return PowerResult(
        n_per_arm=n_t,
        n_total=n_t + n_c,
        power=min(_power_at(theta, se2, design, procedure), 1.0),
        power_basis="asymptotic",
        mde_relative=mde_relative,
        mde_unavailable_reason=mde_unavailable_reason,
        effective_var=baseline_a.effective_var,
    )


def segment_pairwise_achieved_power(
    n_per_arm: int,
    r_a: float,
    r_b: float,
    q_a: float,
    q_b: float,
    baseline_a: Baseline,
    procedure: ArmPlanningProcedure,
    baseline_b: Baseline | None = None,
    design: PowerDesign | None = None,
) -> PowerResult:
    """Achieved power for detecting segment A's lift differing from segment B's
    at an experiment-wide treatment-arm size of ``n_per_arm``.

    ``PowerResult.effective_var`` reflects segment A's baseline only; it
    does not summarize ``baseline_b``. Fixed-horizon only; sequential
    planning for segment contrasts is not yet supported.

    Raises
    ------
    ValueError
        If ``n_per_arm`` implies too few units in either segment's share
        for a 2-arm split (see ``_segment_cells``); increase
        ``n_per_arm`` or the smaller segment's share.

    InvalidRequestError
        Coded refusals for structural admission: ``power.segment_pairwise_reference_floor``
        (a segment-by-arm cell below the floor), ``power.segment_pairwise_reference_degenerate``
        (a treatment rate of exactly one), a non-integer ``n_per_arm`` with
        ``power.core.n_per_arm_int``; a variance that underflows to zero refuses with
        ``power.segment_pairwise_variance_underflow``; a forced finite-sample plan refuses with
        ``breakout.segment_contrast_reference_fixed_horizon``.
    """
    procedure, baseline_a, baseline_b, design, decision = _prepare_pairwise(
        procedure,
        baseline_a,
        baseline_b,
        design,
        q_a=q_a,
        q_b=q_b,
        caller="segment_pairwise_achieved_power",
    )
    if decision.null_lift != 0.0:
        _raise("power.segment_pairwise_achieved", null_lift=decision.null_lift)
    theta = _pairwise_theta(r_a, r_b)
    _refuse_segment_rates_above_one(procedure, baseline_a, baseline_b, r_a, r_b)

    n_t, n_c = _compute_arms(_per_arm_count(n_per_arm), design)
    try:
        se2 = _pairwise_se_sq(n_t, n_c, q_a, q_b, baseline_a, baseline_b, procedure)
    except ValueError as exc:
        _reraise_structural_refusal(exc)
        _raise(
            "power.segment_pairwise_achieved_n_per_arm_too_small",
            n_per_arm=n_per_arm,
            q_a=q_a,
            q_b=q_b,
            exc=str(exc),
        )
    _require_representable_se(se2, n_per_arm, q_a, q_b)
    mde_relative, mde_unavailable_reason = _companion_mde(se2, design, procedure)
    return PowerResult(
        n_per_arm=n_t,
        n_total=n_t + n_c,
        power=min(_power_at(theta, se2, design, procedure), 1.0),
        power_basis="asymptotic",
        mde_relative=mde_relative,
        mde_unavailable_reason=mde_unavailable_reason,
        effective_var=baseline_a.effective_var,
    )


def segment_pairwise_minimum_detectable_effect(
    n_per_arm: int,
    q_a: float,
    q_b: float,
    baseline_a: Baseline,
    procedure: ArmPlanningProcedure,
    baseline_b: Baseline | None = None,
    design: PowerDesign | None = None,
) -> PowerResult:
    """Smallest segment-A-vs-segment-B difference detectable at ``n_per_arm``.

    ``mde_relative`` is ``exp(delta) - 1`` for the smallest detectable
    log-scale contrast ``delta = log(1+r_A) - log(1+r_B)``: the smallest
    detectable ratio ``(1+r_A)/(1+r_B) - 1``, not a lift against a
    single baseline mean.

    ``PowerResult.effective_var`` reflects segment A's baseline only; it
    does not summarize ``baseline_b``. Fixed-horizon only; sequential
    planning for segment contrasts is not yet supported. A target at or
    below the null's own power refuses, as ``minimum_detectable_effect``
    does, with ``power.minimum_detectable_effect.design_search_minimum``:
    zero distance already qualifies, so no strictly nonzero effect is the
    minimum.

    ``mde_relative`` is None with ``mde_unavailable_reason="unrepresentable"`` when
    no representable relative lift, in either direction, reaches the target: the
    solved log-contrast lies beyond what a float64 lift can express.

    Raises
    ------
    ValueError
        If ``n_per_arm`` implies too few units in either segment's share
        for a 2-arm split (see ``_segment_cells``); increase
        ``n_per_arm`` or the smaller segment's share.

    InvalidRequestError
        Coded refusals for structural admission: ``power.segment_pairwise_reference_floor``
        (a segment-by-arm cell below the floor), a non-integer ``n_per_arm`` with
        ``power.core.n_per_arm_int``, a variance that underflows to zero
        (``power.segment_pairwise_variance_underflow``), and a forced finite-sample plan
        (``breakout.segment_contrast_reference_fixed_horizon``).
    """
    procedure, baseline_a, baseline_b, design, decision = _prepare_pairwise(
        procedure,
        baseline_a,
        baseline_b,
        design,
        q_a=q_a,
        q_b=q_b,
        caller="segment_pairwise_minimum_detectable_effect",
    )
    if decision.null_lift != 0.0:
        _raise("power.segment_pairwise_minimum", null_lift=decision.null_lift)
    _refuse_segment_bounded_baselines(procedure, baseline_a, baseline_b)

    n_t, n_c = _compute_arms(_per_arm_count(n_per_arm), design)
    try:
        se2 = _pairwise_se_sq(n_t, n_c, q_a, q_b, baseline_a, baseline_b, procedure)
    except ValueError as exc:
        _reraise_structural_refusal(exc)
        _raise(
            "power.segment_pairwise_achieved_n_per_arm_too_small",
            n_per_arm=n_per_arm,
            q_a=q_a,
            q_b=q_b,
            exc=str(exc),
        )
    _require_representable_se(se2, n_per_arm, q_a, q_b)
    mde_theta = _mde_theta(se2, design, procedure)
    if mde_theta == 0.0:
        refuse(
            _MDE_DESIGN_SEARCH_MINIMUM,
            estimate=_power_at(0.0, se2, design, procedure),
            target=design.power,
        )
    mde_relative = _replayed_relative(mde_theta, se2, design, procedure)
    if mde_relative is None and not math.isfinite(mde_theta):
        # Neither a finite lift nor a finite noncentrality exists, so there is no replay power.
        power = design.power
    else:
        replay_theta = mde_theta if mde_relative is None else math.log1p(mde_relative)
        power = min(_power_at(replay_theta, se2, design, procedure), 1.0)
    return PowerResult(
        n_per_arm=n_t,
        n_total=n_t + n_c,
        power=power,
        power_basis="asymptotic",
        mde_relative=mde_relative,
        mde_unavailable_reason=None if mde_relative is not None else "unrepresentable",
        effective_var=baseline_a.effective_var,
    )
