"""Select one frozen trial policy and assess its benefit and constraints independently."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
from math import frexp, fsum, isfinite, ldexp, log, sqrt
from statistics import mean
from typing import Literal

from pydantic import BaseModel, ConfigDict
from scipy.special import ndtri_exp

from increment.errors import CodedModel, InvalidRequestError, raiser, refusals

_REFUSALS = refusals(
    InvalidRequestError,
    {
        "estimation.constrained_policy.invalid_plan": (
            "Name distinct cohorts and policies, register distinct harms with nonnegative "
            "margins, and supply finite limits, a treated fraction in [0, 1], and alpha in (0, 0.5)."
        ),
        "estimation.constrained_policy.cohort_mismatch": (
            "Check {role} cohort {cohort_id!r}. Supply a nonempty cohort matching its "
            "registered ID, baseline, candidate order, and harm order."
        ),
        "estimation.constrained_policy.invalid_row": (
            "Unit {unit_id!r} in cohort {cohort_id!r} needs an ID, one action per candidate, "
            "complete finite outcomes, and the registered cost format."
        ),
        "estimation.constrained_policy.duplicate_unit": (
            "Unit {unit_id!r} occurs twice in cohort {cohort_id!r}. Supply one row per trial unit."
        ),
        "estimation.constrained_policy.shared_unit": (
            "Unit {unit_id!r} appears in both discovery and assessment. Supply disjoint cohorts."
        ),
        "estimation.constrained_policy.invalid_propensity": (
            "Unit {unit_id!r} needs a known treatment probability strictly between zero and one."
        ),
        "estimation.constrained_policy.discovery_support": (
            "Discovery is missing a randomized assignment where policy {policy_id!r} differs "
            "from baseline. Do not select from an incompletely assessed list."
        ),
        "estimation.constrained_policy.numeric_range": (
            "A row score for policy {policy_id!r} in cohort {cohort_id!r} exceeds the supported "
            "numeric range. Check the assignment probabilities and outcome scales."
        ),
    },
)
_raise = raiser(_REFUSALS)

_Direction = Literal["lower", "upper"]
_BoundReason = Literal[
    "insufficient_assignment_support", "zero_estimated_variance", "numeric_range"
]
_ResultReason = Literal[
    "no_point_feasible_policy", "assessment_bound_unavailable", "assessment_margin_not_cleared"
]


class PolicyRow(CodedModel, BaseModel):
    """One randomized unit, its frozen actions and observed additive outcomes.

    Known cost is ordered as (cost under control, cost under treatment).
    Measured cost is the scalar observed under randomized assignment.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    unit_id: str
    assigned_treatment: bool
    treatment_probability: float
    baseline_action: bool
    candidate_actions: tuple[bool, ...]
    benefit: float
    harms: tuple[float, ...]
    cost: float | tuple[float, float]


class PolicyCohort(CodedModel, BaseModel):
    """One registered cohort with ordered columns for candidate actions and harms."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    cohort_id: str
    baseline_id: str
    candidate_ids: tuple[str, ...]
    harm_names: tuple[str, ...]
    rows: tuple[PolicyRow, ...]


class PolicyHarmMargin(CodedModel, BaseModel):
    """Maximum tolerated deterioration, in the observed outcome's units."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    name: str
    margin: float
    direction: Literal["higher_is_better", "lower_is_better"] = "higher_is_better"


class ConstrainedPolicyPlan(CodedModel, BaseModel):
    """Pinned cohort and policy IDs, tie order, outcome margins and one-sided error rate."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    discovery_id: str
    assessment_id: str
    baseline_id: str
    candidate_ids: tuple[str, ...]
    harm_margins: tuple[PolicyHarmMargin, ...]
    max_incremental_cost: float
    max_treated_fraction: float
    cost_mode: Literal["known", "measured"]
    min_benefit: float = 0.0
    alpha: float = 0.05


class PolicyBound(BaseModel):
    """One assessment estimate and the one-sided bound used for its margin."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    estimate: float | None
    standard_error: float | None
    bound: float | None
    direction: _Direction
    threshold: float
    method: Literal["normal_approximate", "hoeffding"]
    unavailable_reason: _BoundReason | None

    @property
    def clears(self) -> bool:
        """Whether the available bound strictly clears the declared threshold."""
        if self.bound is None:
            return False
        if self.direction == "lower":
            return self.bound > self.threshold
        return self.bound < self.threshold


class PolicyAssessment(BaseModel):
    """Assessment of the locked policy; harms follow the plan's registered order."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    n: int
    benefit: PolicyBound
    harms: tuple[PolicyBound, ...]
    incremental_cost: PolicyBound
    treated_fraction: PolicyBound


class ConstrainedPolicyResult(BaseModel):
    """The policy selected on discovery and, if selected, its independent assessment."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    plan: ConstrainedPolicyPlan
    selected_policy: str
    assessment: PolicyAssessment | None
    reason: _ResultReason | None

    @property
    def certified(self) -> bool:
        """Whether every one-sided bound for the locked policy cleared its threshold."""
        return self.reason is None


def _distinct_names(names: tuple[str, ...]) -> bool:
    return all(name.strip() for name in names) and len(set(names)) == len(names)


def _harm_names(plan: ConstrainedPolicyPlan) -> tuple[str, ...]:
    return tuple(harm.name for harm in plan.harm_margins)


def _validate_plan(plan: ConstrainedPolicyPlan) -> None:
    if (
        not _distinct_names((plan.discovery_id, plan.assessment_id))
        or not plan.candidate_ids
        or not _distinct_names((plan.baseline_id, *plan.candidate_ids))
        or not plan.harm_margins
        or not _distinct_names(_harm_names(plan))
        or any(not isfinite(harm.margin) or harm.margin < 0.0 for harm in plan.harm_margins)
        or not isfinite(plan.min_benefit)
        or not isfinite(plan.max_incremental_cost)
        or not 0.0 <= plan.max_treated_fraction <= 1.0
        or not 0.0 < plan.alpha < 0.5
    ):
        _raise("estimation.constrained_policy.invalid_plan")


def _cohort_ids(
    cohort: PolicyCohort, plan: ConstrainedPolicyPlan, role: Literal["discovery", "assessment"]
) -> set[str]:
    expected_id = plan.discovery_id if role == "discovery" else plan.assessment_id
    if (
        cohort.cohort_id != expected_id
        or cohort.baseline_id != plan.baseline_id
        or cohort.candidate_ids != plan.candidate_ids
        or cohort.harm_names != _harm_names(plan)
        or not cohort.rows
    ):
        _raise(
            "estimation.constrained_policy.cohort_mismatch", role=role, cohort_id=cohort.cohort_id
        )
    ids: set[str] = set()
    for row in cohort.rows:
        if row.unit_id in ids:
            _raise(
                "estimation.constrained_policy.duplicate_unit",
                cohort_id=cohort.cohort_id,
                unit_id=row.unit_id,
            )
        ids.add(row.unit_id)
    return ids


def _validate_rows(cohort: PolicyCohort, plan: ConstrainedPolicyPlan) -> None:
    for row in cohort.rows:
        if not 0.0 < row.treatment_probability < 1.0:
            _raise("estimation.constrained_policy.invalid_propensity", unit_id=row.unit_id)
        cost = row.cost
        if isinstance(cost, tuple):
            valid_cost = plan.cost_mode == "known" and all(map(isfinite, cost))
        else:
            valid_cost = plan.cost_mode == "measured" and isfinite(cost)
        if (
            not row.unit_id.strip()
            or len(row.candidate_actions) != len(plan.candidate_ids)
            or len(row.harms) != len(plan.harm_margins)
            or not isfinite(row.benefit)
            or not all(map(isfinite, row.harms))
            or not valid_cost
        ):
            _raise(
                "estimation.constrained_policy.invalid_row",
                cohort_id=cohort.cohort_id,
                unit_id=row.unit_id,
            )


@dataclass(slots=True)
class _Scores:
    benefit: list[float]
    harms: tuple[list[float], ...]
    cost: list[float]
    treated_count: int
    minimum_arm_count: int | None


def _scores(cohort: PolicyCohort, index: int) -> _Scores:
    benefit: list[float] = []
    harms: tuple[list[float], ...] = tuple([] for _ in cohort.harm_names)
    cost: list[float] = []
    treated_count = 0
    # Count observed control and treatment separately for removals and additions.
    counts = ([0, 0], [0, 0])
    for row in cohort.rows:
        action = row.candidate_actions[index]
        treated_count += action
        delta = action - row.baseline_action
        assigned = row.assigned_treatment
        if delta:
            counts[action][assigned] += 1
            sign = delta if assigned else -delta
            p = row.treatment_probability
            probability = p if assigned else 1.0 - p
        else:
            sign, probability = 0, 1.0
        benefit.append(sign * row.benefit / probability)
        for column, harm in zip(harms, row.harms, strict=True):
            column.append(sign * harm / probability)
        if isinstance(row.cost, tuple):
            cost.append(row.cost[action] - row.cost[row.baseline_action])
        else:
            cost.append(sign * row.cost / probability)
    if not all(map(isfinite, chain(benefit, cost, *harms))):
        _raise(
            "estimation.constrained_policy.numeric_range",
            policy_id=cohort.candidate_ids[index],
            cohort_id=cohort.cohort_id,
        )
    smallest_arm = min((min(cell) for cell in counts if any(cell)), default=None)
    return _Scores(benefit, harms, cost, treated_count, smallest_arm)


def _harm_limit(harm: PolicyHarmMargin) -> tuple[_Direction, float]:
    if harm.direction == "higher_is_better":
        return "lower", -harm.margin
    return "upper", harm.margin


def _point_clears(point: float, direction: _Direction, threshold: float) -> bool:
    return point >= threshold if direction == "lower" else point <= threshold


def _discover(cohort: PolicyCohort, plan: ConstrainedPolicyPlan) -> int | None:
    winner = None
    best_benefit = float("-inf")
    for index, policy_id in enumerate(plan.candidate_ids):
        scores = _scores(cohort, index)
        if scores.minimum_arm_count == 0:
            _raise("estimation.constrained_policy.discovery_support", policy_id=policy_id)
        benefit = mean(scores.benefit)
        if (
            benefit <= best_benefit
            or benefit < plan.min_benefit
            or scores.treated_count / len(cohort.rows) > plan.max_treated_fraction
            or mean(scores.cost) > plan.max_incremental_cost
        ):
            continue
        if all(
            _point_clears(mean(values), *_harm_limit(harm))
            for values, harm in zip(scores.harms, plan.harm_margins, strict=True)
        ):
            winner, best_benefit = index, benefit
    return winner


def _standard_error(
    values: list[float], estimate: float
) -> tuple[float | None, _BoundReason | None]:
    if len(values) < 2:
        return None, "insufficient_assignment_support"
    # A power-of-two scale prevents squared residuals from overflowing. Center the
    # residuals again so rounding of the displayed mean does not inflate the variance.
    _, exponent = frexp(max(map(abs, values)))
    center = ldexp(estimate, -exponent)
    residuals = [ldexp(value, -exponent) - center for value in values]
    offset = fsum(residuals) / len(values)
    squares = fsum((residual - offset) ** 2 for residual in residuals)
    if squares == 0.0:
        return 0.0, "zero_estimated_variance"
    scaled_error = sqrt(squares / (len(values) * (len(values) - 1)))
    try:
        standard_error = ldexp(scaled_error, exponent)
    except OverflowError:
        return None, "numeric_range"
    if standard_error == 0.0:
        return None, "numeric_range"
    return standard_error, None


def _normal_bound(
    values: list[float] | None, direction: _Direction, threshold: float, critical: float
) -> PolicyBound:
    estimate = standard_error = bound = None
    reason: _BoundReason | None = "insufficient_assignment_support"
    if values is not None:
        estimate = mean(values)
        standard_error, reason = _standard_error(values, estimate)
        if standard_error is not None and reason is None:
            width = critical * standard_error
            limit = estimate - width if direction == "lower" else estimate + width
            if not isfinite(limit) or limit == estimate:
                reason = "numeric_range"
            else:
                bound = limit
    return PolicyBound(
        estimate=estimate,
        standard_error=standard_error,
        bound=bound,
        direction=direction,
        threshold=threshold,
        method="normal_approximate",
        unavailable_reason=reason,
    )


def _assess(cohort: PolicyCohort, plan: ConstrainedPolicyPlan, index: int) -> PolicyAssessment:
    scores = _scores(cohort, index)
    n = len(cohort.rows)
    log_alpha = log(plan.alpha)
    critical = float(-ndtri_exp(log_alpha))
    has_support = scores.minimum_arm_count is not None and scores.minimum_arm_count >= 2
    fraction = scores.treated_count / n
    return PolicyAssessment(
        n=n,
        benefit=_normal_bound(
            scores.benefit if has_support else None, "lower", plan.min_benefit, critical
        ),
        harms=tuple(
            _normal_bound(values if has_support else None, *_harm_limit(harm), critical)
            for values, harm in zip(scores.harms, plan.harm_margins, strict=True)
        ),
        incremental_cost=_normal_bound(
            scores.cost if has_support or plan.cost_mode == "known" else None,
            "upper",
            plan.max_incremental_cost,
            critical,
        ),
        treated_fraction=PolicyBound(
            estimate=fraction,
            standard_error=None,
            bound=min(1.0, fraction + sqrt(-log_alpha / (2 * n))),
            direction="upper",
            threshold=plan.max_treated_fraction,
            method="hoeffding",
            unavailable_reason=None,
        ),
    )


def _assessment_reason(assessment: PolicyAssessment) -> _ResultReason | None:
    bounds = (
        assessment.benefit,
        *assessment.harms,
        assessment.incremental_cost,
        assessment.treated_fraction,
    )
    if any(bound.bound is None for bound in bounds):
        return "assessment_bound_unavailable"
    if not all(bound.clears for bound in bounds):
        return "assessment_margin_not_cleared"
    return None


def evaluate_constrained_policy(
    discovery: PolicyCohort, assessment: PolicyCohort, *, plan: ConstrainedPolicyPlan
) -> ConstrainedPolicyResult:
    """Select on discovery and assess the selected candidate only on assessment.

    Args:
        discovery: Registered units used to compare frozen candidates by point estimates.
        assessment: Disjoint registered units, not used to construct or select any policy.
        plan: Prespecified policy order, cohort IDs, cost mode, limits and one-sided alpha.

    Returns:
        The policy chosen on discovery, with independent directional bounds when available.
        The additive bounds are approximate and apply to one joint claim, not simultaneous
        confidence statements about each outcome or claims about other candidates.

    Raises:
        InvalidRequestError: The registered design, records, support on discovery, or score
            magnitudes do not permit comparison.
    """
    _validate_plan(plan)
    discovery_ids = _cohort_ids(discovery, plan, "discovery")
    assessment_ids = _cohort_ids(assessment, plan, "assessment")
    shared = discovery_ids & assessment_ids
    if shared:
        _raise("estimation.constrained_policy.shared_unit", unit_id=min(shared))
    _validate_rows(discovery, plan)
    winner = _discover(discovery, plan)
    _validate_rows(assessment, plan)
    if winner is None:
        return ConstrainedPolicyResult(
            plan=plan,
            selected_policy=plan.baseline_id,
            assessment=None,
            reason="no_point_feasible_policy",
        )
    result = _assess(assessment, plan, winner)
    return ConstrainedPolicyResult(
        plan=plan,
        selected_policy=plan.candidate_ids[winner],
        assessment=result,
        reason=_assessment_reason(result),
    )
