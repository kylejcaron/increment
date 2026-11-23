"""Describe trade-offs in the additive effects of assigned alternatives."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import isclose
from typing import TYPE_CHECKING, Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from increment import RunResult
from increment.errors import InvalidRequestError, raiser, refusals
from increment.estimation.pareto import (
    PARETO_DRAWS,
    PARETO_METHOD,
    PARETO_SEED,
    pareto_probabilities,
)
from increment.estimation.pareto_nd import PARETO_ND_METHOD, pareto_probabilities_nd
from increment.portfolio._frontier_calibration import (
    _calibration,
    _calibration_nd,
    _matches_nd_covariance,
)
from increment.portfolio.joint import JointCapture
from increment.result_envelope import ComponentStatus

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from increment.declarations import IntegrityResult
    from increment.estimation.pareto import ParetoProbabilities
    from increment.estimation.readout_types import SourceReadoutScope
    from increment.kernel.contracts import CellIdentity
    from increment.kernel.ports import RunRecord
    from increment.result_envelope import ResultCell

    _FloatArray = NDArray[np.float64]

_REFUSALS = refusals(
    InvalidRequestError,
    {
        "portfolio.frontier.objectives_invalid": (
            "Supply at least two FrontierObjective objects for different metric names."
        ),
        "portfolio.frontier.guardrail_invalid": (
            "Supply at most one FrontierGuardrail, on an objective metric."
        ),
        "portfolio.frontier.run_required": "Pass a single result from increment.run().",
        "portfolio.frontier.run_mismatch": (
            "The effects do not match run {run_id!r}. Pass the original result unchanged."
        ),
        "portfolio.frontier.run_unsupported": (
            "Run {run_id!r} must contain one whole-window readout of unadjusted mean effects"
            " from randomized assignment of individual units."
        ),
        "portfolio.frontier.roster_unsupported": (
            "Run {run_id!r} must name one control and one or two assigned alternatives."
        ),
        "portfolio.frontier.cells_unmatched": (
            "Run {run_id!r} must have exactly one result for each alternative for metric {metric!r}."
        ),
        "portfolio.frontier.direction_mismatch": (
            "Objective {metric!r} uses direction {direction!r} but the run declares {declared!r}."
        ),
    },
)
_raise = raiser(_REFUSALS)

_Text = Annotated[str, StringConstraints(strict=True, min_length=1)]
_Direction = Literal["increase", "decrease"]
_Effects = tuple[float | None, ...]
_ProbabilityReason = Literal[
    "joint_evidence_missing",
    "planned_enrollment_missing",
    "too_few_paired_units",
    "normal_approximation_not_declared",
    "calibration_profile_unmatched",
    "calibration_profile_not_qualified",
    "calibration_receipt_unavailable",
]


class FrontierObjective(BaseModel):
    """One named metric, its better direction, and an optional label for its units."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metric: _Text
    direction: _Direction
    unit: _Text | None = None


class FrontierGuardrail(BaseModel):
    """An inclusive floor for an increase objective or ceiling for a decrease objective."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metric: _Text
    bound: Annotated[float, Field(strict=True, allow_inf_nan=False)]


@dataclass(frozen=True, slots=True)
class FrontierPoint:
    """A raw additive effect, with any native population restriction or failure."""

    objective: FrontierObjective
    effect: float | None
    identity: CellIdentity | None
    reason: ComponentStatus | None = None
    population: str | None = None


@dataclass(frozen=True, slots=True)
class FrontierOption:
    """A named arm's feasibility and frontier membership, if they can be determined."""

    arm: str
    points: tuple[FrontierPoint, ...]
    feasible: bool | None
    nondominated: bool | None
    dominated_by: tuple[str, ...]
    probability_feasible: float | None = None
    probability_feasible_and_nondominated: float | None = None


@dataclass(frozen=True, slots=True)
class FrontierReport:
    """Measured trade-offs and, when qualified, probabilities under a joint normal model."""

    experiment_id: str
    run_id: str
    analysis_spec_hash: str
    execution_identity_hash: str
    source_snapshot_id: str
    source_content_digest: str
    control: str
    objectives: tuple[FrontierObjective, ...]
    guardrails: tuple[FrontierGuardrail, ...]
    options: tuple[FrontierOption, ...]
    probability_reason_code: _ProbabilityReason | None = "joint_evidence_missing"
    probability_method: str | None = None
    probability_draws: int | None = None
    probability_seed: int | None = None
    max_mc_standard_error: float | None = None
    calibration_receipt_sha256: str | None = None
    assignment_integrity: IntegrityResult | None = None


def _axes(
    objectives: Sequence[FrontierObjective], guardrails: Sequence[FrontierGuardrail]
) -> tuple[FrontierObjective, ...]:
    if not isinstance(objectives, Sequence) or len(objectives) < 2:
        _raise("portfolio.frontier.objectives_invalid")
    axes = tuple(objectives)
    if any(type(axis) is not FrontierObjective for axis in axes):
        _raise("portfolio.frontier.objectives_invalid")
    metrics = {axis.metric for axis in axes}
    if len(metrics) != len(axes):
        _raise("portfolio.frontier.objectives_invalid")
    if (
        not isinstance(guardrails, Sequence)
        or len(guardrails) > 1
        or any(
            type(guardrail) is not FrontierGuardrail or guardrail.metric not in metrics
            for guardrail in guardrails
        )
    ):
        _raise("portfolio.frontier.guardrail_invalid")
    return axes


def _assigned_scope(run: RunRecord) -> tuple[SourceReadoutScope, str, IntegrityResult]:
    metadata = run.metadata
    # The whole-window randomized readout records the digest of its actual inputs.
    if (
        metadata is None
        or metadata.partial
        or metadata.coherence == "live"
        or metadata.source_content_digest is None
        or len(metadata.scope.by_source) != 1
    ):
        _raise("portfolio.frontier.run_unsupported", run_id=run.run_id)
    snapshot, source = next(iter(metadata.scope.by_source.items()))
    integrity = next(
        (
            check
            for check in source.integrity
            if check.analysis_population == "assigned" and check.randomization_grain == "unit"
        ),
        None,
    )
    scope = run.cells[0].identity.scope if run.cells else None
    if (
        scope is None
        or scope.view != "run"
        or scope.population != "assigned"
        or scope.values
        or any(cell.identity.scope != scope for cell in run.cells)
        or integrity is None
    ):
        _raise("portfolio.frontier.run_unsupported", run_id=run.run_id)
    if any(
        cell.identity.source_snapshot_id != snapshot
        or cell.identity.source_content_digest != metadata.source_content_digest
        or cell.identity.experiment_id != run.experiment_id
        or cell.provenance.run_id != run.run_id
        or cell.provenance.execution_identity_hash != run.execution_identity_hash
        for cell in run.cells
    ):
        _raise("portfolio.frontier.run_mismatch", run_id=run.run_id)
    return source, metadata.source_content_digest, integrity


def _roster(source: SourceReadoutScope, run_id: str) -> tuple[str, tuple[str, ...]]:
    rosters = tuple(roster for roster in source.rosters if roster.analysis_population == "assigned")
    if len(rosters) != 1:
        _raise("portfolio.frontier.roster_unsupported", run_id=run_id)
    (roster,) = rosters
    control = roster.control_group
    if (
        not roster.complete
        or control is None
        or control not in roster.arms
        or len(roster.arms) not in (2, 3)
        or len(set(roster.arms)) != len(roster.arms)
    ):
        _raise("portfolio.frontier.roster_unsupported", run_id=run_id)
    return control, tuple(arm for arm in roster.arms if arm != control)


def _point(
    cell: ResultCell,
    objective: FrontierObjective,
    run_id: str,
    *,
    assigned: tuple[int | None, int | None],
) -> FrontierPoint:
    key = cell.identity.key
    status, state = cell.components["sampling"]
    if (
        cell.row_kind != "lift_estimate"
        or key.kind != "arm"
        or key.estimand != "itt"
        or key.analysis_population != "assigned"
        or key.inference != "fixed"
        or cell.identity.estimator_id != "randomized.unadjusted"
        or state is None
    ):
        _raise("portfolio.frontier.run_unsupported", run_id=run_id)
    row = cell.retained_row()
    if (
        row.metric_type != "mean"
        or row.n_clusters is not None
        or row.weight_definition is not None
        or row.winsor_lower_bound is not None
        or row.winsor_upper_bound is not None
        or row.winsor_lower_percentile is not None
        or row.winsor_upper_percentile is not None
    ):
        _raise("portfolio.frontier.run_unsupported", run_id=run_id)
    if row.preferred_direction is not None and row.preferred_direction != objective.direction:
        _raise(
            "portfolio.frontier.direction_mismatch",
            metric=objective.metric,
            direction=objective.direction,
            declared=row.preferred_direction,
        )
    reason = None
    if row.abs_diff is None:
        if row.absolute_error_code is not None:
            reason = ComponentStatus(
                "unavailable",
                code=row.absolute_error_code,
                context=row.absolute_error_context or {},
            )
        elif status.state == "unavailable":
            reason = status
        else:
            reason = ComponentStatus(
                "unavailable",
                code="results.component.unavailable",
                reason="No additive estimate was retained.",
                context={"metric": objective.metric, "group_id": row.group_id},
            )
    # A skip declaration may leave this pair complete, even when another arm lost units.
    complete = None not in assigned and (row.n_control, row.n_treat) == assigned
    population = None if complete else row.population
    return FrontierPoint(objective, row.abs_diff, cell.identity, reason, population)


def _metric_points(
    run: RunRecord,
    objective: FrontierObjective,
    alternatives: tuple[str, ...],
    *,
    control: str,
    enrollment: Mapping[str, int],
) -> dict[str, FrontierPoint]:
    run_id = run.run_id
    points: dict[str, FrontierPoint] = {}
    for cell in run.cells:
        key = cell.identity.key
        if key.metric != objective.metric or key.method_role != "decision":
            continue
        arm = key.group_id
        if arm is None or arm not in alternatives or arm in points:
            _raise("portfolio.frontier.cells_unmatched", run_id=run_id, metric=objective.metric)
        points[arm] = _point(
            cell, objective, run_id, assigned=(enrollment.get(control), enrollment.get(arm))
        )
    if len(points) != len(alternatives):
        _raise("portfolio.frontier.cells_unmatched", run_id=run_id, metric=objective.metric)
    return points


@dataclass(frozen=True, slots=True)
class _Candidate:
    arm: str
    points: tuple[FrontierPoint, ...]
    oriented: _Effects
    feasible: bool | None


def _orient(value: float, direction: _Direction) -> float:
    return value if direction == "increase" else -value


def _oriented(point: FrontierPoint) -> float | None:
    if point.effect is None or point.population is not None:
        return None
    return _orient(point.effect, point.objective.direction)


def _candidate(
    arm: str, points: tuple[FrontierPoint, ...], guardrail: FrontierGuardrail | None
) -> _Candidate:
    oriented = tuple(_oriented(point) for point in points)
    feasible = None
    if guardrail is None:
        feasible = True
    else:
        point, value = next(
            (point, value)
            for point, value in zip(points, oriented, strict=True)
            if point.objective.metric == guardrail.metric
        )
        if value is not None:
            feasible = value >= _orient(guardrail.bound, point.objective.direction)
    return _Candidate(arm, points, oriented, feasible)


def _dominates(peer: _Effects, candidate: _Effects) -> bool | None:
    better = False
    missing = False
    for other, current in zip(peer, candidate, strict=True):
        if other is None or current is None:
            missing = True
        elif other < current:
            return False
        elif other > current:
            better = True
    return None if missing else better


def _frontier_membership(
    candidate: _Candidate, candidates: tuple[_Candidate, ...]
) -> tuple[bool | None, tuple[str, ...]]:
    if candidate.feasible is False:
        return False, ()
    if candidate.feasible is None or None in candidate.oriented:
        return None, ()
    dominated_by = []
    unresolved = False
    for peer in candidates:
        if peer.arm == candidate.arm or peer.feasible is False:
            continue
        dominance = _dominates(peer.oriented, candidate.oriented)
        if dominance is True and peer.feasible is True:
            dominated_by.append(peer.arm)
        elif dominance is not False:
            unresolved = True
    if dominated_by:
        return False, tuple(dominated_by)
    return (None if unresolved else True), ()


def observed_frontier(
    effects: RunResult,
    *,
    objectives: Sequence[FrontierObjective],
    guardrails: Sequence[FrontierGuardrail] = (),
) -> FrontierReport:
    """Compare measured trade-offs without inferring joint probabilities.

    Args:
        effects: One whole-window, fixed-time result from :func:`increment.run`.
        objectives: At least two named mean metrics, in the desired display order.
        guardrails: At most one bound in the original units of an objective's effect.

    Returns:
        FrontierReport: The named control and alternatives, with observed effects,
            feasibility, membership in the observed frontier, and the original assignment check.
    """
    if type(effects) is not RunResult:
        _raise("portfolio.frontier.run_required")
    return frontier(effects, objectives=objectives, guardrails=guardrails)


def _observed(
    run: RunRecord,
    axes: tuple[FrontierObjective, ...],
    bounds: tuple[FrontierGuardrail, ...],
) -> FrontierReport:
    source, digest, integrity = _assigned_scope(run)
    control, alternatives = _roster(source, run.run_id)
    enrollment = integrity.observed or {}
    points = tuple(
        _metric_points(run, axis, alternatives, control=control, enrollment=enrollment)
        for axis in axes
    )
    bound = bounds[0] if bounds else None
    candidates = (
        _candidate(control, tuple(FrontierPoint(axis, 0.0, None) for axis in axes), bound),
        *(_candidate(arm, tuple(metric[arm] for metric in points), bound) for arm in alternatives),
    )
    options = []
    for candidate in candidates:
        nondominated, dominated_by = _frontier_membership(candidate, candidates)
        options.append(
            FrontierOption(
                candidate.arm, candidate.points, candidate.feasible, nondominated, dominated_by
            )
        )
    return FrontierReport(
        experiment_id=run.experiment_id,
        run_id=run.run_id,
        analysis_spec_hash=run.analysis_spec_hash,
        execution_identity_hash=run.execution_identity_hash,
        source_snapshot_id=source.source_snapshot_id,
        source_content_digest=digest,
        control=control,
        objectives=axes,
        guardrails=bounds,
        options=tuple(options),
        assignment_integrity=integrity,
    )


def _qualification(
    joint: JointCapture, bound: tuple[int, float] | None
) -> tuple[_ProbabilityReason | None, str | None]:
    planned = joint.protocol.planned_counts
    if planned is None:
        return "planned_enrollment_missing", None
    planned_by_arm = dict(planned)
    observed = tuple(count for _, count in joint.counts)
    planned_sizes = tuple(planned_by_arm[arm] for arm in joint.arms)
    if min(*observed, *planned_sizes) < 200:
        return "too_few_paired_units", None
    if not joint.protocol.approximately_normal:
        return "normal_approximation_not_declared", None
    minimum = min(observed)
    ratio = observed[0] // minimum
    planned_min = min(planned_sizes)
    if (
        minimum not in (200, 1000)
        or ratio not in (1, 4)
        or observed != (ratio * minimum, *((minimum,) * (len(observed) - 1)))
        or planned_sizes != (ratio * planned_min, *((planned_min,) * (len(observed) - 1)))
    ):
        return "calibration_profile_unmatched", None
    margin: float | None = None
    if bound is not None:
        dimension, value = bound
        typical = joint.protocol.planning_standard_errors
        if value == 0:
            margin = 0.0
        elif typical is not None and isclose(value, typical[dimension], rel_tol=1e-12):
            margin = 1.0
        else:
            return "calibration_profile_unmatched", None
    calibration = _calibration()
    if calibration is None:
        return "calibration_receipt_unavailable", None
    reason = (
        None
        if (minimum, ratio, margin, len(observed) - 1) in calibration.qualified
        else "calibration_profile_not_qualified"
    )
    return reason, calibration.receipt_sha256


def _forecast_inputs_nd(
    effects: tuple[tuple[float, ...], ...] | _FloatArray,
    covariance: tuple[tuple[float, ...], ...] | _FloatArray,
    *,
    columns: tuple[int, ...],
    signs: tuple[float, ...],
    observed: tuple[int, ...],
    planned: tuple[int, ...] | None,
    approximately_normal: bool,
    has_guardrail: bool,
) -> tuple[_FloatArray, _FloatArray] | None:
    if (
        len(columns) != 3
        or len(effects) != 1
        or len(effects[0]) != 3
        or observed != (1000, 1000)
        or planned != observed
        or not approximately_normal
        or has_guardrail
    ):
        return None
    directions = np.asarray(signs)
    oriented = np.asarray(covariance)[np.ix_(columns, columns)]
    oriented *= directions[:, None] * directions
    if not _matches_nd_covariance(oriented):
        return None
    return np.asarray(effects)[:, columns] * directions, oriented


def _with_probabilities_nd(joint: JointCapture, report: FrontierReport) -> FrontierReport:
    planned = dict(joint.protocol.planned_counts or ())
    positions = {metric: column for column, metric in enumerate(joint.protocol.metrics)}
    admitted = _forecast_inputs_nd(
        joint.effects,
        joint.covariance,
        columns=tuple(positions[axis.metric] for axis in report.objectives),
        signs=tuple(_orient(1.0, axis.direction) for axis in report.objectives),
        observed=tuple(count for _, count in joint.counts),
        planned=tuple(planned[arm] for arm in joint.arms) if planned else None,
        approximately_normal=joint.protocol.approximately_normal,
        has_guardrail=bool(report.guardrails),
    )
    if admitted is None:
        return replace(report, probability_reason_code="calibration_profile_unmatched")
    calibration = _calibration_nd()
    if calibration is None:
        return replace(report, probability_reason_code="calibration_receipt_unavailable")
    if not calibration.qualified:
        return replace(
            report,
            probability_reason_code="calibration_profile_not_qualified",
            calibration_receipt_sha256=calibration.receipt_sha256,
        )
    return _attach_probabilities(
        joint,
        report,
        pareto_probabilities_nd(*admitted, guardrail=None),
        method=PARETO_ND_METHOD,
        receipt=calibration.receipt_sha256,
    )


def _with_probabilities(joint: JointCapture, report: FrontierReport) -> FrontierReport:
    metrics = joint.protocol.metrics
    if len(metrics) > 2:
        return _with_probabilities_nd(joint, report)
    columns = tuple(metrics.index(axis.metric) for axis in report.objectives)
    limit = None
    if report.guardrails:
        (constraint,) = report.guardrails
        objective = next(axis for axis in report.objectives if axis.metric == constraint.metric)
        limit = metrics.index(constraint.metric), _orient(constraint.bound, objective.direction)
    reason, receipt = _qualification(joint, limit)
    if reason is not None:
        return replace(report, probability_reason_code=reason, calibration_receipt_sha256=receipt)
    signs = np.array([_orient(1.0, axis.direction) for axis in report.objectives])
    positions = [2 * arm + column for arm in range(len(joint.arms) - 1) for column in columns]
    mean = np.asarray(joint.effects)[:, columns] * signs
    directions = np.tile(signs, len(joint.arms) - 1)
    covariance = np.asarray(joint.covariance)[np.ix_(positions, positions)]
    covariance *= directions[:, None] * directions
    guard = None if limit is None else (columns.index(limit[0]), limit[1])
    forecast = pareto_probabilities(mean, covariance, guardrail=guard)
    return _attach_probabilities(joint, report, forecast, method=PARETO_METHOD, receipt=receipt)


def _attach_probabilities(
    joint: JointCapture,
    report: FrontierReport,
    forecast: ParetoProbabilities,
    *,
    method: str,
    receipt: str | None,
) -> FrontierReport:
    by_arm = dict(
        zip(
            joint.arms,
            zip(forecast.feasible, forecast.feasible_and_nondominated, strict=True),
            strict=True,
        )
    )
    return replace(
        report,
        options=tuple(
            replace(
                option,
                probability_feasible=by_arm[option.arm][0],
                probability_feasible_and_nondominated=by_arm[option.arm][1],
            )
            for option in report.options
        ),
        probability_reason_code=None,
        probability_method=method,
        probability_draws=PARETO_DRAWS if forecast.max_mc_standard_error else 0,
        probability_seed=PARETO_SEED,
        max_mc_standard_error=forecast.max_mc_standard_error,
        calibration_receipt_sha256=receipt,
    )


def frontier(
    effects: RunResult | JointCapture,
    *,
    objectives: Sequence[FrontierObjective],
    guardrails: Sequence[FrontierGuardrail] = (),
) -> FrontierReport:
    """Compare measured effects; add probabilities only for a verified, qualified paired capture."""
    axes = _axes(objectives, guardrails)
    bounds = tuple(guardrails)
    if isinstance(effects, JointCapture):
        captured = set(effects.protocol.metrics)
        unmatched = next((axis.metric for axis in axes if axis.metric not in captured), None)
        if unmatched is not None:
            _raise(
                "portfolio.frontier.cells_unmatched", run_id=effects.run.run_id, metric=unmatched
            )
        return _with_probabilities(effects, _observed(effects.run, axes, bounds))
    if type(effects) is not RunResult:
        _raise("portfolio.frontier.run_required")
    if effects.cells != effects.run.cells:
        _raise("portfolio.frontier.run_mismatch", run_id=effects.run.run_id)
    return _observed(effects.run, axes, bounds)
