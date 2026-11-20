"""Describe trade-offs in the additive effects of assigned alternatives."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from increment import RunResult
from increment.errors import InvalidRequestError, raiser, refusals
from increment.result_envelope import ComponentStatus

if TYPE_CHECKING:
    from increment.estimation.readout_types import SourceReadoutScope
    from increment.kernel.contracts import CellIdentity
    from increment.result_envelope import ResultCell

_REFUSALS = refusals(
    InvalidRequestError,
    {
        "portfolio.frontier.objectives_invalid": (
            "Supply two FrontierObjective objects for different metric names."
        ),
        "portfolio.frontier.guardrail_invalid": (
            "Supply at most one FrontierGuardrail, on one of the two objective metrics."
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
_Effects = tuple[float | None, float | None]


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
    points: tuple[FrontierPoint, FrontierPoint]
    feasible: bool | None
    nondominated: bool | None
    dominated_by: tuple[str, ...]
    probability_feasible: None = None
    probability_feasible_and_nondominated: None = None


@dataclass(frozen=True, slots=True)
class FrontierReport:
    """Measured trade-offs against the named control, without joint probabilities."""

    experiment_id: str
    run_id: str
    analysis_spec_hash: str
    execution_identity_hash: str
    source_snapshot_id: str
    source_content_digest: str
    control: str
    objectives: tuple[FrontierObjective, FrontierObjective]
    guardrails: tuple[FrontierGuardrail, ...]
    options: tuple[FrontierOption, ...]
    probability_reason_code: Literal["joint_evidence_missing"] = "joint_evidence_missing"


def _axes(
    objectives: Sequence[FrontierObjective], guardrails: Sequence[FrontierGuardrail]
) -> tuple[FrontierObjective, FrontierObjective]:
    if not isinstance(objectives, Sequence) or len(objectives) != 2:
        _raise("portfolio.frontier.objectives_invalid")
    first, second = objectives
    if (
        type(first) is not FrontierObjective
        or type(second) is not FrontierObjective
        or first.metric == second.metric
    ):
        _raise("portfolio.frontier.objectives_invalid")
    if (
        not isinstance(guardrails, Sequence)
        or len(guardrails) > 1
        or any(
            type(guardrail) is not FrontierGuardrail
            or guardrail.metric not in (first.metric, second.metric)
            for guardrail in guardrails
        )
    ):
        _raise("portfolio.frontier.guardrail_invalid")
    return first, second


def _assigned_scope(effects: RunResult) -> tuple[SourceReadoutScope, str]:
    run = effects.run
    if effects.cells != run.cells:
        _raise("portfolio.frontier.run_mismatch", run_id=run.run_id)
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
    scope = run.cells[0].identity.scope if run.cells else None
    if (
        scope is None
        or scope.view != "run"
        or scope.population != "assigned"
        or scope.values
        or any(cell.identity.scope != scope for cell in run.cells)
        or not any(
            check.analysis_population == "assigned" and check.randomization_grain == "unit"
            for check in source.integrity
        )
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
    return source, metadata.source_content_digest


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
    effects: RunResult,
    objective: FrontierObjective,
    alternatives: tuple[str, ...],
    *,
    control: str,
    enrollment: Mapping[str, int],
) -> dict[str, FrontierPoint]:
    run_id = effects.run.run_id
    points: dict[str, FrontierPoint] = {}
    for cell in effects.cells:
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
    points: tuple[FrontierPoint, FrontierPoint]
    oriented: _Effects
    feasible: bool | None


def _orient(value: float, direction: _Direction) -> float:
    return value if direction == "increase" else -value


def _oriented(point: FrontierPoint) -> float | None:
    if point.effect is None or point.population is not None:
        return None
    return _orient(point.effect, point.objective.direction)


def _candidate(
    arm: str, points: tuple[FrontierPoint, FrontierPoint], guardrail: FrontierGuardrail | None
) -> _Candidate:
    first, second = points
    oriented = (_oriented(first), _oriented(second))
    feasible = None
    if guardrail is None:
        feasible = True
    else:
        index = 0 if first.objective.metric == guardrail.metric else 1
        point, value = points[index], oriented[index]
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
        objectives: Two named mean metrics, in the desired display order.
        guardrails: At most one bound in the original units of an objective's effect.

    Returns:
        FrontierReport: The named control and alternatives, with observed effects,
            feasibility, and membership in the observed frontier.
    """
    if type(effects) is not RunResult:
        _raise("portfolio.frontier.run_required")
    axes = _axes(objectives, guardrails)
    source, digest = _assigned_scope(effects)
    run = effects.run
    control, alternatives = _roster(source, run.run_id)
    enrollment = (
        next(
            (
                check.observed
                for check in source.integrity
                if check.analysis_population == "assigned" and check.randomization_grain == "unit"
            ),
            None,
        )
        or {}
    )
    first, second = axes
    first_points = _metric_points(
        effects, first, alternatives, control=control, enrollment=enrollment
    )
    second_points = _metric_points(
        effects, second, alternatives, control=control, enrollment=enrollment
    )
    bounds = tuple(guardrails)
    bound = bounds[0] if bounds else None
    candidates = (
        _candidate(
            control, (FrontierPoint(first, 0.0, None), FrontierPoint(second, 0.0, None)), bound
        ),
        *(_candidate(arm, (first_points[arm], second_points[arm]), bound) for arm in alternatives),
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
    )
