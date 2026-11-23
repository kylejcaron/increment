"""Measure fixed-horizon effects of assigned bundles or decision policies."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, Literal, cast

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints

import increment
from increment.declarations import IntegrityResult
from increment.errors import InvalidRequestError, raiser, refusals

if TYPE_CHECKING:
    from increment.estimation.results import LiftEstimate

_REFUSALS = refusals(
    InvalidRequestError,
    {
        "portfolio.impact.comparator_mismatch": (
            "The assigned conditions cannot answer {estimand!r}. Supply a bundle and its"
            " holdout, or two distinct decision policies for a policy comparison."
        ),
        "portfolio.impact.unsupported_design": (
            "Impact measurement requires independent random assignment and no spillover"
            " between assigned units. Use a design that accounts for their dependence."
        ),
        "portfolio.impact.invalid_window": (
            "Protocol {protocol_id!r} must be registered before the outcome window; set"
            " a later window end and assign every unit between registration and window start."
        ),
        "portfolio.impact.duplicate_unit": (
            "Unit {unit_id!r} appears twice in the {records}. Supply one row per assigned unit."
        ),
        "portfolio.impact.measurement_mismatch": (
            "Outcome for {unit_id!r} does not match the protocol and assigned units."
            " Supply the outcome for one original assigned unit over that protocol's window."
        ),
        "portfolio.impact.missing_roster": "No assigned units are recorded. Supply the original roster.",
        "portfolio.impact.missing_arm": (
            "One of the two assigned groups has no units. Supply both groups' assignment records."
        ),
        "portfolio.impact.missing_outcomes": (
            "Some assigned units lack outcomes. Supply one measured outcome for every assigned unit."
        ),
        "portfolio.impact.additive_interval_unavailable": (
            "The randomized mean analysis did not return an additive interval."
        ),
    },
)
_raise = raiser(_REFUSALS)


def _utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


_Time = Annotated[AwareDatetime, AfterValidator(_utc)]
_Text = Annotated[str, StringConstraints(min_length=1)]
_Finite = Annotated[float, Field(strict=True, allow_inf_nan=False)]
_Estimand = Literal["bundle_itt", "decision_policy_itt"]
_Group = Literal["intervention", "control"]
_GroupCounts = tuple[int, int, int]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ImpactCondition(_Record):
    """One named version of a bundle, holdout or decision policy as assigned."""

    kind: Literal["bundle", "holdout", "ship_policy"]
    name: _Text
    version: _Text


class ImpactAssignment(_Record):
    """The original randomized group for one eligible unit."""

    unit_id: _Text
    group: _Group
    assigned_at: _Time


class ImpactOutcome(_Record):
    """The outcome for one assigned unit over the identified protocol's window."""

    protocol_id: _Text
    unit_id: _Text
    value: _Finite


class _Comparison(_Record):
    protocol_id: _Text
    estimand: _Estimand
    population: _Text
    assignment_unit: _Text
    outcome: _Text
    outcome_unit: _Text
    window_start: _Time
    window_end: _Time
    intervention: ImpactCondition
    control: ImpactCondition


class ImpactProtocol(_Comparison):
    """The registered impact comparison and its original eligible assignments."""

    registered_at: _Time
    allocation_scheme: _Text
    intervention_probability: Annotated[_Finite, Field(gt=0, lt=1)]
    no_interference: bool
    assignments: tuple[ImpactAssignment, ...] = ()


class ImpactReport(_Comparison):
    """The effect per assigned unit, or why the comparison could not be estimated."""

    n_intervention: int
    n_control: int
    n_measured: int
    status: Literal["estimated", "not_identified", "unavailable"]
    reason_code: str | None = None
    effect: _Finite | None = None
    standard_error: _Finite | None = None
    lower: _Finite | None = None
    upper: _Finite | None = None
    confidence_level: _Finite | None = None
    assignment_integrity: IntegrityResult | None = None


def _check_design(protocol: ImpactProtocol) -> None:
    if protocol.estimand == "bundle_itt":
        comparable = protocol.intervention.kind == "bundle" and protocol.control.kind == "holdout"
    else:
        comparable = (
            protocol.intervention.kind == protocol.control.kind == "ship_policy"
            and protocol.intervention != protocol.control
        )
    if not comparable:
        _raise("portfolio.impact.comparator_mismatch", estimand=protocol.estimand)
    if protocol.allocation_scheme != "independent" or not protocol.no_interference:
        _raise("portfolio.impact.unsupported_design")
    if not protocol.registered_at < protocol.window_start < protocol.window_end:
        _raise("portfolio.impact.invalid_window", protocol_id=protocol.protocol_id)


def _match(
    protocol: ImpactProtocol, assigned_outcomes: Iterable[ImpactOutcome]
) -> tuple[dict[str, float], _GroupCounts]:
    control = 0
    assigned: set[str] = set()
    for row in protocol.assignments:
        if not protocol.registered_at <= row.assigned_at <= protocol.window_start:
            _raise("portfolio.impact.invalid_window", protocol_id=protocol.protocol_id)
        if row.unit_id in assigned:
            _raise(
                "portfolio.impact.duplicate_unit", unit_id=row.unit_id, records="assignment roster"
            )
        assigned.add(row.unit_id)
        control += row.group == "control"

    outcomes: dict[str, float] = {}
    for outcome in assigned_outcomes:
        if outcome.protocol_id != protocol.protocol_id or outcome.unit_id not in assigned:
            _raise("portfolio.impact.measurement_mismatch", unit_id=outcome.unit_id)
        if outcome.unit_id in outcomes:
            _raise("portfolio.impact.duplicate_unit", unit_id=outcome.unit_id, records="outcomes")
        outcomes[outcome.unit_id] = outcome.value
    return outcomes, (len(assigned) - control, control, len(outcomes))


def _estimate(
    protocol: ImpactProtocol, outcomes: dict[str, float]
) -> tuple[LiftEstimate, IntegrityResult | None]:
    import pyarrow as pa

    low, high = min(outcomes.values()), max(outcomes.values())
    # Sterbenz's lemma gives an exact common shift in this same-sign range.
    # Translate before forming means so their rounding cannot erase the contrast.
    origin = low if (0 < low and high * 0.5 <= low) or (high < 0 and high <= low * 0.5) else 0.0
    frame = pa.table(
        {
            "unit": pa.array(row.unit_id for row in protocol.assignments),
            "group": pa.array(row.group for row in protocol.assignments),
            "outcome": pa.array(outcomes[row.unit_id] - origin for row in protocol.assignments),
        }
    )
    probability = protocol.intervention_probability
    experiment, reader = increment.from_frame(
        frame,
        shape="summary",
        unit="unit",
        group="group",
        metrics={"outcome": "mean"},
        experiment_id=protocol.protocol_id,
        design=increment.Randomized(
            control_group="control",
            allocation={"control": 1 - probability, "intervention": probability},
            allocation_scheme="independent",
        ),
    )
    result = increment.run(experiment, reader)
    (retained,) = result.readout()
    row = cast("LiftEstimate", retained)
    metadata = result.metadata
    snapshot = row.source_snapshot_id
    source = metadata.scope.by_source.get(snapshot) if metadata and snapshot is not None else None
    if source is None:
        return row, None
    return row, next(
        (
            check
            for check in source.integrity
            if check.analysis_population == "assigned" and check.randomization_grain == "unit"
        ),
        None,
    )


def measure_impact(
    protocol: ImpactProtocol, assigned_outcomes: Iterable[ImpactOutcome]
) -> ImpactReport:
    """Measure an additive mean contrast over every originally assigned unit.

    Args:
        protocol: Frozen comparison and authoritative eligible assignment roster.
        assigned_outcomes: One finite outcome per assigned unit over the protocol's window.

    Returns:
        ImpactReport: Assigned-arm difference with an approximate fixed-horizon interval,
            or numeric nulls with the reason the comparison is not available. Includes the
            native assignment check when available.
    """
    _check_design(protocol)
    outcomes, (intervention, control, measured) = _match(protocol, assigned_outcomes)
    absent = None
    if not (intervention or control):
        absent = "portfolio.impact.missing_roster"
    elif not (intervention and control):
        absent = "portfolio.impact.missing_arm"
    elif measured != intervention + control:
        absent = "portfolio.impact.missing_outcomes"

    row, integrity = _estimate(protocol, outcomes) if absent is None else (None, None)
    reason = absent
    if row is not None:
        reason = row.sampling_reason_code
        if reason is None and (row.abs_lb is None or row.abs_ub is None or row.abs_alpha is None):
            reason = "portfolio.impact.additive_interval_unavailable"
    return ImpactReport(
        protocol_id=protocol.protocol_id,
        estimand=protocol.estimand,
        population=protocol.population,
        assignment_unit=protocol.assignment_unit,
        outcome=protocol.outcome,
        outcome_unit=protocol.outcome_unit,
        window_start=protocol.window_start,
        window_end=protocol.window_end,
        intervention=protocol.intervention,
        control=protocol.control,
        n_intervention=intervention,
        n_control=control,
        n_measured=measured,
        status="not_identified" if absent else "unavailable" if reason else "estimated",
        reason_code=reason,
        effect=None if row is None else row.abs_diff,
        standard_error=None if row is None else row.abs_se,
        lower=None if row is None else row.abs_lb,
        upper=None if row is None else row.abs_ub,
        confidence_level=None if row is None or row.abs_alpha is None else 1 - row.abs_alpha,
        assignment_integrity=integrity,
    )
