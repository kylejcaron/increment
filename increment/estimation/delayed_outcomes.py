"""Restricted mean event-free time for independent units at a fixed horizon."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from fractions import Fraction
from itertools import groupby
from math import hypot, isfinite, log, sqrt, ulp
from operator import attrgetter
from sys import float_info
from typing import Literal

from pydantic import BaseModel, ConfigDict
from scipy.special import ndtri_exp

from increment.errors import CodedModel, InvalidRequestError, raiser, refusals

_REFUSALS = refusals(
    InvalidRequestError,
    {
        "estimation.delayed_outcomes.invalid_horizon": (
            "Supply a finite, positive elapsed-time horizon."
        ),
        "estimation.delayed_outcomes.invalid_alpha": "Supply alpha strictly between 0 and 1.",
        "estimation.delayed_outcomes.invalid_arms": "Name two distinct, nonempty assigned arms.",
        "estimation.delayed_outcomes.invalid_unit": (
            "Row {index} needs an assigned unit ID and a finite, nonnegative elapsed duration."
        ),
        "estimation.delayed_outcomes.duplicate_unit": (
            "Assigned unit {unit_id!r} occurs more than once. Supply one row per assigned unit."
        ),
        "estimation.delayed_outcomes.unknown_arm": (
            "Assigned unit {unit_id!r} belongs to {arm!r}, not to the declared arms."
        ),
        "estimation.delayed_outcomes.empty_arm": "No assigned units were supplied for {arm!r}.",
        "estimation.delayed_outcomes.insufficient_followup": (
            "Arm {arm!r} lost all observed follow-up at {last_duration}, before horizon {horizon}, "
            "with positive estimated survival."
        ),
        "estimation.delayed_outcomes.numeric_range": (
            "Arm {arm!r} has a restricted mean or variance outside the numeric range at horizon "
            "{horizon}. Rescale elapsed time and horizon in the same units."
        ),
    },
)
_raise = raiser(_REFUSALS)

# A small event count is a reason to abstain, not a coverage guarantee above the cutoff.
_MIN_INFORMATIVE_EVENTS = 10

_IntervalReason = Literal[
    "no_estimated_variability", "too_few_events", "interval_not_representable"
]


class EventTimeUnit(CodedModel, BaseModel):
    """One assigned unit's elapsed time to an observed event or to right censoring."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    unit_id: str
    arm: str
    duration: float
    event_observed: bool


class DelayedOutcomeArm(BaseModel):
    """Assigned count, restricted mean, variance, and events contributing to variance."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    arm: str
    n: int
    restricted_mean: float
    greenwood_variance: float
    informative_events: int


class DelayedOutcomeEffect(BaseModel):
    """Treatment minus control in elapsed-time units, with an optional approximate interval."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    horizon: float
    alpha: float
    control: DelayedOutcomeArm
    treatment: DelayedOutcomeArm
    effect: float
    interval: tuple[float, float] | None
    interval_method: Literal["normal_greenwood_approximate"] | None
    interval_unavailable_reason: _IntervalReason | None


def _by_arm(
    units: Sequence[EventTimeUnit], control: str, treatment: str, horizon: float
) -> tuple[dict[str, list[EventTimeUnit]], float]:
    arms: dict[str, list[EventTimeUnit]] = {control: [], treatment: []}
    seen: set[str] = set()
    origin = horizon
    for index, unit in enumerate(units):
        if (
            not isinstance(unit, EventTimeUnit)
            or not unit.unit_id.strip()
            or not isfinite(unit.duration)
            or unit.duration < 0
        ):
            _raise("estimation.delayed_outcomes.invalid_unit", index=index)
        if unit.unit_id in seen:
            _raise("estimation.delayed_outcomes.duplicate_unit", unit_id=unit.unit_id)
        if unit.arm not in arms:
            _raise("estimation.delayed_outcomes.unknown_arm", unit_id=unit.unit_id, arm=unit.arm)
        seen.add(unit.unit_id)
        arms[unit.arm].append(unit)
        if unit.event_observed and unit.duration < origin:
            origin = unit.duration
    for arm, rows in arms.items():
        if not rows:
            _raise("estimation.delayed_outcomes.empty_arm", arm=arm)
    return arms, origin


def _restricted_moments(
    steps: list[tuple[float, float]], terminal_area: float
) -> tuple[float, float]:
    tail = terminal_area
    correction = 0.0
    contributions = []
    for preceding_area, weight in reversed(steps):
        # Greenwood uses the area after each event, without subtracting large totals.
        if weight:
            contributions.append(tail * weight)
        term = preceding_area - correction
        updated = tail + term
        correction = (updated - tail) - term
        tail = updated
    # Scale each area before squaring; the areas squared need not be representable.
    sd = hypot(*contributions)
    return tail, sd * sd


def _risk_sets(rows: list[EventTimeUnit], horizon: float) -> Iterator[tuple[float, int, int, int]]:
    at_risk = len(rows)
    for duration, ties in groupby(rows, key=attrgetter("duration")):
        if duration >= horizon:
            break
        removed = events = 0
        for unit in ties:
            removed += 1
            events += unit.event_observed
        yield duration, at_risk, events, removed
        at_risk -= removed


def _estimate_arm(
    rows: list[EventTimeUnit], arm: str, horizon: float, origin: float
) -> tuple[DelayedOutcomeArm, float]:
    rows.sort(key=attrgetter("duration"))
    survival = 1.0
    previous_event = origin
    informative_events = 0
    steps: list[tuple[float, float]] = []
    for duration, at_risk, events, removed in _risk_sets(rows, horizon):
        if events:
            area = (duration - previous_event) * survival
            previous_event = duration
            # Resolve events using the full risk set, then remove tied censors.
            survivors = at_risk - events
            if survivors == 0:
                steps.append((area, 0.0))
                survival = 0.0
                break
            steps.append((area, sqrt((events / at_risk) / survivors)))
            survival *= survivors / at_risk
            informative_events += events
        if at_risk == removed:
            _raise(
                "estimation.delayed_outcomes.insufficient_followup",
                arm=arm,
                last_duration=duration,
                horizon=horizon,
            )
    centered_mean, variance = _restricted_moments(steps, (horizon - previous_event) * survival)
    mean = origin + centered_mean
    if not isfinite(mean) or not isfinite(variance) or (informative_events and variance == 0):
        _raise("estimation.delayed_outcomes.numeric_range", arm=arm, horizon=horizon)
    return (
        DelayedOutcomeArm(
            arm=arm,
            n=len(rows),
            restricted_mean=mean,
            greenwood_variance=variance,
            informative_events=informative_events,
        ),
        centered_mean,
    )


def _exact_centered_mean(rows: list[EventTimeUnit], horizon: float, origin: float) -> Fraction:
    # At an event the Kaplan–Meier factor is an exact ratio of risk counts.
    # Keep the durations exact too so a short interval is not lost next to a long one.
    area, survival, previous = Fraction(0), Fraction(1), Fraction(origin)
    for duration, at_risk, events, _ in _risk_sets(rows, horizon):
        if events:
            event = Fraction(duration)
            area += (event - previous) * survival
            if at_risk == events:
                return area
            survival *= Fraction(at_risk - events, at_risk)
            previous = event
    return area + (Fraction(horizon) - previous) * survival


def _normal_interval(
    control: DelayedOutcomeArm, treatment: DelayedOutcomeArm, effect: float, alpha: float
) -> tuple[tuple[float, float] | None, _IntervalReason | None]:
    if control.greenwood_variance == 0 or treatment.greenwood_variance == 0:
        return None, "no_estimated_variability"
    if min(control.informative_events, treatment.informative_events) < _MIN_INFORMATIVE_EVENTS:
        return None, "too_few_events"
    z = -float(ndtri_exp(log(alpha) - log(2)))
    se = hypot(sqrt(control.greenwood_variance), sqrt(treatment.greenwood_variance))
    radius = z * se
    lower, upper = effect - radius, effect + radius
    if not (isfinite(lower) and lower < effect < upper and isfinite(upper)):
        return None, "interval_not_representable"
    return (lower, upper), None


def estimate_delayed_outcome(
    units: Sequence[EventTimeUnit],
    *,
    horizon: float,
    control: str,
    treatment: str,
    alpha: float = 0.05,
) -> DelayedOutcomeEffect:
    """Estimate the difference in expected time without an event up to ``horizon``.

    Use independent randomized units and independent right censoring within each
    arm. Include every assigned unit with an observed duration, including early
    censors. Choose the horizon and event definition before seeing outcomes.

    Args:
        units: One observed event or right-censor time per assigned unit.
        horizon: Finite positive elapsed time, in the same units as the records.
        control: Control arm label.
        treatment: Treatment arm label, distinct from control.
        alpha: Two-sided interval error level, strictly between zero and one.

    Returns:
        Arm estimates and their treatment-minus-control contrast. Normal bounds
        using Greenwood variances are approximate and may be unavailable.

    Raises:
        InvalidRequestError: The request, roster, follow-up, or numeric range does
            not support the specified estimate.
    """
    if (
        not isinstance(horizon, (int, float))
        or isinstance(horizon, bool)
        or not 0 < horizon <= float_info.max
    ):
        _raise("estimation.delayed_outcomes.invalid_horizon")
    if not isinstance(alpha, (int, float)) or not 0 < alpha < 1:
        _raise("estimation.delayed_outcomes.invalid_alpha")
    if not (
        isinstance(control, str)
        and control.strip()
        and isinstance(treatment, str)
        and treatment.strip()
        and control != treatment
    ):
        _raise("estimation.delayed_outcomes.invalid_arms")
    horizon = float(horizon)
    arms, origin = _by_arm(units, control, treatment, horizon)
    c_rows, t_rows = arms[control], arms[treatment]
    c, c_centered = _estimate_arm(c_rows, control, horizon, origin)
    t, t_centered = _estimate_arm(t_rows, treatment, horizon, origin)
    # Shared event-free time cancels at the common origin. Recompute when
    # the remaining arm areas nearly cancel, rounding only their difference.
    effect = t_centered - c_centered
    if abs(effect) <= 4096 * max(ulp(c_centered), ulp(t_centered)):
        effect = float(
            _exact_centered_mean(t_rows, horizon, origin)
            - _exact_centered_mean(c_rows, horizon, origin)
        )
    interval, reason = _normal_interval(c, t, effect, alpha)
    return DelayedOutcomeEffect(
        horizon=horizon,
        alpha=alpha,
        control=c,
        treatment=t,
        effect=effect,
        interval=interval,
        interval_method="normal_greenwood_approximate" if interval is not None else None,
        interval_unavailable_reason=reason,
    )
