"""Restricted mean event-free time for independent units at a fixed horizon."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from itertools import groupby
from math import fsum, hypot, isfinite, log, sqrt
from operator import attrgetter
from sys import float_info
from typing import Literal, NamedTuple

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


class _EventStep(NamedTuple):
    """Survival immediately after an event group and its Greenwood weight."""

    duration: float
    survival: float
    weight: float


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
    steps: list[_EventStep], horizon: float, origin: float
) -> tuple[float, float]:
    end = horizon
    tail = correction = 0.0
    contributions = []
    for duration, survival, weight in reversed(steps):
        term = (end - duration) * survival - correction
        updated = tail + term
        correction = (updated - tail) - term
        tail = updated
        # Greenwood uses the area after each event, without subtracting large totals.
        if weight:
            contributions.append(tail * weight)
        end = duration
    # Scale each area before squaring; the areas squared need not be representable.
    sd = hypot(*contributions)
    return tail + ((end - origin) - correction), sd * sd


def _estimate_arm(
    rows: list[EventTimeUnit], arm: str, horizon: float, origin: float
) -> tuple[DelayedOutcomeArm, list[_EventStep]]:
    duration_key = attrgetter("duration")
    rows.sort(key=duration_key)
    at_risk = len(rows)
    survival = survival_at_censor = 1.0
    risk_at_censor = at_risk
    informative_events = 0
    steps: list[_EventStep] = []
    for duration, ties in groupby(rows, key=duration_key):
        if duration >= horizon:
            break
        removed = events = 0
        for unit in ties:
            removed += 1
            events += unit.event_observed
        if events:
            # Resolve events using the full risk set, then remove tied censors.
            survivors = at_risk - events
            if survivors == 0:
                steps.append(_EventStep(duration, 0.0, 0.0))
                break
            # Between censors, successive risk-set ratios telescope.
            survival = survival_at_censor * (survivors / risk_at_censor)
            steps.append(_EventStep(duration, survival, sqrt((events / at_risk) / survivors)))
            informative_events += events
        at_risk -= removed
        if at_risk == 0:
            _raise(
                "estimation.delayed_outcomes.insufficient_followup",
                arm=arm,
                last_duration=duration,
                horizon=horizon,
            )
        if removed > events:
            survival_at_censor = survival
            risk_at_censor = at_risk
    centered_mean, variance = _restricted_moments(steps, horizon, origin)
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
        steps,
    )


def _contrast_areas(
    control: list[_EventStep], treatment: list[_EventStep], horizon: float
) -> Iterator[float]:
    """Integrate the survival difference over the combined event times."""
    end = _EventStep(horizon, 0.0, 0.0)
    control_steps, treatment_steps = iter(control), iter(treatment)
    c, t = next(control_steps, end), next(treatment_steps, end)
    control_survival = treatment_survival = 1.0
    start = 0.0
    while True:
        stop = min(c.duration, t.duration)
        if treatment_survival != control_survival:
            yield (stop - start) * (treatment_survival - control_survival)
        if stop == horizon:
            return
        if c.duration == stop:
            control_survival = c.survival
            c = next(control_steps, end)
        if t.duration == stop:
            treatment_survival = t.survival
            t = next(treatment_steps, end)
        start = stop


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
    c, c_steps = _estimate_arm(arms[control], control, horizon, origin)
    t, t_steps = _estimate_arm(arms[treatment], treatment, horizon, origin)
    # Cancel shared survival before forming areas, not after rounding the arm means.
    effect = fsum(_contrast_areas(c_steps, t_steps, horizon))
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
