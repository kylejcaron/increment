"""Canonical refusal specifications shared by dataframe and warehouse switchback routes."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal, NoReturn

from increment.errors import CapabilityError, InvalidRequestError, RefusalSpec, refuse


def _render_message(*, message: str, **_: Any) -> str:
    return message


SWITCHBACK_ASSIGNMENT = RefusalSpec(
    "source.frame.switchback.assignment", InvalidRequestError, _render_message
)
SWITCHBACK_IDENTIFICATION = RefusalSpec(
    "source.frame.switchback.identification", InvalidRequestError, _render_message
)
SWITCHBACK_ASSIGNMENT_UNRECORDED = RefusalSpec(
    "source.frame.switchback.assignment_unrecorded",
    InvalidRequestError,
    template=(
        "No assigned arm was recorded for unit {unit!r}, cycle {cycle}, period {period}. "
        "Supply the assignment log for the complete roster and cycle horizon."
    ),
    keys=frozenset({"missing_cells"}),
)
SWITCHBACK_METRIC = RefusalSpec("source.frame.switchback.metric", CapabilityError, _render_message)
SWITCHBACK_COLUMNS = RefusalSpec(
    "source.frame.switchback.columns", InvalidRequestError, _render_message
)
SWITCHBACK_DOMAIN = RefusalSpec(
    "source.frame.switchback.domain", InvalidRequestError, _render_message
)
SWITCHBACK_SCHEDULE = RefusalSpec(
    "source.frame.switchback.schedule", InvalidRequestError, _render_message
)
SWITCHBACK_MISSINGNESS = RefusalSpec(
    "source.frame.switchback.missingness", InvalidRequestError, _render_message
)
SWITCHBACK_NUMERIC = RefusalSpec(
    "source.frame.switchback.numeric", InvalidRequestError, _render_message
)
SWITCHBACK_FLOAT_FACT = RefusalSpec(
    "source.switchback.float_fact",
    InvalidRequestError,
    template=(
        "Binary floating fact {fact!r} ({dtype}) cannot preserve exact switchback totals. "
        "Cast the fact to DECIMAL or an integer type in the observations relation, or use "
        "from_switchback_frame."
    ),
)
SWITCHBACK_UNITS = RefusalSpec(
    "source.frame.switchback.units", InvalidRequestError, _render_message
)
SWITCHBACK_PLAN = RefusalSpec(
    "source.frame.switchback.plan",
    CapabilityError,
    template="switchback decision rejected for {reason!r}: {message}",
)


def refuse_unit_day_artifact(experiment: str) -> NoReturn:
    """Refuse a unit-day artifact for a switchback experiment, whose periods are not unit-days."""
    refuse(
        SWITCHBACK_PLAN,
        message=(
            f"experiment {experiment!r} is a switchback; its periods have no unit-day artifact. "
            "Analyze it with from_definitions and run."
        ),
        reason="unit_day_artifact",
        experiment=experiment,
        route="from_definitions",
    )


SWITCHBACK_OBSERVATION_DESIGN = RefusalSpec(
    "source.frame.switchback.observation_design",
    InvalidRequestError,
    template="Invalid switchback observation schedule: {reason} ({field}).",
)
SWITCHBACK_EVENT_COVERAGE = RefusalSpec(
    "source.frame.switchback.event_coverage",
    CapabilityError,
    template=(
        "Metric {metric!r}: counting an absent event as zero requires both missing='zero' "
        "and a complete event feed for that metric over every scheduled retained step."
    ),
    keys=frozenset({"reason"}),
)


def _render_contrast_reference(
    *, metrics: tuple[str, ...], field: str | None = None, reason: str | None = None
) -> str:
    if reason in ("window_law_reference", "several_arms", "order_without_envelope"):
        subject, remedy = (
            (f"contrast references requested for {metrics}", " for those metrics")
            if metrics
            else ("contrast references", "")
        )
    if reason == "window_law_reference":
        return (
            f"{subject} are not available under per-window coin-flip switchbacks: their "
            "estimate is a window-level Welch t-test with no unit-cycle reference. "
            f"Remove contrast_references{remedy}."
        )
    if reason == "several_arms":
        return (
            "Warehouse switchback experiments with several treatment arms already report the "
            f"default Student-t interval for each pair; {subject} are not available from "
            "from_definitions, and a variance envelope needs one treatment arm on "
            f"from_switchback_frame too. Remove contrast_references{remedy}."
        )
    if reason == "order_without_envelope":
        return (
            "Warehouse switchback experiments report the default Student-t interval; "
            f"{subject} are not available from from_definitions, and a variance envelope needs "
            "an independent coin-flip order on from_switchback_frame too. Remove "
            f"contrast_references{remedy}."
        )
    requested = (
        f"contrast references requested for {metrics} are"
        if metrics
        else f"{field} names no metric, and contrast references are"
    )
    return (
        f"Warehouse switchback experiments report the default Student-t interval; {requested} "
        "not available from from_definitions. Pass a consistent extract of the roster, "
        "schedule and observations to from_switchback_frame(..., contrast_references=...)."
    )


SWITCHBACK_CONTRAST_REFERENCE = RefusalSpec(
    "source.switchback.contrast_reference",
    CapabilityError,
    render=_render_contrast_reference,
)


def refuse_switchback_step_roles(
    *,
    period: str | None,
    step: str | None,
    timestamp: str | None,
    calendar: bool,
    frame: bool,
    scheme: str,
    washout_steps: int,
    observation_steps: int,
    carryover_order: int,
    burnout_steps: int,
) -> None:
    """Refuse step and timestamp roles that conflict with the calendar, or are missing.

    A declared calendar gives each event its step, so a step column cannot accompany it.
    An events frame on a calendar needs the timestamp column, and a timestamp without a
    calendar has nothing to read it. An omitted period or step needs the window law to make
    it a constant.
    """
    coin_flip = scheme == "bernoulli_window"
    law = {
        "scheme": scheme,
        "washout_steps": washout_steps,
        "observation_steps": observation_steps,
        "carryover_order": carryover_order,
        "burnout_steps": burnout_steps,
    }
    if calendar and frame and timestamp is None:
        refuse(
            SWITCHBACK_COLUMNS,
            message="a declared calendar needs a timestamp column on each event",
            field="timestamp",
            reason="timestamp_required",
            **law,
        )
    if timestamp is not None and not calendar:
        refuse(
            SWITCHBACK_COLUMNS,
            message="a timestamp column needs a declared calendar",
            field="timestamp",
            reason="timestamp_without_calendar",
            **law,
        )
    if calendar and step is not None:
        refuse(
            SWITCHBACK_COLUMNS,
            message="a declared calendar sets each event's step; drop the step column",
            field="step",
            reason="step_with_calendar",
            **law,
        )
    if period is None and not coin_flip:
        refuse(
            SWITCHBACK_COLUMNS,
            message="period is required unless the schedule is a per-window coin-flip schedule",
            field="period",
            reason="period_required",
            **law,
        )
    one_step = washout_steps == 0 and observation_steps == 1 and burnout_steps == 0
    if step is None and not calendar and not (coin_flip and one_step and carryover_order == 0):
        refuse(
            SWITCHBACK_COLUMNS,
            message="step is required unless each window of the coin-flip schedule has one step",
            field="step",
            reason="step_required",
            **law,
        )


def calendar_instant_json(value: datetime) -> str:
    """Write an instant the way a calendar declares it: UTC, with a ``Z`` suffix."""
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


CalendarReason = Literal["not_a_timestamp", "null_timestamp", "no_events_in_horizon"]


def _render_calendar(
    *,
    reason: CalendarReason,
    column: str | None = None,
    dtype: str | None = None,
    null_count: int | None = None,
    events_before_start: int | None = None,
    events_after_end: int | None = None,
    horizon_start: str | None = None,
    horizon_end: str | None = None,
    **_: Any,
) -> str:
    if reason == "not_a_timestamp":
        return (
            f"Switchback calendar column {column!r} has type {dtype}, not a timestamp. "
            "Cast it to a timestamp type; a naive timestamp is read as UTC."
        )
    if reason == "null_timestamp":
        return (
            f"Switchback calendar column {column!r} has {null_count} null timestamps. "
            "Remove or fill them before running the analysis."
        )
    if reason == "no_events_in_horizon":
        return (
            f"No events fall in the switchback horizon {horizon_start} to {horizon_end}: "
            f"{events_before_start} events are before its start and {events_after_end} after its end. "
            "Check the calendar start, the step length and the time zone of the event times."
        )
    raise AssertionError(f"unknown switchback calendar reason: {reason!r}")


SWITCHBACK_CALENDAR = RefusalSpec(
    "source.frame.switchback.calendar",
    InvalidRequestError,
    _render_calendar,
)


def refuse_switchback_calendar(reason: CalendarReason, **context: object) -> NoReturn:
    """Refuse a switchback calendar that cannot be applied to the event times."""
    for key in ("horizon_start", "horizon_end"):
        value = context.get(key)
        if isinstance(value, datetime):
            context[key] = calendar_instant_json(value)
    refuse(SWITCHBACK_CALENDAR, reason=reason, **context)
