"""Canonical refusal specifications shared by dataframe and warehouse switchback routes."""

from __future__ import annotations

from typing import Any, NoReturn

from increment.errors import CapabilityError, InvalidRequestError, RefusalSpec, refuse


def _render_message(*, message: str, **_: Any) -> str:
    return message


SWITCHBACK_ASSIGNMENT = RefusalSpec(
    "source.frame.switchback.assignment", InvalidRequestError, _render_message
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
    if reason == "window_law_reference":
        subject, remedy = (
            (f"contrast references requested for {metrics}", " for those metrics")
            if metrics
            else ("contrast references", "")
        )
        return (
            f"{subject} are not available under per-window coin-flip switchbacks: their "
            "estimate is a window-level Welch t-test with no unit-cycle reference. "
            f"Remove contrast_references{remedy}."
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
