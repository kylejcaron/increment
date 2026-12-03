"""Place warehouse switchback events on the declared calendar, as the dataframe route does.

An event at ``t`` has index ``floor((t - start) / step)``; its step is the index modulo the
steps per period, its period the index divided by the steps per period modulo the periods per
cycle, and its cycle the index divided by the steps per cycle. Naive timestamps are UTC.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

import ibis

from increment._frame_switchback_calendar import EventHorizon
from increment._switchback_refusals import refuse_switchback_calendar
from increment.query._timestamps import _naive_utc, _utc_timestamp_literal
from increment.semantics.assignment import switchback_calendar_bounds

if TYPE_CHECKING:
    from collections.abc import Mapping

    from increment.semantics.assignment import SwitchbackAssignment

OCCURRENCE_COLUMN = "__events"
"""Value column of a calendar occurrence fact: one per event row."""

_MICROSECOND = timedelta(microseconds=1)


def _naive_bound(ts: Any, value: datetime) -> Any:
    """The instant *value* as a literal of the naive UTC expression *ts*."""
    return _utc_timestamp_literal(ts, value)


def horizon_filter(
    observations: Any, *, timestamp: str, assignment: SwitchbackAssignment, cycles: int
) -> Any:
    """Keep the events inside the calendar horizon."""
    start, end = switchback_calendar_bounds(assignment, cycles)
    ts = _naive_utc(observations[timestamp])
    return observations.filter(
        ts >= _naive_bound(ts, start),
        ts < _naive_bound(ts, end),
    )


def horizon_counts(
    observations: Any, *, timestamp: str, assignment: SwitchbackAssignment, cycles: int
) -> Any:
    """One row counting the events that are null, before the horizon, inside it, or after it."""
    start, end = switchback_calendar_bounds(assignment, cycles)
    ts = _naive_utc(observations[timestamp])
    before = ts < _naive_bound(ts, start)
    after = ts >= _naive_bound(ts, end)
    inside = ~before & ~after

    def count(predicate: Any) -> Any:
        return predicate.ifelse(1, 0).cast("int64").sum().fill_null(0)

    return observations.aggregate(
        null_events=count(ts.isnull()),
        events_before_start=count(before),
        events_inside=count(inside),
        events_after_end=count(after),
    )


def horizon_from_counts(
    row: Mapping[str, Any],
    *,
    timestamp: str,
    assignment: SwitchbackAssignment,
    cycles: int,
) -> EventHorizon:
    """Refuse a null event time or a horizon with no events; otherwise return the counts."""

    null_events = int(row["null_events"])
    if null_events:
        refuse_switchback_calendar("null_timestamp", column=timestamp, null_count=null_events)
    horizon = EventHorizon(
        before_start=int(row["events_before_start"]),
        inside=int(row["events_inside"]),
        after_end=int(row["events_after_end"]),
    )
    if not horizon.inside and horizon.before_start + horizon.after_end:
        start, end = switchback_calendar_bounds(assignment, cycles)
        refuse_switchback_calendar(
            "no_events_in_horizon",
            events_before_start=horizon.before_start,
            events_after_end=horizon.after_end,
            horizon_start=start,
            horizon_end=end,
        )
    return horizon


def calendar_steps(
    observations: Any,
    *,
    timestamp: str,
    assignment: SwitchbackAssignment,
    roles: tuple[str, str, str, str],
    occurrence: str | None,
) -> Any:
    """Give each event its cycle, period and step; keep the unit and the value columns.

    ``roles`` names the unit, cycle, period and step columns of the result. With ``occurrence``
    set, each event row also carries that column equal to one, so an occurrence count is a sum
    over the rows of a step.
    """
    calendar = assignment.calendar
    if calendar is None:
        raise AssertionError("calendar_steps needs a declared calendar")
    unit, cycle, period, step = roles
    ts = _naive_utc(observations[timestamp])
    since_start = ts.delta(_naive_bound(ts, calendar.start), unit="microsecond")
    index = since_start // (calendar.step // _MICROSECOND)
    steps_per_period = assignment.window.steps_per_period
    periods = assignment.periods_per_cycle
    periods_index = index // steps_per_period
    columns: dict[str, Any] = {
        cycle: (index // (steps_per_period * periods)).cast("int64"),
        period: (periods_index - (periods_index // periods) * periods).cast("int64"),
        step: (index - periods_index * steps_per_period).cast("int64"),
    }
    if occurrence is not None:
        columns[occurrence] = ibis.literal(1, type="int64")
    placed = observations.mutate(**columns)
    axes = {unit, timestamp, cycle, period, step}
    values = [name for name in placed.columns if name not in axes]
    return placed.select(unit, cycle, period, step, *values)
