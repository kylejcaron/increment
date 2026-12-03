"""Place dataframe event times on a switchback's declared calendar."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import narwhals as nw

from increment._switchback_refusals import SWITCHBACK_COLUMNS, refuse_switchback_calendar
from increment.errors import refuse
from increment.semantics.assignment import switchback_calendar_bounds

if TYPE_CHECKING:
    from increment.semantics.assignment import SwitchbackAssignment

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MICROSECOND = timedelta(microseconds=1)


@dataclass(frozen=True, slots=True)
class EventHorizon:
    """Event counts by position relative to the calendar horizon."""

    before_start: int
    inside: int
    after_end: int


def _epoch_us(instant: datetime) -> int:
    return (instant - _EPOCH) // _MICROSECOND


def _time_column(frame: nw.DataFrame[Any], timestamp: str) -> nw.DataFrame[Any]:
    """Return a frame whose ``timestamp`` column narwhals reads as a datetime.

    Pandas reports some zone names (``America/Los_Angeles``) as an unknown dtype
    although the column is zone-aware; converting those to UTC restores the
    datetime view without changing any instant.
    """
    if timestamp not in frame.columns:
        present = sorted(frame.columns)
        refuse(
            SWITCHBACK_COLUMNS,
            message=(
                f"columns not found in frame: {timestamp!r} (timestamp). "
                f"Available columns: {present}"
            ),
            missing=[f"{timestamp!r} (timestamp)"],
            available=present,
            reason="missing_column",
        )
    dtype = frame.schema[timestamp]
    if isinstance(dtype, nw.Datetime):
        return frame
    if frame.implementation is nw.Implementation.PANDAS and isinstance(dtype, nw.Unknown):
        native = frame.to_native()
        if getattr(native[timestamp].dtype, "tz", None) is not None:
            converted = native.assign(**{timestamp: native[timestamp].dt.tz_convert("UTC")})
            return nw.from_native(converted, eager_only=True)
    refuse_switchback_calendar("not_a_timestamp", column=timestamp, dtype=str(dtype))


def place_events(
    frame: nw.DataFrame[Any],
    *,
    timestamp: str,
    assignment: SwitchbackAssignment,
    cycles: int,
    cycle: str,
    period: str,
    step: str,
) -> tuple[nw.DataFrame[Any], EventHorizon]:
    """Keep events inside the calendar horizon and add their cycle, period and step.

    An event at ``t`` has index ``floor((t - start) / step)``; its step is the index
    modulo the steps per period, its period the index divided by the steps per period
    modulo the periods per cycle, and its cycle the index divided by steps per cycle.
    Naive event times are UTC. ``cycle``, ``period`` and ``step`` must be absent from
    ``frame``; the timestamp column is dropped from the result.
    """
    calendar = assignment.calendar
    if calendar is None:
        raise AssertionError("place_events needs a declared calendar")
    start, end = switchback_calendar_bounds(assignment, cycles)
    frame = _time_column(frame, timestamp)
    column = frame[timestamp]
    null_count = column.null_count()
    if null_count:
        refuse_switchback_calendar("null_timestamp", column=timestamp, null_count=null_count)

    us = column.dt.timestamp("us")
    start_us, end_us = _epoch_us(start), _epoch_us(end)
    before = us < start_us
    after = us >= end_us
    keep = ~before & ~after
    horizon = EventHorizon(
        before_start=int(before.sum()), inside=int(keep.sum()), after_end=int(after.sum())
    )
    if len(frame) and not horizon.inside:
        refuse_switchback_calendar(
            "no_events_in_horizon",
            events_before_start=horizon.before_start,
            events_after_end=horizon.after_end,
            horizon_start=start,
            horizon_end=end,
        )

    steps_per_period = assignment.window.steps_per_period
    periods = assignment.periods_per_cycle
    step_us = calendar.step // _MICROSECOND
    index = (us.filter(keep) - start_us) // step_us
    periods_index = index // steps_per_period
    placed = (
        frame.filter(keep)
        .drop(timestamp)
        .with_columns(
            (index - periods_index * steps_per_period).cast(nw.Int64()).alias(step),
            (periods_index - (periods_index // periods) * periods).cast(nw.Int64()).alias(period),
            (index // (steps_per_period * periods)).cast(nw.Int64()).alias(cycle),
        )
    )
    return placed, horizon
