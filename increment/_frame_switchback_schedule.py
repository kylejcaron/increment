"""Draw a reproducible switchback schedule from a seed."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral
from typing import TYPE_CHECKING, Any

import narwhals as nw
import numpy as np

from increment._frame_switchback_observations import (
    SwitchbackObservationSchedule,
    _names,
    _positive_cycles,
)
from increment._frame_validation import SwitchbackSchedule
from increment._literals import Backend, default_frame_backend
from increment._switchback_draw import (
    MAX_ATTEMPTS,
    PROCEDURE,
    draw_treated,
    refuse_per_arm_schedule_draw,
)
from increment._switchback_refusals import SWITCHBACK_OBSERVATION_DESIGN, SWITCHBACK_SCHEDULE
from increment.errors import InvalidRequestError, refuse
from increment.semantics.assignment import switchback_calendar_bounds
from increment.switchback import (
    _single_treatment,
    _switchback_groups,
    admit_switchback_assignment,
)

if TYPE_CHECKING:
    from increment.semantics.assignment import SwitchbackAssignment
    from increment.semantics.design import Randomized


_MAX_SEED = 2**63


def _check_seed(seed: object) -> int:
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= int(seed) < _MAX_SEED:
        refuse(
            SWITCHBACK_OBSERVATION_DESIGN,
            field="seed",
            reason="supply an integer from 0 to 2**63 - 1",
        )
    return int(seed)


def _check_columns(names: Sequence[str], *, calendar: bool) -> None:
    _names(names, "columns", required=True)
    reserved = {"draw_seed", "draw_procedure"}
    if calendar:
        reserved |= {"period_start", "period_end"}
    if reserved.intersection(names):
        refuse(
            SWITCHBACK_OBSERVATION_DESIGN,
            field="columns",
            reason="supply distinct column names that avoid the log's own columns",
        )


def draw_switchback_schedule(
    assignment: SwitchbackAssignment,
    identification: Randomized,
    *,
    units: Sequence[str],
    cycles: int,
    seed: int,
    unit: str = "unit",
    cycle: str = "cycle",
    period: str = "period",
    group: str = "group",
    complete_event_metrics: Sequence[str] = (),
    backend: Backend | None = None,
) -> SwitchbackObservationSchedule:
    """Draw the arm of every unit, cycle and period from ``seed``, refusing unsupported draws.

    The draw is a pure function of the seed, the roster and the declared design, so
    reordering ``units`` leaves the log unchanged. A draw that fails the admission check
    is redrawn with the next attempt index, up to 100 attempts; if none passes, the call
    refuses.

    The returned log has one row per unit, cycle and period, with columns named by
    ``unit``, ``cycle``, ``period`` and ``group``, plus ``draw_seed`` and
    ``draw_procedure``. A calendar adds ``period_start`` and ``period_end``. ``seed`` must
    be an integer from 0 to 2**63 - 1. ``draw_attempts`` on the result counts the attempts
    used, including the one that passed.
    """
    refuse_per_arm_schedule_draw(assignment)
    control, treatments = _switchback_groups(identification, assignment)
    treatment = _single_treatment(identification, assignment, control, treatments)
    seed = _check_seed(seed)
    roster = _names(units, "units", required=True)
    cycles = _positive_cycles(cycles)
    metrics = _names(complete_event_metrics, "complete_event_metrics", required=False)
    calendar = assignment.calendar
    _check_columns([unit, cycle, period, group], calendar=calendar is not None)
    if calendar is not None:
        switchback_calendar_bounds(assignment, cycles)

    for attempt in range(MAX_ATTEMPTS):
        treated = draw_treated(assignment, roster, cycles, seed, attempt)
        try:
            admit_switchback_assignment(
                SwitchbackSchedule(units=roster, treated_by_arm={treatment: treated}),
                assignment,
                range(cycles),
                control,
                treatment,
            )
        except InvalidRequestError as error:
            if error.code != SWITCHBACK_SCHEDULE.code:
                raise
            continue
        break
    else:
        refuse(
            SWITCHBACK_SCHEDULE,
            message=(
                f"no draw in {MAX_ATTEMPTS} attempts met the admission rule; add cycles or units"
            ),
            reason="no_supported_draw",
            attempts=MAX_ATTEMPTS,
            route=(
                "add cycles or units; switchback_schedule_refusal_probability "
                "estimates the redraw rate"
            ),
        )

    indices = np.indices(treated.shape)
    unit_index, cycle_index, period_index = (values.ravel() for values in indices)
    count = treated.size
    columns: dict[str, list] = {
        unit: np.asarray(roster)[unit_index].tolist(),
        cycle: cycle_index.tolist(),
        period: period_index.tolist(),
        group: np.where(treated.ravel(), treatment, control).tolist(),
        "draw_seed": [seed] * count,
        "draw_procedure": [PROCEDURE] * count,
    }
    schema: dict[str, Any] = {
        unit: nw.String,
        cycle: nw.Int64,
        period: nw.Int64,
        group: nw.String,
        "draw_seed": nw.Int64,
        "draw_procedure": nw.String,
    }
    if calendar is not None:
        width = assignment.window.steps_per_period
        periods = assignment.periods_per_cycle
        starts = [
            calendar.start + calendar.step * (index * width) for index in range(cycles * periods)
        ]
        ends = [start + calendar.step * width for start in starts]
        position = (cycle_index * periods + period_index).tolist()
        columns["period_start"] = [starts[index] for index in position]
        columns["period_end"] = [ends[index] for index in position]
        schema["period_start"] = nw.Datetime("us", "UTC")
        schema["period_end"] = nw.Datetime("us", "UTC")

    frame = nw.from_dict(columns, schema=schema, backend=default_frame_backend(backend)).to_native()
    schedule = SwitchbackObservationSchedule(
        assignments=frame, units=roster, cycles=cycles, complete_event_metrics=metrics
    )
    for name, value in (
        ("draw_attempts", attempt + 1),
        ("assignment", assignment),
        ("identification", identification),
        ("seed", seed),
        ("procedure", PROCEDURE),
    ):
        object.__setattr__(schedule, name, value)
    return schedule
