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
    draw_procedure,
    draw_treated_by_arm,
)
from increment._switchback_refusals import SWITCHBACK_OBSERVATION_DESIGN, SWITCHBACK_SCHEDULE
from increment.errors import InvalidRequestError, refuse
from increment.semantics.assignment import BernoulliWindowOrder, switchback_calendar_bounds
from increment.switchback import (
    _frame_treatments,
    _schedule_arm_labels,
    _switchback_groups,
    _unsupported_pair_positions,
    _window_kept,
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


def _pair_support_missing(
    assignment: SwitchbackAssignment,
    candidate: SwitchbackSchedule,
    labels: np.ndarray,
    control: str,
    arms: Sequence[str],
    *,
    shared: bool,
) -> bool:
    """Whether a several-arm draw leaves some control-versus-arm pair with no supported unit.

    A window draw is judged on each pair's own windows: a pair no unit keeps two windows of on
    both sides is redrawn, the event the design-level refusal probability counts. Other draws
    use the position support of each pair.
    """
    if isinstance(assignment.sequence, BernoulliWindowOrder):
        units = len(candidate.units)
        control_mask = (labels == control).reshape(units, -1)
        return any(
            not _window_kept(mask.reshape(units, -1), control_mask).any()
            for mask in candidate.treated_by_arm.values()
        )
    return any(
        _unsupported_pair_positions(labels, control, arm, shared=shared).size for arm in arms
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
    control, treatments = _switchback_groups(identification, assignment)
    arms = _frame_treatments(identification, assignment, control, treatments)
    procedure = draw_procedure(assignment, arms)
    seed = _check_seed(seed)
    roster = _names(units, "units", required=True)
    cycles = _positive_cycles(cycles)
    metrics = _names(complete_event_metrics, "complete_event_metrics", required=False)
    calendar = assignment.calendar
    _check_columns([unit, cycle, period, group], calendar=calendar is not None)
    if calendar is not None:
        switchback_calendar_bounds(assignment, cycles)

    shared = assignment.sequence.independence_unit == "shared_block"

    for attempt in range(MAX_ATTEMPTS):
        treated = draw_treated_by_arm(
            assignment, roster, cycles, seed, attempt, control=control, treatments=arms
        )
        candidate = SwitchbackSchedule(units=roster, treated_by_arm=treated)
        try:
            admit_switchback_assignment(
                candidate,
                assignment,
                range(cycles),
                control,
                arms[0] if len(arms) == 1 else None,
            )
        except InvalidRequestError as error:
            if error.code != SWITCHBACK_SCHEDULE.code:
                raise
            continue
        labels = _schedule_arm_labels(candidate, control)
        if len(arms) > 1 and _pair_support_missing(
            assignment, candidate, labels, control, arms, shared=shared
        ):
            continue
        break
    else:
        refuse(
            SWITCHBACK_SCHEDULE,
            message=(
                f"in {MAX_ATTEMPTS} attempts, no schedule gave every arm enough periods to compare "
                "with control; add cycles or units"
            ),
            reason="no_supported_draw",
            attempts=MAX_ATTEMPTS,
            route=(
                "add cycles or units; switchback_schedule_refusal_probability "
                "estimates the redraw rate"
                if len(arms) == 1
                else "add cycles or units"
            ),
        )

    indices = np.indices(labels.shape)
    unit_index, cycle_index, period_index = (values.ravel() for values in indices)
    count = labels.size
    columns: dict[str, list] = {
        unit: np.asarray(roster)[unit_index].tolist(),
        cycle: cycle_index.tolist(),
        period: period_index.tolist(),
        group: labels.ravel().tolist(),
        "draw_seed": [seed] * count,
        "draw_procedure": [procedure] * count,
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
        ("procedure", procedure),
        ("columns", (unit, cycle, period, group)),
    ):
        object.__setattr__(schedule, name, value)
    return schedule
