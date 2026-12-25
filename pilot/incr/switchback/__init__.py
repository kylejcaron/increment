"""Switchback analysis: declare the design, draw a schedule, analyse a panel, read the diagnostic."""

from incr.switchback.api import Diagnostic, Result, analyze, diagnose, draw_schedule
from incr.switchback.declare import (
    BernoulliWindowOrder,
    FixedCountOrder,
    IndependentBernoulliOrder,
    Randomized,
    SharedScheduleOrder,
    SwitchbackAssignment,
    SwitchbackCalendar,
    SwitchbackObservationSchedule,
    SwitchbackWindow,
    UnitCycleTApproximation,
    UnitCycleVarianceEnvelope,
    metric,
)
from incr.switchback.types import ReliabilityWarning

__all__ = [
    "BernoulliWindowOrder",
    "Diagnostic",
    "FixedCountOrder",
    "IndependentBernoulliOrder",
    "Randomized",
    "ReliabilityWarning",
    "Result",
    "SharedScheduleOrder",
    "SwitchbackAssignment",
    "SwitchbackCalendar",
    "SwitchbackObservationSchedule",
    "SwitchbackWindow",
    "UnitCycleTApproximation",
    "UnitCycleVarianceEnvelope",
    "analyze",
    "diagnose",
    "draw_schedule",
    "metric",
]
