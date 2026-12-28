"""Switchbacks: units that change arm over time. Declare a law, draw or declare its schedule, and
pass that as `design=` to `incr.analyze`.

A window is one period of one unit, of which only the kept steps count. An effect is the average
window's total under the arm less the average window's total under control; of a conversion, the
chance that a window has an event; of a ratio, the ratio of the totals. It assumes that by the
first kept step nothing of the previous arm still acts: `washout` and `carryover` discard the
steps where it may.
"""

from typing import TYPE_CHECKING

from increment.switchback.declare import Coin, FixedCount, Paired
from increment.switchback.schedule import Realized, Schedule, check, draw

if TYPE_CHECKING:  # the names of `_PLANNING` once more, for type checkers and editors
    from increment.switchback.planning import Baseline as Baseline
    from increment.switchback.planning import SwitchbackPlan as SwitchbackPlan
    from increment.switchback.planning import unusable_chance as unusable_chance

_PLANNING = ("Baseline", "SwitchbackPlan", "unusable_chance")  # loaded at first use

__all__ = ["Coin", "FixedCount", "Paired", "Realized", "Schedule", "check", "draw", *_PLANNING]


def __dir__() -> list[str]:
    """What a notebook completes: no import of this file."""
    return sorted(__all__)


if not TYPE_CHECKING:  # a type checker that saw this would accept every misspelt name

    def __getattr__(name: str) -> object:
        """A name of planning, whose solvers an analysis does not load."""
        if name not in _PLANNING:
            raise AttributeError(f"module 'increment.switchback' has no attribute {name!r}")
        from increment.switchback import planning

        globals()[name] = found = getattr(planning, name)
        return found
