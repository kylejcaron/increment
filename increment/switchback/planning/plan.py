"""The answer of a switchback's sizing calls."""

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from datetime import timedelta

from increment.cells import REASONS as CELL_REASONS
from increment.cells import Note
from increment.errors import percent
from increment.tables import as_call

# Why a number of a plan is missing: the words of `SwitchbackPlan.reason`.
REASONS = {
    "not_reached": "nothing asked about is found that often",
    "search_limit": "nothing up to `limit`, the largest that is tried, is found that often",
    "unfavourable_effect": "the test does not look for this effect, or it is the null itself",
    "no_effect_in_range": "the baseline does not hold for this effect, or for any the test looks for",
    "flat_baseline": "the baseline shows no noise, so there is no error to test with",
    "too_few_windows_expected": "fewer than two windows of an arm are expected in a series",
    "too_few_schedules": CELL_REASONS["too_few_schedules"],
}


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class SwitchbackPlan:
    """A switchback's size, the effect it is for, and the chance that its test finds that effect.

    With several treatment arms these are the arm's that is hardest to find; `arms` has each one's.
    """

    units: int | None  # None: a shared schedule whose roster the baseline does not say, or `reason`
    cycles: int | None  # of each unit; the windows of a coin
    diff: float | None  # treatment less control, in the metric's units
    power: float | None  # when units share a schedule, or under a coin, of a schedule not yet drawn
    alpha: float  # the level of this metric's test, after sharing with others
    alternative: str
    arm: str
    unusable: float | None = None  # the chance that the schedule, once drawn, cannot be analysed
    reason: str | None = None  # why the number asked for is missing: a word of REASONS
    limit: float | None = None  # the largest size or effect tried, of a "search_limit"
    lift: float | None = None  # the diff over control's average, where the baseline has one
    se: float | None = None  # of the estimate
    df: float | None = None
    lasts: timedelta | None = None  # the cycles; None: the law does not say how long a step is
    pilot_units: int | None = None  # what the baseline was measured on; None: typed
    pilot_cycles: int | None = None  # the same, of a schedule that units share
    arms: Mapping[str, "SwitchbackPlan"] = field(
        default_factory=dict
    )  # of several: arm -> its own plan
    notes: tuple[Note, ...] = ()  # cautions about a power that stands

    def __repr__(self) -> str:
        """What was asked and found; the parts are fields."""
        shown = [one.name for one in fields(self)][:-8]
        shown = [name for name in shown if name != "arm" or self.arms]
        held = {name: getattr(self, name) for name in [*shown, "lift"]}
        texts = [f"{name}={_text(value)}" for name, value in held.items() if value is not None]
        if self.lasts is not None:
            at = texts.index(f"cycles={self.cycles}")
            texts[at] += f" ({_time(self.lasts)})"
        if self.lift is not None:
            texts[-1] += f" ({percent(self.lift)})"
        if self.units is None and self.reason is None:
            texts.insert(0, "units=<those the baseline was measured on>")
        rests = {"pilot_units": self.pilot_units, "pilot_cycles": self.pilot_cycles}
        texts += [f"{name}={count}" for name, count in rests.items() if count is not None]
        texts += [f"notes={[note.code for note in self.notes]}"] if self.notes else []
        return as_call("SwitchbackPlan", texts)


def _time(lasts: timedelta) -> str:
    """Days, or hours when there are fewer than two."""
    days = lasts / timedelta(days=1)
    return f"{days:,.4g} days" if days >= 2.0 else f"{24.0 * days:.4g} hours"


def _text(value: object) -> str:
    return f"{value:.4g}" if isinstance(value, float) else repr(value)
