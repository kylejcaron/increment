"""The answer of a switchback's sizing calls."""

from collections.abc import Mapping
from dataclasses import dataclass, field, fields

from incr.cells import Note

# Why a number of a plan is missing: the words of `Plan.reason`.
REASONS = {
    "not_reached": "nothing asked about is found that often",
    "undecided": "the simulated studies leave open whether it is: run more of them",
    "search_limit": "nothing up to `limit`, the largest that is tried, is found that often",
    "unfavourable_effect": "the test does not look for this effect, or it is the null itself",
    "no_effect_in_range": "the baseline does not hold for this effect, or for any the test looks for",
    "zero_variance": "the baseline shows no noise, so there is no error to test with",
    "too_few_windows": "fewer than two windows of an arm are expected in a series",
}


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class Plan:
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
    power_lower: float | None = None  # by simulation: limits for the error of simulating
    power_upper: float | None = None
    lift: float | None = None  # the diff over control's average, where the baseline has one
    lift_bounded: float | None = None  # the chance that the analysis can give that lift two ends
    se: float | None = None  # of the estimate, by formula
    df: float | None = None
    arms: Mapping[str, "Plan"] = field(
        default_factory=dict
    )  # several treatment arms: arm -> its own
    checked: tuple["Plan", ...] = ()  # what a search reported, the smallest first; by simulation
    notes: tuple[Note, ...] = ()  # cautions about a power that stands

    def __repr__(self) -> str:
        """What was asked and found; the parts are fields."""
        shown = [one.name for one in fields(self)][:-7]
        shown = [name for name in shown if name != "arm" or self.arms]
        held = {name: getattr(self, name) for name in [*shown, "lift"]}
        texts = [f"{name}={_text(value)}" for name, value in held.items() if value is not None]
        if self.units is None and self.reason is None:
            texts.insert(0, "units=<those the baseline was measured on>")
        texts += [f"notes={[note.code for note in self.notes]}"] if self.notes else []
        return f"Plan({', '.join(texts)})"


def _text(value: object) -> str:
    return f"{value:.4g}" if isinstance(value, float) else repr(value)
