"""The types the core and the units pass to each other, from the data read to the finished row.

Reading holds what the data says, a Cell is one estimate that can be tested again, a Test is
what the plan asks of it and a Row is the answer. Arm and segment labels are text throughout.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date as Date
from typing import NamedTuple

import numpy as np

from incr.metrics import Metric
from incr.moments import Moments

# What a table's column holds, by name: "number", "boolean", "category" or "time".
Schema = Mapping[str, str]

# A day: a date, or the label of a day column of numbers or of text such as "d9".
Day = Date | str | int | float

SIZE = "(units)"  # the name of the column of cluster sizes in the moments of whole clusters

# Why a number of a row is missing: the words of `Row.reason`, beside a custom statistic's own.
REASONS = {
    "nonpositive_mean": "an arm's mean is zero or below, so there is no lift",
    "zero_variance": "an arm's values are all the same, so the lift has no error",
    "unreliable_lift": "an arm's value is too close to zero for its noise",
    "zero_relative_variance": "over clusters, the lift has no error",
    "no_values": "an arm enrolled units and none has a value of this metric",
    "no_units": "no unit of the arm is here",
    "too_few_units": "an arm has a single unit with a value",
    "zero_denominator": "an arm's mean denominator is zero",
    "nonpositive_denominator": "an arm's mean denominator is below zero",
    "inconsistent_counts": "a conversion's counts disagree with its sums",
    "too_few_for_quantile": "too few units to bound this quantile at this level",
    "nonpositive_quantile": "the quantile or the lower end of its bounds is zero or below",
    "beyond_exact_test": "the exact test cannot resolve a level this strict with this many units",
    "not_representable": "a number of the row is too large or too small to hold",
    "disconnected_interval": "the lifts not ruled out lie in two pieces or have no end",
    "one_sided": "a selected one-sided row shows one end only",
    "missing_covariate": "a unit has no value of the covariate, and covariate_missing= gives no rule",
    "constant_covariate": "the covariate is the same for every unit of each arm",
    "redundant_covariates": "one covariate follows from the others",
    "rare_category": "a level of a category has fewer than two units in an arm: merge rare levels",
    "too_many_covariates": "too many covariates or levels for this many units",
    "interval_only": "over clusters, a margin in the metric's units is judged by the interval alone",
    "unsupported_construction": "the design gives no lift or arm value for this metric",
    # A switchback's own; it selects among no families, so they are in neither set below.
    "unobserved_response": "a step that counts was not measured, and no rule says what that means",
    "missing_forecast": "a period has no forecast",
    "missing_position_support": "at a position of the cycle this arm or control always or never runs",
    "too_few_windows": "no unit has two windows of this arm and two of control",
    "too_few_repeats": "too few independent units, blocks or windows for an error",
    "weak_denominator": "a ratio's denominator is too close to zero for its noise",
    "high_leverage": "one unit, block or window alone sets the forecast's slope",
}
# A cell with one of these, known from the number of units alone, was never a hypothesis: it is in
# no family and is not counted when a level is split. "too_few_units" is so only by segment; in rows
# that are not split, a selection with such a member is refused as `incomplete_family`.
NEVER_MEMBER = frozenset({"no_units", "too_few_units"})
# A row without a p-value for one of these stays among the metrics selected together, as one that
# is surely not selected; for any other reason the selection itself is refused.
NEVER_SELECTED = frozenset(
    {"nonpositive_mean", "zero_variance", "unreliable_lift", "zero_relative_variance", "no_values"}
    | {"missing_covariate", "constant_covariate", "redundant_covariates", "rare_category"}
    | {"too_many_covariates", "too_few_for_quantile", "nonpositive_quantile"}
    | {"not_representable"}
)


class Slice(NamedTuple):
    """Which moments: the key of `Reading.moments`."""

    metric: str | None  # the metric's name; None for enrolled units, whatever the metric
    arm: str
    segment: str | None = None  # None: not split by segment
    date: Day | None = None  # the row's day; None: the whole table
    units: str = "kept"
    # "kept": the units this metric uses, after its missing-value policy; "enrolled": every
    # assigned unit; "takers": the kept units that took up an encouragement


class Key(NamedTuple):
    """Which row: one metric and treatment arm, and what the call was split by."""

    metric: str | None  # None on a row about the arm and no metric, such as its uptake
    arm: str  # the treatment arm; control is the reading's
    segment: str | None = None
    date: Day | None = None
    estimand: str | None = None  # "itt", "uptake" or "late" under an encouragement, else None


@dataclass(frozen=True, slots=True, eq=False)
class Units:
    """One entry per assigned unit, in the order units arrived: by exposure, then id.

    Without an exposure column the order is the table's. Every array has the same length.
    """

    arm: np.ndarray  # arm label, text
    id: np.ndarray | None = None  # unit ids as given; None when the call names no unit column
    cluster: np.ndarray | None = None  # cluster labels as given; None without clusters
    segment: np.ndarray | None = None  # segment label, text; None without `by`
    exposed: np.ndarray | None = (
        None  # first exposure: days, timestamps or numbers; None: not named
    )


@dataclass(frozen=True, slots=True)
class Arms:
    """How many units each arm got and how many it was meant to get; all exact counts."""

    units: Mapping[str, int]  # arm -> enrolled units, control included, 0 for a declared arm unseen
    clusters: Mapping[str, int] | None = None  # arm -> clusters; None when units were assigned
    unassigned: int | None = None  # units without an arm, left out; None: the source cannot say
    mixed: int | None = None  # units seen in more than one arm; None: the source cannot say
    shares: Mapping[str, float] | None = None  # arm -> planned weight as declared, any positive sum
    scheme: str | None = None  # how units were drawn, as declared
    unchecked: str | None = None
    # why the arm sizes cannot be tested, whatever was planned: "triggered" (a trigger comes after
    # assignment), "observational" (nothing was assigned), "fixed_by_design" (a schedule fixes them)
    # or "not_counted" (`units` is the largest n of any metric, not an enrolment count); None: they can


@dataclass(frozen=True, slots=True)
class Note:
    """A caution about a result that stands: it never blocks and changes no number."""

    code: str  # stable, such as "few_clusters"
    message: str  # for people; the wording is no contract
    metric: str | None = None  # None: about the whole result
    arm: str | None = None  # None: about every arm
    segment: str | None = None
    date: Day | None = None
    details: Mapping[str, object] = field(default_factory=dict)  # the numbers behind it


@dataclass(frozen=True, slots=True, eq=False)
class Reading:
    """Everything one analysis needs of the data: one per segment column and trend."""

    metrics: tuple[Metric, ...]  # in declared order
    control: str  # the control arm's label
    arms: Arms
    moments: Mapping[Slice, Moments]
    # An arm with units there, none of which this metric keeps, has a Moments with n = 0; a missing
    # key means the arm has no units there at all. The first stays in a family, the second does not.
    segments: tuple[str, ...] = ()  # the labels rows are given for, in order; empty without `by`
    dates: tuple[Day, ...] = ()  # the days rows are given for, in order; empty without `trend`
    units: Units | None = None  # None: the source keeps aggregates only
    values: Callable[[Metric, Day | None], Mapping[str, np.ndarray]] | None = None
    # `values(metric, date)`: the metric's columns and what its unit asked for, by name, aligned
    # with `units`; floats, a category as text. The missing-value rules, `cap` and `floor` are
    # applied: an outcome of NaN is a unit this metric leaves out. None as for `units`
    notes: tuple[Note, ...] = ()
    backend: str | None = None  # "polars", "pandas" or "pyarrow": the library results come back in
    source: str | None = None  # the data's snapshot identifier; None for a dataframe
    payload: object = None  # only the unit that filled it opens it


@dataclass(frozen=True, slots=True)
class Needs:
    """What a unit asks the reader to collect for one metric, before data is read once."""

    columns: tuple[str, ...] = ()  # columns beyond the metric's own
    moments: bool = True  # sums of the metric's columns, then these, in that order
    # With `values` too, the metric's covariates are left out of the sums.
    values: bool = False  # one value per unit; an aggregates-only source must refuse
    units: tuple[str, ...] = ("kept",)  # the sets of units to sum over: words of `Slice.units`


@dataclass(frozen=True, slots=True)
class Test:
    """What the plan asks of one cell."""

    level: float  # the chance of a false alarm this test may spend: read it through the methods
    side: str = "two-sided"  # or "greater", "less": where treatment must lie from the null
    null: float = 0.0  # the effect tested against, a guardrail's margin with its sign
    scale: str = "lift"  # the scale of `null`: "lift" or "diff"; a null of 0 is the same on both
    use: str = "alone"
    # "alone": read by itself; "member": its p-value will be compared at far stricter levels, so
    # it must hold there; "selected": cut again after selection, a one-sided row opens its far end

    @property
    def tail(self) -> float:
        """The chance beyond an end the lift shows; every end is a bound of its own at this level."""
        return self.level / 2.0 if self.side == "two-sided" else self.level

    @property
    def opens(self) -> bool:
        """Whether the lift shows one end only: a selected one-sided row."""
        return self.use == "selected" and self.side != "two-sided"

    def spent(self, *, clustered: bool = False) -> float:
        """The chance beyond both ends of a central interval together: one minus its confidence.

        A one-sided test shows both its bounds, and so spends its level twice. A selected one spends
        the family's level on both together, except where whole clusters were assigned.
        """
        once = self.side == "two-sided" or (self.opens and not clustered)
        return self.level if once else 2.0 * self.level

    def shown(self, lower: float | None, upper: float | None) -> tuple[float | None, float | None]:
        """The ends the lift shows: both, or for a row that `opens` the one it was tested at."""
        if not self.opens:
            return lower, upper
        return (lower, None) if self.side == "greater" else (None, upper)


@dataclass(frozen=True, slots=True)
class Effect:
    """An estimate on one scale; each number is None when it cannot be given."""

    point: float | None = None
    se: float | None = None  # on the scale the interval is built on: the log ratio for a lift
    df: float | None = None  # of the Student-t reference; None: Normal, or no such reference
    lower: float | None = None  # None: open on this side, or no interval (then upper is None too)
    upper: float | None = None
    confidence: float | None = (
        None  # share of the time such an interval covers; may differ by scale
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class Row:
    """One cell's answer to one test; the last four fields are the plan's."""

    key: Key
    method: str  # what gave the p-value, or the interval when there is none
    scale: str = "lift"  # which effect is shown and tested: "lift", "diff" or "own"
    n_control: int | None = None  # units used, inside clusters too; None: no count per arm
    n_treatment: int | None = None
    clusters: tuple[int, int] | None = None  # control, treatment; None without clusters
    successes: tuple[int, int] | None = None  # control, treatment; None unless a conversion
    control: float | None = None  # the arm's plain average, ratio or rate
    treatment: float | None = None
    lift: Effect | None = None  # treatment over control, minus one
    diff: Effect | None = None  # treatment minus control
    own: Effect | None = None  # a custom statistic, on no scale of ours
    p_value: float | None = None
    rejected: bool | None = None  # whether the test rejects its null; None: nothing was tested
    direction: str | None = None
    # which side of the null the metric itself lies on, "higher" or "lower", turned round from the
    # lift's where control is negative; None: not established
    reason: str | None = None  # why a number is missing, a word of REASONS; None when none is
    extra: Mapping[str, float | int | str | bool | None] = field(default_factory=dict)
    # Columns of full detail beyond the core's; one that is None in every row is a float column.
    role: str | None = None  # as declared on the metric
    alternative: str | None = None  # the side tested
    selected: bool | None = None  # None: not in a family
    finding: str | None = None  # the row's conclusion in the API page's words


@dataclass(frozen=True, slots=True, eq=False)
class Cell:
    """One estimate, before it is known at which level it is tested."""

    key: Key
    cut: Callable[[Test], Row]  # the row under a test; the same test gives the same row
    family: str = "member"
    # "member": tested as its role says; "follows": takes the test of the cell in `leader`, with
    # a null of 0; "apart": the whole level, two-sided, a null of 0, and it decides nothing
    leader: str | None = None  # the estimand followed, same key otherwise; None unless "follows"
    notes: tuple[Note, ...] = ()  # about this pair of arms; a second cut adds none
    reason: str | None = None
    # the reason every cut's row will have, when counts alone already say there is no estimate:
    # "no_units", "no_values" or "too_few_units"; None: a test must be cut to know. Whether the cell
    # still counts in its family is for NEVER_MEMBER to say: one with "no_values" does
