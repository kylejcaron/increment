"""The types the core and the units pass to each other, from the data read to the finished row.

Reading holds what the data says, a Cell is one estimate that can be tested again, a Test is
what the plan asks of it and a Row is the answer. Arm and segment labels are text throughout.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date as Date
from fractions import Fraction
from typing import NamedTuple

import numpy as np

from incr.errors import InternalError
from incr.metrics import Metric

# What a table's column holds, by name: "number", "boolean", "category" or "time".
Schema = Mapping[str, str]

SIZE = "(units)"  # the name of the column of cluster sizes in the moments of whole clusters

# Why a number of a row is missing: the words of `Row.reason`, beside a custom statistic's own.
REASONS = {
    "nonpositive_mean": "an arm's mean is zero or below, so there is no lift",
    "zero_variance": "an arm's values are all the same, so the lift has no error",
    "unreliable_lift": "an arm's mean is too close to zero for its noise",
    "zero_relative_variance": "over clusters, the lift has no error",
    "no_values": "an arm enrolled units and none has a value of this metric",
    "no_units": "no unit of the arm is here",
    "too_few_units": "an arm has a single unit with a value",
    "zero_denominator": "an arm's mean denominator is zero",
    "nonpositive_denominator": "an arm's mean denominator is below zero",
    "inconsistent_counts": "a conversion's counts disagree with its sums",
    "beyond_exact_test": "the exact test cannot resolve a level this strict with this many units",
    "disconnected_interval": "the lifts not ruled out lie in two pieces or have no end",
    "one_sided": "a selected one-sided row shows one end only",
    "interval_only": "over clusters, a margin in the metric's units is judged by the interval alone",
    "unsupported_construction": "the design gives no lift or arm value for this metric",
}
# A cell with one of these, known from the number of units alone, was never a hypothesis: it is in
# no family and is not counted when a level is split. "too_few_units" is so only by segment; in rows
# that are not split, a selection with such a member is refused as `incomplete_family`.
NEVER_MEMBER = frozenset({"no_units", "too_few_units"})
# A row without a p-value for one of these stays among the metrics selected together, as one that
# is surely not selected; for any other reason the selection itself is refused.
NEVER_SELECTED = frozenset(
    {"nonpositive_mean", "zero_variance", "unreliable_lift", "zero_relative_variance", "no_values"}
)


def exact_sum(values: Sequence[float]) -> float:
    """The correctly rounded sum in any order; an infinity stays one, both signs give NaN."""
    try:
        return math.fsum(values)
    except ValueError:  # infinities of both signs
        return math.nan
    except OverflowError:  # a partial sum, perhaps not the sum itself
        past = [value for value in values if not math.isfinite(value)]
    if past:
        return sum(past)
    total = sum(map(Fraction, values), Fraction(0))
    try:
        return float(total)
    except OverflowError:
        return math.inf if total > 0 else -math.inf


@dataclass(frozen=True, slots=True)
class Moments:
    """One arm's count and centred sums of one metric's columns; two disjoint groups add up.

    Each sum is correctly rounded from float residuals about `ref`, so row order never shows.
    """

    # The outcome, a ratio's denominator (over clusters any metric has one: SIZE, unless it is a
    # ratio), covariates, then what a unit asked for. Each column once: look one up by its name.
    names: tuple[str, ...]
    n: int  # units, or clusters when `units` is given; a cluster's value is its units' sum
    ref: tuple[float, ...]  # the value each column is centred on, within rounding its mean
    c1: tuple[float, ...]  # sum of x - ref, by column: what rounding left, near 0
    c2: tuple[tuple[float, ...], ...]  # sums of (x - ref)(y - ref), column by column, symmetric
    c3: float | None = None  # sum of (w - ref)^3 of the second column, a denominator; else None
    successes: int | None = None  # ones in the first column, exact; None unless declared as 0/1
    units: int | None = None  # units inside the n clusters, exact; None when n counts units
    clipped: tuple[int, int] | None = None  # units raised to `floor`, cut to `cap`; None: no limit

    def __add__(self, other: "Moments") -> "Moments":
        """The moments of both groups together, centred on their joint mean."""
        if self.names != other.names:
            raise InternalError(f"cannot add moments of {self.names} and {other.names}")
        if not self.n or not other.n:
            return self if self.n else other
        n, parts, columns = self.n + other.n, (self, other), range(len(self.names))
        ref = []
        for j in columns:
            low = min(self.ref[j], other.ref[j])
            ref.append(low + exact_sum([p.n * (p.ref[j] - low) + p.c1[j] for p in parts]) / n)
        # Each part with how far its centre lies from the joint one, by column.
        moved = [(p, [p.ref[j] - ref[j] for j in columns]) for p in parts]
        c1 = [exact_sum([x for p, d in moved for x in (p.c1[j], p.n * d[j])]) for j in columns]
        c2 = [[0.0] * len(ref) for _ in ref]
        for i in columns:
            for j in range(i + 1):
                terms = [
                    x
                    for p, d in moved
                    for x in (p.c2[i][j], d[i] * p.c1[j], d[j] * p.c1[i], p.n * (d[i] * d[j]))
                ]
                c2[i][j] = c2[j][i] = exact_sum(terms)
        c3 = None
        if self.c3 is not None and other.c3 is not None:
            terms = [
                x
                for p, (_, d, *_) in moved
                for x in (p.c3, 3 * d * p.c2[1][1], 3 * d * d * p.c1[1], p.n * d * d * d)
            ]
            c3 = exact_sum(terms)
            c3 = None if math.isnan(c3) else c3  # cubes past the floats, of both signs
        clipped = None
        if self.clipped is not None and other.clipped is not None:
            clipped = self.clipped[0] + other.clipped[0], self.clipped[1] + other.clipped[1]
        return Moments(
            self.names,
            n,
            tuple(ref),
            tuple(c1),
            tuple(map(tuple, c2)),
            c3,
            _total(self.successes, other.successes),
            _total(self.units, other.units),
            clipped,
        )


def _total(one: int | None, other: int | None) -> int | None:
    """The sum of two counts, unknown when either is."""
    return None if one is None or other is None else one + other


class Slice(NamedTuple):
    """Which moments: the key of `Reading.moments`."""

    metric: str | None  # the metric's name; None for enrolled units, whatever the metric
    arm: str
    segment: str | None = None  # None: not split by segment
    date: Date | None = None  # the row's day; None: the whole table
    units: str = "kept"
    # "kept": the units this metric uses, after its missing-value policy; "enrolled": every
    # assigned unit; "takers": the kept units that took up an encouragement


class Key(NamedTuple):
    """Which row: one metric and treatment arm, and what the call was split by."""

    metric: str | None  # None on a row about the arm and no metric, such as its uptake
    arm: str  # the treatment arm; control is the reading's
    segment: str | None = None
    date: Date | None = None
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
    # assignment), "observational" (nothing was assigned) or "not_counted" (`units` is the largest n
    # of any metric, not an enrolment count); None: they can


@dataclass(frozen=True, slots=True)
class Note:
    """A caution about a result that stands: it never blocks and changes no number."""

    code: str  # stable, such as "few_clusters"
    message: str  # for people; the wording is no contract
    metric: str | None = None  # None: about the whole result
    arm: str | None = None  # None: about every arm
    segment: str | None = None
    date: Date | None = None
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
    dates: tuple[Date, ...] = ()  # the days rows are given for, in order; empty without `trend`
    units: Units | None = None  # None: the source keeps aggregates only
    values: Callable[[Metric, Date | None], Mapping[str, np.ndarray]] | None = None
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
    values: bool = False  # one value per unit; an aggregates-only source must refuse
    units: tuple[str, ...] = ("kept",)  # the sets of units to sum over: words of `Slice.units`


@dataclass(frozen=True, slots=True)
class Test:
    """What the plan asks of one cell."""

    # The chance of a false alarm this test may spend. A one-sided test spends it on its side.
    # When `use` is "selected" it is the family's level, both sides together: a one-sided cell
    # halves it for its test, except over clusters, whose set is cut at it as it is.
    level: float
    side: str = "two-sided"  # or "greater", "less": where treatment must lie from the null
    null: float = 0.0  # the effect tested against, a guardrail's margin with its sign
    scale: str = "lift"  # the scale of `null`: "lift" or "diff"; a null of 0 is the same on both
    use: str = "alone"
    # "alone": read by itself; "member": its p-value will be compared at far stricter levels, so
    # it must hold there; "selected": cut again after selection, a one-sided row opens its far end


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
